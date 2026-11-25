#!/usr/bin/env python3
"""Run the unchanged paired study with isolated compile/energy hooks and outputs."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from unittest.mock import patch

from compile_wrapper import COMPILE_MODES
from nvml_energy import GpuEnergyMonitor, gpu_identity

THIS_DIR = Path(__file__).resolve().parent
PIN = "d1a5db35551d73de2f4b147588d287c25998fe11"


def build_server_command(original, repo, compile_mode, prewarm_suite=None):
    """Replace only the actual pinned server launch, preserving every original flag."""
    if len(original) < 2 or Path(original[1]).resolve() != Path(repo)/"tools/h100/serve_oft.py":
        return original
    return [original[0], str(THIS_DIR/"compile_wrapper.py"), "--repo", str(repo),
            "--compile-mode", compile_mode,
            "--prewarm-suite", prewarm_suite or ("none" if compile_mode == "off" else "libero_spatial"),
            *original[2:]]


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


@contextmanager
def study_hooks(core, paired, config):
    """Process-local hooks: no tracked evaluator/study files are rewritten.

    Intercept Popen (including restarts), not unused environment variables. The
    simulator's original EGL selection is retained; only the MODEL uses the
    measured physical UUID to avoid CUDA logical-index remapping.
    """
    real_popen = subprocess.Popen
    repo, base = Path(config["repo"]), Path(config["base_directory"])
    gpu = config["gpu"]
    identity = config["gpu_identity"]
    contract_source = (THIS_DIR/"verify_controller_contract.py").read_text()
    anchors = {
        'BASE=Path("/home/natsuki/vla-reproduction")': f"BASE=Path({str(base)!r})",
        'ROOT=BASE/"vla-reproduction-h100-port"/"openvla-oft"': f"ROOT=Path({str(repo)!r})/'openvla-oft'",
    }
    for old, new in anchors.items():
        if contract_source.count(old) != 1:
            raise ValueError("Controller contract source changed; review adapter anchors")
        contract_source = contract_source.replace(old, new, 1)
    contract = Path(config["output_dir"])/"verify_controller_contract.py"
    with contract.open("x") as f:
        f.write(contract_source)

    def launch(command, *args, **kwargs):
        replacement = build_server_command(command, repo, config["compile_mode"], config["prewarm_suite"])
        if replacement is not command:
            env = dict(kwargs.get("env", os.environ))
            env["CUDA_VISIBLE_DEVICES"] = identity["gpu_uuid"]
            kwargs["env"] = env
        elif len(command) > 1 and Path(command[1]).resolve() == THIS_DIR/"verify_controller_contract.py":
            replacement = [command[0], str(contract), *command[2:]]
        return real_popen(replacement, *args, **kwargs)

    with patch.multiple(core, BASE=base, REPO=repo, RUNS=Path(config["output_dir"])/"study",
                        GPU=gpu, UUID=identity["gpu_uuid"]), \
         patch.object(paired, "GPU_UUIDS", {gpu: identity["gpu_uuid"]}), \
         patch.object(core.subprocess, "Popen", launch):
        core.RUNS.mkdir(exist_ok=False)
        try:
            yield
        finally:
            # Also covers a failure before paired_study's own try/finally block.
            core.stop_all()


def study_worker(config):
    sys.path.insert(0, str(THIS_DIR))
    paired = importlib.import_module("paired_study")
    with study_hooks(paired.core, paired, config), \
         patch.object(sys, "argv", [str(THIS_DIR/"paired_study.py"),
                                  "--gpu", str(config["gpu"]), *config["paired_args"]]):
        paired.main()
    return 0


def run_worker(command, env):
    """Allow the worker to release its model/simulator process groups on Ctrl-C."""
    with subprocess.Popen(command, env=env, start_new_session=True) as child:
        try:
            return child.wait()
        except BaseException:
            if child.poll() is None:
                child.send_signal(signal.SIGTERM)
                try:
                    child.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            raise


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path)
    p.add_argument("--base-directory", type=Path,
                   help="Contains .venv-oft-h100, .venv-libero-h100 and h100-state")
    p.add_argument("--output-dir", type=Path, help="Required NEW directory owned by this invocation")
    p.add_argument("--gpu", type=int, choices=(0, 1))
    p.add_argument("--gpu-authorized", action="store_true")
    p.add_argument("--compile-mode", choices=COMPILE_MODES, default="off")
    p.add_argument("--prewarm-suite", choices=("none", "libero_spatial"))
    p.add_argument("--nvml-energy", choices=("off", "on"), default="off")
    p.add_argument("--energy-interval-ms", type=float, default=50.)
    p.add_argument("--phase", choices=("fixed", "eq5", "both"), default="fixed")
    p.add_argument("--tasks", type=int, choices=range(1, 11), default=1)
    p.add_argument("--trials", type=int, choices=range(1, 11), default=10)
    p.add_argument("--periods", default="50,100")
    p.add_argument("--hold-stall", choices=("zero_delta", "hold_target"), default="zero_delta")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--preflight", action="store_true", help="CPU regression tests, no GPU queries")
    p.add_argument("--_study-worker", type=Path, help=argparse.SUPPRESS)
    argv = list(sys.argv[1:] if argv is None else argv)
    # Backward compatible separator for the documented '-- --phase ...' spelling.
    if "--" in argv:
        argv.remove("--")
    args = p.parse_args(argv)
    if args.preflight and args._study_worker:
        p.error("preflight and worker are mutually exclusive")
    if args.preflight or args._study_worker:
        return args
    for name in ("repo", "base_directory", "output_dir", "gpu"):
        if getattr(args, name) is None:
            p.error(f"--{name.replace('_', '-')} is required")
    from math import isfinite
    try:
        periods = [float(v) for v in args.periods.split(",")]
        if (not periods or len(set(periods)) != len(periods)
                or not all(isfinite(v) and 2 <= v <= 1000 for v in periods)):
            raise ValueError()
    except ValueError:
        p.error("--periods requires distinct finite values in 2..1000ms")
    if not isfinite(args.energy_interval_ms) or args.energy_interval_ms < 5:
        p.error("--energy-interval-ms must be finite and >=5")
    if args.compile_mode != "off" and args.prewarm_suite == "none":
        p.error("compile ON requires libero_spatial prewarm")
    if args.compile_mode == "off" and args.prewarm_suite == "libero_spatial":
        p.error("compile OFF does not prewarm")
    return args


def make_config(args):
    repo, base, output = args.repo.resolve(), args.base_directory.resolve(), args.output_dir.resolve()
    prewarm = args.prewarm_suite or ("none" if args.compile_mode == "off" else "libero_spatial")
    original = [str(base/".venv-oft-h100/bin/python"), str(repo/"tools/h100/serve_oft.py"),
                "--manifest", str(base/"h100-state/spatial-checkpoint-01.json"),
                "--precision", "bf16", "--gpu-authorized", "--seed", "7", "--port", "8000",
                "--output-dir", str(output/"study/BATCH/model_server/start_001")]
    paired_args = ["--phase", args.phase, "--tasks", str(args.tasks), "--trials", str(args.trials),
                   "--periods", args.periods, "--hold-stall", args.hold_stall]
    sources = ["compile_wrapper.py", "nvml_energy.py", "run_paper_features.py", "paired_study.py",
               "run_sweep.py", "build_overlay.py", "verify_controller_contract.py",
               "verify_action_chunks.py", "requirements-energy.txt"]
    return dict(repo=str(repo), base_directory=str(base), output_dir=str(output), gpu=args.gpu,
                compile_mode=args.compile_mode, prewarm_suite=prewarm,
                nvml_energy=args.nvml_energy, energy_interval_ms=args.energy_interval_ms,
                paired_args=paired_args, expected_evaluator_commit=PIN,
                actual_server_command_template=build_server_command(original, repo, args.compile_mode, prewarm),
                source_sha256={name: hashlib.sha256((THIS_DIR/name).read_bytes()).hexdigest() for name in sources},
                invocation=[sys.executable, *sys.argv],
                energy_scope="whole batch wall time including load/compile/prewarm/idle/calibration/evaluation; all board processes",
                timing_note="Robot virtual time and measured wall energy are separate; no J/virtual-second metric",
                egl_note="Original numeric EGL selection retained; physical/EGL mapping needs lab smoke test")


def main(argv=None):
    args = parse_args(argv)
    if args._study_worker:
        return study_worker(json.loads(args._study_worker.read_text()))
    if args.preflight:
        return subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(THIS_DIR/"tests"),
                               "-p", "test_*.py", "-v"]).returncode
    config = make_config(args)
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return 0  # No GPU query, directories, model download or subprocess launch.
    if not args.gpu_authorized and os.environ.get("H100_GPU_AUTHORIZED") != "YES":
        raise ValueError("Confirm lab GPU allocation with --gpu-authorized")
    output, repo, base = Path(config["output_dir"]), Path(config["repo"]), Path(config["base_directory"])
    if output.exists():
        raise FileExistsError(f"Use a NEW output directory: {output}")
    for path in (base/".venv-oft-h100/bin/python", base/".venv-libero-h100/bin/python",
                 base/"h100-state/spatial-checkpoint-01.json", repo/"tools/h100/serve_oft.py"):
        if not path.is_file():
            raise FileNotFoundError(path)
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != PIN:
        raise ValueError(f"Pinned evaluator required: {PIN}; found {revision}")
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True)
    if dirty.strip():
        raise ValueError("Pinned evaluator has tracked changes; use a clean separate worktree")
    identity = gpu_identity(args.gpu)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible not in (str(args.gpu), identity["gpu_uuid"]):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to the ONE allocated physical index/UUID matching --gpu")
    config["gpu_identity"] = identity
    config["evaluator_commit"] = revision
    output.mkdir(parents=True, exist_ok=False)
    write_new(output/"launch.json", config)
    env = os.environ.copy()
    env["H100_GPU_AUTHORIZED"] = "YES"
    child = [sys.executable, "-u", str(THIS_DIR/"run_paper_features.py"),
             "--_study-worker", str(output/"launch.json")]
    monitor = GpuEnergyMonitor(args.gpu, enabled=args.nvml_energy == "on",
                               interval_ms=args.energy_interval_ms, identity=identity)
    code, error = 1, None
    try:
        with monitor:
            code = run_worker(child, env)
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        if not isinstance(exc, Exception):
            raise
    finally:
        # Only this invocation's directory is ever used, even after child failure.
        if monitor._started and hasattr(monitor, "_start_time"):
            monitor.save(output, prefix="batch_gpu_energy")
        summary = asdict(monitor.summary) if monitor.summary else None
        energy_ok = args.nvml_energy == "off" or bool(summary and summary["valid"])
        write_new(output/"result.json", dict(study_returncode=code, study_error=error,
                                            energy_valid=bool(summary and summary["valid"]),
                                            energy_scope=config["energy_scope"],
                                            completed=code == 0 and energy_ok,
                                            energy_error=None if energy_ok else "No valid energy measurement"))
    return code if code else (0 if energy_ok else 2)


if __name__ == "__main__":
    raise SystemExit(main())
