"""Plan or supervise the single-GPU native50 short-task study."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import re
from contract import (
    completed_folder,
    BUDGET,
    SCHEMA,
    SPATIAL_SHA,
    REV,
    model_id,
    verify_manifest,
    design,
    marker as episode_name,
)
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PORT = 8765


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(args):
    tasks, trials, overlaps, policies, video = design(args.suite, args.phase)
    manifest_sha = args.manifest_sha256
    if args.suite == "libero_spatial":
        if manifest_sha not in (None, SPATIAL_SHA):
            raise ValueError("Spatial manifest is fixed")
        manifest_sha = SPATIAL_SHA
    if manifest_sha is not None and not re.fullmatch(r"[0-9a-f]{64}", manifest_sha):
        raise ValueError("invalid expected manifest SHA256")
    manifest = args.manifest or args.base / "h100-state" / (
        args.suite.removeprefix("libero_") + "-checkpoint-01.json"
    )
    return dict(
        schema=SCHEMA,
        base_revision="08292f86bac56eac83e951a447c53b8a78f78dca",
        reference_runs=["simple-study-20261204-021214", "simple-spatial-p50-20261204-193625",
                        "short-20261205-libero_spatial-study","oracle-rng-08292f86bac5/new-runs"],
        git_commit=subprocess.check_output(
            ["git", "-C", REPO, "rev-parse", "HEAD"], text=True
        ).strip(),
        scripts={f.name: sha(f) for f in sorted(HERE.glob("*.py"))},
        compatibility_root=str(args.compatibility_root.resolve()),
        base=str(args.base.resolve()),
        phase=args.phase,
        rtt_mode=args.mode,
        fixed_ms=args.fixed_ms,
        tasks=tasks,
        policies=policies,
        trials=trials,
        overlaps=overlaps,
        episodes=len(tasks) * trials * 3,
        generated_horizon=12,
        video=video,
        manifest_sha256=manifest_sha,
        manifest=str(manifest.resolve()),
        checkpoint_revision=REV[args.suite],
        model_id=model_id(args.suite),
        physics_ms=50,
        integrator_ms=2,
        policy_action_budget=BUDGET[args.suite],
        chunk=8,
        compile="off",
        precision="bf16",
        seed=7,
        env_seed=0,
        stall="freeze",
        sensor_phase_ms=0,
        sensor_latency_ms=0,
        extra_transport_ms=0,
        warmups=2,
        stabilize_native_steps=10,
        gpu=0,
        suite=args.suite,
        elapsed_virtual_sec="measured physics plus exposed waits",
        task_time_sum_sec="measured physics plus all issued virtual RTTs",
    )


def idle(core):
    since = None
    while True:
        usage, pids = core.gpu_state()
        if usage == 0 and not pids:
            if since is None:
                since = time.monotonic()
            if time.monotonic() - since >= 10:
                return
        else:
            since = None
        time.sleep(1)


@contextmanager
def child(argv, env, log, core):
    with log.open("x") as f:
        print(json.dumps([str(x) for x in argv]), file=f, flush=True)
        proc = subprocess.Popen(
            argv, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            yield proc
        finally:
            core.stop(proc)


def monitor(core, processes):
    _, pids = core.gpu_state()
    other = pids - {p.pid for p in processes}
    if other:
        raise RuntimeError(f"foreign compute PIDs {sorted(other)}. Resume after GPU is available")


def job(argv, env, log, core, server=None):
    with child(argv, env, log, core) as proc:
        while proc.poll() is None:
            if server is not None and server.poll() is not None:
                raise RuntimeError("model server exited")
            monitor(core, [proc, server] if server else [proc])
            time.sleep(1)
        if proc.returncode:
            raise RuntimeError(f"child exited {proc.returncode}: {log}")


def port_open():
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", PORT)) == 0


def execute(args, config):
    if not args.gpu_authorized or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("explicit allocation and CUDA_VISIBLE_DEVICES=0 required")
    # Import Stage E's physical GPU0 UUID check and owned-process stop only on execution.
    sys.path.insert(0, str(REPO / "experiments/h100-4patterns"))
    import run_sweep as core

    base = args.base.resolve()
    root = args.output.resolve()
    manifest = Path(config["manifest"])
    from gate import compatibility_gate
    compatibility_gate(args.compatibility_root,config)
    verify_manifest(config)
    simpy = base / ".venv-libero-h100/bin/python"
    if config["phase"] == "study":
        if args.smoke_run is None:
            raise ValueError("--smoke-run required")
        env = dict(os.environ, PYTHONPATH=str(REPO / "openvla-oft"))
        subprocess.run(
            [simpy, HERE / "gate.py", args.smoke_run],
            input=json.dumps(config),
            text=True,
            check=True,
            env=env,
        )
    if args.resume:
        if json.loads((root / "plan.json").read_text()) != config:
            raise ValueError("resume plan differs")
    else:
        root.mkdir(parents=True, exist_ok=False)
        write(root / "plan.json", config)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = root / f"attempt-{uuid.uuid4().hex}"
        run.mkdir()
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(map(str, [REPO / "openvla-oft", REPO / "LIBERO"])),
            PYTHONHASHSEED="7",
            LIBERO_CONFIG_PATH=str(base / "h100-state/libero-config"),
            HF_HOME=str(base / "h100-state/huggingface"),
        )
        simenv = dict(env, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID="0")
        simpy = base / ".venv-libero-h100/bin/python"
        # Recheck with the actual renderer on every new attempt, before loading OFT.
        idle(core)
        for task in config["tasks"]:
            job(
                [
                    simpy,
                    HERE.parent / "short-p50-alignment/verify_libero.py",
                    "--suite",
                    config["suite"],
                    "--task",
                    str(task),
                    "--output",
                    run / f"verify-{task}",
                ],
                simenv,
                run / f"verify-{task}.log",
                core,
            )
        work = []
        for task in config["tasks"]:
            for trial in range(config["trials"]):
                for p in config["overlaps"]:
                    for policy in config["policies"]:
                        if p == 0 and policy == "align12":
                            continue
                        name = episode_name(task, trial, p, policy)
                        marker = root / (name + ".json")
                        if marker.exists():
                            # Re-audit the disk artifacts in the simulator environment.
                            prior = completed_folder(root, name)
                            job(
                                [
                                    simpy,
                                    HERE / "audit.py",
                                    prior / "trace",
                                    str(p),
                                    str(config["policy_action_budget"]),
                                    "--identity",
                                    name,
                                ],
                                simenv,
                                run / (name + ".audit.log"),
                                core,
                            )
                        else:
                            work.append((task, trial, p, policy, name, marker))
        if not work:
            return
        idle(core)
        if port_open():
            raise RuntimeError(f"port {PORT} busy")
        modelenv = dict(env, MUJOCO_GL="glfw")
        modelenv.pop("PYOPENGL_PLATFORM", None)
        srvdir = run / "model"
        command = [
            base / ".venv-oft-h100/bin/python",
            HERE / "serve.py",
            "--plan",
            root / "plan.json",
            "--gpu-authorized",
            "--manifest",
            manifest,
            "--precision",
            "bf16",
            "--output-dir",
            srvdir,
            "--port",
            str(PORT),
        ]
        with child(command, modelenv, run / "model.log", core) as server:
            deadline = time.monotonic() + 900
            while not ((srvdir / "policy_metadata.json").is_file() and port_open()):
                monitor(core, [server])
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"model startup failed: {run / 'model.log'}")
                time.sleep(1)
            for task, trial, p, policy, name, marker in work:
                folder = run / name
                command = [
                    simpy,
                    HERE / "run_episode.py",
                    "--plan",
                    root / "plan.json",
                    "--policy",
                    policy,
                    "--server",
                    srvdir,
                    "--url",
                    f"ws://127.0.0.1:{PORT}",
                    "--task",
                    str(task),
                    "--trial",
                    str(trial),
                    "--p",
                    str(p),
                    "--mode",
                    args.mode,
                    "--output",
                    folder,
                ]
                if args.fixed_ms is not None:
                    command += ["--fixed-ms", str(args.fixed_ms)]
                if config["video"]:
                    command += ["--video"]
                job(command, simenv, run / (name + ".log"), core, server)
                if not json.loads((folder / "trace/timing_audit.json").read_text())["passed"]:
                    raise RuntimeError("episode audit incomplete")
                # Only completed and audited trials become eligible for resume.
                tmp = run / (name + ".complete")
                write(tmp, dict(episode=str(folder.relative_to(root))))
                os.link(tmp, marker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path.home() / "vla-reproduction")
    parser.add_argument("--compatibility-root", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("smoke", "study"), default="smoke")
    parser.add_argument("--mode", choices=("zero",), default="zero")
    parser.set_defaults(fixed_ms=None)
    parser.add_argument("--suite", choices=BUDGET, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--gpu-authorized", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--smoke-run", type=Path, help="matched, reviewed smoke run for study execution"
    )
    args = parser.parse_args()
    config = plan(args)
    print(json.dumps(config, indent=2), flush=True)
    if args.execute:
        execute(args, config)
