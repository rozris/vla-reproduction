"""Plan or supervise the single-GPU Spatial simplified-time study."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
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
MANIFEST = "2ca38e6a23c4e883334e8dcc1642e54c603b9668831b110b83f3114817b0becd"


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(args):
    if (args.mode == "fixed") != (args.fixed_ms is not None):
        raise ValueError("--fixed-ms is required exclusively with --mode fixed")
    if args.fixed_ms is not None and not (
        math.isfinite(args.fixed_ms) and 0 <= args.fixed_ms <= 180000
    ):
        raise ValueError("fixed RTT out of range")
    return dict(
        schema="simplified-native50-v1",
        git_commit=subprocess.check_output(
            ["git", "-C", REPO, "rev-parse", "HEAD"], text=True
        ).strip(),
        scripts={f.name: sha(f) for f in sorted(HERE.glob("*.py"))},
        base=str(args.base.resolve()),
        phase=args.phase,
        rtt_mode=args.mode,
        fixed_ms=args.fixed_ms,
        tasks=[0, 6],
        trials=1 if args.phase == "smoke" else 10,
        overlaps=[0, 10, 25, 50],
        episodes=8 if args.phase == "smoke" else 80,
        video=args.phase == "smoke",
        manifest_sha256=MANIFEST,
        physics_ms=50,
        integrator_ms=2,
        policy_action_budget=220,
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
        suite="libero_spatial",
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
    manifest = base / "h100-state/spatial-checkpoint-01.json"
    if sha(manifest) != MANIFEST:
        raise ValueError("checkpoint manifest mismatch")
    if config["phase"] == "study":
        from summarize import summarize

        if args.smoke_run is None:
            raise ValueError("study execution requires --smoke-run with 8 reviewed episodes")
        smoke = json.loads((args.smoke_run / "plan.json").read_text())
        same = (
            "schema",
            "git_commit",
            "scripts",
            "tasks",
            "overlaps",
            "rtt_mode",
            "fixed_ms",
            "manifest_sha256",
        )
        if (
            smoke.get("phase") != "smoke"
            or smoke.get("episodes") != 8
            or any(smoke.get(key) != config[key] for key in same)
            or not summarize(args.smoke_run)["complete"]
        ):
            raise ValueError("smoke run incomplete or conditions differ")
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
                    HERE / "verify_libero.py",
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
                    name = f"task{task}-trial{trial}-p{p}"
                    marker = root / (name + ".json")
                    if marker.exists():
                        # Re-audit the disk artifacts in the simulator environment.
                        prior = root / json.loads(marker.read_text())["episode"]
                        job(
                            [simpy, HERE / "audit.py", prior / "trace", str(p)],
                            simenv,
                            run / (name + ".audit.log"),
                            core,
                        )
                    else:
                        work.append((task, trial, p, name, marker))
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
            HERE / "model_trace.py",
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
            for task, trial, p, name, marker in work:
                folder = run / name
                command = [
                    simpy,
                    HERE / "run_episode.py",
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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("smoke", "study"), default="smoke")
    parser.add_argument("--mode", choices=("zero", "fixed", "measured"), default="zero")
    parser.add_argument("--fixed-ms", type=float)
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
