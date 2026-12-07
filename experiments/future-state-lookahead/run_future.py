"""Plan one independent Spatial condition; allocate GPU0 only on explicit execution."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SHORT = HERE.parent / "short-p50-alignment"
sys.path.insert(0, str(SHORT))
from launch import child, job, monitor, idle, port_open
from contract import REV, SPATIAL_SHA, model_id, verify_manifest


def plan(args):
    L = {0: 0, 10: 1, 25: 2, 50: 4}[args.p]
    if args.predictor == "gain_mismatch":
        if args.delta not in (-0.25, -0.1, 0.1, 0.25) or not L:
            raise ValueError("unregistered D condition")
    elif args.delta != 0 or (args.predictor == "oracle" and not L):
        raise ValueError("unregistered oracle/control")
    if args.phase == "study" and args.predictor == "fifo":
        raise ValueError("reuse historical FIFO studies")
    suite = "libero_spatial"
    return dict(
        schema="future-state-v2",
        git_sha=subprocess.check_output(
            ["git", "-C", REPO, "rev-parse", "HEAD"], text=True
        ).strip(),
        scripts={
            str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
            for d in (HERE, SHORT, HERE.parent / "simplified-time-control")
            for p in sorted(d.glob("*.py"))
        },
        suite=suite,
        model_id=model_id(suite),
        checkpoint_revision=REV[suite],
        manifest_sha256=SPATIAL_SHA,
        manifest=str((args.base / "h100-state/spatial-checkpoint-01.json").resolve()),
        predictor=args.predictor,
        delta=args.delta,
        p=args.p,
        L=L,
        effective_overlap=L / 8,
        phase=args.phase,
        budget=220,
        video=True,
        seed=7,
        env_seed=0,
        precision="bf16",
        compile="off",
        mode="zero",
        stall="freeze",
        control_ms=50,
        internal_ms=2,
        chunk=8,
        warmup=2,
        stabilize_steps=10,
        sensor_latency_ms=0,
        clone="mj_copyData+scoped_python_state",
        cells=[
            dict(task=t, trial=i) for t in (0, 6) for i in range(1 if args.phase == "smoke" else 10)
        ],
    )


def execute(a, c):
    if not a.gpu_authorized or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 allocation required")
    sys.path.insert(0, str(REPO / "experiments/h100-4patterns"))
    import run_sweep as core

    root = a.output.resolve()
    base = a.base.resolve()
    sim = base / ".venv-libero-h100/bin/python"
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(str(REPO / k) for k in ("openvla-oft", "LIBERO")),
        HF_HOME=str(base / "h100-state/huggingface"),
        LIBERO_CONFIG_PATH=str(base / "h100-state/libero-config"),
        PYTHONHASHSEED="7",
    )
    verify_manifest(c)
    if c["phase"] == "study":
        if not a.reviewed_smokes:
            raise ValueError("reviewed smoke suite required")
        subprocess.run(
            [
                sim,
                HERE / "gate_future.py",
                *a.reviewed_smokes,
                "--historical",
                a.historical or base / "h100-runs/simple-study-20261204-021214",
            ],
            input=json.dumps(c),
            text=True,
            env=env,
            check=True,
        )
    if a.resume:
        if json.loads((root / "plan.json").read_text()) != c:
            raise ValueError("resume plan differs")
    else:
        root.mkdir(parents=True, exist_ok=False)
        (root / "plan.json").write_text(json.dumps(c, indent=2))
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempt = root / ("attempt-" + uuid.uuid4().hex)
        attempt.mkdir()
        historical = a.historical or base / "h100-runs/simple-study-20261204-021214"
        todo = []
        for i, cell in enumerate(c["cells"]):
            name = "task{task}-trial{trial}".format(**cell)
            marker = root / (name + ".json")
            if marker.exists():
                subprocess.run(
                    [sim, HERE / "gate_future.py", "--marker", marker, "--historical", historical],
                    check=True,
                    env=env,
                )
            else:
                todo.append((i, name, marker))
        if not todo:
            return
        idle(core)
        if port_open():
            raise RuntimeError("port 8765 busy")
        serverdir = attempt / "model"
        argv = [
            base / ".venv-oft-h100/bin/python",
            SHORT / "serve.py",
            "--plan",
            root / "plan.json",
            "--manifest",
            c["manifest"],
            "--precision",
            "bf16",
            "--gpu-authorized",
            "--port",
            "8765",
            "--output-dir",
            serverdir,
        ]
        with child(argv, dict(env, MUJOCO_GL="glfw"), attempt / "model.log", core) as srv:
            until = time.monotonic() + 900
            while not ((serverdir / "policy_metadata.json").exists() and port_open()):
                monitor(core, [srv])
                if srv.poll() is not None or time.monotonic() > until:
                    raise RuntimeError("startup failed")
                time.sleep(1)
            for i, name, marker in todo:
                folder = attempt / name
                job(
                    [
                        sim,
                        HERE / "episode.py",
                        "--plan",
                        root / "plan.json",
                        "--index",
                        str(i),
                        "--server",
                        serverdir,
                        "--output",
                        folder,
                    ],
                    dict(env, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID="0"),
                    attempt / (name + ".log"),
                    core,
                    srv,
                )
                tmp = attempt / (name + ".marker")
                tmp.write_text(json.dumps({"episode": str(folder.relative_to(root))}))
                if c["phase"] == "study" and c["predictor"] == "oracle":
                    try:
                        job(
                            [sim, HERE / "compare_sync.py", folder, historical],
                            env,
                            attempt / (name + ".sync.log"),
                            core,
                            srv,
                        )
                    except RuntimeError as exc:
                        (folder / "invalid.json").write_text(
                            json.dumps(dict(reason="sync_comparison_failed", message=str(exc)))
                        )
                        raise
                os.link(tmp, marker)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path.home() / "vla-reproduction")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--phase", choices=("smoke", "study"), required=True)
    p.add_argument("--predictor", choices=("fifo", "oracle", "gain_mismatch"), required=True)
    p.add_argument("--delta", type=float, default=0)
    p.add_argument("--p", type=int, choices=(0, 10, 25, 50), required=True)
    p.add_argument("--reviewed-smokes", nargs="+", type=Path)
    p.add_argument("--historical", type=Path)
    for flag in ("resume", "execute", "gpu-authorized"):
        p.add_argument("--" + flag, action="store_true")
    a = p.parse_args()
    c = plan(a)
    print(json.dumps(c, indent=2), flush=True)
    if a.execute:
        execute(a, c)
