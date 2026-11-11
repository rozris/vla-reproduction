"""Measure LIBERO/robosuite env.step() with NO VLA inference or video encoding.

Run from OpenVLA-OFT repository root:
    python -m beyond_eval.diagnose_env --steps 80 --resolution 256

This is an environmental-performance diagnostic, NOT a LIBERO success benchmark.
"""
from __future__ import annotations

import os
# Set before importing LIBERO, robosuite, or MuJoCo. Can be overridden by user.
os.environ.setdefault("MUJOCO_GL", "osmesa")

import argparse
import csv
import json
import platform
from datetime import datetime
from pathlib import Path
from time import perf_counter, process_time

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="libero_spatial",
                        choices=("libero_spatial", "libero_object", "libero_goal", "libero_10"))
    parser.add_argument("--task-id", type=int, default=0, help="Zero-based LIBERO task ID")
    parser.add_argument("--trial", type=int, default=0, help="Initial state index")
    parser.add_argument("--resolution", type=int, default=256, help="Camera height and width")
    parser.add_argument("--steps", type=int, default=80, help="Measured env.step() calls")
    parser.add_argument("--warmup", type=int, default=10, help="Unmeasured warmup calls")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.task_id < 0 or args.trial < 0 or args.resolution < 16 or args.steps < 1 or args.warmup < 0:
        parser.error("task-id/trial >= 0; resolution >= 16; steps >= 1; warmup >= 0")
    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = Path("beyond_eval/results") / f"env_only_{stamp}_{os.environ['MUJOCO_GL']}_{args.resolution}"
    return args


def summarize_ms(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    if not len(arr):
        raise ValueError("No measured steps")
    return {
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


def main() -> None:
    args = parse_args()
    # Only import the environment after setting MUJOCO_GL; do not load the VLA model.
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env

    suite = benchmark.get_benchmark_dict()[args.suite]()
    if args.task_id >= suite.n_tasks:
        raise ValueError(f"task-id must be 0..{suite.n_tasks-1}")
    states = suite.get_task_init_states(args.task_id)
    if args.trial >= len(states):
        raise ValueError(f"trial must be 0..{len(states)-1}")
    task = suite.get_task(args.task_id)
    env, description = get_libero_env(task, "openvla", resolution=args.resolution)
    try:
        env.reset()
        obs = env.set_init_state(states[args.trial])
        action = get_libero_dummy_action("openvla")
        for _ in range(args.warmup):
            obs, _, done, _ = env.step(action)
            if done:
                raise RuntimeError("Task ended during warmup")
        internal = getattr(env, "env", env)
        nominal_dt_ms = float(internal.control_timestep) * 1000.0
        obs_keys = sorted(obs.keys())
        rows = []
        measured_start = perf_counter()
        for i in range(args.steps):
            start_cpu = process_time()
            start_wall = perf_counter()
            obs, _, done, _ = env.step(action)
            wall_ms = (perf_counter() - start_wall) * 1000.0
            cpu_ms = (process_time() - start_cpu) * 1000.0
            rows.append({"step": i, "env_step_wall_ms": wall_ms, "process_cpu_ms": cpu_ms})
            if done:
                print(f"WARNING: task finished during diagnostic at step {i}")
                break
        elapsed_wall = perf_counter() - measured_start
    finally:
        env.close()

    summary = summarize_ms([r["env_step_wall_ms"] for r in rows])
    estimated_sim_s = len(rows) * nominal_dt_ms / 1000.0
    result = {
        "mode": "env_only_no_model_no_video_no_pacing",
        "suite": args.suite,
        "task_id": args.task_id,
        "trial": args.trial,
        "task": description,
        "mujoco_gl": os.environ.get("MUJOCO_GL", ""),
        "resolution": args.resolution,
        "requested_measured_steps": args.steps,
        "measured_steps": len(rows),
        "unmeasured_warmup_steps": args.warmup,
        "nominal_env_control_timestep_ms": nominal_dt_ms,
        "env_step": summary,
        "mean_process_cpu_ms": float(np.mean([r["process_cpu_ms"] for r in rows])),
        "fraction_steps_exceed_nominal_pct": float(100 * np.mean([r["env_step_wall_ms"] > nominal_dt_ms for r in rows])),
        "elapsed_wall_sec": elapsed_wall,
        "nominal_sim_sec": estimated_sim_s,
        "real_time_factor_unpaced": estimated_sim_s / elapsed_wall,
        "observation_image_keys": [k for k in obs_keys if "image" in k],
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "note": "env.step() includes robosuite controller, MuJoCo, camera rendering and observation creation; this is NOT pure physics integration timing",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.output_dir / "step_times.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=("step", "env_step_wall_ms", "process_cpu_ms"))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print(f"Results saved to: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
