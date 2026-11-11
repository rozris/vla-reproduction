"""Replay a saved nonzero action trajectory in real LIBERO at several tick sizes.

No VLA/GPU is needed. Inference/camera acquisition are deliberately excluded:
the same processed policy commands and physical timestamps are replayed at each
resolution, isolating actuation and dispatch quantization. This is a dynamics
check, not a closed-loop task-success or camera-equivalence test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .actuation import step_with_hold
from .environment import create_libero_env


def replay(suite, task_id, trial, commands, tick_ms, hold, duration_s, sample_ms):
    from libero.libero import benchmark

    suite_obj = benchmark.get_benchmark_dict()[suite]()
    task = suite_obj.get_task(task_id)
    initial = suite_obj.get_task_init_states(task_id)[trial]
    env, _ = create_libero_env(task, env_step_ms=tick_ms, camera_obs=False)
    dt = tick_ms / 1000
    samples = []
    try:
        env.reset()
        env.set_init_state(initial)
        env.env.horizon = math.ceil((duration_s + .5) / dt) + 2
        # Fixed 500 ms physical stabilization at every resolution.
        # Reissuing zero delta at every warmup tick would itself change the
        # initial trajectory with tick size. Set one target, then retain it.
        for i in range(round(.5 / dt)):
            step_with_hold(env, [0, 0, 0, 0, 0, 0, -1], None if i == 0 else "hold_target")
        stabilized_qpos = env.sim.data.qpos.copy().tolist()
        initial_hash = hashlib.sha256(np.asarray(initial).tobytes()).hexdigest()
        command_index = 0
        gripper = -1.
        for i in range(round(duration_s / dt)):
            t = i * dt
            policy = command_index < len(commands) and commands[command_index][0] <= t + 1e-8
            if policy:
                action = commands[command_index][1]
                command_index += 1
                gripper = action[-1]
                active_hold = None
            else:
                action = [0, 0, 0, 0, 0, 0, gripper]
                active_hold = hold
            obs, _, goal, _ = step_with_hold(env, action, active_hold)
            end = (i + 1) * dt
            if abs(end * 1000 / sample_ms - round(end * 1000 / sample_ms)) < 1e-7:
                # Read actual post-integration state, not cached observations
                # whose sample phase depends on environment update frequency.
                robot = env.robots[0]
                site = robot.eef_site_id
                samples.append({"time_s": end,
                                "eef_pos": env.sim.data.site_xpos[site].copy().tolist(),
                                "eef_rotation": env.sim.data.site_xmat[site].copy().reshape(3, 3).tolist(),
                                "joint_pos": env.sim.data.qpos[robot._ref_joint_pos_indexes].copy().tolist(),
                                "goal_success": bool(goal)})
        return {"tick_ms": tick_ms, "hold": hold, "initial_state_sha256": initial_hash,
                "stabilized_qpos": stabilized_qpos,
                "policy_actions": command_index, "samples": samples}
    finally:
        env.close()


def compare(reference, candidate):
    if reference["initial_state_sha256"] != candidate["initial_state_sha256"]:
        raise ValueError("Different initial states")
    a, b = reference["samples"], candidate["samples"]
    if len(a) != len(b) or not a:
        raise ValueError("Missing common physical samples")
    if reference["policy_actions"] != candidate["policy_actions"]:
        raise ValueError("Different number of policy commands")
    pos, rot, joint = [], [], []
    for x, y in zip(a, b):
        if abs(x["time_s"] - y["time_s"]) > 1e-7:
            raise ValueError("Different physical sampling times")
        pos.append(np.linalg.norm(np.array(x["eef_pos"]) - y["eef_pos"]))
        relative = np.array(x["eef_rotation"]).T @ np.array(y["eef_rotation"])
        rot.append(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
        joint.append(np.max(np.abs(np.array(x["joint_pos"]) - y["joint_pos"])))
    return {"max_eef_position_error_m": float(max(pos)),
            "rms_eef_position_error_m": float(np.sqrt(np.mean(np.square(pos)))),
            "max_eef_rotation_error_rad": float(max(rot)),
            "max_joint_position_error_rad": float(max(joint))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--trial", type=int, default=0)
    p.add_argument("--steps-ms", type=float, nargs="+", default=[50, 10, 2])
    p.add_argument("--holds", nargs="+", choices=("hold_target", "zero_delta"), default=["hold_target", "zero_delta"])
    p.add_argument("--duration-s", type=float, default=5.)
    p.add_argument("--sample-ms", type=float, default=50.)
    p.add_argument("--position-tol-m", type=float, default=.005)
    p.add_argument("--rotation-tol-rad", type=float, default=.05)
    p.add_argument("--joint-tol-rad", type=float, default=.05)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--save-trajectories", action="store_true", help="Include full sampled state arrays in JSON (large)")
    args = p.parse_args()
    if len(set(args.steps_ms)) < 2 or any(not math.isfinite(d) or d <= 0 for d in args.steps_ms):
        p.error("Need at least two distinct positive finite tick sizes")
    if "hold_target" not in args.holds:
        p.error("Include hold_target to evaluate the primary convergence gate")
    if args.duration_s <= 0 or args.sample_ms <= 0 or min(args.position_tol_m, args.rotation_tol_rad, args.joint_tol_rad) < 0:
        p.error("Invalid duration, sample interval or tolerance")
    for tick in args.steps_ms:
        for ms in (500, args.sample_ms, args.duration_s * 1000):
            if not math.isclose(ms / tick, round(ms / tick), abs_tol=1e-7):
                p.error("Stabilization, duration and sample interval must be multiples of every tick")
    with args.trace.open(newline="") as file:
        rows = [r for r in csv.DictReader(file) if int(r["task_id"]) == args.task_id
                and int(r["trial"]) == args.trial and r["source"] == "policy"]
    commands = [(float(r["sim_time_s"]), json.loads(r["applied_action"])) for r in rows
                if float(r["sim_time_s"]) < args.duration_s]
    if not commands or any(len(a) != 7 or not all(math.isfinite(float(v)) for v in a) for _, a in commands):
        p.error("No valid seven-dimensional policy commands in requested interval")
    if any(b[0] - a[0] < max(args.steps_ms) / 1000 - 1e-8 for a, b in zip(commands, commands[1:])):
        p.error("Commands arrive faster than the coarsest tick")
    runs, comparisons = [], []
    ticks = sorted(set(args.steps_ms))
    for hold in args.holds:
        local = [replay(args.suite, args.task_id, args.trial, commands, dt, hold,
                        args.duration_s, args.sample_ms) for dt in ticks]
        runs.extend(local)
        for candidate in local[1:]:
            errors = compare(local[0], candidate)
            passed = (errors["max_eef_position_error_m"] <= args.position_tol_m
                      and errors["max_eef_rotation_error_rad"] <= args.rotation_tol_rad
                      and errors["max_joint_position_error_rad"] <= args.joint_tol_rad)
            comparisons.append({"hold": hold, "reference_tick_ms": ticks[0],
                                "candidate_tick_ms": candidate["tick_ms"], **errors, "pass": passed})
    import mujoco, robosuite
    result = {"scope": "fixed processed-action replay in real LIBERO; no VLA/camera equivalence claim",
              "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "trace_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
              "versions": {"mujoco": mujoco.__version__, "robosuite": robosuite.__version__, "numpy": np.__version__},
              "fine_pair_pass": all(c["pass"] for c in comparisons if c["candidate_tick_ms"] == ticks[1] and c["hold"] == "hold_target"),
              "comparisons": comparisons,
              "trajectory_sha256": hashlib.sha256(json.dumps(runs, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
              "runs": runs if args.save_trajectories else [
                  {k: v for k, v in run.items() if k != "samples"} | {"sample_count": len(run["samples"])} for run in runs]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=2))
    if not result["fine_pair_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
