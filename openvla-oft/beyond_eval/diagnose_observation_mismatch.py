"""Diagnose mismatched LIBERO observation sampling without changing production code.

Compares identical initial states and no-op action sequences in five fresh envs:
  baseline_a, baseline_b : ordinary env.step() observations, twice
  baseline_force         : same, then _get_observations(force_update=True)
  on_request             : Stage-5 CameraSampler.capture()
  camera_only_probe      : Stage-5 enable/disable logic, but force only the
                           camera Observable.update() calls with timestep=0.

The last mode is a DIAGNOSTIC EXPERIMENT, not an approved production strategy.
All comparisons use snapshots taken after the same numbered env.step() call.
A zero simulator-state diff does not guarantee identical rendered observations.
"""
from __future__ import annotations
import argparse
import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np
from .observation_sampling import CameraSampler

MODES = ("baseline_a", "baseline_b", "baseline_force", "on_request", "camera_only_probe")


def copy_relevant_observations(obs):
    return {key: np.asarray(value).copy() for key, value in obs.items()
            if key.endswith(("_image", "_depth")) or "_segmentation" in key or key.startswith("robot0_")}


def _probe_camera_only(sampler, current_step_obs):
    """Recompute only camera sensors and retain noncamera env.step() values.

    Side effects remain possible (enable toggles reset sensor clocks).  This
    intentionally does not modify the published Stage-5 on_request code.
    """
    out = dict(current_step_obs)
    core = sampler.core
    obs_cache = getattr(core, "_obs_cache", None)
    if obs_cache is None:
        raise RuntimeError("robosuite has no _obs_cache; camera-only probe unsupported")
    sampler._set_enabled(True)
    try:
        for key in sampler.camera_names:
            sensor = core._observables[key]
            sensor.update(timestep=0.0, obs_cache=obs_cache, force=True)
            out[key] = np.asarray(sensor.obs).copy()
    finally:
        sampler._set_enabled(False)
    return out


def run_mode(args, mode):
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_env, get_libero_dummy_action

    suite = benchmark.get_benchmark_dict()[args.suite]()
    init = suite.get_task_init_states(args.task_id)[args.trial]
    env, _ = get_libero_env(suite.get_task(args.task_id), "openvla", resolution=args.resolution)
    sampler = None
    states, samples = [], []
    sample_meta = {}
    try:
        env.seed(0)
        env.reset()
        observation = env.set_init_state(init)
        action = get_libero_dummy_action("openvla")
        for _ in range(args.warmup):
            observation, _, done, _ = env.step(action)
            if done:
                raise RuntimeError("Task terminated during stabilization")

        if mode in ("on_request", "camera_only_probe"):
            sampler = CameraSampler(env, observation, mode="on_request")
            sample_meta = {
                key: {
                    "sampling_timestep_s": float(getattr(sampler.core._observables[key], "_sampling_timestep", -1)),
                    "active": bool(sampler.core._observables[key].is_active()),
                } for key in sampler.camera_names
            }
        for i in range(args.steps):
            observation, _, done, _ = env.step(action)
            # Snapshot all simulator states, not only observation sample points.
            states.append(np.asarray(env.sim.get_state().flatten(), dtype=float).copy())
            if i % args.sample_every == 0:
                if mode == "baseline_force":
                    refreshed = getattr(env, "env", env)._get_observations(force_update=True)
                elif mode == "on_request":
                    refreshed = sampler.capture(observation).observation
                elif mode == "camera_only_probe":
                    refreshed = _probe_camera_only(sampler, observation)
                else:
                    refreshed = observation
                samples.append((i, copy_relevant_observations(refreshed)))
            if done:
                raise RuntimeError(f"Task terminated at diagnostic step {i}")
    finally:
        if sampler is not None:
            sampler.close()
        env.close()
    return {"mode": mode, "states": states, "samples": samples, "sample_meta": sample_meta}


def compare_runs(ref, candidate):
    if len(ref["states"]) != len(candidate["states"]):
        raise RuntimeError("Different step counts")
    max_state_diff = 0.0
    for sa, sb in zip(ref["states"], candidate["states"]):
        if sa.shape != sb.shape:
            raise RuntimeError("Different MuJoCo state shape")
        max_state_diff = max(max_state_diff, float(np.max(np.abs(sa-sb))))

    if len(ref["samples"]) != len(candidate["samples"]):
        raise RuntimeError("Different sample counts")
    per_key = {}
    missing_keys = set()
    for (step_a, oa), (step_b, ob) in zip(ref["samples"], candidate["samples"]):
        if step_a != step_b:
            raise RuntimeError("Unaligned sample steps")
        missing_keys.update(set(oa) ^ set(ob))
        for key in sorted(set(oa) & set(ob)):
            x, y = np.asarray(oa[key]), np.asarray(ob[key])
            if x.shape != y.shape:
                missing_keys.add(f"{key}: shape {x.shape} != {y.shape}")
                continue
            delta = np.abs(x.astype(np.float64) - y.astype(np.float64)).reshape(-1)
            if not delta.size:
                continue
            diffmax = float(np.max(delta))
            info = per_key.setdefault(key, {"max_abs_diff": 0.0,
                                            "total_abs_diff": 0.0,
                                            "total_elements": 0,
                                            "changed_elements": 0,
                                            "worst_step": step_a,
                                            "shape": list(x.shape),
                                            "dtype": str(x.dtype)})
            if diffmax > info["max_abs_diff"]:
                info["max_abs_diff"] = diffmax
                info["worst_step"] = step_a
            info["total_abs_diff"] += float(np.sum(delta))
            info["total_elements"] += int(delta.size)
            info["changed_elements"] += int(np.count_nonzero(delta))
    for info in per_key.values():
        n = info.pop("total_elements")
        s = info.pop("total_abs_diff")
        changed = info.pop("changed_elements")
        info["mean_abs_diff"] = s / n
        info["fraction_changed_pct"] = 100 * changed / n
    image_keys = [k for k in per_key if k.endswith("_image")]
    robot_keys = [k for k in per_key if k.startswith("robot0_") and not k.endswith("_image")]
    return {
        "max_sim_state_abs_diff": max_state_diff,
        "max_image_abs_diff": max((per_key[k]["max_abs_diff"] for k in image_keys), default=None),
        "max_robot_obs_abs_diff": max((per_key[k]["max_abs_diff"] for k in robot_keys), default=None),
        "missing_or_mismatched_keys": sorted(missing_keys),
        "per_key": per_key,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--trial", type=int, default=0)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--sample-every", type=int, default=4)
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    if min(args.steps, args.sample_every, args.resolution) <= 0 or args.warmup < 0:
        p.error("steps, sample-every and resolution must be positive; warmup >= 0")
    runs = {mode: run_mode(args, mode) for mode in MODES}
    base = runs["baseline_a"]
    comparisons = {mode: compare_runs(base, runs[mode]) for mode in MODES if mode != "baseline_a"}
    payload = {
        "goal": "Diagnose source of observation mismatch; does not certify equivalence",
        "notes": [
            "baseline_b checks run-to-run determinism",
            "baseline_force tests the effect of forcing all observables again",
            "on_request tests the unmodified Stage-5 sampler",
            "camera_only_probe force-updates camera sensors only; not approved for production",
        ],
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "camera_sensor_metadata": runs["on_request"]["sample_meta"],
        "comparisons_vs_baseline_a": comparisons,
    }
    out = args.output or (Path("beyond_eval/results") /
                          f"observation_mismatch_{datetime.now():%Y%m%d_%H%M%S}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nMode comparison (vs baseline_a):")
    print("mode                  max_state      max_image      max_robot")
    for name, v in comparisons.items():
        print(f"{name:<22}{v['max_sim_state_abs_diff']:<15.6g}"
              f"{str(v['max_image_abs_diff']):<15}{str(v['max_robot_obs_abs_diff']):<15}")
        changed = [(k, d['max_abs_diff'], d['mean_abs_diff']) for k,d in v['per_key'].items()
                   if d['max_abs_diff'] > 0]
        for key, mx, avg in sorted(changed, key=lambda x:-x[1])[:8]:
            print(f"  {key}: max={mx:.6g}, mae={avg:.6g}")
    print("Saved:", out.resolve())
    print("NOTICE: all modes remain experimental until same-observation equivalence is demonstrated.")


if __name__ == "__main__":
    main()
