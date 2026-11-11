"""Check that on-request camera sampling preserves LIBERO state and images.

No policy model. Runs exactly the SAME initial LIBERO state and dummy action
sequence in two fresh environments, once with full camera updates and once
with the camera observables disabled between observations. Compare simulation
state, sampled images and proprioception at the same simulated timestep.

A validation result is specific to the hardware, camera backend, environment,
initial state and action sequence tested; it does not prove universal identity.
"""
from __future__ import annotations
import os
os.environ.setdefault("MUJOCO_GL", "osmesa")

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from .observation_sampling import CameraSampler


def _run(suite, task_id, trial_id, resolution, steps, sample_every, optimized, optimized_mode="on_request"):
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env
    b = benchmark.get_benchmark_dict()[suite]()
    initial_state = b.get_task_init_states(task_id)[trial_id]
    env, _ = get_libero_env(b.get_task(task_id), "openvla", resolution=resolution)
    samples, sim_states = [], []
    sampler = None
    try:
        env.seed(0)
        env.reset()
        observation = env.set_init_state(initial_state)
        action = get_libero_dummy_action("openvla")
        # Same warmup steps in both trials; identical action vectors.
        for _ in range(10):
            observation, _, done, _ = env.step(action)
            if done:
                raise RuntimeError("Task unexpectedly terminated during warmup")
        sampler = CameraSampler(env, observation, optimized_mode if optimized else "all_ticks")
        for step in range(steps):
            sampler.prepare_step(step % sample_every == 0)
            try:
                observation, _, done, _ = env.step(action)
            finally:
                sampler.finish_step()
            # Physical state is checked on EVERY step, not just camera samples.
            sim_states.append(np.asarray(env.sim.get_state().flatten(), dtype=float).copy())
            if step % sample_every == 0:
                snap = sampler.capture(observation)
                samples.append((step, {k: np.asarray(v).copy() for k, v in snap.observation.items()
                                       if k.endswith("_image") or k.startswith("robot0_")}))
            if done:
                raise RuntimeError(f"Task unexpectedly terminated during check at step {step}")
    finally:
        if sampler is not None:
            sampler.close()
        env.close()
    return sim_states, samples


def compare(a, b):
    max_state_diff = 0.0
    max_image_diff = 0.0
    max_proprio_diff = 0.0
    image_count = 0
    missing_keys = []
    if len(a[0]) != len(b[0]):
        raise ValueError("Different number of sim steps")
    for state0, state1 in zip(a[0], b[0]):
        if state0.shape != state1.shape:
            raise ValueError("Different simulation state shapes")
        max_state_diff = max(max_state_diff, float(np.max(np.abs(state0-state1))))
    if len(a[1]) != len(b[1]):
        raise ValueError("Different number of observation samples")
    for (step0, data0), (step1, data1) in zip(a[1], b[1]):
        if step0 != step1:
            raise ValueError("Inconsistent sample steps")
        missing_keys.extend(sorted(set(data0) ^ set(data1)))
        for key in (set(data0) & set(data1)):
            x, y = data0[key], data1[key]
            if x.shape != y.shape:
                missing_keys.append(key + ": shape mismatch")
                continue
            if x.size:
                diff = float(np.max(np.abs(x.astype(float) - y.astype(float))))
                if key.endswith("_image"):
                    image_count += 1
                    max_image_diff = max(max_image_diff, diff)
                else:
                    max_proprio_diff = max(max_proprio_diff, diff)
    return {"max_sim_state_abs_diff": max_state_diff,
            "max_image_pixel_abs_diff": max_image_diff,
            "max_robot_observation_abs_diff": max_proprio_diff,
            "num_image_comparisons": image_count,
            "missing_or_mismatched_keys": list(dict.fromkeys(missing_keys))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--trial", type=int, default=0)
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--sample-every", type=int, default=4)
    p.add_argument("--optimized-mode", choices=("on_request", "native_on_request"), default="on_request")
    p.add_argument("--state-tolerance", type=float, default=1e-7)
    p.add_argument("--image-tolerance", type=float, default=1.0)
    p.add_argument("--output", type=Path, default=None)
    args=p.parse_args()
    if args.steps < 1 or args.sample_every < 1 or args.state_tolerance < 0 or args.image_tolerance < 0:
        p.error("Invalid steps/sample/tolerance")
    normal = _run(args.suite,args.task_id,args.trial,args.resolution,args.steps,args.sample_every,False)
    optimized = _run(args.suite,args.task_id,args.trial,args.resolution,args.steps,args.sample_every,True,args.optimized_mode)
    metrics = compare(normal, optimized)
    passed = (metrics["max_sim_state_abs_diff"] <= args.state_tolerance and
              metrics["max_image_pixel_abs_diff"] <= args.image_tolerance and
              metrics["max_robot_observation_abs_diff"] <= args.state_tolerance and
              metrics["num_image_comparisons"] > 0 and not metrics["missing_or_mismatched_keys"])
    result = {"pass": passed, "scope": "dummy-action sequence, fixed task and initial state",
              "args": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
              "mujoco_gl": os.getenv("MUJOCO_GL"), **metrics}
    out = args.output or (Path("beyond_eval/results")/f"observation_equivalence_{datetime.now():%Y%m%d_%H%M%S}.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    print("Saved:",out.resolve())
    if not passed:
        raise SystemExit("FAIL: do not use on_request for production evaluation without investigating this discrepancy")

if __name__ == "__main__":
    main()
