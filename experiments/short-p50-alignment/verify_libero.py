"""Real rendered LIBERO endpoint and fixed-action trajectory acceptance test."""

import argparse
import csv
import json
import hashlib
from importlib.metadata import version
import mujoco
from pathlib import Path

import numpy as np

from evaluate import evaluate, json_file
from contract import BASELINE, BUDGET
from physics import Physics, RAW_KEYS, STATE, digest, stabilize
from audit import record_audit


def run(out, task_id=0, resolution=256, suite_name="libero_spatial"):
    from libero.libero import benchmark
    from beyond_eval.environment import create_libero_env
    from OpenGL import GL

    suite = benchmark.get_benchmark_dict()[suite_name]()
    state = suite.get_task_init_states(task_id)[0]
    task = suite.get_task(task_id)
    out.mkdir(exist_ok=False, parents=True)
    baseline = None
    results = []
    # Change one factor at a time. The last pair differs only in extra captures.
    cases = [(p, 0, False) for p in (0, 10, 25, 50)]
    cases += [(50, r, False) for r in (125, 250, 237)]
    cases.append((50, 237, True))
    for index, (p, latency, dense) in enumerate(cases):
        env, _ = create_libero_env(task, resolution=resolution)
        try:
            # The official factory seeds the env after constructing it.
            stabilize(env, state)
            phys = Physics(env)
            initial = phys.telemetry()
            env_start = env.env.timestep
            renderer = GL.glGetString(GL.GL_RENDERER).decode()
            references = []

            def fixed(obs, rid):
                a = np.tile([0.18, -0.12, 0.09, 0.04, -0.05, 0.06, -0.6], (8, 1))
                a[:, 6] = np.linspace(-1, 1, 8)
                return a, a.copy(), 0.0, "scripted"

            def extra_frame(world, n, pt, vt):
                references.append((world.integration(), world.capture()))

            if dense:
                extra_frame(phys, 0, 0.0, 0.0)
            folder = out / f"p{p}_r{latency}_{index}"
            result = evaluate(
                phys,
                fixed,
                folder,
                suite=suite_name,
                p=p,
                mode="fixed",
                fixed_ms=latency,
                limit=16,
                frame=extra_frame if dense else None,
            )
            with (folder / "action_trace.csv").open() as f:
                trace = list(csv.DictReader(f))
            trajectory = [initial["state_sha"]] + [
                json.loads(a["state_after"])["state_sha"] for a in trace
            ]
            if baseline is None:
                baseline = trajectory
            if trajectory != baseline or len(trace) != 16 or env.env.timestep - env_start != 16:
                raise RuntimeError(f"trajectory or policy budget mismatch in {folder}")
            # Sacrificial comparison AFTER the episode. Never forward/force the live
            # simulator in the evaluator. LIBERO's own sensors form the reference.
            obs = phys.capture()
            if not dense:
                references.append((phys.integration(), obs))
            errors = dict.fromkeys(RAW_KEYS, 0.0)
            for saved, captured in references:
                mujoco.mj_setState(phys.model, phys.data, saved, STATE)
                env.sim.forward()
                ref = env.env._get_observations(force_update=True)
                for k in RAW_KEYS:
                    err = float(np.max(np.abs(captured[k].astype(float) - ref[k])))
                    if not np.isfinite(err) or err > (0 if k.endswith("_image") else 1e-7):
                        raise RuntimeError(f"endpoint mismatch {k}: {err}")
                    errors[k] = max(errors[k], err)
            motion = float(np.linalg.norm(obs["robot0_eef_pos"] - initial["eef"]))
            if motion < 0.001:
                raise RuntimeError("stationary validation fixture")
            record_audit(folder, p, 16)
            results.append(
                dict(
                    overlap=p,
                    fixed_ms=latency,
                    reference_boundaries=len(references),
                    completed=16,
                    internal_ticks=sum(int(r["internal_ticks"]) for r in trace),
                    movement_m=motion,
                    endpoint_max_abs=errors,
                    renderer=renderer,
                    trajectory_sha256=digest(np.array(trajectory)),
                    **result,
                )
            )
        finally:
            env.close()
    json_file(
        out / "libero_acceptance.json",
        dict(
            suite=suite_name,
            task=task_id,
            trial=0,
            resolution=resolution,
            initial_state_sha256=digest(state),
            comparisons=results,
            passed=True,
            packages={p: version(p) for p in ("robosuite", "mujoco", "numpy", "torch")},
            sources={
                name: hashlib.sha256(
                    (
                        BASELINE / name if name == "physics.py" else Path(__file__).with_name(name)
                    ).read_bytes()
                ).hexdigest()
                for name in ("physics.py", "evaluate.py", "audit.py", "verify_libero.py")
            },
        ),
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--suite", choices=BUDGET, required=True)
    args = parser.parse_args()
    run(args.output, args.task, args.resolution, args.suite)
