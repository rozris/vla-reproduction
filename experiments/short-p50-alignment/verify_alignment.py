"""Real Spatial paired CPU/renderer fixture; no VLA weights."""

import argparse
from pathlib import Path
import numpy as np
from audit import record_audit
from evaluate import evaluate, json_file
from physics import Physics, stabilize, digest
from prefix import compare_prefix


def run(root, task):
    from beyond_eval.environment import create_libero_env
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    initial = suite.get_task_init_states(task)[0]
    root.mkdir(parents=True, exist_ok=False)

    def predict(obs, rid):
        raw = np.tile([0.14, -0.10, 0.03, 0.0, 0.0, 0.0, -1.0], (8, 1))
        raw[:, 0] += np.arange(8) * 0.004 + rid * 0.001
        return raw, raw.copy(), 0.0, "scripted"

    for policy in ("fifo_full", "aligned_tail"):
        folder = root / policy
        folder.mkdir()
        env, _ = create_libero_env(suite.get_task(task), resolution=256)
        try:
            stabilize(env, initial)
            world = Physics(env)
            cfg = dict(
                task_id=task,
                trial=0,
                suite="libero_spatial",
                initial_state_sha=digest(initial),
                start_integration_sha=digest(world.integration()),
            )
            evaluate(world, predict, folder / "trace", p=50, policy=policy, limit=16)
            record_audit(folder / "trace", 50, 16)
            json_file(folder / "fixture.json", cfg)
        finally:
            env.close()
    count = compare_prefix(root / "fifo_full", root / "aligned_tail", fixture=True)
    if count != 8:
        raise ValueError("fixture ended early")
    json_file(root / "paired.json", dict(passed=True, task=task, first_actions=count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, choices=[0, 6], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.task)
