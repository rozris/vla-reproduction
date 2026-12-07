"""Compare a branch with a separate history replay and the live trajectory."""

import argparse
import json
import random
from pathlib import Path
import numpy as np
from shadow import new_world, synchronize, state, digest, rng, isolated_rng
from libero.libero import benchmark


def verify(task_id, trial):
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(task_id)
    initial = suite.get_task_init_states(task_id)[trial]
    np.random.seed(7)
    random.seed(7)
    worlds = []
    try:
        for _ in range(3):
            with isolated_rng(rng()):
                worlds.append(new_world(task, initial))
        main, branch, golden = worlds
        results = []

        def command(n):
            return np.array([0.2, -0.16, -0.3, 0.04, -0.06, 0.03, 1.0 if n % 12 >= 5 else -1.0])

        def endpoint(w, done):
            return dict(state=digest(state(w)), observation=digest(w.capture()), done=bool(done))

        for start in (0, 8):
            for n in range(start, start + 4):
                for w in (main, golden):
                    if w.step(command(n)):
                        raise ValueError("fixture ended early")
            old = digest(state(main)), digest(rng())
            predicted = []
            with isolated_rng(rng()):
                synchronize(main, branch)
                for n in range(start + 4, start + 8):
                    predicted.append(endpoint(branch, branch.step(command(n))))
            if old != (digest(state(main)), digest(rng())):
                raise ValueError("shadow modified main")
            for n, pred in enumerate(predicted, start + 4):
                for w in (main, golden):
                    actual = endpoint(w, w.step(command(n)))
                    if actual != pred:
                        raise ValueError(f"boundary {n + 1}: {actual} vs {pred}")
                results.append(dict(completed=n + 1, **pred))
        return dict(task=task_id, trial=trial, boundaries=results)
    finally:
        for w in reversed(worlds):
            w.env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    args.output.mkdir()
    for t in (0, 6):
        for trial in (0, 1):
            result = verify(t, trial)
            (args.output / f"{t}-{trial}.json").write_text(json.dumps(result, indent=2))
