"""Inventory all ten Spatial tasks using the archived native50 initializer (no policy)."""
import argparse
import json
from pathlib import Path
import random
import sys
import numpy as np


def inventory(base):
    sys.path.insert(0,str(base/"experiments/simplified-time-control"))
    from physics import Physics, stabilize, digest
    from beyond_eval.environment import create_libero_env
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    for t in range(10):
        task = suite.get_task(t)
        for trial, initial in enumerate(suite.get_task_init_states(t)[:10]):
            random.seed(7)
            np.random.seed(7)
            env,_ = create_libero_env(task, resolution=256)
            try:
                stabilize(env, initial)
                world = Physics(env)
                yield dict(task=t, trial=trial, language=task.language, initial=digest(initial),
                           start=digest(world.integration()), objects=sorted(world.objects),
                           success=bool(world.core._check_success()),
                           observations={k:dict(shape=list(v.shape),dtype=str(v.dtype))
                                         for k,v in world.capture().items()})
            finally:
                env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[2])
    args=p.parse_args()
    with args.output.open("x") as f:
        for row in inventory(args.repo):
            print(json.dumps(row), file=f, flush=True)
