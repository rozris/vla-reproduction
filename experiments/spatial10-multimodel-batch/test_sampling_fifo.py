"""Restart invariance of the full FIFO evidence stream with CPU sampler doubles."""
import unittest
import numpy as np

from design import digest, sampling
from fifo import evaluate
from sampling import validate_trace


class World:
    def __init__(self):
        self.n = 0
        self.x = np.zeros(7)
        self.last_ticks = 25

    def capture(self):
        return self.x.copy()

    def elapsed(self):
        return self.n * .05

    def telemetry(self):
        return self.x.tolist()

    def step(self, action):
        self.n += 1
        self.x += action
        return False


def cell(model, k, task, p, warmups=2, seed_error=False):
    coord = dict(model=model, task=task, trial=0, H=k, K=k, p=p, L=(k*p+99)//100)
    contract = sampling(coord, digest(task), digest(model), digest("fixture-v1"))
    rng = np.random.default_rng(contract["seed"] + int(seed_error))
    rng_log, events = [], []

    def state():
        return digest(rng.bit_generator.state)

    def inference(obs, role, ordinal):
        before = state()
        generator = np.random.default_rng(7) if model == "cosmos_policy" else rng
        result = generator.normal(size=(k, 7)) + obs
        rng_log.append(dict(group=contract["group_sha256"], role=role, ordinal=ordinal,
                            before=before, after=state()))
        events.append(["native/canonical", result.tolist()])
        return result

    def record(kind, row):
        events.append([kind, {k:v.tolist() if isinstance(v,np.ndarray) else v
                              for k,v in row.items() if k != "rtt_s"}])

    world = World()
    for i in range(warmups):
        inference(world.capture(), "warmup", i+1)
    evaluate(world, lambda o,r:inference(o, "policy", r), record, k=k, p=p, budget=k+2)
    initial = digest(np.random.default_rng(contract["seed"]).bit_generator.state)
    validate_trace(rng_log, contract, initial)
    return digest([rng_log, events]), rng_log


class Restart(unittest.TestCase):
    def test_restarts_and_faults(self):
        for model,k in [("pi05",10), ("gr00t_n16",16), ("cosmos_policy",16)]:
            def run(task,p=50,**kw):
                return cell(model,k,task,p,**kw)
            run(0)
            run(1)
            continuous, log = run(9)
            self.assertEqual(continuous, run(9)[0])
            run(6)
            self.assertEqual(continuous, run(9)[0])
            for warm in (1,3):
                with self.assertRaises(ValueError):
                    run(9,warmups=warm)
            with self.assertRaises(ValueError):
                run(9,seed_error=True)
            self.assertEqual(continuous, run(9)[0])
            for p in (0,10,25):
                other = run(9,p)[1]
                self.assertEqual(other[:4],log[:4])
