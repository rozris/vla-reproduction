import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from engine import evaluate, write_json
from evidence import audit


class World:
    def __init__(self, end=None, done_at=None):
        self.x = 0.0
        self.n = 0
        self.end = end
        self.done_at = done_at
        self.core = SimpleNamespace(done=False, action_spec=(-np.ones(7), np.ones(7)))
        self.last_ticks = 25

    def step(self, a):
        self.n += 1
        self.x += a[0]
        self.core.done = self.n == self.done_at
        return self.n == self.end

    def capture(self):
        return {"x": np.array([self.x])}

    def elapsed(self):
        return self.n * 0.05

    def telemetry(self):
        return {"x": self.x}


def predict(obs):
    a = np.ones((8, 7)) * 0.25
    a[:, 0] = np.arange(8) * 0.01 + obs["x"][0] * 0.001
    return a, a.copy(), 0.0, "scripted"


class Tests(unittest.TestCase):
    def case(self, root, p=50, n=17, mode="oracle", d=0.0, end=None, shadow_end=None, done_at=None, frame=None):
        root.mkdir()
        c = dict(fixture=True, p=p, predictor=mode, delta=d, budget=n)
        write_json(root / "configuration.json", c)

        def sync(a, b):
            b.x, b.n = a.x, a.n

        with patch("engine.synchronize", sync), patch("engine.state", lambda w: w.capture()):
            result = evaluate(
                World(end),
                World(end if mode == "oracle" else shadow_end, done_at),
                predict,
                root,
                predictor=mode,
                p=p,
                delta=d,
                budget=n,
                frame=frame,
            )
        audit(root)
        return result

    def test_boundaries(self):
        with TemporaryDirectory() as tmp:
            for p, L in ((0, 0), (10, 1), (25, 2), (50, 4)):
                for n in (1, 4, 5, 8, 9, 12, 16, 17, 220):
                    res = self.case(Path(tmp) / f"{p}-{n}", p, n)
                    self.assertEqual(res["issued"], (n + 7) // 8)
                    self.assertEqual(res["shadow_steps"], L * ((n - 1) // 8))

    def test_gain_clipping_and_zero_horizon(self):
        def saturated(obs):
            raw = np.tile([0.95, -0.95, 0.2, -0.3, 0.4, -0.5, 1.0], (8, 1))
            return raw, raw.copy(), 0.0, "scripted"

        with TemporaryDirectory() as tmp, patch(__name__ + ".predict", saturated):
            for p in (0, 50):
                root = Path(tmp) / str(p)
                res = self.case(root, p=p, mode="gain_mismatch", d=0.25)
                steps = [json.loads(s) for s in (root / "events.jsonl").read_text().splitlines()]
                shadow = [s for s in steps if s["kind"] == "shadow_step"]
                self.assertEqual(len(shadow), 8 if p else 0)
                for event in shadow:
                    self.assertEqual(event["clipped"], [0, 1])
                    np.testing.assert_array_equal(
                        event["command"], [1.0, -1.0, 0.25, -0.3, 0.4, -0.5, 1.0]
                    )
                self.assertEqual(res["applied"], 17)

    def test_success_and_unavailable(self):
        with TemporaryDirectory() as tmp:
            r = Path(tmp)
            for n in (4, 6, 8, 11):
                self.assertEqual(self.case(r / str(n), end=n)["reason"], "success")
            for success, reason in [(None, "prediction_unavailable"), (8, "success")]:
                self.assertEqual(
                    self.case(r / reason, mode="gain_mismatch", d=0.1, end=success, done_at=6)[
                        "reason"
                    ],
                    reason,
                )
            self.assertEqual(
                self.case(r / "shadow-success", mode="gain_mismatch", d=-0.1, shadow_end=6)[
                    "reason"
                ],
                "policy_budget",
            )

    def test_oracle_rng_only_divergence(self):
        import random
        from shadow import isolated_rng, rng

        with TemporaryDirectory() as tmp, isolated_rng(rng()):
            for key, consume in [("python_rng", random.random), ("numpy_rng", np.random.random)]:
                root = Path(tmp) / key
                with self.assertRaisesRegex(ValueError, f"oracle differs at 8: {key}$"):
                    self.case(root, n=9, frame=lambda w: consume() if w.n == 7 else None)
                events = [json.loads(s) for s in (root / "events.jsonl").read_text().splitlines()]
                mismatch = events[-1]["matches"]
                self.assertEqual([k for k in mismatch if not mismatch[k]], [key])
                probe = next(e for e in events if e["kind"] == "rng_probe" and
                             e["operation"] == "video_capture" and e["n"] == 7)
                self.assertNotEqual(probe["before"][key], probe["after"][key])
                for side in ("before", "after"):
                    self.assertTrue(list((root / "rng-states").glob(probe[side][key] + ".*")))

    def test_action_event_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "episode"
            self.case(root, mode="fifo", p=50, n=9)
            path = root / "events.jsonl"
            original = path.read_text().splitlines()
            for moved, before, error in [
                (("action_end", 1), ("action_begin", 0), "action begin/end order"),
                (("action_end", 9), ("action_begin", 8), "action begin/end order"),
                (("install", 8), ("action_end", 8), "previous chunk end/install order"),
            ]:
                with self.subTest(moved=moved, before=before):
                    rows = [json.loads(line) for line in original]
                    slots = [(e["seq"], e["host_ns"]) for e in rows]

                    def position(key):
                        return next(i for i, e in enumerate(rows) if (e["kind"], e["n"]) == key)

                    event = rows.pop(position(moved))
                    rows.insert(position(before), event)
                    # Preserve a valid global timeline so only the semantic ordering is wrong.
                    for row, (seq, host_ns) in zip(rows, slots):
                        row.update(seq=seq, host_ns=host_ns)
                    path.write_text("".join(json.dumps(e) + "\n" for e in rows))
                    with self.assertRaisesRegex(ValueError, error):
                        audit(root)

    def test_corruption(self):
        with TemporaryDirectory() as tmp:
            for fault in ("oracle", "oracle_state", "sign", "origin", "order", "rng", "gain", "main", "skip"):
                root = Path(tmp) / fault
                self.case(
                    root,
                    mode="oracle" if fault in ("oracle","oracle_state") else "gain_mismatch",
                    d=0.0 if fault in ("oracle","oracle_state") else -0.25,
                )
                path = root / "events.jsonl"
                rows = [json.loads(x) for x in path.read_text().splitlines()]

                def ev(kind):
                    return next(e for e in rows if e["kind"] == kind and e["n"] >= 4)

                if fault in ("oracle","oracle_state"):
                    target = root / ("true-5.npz" if fault=="oracle" else "true-state-5.npz")
                    np.savez(target, x=np.array([1e-16]))
                    pins = json.loads((root / "checksums.json").read_text())
                    pins[target.stem] = hashlib.sha256(target.read_bytes()).hexdigest()
                    (root / "checksums.json").write_text(json.dumps(pins))
                elif fault == "sign":
                    ev("shadow_step")["command"][0] *= -1
                elif fault == "origin":
                    ev("model_request")["origin"] = "true-8"
                elif fault == "order":
                    ev("receipt")["host_ns"] += 10**16
                elif fault == "rng":
                    ev("source_unchanged")["rng_after"] = "modified"
                elif fault == "gain":
                    ev("forecast_trigger")["delta"] += 0.2
                elif fault == "main":
                    ev("action_end")["ticks"] += 1
                else:
                    ev("action_begin")["index"] = 8
                path.write_text("".join(json.dumps(e) + "\n" for e in rows))
                with self.assertRaises(ValueError):
                    audit(root)
