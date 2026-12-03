"""Numerical contract at completion, ready, install, apply and terminal boundaries."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from audit import audit, read_csv
from evaluate import evaluate


class ClockFixture:
    last_ticks = 25

    def __init__(self, success_at=None):
        self.applied = []
        self.success_at = success_at

    def elapsed(self):
        return len(self.applied) * 0.05

    def integration(self):
        return np.asarray([self.elapsed()])

    def telemetry(self):
        return {"p": self.elapsed()}

    def capture(self):
        return {"observation": self.integration()}

    def step(self, action):
        self.applied.append(action)
        return len(self.applied) == self.success_at


def scripted(obs, rid):
    # Each individual policy action has an identifiable and distinct value.
    chunk = np.full((8, 7), rid / 100.0)
    chunk[:, 0] = np.arange(8) / 10.0
    return chunk, chunk.copy(), 0.0, "scripted"


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name) / "trace"

    def run_trace(self, p, limit, latency, **options):
        world = ClockFixture(options.pop("success_at", None))

        def predict(obs, rid):
            raw, values, _, ref = scripted(obs, rid)
            return raw, values, latency(rid), ref

        ep = evaluate(world, predict, self.folder, p=p, limit=limit, mode="measured", **options)
        audit(self.folder, p, limit)
        return ep, read_csv(self.folder / "inference_requests.csv"), world

    def test_reference_boundaries(self):
        cases = [
            (0, 0, 400, 400),
            (10, 0, 350, 400),
            (10, 125, 350, 475),
            (25, 125, 300, 425),
            (50, 125, 200, 400),
            (50, 200, 200, 400),
            (50, 237, 200, 437),
            (50, 250, 200, 450),
        ]
        for p, r, request, start in cases:
            with self.subTest(p=p, r=r):
                self.folder = self.folder.parent / f"p{p}r{r}"
                _, req, world = self.run_trace(p, 16, lambda i: 0 if i == 1 else r / 1000)
                self.assertAlmostEqual(float(req[0]["first_apply_s"]), 0)
                self.assertAlmostEqual(float(req[1]["request_virtual_s"]) * 1000, request)
                self.assertAlmostEqual(float(req[1]["ready_virtual_s"]) * 1000, request + r)
                self.assertAlmostEqual(float(req[1]["first_apply_s"]) * 1000, start)
                acts = read_csv(self.folder / "action_trace.csv")
                self.assertAlmostEqual(float(acts[8]["physics_start_s"]), 0.4)
                np.testing.assert_array_equal(
                    world.applied, np.vstack([scripted({}, i)[1] for i in (1, 2)])
                )

    def test_tail_and_elapsed(self):
        ep, req, _ = self.run_trace(50, 16, lambda _: 0.25)
        self.assertEqual([int(r["used"]) for r in req], [8, 8, 0])
        for key, expected in dict(
            physics_elapsed_sec=0.8,
            elapsed_virtual_sec=1.1,
            exposed_wait_sec=0.3,
            task_time_sum_sec=1.55,
            hidden_rtt_before_terminal_sec=0.4,
            unrealized_rtt_after_terminal_sec=0.05,
        ).items():
            self.assertAlmostEqual(ep[key], expected)

    def test_success_takes_priority_over_prefetch(self):
        ep, req, _ = self.run_trace(50, 220, lambda _: 0.125, success_at=4)
        self.assertEqual(len(req), 1)
        self.assertTrue(ep["success"])
        self.assertAlmostEqual(float(req[0]["first_apply_s"]), 0.125)
        self.assertAlmostEqual(ep["successful_physics_sec"], 0.2)

    def test_long_stalls_do_not_consume_budget(self):
        ep, req, _ = self.run_trace(0, 220, lambda _: 120.0)
        self.assertEqual(ep["policy_actions"], 220)
        self.assertAlmostEqual(ep["physics_elapsed_sec"], 11)
        self.assertEqual(int(req[-1]["unused"]), 4)

    def test_zero_equals_fixed_zero(self):
        for mode in ("zero", "fixed"):
            folder = self.folder.parent / mode
            evaluate(
                ClockFixture(),
                scripted,
                folder,
                p=10,
                limit=16,
                mode=mode,
                fixed_ms=0 if mode == "fixed" else None,
            )
        for file in ("events.jsonl", "action_trace.csv", "inference_requests.csv"):
            self.assertEqual(
                (self.folder.parent / "zero" / file).read_bytes(),
                (self.folder.parent / "fixed" / file).read_bytes(),
            )

    def test_bad_rtt(self):
        for value in (-0.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                evaluate(ClockFixture(), scripted, self.folder, p=50, mode="fixed", fixed_ms=value)
        self.assertFalse(self.folder.exists())

    def test_bad_predictions_record_invalid(self):
        for i, fail in enumerate(("shape", "nan", "timeout", "rtt")):

            def predict(obs, rid):
                if fail == "timeout":
                    raise TimeoutError("deadline")
                raw, values, ms, ref = scripted(obs, rid)
                if fail == "shape":
                    values = values[:7]
                if fail == "nan":
                    raw[0, 0] = np.nan
                return raw, values, np.inf if fail == "rtt" else ms, ref

            folder = self.folder.parent / str(i)
            with self.assertRaises((TimeoutError, ValueError)):
                evaluate(ClockFixture(), predict, folder, p=25)
            (ep,) = read_csv(folder / "episodes.csv")
            self.assertEqual((ep["valid"], ep["success"]), ("False", ""))

    def test_environment_error_and_audit_tamper(self):
        class Ended(ClockFixture):
            def step(self, action):
                raise RuntimeError("unexpected environment horizon")

        with self.assertRaisesRegex(RuntimeError, "horizon"):
            evaluate(Ended(), scripted, self.folder, p=0)
        self.folder = self.folder.parent / "tampered"
        self.run_trace(50, 9, lambda _: 0.0)
        rows = read_csv(self.folder / "action_trace.csv")
        rows[8]["start_s"] = ".45"
        with (self.folder / "action_trace.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        with self.assertRaises(ValueError):
            audit(self.folder, 50, 9)


if __name__ == "__main__":
    unittest.main()
