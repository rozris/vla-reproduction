import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from evaluate import evaluate
from audit import audit, read_csv
from test_scheduler import ClockFixture, scripted


class AlignmentTests(unittest.TestCase):
    def trace(self, folder, n, success_at=None):
        world = ClockFixture(success_at)
        ep = evaluate(world, scripted, folder, p=50, policy="aligned_tail", limit=n)
        audit(folder, 50, n)
        return ep, world.applied

    def test_terminal_and_original_indices(self):
        for n in (1, 3, 4, 5, 8, 9, 10, 12, 15, 16, 17, 220):
            with self.subTest(n=n), TemporaryDirectory() as tmp:
                folder = Path(tmp) / "trace"
                ep, values = self.trace(folder, n)
                expected = []
                for rid in range(1, 56):
                    expected.extend(scripted({}, rid)[1][0 if rid == 1 else 4 :])
                np.testing.assert_array_equal(values, expected[:n])
                rows = read_csv(folder / "inference_requests.csv")
                self.assertEqual([int(r["capture_count"]) for r in rows], list(range(0, n, 4)))
                if n == 220:
                    self.assertEqual(
                        [
                            ep[k]
                            for k in (
                                "issued_requests",
                                "install_count",
                                "alignment_skipped",
                                "terminal_unused",
                            )
                        ],
                        [55, 54, 212, 8],
                    )
                    self.assertAlmostEqual(ep["elapsed_virtual_sec"], 11.0)
                if n == 16:
                    self.assertEqual([int(r["used"]) for r in rows], [8, 4, 4, 0])
                    ages = [
                        float(r["physical_staleness_s"])
                        for r in read_csv(folder / "action_trace.csv")[8:]
                    ]
                    self.assertAlmostEqual(np.mean(ages), 0.275)

    def test_success_priority(self):
        for at in (4, 8, 10, 12, 16):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp) / "trace"
                ep, _ = self.trace(folder, 220, at)
                self.assertEqual(ep["termination_reason"], "success")
                self.assertEqual(ep["policy_actions"], at)

    def test_rejects_other_interventions(self):
        for args in (
            dict(p=25),
            dict(p=50, mode="fixed", fixed_ms=0),
            dict(p=50, mode="measured"),
            dict(p=50, suite="libero_goal"),
        ):
            with self.assertRaises(ValueError):
                evaluate(ClockFixture(), scripted, Path("unused"), policy="aligned_tail", **args)

    def test_corruption(self):
        for fault in ("skip", "physics", "B1", "duplicate", "postterminal", "npz"):
            with self.subTest(fault=fault), TemporaryDirectory() as tmp:
                folder = Path(tmp) / "trace"
                self.trace(folder, 16)
                if fault == "npz":
                    with (folder / "actions/0002.npz").open("ab") as f:
                        f.write(b"tamper")
                elif fault in ("duplicate", "postterminal"):
                    path = folder / "events.jsonl"
                    lines = path.read_text().splitlines()
                    lines.insert(5 if fault == "duplicate" else len(lines), lines[2])
                    path.write_text("\n".join(lines) + "\n")
                else:
                    path = folder / (
                        "inference_requests.csv" if fault == "skip" else "action_trace.csv"
                    )
                    rows = read_csv(path)
                    index, column, value = {
                        "skip": (1, "alignment_skipped", "3"),
                        "physics": (8, "physics_start_s", ".6"),
                        "B1": (8, "action_index", "1"),
                    }[fault]
                    rows[index][column] = value
                    with path.open("w", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=rows[0])
                        writer.writeheader()
                        writer.writerows(rows)
                with self.assertRaises(ValueError):
                    audit(folder, 50, 16)
