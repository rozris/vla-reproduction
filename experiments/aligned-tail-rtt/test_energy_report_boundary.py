"""Report-only throughput tests; no model, GPU, or real receipts."""
from copy import deepcopy
import unittest
from energy_report import METRICS, boundary_metrics, enrich


class EnergyBoundaryReport(unittest.TestCase):
    def fixture(self):
        row = dict(generated=16, W_ns=100_000_000, V_ns=400_000_000, drain_ns=300_000_000)
        trial = dict(received_by_terminal=8, evaluation_start_ns=1_000_000_000,
                     evaluation_end_ns=1_100_000_000, drain_start_ns=1_100_000_000,
                     drain_end_ns=1_400_000_000, inclusive_start_ns=1_000_000_000,
                     inclusive_end_ns=1_400_000_000, generated_per_wall_s=160.0)
        return row,trial

    def test_terminal_drain_uses_matching_windows(self):
        row,trial = self.fixture()
        self.assertEqual(boundary_metrics(row, trial), dict(evaluation_wall_ns=100_000_000,
                         inclusive_wall_ns=400_000_000, received_evaluation_per_wall_s=80.0,
                         generated_inclusive_per_wall_s=40.0))

    def test_missing_or_mismatched_w_never_substitutes_v(self):
        for field in ("inclusive_end_ns","inclusive_start_ns","drain_end_ns"):
            row,trial = self.fixture()
            if field=="drain_end_ns":
                trial[field] += 1  # contradictory observed clocks
            else:
                trial.pop(field)
            out=boundary_metrics(row,trial)
            self.assertEqual(out["received_evaluation_per_wall_s"],80.0)
            self.assertIsNone(out["generated_inclusive_per_wall_s"])
        row,trial = self.fixture()
        trial.pop("evaluation_end_ns")
        self.assertTrue(all(v is None for v in boundary_metrics(row,trial).values()))
        row,trial = self.fixture()
        row["W_ns"] += 1
        self.assertTrue(all(v is None for v in boundary_metrics(row,trial).values()))

    def test_receipt_unchanged_and_legacy_columns_preserved(self):
        row,trial = self.fixture()
        trial = {**dict.fromkeys(METRICS),**trial,"load_session":"test",
                 "evaluation_energy_j":5,"inclusive_energy_j":6}
        frozen = deepcopy(trial)
        row.update(group="g",p=50,task="0",trial="0",audit="PASS",success=True)
        data = dict(trials=[row],tasks=[dict(group="g",p=50,task="0")],summary=[dict(group="g",p=50)])
        coverage = dict(complete=True,planned=1)
        results = {("g",50):{"0/0":{"energy":{"trial":trial,"load":{}}}}}
        enrich(data,coverage,{"g":{"energy":{"mode":"on"}}},results)
        self.assertEqual(trial,frozen)
        self.assertEqual(row["generated_per_wall_s"],160.0)
        self.assertEqual(row["received_evaluation_per_wall_s"],80.0)
        self.assertEqual(row["generated_inclusive_per_wall_s"],40.0)
        self.assertEqual(data["summary"][0]["equal_task_success_generated_inclusive_per_wall_s"],40.0)


if __name__=="__main__":
    unittest.main()
