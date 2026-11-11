"""Runs offline: python -m unittest discover -s beyond_eval/tests -v"""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from beyond_eval.calibration import Calibration, load_sync_calibration


class CalibrationTest(unittest.TestCase):
    def test_eq5_openvla_chunks(self):
        c = Calibration("baseline", 10, 20, 148.7, (148.7,) * 10)
        self.assertAlmostEqual(c.period_ms(0.10), 223.05)
        self.assertAlmostEqual(c.period_ms(0.25), 111.525)
        self.assertAlmostEqual(c.period_ms(0.50), 55.7625)
        with self.assertRaises(ValueError):
            c.period_ms(0)

    def test_mean_of_episode_maxima_not_global_mean(self):
        with tempfile.TemporaryDirectory() as temporary:
            d = Path(temporary)
            (d / "configuration.json").write_text(json.dumps({"mode": "sync"}))
            with (d / "episodes.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["task_id", "trial"])
                writer.writeheader()
                writer.writerows([{"task_id": 0, "trial": 0}, {"task_id": 0, "trial": 1}])
            with (d / "inference_requests.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["task_id", "trial", "capture_to_finish_ms"])
                writer.writeheader()
                writer.writerows([
                    {"task_id": 0, "trial": 0, "capture_to_finish_ms": 100},
                    {"task_id": 0, "trial": 0, "capture_to_finish_ms": 300},
                    {"task_id": 0, "trial": 1, "capture_to_finish_ms": 500},
                ])
            calibration = load_sync_calibration(d)
            self.assertEqual(calibration.rtt_max_ms, 400)
            self.assertEqual(calibration.request_count, 3)
            (d / "configuration.json").write_text(json.dumps({"mode": "async"}))
            with self.assertRaises(ValueError):
                load_sync_calibration(d)


if __name__ == "__main__":
    unittest.main()
