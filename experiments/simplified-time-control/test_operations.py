"""CPU tests of publication, aggregation and lab GPU ownership rules."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evaluate import csv_file, json_file
import launch
from summarize import summarize


class Operations(unittest.TestCase):
    def test_unauthorized_execution_before_gpu_or_output(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            args = SimpleNamespace(output=output, gpu_authorized=False)
            with self.assertRaisesRegex(ValueError, "allocation"):
                launch.execute(args, {})
            self.assertFalse(output.exists())

    def test_idle_resets_and_foreign_compute_aborts(self):
        core = Mock()
        # Ten uninterrupted seconds. A busy sample resets the interval.
        core.gpu_state.side_effect = [(0, set()), (3, set()), (0, set()), (0, set()), (0, set())]
        with (
            patch.object(launch.time, "sleep"),
            patch.object(launch.time, "monotonic", side_effect=[0, 0, 4, 4, 13, 14]),
        ):
            launch.idle(core)
        self.assertEqual(core.gpu_state.call_count, 5)
        core.gpu_state.side_effect = None
        core.gpu_state.return_value = (10, {200, 201, 500})
        with self.assertRaisesRegex(RuntimeError, "500"):
            launch.monitor(core, [SimpleNamespace(pid=200), SimpleNamespace(pid=201)])

    def test_task_equal_missing_and_no_success(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            plan = dict(
                schema="simplified-native50-v1",
                tasks=[0, 6],
                trials=2,
                overlaps=[0, 50],
                rtt_mode="zero",
                fixed_ms=None,
            )
            json_file(root / "plan.json", plan)
            # Three of four p0 trials complete. Task 0 SR=0.5, task 6 SR=1.
            for task, trial, won, sec in [(0, 0, True, 3), (0, 1, False, 11), (6, 0, True, 9)]:
                name = f"task{task}-trial{trial}-p0"
                folder = root / name
                (folder / "trace").mkdir(parents=True)
                json_file(root / (name + ".json"), dict(episode=name))
                json_file(
                    folder / "configuration.json",
                    dict(
                        policy_metadata={},
                        task_id=task,
                        trial=trial,
                        overlap_pct=0,
                        virtual_rtt_mode="zero",
                        fixed_rtt_ms=None,
                    ),
                )
                json_file(folder / "trace/timing_audit.json", dict(passed=True))
                csv_file(
                    folder / "trace/episodes.csv",
                    [
                        dict(
                            success=won,
                            valid=True,
                            task_time_sum_sec=sec,
                            elapsed_virtual_sec=sec,
                            physics_elapsed_sec=sec,
                            host_wall_sec=sec,
                        )
                    ],
                )
            result = summarize(root)
            self.assertFalse(result["complete"])
            self.assertEqual(len(result["missing"]), 5)
            first, absent = result["by_overlap"]
            self.assertEqual(first["task_equal_success_rate"], 0.75)
            self.assertEqual(first["success_only_task_equal_sec"]["elapsed_virtual_sec"], 6)
            self.assertIsNone(absent["success_only_task_equal_sec"]["task_time_sum_sec"])
            config = folder / "configuration.json"
            data = json.loads(config.read_text())
            data["policy_metadata"]["synthetic_fixture"] = True
            config.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "identity"):
                summarize(root)


if __name__ == "__main__":
    unittest.main()
