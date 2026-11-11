import csv
import json
import tempfile
import unittest
from pathlib import Path

from beyond_eval.evaluate_reproduction import load_run


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class EvaluateTimebaseTests(unittest.TestCase):
    def test_virtual_robot_time_and_host_time_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'configuration.json').write_text(json.dumps(dict(
                mode='async', timeline='virtual_event', control_period_ms=100)))
            write_csv(root / 'episodes.csv', [dict(
                task_id=0, trial=0, success=True, timeline='virtual_event', overlap=.25,
                wall_sec=99, virtual_task_sec=.2, simulation_sec=.2, physics_steps=4,
                physics_step_ms=50, control_opportunities=2, policy_actions=2,
                stalled_control_opportunities=0)])
            write_csv(root / 'inference_requests.csv', [dict(task_id=0, trial=0, request_id=1)])
            write_csv(root / 'action_trace.csv', [dict(
                task_id=0, trial=0, source='policy', request_id=1,
                staleness_ms=20, sim_time_s=i*.1, wall_time_s=i*10.) for i in range(2)])
            result = load_run(root)
        self.assertEqual(result['mean_successful_robot_sec_task_equal'], .2)
        self.assertEqual(result['mean_successful_episode_wall_sec_task_equal'], 99)
        self.assertEqual(result['control_interval_robot_mean_ms'], 100)
        self.assertEqual(result['control_interval_robot_abs_error_pct'], 0)
        self.assertGreater(result['control_interval_wall_abs_error_pct'], 100)
        self.assertEqual(result['robot_timebase'], 'virtual')
