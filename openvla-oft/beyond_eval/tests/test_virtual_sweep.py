"""Stage6 virtual-event sweep wrapper regression checks (CPU-only)."""
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import overlap_sweep as sweep


class SweepVirtualTests(unittest.TestCase):
    def test_virtual_aggregate_accepts_nonapplicable_wall_deadline(self):
        e = {field: '0' for field in sweep.EPISODE_NUMERIC_FIELDS}
        e.update({'timeline': 'virtual_event', 'mode': 'async', 'success': 'True',
                  'task_id': '0', 'trial': '0', 'task': 'test task',
                  'wall_sec': '7.1', 'simulation_sec': '4.5',
                  'physics_steps': '90', 'physics_step_ms': '50',
                  'control_opportunities': '15', 'stalled_control_opportunities':'2',
                  'virtual_task_sec':'4.5', 'virtual_episode_sec':'4.5',
                  'host_wall_sec':'7.1', 'max_deadline_lateness_ms':'',
                  'physics_deadline_metric_applicable':'False',
                  'missed_physics_deadlines':''})
        r = {'task_id':'0','trial':'0', 'inference_ms':'200',
             'turnaround_ms':'220', 'capture_to_finish_ms':'230'}
        trace = {'task_id':'0','trial':'0', 'source':'hold',
                 'physics_step':'0', 'wall_time_s':'0.2', 'sim_time_s':'0',
                 'staleness_ms':'', 'prediction_to_execution_ms':''}
        result = sweep.summarize([e],[r],[trace], 'libero_spatial',0.1,'0')
        self.assertEqual(result['avg_virtual_task_sec_success'], 4.5)
        self.assertEqual(result['avg_host_wall_sec_success'], 7.1)
        self.assertEqual(result['success_virtual_task_samples'], 1)
        self.assertIsNone(result['avg_max_deadline_lateness_ms'])
        self.assertIsNone(result['deadline_miss_rate_pct'])

    def _calibration_dir(self, tmp: Path, rtt=200):
        base=tmp/'sync'
        base.mkdir()
        cfg = dict(mode='sync', timeline='virtual_event', hold_between='zero_delta',
                   hold_stall='zero_delta', step_budget='control',
                   observation_mode='native_on_request',warmup_inferences=1,
                   sensor_latency_ms=2.0,extra_transport_ms=0.0,stabilize_steps=10,
                   seed=7,suite='libero_spatial',
                   checkpoint='moojink/openvla-7b-oft-finetuned-libero-spatial')
        (base/'configuration.json').write_text(json.dumps(cfg),encoding='utf-8')
        with (base/'episodes.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=('task_id','trial'))
            w.writeheader();w.writerow(dict(task_id=0,trial=0))
        with (base/'inference_requests.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=('task_id','trial','virtual_observation_to_ready_ms'))
            w.writeheader();w.writerow(dict(task_id=0,trial=0,virtual_observation_to_ready_ms=rtt))
        return base

    def _argv(self, base: Path, *extra):
        return ['overlap_sweep.py', '--timeline','virtual_event',
                '--observation-mode','native_on_request','--warmup-inferences','1',
                '--hold-between','zero_delta','--hold-stall','zero_delta',
                '--prefetch-timing','legacy_after_step','--env-step-ms','50',
                '--sensor-latency-ms','2','--no-save-video','--dry-run',
                '--num-tasks','1','--trials','1','--overlaps','0.1','0.25','0.50',
                '--calibrate-from-sync-dir',str(base),*extra]

    def test_dry_run_calibrated_virtual_periods_without_running_gpu(self):
        with tempfile.TemporaryDirectory() as d:
            base=self._calibration_dir(Path(d))
            capture=io.StringIO()
            with patch.object(sys,'argv',self._argv(base)),contextlib.redirect_stdout(capture):
                sweep.main()
            output=capture.getvalue()
            self.assertIn('300.0',output)
            self.assertIn('150.0',output)
            self.assertIn('75.0',output)
            self.assertIn('DRY RUN',output)

    def test_reject_mismatched_sensor_latency(self):
        with tempfile.TemporaryDirectory() as d:
            base=self._calibration_dir(Path(d))
            with patch.object(sys,'argv',self._argv(base,'--sensor-latency-ms','102')):
                with self.assertRaisesRegex(ValueError,'mismatched field sensor_latency_ms'):
                    sweep.main()

    def test_reject_mismatched_episode_horizon_policy(self):
        with tempfile.TemporaryDirectory() as d:
            base = self._calibration_dir(Path(d))
            with patch.object(sys, 'argv', self._argv(base, '--env-horizon-policy', 'truncate')):
                with self.assertRaisesRegex(ValueError, 'mismatched field env_horizon_policy'):
                    sweep.main()

    def test_reject_sub_50ms_calibrated_action_period(self):
        with tempfile.TemporaryDirectory() as d:
            base=self._calibration_dir(Path(d),rtt=100)
            with patch.object(sys,'argv',self._argv(base)):
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(ValueError,'below 50 ms'):
                        sweep.main()


if __name__=='__main__':
    unittest.main()
