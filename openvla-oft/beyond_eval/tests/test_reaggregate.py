import csv
import json
import tempfile
import unittest
from pathlib import Path

from beyond_eval.reaggregate_results import load_experiment, summarize


def csv_file(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def batch(path, trials=3, completed=3):
    path.mkdir(parents=True)
    (path / 'configuration.json').write_text(json.dumps(dict(
        suite='libero_spatial', timeline='virtual_event', trials=trials, num_tasks=1, task_id=0)))
    csv_file(path / 'episodes.csv', [dict(task_id='0', trial=str(i), overlap=.1,
             success=True, virtual_task_sec=10+i, wall_sec=1000) for i in range(completed)])
    (path / 'virtual_timing_audit.json').write_text(json.dumps(dict(
        pass_=True, stats=dict(episodes=trials))).replace('"pass_"', '"pass"'))


class ReaggregateTests(unittest.TestCase):
    def test_index_selects_only_requested_trials_from_reused_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source/overlaps/libero_spatial/overlap_10pct/task_00'
            batch(source)
            pilot = root / 'pilot'
            pilot.mkdir()
            csv_file(pilot / 'pilot_episodes_index.csv', [dict(
                source_dir=str(source), task_id='0', trial='0', suite='libero_spatial', overlap=.1)])
            rows, hashes, excluded = load_experiment(pilot)
            self.assertEqual(len(rows), 1)
            self.assertTrue(hashes)
            self.assertFalse(excluded)
            table, _, _ = summarize(rows)
            self.assertTrue(all(r['successful_robot_sec_task_equal'] == 10 for r in table))

    def test_incomplete_batch_is_excluded_even_with_saved_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'experiment'
            batch(root / 'overlaps/libero_spatial/overlap_10pct/task_00', completed=2)
            rows, _, exclusions = load_experiment(root)
            self.assertFalse(rows)
            self.assertEqual(len(exclusions), 1)

    def test_relocated_original_host_paths_resolve_locally(self):
        from beyond_eval.reaggregate_results import resolve_source
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(resolve_source('/old/machine/openvla-oft/beyond_eval/results/a/b', root), root / 'a/b')
            with self.assertRaisesRegex(ValueError, 'outside'):
                resolve_source(root / '../escape', root)
