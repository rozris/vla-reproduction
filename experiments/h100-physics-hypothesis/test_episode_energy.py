"""CPU regressions for power integration and the generated episode boundaries."""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from episode_energy import interval_energy, save_episode_energy
from nvml_energy import EnergySample


def summary(**overrides):
    return SimpleNamespace(**{
        'valid': True, 'errors': [], 'max_allowed_gap_s': .25,
        'gpu_uuid': 'GPU-test', 'backend': 'pynvml',
        'power_semantics': 'averaged board power', **overrides,
    })


class TestEpisodeEnergy(unittest.TestCase):
    def test_interpolated_boundaries(self):
        samples = [EnergySample(i / 20, 10 + 5 * i) for i in range(5)]
        result = interval_energy(samples, [s.timestamp_s for s in samples],
                                 summary(), .025, .175)
        self.assertTrue(result['valid'])
        self.assertAlmostEqual(result['energy_j'], 3.)
        self.assertAlmostEqual(result['mean_power_w'], 20.)
        self.assertAlmostEqual(result['duration_s'], .15)

    def test_invalid_or_uncovered_intervals(self):
        samples = [EnergySample(0, 20), EnergySample(.1, 20)]
        for start, end in [(-.01, .05), (.01, .11), (.05, .05), (float('nan'), .1)]:
            with self.subTest(start=start, end=end):
                result = interval_energy(samples, [0, .1], summary(), start, end)
                self.assertFalse(result['valid'])
                self.assertIsNone(result['energy_j'])
        result = interval_energy(samples, [0, .1], summary(valid=False, errors=['read failed']), 0, .1)
        self.assertFalse(result['valid'])
        self.assertIsNone(result['energy_j'])

    def test_gaps_and_bad_power_fail_closed(self):
        for samples in [
            [EnergySample(0, 20), EnergySample(1, 20)],
            [EnergySample(0, 20), EnergySample(.1, float('nan'))],
        ]:
            result = interval_energy(samples, [s.timestamp_s for s in samples],
                                     summary(), .01, .09)
            self.assertFalse(result['valid'])
            self.assertIsNone(result['energy_j'])

    def test_save_paired_episode_identity_and_refuse_overwrite(self):
        samples = [EnergySample(i / 20, 20) for i in range(5)]
        monitor = SimpleNamespace(stop=summary, samples=samples, _start_time=0)
        condition = dict(task=3, physics_mode='native50', mode='async', overlap=.25)
        episode = dict(trial='7', success='True', host_wall_sec='.1', simulation_sec='1',
                       virtual_episode_sec='2', mean_measured_rtt_ms='30',
                       energy_wall_start_s='.05', energy_wall_end_s='.15')
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(save_episode_energy(folder, monitor, [(condition, [episode])]), (1, True))
            record = json.loads((Path(folder) / 'episode_gpu_energy.jsonl').read_text())
            self.assertEqual((record['task'], record['trial'], record['phase']), (3, '7', 'comparison'))
            self.assertAlmostEqual(record['energy_j'], 2.)
            with (Path(folder) / 'episode_gpu_energy.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 1)
            with self.assertRaises(FileExistsError):
                save_episode_energy(folder, monitor, [(condition, [episode])])

    def test_generated_controller_boundaries_match_host_duration(self):
        from test_physics_study import execute
        episode, _, _ = execute('native50')
        if 'energy_wall_start_s' not in episode:
            self.skipTest('Run preflight with --episode-energy on to instrument the controller')
        start, end = episode['energy_wall_start_s'], episode['energy_wall_end_s']
        self.assertGreater(end, start)
        self.assertAlmostEqual(end - start, episode['host_wall_sec'])
        samples = [EnergySample(start, 20), EnergySample(end, 20)]
        result = interval_energy(samples, [start, end], summary(), start, end)
        self.assertTrue(result['valid'])
        self.assertAlmostEqual(result['energy_j'], 20 * episode['host_wall_sec'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
