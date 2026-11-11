"""Pure-Python episode horizon boundary checks."""
import unittest
from types import SimpleNamespace
from beyond_eval.episode_horizon import required_environment_steps, managed_episode_horizon


class Environment:
    def __init__(self, horizon):
        self.env = self
        self.horizon = horizon
        self.control_timestep = .05


class TestEpisodeHorizon(unittest.TestCase):
    def test_full_220_control_slots_at_300ms_require_over_1000_steps(self):
        required = required_environment_steps(budget='control', max_steps=220,
                                              period_s=.3, environment_dt_s=.05,
                                              stabilize_steps=10)
        self.assertEqual(required, 1325)
        env = Environment(1000)
        cfg = SimpleNamespace(step_budget='control', max_action_steps=220,
                              period_ms=300, stabilize_steps=10,
                              env_horizon_policy='extend')
        with managed_episode_horizon(env, cfg) as report:
            self.assertEqual(env.horizon, 1326)
            self.assertTrue(report['env_horizon_extended'])
        self.assertEqual(env.horizon, 1000)

    def test_truncate_keeps_original(self):
        env = Environment(1000)
        cfg = SimpleNamespace(step_budget='control', max_action_steps=220,
                              period_ms=300, stabilize_steps=10,
                              env_horizon_policy='truncate')
        with managed_episode_horizon(env, cfg) as report:
            self.assertEqual(env.horizon, 1000)
            self.assertFalse(report['env_horizon_extended'])
        self.assertEqual(env.horizon, 1000)

    def test_restores_horizon_even_when_episode_crashes(self):
        env = Environment(5)
        cfg = SimpleNamespace(step_budget='control', max_action_steps=10,
                              period_ms=100, stabilize_steps=0,
                              env_horizon_policy='extend')
        with self.assertRaisesRegex(RuntimeError, 'simulated failure'):
            with managed_episode_horizon(env, cfg):
                self.assertGreater(env.horizon, 5)
                raise RuntimeError('simulated failure')
        self.assertEqual(env.horizon, 5)

    def test_environment_step_budget_counts_actual_environment_updates(self):
        self.assertEqual(required_environment_steps(budget='env', max_steps=220,
                         period_s=.3, environment_dt_s=.05, stabilize_steps=10), 230)

if __name__ == '__main__':
    unittest.main()
