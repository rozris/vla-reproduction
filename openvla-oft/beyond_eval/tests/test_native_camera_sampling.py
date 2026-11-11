"""Unit tests for sensor-phase-preserving on-request acquisition."""
import unittest
import numpy as np
from beyond_eval.observation_sampling import CameraSampler


class Sensor:
    def __init__(self, sensor):
        self.enabled = True
        self._sensor = sensor
    def is_enabled(self):
        return self.enabled


class FakeEnv:
    def __init__(self):
        self.env = self
        self.step_number = 0
        self.camera_steps = 0
        self.real_renders = 0
        def make_sensor():
            def sensor(_obs_cache):
                self.real_renders += 1
                return np.full((2, 2, 3), self.step_number, dtype=np.uint8)
            return sensor
        self._observables = {n: Sensor(make_sensor()) for n in
                             ("agentview_image", "robot0_eye_in_hand_image")}
        self.force_calls = 0
        self.restored_states = []
    def modify_observable(self, observable_name, attribute, modifier):
        assert attribute == "enabled"
        self._observables[observable_name].enabled = modifier
    def step(self, action):
        self.step_number += 1
        obs = {"robot0_joint_pos": np.array([float(self.step_number)])}
        if all(s.enabled for s in self._observables.values()):
            self.camera_steps += 1
            obs.update({k: s._sensor({}) for k,s in self._observables.items()})
        return obs, 0, False, {}
    def _get_observations(self, force_update=False):
        self.force_calls += 1
        return {k: np.zeros((2, 2, 3), np.uint8) for k in self._observables}


class NativeCameraTests(unittest.TestCase):
    def make_sampler(self):
        env = FakeEnv()
        sampler = CameraSampler(env, {k: np.zeros((2, 2, 3), np.uint8)
                                      for k in env._observables}, "native_on_request")
        return env, sampler

    def test_native_capture_uses_step_observation_not_forced_refresh(self):
        env, sampler = self.make_sampler()
        try:
            for step in range(10):
                due = step in (0, 4, 9)
                sampler.prepare_step(due)
                try:
                    observation, _, _, _ = env.step([0] * 7)
                finally:
                    sampler.finish_step()
                if due:
                    snapshot = sampler.capture(observation)
                    self.assertEqual(int(snapshot.observation['agentview_image'][0, 0, 0]), step + 1)
                    self.assertEqual(snapshot.observation['robot0_joint_pos'][0], step + 1)
                    self.assertEqual(snapshot.refresh_ms, 0)
                else:
                    self.assertEqual(int(observation['agentview_image'][0, 0, 0]), 0)
                self.assertTrue(all(o.is_enabled() for o in env._observables.values()))
            self.assertEqual(env.camera_steps, 10)  # native clocks never disabled
            self.assertEqual(env.real_renders, 6)   # two cameras x three requests
            self.assertEqual(env.force_calls, 0)
        finally:
            sampler.close()
        self.assertTrue(all(o.is_enabled() for o in env._observables.values()))

    def test_cannot_capture_unarmed_step(self):
        env, sampler = self.make_sampler()
        try:
            sampler.prepare_step(False)
            observation, _, _, _ = env.step([0] * 7)
            sampler.finish_step()
            with self.assertRaisesRegex(RuntimeError, "not enabled"):
                sampler.capture(observation)
        finally:
            sampler.close()

    def test_restores_cameras_when_step_fails(self):
        env, sampler = self.make_sampler()
        try:
            sampler.prepare_step(True)
            with self.assertRaisesRegex(ValueError, 'injected step failure'):
                try:
                    raise ValueError('injected step failure')
                finally:
                    sampler.finish_step()
            self.assertTrue(all(o.is_enabled() for o in env._observables.values()))
        finally:
            sampler.close()
        self.assertTrue(all(o.is_enabled() for o in env._observables.values()))


if __name__ == '__main__':
    unittest.main()
