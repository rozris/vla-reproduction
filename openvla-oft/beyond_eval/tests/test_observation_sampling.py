"""Pure Python observable toggling tests, independent of MuJoCo installation."""
import unittest
import numpy as np
from beyond_eval.observation_sampling import CameraSampler


class FakeObservable:
    def __init__(self):
        self.enabled = True
    def is_enabled(self): return self.enabled

class FakeEnv:
    def __init__(self):
        self.env = self
        self._observables = {k: FakeObservable() for k in
                             ("agentview_image", "robot0_eye_in_hand_image")}
        self.refresh_calls = 0
    def modify_observable(self, observable_name, attribute, modifier):
        assert attribute == "enabled"
        self._observables[observable_name].enabled = modifier
    def _get_observations(self, force_update=False):
        assert force_update
        self.refresh_calls += 1
        return {key: np.full((2, 2, 3), self.refresh_calls, dtype=np.uint8)
                for key, value in self._observables.items() if value.enabled}

class TestSampler(unittest.TestCase):
    def initial(self):
        return {"agentview_image": np.zeros((2,2,3), dtype=np.uint8),
                "robot0_eye_in_hand_image": np.zeros((2,2,3), dtype=np.uint8),
                "robot0_joint_pos": np.zeros(7)}
    def test_all_ticks_does_not_touch_camera_state(self):
        env=FakeEnv()
        sampler=CameraSampler(env,self.initial(),"all_ticks")
        obs=self.initial()
        self.assertIs(sampler.capture(obs).observation, obs)
        sampler.close()
        self.assertEqual(env.refresh_calls,0)
        self.assertTrue(all(o.enabled for o in env._observables.values()))
    def test_on_request_disables_between_snapshots(self):
        env=FakeEnv()
        sampler=CameraSampler(env,self.initial(),"on_request")
        self.assertTrue(all(not o.enabled for o in env._observables.values()))
        snap=sampler.capture({"robot0_joint_pos":np.zeros(7)})
        self.assertEqual(set(snap.observation), set(env._observables))
        self.assertEqual(env.refresh_calls,1)
        self.assertGreaterEqual(snap.refresh_ms, 0)
        self.assertTrue(all(not o.enabled for o in env._observables.values()))
        sampler.close()
        self.assertTrue(all(o.enabled for o in env._observables.values()))
    def test_camera_state_restored_after_render_error(self):
        class Failing(FakeEnv):
            def _get_observations(self, force_update=False):
                raise RuntimeError("renderer failure")
        env=Failing()
        sampler=CameraSampler(env,self.initial(),"on_request")
        with self.assertRaisesRegex(RuntimeError, "renderer failure"):
            sampler.capture({})
        self.assertTrue(all(not o.enabled for o in env._observables.values()))
        sampler.close()
        self.assertTrue(all(o.enabled for o in env._observables.values()))
    def test_no_camera_keys_fails_closed(self):
        with self.assertRaises(RuntimeError):
            CameraSampler(FakeEnv(),{"robot0_joint_pos":np.zeros(7)},"on_request")

if __name__=="__main__": unittest.main()

# These tests intentionally do not assume any particular GPU renderer is
# installed; the real equivalence check lives in verify_observation_equivalence.
