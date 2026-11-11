"""Integration of request-triggered camera refresh with the existing controller."""
from __future__ import annotations
import sys
import tempfile
import types
import unittest
from concurrent.futures import Future
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
from beyond_eval.policy_types import Prediction


class Observable:
    def __init__(self,sensor=None):
        self.enabled=True
        self._sensor = sensor
    def is_enabled(self): return self.enabled


class Env:
    control_timestep=.002
    def __init__(self):
        self.env=self
        self.ticks=0
        self.snapshots=0
        self.step_with_camera=0
        self.real_renders=0
        def make_sensor():
            def sensor(_obs_cache):
                self.real_renders+=1
                return np.full((2,2,3),self.ticks,dtype=np.uint8)
            return sensor
        self._observables={"agentview_image":Observable(make_sensor()),
                           "robot0_eye_in_hand_image":Observable(make_sensor())}
    def reset(self): self.ticks=0
    def _obs(self):
        d={"state": self.ticks}
        if all(x.enabled for x in self._observables.values()):
            d.update({k:o._sensor({}) for k,o in self._observables.items()})
        return d
    def set_init_state(self,_): return self._obs()
    def step(self,action):
        self.ticks+=1
        if all(x.enabled for x in self._observables.values()): self.step_with_camera+=1
        return self._obs(),0,False,{}
    def modify_observable(self,observable_name,attribute,modifier):
        assert attribute=="enabled"
        self._observables[observable_name].enabled=modifier
    def _get_observations(self,force_update=False):
        assert force_update
        self.snapshots+=1
        return self._obs()


class Worker:
    def __init__(self): self.i=0
    def submit(self, observation, description, captured_at):
        assert "agentview_image" in observation
        assert "robot0_eye_in_hand_image" in observation
        self.i+=1
        f=Future()
        t=perf_counter()
        f.set_result(Prediction(np.tile([0,0,0,0,0,0,-1],(8,1)),captured_at,t,t,t,self.i))
        return f


class TestCameraController(unittest.TestCase):
    def test_on_request_fewer_frames_and_same_physics(self):
        libero_utils=types.ModuleType("experiments.robot.libero.libero_utils")
        libero_utils.get_libero_dummy_action=lambda family:[0]*7
        libero_utils.get_libero_image=lambda obs:obs["agentview_image"]
        eval_utils=types.ModuleType("experiments.robot.libero.run_libero_eval")
        eval_utils.prepare_observation=lambda obs,size:(obs,None)
        eval_utils.process_action=lambda action,family:np.asarray(action)
        inference_stub=types.ModuleType("beyond_eval.inference_worker")
        inference_stub.InferenceWorker=Worker
        with patch.dict(sys.modules,{
            "experiments.robot.libero.libero_utils":libero_utils,
            "experiments.robot.libero.run_libero_eval":eval_utils,
            "beyond_eval.inference_worker":inference_stub,
        }):
            # Imported from the mocked external dependencies in an isolated
            # module object; avoid accidental stale mocks from other tests.
            from beyond_eval import mujoco_controller as ctl
            env=Env()
            with tempfile.TemporaryDirectory() as root:
                settings=ctl.EpisodeSettings("async",.25, .008*1000,8,12,0,False,Path(root),
                                             observation_mode="on_request")
                result,req,trace=ctl.run_episode(env,np.zeros(2),"fake",
                        types.SimpleNamespace(model_family="openvla"), Worker(),64,
                        settings,Path(root)/"ignore.mp4")
        self.assertEqual(result["observation_mode"],"on_request")
        self.assertEqual(result["control_opportunities"],12)
        self.assertEqual(len(trace),12)
        self.assertGreater(result["physics_steps"],12)
        self.assertEqual(env.step_with_camera,0)
        self.assertGreater(env.snapshots,0)
        self.assertEqual(env.snapshots,result["camera_refresh_calls"])
        self.assertTrue(all(o.enabled for o in env._observables.values()))
        self.assertTrue(all("observation_physics_step" in r for r in req))
        self.assertTrue(all("camera_refresh_ms" in r for r in req))
        self.assertTrue(any(r["observation_physics_step"]>0 for r in req))


    def test_native_on_request_samples_inside_env_step(self):
        libero_utils = types.ModuleType("experiments.robot.libero.libero_utils")
        libero_utils.get_libero_dummy_action = lambda family: [0] * 7
        libero_utils.get_libero_image = lambda obs: obs["agentview_image"]
        eval_utils = types.ModuleType("experiments.robot.libero.run_libero_eval")
        eval_utils.prepare_observation = lambda obs, size: (obs, None)
        eval_utils.process_action = lambda action, family: np.asarray(action)
        inference_stub = types.ModuleType("beyond_eval.inference_worker")
        inference_stub.InferenceWorker = Worker
        with patch.dict(sys.modules, {
            "experiments.robot.libero.libero_utils": libero_utils,
            "experiments.robot.libero.run_libero_eval": eval_utils,
            "beyond_eval.inference_worker": inference_stub,
        }):
            from beyond_eval import mujoco_controller as ctl
            env = Env()
            with tempfile.TemporaryDirectory() as root:
                settings = ctl.EpisodeSettings("async", .25, 8., 8, 12, 0,
                                                False, Path(root),
                                                observation_mode="native_on_request")
                result, requests, trace = ctl.run_episode(
                    env, np.zeros(2), "fake",
                    types.SimpleNamespace(model_family="openvla"),
                    Worker(), 64, settings, Path(root) / "unused.mp4")
        self.assertEqual(result["observation_mode"], "native_on_request")
        self.assertEqual(result["control_opportunities"], 12)
        self.assertEqual(env.snapshots, 0, "No force_update should occur")
        self.assertEqual(env.real_renders - 2, 2 * result["camera_refresh_calls"])
        self.assertGreater(env.step_with_camera, 0)
        self.assertLess(env.real_renders, 2 * result["physics_steps"])
        self.assertTrue(all(ob.enabled for ob in env._observables.values()))
        self.assertTrue(all("observation_sim_s" in r for r in requests))

if __name__=="__main__":unittest.main()
