"""Offline integration of three timelines against a tiny mock environment."""
import sys
import tempfile
import types
import unittest
from concurrent.futures import Future
from pathlib import Path
from time import perf_counter, sleep
from unittest.mock import patch
import numpy as np
from beyond_eval.policy_types import Prediction

class TinySlowEnv:
    control_timestep = 0.002
    def __init__(self, step_delay=0):
        self.env = self
        self.ticks = 0
        self.actions = []
        self.delay = step_delay
    def reset(self):
        self.ticks = 0
        self.actions = []
    def set_init_state(self, _):
        return {"state":0}
    def step(self, action):
        if self.delay: sleep(self.delay)
        self.actions.append(action)
        self.ticks += 1
        return {"state":self.ticks}, 0, False, {}

class ImmediateWorker:
    def __init__(self): self.id = 0
    def submit(self, observation, task_description, captured_at):
        self.id += 1
        f = Future()
        now = perf_counter()
        actions = np.tile(np.array([.1,0,0,0,0,0,-1.]), (8,1))
        f.set_result(Prediction(actions, captured_at, now, now, now, self.id))
        return f

class TestTimelines(unittest.TestCase):
    def run_case(self, timeline, *, hold_between="zero_delta", step_budget="control", delay=0):
        libero_utils = types.ModuleType("experiments.robot.libero.libero_utils")
        libero_utils.get_libero_dummy_action = lambda family: [0]*7
        libero_utils.get_libero_image = lambda obs: np.zeros((10,10,3), dtype=np.uint8)
        eval_utils = types.ModuleType("experiments.robot.libero.run_libero_eval")
        eval_utils.prepare_observation = lambda obs, size: ({"state":np.array([obs["state"]])}, None)
        eval_utils.process_action = lambda action,family: np.asarray(action)
        inference_stub = types.ModuleType("beyond_eval.inference_worker")
        inference_stub.InferenceWorker = ImmediateWorker
        stubs = {"beyond_eval.inference_worker":inference_stub,
                 "experiments.robot.libero.libero_utils":libero_utils,
                 "experiments.robot.libero.run_libero_eval":eval_utils}
        with patch.dict(sys.modules, stubs):
            from beyond_eval import mujoco_controller as ctl
            env = TinySlowEnv(delay)
            with tempfile.TemporaryDirectory() as tmp:
                args = ctl.EpisodeSettings("async", .25, 8.0, 8, 4, 0, False, Path(tmp),
                                           timeline=timeline, hold_between=hold_between, step_budget=step_budget)
                result, requests, trace = ctl.run_episode(
                    env, np.zeros(2), "mock", types.SimpleNamespace(model_family="openvla"),
                    ImmediateWorker(), 64, args, Path(tmp)/"ignore.mp4")
        return env, result, requests, trace

    def test_continuous_has_interstitial_updates(self):
        env, result, requests, trace = self.run_case("sim_continuous")
        self.assertEqual(result["control_opportunities"], 4)
        self.assertEqual(len(trace), 4)
        self.assertGreater(result["physics_steps"], 4)
        self.assertGreater(result["interstitial_zero_delta_ticks"], 0)
        self.assertEqual(result["interstitial_repeat_last_ticks"], 0)
        self.assertEqual(result["timeline"], "sim_continuous")
        self.assertEqual(len(env.actions), result["physics_steps"])
        self.assertTrue(all("applied_action" in r for r in trace))

    def test_action_only_has_one_env_step_per_opportunity(self):
        env, result, _, trace = self.run_case("wall_action_only")
        self.assertEqual(result["control_opportunities"], 4)
        self.assertEqual(result["physics_steps"], 4)
        self.assertEqual(result["interstitial_hold_ticks"], 0)
        self.assertFalse(result["physics_deadline_metric_applicable"])
        self.assertEqual(len(trace), 4)

    def test_wall_continuous_tracks_real_dispatch(self):
        env, result, _, trace = self.run_case("wall_continuous", delay=.003)
        self.assertEqual(result["control_opportunities"], 4)
        self.assertGreaterEqual(result["physics_steps"], 4)
        self.assertEqual(len(trace), 4)
        self.assertTrue(all(b["wall_time_s"] > a["wall_time_s"] for a,b in zip(trace,trace[1:])))

    def test_env_step_budget(self):
        env,result,_,trace = self.run_case("sim_continuous", step_budget="env")
        self.assertEqual(result["physics_steps"], 4)
        self.assertLessEqual(result["control_opportunities"], 4)

if __name__ == "__main__":
    unittest.main()
