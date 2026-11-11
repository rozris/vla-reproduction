"""Minimal offline smoke test; no installed LIBERO, robot, or GPU required."""
import importlib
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


class TinyEnv:
    control_timestep = 0.002
    def __init__(self):
        self.env = self
        self.ticks = 0
    def reset(self):
        self.ticks = 0
    def set_init_state(self, _):
        return {"state": 0}
    def step(self, _):
        self.ticks += 1
        return {"state": self.ticks}, 0, False, {}


class ImmediateWorker:
    def __init__(self):
        self.request_id = 0
    def submit(self, _observation, _task_description, captured_at):
        self.request_id += 1
        future = Future()
        now = perf_counter()
        future.set_result(Prediction(np.zeros((8,7)), captured_at, now, now, now + 0.00001,
                                     self.request_id))
        return future


class ControllerTest(unittest.TestCase):
    def test_max_steps_means_control_opportunities_not_physics_ticks(self):
        libero_utils = types.ModuleType("experiments.robot.libero.libero_utils")
        libero_utils.get_libero_dummy_action = lambda family: [0] * 7
        libero_utils.get_libero_image = lambda obs: np.zeros((10, 10, 3), dtype=np.uint8)
        eval_utils = types.ModuleType("experiments.robot.libero.run_libero_eval")
        eval_utils.prepare_observation = lambda obs, size: ({"state": np.array([obs["state"]])}, None)
        eval_utils.process_action = lambda action, family: np.asarray(action)
        inference_stub = types.ModuleType("beyond_eval.inference_worker")
        inference_stub.InferenceWorker = ImmediateWorker
        stubs = {
            "beyond_eval.inference_worker": inference_stub,
            "experiments.robot.libero.libero_utils": libero_utils,
            "experiments.robot.libero.run_libero_eval": eval_utils,
        }
        with patch.dict(sys.modules, stubs):
            from beyond_eval import mujoco_controller as ctl
            env = TinyEnv()
            with tempfile.TemporaryDirectory() as tmp:
                settings = ctl.EpisodeSettings("async", 0.25, 8.0, 8, 2, 0, False, Path(tmp))
                result, requests, actions = ctl.run_episode(
                    env, np.zeros(2), "mock", types.SimpleNamespace(model_family="openvla"),
                    ImmediateWorker(), 64, settings, Path(tmp) / "ignore.mp4")
            self.assertEqual(result["control_opportunities"], 2)
            self.assertGreaterEqual(result["physics_steps"], 5)
            self.assertEqual(result["policy_actions"], 2)
            self.assertEqual(len(actions), 2)
            self.assertAlmostEqual(result["physics_step_ms"], 2.0)
            self.assertAlmostEqual(result["mean_sim_control_interval_ms"], 8.0)
            self.assertTrue(result["mean_env_step_ms"] >= 0)
            self.assertEqual(len(requests), 1)


if __name__ == "__main__":
    unittest.main()
