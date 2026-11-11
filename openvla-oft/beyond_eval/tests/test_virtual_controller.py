"""Mock LIBERO/worker integration: virtual outcomes must NOT depend on env compute wall time."""
import importlib
import sys
import tempfile
import time
import types
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch

import numpy as np
from beyond_eval.policy_types import Prediction


class FakeEnv:
    control_timestep = .05
    model_timestep = .002
    def __init__(self, delay=0, done_after=1000):
        self.env = self
        self.delay = delay
        self.done_after = done_after
        self.step_count = 0
        self.action_history = []
    def reset(self):
        self.step_count = 0
        self.action_history = []
    def set_init_state(self, _):
        return {'sensor': np.array([0.], dtype=float)}
    def step(self, action):
        if self.delay: time.sleep(self.delay)
        self.action_history.append(np.asarray(action).copy())
        self.step_count += 1
        return {'sensor': np.array([float(self.step_count)])}, 0., self.step_count >= self.done_after, {}


class FakeRobosuiteHorizonEnv(FakeEnv):
    """Match LIBERO: returned done is GOAL success, internal done is horizon."""
    def __init__(self, horizon=5, done_after=1000):
        super().__init__(delay=0, done_after=done_after)
        self.horizon = horizon
        self.done = False
    def reset(self):
        super().reset()
        self.done = False
    def step(self, action):
        if self.done:
            raise ValueError('executing action in terminated episode')
        obs, reward, goal_success, info = super().step(action)
        self.done = self.step_count >= self.horizon
        return obs, reward, goal_success, info


class FakeMeasuredWorker:
    def __init__(self, sleep_time=.065):
        self.sleep_time = sleep_time
        self.id = 0
    def submit(self, observation, task_description, captured_at):
        self.id += 1
        requested = started = time.perf_counter()
        time.sleep(self.sleep_time)
        finished = time.perf_counter()
        actions = np.tile(np.array([.1, 0, 0, 0, 0, 0, -1.]), (8, 1))
        f = Future()
        f.set_result(Prediction(actions, captured_at, requested, started, finished, self.id))
        return f


def run_fake(*, delay=0, sensor_latency_ms=2., mode='sync', budget=5,
             done_after=1000, inf_delay=.065, observation_mode='all_ticks',
             env_instance=None, horizon_policy='extend',
             control_period_ms=100., prefetch_timing='boundary_before_dispatch'):
    libero_utils = types.ModuleType('experiments.robot.libero.libero_utils')
    libero_utils.get_libero_dummy_action = lambda _family: [0]*7
    libero_utils.get_libero_image = lambda _obs: np.zeros((4,4,3), dtype='uint8')
    eval_utils = types.ModuleType('experiments.robot.libero.run_libero_eval')
    eval_utils.prepare_observation = lambda obs, size: (obs, None)
    eval_utils.process_action = lambda action, family: np.asarray(action)
    stubs = {'experiments.robot.libero.libero_utils': libero_utils,
             'experiments.robot.libero.run_libero_eval': eval_utils}
    with patch.dict(sys.modules, stubs):
        sys.modules.pop('beyond_eval.virtual_controller', None)
        module = importlib.import_module('beyond_eval.virtual_controller')
        settings = types.SimpleNamespace(
            observation_mode=observation_mode, save_video=False,
            step_budget='control', warmup_inferences=0,
            stabilize_steps=0, max_action_steps=budget,
            period_ms=control_period_ms, mode=mode, overlap=.25,
            chunk_size=8, hold_between='zero_delta', hold_stall='zero_delta',
            sensor_latency_ms=sensor_latency_ms, extra_transport_ms=0,
            env_horizon_policy=horizon_policy, prefetch_timing=prefetch_timing)
        env = env_instance if env_instance is not None else FakeEnv(delay, done_after)
        with tempfile.TemporaryDirectory() as td:
            results = module.run_episode_virtual(env, np.zeros(2), 'task',
                    types.SimpleNamespace(model_family='openvla'),
                    FakeMeasuredWorker(inf_delay), 64, settings, Path(td)/'ignored.mp4')
        sys.modules.pop('beyond_eval.virtual_controller', None)
    return env, *results


class TestVirtualController(unittest.TestCase):
    def test_native_boundary_camera_is_sampled_before_request(self):
        from beyond_eval.tests.test_camera_controller_integration import Env
        env = Env()
        env.model_timestep = .002
        _, result, requests, _ = run_fake(env_instance=env, mode='async',
                                        budget=20, inf_delay=0, control_period_ms=8.,
                                        observation_mode='native_on_request')
        self.assertGreater(len(requests), 1)
        self.assertEqual(result['camera_refresh_calls'], len(requests) - 1)
        self.assertGreater(env.real_renders, 2)

    def test_v2_receipt_install_and_first_action_pass_offline_audit(self):
        import csv
        import json
        from beyond_eval.verify_virtual_timing import check
        _, result, requests, actions = run_fake(mode='async', budget=20, inf_delay=.01)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'configuration.json').write_text(json.dumps(
                dict(timeline='virtual_event', control_semantics_version=2)))
            for filename, records in [('episodes.csv', [result]),
                                      ('inference_requests.csv', requests),
                                      ('action_trace.csv', actions)]:
                records = [dict(task_id=0, trial=0, **r) for r in records]
                with (root / filename).open('w', newline='') as file:
                    writer = csv.DictWriter(file, fieldnames=list(records[0]))
                    writer.writeheader()
                    writer.writerows(records)
            audit = check(root)
        self.assertTrue(audit['pass'], audit['issues'])

    def test_boundary_prefetch_gives_exactly_m_control_periods(self):
        for period in (100., 200.):
            with self.subTest(period=period):
                _, _, requests, trace = run_fake(mode='async', budget=20,
                                                 inf_delay=.01, control_period_ms=period)
                request = requests[1]
                first = next(a for a in trace if a['request_id'] == request['request_id'])
                self.assertEqual(request['queued_actions_at_request'], 2)
                self.assertAlmostEqual(first['sim_time_s'] - request['virtual_request_sim_s'],
                                       2 * period / 1000)
                self.assertLess(request['virtual_received_sim_s'], request['virtual_actual_install_sim_s'])
                self.assertEqual(request['virtual_actual_install_sim_s'], first['sim_time_s'])

    def test_legacy_timing_is_explicit_and_retains_extra_slot(self):
        _, _, requests, trace = run_fake(mode='async', budget=20, inf_delay=.01,
                                         control_period_ms=200., prefetch_timing='legacy_after_step')
        request = requests[1]
        first = next(a for a in trace if a['request_id'] == request['request_id'])
        self.assertAlmostEqual(first['sim_time_s'] - request['virtual_request_sim_s'], .55)

    def test_mujoco_host_delay_does_not_advance_virtual_time(self):
        fast_env, fast, f_requests, f_trace = run_fake(delay=0)
        slow_env, slow, s_requests, s_trace = run_fake(delay=.009)
        self.assertEqual(fast['virtual_episode_sec'], slow['virtual_episode_sec'])
        self.assertEqual(fast['physics_steps'], slow['physics_steps'])
        self.assertEqual([x['source'] for x in f_trace], [x['source'] for x in s_trace])
        np.testing.assert_array_equal(fast_env.action_history, slow_env.action_history)
        self.assertGreater(slow['host_wall_sec'], fast['host_wall_sec'])
        self.assertGreater(slow['physics_compute_wall_sec'], fast['physics_compute_wall_sec'])
        self.assertAlmostEqual(fast['virtual_episode_sec'], .45)

    def test_latency_is_applied_to_virtual_action_delivery(self):
        _, base, req0, trace0 = run_fake(sensor_latency_ms=2)
        _, lag, req1, trace1 = run_fake(sensor_latency_ms=152)
        self.assertLess(req0[0]['virtual_ready_sim_s'], req1[0]['virtual_ready_sim_s'])
        base_first = next(x for x in trace0 if x['source'] == 'policy')
        lag_first = next(x for x in trace1 if x['source'] == 'policy')
        self.assertLess(base_first['sim_time_s'], lag_first['sim_time_s'])
        self.assertAlmostEqual(base_first['staleness_ms'], 102, delta=.01)
        self.assertAlmostEqual(req1[0]['virtual_sensor_available_s'], .15)

    def test_successful_time_separate_from_wall_time(self):
        _, result, _, _ = run_fake(done_after=5, budget=10)
        self.assertTrue(result['success'])
        self.assertAlmostEqual(result['virtual_task_sec'], .25)
        self.assertAlmostEqual(result['virtual_episode_sec'], .25)
        self.assertGreater(result['inference_compute_wall_sec'], 0)

    def test_sync_has_no_action_inference_overlap(self):
        _, result, _, _ = run_fake(mode='sync', budget=20,
                                   inf_delay=.065, control_period_ms=100.)
        self.assertAlmostEqual(result['virtual_inference_overlap_sec'], 0., places=9)
        self.assertGreater(result['virtual_stall_sec'], 0.)

    def test_async_prefetch_reports_true_overlap(self):
        _, result, _, _ = run_fake(mode='async', budget=20,
                                   inf_delay=.08, control_period_ms=100.)
        self.assertGreater(result['virtual_inference_overlap_sec'], 0.)

    def test_async_prefetch_while_previous_chunk_runs(self):
        _, result, requests, trace = run_fake(mode='async', budget=11,
                                              inf_delay=.08)
        self.assertGreaterEqual(len(requests), 2)
        self.assertEqual(trace[0]['source'], 'hold')
        self.assertEqual(trace[1]['source'], 'policy')
        # A second request arrives before the last action of the first chunk.
        self.assertLess(requests[1]['virtual_request_sim_s'],
                        max(x['sim_time_s'] for x in trace if x['request_id'] == 1))

    def test_extend_horizon_allows_control_budget_without_executing_terminated_env(self):
        env = FakeRobosuiteHorizonEnv(horizon=5)
        _, result, _, trace = run_fake(env_instance=env, budget=10, horizon_policy='extend')
        self.assertFalse(result['success'])
        self.assertEqual(result['termination_reason'], 'control_budget')
        self.assertFalse(result['truncated_by_env_horizon'])
        self.assertTrue(result['env_horizon_extended'])
        self.assertEqual(result['env_horizon_original'], 5)
        self.assertEqual(result['env_horizon_required_steps'], 19)
        self.assertEqual(result['env_horizon_effective'], 20)
        self.assertEqual(result['physics_steps'], 19)
        self.assertEqual(result['control_opportunities'], 10)
        self.assertEqual(env.horizon, 5, 'must restore original horizon after episode')
        self.assertEqual(len(trace), 10)

    def test_real_1000_tick_horizon_with_220_control_slots_at_300ms(self):
        # Regression for the actual task-0 crash: native horizon=1000 and
        # period=300ms yields 1315 env steps before control budget completes.
        env = FakeRobosuiteHorizonEnv(horizon=1000, done_after=1000000)
        # run_fake uses a 100ms control period by default; override to the
        # reported 300ms via an optional configuration parameter below.
        _, result, _, trace = run_fake(
            env_instance=env, budget=220, horizon_policy='extend',
            control_period_ms=300., inf_delay=0)
        self.assertEqual(result['termination_reason'], 'control_budget')
        self.assertEqual(result['physics_steps'], 1315)
        self.assertEqual(result['control_opportunities'], 220)
        self.assertEqual(result['env_horizon_effective'], 1316)
        self.assertEqual(env.horizon, 1000)
        self.assertEqual(len(trace), 220)

    def test_preserve_original_horizon_yields_censored_failure_not_exception(self):
        env = FakeRobosuiteHorizonEnv(horizon=5)
        _, result, _, trace = run_fake(env_instance=env, budget=10, horizon_policy='truncate')
        self.assertFalse(result['success'])
        self.assertEqual(result['termination_reason'], 'environment_horizon')
        self.assertTrue(result['truncated_by_env_horizon'])
        self.assertEqual(result['physics_steps'], 5)
        self.assertEqual(env.horizon, 5)
        self.assertLess(len(trace), 10)

    def test_success_is_not_confused_with_horizon(self):
        env = FakeRobosuiteHorizonEnv(horizon=5, done_after=4)
        _, result, _, _ = run_fake(env_instance=env, budget=10, horizon_policy='truncate')
        self.assertTrue(result['success'])
        self.assertEqual(result['termination_reason'], 'task_success')
        self.assertEqual(result['physics_steps'], 4)

    def test_episode_failure_does_not_claim_task_completion(self):
        _, result, _, _ = run_fake()
        self.assertFalse(result['success'])
        self.assertEqual(result['virtual_task_sec'], '')
        self.assertGreater(result['virtual_episode_sec'], 0)

if __name__ == '__main__': unittest.main()
