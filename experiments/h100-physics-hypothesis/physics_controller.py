"""Independent two-clock evaluator for the physical-duration hypothesis.
Copied only into a disposable beyond_eval overlay. Shared queue and actuation
come from the pinned evaluator. No claim of true host-time concurrency.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from .action_queue import ActionQueue
from .actuation import step_with_hold
from .controller_io import get_libero_dummy_action, prepare_observation, process_action
from .observation_sampling import CameraSampler
from .policy_types import Prediction
from .virtual_timebase import VirtualControlClock, native_sensor_phase_s, schedule_prediction

SCHED_DT = .002
FIXED_PHYSICS = .050
MODES = ('continuous2', 'fixed2_50', 'native50')
EPS = 1e-8


def grid(t):
    return math.ceil(t / SCHED_DT - 1e-9) * SCHED_DT


def env_dt_for(mode):
    if mode not in MODES:
        raise ValueError(mode)
    return FIXED_PHYSICS if mode == 'native50' else SCHED_DT


def slot_steps(mode, duration, env_dt, *, is_policy, stall_physics):
    if not is_policy and stall_physics == 'freeze':
        return 0
    seconds = duration if mode == 'continuous2' else FIXED_PHYSICS
    ticks = round(seconds / env_dt)
    if ticks < 1 or not math.isclose(ticks * env_dt, seconds, abs_tol=1e-8):
        raise ValueError('physical slot is not a multiple of env timestep')
    return ticks


def arr_hash(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def mean(xs):
    return float(np.mean(xs)) if len(xs) else ''


def pose(core, obs):
    # Full mechanical state for post-stabilization pairing and EEF diagnostics.
    return {'qpos': np.asarray(core.sim.data.qpos, dtype=float).tolist(),
            'qvel': np.asarray(core.sim.data.qvel, dtype=float).tolist(),
            'eef_pos': np.asarray(obs.get('robot0_eef_pos', []), dtype=float).reshape(-1).tolist(),
            'gripper_qpos': np.asarray(obs.get('robot0_gripper_qpos', []), dtype=float).reshape(-1).tolist()}


def run_episode(env, initial_state, task_description, cfg, worker, resize_size, settings, video_path: Path):
    if settings.timeline != 'virtual_event' or settings.prefetch_timing != 'boundary_before_dispatch':
        raise ValueError('physics study requires virtual_event / boundary_before_dispatch')
    if settings.hold_between != 'hold_target' or settings.hold_stall not in ('zero_delta', 'hold_target'):
        raise ValueError('hold_target between policy updates is required')
    if settings.observation_mode not in ('native_on_request', 'all_ticks') or settings.save_video:
        raise ValueError('unsupported camera/video options for hypothesis study')
    mode = settings.physics_mode
    dt = env_dt_for(mode)
    core = getattr(env, 'env', env)
    if not math.isclose(float(core.control_timestep), dt, abs_tol=EPS):
        raise RuntimeError('actual environment control timestep differs from study mode')
    if not math.isclose(float(core.model_timestep), SCHED_DT, abs_tol=EPS):
        raise RuntimeError('expected MuJoCo integration timestep 2ms')
    period = settings.period_ms / 1000.
    if period < SCHED_DT or not math.isfinite(period):
        raise ValueError('scheduler period must be >=2ms')
    if settings.chunk_size != 8 or settings.stabilize_steps * dt < .499999 or settings.stabilize_steps * dt > .500001:
        raise ValueError('expected chunk=8, 500ms stabilization')
    if settings.max_action_steps < 1 or settings.physics_budget not in ('control', 'policy'):
        raise ValueError('invalid budget')
    limit = settings.max_action_steps
    max_slots = limit if settings.physics_budget == 'control' else settings.max_control_slots
    if max_slots < limit:
        raise ValueError('control safety cap < policy action budget')
    original_horizon = getattr(core, 'horizon', None)
    required = settings.stabilize_steps + max_slots * max(1, math.ceil(period / dt + 1e-8) + 1, round(.05 / dt))
    effective = max(int(original_horizon), required + 1) if original_horizon is not None else None
    if effective is not None:
        core.horizon = effective
    sampler = None
    try:
        env.reset()
        obs = env.set_init_state(initial_state)
        start_reset = float(core.sim.data.time)
        for i in range(settings.stabilize_steps):
            obs, _, done, _ = step_with_hold(env, get_libero_dummy_action(cfg.model_family), 'hold_target' if i else None)
            if done or bool(getattr(core, 'done', False)):
                raise RuntimeError('task or environment ended during stabilization')
        origin = float(core.sim.data.time)
        if not math.isclose(origin - start_reset, .5, abs_tol=2e-6):
            raise RuntimeError(f'actual stabilization not 500ms: {origin-start_reset}')
        start = pose(core, obs)
        image_hash = arr_hash(obs['agentview_image']) if 'agentview_image' in obs else ''
        obs_hashes = {k: arr_hash(v) for k, v in obs.items() if k.endswith('_image') or k.startswith('robot0_')}
        for _ in range(settings.warmup_inferences):
            item, _ = prepare_observation(obs, resize_size, cfg)
            worker.submit(item, task_description, perf_counter()).result()
        sampler = CameraSampler(env, obs, settings.observation_mode)
        clock = VirtualControlClock(period, SCHED_DT)
        queue = ActionQueue(settings.mode, settings.overlap, 8)
        requests, actions = [], []
        request_by_id = {}
        pending = None
        policy_count = stall_count = env_steps = interstitial = 0
        virtual_stall = virtual_overlap = 0.
        host_start = perf_counter()
        env_compute = 0.
        end_sched = 0.
        success = False
        reason = 'control_budget' if settings.physics_budget == 'control' else 'policy_budget'
        native_phase = native_sensor_phase_s(env) # nominal scheduler sample phase, not measured at native50
        latest_obs = obs
        fresh_camera = False
        # State is read at the logical boundary, and camera sample phase is
        # nominally native_phase earlier. Physical age is boundary-to-boundary.
        def physical_time():
            return float(core.sim.data.time) - origin

        def issue(t):
            nonlocal fresh_camera
            if not queue.wants_request():
                raise RuntimeError('ineligible request')
            queue.mark_requested()
            if fresh_camera:
                snapshot = sampler.capture(latest_obs)
                observation, capture_host = snapshot.observation, snapshot.captured_at
                fresh_camera = False
            else:
                # Initial observation or a previously captured, physically frozen state.
                observation, capture_host = latest_obs, perf_counter()
            before = perf_counter()
            item, _ = prepare_observation(observation, resize_size, cfg)
            pred = worker.submit(item, task_description, capture_host).result()
            pipe_ms = (perf_counter() - before) * 1000.
            values = np.asarray(pred.actions)
            if values.shape != (8, 7) or not np.all(np.isfinite(values)):
                raise RuntimeError(f'invalid action chunk shape/values {values.shape}')
            sample = t - native_phase
            measured = schedule_prediction(request_time_s=t, native_sample_time_s=sample,
                sensor_latency_ms=settings.sensor_latency_ms, pipeline_wall_s=pipe_ms/1000.,
                inference_wall_s=pred.inference_ms/1000., extra_transport_ms=settings.extra_transport_ms)
            measured_rtt = (measured.ready_time_s - sample) * 1000.
            fixed_rtt = settings.fixed_rtt_ms
            ready = measured.ready_time_s if fixed_rtt is None else sample + fixed_rtt/1000.
            if ready < measured.available_time_s - EPS:
                raise RuntimeError('fixed RTT smaller than sensor availability')
            rec = {'request_id': pred.request_id, 'inference_ms': pred.inference_ms,
                   'turnaround_ms': pred.turnaround_ms, 'measured_pipeline_ms': pipe_ms,
                   'measured_observation_to_ready_ms': measured_rtt,
                   'virtual_observation_to_ready_ms': (ready-sample)*1000.,
                   'virtual_captured_at_s': sample, 'virtual_request_sim_s': t,
                   'virtual_sensor_available_s': measured.available_time_s, 'virtual_ready_sim_s': ready,
                   'virtual_received_sim_s': '', 'queue_complete_at_boundary_s': '',
                   'virtual_actual_install_sim_s': '', 'virtual_first_action_sim_s': '',
                   'queued_actions_at_request': len(queue.queue),
                   'physics_capture_boundary_s': physical_time(),
                   'policy_actions_at_capture': policy_count,
                   'env_steps_at_capture': env_steps,
                   'native_sensor_phase_nominal_ms': native_phase*1000.,
                   'action_chunk_sha256': arr_hash(values),
                   'observation_sha256': json.dumps({k:arr_hash(v) for k,v in observation.items()
                       if k.endswith('_image') or k.startswith('robot0_')}, sort_keys=True)}
            if pred.request_id in request_by_id:
                raise RuntimeError('duplicate request id')
            requests.append(rec); request_by_id[pred.request_id] = rec
            virtual_pred = Prediction(values, sample, t, t, ready, pred.request_id)
            return (virtual_pred, ready, rec)

        for index in range(max_slots):
            if settings.physics_budget == 'policy' and policy_count >= limit:
                break
            if bool(getattr(core, 'done', False)):
                reason = 'environment_horizon'; break
            t = grid(clock.next_deadline_s)
            # Result becomes available on first 2ms scheduler tick, and is
            # consumed at the next dispatch boundary. No action can use it earlier.
            if pending is not None and pending[1] <= t + EPS:
                pred, ready, rec = pending
                receipt = grid(ready)
                before_install = queue.chunks_installed
                queue.complete(pred)
                rec['virtual_received_sim_s'] = receipt
                rec['queue_complete_at_boundary_s'] = t
                if queue.chunks_installed != before_install:
                    rec['virtual_actual_install_sim_s'] = t
                pending = None
            if queue.wants_request():
                if pending is not None:
                    raise RuntimeError('multiple outstanding requests')
                pending = issue(t)
            deadline, late = clock.pop(t)
            t_next = grid(clock.next_deadline_s)
            slot = t_next - t
            before_install = queue.chunks_installed
            cmd = queue.pop()
            is_policy = cmd.source == 'policy'
            before_phys = physical_time()
            before_pose = pose(core, latest_obs)
            before_policy = policy_count
            if is_policy:
                action = np.asarray(process_action(cmd.values, cfg.model_family), dtype=float)
                queue.record_applied(action)
                rec = request_by_id[cmd.request_id]
                if queue.chunks_installed != before_install:
                    rec['virtual_actual_install_sim_s'] = t
                if rec['virtual_first_action_sim_s'] == '':
                    rec['virtual_first_action_sim_s'] = t
                age_ms = (t - cmd.captured_at)*1000.
                age_physics_ms = (before_phys - rec['physics_capture_boundary_s'])*1000.
                age_actions = before_policy - rec['policy_actions_at_capture']
                age_env_steps = env_steps - rec['env_steps_at_capture']
                policy_count += 1
                active_hold = None
            else:
                action = queue.hold('zero_delta').values
                stall_count += 1
                age_ms = age_physics_ms = age_actions = age_env_steps = ''
                active_hold = settings.hold_stall
            count = slot_steps(mode, slot, dt, is_policy=is_policy, stall_physics=settings.stall_physics)
            actual = 0
            for j in range(count):
                # No repeated delta. Subsequent 2ms steps retain the first OSC goal.
                hold = active_hold if j == 0 else 'hold_target'
                values = action if j == 0 else queue.hold('zero_delta').values
                sampler.prepare_step(j == count - 1)
                tick_before = float(core.sim.data.time)
                host_before = perf_counter()
                try:
                    latest_obs, _, done, _ = step_with_hold(env, np.asarray(values, dtype=float).tolist(), hold)
                finally:
                    sampler.finish_step()
                env_compute += perf_counter()-host_before
                if not math.isclose(float(core.sim.data.time)-tick_before, dt, abs_tol=2e-7):
                    raise RuntimeError('actual MuJoCo step duration differs from configured dt')
                actual += 1; env_steps += 1
                if j > 0:
                    interstitial += 1
                if done:
                    success = True; reason = 'task_success'; break
                if bool(getattr(core, 'done', False)):
                    reason = 'environment_horizon'; break
            if actual:
                fresh_camera = (actual == count)
            end_sched = t_next # Full-slot accounting for ALL three modes; actual physics logged separately.
            if not is_policy:
                virtual_stall += slot
            elif pending is not None:
                virtual_overlap += max(0., min(t_next,pending[1])-t)
            after_phys = physical_time()
            after_pose = pose(core, latest_obs)
            actions.append({'slot_index': index, 'source': cmd.source,
                'request_id': cmd.request_id if is_policy else '',
                'virtual_action_apply_s': t, 'scheduled_virtual_action_s': deadline,
                'scheduler_slot_end_s': t_next, 'deadline_lateness_ms': late*1000.,
                'staleness_ms': age_ms, 'physical_staleness_ms': age_physics_ms,
                'policy_step_staleness': age_actions, 'env_step_staleness': age_env_steps,
                'physics_start_s': before_phys, 'physics_end_s': after_phys,
                'physical_advance_ms': (after_phys-before_phys)*1000.,
                'planned_env_steps': count, 'actual_env_steps': actual,
                'policy_actions_before': before_policy,
                'applied_action': json.dumps(np.asarray(action).tolist()),
                'eef_before': json.dumps(before_pose['eef_pos']), 'eef_after': json.dumps(after_pose['eef_pos']),
                'gripper_before': json.dumps(before_pose['gripper_qpos']), 'gripper_after': json.dumps(after_pose['gripper_qpos']),
                'qpos_after':json.dumps(after_pose['qpos']), 'qvel_after':json.dumps(after_pose['qvel']),
                'hold_policy': active_hold or '', 'terminal_success': success,
                'terminal_horizon': reason == 'environment_horizon'})
            if success or reason == 'environment_horizon':
                break
        if not success and reason != 'environment_horizon' and settings.physics_budget == 'policy':
            reason = 'policy_budget' if policy_count >= limit else 'control_safety_cap'
        policy_rows = [a for a in actions if a['source']=='policy']
        host = perf_counter()-host_start
        result = {'success': success, 'termination_reason': reason,
            'physics_mode': mode, 'physics_budget': settings.physics_budget,
            'stall_physics': settings.stall_physics,
            'initial_state_sha256':arr_hash(initial_state), 'start_image_sha256':image_hash,
            'start_observation_hashes':json.dumps(obs_hashes, sort_keys=True),
            'start_qpos':json.dumps(start['qpos']), 'start_qvel':json.dumps(start['qvel']),
            'start_eef_pos':json.dumps(start['eef_pos']),
            'first_action_chunk_sha256':requests[0]['action_chunk_sha256'] if requests else '',
            'control_period_requested_ms':settings.period_ms, 'scheduler_tick_ms':SCHED_DT*1000.,
            'physics_step_ms':dt*1000., 'model_timestep_ms':float(core.model_timestep)*1000.,
            'fixed_rtt_ms':settings.fixed_rtt_ms if settings.fixed_rtt_ms is not None else '',
            'virtual_episode_sec':end_sched, 'virtual_task_sec':end_sched if success else '',
            'simulation_sec':physical_time(), 'host_wall_sec':host, 'wall_sec':host,
            'physics_compute_wall_sec':env_compute, 'physics_steps':env_steps,
            'policy_actions':policy_count, 'stalled_control_opportunities':stall_count,
            'control_opportunities':len(actions), 'inference_calls':len(requests), 'chunks':queue.chunks_installed,
            'mean_inference_ms':mean([r['inference_ms'] for r in requests]),
            'mean_measured_rtt_ms':mean([r['measured_observation_to_ready_ms'] for r in requests]),
            'mean_staleness_ms':mean([a['staleness_ms'] for a in policy_rows]),
            'mean_physical_staleness_ms':mean([a['physical_staleness_ms'] for a in policy_rows]),
            'mean_policy_step_staleness':mean([a['policy_step_staleness'] for a in policy_rows]),
            'mean_physical_advance_per_policy_ms':mean([a['physical_advance_ms'] for a in policy_rows]),
            'virtual_stall_sec':virtual_stall, 'virtual_inference_overlap_sec':virtual_overlap,
            'interstitial_hold_target_ticks':interstitial, 'interstitial_zero_delta_ticks':0,
            'hold_between':settings.hold_between, 'hold_stall':settings.hold_stall,
            'missed_physics_deadlines':'', 'env_horizon_original':original_horizon,
            'env_horizon_effective':effective, 'env_horizon_required_steps':required,
            'time_note':'virtual episode time is full scheduler slots; actual physics time measured independently',
            'timeline':'virtual_event', 'prefetch_timing':'boundary_before_dispatch'}
        return result, requests, actions
    finally:
        if sampler is not None:
            sampler.close()
        if original_horizon is not None:
            core.horizon = original_horizon
