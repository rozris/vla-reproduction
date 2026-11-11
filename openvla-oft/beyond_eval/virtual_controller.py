"""Deterministic *virtual-time* LIBERO control with measured OpenVLA-OFT delays.

MuJoCo is advanced exactly one env control tick for each increment of virtual
robot time. Host execution time of env.step is NEVER added to virtual time.
Inference runs to completion on the real GPU while virtual physics is paused,
then becomes available *later* on the virtual timeline; actions cannot consume
it until that simulated completion event. This models temporal overlap, NOT
wall-time concurrency or model-server/transport contention.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Any

import imageio.v2 as imageio
import numpy as np

from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_image
from experiments.robot.libero.run_libero_eval import prepare_observation, process_action

from .actuation import step_with_hold
from .action_queue import ActionQueue
from .episode_horizon import managed_episode_horizon
from .observation_sampling import CameraSampler
from .policy_types import Prediction
from .virtual_timebase import (VirtualControlClock, VirtualReadyEvent,
                               native_sensor_phase_s, schedule_prediction,
                               validate_positive)


@dataclass
class Outstanding:
    prediction: Prediction  # actual real-host timestamps, retained for diagnostics
    ready: VirtualReadyEvent
    record: dict


def _avg(values) -> float:
    return float(np.mean(values)) if values else float('nan')


def _p95(values) -> float:
    return float(np.percentile(values, 95)) if values else float('nan')


def _run_episode_virtual_impl(env: Any, initial_state: np.ndarray,
                        task_description: str, cfg: Any, worker: Any,
                        resize_size: int, settings: Any,
                        video_path: Path) -> tuple[dict, list[dict], list[dict]]:
    if settings.observation_mode == 'on_request':
        raise ValueError('virtual_event refuses on_request: confirmed sensor-phase mismatch; '
                         'use native_on_request or all_ticks')
    if settings.observation_mode != 'all_ticks' and settings.save_video:
        raise ValueError('camera-on-request sampling is incompatible with full-frame video recording')
    if settings.step_budget not in ('control', 'env'):
        raise ValueError('step_budget must be control or env')
    if settings.warmup_inferences < 0 or settings.stabilize_steps < 0 or settings.max_action_steps < 1:
        raise ValueError('warmup_inferences/stabilize_steps/max_action_steps invalid')
    validate_positive('sensor latency', float(settings.sensor_latency_ms), allow_zero=True)
    validate_positive('extra transport', float(settings.extra_transport_ms), allow_zero=True)

    prefetch_timing = getattr(settings, 'prefetch_timing', 'boundary_before_dispatch')
    if prefetch_timing not in ('boundary_before_dispatch', 'legacy_after_step'):
        raise ValueError('Unknown prefetch_timing')
    env.reset()
    obs = env.set_init_state(initial_state)
    for i in range(settings.stabilize_steps):
        # Under target-hold semantics, warmup must not introduce a new
        # zero-delta target at a rate that depends on environment resolution.
        warmup_hold = 'hold_target' if i > 0 and settings.hold_between == 'hold_target' else None
        obs, _, done, _ = step_with_hold(env, get_libero_dummy_action(cfg.model_family), warmup_hold)
        if done:
            raise RuntimeError('Task ended while stabilizing')

    core = getattr(env, 'env', env)
    dt = float(getattr(core, 'control_timestep', 0))
    if not isfinite(dt) or dt <= 0:
        raise ValueError('Cannot determine env.control_timestep')
    native_phase = native_sensor_phase_s(env)
    if native_phase > dt + 1e-9:
        raise ValueError('Native sensor sample offset cannot exceed env timestep')
    clock = VirtualControlClock(settings.period_ms / 1000., dt)
    queue = ActionQueue(settings.mode, settings.overlap, settings.chunk_size)

    # This warmup does NOT advance virtual time and is excluded from RTT.
    for _ in range(settings.warmup_inferences):
        item, _ = prepare_observation(obs, resize_size)
        worker.submit(item, task_description, perf_counter()).result()

    sampler = CameraSampler(env, obs, settings.observation_mode)
    start_host = perf_counter()
    host_episode_end = start_host
    outstanding: Outstanding | None = None
    requests: list[dict] = []
    actions: list[dict] = []
    frames: list[np.ndarray] = []
    env_wall_ms: list[float] = []
    prep_wall_ms: list[float] = []
    inference_wall_ms: list[float] = []
    pipeline_wall_ms: list[float] = []
    refresh_ms: list[float] = []
    dispatch_sim_s: list[float] = []
    dispatch_wall_s: list[float] = []
    lateness_ms: list[float] = []
    staleness_ms: list[float] = []
    zero_between = repeat_between = zero_stall = repeat_stall = 0
    target_between = target_stall = 0
    policy_actions = stalls = interstitial_holds = physics_steps = 0
    succeeded = False
    termination_reason = 'control_budget' if settings.step_budget == 'control' else 'env_budget'
    virtual_stall_s = 0.
    virtual_inference_overlap_s = 0.
    segment_is_policy = False
    latest_obs = obs

    def submit_prediction(observation: dict, request_sim_s: float,
                          sample_sim_s: float, capture_host_s: float) -> Outstanding:
        """Measure one real GPU prediction, then place it in virtual future.

        The GPU calculation blocks host wall time but MUST NOT change robot time.
        The measured pipeline includes prepare_observation + submit + worker
        queue + inference; optional synthetic transport is added afterward.
        """
        if not queue.wants_request():
            raise RuntimeError('Requested inference while action queue is not eligible')
        queue.mark_requested()
        prep_start = perf_counter()
        item, _ = prepare_observation(observation, resize_size)
        prep_done = perf_counter()
        pred = worker.submit(item, task_description, capture_host_s).result()
        finished_host = perf_counter()
        prep_ms = (prep_done - prep_start) * 1000
        pipe_ms = (finished_host - prep_start) * 1000
        prep_wall_ms.append(prep_ms)
        pipeline_wall_ms.append(pipe_ms)
        inference_wall_ms.append(pred.inference_ms)
        event = schedule_prediction(
            request_time_s=request_sim_s,
            native_sample_time_s=sample_sim_s,
            sensor_latency_ms=settings.sensor_latency_ms,
            pipeline_wall_s=pipe_ms / 1000.,
            inference_wall_s=pred.inference_ms / 1000.,
            extra_transport_ms=settings.extra_transport_ms,
        )
        record = {
            'request_id': pred.request_id,
            'inference_ms': pred.inference_ms,
            'turnaround_ms': pred.turnaround_ms,
            'captured_at_s': pred.captured_at - start_host,
            'finished_at_s': pred.finished_at - start_host,
            'capture_to_finish_ms': (pred.finished_at - pred.captured_at) * 1000.,
            'finish_to_queue_install_ms': '',
            'observation_sim_s': sample_sim_s,
            'virtual_request_sim_s': request_sim_s,
            'virtual_sensor_available_s': event.available_time_s,
            'virtual_ready_sim_s': event.ready_time_s,
            'virtual_actual_install_sim_s': '',
            'virtual_received_sim_s': '',
            'virtual_first_action_sim_s': '',
            'prefetch_timing': prefetch_timing,
            'queued_actions_at_request': len(queue.queue),
            'virtual_captured_at_s': sample_sim_s,
            'virtual_inference_pipeline_ms': pipe_ms,
            'virtual_sensor_latency_ms': settings.sensor_latency_ms,
            'virtual_effective_sensor_age_at_availability_ms': (event.available_time_s - sample_sim_s) * 1000.,
            'virtual_transport_ms': settings.extra_transport_ms,
            'virtual_observation_to_ready_ms': (event.ready_time_s - sample_sim_s) * 1000.,
            'native_sensor_phase_ms': native_phase * 1000.,
            'observation_mode': settings.observation_mode,
            'inference_wall_cpu_sec_note': 'GPU and CPU can overlap; additive times are not host wall total',
        }
        requests.append(record)
        return Outstanding(pred, event, record)

    try:
        # Last warmup observation corresponds to time 0 - native sensor phase.
        # Initial inference is issued at virtual t=0; its result arrives later.
        outstanding = submit_prediction(latest_obs, 0., -native_phase, perf_counter())
        while (clock.dispatched if settings.step_budget == 'control' else physics_steps) < settings.max_action_steps:
            # LIBERO's outer done means goal success only; robosuite's own
            # core.done can become True at the internal episode horizon.
            # Stop before a second env.step on a terminated core.
            if bool(getattr(core, 'done', False)):
                termination_reason = 'environment_horizon'
                break
            t = physics_steps * dt
            # Only the virtual clock controls when previously computed actions
            # become visible; NEVER use Future.done() / host time here.
            if outstanding is not None and outstanding.ready.due(t):
                pred = outstanding.prediction
                event = outstanding.ready
                # Command timestamps must be VIRTUAL; host timestamps are
                # retained separately in the corresponding request record.
                virtual_pred = Prediction(pred.actions, event.native_sample_time_s,
                    event.request_time_s, event.request_time_s,
                    event.ready_time_s, pred.request_id)
                installed_before = queue.chunks_installed
                queue.complete(virtual_pred)
                outstanding.record['virtual_received_sim_s'] = t
                if queue.chunks_installed != installed_before:
                    outstanding.record['virtual_actual_install_sim_s'] = t
                outstanding.record['virtual_receipt_quantization_ms'] = (t - event.ready_time_s) * 1000.
                outstanding = None

            if clock.due(t):
                # At a control boundary the queued count INCLUDES the old
                # action about to execute. m remaining commands give m periods
                # until the first new command. Do not test after queue.pop().
                if prefetch_timing == 'boundary_before_dispatch' and queue.wants_request():
                    snap = sampler.capture(latest_obs)
                    refresh_ms.append(snap.refresh_ms)
                    outstanding = submit_prediction(snap.observation, t, t - native_phase, snap.captured_at)
                deadline, lateness = clock.pop(t)
                installed_before = queue.chunks_installed
                cmd = queue.pop()
                if cmd.source == 'policy':
                    record = next(r for r in reversed(requests) if r['request_id'] == cmd.request_id)
                    if queue.chunks_installed != installed_before:
                        record['virtual_actual_install_sim_s'] = t
                    if record['virtual_first_action_sim_s'] == '':
                        record['virtual_first_action_sim_s'] = t
                hold_reason = ''
                active_hold = None
                if cmd.source == 'policy':
                    raw_action = process_action(cmd.values, cfg.model_family)
                    action = np.asarray(raw_action, dtype=float)
                    queue.record_applied(action)
                    policy_actions += 1
                    age_ms = (t - cmd.captured_at) * 1000.
                    staleness_ms.append(age_ms)
                    segment_is_policy = True
                else:
                    active_hold = settings.hold_stall
                    action = queue.hold('zero_delta' if active_hold == 'hold_target' else active_hold).values
                    stalls += 1
                    hold_reason = 'stall'
                    age_ms = ''
                    segment_is_policy = False
                    if active_hold == 'repeat_last': repeat_stall += 1
                    elif active_hold == 'hold_target': target_stall += 1
                    else: zero_stall += 1
                wall_dispatch = perf_counter()
                dispatch_sim_s.append(t)
                dispatch_wall_s.append(wall_dispatch)
                lateness_ms.append(lateness * 1000.)
                actions.append({
                    'physics_step': physics_steps,
                    'sim_time_s': t,
                    'wall_time_s': wall_dispatch - start_host,
                    'virtual_action_apply_s': t,
                    'scheduled_virtual_action_s': deadline,
                    'request_id': cmd.request_id if cmd.source == 'policy' else '',
                    'staleness_ms': age_ms,
                    'prediction_to_execution_ms': (t - cmd.prediction_finished_at) * 1000.
                        if cmd.source == 'policy' else '',
                    'source': cmd.source,
                    'hold_reason': hold_reason,
                    'hold_policy': active_hold or '',
                    'deadline_lateness_ms': lateness * 1000.,
                    'missed_slots_before_this_action': 0,
                    'timeline': 'virtual_event',
                    'applied_action': action.tolist(),
                })
            else:
                active_hold = settings.hold_between
                action = queue.hold('zero_delta' if active_hold == 'hold_target' else active_hold).values
                interstitial_holds += 1
                if active_hold == 'repeat_last': repeat_between += 1
                elif active_hold == 'hold_target': target_between += 1
                else: zero_between += 1

            # Exact durations (within control-dt resolution): time in an
            # action-queue stall, and time when an installed policy chunk is
            # being played while the next model result is still outstanding.
            if not segment_is_policy:
                virtual_stall_s += dt
            # Include the final old action's entire execution period when
            # measuring inference/action overlap.  In sync,
            # the worker may be computing while the robot executes a HOLD;
            # that is stall time, not action/inference overlap.  The older
            # segment_is_policy flag remained True across interstitial holds
            # and incorrectly reported ~6 s of overlap in sync episodes.
            if settings.mode == 'async' and outstanding is not None and segment_is_policy:
                event = outstanding.ready
                virtual_inference_overlap_s += max(0., min(t + dt, event.ready_time_s)
                                                   - max(t, event.request_time_s))

            # Same native sensor phase as verified by sensor-phase diagnostic.
            # Prefetch uses the observation from the *end* of this step.
            request_after_tick = queue.wants_request()
            # A result can arrive at the next boundary and immediately permit
            # another request (e.g. p=1). Sample all control boundaries rather
            # than guessing eligibility before that completion is processed.
            capture_next = (clock.due(t + dt) if prefetch_timing == 'boundary_before_dispatch'
                            else request_after_tick)
            sampler.prepare_step(capture_next)
            step_start = perf_counter()
            try:
                latest_obs, _, done, _ = step_with_hold(env, np.asarray(action, dtype=float).tolist(), active_hold)
            finally:
                sampler.finish_step()
            step_end = perf_counter()
            env_wall_ms.append((step_end - step_start) * 1000.)
            if settings.save_video:
                frames.append(np.ascontiguousarray(get_libero_image(latest_obs)))
            physics_steps += 1
            after_t = physics_steps * dt
            if done:
                succeeded = True
                termination_reason = 'task_success'
                break
            # At the horizon LIBERO can return done=False even though
            # robosuite marks the episode terminated.  Preserve failure and
            # exit now, instead of raising on the following env.step().
            if bool(getattr(core, 'done', False)):
                termination_reason = 'environment_horizon'
                break
            if queue.wants_request() != request_after_tick:
                raise RuntimeError('Queue changed during env.step')
            if request_after_tick and prefetch_timing == 'legacy_after_step':
                snap = sampler.capture(latest_obs)
                refresh_ms.append(snap.refresh_ms)
                # Sensor sample phase measured at the last physics substep;
                # image was generated inside env.step, not capture().
                sample_sim_s = after_t - native_phase
                outstanding = submit_prediction(snap.observation, after_t,
                                                sample_sim_s, snap.captured_at)
        host_episode_end = perf_counter()
    finally:
        sampler.close()

    if settings.save_video and frames:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(str(video_path), fps=1/dt, codec='libx264') as writer:
            for frame in frames:
                writer.append_data(frame)

    duration_sim = physics_steps * dt
    duration_host = host_episode_end - start_host
    wall_control_intervals = np.diff(dispatch_wall_s) * 1000.
    sim_control_intervals = np.diff(dispatch_sim_s) * 1000.
    result = {
        'success': succeeded,
        'termination_reason': termination_reason,
        'truncated_by_env_horizon': termination_reason == 'environment_horizon',
        'timeline': 'virtual_event',
        'prefetch_timing': prefetch_timing,
        'control_semantics_version': 2,
        'virtual_time_semantics': 'measured_inference_replayed_simulation_compute_excluded',
        'hold_between': settings.hold_between,
        'hold_stall': settings.hold_stall,
        'step_budget': settings.step_budget,
        'observation_mode': settings.observation_mode,
        'warmup_inferences': settings.warmup_inferences,
        'sensor_latency_ms': settings.sensor_latency_ms,
        'native_sensor_phase_ms': native_phase * 1000.,
        'extra_transport_ms': settings.extra_transport_ms,
        'virtual_task_sec': duration_sim if succeeded else '',
        'virtual_episode_sec': duration_sim,
        'host_wall_sec': duration_host,
        'physics_compute_wall_sec': sum(env_wall_ms) / 1000.,
        'inference_compute_wall_sec': sum(inference_wall_ms) / 1000.,
        'inference_pipeline_wall_sec': sum(pipeline_wall_ms) / 1000.,
        'virtual_stall_sec': virtual_stall_s,
        'virtual_stall_time_estimate_note': 'time in zero/repeat-last STALL action segments; discretized at env.control_timestep',
        'virtual_inference_overlap_sec': virtual_inference_overlap_s,
        'mean_camera_refresh_ms': _avg(refresh_ms) if refresh_ms else 0.,
        'camera_refresh_calls': len(refresh_ms),
        'missed_control_slots': 0,
        'mean_action_deadline_lateness_ms': _avg(lateness_ms),
        'p95_action_deadline_lateness_ms': _p95(lateness_ms),
        'interstitial_zero_delta_ticks': zero_between,
        'interstitial_repeat_last_ticks': repeat_between,
        'stall_zero_delta_ticks': zero_stall,
        'stall_repeat_last_ticks': repeat_stall,
        'interstitial_hold_target_ticks': target_between,
        'stall_hold_target_ticks': target_stall,
        'physics_steps': physics_steps,
        'simulation_sec': duration_sim,
        'wall_sec': duration_host,
        'physics_step_ms': dt * 1000.,
        'control_period_requested_ms': settings.period_ms,
        'control_opportunities': clock.dispatched,
        'policy_actions': policy_actions,
        'stalled_control_opportunities': stalls,
        'interstitial_hold_ticks': interstitial_holds,
        'chunks': queue.chunks_installed,
        'inference_calls': len(requests),
        'mean_inference_ms': _avg(inference_wall_ms),
        'mean_staleness_ms': _avg(staleness_ms),
        'p95_staleness_ms': _p95(staleness_ms),
        'missed_physics_deadlines': '',  # wall deadlines do not exist in virtual_event
        'physics_deadline_metric_applicable': False,
        'max_deadline_lateness_ms': '',
        'video_path': str(video_path) if settings.save_video and frames else '',
        'real_time_factor': duration_sim/duration_host if duration_host > 0 else float('nan'),
        'real_time_factor_note': 'virtual throughput divided by actual host execution time; not robot speed',
        'mean_env_step_ms': _avg(env_wall_ms),
        'p95_env_step_ms': _p95(env_wall_ms),
        'mean_observation_prepare_ms': _avg(prep_wall_ms),
        'mean_video_frame_capture_ms': 0.,
        'mean_wall_physics_tick_ms': '',
        'p95_wall_physics_tick_ms': '',
        'mean_wall_control_interval_ms': _avg(list(wall_control_intervals)),
        'mean_sim_control_interval_ms': _avg(list(sim_control_intervals)),
        'env_step_exceeds_physics_tick_pct': 100. * float(np.mean(np.asarray(env_wall_ms) > dt * 1000.)) if env_wall_ms else '',
        'action_interval_wall_error_mean_ms': _avg(list(np.abs(wall_control_intervals - settings.period_ms))),
        'action_interval_sim_error_mean_ms': _avg(list(np.abs(sim_control_intervals - settings.period_ms))),
    }
    return result, requests, actions


def run_episode_virtual(env: Any, initial_state: np.ndarray,
                        task_description: str, cfg: Any, worker: Any,
                        resize_size: int, settings: Any,
                        video_path: Path) -> tuple[dict, list[dict], list[dict]]:
    """Run one virtual episode with a scoped horizon matching its budget.

    Restores robosuite's original horizon even if the episode raises.  The
    raw LIBERO success return remains the *only* task-success criterion.
    """
    with managed_episode_horizon(env, settings) as horizon_report:
        result, requests, actions = _run_episode_virtual_impl(
            env, initial_state, task_description, cfg, worker,
            resize_size, settings, video_path)
        result.update(horizon_report)
        return result, requests, actions
