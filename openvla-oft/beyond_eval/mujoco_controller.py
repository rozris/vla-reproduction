"""Single-threaded MuJoCo owner and wall-clock-paced control/physics loop."""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter, sleep
from typing import Any

import imageio.v2 as imageio
import numpy as np

from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_image
from experiments.robot.libero.run_libero_eval import prepare_observation, process_action

from .action_queue import ActionQueue
from .inference_worker import InferenceWorker
from .policy_types import Prediction
from .timebase import DispatchClock, validate_options
from .observation_sampling import CameraSampler


@dataclass
class EpisodeSettings:
    mode: str
    overlap: float
    period_ms: float
    chunk_size: int
    max_action_steps: int
    stabilize_steps: int
    save_video: bool
    output_dir: Path
    timeline: str = "sim_continuous"
    hold_between: str = "zero_delta"
    hold_stall: str = "zero_delta"
    step_budget: str = "control"   # control or env; different episode horizons
    observation_mode: str = "all_ticks"
    warmup_inferences: int = 0
    sensor_latency_ms: float = 2.0
    extra_transport_ms: float = 0.0
    env_horizon_policy: str = "extend"
    prefetch_timing: str = "boundary_before_dispatch"


def run_episode(env: Any, initial_state: np.ndarray, task_description: str,
                cfg: Any, worker: InferenceWorker, resize_size: int,
                settings: EpisodeSettings, video_path: Path) -> tuple[dict, list[dict], list[dict]]:
    """Run one LIBERO episode with explicit counterfactual timing semantics.

    The paper does not pin down internal simulator stepping; no timeline is
    claimed to reproduce unpublished author code. See timebase.py / README.
    """
    validate_options(settings.timeline, settings.hold_between, settings.hold_stall)
    if settings.timeline == "virtual_event":
        from .virtual_controller import run_episode_virtual
        return run_episode_virtual(env, initial_state, task_description, cfg, worker, resize_size, settings, video_path)
    if "hold_target" in (settings.hold_between, settings.hold_stall):
        raise ValueError("hold_target requires virtual_event; legacy timelines retain their original actuation")
    if settings.step_budget not in ("control", "env"):
        raise ValueError("step_budget must be control or env")
    if settings.period_ms <= 0:
        raise ValueError("period_ms must be positive")
    if settings.observation_mode != "all_ticks" and settings.save_video:
        raise ValueError("camera-on-request modes require --no-save-video; full-frame video samples every tick")
    if settings.warmup_inferences < 0:
        raise ValueError("warmup_inferences must be nonnegative")
    env.reset()
    obs = env.set_init_state(initial_state)
    # Official LIBERO warm-up (not included in timed evaluation).
    for _ in range(settings.stabilize_steps):
        obs, _, done, _ = env.step(get_libero_dummy_action(cfg.model_family))
        if done:
            raise RuntimeError("Task terminated during initial stabilization")

    # LIBERO OffScreenRenderEnv is a wrapper; internal robosuite env has control_timestep.
    robosuite_env = getattr(env, "env", env)
    physics_dt = float(getattr(robosuite_env, "control_timestep", 0.0))
    if not isfinite(physics_dt) or physics_dt <= 0:
        raise RuntimeError("Cannot determine env.control_timestep; check robosuite version")
    period_s = settings.period_ms / 1000.0

    queue = ActionQueue(settings.mode, settings.overlap, settings.chunk_size)
    future: Future | None = None
    request_records: list[dict] = []
    action_records: list[dict] = []
    frames: list[np.ndarray] = []
    success = False
    policy_actions = 0
    hold_ticks = 0
    missed_physics_deadlines = 0
    max_deadline_lateness_ms = 0.0
    num_control_opportunities = 0
    stalled_control_opportunities = 0
    # Diagnostics are recorded without changing the control policy or pacing.
    env_step_durations_ms: list[float] = []
    observation_prepare_durations_ms: list[float] = []
    video_frame_durations_ms: list[float] = []
    tick_dispatch_timestamps: list[float] = []
    control_dispatch_timestamps: list[float] = []
    control_sim_timestamps: list[float] = []
    control_deadline_lateness_ms: list[float] = []
    action_vector_records: list[list[float]] = []
    missed_control_slots = 0
    zero_delta_between = 0
    repeated_between = 0
    zero_delta_stall = 0
    repeated_stall = 0

    # Prewarm only on an already-reset, stabilized observation. The robot does
    # not move and prewarm is excluded from episode timing / RTT calibration.
    for _ in range(settings.warmup_inferences):
        worker.submit(prepare_observation(obs, resize_size)[0], task_description, perf_counter()).result()
    # The sampling policy is enabled only after stabilization, and restored
    # before the next episode's reset (robosuite can reuse the environment).
    camera_sampler = CameraSampler(env, obs, settings.observation_mode)
    capture_records: dict[float, dict] = {}
    refresh_durations_ms: list[float] = []
    # Monotonic wall-clock drives simulated physics at a nominal real-time rate.
    start_wall = perf_counter()
    # First integration step completes after one physics interval.
    next_tick_wall = start_wall + physics_dt
    clock = DispatchClock(period_s, physics_dt, settings.timeline, start_wall)
    physics_step = 0
    # Start the first inference immediately after stabilization; the simulation
    # will continue receiving no-op commands at its fixed physics frequency.
    captured_at = perf_counter()  # initial observation from the stabilization step
    prepare_start = perf_counter()
    observation, _ = prepare_observation(obs, resize_size)
    observation_prepare_durations_ms.append((perf_counter() - prepare_start) * 1000)
    capture_records[captured_at] = {"observation_physics_step": 0, "observation_sim_s": 0.0,
                                    "camera_refresh_ms": 0.0, "observation_mode": settings.observation_mode}
    future = worker.submit(observation, task_description, captured_at)
    queue.mark_requested()

    try:
        while (num_control_opportunities if settings.step_budget == "control" else physics_step) < settings.max_action_steps:
            # Continuous variants integrate at each nominal environment tick;
            # action-only variant waits until a control deadline then calls
            # env.step exactly once (frozen virtual time between commands).
            target_wall = clock.wait_until(next_tick_wall)
            remaining = target_wall - perf_counter()
            if remaining > 0:
                sleep(remaining)
            now = perf_counter()
            late_ms = max(0.0, (now - target_wall) * 1000)
            if late_ms > 1.0 and not clock.action_only:
                missed_physics_deadlines += 1
                max_deadline_lateness_ms = max(max_deadline_lateness_ms, late_ms)

            # MuJoCo remains on this thread. The worker completes asynchronously.
            if future is not None and future.done():
                prediction: Prediction = future.result()
                installed_at = perf_counter()
                queue.complete(prediction)
                request_records.append({
                    "request_id": prediction.request_id,
                    "inference_ms": prediction.inference_ms,
                    "turnaround_ms": prediction.turnaround_ms,
                    "captured_at_s": prediction.captured_at - start_wall,
                    "finished_at_s": prediction.finished_at - start_wall,
                    "capture_to_finish_ms": (prediction.finished_at - prediction.captured_at) * 1000,
                    "finish_to_queue_install_ms": (installed_at - prediction.finished_at) * 1000,
                    **capture_records.pop(prediction.captured_at, {}),
                })
                future = None

            sim_elapsed = physics_step * physics_dt
            is_control = clock.is_due(perf_counter(), sim_elapsed)
            if clock.action_only and not is_control:
                # Should not happen outside sleep jitter; never advance virtual
                # physics without an action in this mode.
                continue

            if is_control:
                num_control_opportunities += 1
                control_sim_timestamps.append(sim_elapsed)
                cmd = queue.pop()
                hold_reason = ""
                if cmd.source == "policy":
                    action = process_action(cmd.values, cfg.model_family)
                    queue.record_applied(action)
                    policy_actions += 1
                else:
                    action = queue.hold(settings.hold_stall).values
                    stalled_control_opportunities += 1
                    hold_reason = "stall"
                    if settings.hold_stall == "repeat_last":
                        repeated_stall += 1
                    else:
                        zero_delta_stall += 1
                dispatch_at = perf_counter()
                scheduled, skipped = clock.consume(dispatch_at, sim_elapsed)
                missed_control_slots += skipped
                if settings.timeline != "sim_continuous":
                    control_deadline_lateness_ms.append(max(0.0, (dispatch_at - scheduled) * 1000))
                else:
                    control_deadline_lateness_ms.append(max(0.0, (sim_elapsed - scheduled) * 1000))
                control_dispatch_timestamps.append(dispatch_at)
                row = {
                    "physics_step": physics_step,
                    "sim_time_s": sim_elapsed,
                    "wall_time_s": dispatch_at - start_wall,
                    "request_id": cmd.request_id if cmd.source == "policy" else "",
                    "staleness_ms": (dispatch_at - cmd.captured_at) * 1000 if cmd.source == "policy" else "",
                    "prediction_to_execution_ms": (dispatch_at - cmd.prediction_finished_at) * 1000 if cmd.source == "policy" else "",
                    "source": cmd.source,
                    "hold_reason": hold_reason,
                    "deadline_lateness_ms": control_deadline_lateness_ms[-1],
                    "missed_slots_before_this_action": skipped,
                    "timeline": settings.timeline,
                    "applied_action": np.asarray(action).tolist(),
                }
                action_records.append(row)
            else:
                # In a delta-action controller, zero delta is distinct from
                # repeating the previously generated nonzero Cartesian delta.
                action = queue.hold(settings.hold_between).values
                hold_ticks += 1
                if settings.hold_between == "repeat_last":
                    repeated_between += 1
                else:
                    zero_delta_between += 1

            # Prefetch decision is already determined by the queue and the
            # action we just popped. Arm cameras *before* env.step so that
            # robosuite samples at its normal sensor phase, not at t_end.
            will_request = queue.wants_request()
            camera_sampler.prepare_step(will_request)
            step_started_at = perf_counter()
            tick_dispatch_timestamps.append(step_started_at)
            try:
                obs, _, done, _ = env.step(np.asarray(action, dtype=float).tolist())
            finally:
                camera_sampler.finish_step()
            step_finished_at = perf_counter()
            if queue.wants_request() != will_request:
                raise RuntimeError("Queue request eligibility changed inside env.step")
            env_step_durations_ms.append((step_finished_at - step_started_at) * 1000)
            # Capture corresponds to the last observation generated by env.step;
            # preparing copies may take additional time and is part of RTT.
            if not done and queue.wants_request():
                snapshot = camera_sampler.capture(obs)
                captured_at = snapshot.captured_at
                refresh_durations_ms.append(snapshot.refresh_ms)
                prepare_start = perf_counter()
                observation, _ = prepare_observation(snapshot.observation, resize_size)
                observation_prepare_durations_ms.append((perf_counter() - prepare_start) * 1000)
                capture_records[captured_at] = {
                    "observation_physics_step": physics_step + 1,
                    "observation_sim_s": (physics_step + 1) * physics_dt,
                    "camera_refresh_ms": snapshot.refresh_ms,
                    "observation_mode": settings.observation_mode,
                }
                future = worker.submit(observation, task_description, captured_at)
                queue.mark_requested()
            if settings.save_video:
                video_start = perf_counter()
                frames.append(np.ascontiguousarray(get_libero_image(obs)))
                video_frame_durations_ms.append((perf_counter() - video_start) * 1000)
            physics_step += 1
            if not clock.action_only:
                next_tick_wall = start_wall + (physics_step + 1) * physics_dt
            if done:
                success = True
                break

    finally:
        # Never let a pending old-episode inference race with the next episode.
        # This wait is excluded from control-loop elapsed time.
        episode_elapsed_s = perf_counter() - start_wall
        camera_sampler.close()
        if future is not None:
            prediction = future.result()
            request_records.append({
                "request_id": prediction.request_id,
                "inference_ms": prediction.inference_ms,
                "turnaround_ms": prediction.turnaround_ms,
                "captured_at_s": prediction.captured_at - start_wall,
                "finished_at_s": prediction.finished_at - start_wall,
                "capture_to_finish_ms": (prediction.finished_at - prediction.captured_at) * 1000,
                "finish_to_queue_install_ms": "",  # completed after episode, not installed
                **capture_records.pop(prediction.captured_at, {}),
            })

    if settings.save_video and frames:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        # Playback time corresponds to MuJoCo control ticks, not to the time
        # consumed by video encoding (the latter happens after the episode).
        fps = 1 / physics_dt
        with imageio.get_writer(str(video_path), fps=fps, codec="libx264") as writer:
            for frame in frames:
                writer.append_data(frame)

    all_latencies = [r["inference_ms"] for r in request_records]
    staleness = [float(r["staleness_ms"]) for r in action_records if r["source"] == "policy"]
    tick_intervals_ms = np.diff(tick_dispatch_timestamps) * 1000
    control_intervals_ms = np.diff(control_dispatch_timestamps) * 1000
    realized_control_intervals_ms = np.diff(control_sim_timestamps) * 1000
    result = {
        "success": success,
        "timeline": settings.timeline,
        "hold_between": settings.hold_between,
        "hold_stall": settings.hold_stall,
        "step_budget": settings.step_budget,
        "observation_mode": settings.observation_mode,
        "warmup_inferences": settings.warmup_inferences,
        "mean_camera_refresh_ms": float(np.mean(refresh_durations_ms)) if refresh_durations_ms else 0.0,
        "camera_refresh_calls": len(refresh_durations_ms),
        "missed_control_slots": missed_control_slots,
        "mean_action_deadline_lateness_ms": float(np.mean(control_deadline_lateness_ms)) if control_deadline_lateness_ms else float("nan"),
        "p95_action_deadline_lateness_ms": float(np.percentile(control_deadline_lateness_ms, 95)) if control_deadline_lateness_ms else float("nan"),
        "interstitial_zero_delta_ticks": zero_delta_between,
        "interstitial_repeat_last_ticks": repeated_between,
        "stall_zero_delta_ticks": zero_delta_stall,
        "stall_repeat_last_ticks": repeated_stall,
        "physics_steps": physics_step,
        "simulation_sec": physics_step * physics_dt,
        "wall_sec": episode_elapsed_s,
        "physics_step_ms": physics_dt * 1000,
        "control_period_requested_ms": settings.period_ms,
        "control_opportunities": num_control_opportunities,
        "policy_actions": policy_actions,
        "stalled_control_opportunities": stalled_control_opportunities,
        "interstitial_hold_ticks": hold_ticks,
        "chunks": queue.chunks_installed,
        "inference_calls": len(request_records),
        "mean_inference_ms": float(np.mean(all_latencies)) if all_latencies else float("nan"),
        "mean_staleness_ms": float(np.mean(staleness)) if staleness else float("nan"),
        "p95_staleness_ms": float(np.percentile(staleness, 95)) if staleness else float("nan"),
        "missed_physics_deadlines": missed_physics_deadlines if not clock.action_only else "",
        "physics_deadline_metric_applicable": not clock.action_only,
        "max_deadline_lateness_ms": max_deadline_lateness_ms,
        "video_path": str(video_path) if settings.save_video and frames else "",
        "real_time_factor": float(physics_step * physics_dt / episode_elapsed_s) if episode_elapsed_s else float("nan"),
        "mean_env_step_ms": float(np.mean(env_step_durations_ms)) if env_step_durations_ms else float("nan"),
        "p95_env_step_ms": float(np.percentile(env_step_durations_ms, 95)) if env_step_durations_ms else float("nan"),
        "mean_observation_prepare_ms": float(np.mean(observation_prepare_durations_ms)) if observation_prepare_durations_ms else float("nan"),
        "mean_video_frame_capture_ms": float(np.mean(video_frame_durations_ms)) if video_frame_durations_ms else 0.0,
        "mean_wall_physics_tick_ms": float(np.mean(tick_intervals_ms)) if len(tick_intervals_ms) else float("nan"),
        "p95_wall_physics_tick_ms": float(np.percentile(tick_intervals_ms, 95)) if len(tick_intervals_ms) else float("nan"),
        "mean_wall_control_interval_ms": float(np.mean(control_intervals_ms)) if len(control_intervals_ms) else float("nan"),
        "mean_sim_control_interval_ms": float(np.mean(realized_control_intervals_ms)) if len(realized_control_intervals_ms) else float("nan"),
        "env_step_exceeds_physics_tick_pct": float(100 * np.mean(np.asarray(env_step_durations_ms) > physics_dt * 1000)) if (env_step_durations_ms and not clock.action_only) else float("nan"),
        "action_interval_wall_error_mean_ms": float(np.mean(np.abs(control_intervals_ms - settings.period_ms))) if len(control_intervals_ms) else float("nan"),
        "action_interval_sim_error_mean_ms": float(np.mean(np.abs(realized_control_intervals_ms - settings.period_ms))) if len(realized_control_intervals_ms) else float("nan"),
    }
    return result, request_records, action_records
