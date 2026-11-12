"""Run time-paced synchronous/asynchronous OpenVLA-OFT + LIBERO evaluation.

From OpenVLA-OFT repository root:
    python -m beyond_eval.run_benchmark --mode sync --num-tasks 1
    python -m beyond_eval.run_benchmark --mode async --overlap 0.10 --num-tasks 10
"""
from __future__ import annotations

import os
# Must precede robosuite/MuJoCo imports.
os.environ.setdefault("MUJOCO_GL", "osmesa")

import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from types import SimpleNamespace
from .serving.registry import MODELS, default_checkpoint

from .environment import create_libero_env
from .mujoco_controller import EpisodeSettings, run_episode
from . import sim_settings as defaults
from .timebase import TIMELINES


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", choices=tuple(MODELS), default="openvla_oft")
    parser.add_argument("--policy-url", help="Common WebSocket policy server; required for non-OpenVLA models")
    parser.add_argument("--policy-timeout-s", type=float, default=180.)
    parser.add_argument("--mode", choices=("sync", "async"), default="sync")
    parser.add_argument("--overlap", type=float, default=0.10,
                        help="Fraction of an action chunk left when async prefetch starts; e.g. 0.10")
    parser.add_argument("--control-period-ms", type=float, default=defaults.CONTROL_PERIOD_MS,
                        help="Action dispatch period. MuJoCo physics still runs at env.control_timestep")
    parser.add_argument("--rtt-max-ms", type=float, default=None,
                        help="Override period with paper Eq.5: 1.5*RTTmax/ceil(chunk_size*overlap). Only valid for async")
    parser.add_argument("--chunk-size", type=int, default=None,
                        help="Executed chunk length; defaults to 8/16/10/16 for OFT/GR00T/pi05/Cosmos")
    parser.add_argument("--timeline", choices=TIMELINES,
                        default=defaults.TIMELINE, help="Control time and simulator integration policy (ablation)")
    parser.add_argument("--hold-between", choices=("zero_delta", "repeat_last", "hold_target"),
                        default=defaults.HOLD_BETWEEN, help="Command between dispatched actions in continuous modes")
    parser.add_argument("--hold-stall", choices=("zero_delta", "repeat_last", "hold_target"),
                        default=defaults.HOLD_STALL, help="Command when no queued action is available")
    parser.add_argument("--prefetch-timing", choices=("boundary_before_dispatch", "legacy_after_step"), default=defaults.PREFETCH_TIMING)
    parser.add_argument("--env-step-ms", type=float, default=defaults.ENV_STEP_MS, help="Environment tick; must be a multiple of MuJoCo model timestep")
    parser.add_argument("--env-horizon-policy", choices=("extend", "truncate"),
                        default=defaults.ENV_HORIZON_POLICY,
                        help="virtual_event: extend robosuite horizon to satisfy control budget, or truncate at original horizon")
    parser.add_argument("--step-budget", choices=("control", "env"), default=defaults.STEP_BUDGET,
                        help="Count max-steps by control opportunities or environment updates")
    parser.add_argument("--observation-mode", choices=("all_ticks", "on_request", "native_on_request"), default=defaults.OBSERVATION_MODE,
                        help="all_ticks renders camera every environment tick; on_request captures only on inference requests")
    parser.add_argument("--warmup-inferences", type=int, default=defaults.WARMUP_INFERENCES,
                        help="Untimed model predictions before the episode; keep same policy for calibration and sweep")
    parser.add_argument("--sensor-latency-ms", type=float, default=defaults.SENSOR_LATENCY_MS,
                        help="Virtual time between native sensor sample and availability to VLA; default 2ms")
    parser.add_argument("--extra-transport-ms", type=float, default=defaults.EXTRA_TRANSPORT_MS,
                        help="Synthetic model-return transfer delay added after measured pipeline")
    parser.add_argument("--suite", choices=("libero_spatial", "libero_object", "libero_goal", "libero_10"),
                        default="libero_spatial")
    parser.add_argument("--checkpoint", type=str,
                        default=None)
    parser.add_argument("--task-id", type=int, default=None,
                        help="Evaluate exactly this zero-based task ID instead of first --num-tasks")
    parser.add_argument("--num-tasks", type=int, default=10)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Max action/control opportunities (default matches upstream suite TASK_MAX_STEPS)")
    parser.add_argument("--stabilize-steps", type=int, default=None, help="Warmup env ticks; omitted means 500 ms physical time")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-video", action=argparse.BooleanOptionalAction, default=defaults.SAVE_VIDEO)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.model != "openvla_oft" and not args.policy_url:
        parser.error("Non-OpenVLA models require --policy-url; launch the corresponding model server")
    native_chunk = MODELS[args.model].chunk_size
    if args.chunk_size is None: args.chunk_size = native_chunk
    if args.policy_url and args.chunk_size != native_chunk:
        parser.error("Remote benchmark uses the declared full chunk size; truncation must be a separately configured experiment")
    if args.policy_url and args.timeline != "virtual_event":
        parser.error("Remote policies currently require --timeline virtual_event")
    if args.policy_url is None and args.checkpoint is None:
        args.checkpoint = default_checkpoint(args.model, args.suite)
    if not math.isfinite(args.policy_timeout_s) or args.policy_timeout_s <= 0:
        parser.error("--policy-timeout-s must be finite and positive")

    if args.timeline != "virtual_event" and "hold_target" in (args.hold_between, args.hold_stall):
        parser.error("hold_target requires --timeline virtual_event")
    if not math.isfinite(args.env_step_ms) or args.env_step_ms <= 0:
        parser.error("--env-step-ms must be finite and positive")
    if args.stabilize_steps is None:
        args.stabilize_steps = math.ceil(500.0 / args.env_step_ms)
    if args.stabilize_steps < 0:
        parser.error("--stabilize-steps must be nonnegative")
    if not (0 < args.overlap <= 1):
        parser.error("--overlap must be in (0, 1]")
    if not (1 <= args.chunk_size <= native_chunk):
        parser.error(f"--chunk-size must be in [1, {native_chunk}] for {args.model}")
    if args.control_period_ms <= 0 or args.num_tasks <= 0 or args.trials <= 0:
        parser.error("--control-period-ms, --num-tasks and --trials must be positive")
    if args.sensor_latency_ms < 0 or args.extra_transport_ms < 0 or not math.isfinite(args.sensor_latency_ms) or not math.isfinite(args.extra_transport_ms):
        parser.error("sensor/transport delay must be finite and nonnegative")
    if args.timeline == "virtual_event" and args.observation_mode == "on_request":
        parser.error("virtual_event requires native_on_request or all_ticks; on_request has a known sensor-phase mismatch")
    if args.observation_mode != "all_ticks" and args.save_video:
        parser.error("--observation-mode other than all_ticks requires --no-save-video")
    if args.warmup_inferences < 0:
        parser.error("--warmup-inferences must be >= 0")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be > 0")
    if args.rtt_max_ms is not None:
        if args.rtt_max_ms <= 0 or args.mode != "async":
            parser.error("--rtt-max-ms requires --mode async and a positive value")
        n = math.ceil(args.chunk_size * args.overlap)
        args.control_period_ms = 1.5 * args.rtt_max_ms / n
    if args.timeline == "virtual_event" and args.control_period_ms < args.env_step_ms:
        parser.error("Action period must be >= --env-step-ms")
    if args.suite != "libero_spatial" and args.checkpoint and "libero-spatial" in args.checkpoint:
        parser.error("Provide a matching --checkpoint for the chosen --suite")
    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = Path("beyond_eval/results") / f"{stamp}_{args.mode}_p{args.overlap:.2f}"
    return args


def write_csv(filename: Path, records: list[dict]) -> None:
    if not records:
        return
    with filename.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    args = options()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Use a new empty output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== Beyond-style timed LIBERO research prototype ===", flush=True)
    print("mode:", args.mode, "overlap:", args.overlap,
          "period:", round(args.control_period_ms, 2), "ms", flush=True)
    print("RTT includes WebSocket transport" if args.policy_url else "Local RTT excludes WebSocket transport")
    if args.timeline == "virtual_event":
        print("VIRTUAL EVENT: inference is measured while virtual physics is frozen, then replayed causally; not true GPU/physics concurrency")
    print("TIMELINE:", args.timeline, "holds:", args.hold_between, args.hold_stall,
          "budget:", args.step_budget, "observation_mode:", args.observation_mode)
    if args.timeline == "wall_action_only":
        print("WARNING: virtual MuJoCo time does not advance between action dispatches.")
    import random
    from libero.libero import benchmark
    TASK_MAX_STEPS = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}
    policy_metadata = None
    if args.policy_url:
        from .serving.client import RemoteInferenceWorker
        worker = RemoteInferenceWorker(args.policy_url, args.model, args.suite, args.policy_timeout_s)
        policy_metadata = worker.metadata
        if args.checkpoint is not None and args.checkpoint != policy_metadata['checkpoint']:
            worker.close()
            raise ValueError('Expected checkpoint differs from policy server metadata')
        args.checkpoint = policy_metadata['checkpoint']
        cfg = SimpleNamespace(model_family='remote_libero', env_img_res=256)
        resize_size = 256  # Raw images sent unchanged; all transforms are model-side.
        gpu_name = policy_metadata['device']
        random.seed(args.seed); np.random.seed(args.seed)
    else:
        import torch
        from experiments.robot.libero.run_libero_eval import GenerateConfig, initialize_model
        from experiments.robot.robot_utils import get_image_resize_size, set_seed_everywhere
        from .inference_worker import InferenceWorker
        if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU unavailable')
        gpu_name = torch.cuda.get_device_name(0)
        set_seed_everywhere(args.seed)
        cfg = GenerateConfig(pretrained_checkpoint=args.checkpoint, task_suite_name=args.suite,
            num_trials_per_task=args.trials, use_l1_regression=True, use_diffusion=False,
            use_film=False, num_images_in_input=2, use_proprio=True, load_in_8bit=False,
            load_in_4bit=True, center_crop=True, num_open_loop_steps=args.chunk_size,
            num_steps_wait=args.stabilize_steps, seed=args.seed)
        model, action_head, proprio_projector, noisy_action_projector, processor = initialize_model(cfg)
        for net in (model, action_head, proprio_projector, noisy_action_projector):
            if net is not None: net.eval()
        resize_size = get_image_resize_size(cfg)
        worker = InferenceWorker(cfg, model, processor, action_head, proprio_projector, noisy_action_projector)
    print('Policy GPU:', gpu_name, 'model:', args.model)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task_ids = [args.task_id] if args.task_id is not None else list(range(min(args.num_tasks, suite.n_tasks)))
    if any(task_id < 0 or task_id >= suite.n_tasks for task_id in task_ids):
        raise ValueError(f"task IDs must be 0..{suite.n_tasks - 1}")

    (args.output_dir / "configuration.json").write_text(
        json.dumps({**vars(args), "output_dir": str(args.output_dir),
                    "gpu_name": gpu_name, "policy_metadata": policy_metadata,
                    "reproduction_note": "Stage6: virtual robot-time; measured GPU latency replayed; simulation host time excluded; paper timebase unspecified",
                    "implementation_stage": "closed_loop_semantics_v2",
                    "control_semantics_version": 2, "model_load_in_4bit": (policy_metadata["load_in_4bit"] if policy_metadata else cfg.load_in_4bit)},
                   indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    summary_rows: list[dict] = []
    request_rows: list[dict] = []
    trace_rows: list[dict] = []
    completed = 0
    successes = 0

    try:
        for task_id in task_ids:
            task = suite.get_task(task_id)
            initial_states = suite.get_task_init_states(task_id)
            if args.trials > len(initial_states):
                raise ValueError(f"task={task_id}: only {len(initial_states)} initial states available")
            env, task_description = create_libero_env(task, resolution=cfg.env_img_res, env_step_ms=args.env_step_ms)
            try:
                for trial_id in range(args.trials):
                    print(f"\nTask {task_id+1}/{suite.n_tasks}, trial {trial_id+1}/{args.trials}: {task_description}",
                          flush=True)
                    video = args.output_dir / "videos" / f"task{task_id:02d}_trial{trial_id:02d}.mp4"
                    settings = EpisodeSettings(
                        mode=args.mode, overlap=args.overlap,
                        period_ms=args.control_period_ms,
                        chunk_size=args.chunk_size,
                        max_action_steps=args.max_steps or TASK_MAX_STEPS[args.suite],
                        stabilize_steps=args.stabilize_steps,
                        save_video=args.save_video, output_dir=args.output_dir,
                        timeline=args.timeline, hold_between=args.hold_between,
                        hold_stall=args.hold_stall, step_budget=args.step_budget,
                        observation_mode=args.observation_mode,
                        warmup_inferences=args.warmup_inferences,
                        sensor_latency_ms=args.sensor_latency_ms,
                        extra_transport_ms=args.extra_transport_ms,
                        env_horizon_policy=args.env_horizon_policy,
                        prefetch_timing=args.prefetch_timing,
                    )
                    result, requests, actions = run_episode(
                        env, initial_states[trial_id], task_description,
                        cfg, worker, resize_size, settings, video,
                    )
                    completed += 1
                    successes += int(result["success"])
                    summary_rows.append({"task_id": task_id, "trial": trial_id,
                                         "task": task_description, "mode": args.mode,
                                         "overlap": args.overlap, **result})
                    request_rows.extend({"task_id": task_id, "trial": trial_id, **r} for r in requests)
                    trace_rows.extend({"task_id": task_id, "trial": trial_id, **r} for r in actions)
                    for name, data in (("episodes.csv", summary_rows),
                                       ("inference_requests.csv", request_rows),
                                       ("action_trace.csv", trace_rows)):
                        write_csv(args.output_dir / name, data)
                    print(f"result success={result['success']}  policy={result['policy_actions']} "
                          f"stall={result['stalled_control_opportunities']} "
                          f"sim={result['simulation_sec']:.2f}s host={result['wall_sec']:.2f}s  "
                          f"mean inference={result['mean_inference_ms']:.1f}ms "
                          f"deadline misses={result['missed_physics_deadlines']}", flush=True)
                    if args.timeline == 'virtual_event':
                        print(f"  finish={result['termination_reason']} "
                              f"horizon={result['env_horizon_original']}->"
                              f"{result['env_horizon_effective']} "
                              f"required_env_steps={result['env_horizon_required_steps']}", flush=True)
            finally:
                env.close()
    finally:
        worker.close()

    print(f"\nSuccess rate: {successes}/{completed} = {100*successes/completed:.1f}%")
    print("Results:", args.output_dir.resolve())
    print("Note: Compare physics deadline misses and staleness between modes before interpreting success rates.")


if __name__ == "__main__":
    main()
