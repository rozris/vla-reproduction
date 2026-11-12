#!/usr/bin/env python3
"""Sweep async action overlap and aggregate LIBERO benchmark CSVs.

Usage (from the OpenVLA-OFT repository root):
  python overlap_sweep.py --overlaps 0.10 0.25 0.50 0.75 --trials 10 --num-tasks 10

Each overlap keeps the original three CSVs in its own directory. Aggregated
CSV files are created separately and never change the original benchmark code.
No third-party Python packages are required by this wrapper.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from beyond_eval.calibration import load_sync_calibration
from beyond_eval.metrics import successful_task_mean, summarize_episodes
from beyond_eval import sim_settings as defaults
from beyond_eval.serving.registry import MODELS, default_checkpoint

EPISODE_NUMERIC_FIELDS = (
    "physics_steps",
    "simulation_sec",
    "wall_sec",
    "physics_step_ms",
    "control_period_requested_ms",
    "control_opportunities",
    "policy_actions",
    "stalled_control_opportunities",
    "interstitial_hold_ticks",
    "chunks",
    "inference_calls",
    "mean_inference_ms",
    "mean_staleness_ms",
    "p95_staleness_ms",
)
# Older runs lack these v2 diagnostics; aggregate only when available.
OPTIONAL_EPISODE_FIELDS = (
    "max_deadline_lateness_ms",  # blank for virtual_event; wall deadlines do not apply
    "virtual_episode_sec", "host_wall_sec", "physics_compute_wall_sec",
    "inference_compute_wall_sec", "inference_pipeline_wall_sec",
    "virtual_stall_sec", "virtual_inference_overlap_sec",
    "sensor_latency_ms", "native_sensor_phase_ms", "extra_transport_ms",
    "mean_env_step_ms", "p95_env_step_ms", "mean_observation_prepare_ms",
    "mean_video_frame_capture_ms", "mean_wall_physics_tick_ms",
    "p95_wall_physics_tick_ms", "mean_wall_control_interval_ms",
    "mean_sim_control_interval_ms", "env_step_exceeds_physics_tick_pct",
    "missed_physics_deadlines", "missed_control_slots",
    "mean_action_deadline_lateness_ms", "p95_action_deadline_lateness_ms",
    "action_interval_wall_error_mean_ms", "action_interval_sim_error_mean_ms",
    "interstitial_zero_delta_ticks", "interstitial_repeat_last_ticks",
    "stall_zero_delta_ticks", "stall_repeat_last_ticks",
    "mean_camera_refresh_ms", "camera_refresh_calls", "warmup_inferences",
)
SUMMARY_COLUMNS = [
    "mode", "timeline", "hold_between", "hold_stall", "step_budget", "suite", "overlap", "task_id", "task", "trials", "successes", "failures",
    "success_rate_pct", "successful_task_count", "zero_success_tasks", "success_virtual_task_samples",
    "avg_virtual_task_sec_success", "avg_host_wall_sec_success",
    *["avg_" + field for field in EPISODE_NUMERIC_FIELDS],
    *["avg_" + field for field in OPTIONAL_EPISODE_FIELDS],
    "stall_rate_pct", "deadline_miss_rate_pct", "real_time_factor",
    "inference_sample_count", "inference_ms_mean", "inference_ms_p95",
    "turnaround_ms_mean", "capture_to_finish_ms_mean",
    "trace_step_count", "hold_rate_pct_trace", "actual_step_interval_ms_mean",
    "actual_step_interval_ms_p95", "actual_control_hz_mean",
    "action_staleness_ms_mean", "action_staleness_ms_p95",
    "action_staleness_over_1000ms_pct", "prediction_to_execution_ms_mean",
    "actual_control_interval_ms_mean", "actual_control_interval_ms_p95",
    "actual_control_hz", "realized_control_interval_sim_ms_mean",
]


def percent(a: float, b: float):
    return 100.0 * a / b if b else None


def average(values):
    return statistics.fmean(values) if values else None


def percentile(values, q: float):
    """Interpolated percentile in 0..100, matching numpy's linear convention."""
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def numeric(row, key):
    value = row.get(key, "")
    if value is None or value == "":
        raise ValueError(f"Missing numeric column {key!r} in row: {row}")
    return float(value)


def optional_numeric(row, key):
    value = row.get(key, "")
    return float(value) if value is not None and value != "" else None


def load_csv(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Expected existing benchmark file: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def overlap_dirname(overlap: float):
    # Keep at least two decimal places, but also distinguish 0.125 from 0.12.
    label = f"{overlap:.6f}".rstrip("0").rstrip(".")
    whole, _, decimals = label.partition(".")
    return f"overlap_{whole}p{decimals.ljust(2, chr(48))}"


def group(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["task_id"]].append(row)
    return result


def summarize(episodes, inference_rows, trace_rows, suite: str, overlap: float, task_id: str):
    if not episodes:
        raise ValueError(f"No episodes for task {task_id}")
    results = []
    for row in episodes:
        value = row["success"].strip().lower()
        if value not in ("true", "false", "1", "0", "yes", "no"):
            raise ValueError(f"Unknown success value: {row['success']!r}")
        results.append(value in ("true", "1", "yes"))
    successes = sum(results)

    row = {
        "mode": "async",
        "timeline": episodes[0].get("timeline", "sim_continuous"),
        "hold_between": episodes[0].get("hold_between", "zero_delta"),
        "hold_stall": episodes[0].get("hold_stall", "zero_delta"),
        "step_budget": episodes[0].get("step_budget", "control"),
        "suite": suite,
        "overlap": overlap,
        "task_id": task_id,
        "task": episodes[0]["task"] if task_id != "ALL" else "ALL TASKS",
        "trials": len(episodes),
        "successes": successes,
        "failures": len(episodes) - successes,
        "success_rate_pct": summarize_episodes(episodes)["success_rate_task_equal_pct"],
    }
    task_metrics = summarize_episodes(episodes)
    row["successful_task_count"] = task_metrics["successful_task_count"]
    row["zero_success_tasks"] = json.dumps(task_metrics["zero_success_tasks"])
    completed = [e for e, ok in zip(episodes, results) if ok]
    virtual_success_times = [v for e in completed
                             if (v := optional_numeric(e, "virtual_task_sec")) is not None]
    host_success_times = [v for e in completed
                          if (v := optional_numeric(e, "host_wall_sec")) is not None]
    row["success_virtual_task_samples"] = len(virtual_success_times)
    row["avg_virtual_task_sec_success"] = successful_task_mean(episodes, "virtual_task_sec")
    row["avg_host_wall_sec_success"] = average(host_success_times)
    for field in EPISODE_NUMERIC_FIELDS:
        row["avg_" + field] = average([numeric(e, field) for e in episodes])
    for field in OPTIONAL_EPISODE_FIELDS:
        row["avg_" + field] = average([v for e in episodes
                                         if (v := optional_numeric(e, field)) is not None
                                         and math.isfinite(v)])

    opp = sum(numeric(e, "control_opportunities") for e in episodes)
    stalls = sum(numeric(e, "stalled_control_opportunities") for e in episodes)
    misses = sum(optional_numeric(e, "missed_physics_deadlines") or 0 for e in episodes)
    misses_applicable = all(e.get("physics_deadline_metric_applicable", "True").lower() in ("true", "1") for e in episodes)
    wall_sec = sum(numeric(e, "wall_sec") for e in episodes)
    sim_sec = sum(numeric(e, "simulation_sec") for e in episodes)
    row["stall_rate_pct"] = percent(stalls, opp)
    # Deadlines are assessed once per *physics tick*, not per policy-control opportunity.
    physics_ticks = sum(numeric(e, "physics_steps") for e in episodes)
    row["deadline_miss_rate_pct"] = percent(misses, physics_ticks) if misses_applicable else None
    row["real_time_factor"] = sim_sec / wall_sec if wall_sec else None

    times = [numeric(r, "inference_ms") for r in inference_rows]
    row["inference_sample_count"] = len(times)
    row["inference_ms_mean"] = average(times)
    row["inference_ms_p95"] = percentile(times, 95)
    row["turnaround_ms_mean"] = average([numeric(r, "turnaround_ms") for r in inference_rows])
    row["capture_to_finish_ms_mean"] = average([numeric(r, "capture_to_finish_ms") for r in inference_rows])

    row["trace_step_count"] = len(trace_rows)
    holds = sum(r["source"].strip().lower() == "hold" for r in trace_rows)
    row["hold_rate_pct_trace"] = percent(holds, len(trace_rows))
    all_staleness = [optional_numeric(r, "staleness_ms") for r in trace_rows]
    all_staleness = [v for v in all_staleness if v is not None]
    row["action_staleness_ms_mean"] = average(all_staleness)
    row["action_staleness_ms_p95"] = percentile(all_staleness, 95)
    row["action_staleness_over_1000ms_pct"] = percent(
        sum(v > 1000 for v in all_staleness), len(all_staleness)
    )
    pred_to_exec = [optional_numeric(r, "prediction_to_execution_ms") for r in trace_rows]
    row["prediction_to_execution_ms_mean"] = average([v for v in pred_to_exec if v is not None])

    # Time differences must be computed within an episode, never across resets.
    by_episode = defaultdict(list)
    for item in trace_rows:
        by_episode[(item["task_id"], item["trial"])].append(item)
    dt_values = []
    dt_control = []
    sim_control = []
    for items in by_episode.values():
        items.sort(key=lambda r: int(r["physics_step"]))
        for a, b in zip(items, items[1:]):
            dt = (numeric(b, "wall_time_s") - numeric(a, "wall_time_s")) * 1000
            if dt <= 0:
                raise ValueError("Non-monotonic control wall clock timestamps")
            dt_control.append(dt)
            sim_control.append((numeric(b, "sim_time_s") - numeric(a, "sim_time_s")) * 1000)
            # Historical compatibility: trace contains *every tick* only when
            # control period == env timestep; do not call this a physics interval otherwise.
            if int(b["physics_step"]) == int(a["physics_step"]) + 1:
                dt_values.append(dt)
    row["actual_step_interval_ms_mean"] = average(dt_values)
    row["actual_step_interval_ms_p95"] = percentile(dt_values, 95)
    row["actual_control_hz_mean"] = 1000 / row["actual_step_interval_ms_mean"] if dt_values and row["actual_step_interval_ms_mean"] > 0 else None
    row["actual_control_interval_ms_mean"] = average(dt_control)
    row["actual_control_interval_ms_p95"] = percentile(dt_control, 95)
    row["actual_control_hz"] = 1000 / row["actual_control_interval_ms_mean"] if dt_control and row["actual_control_interval_ms_mean"] > 0 else None
    row["realized_control_interval_sim_ms_mean"] = average(sim_control)
    return row


def fmt(value):
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) else ""
    return "" if value is None else value


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        w.writeheader()
        for row in rows:
            w.writerow({name: fmt(row.get(name)) for name in SUMMARY_COLUMNS})
    tmp.replace(path)


def validate_episodes(episodes, overlap, num_tasks, trials):
    expected = num_tasks * trials
    if len(episodes) != expected:
        raise ValueError(f"Overlap {overlap}: expected {expected} episodes, found {len(episodes)}")
    counts = defaultdict(set)
    for e in episodes:
        if e["mode"] != "async":
            raise ValueError(f"Non-async data in overlap {overlap}: {e['mode']}")
        if not math.isclose(numeric(e, "overlap"), overlap, rel_tol=0, abs_tol=1e-7):
            raise ValueError(f"Mismatch: requested {overlap}, got {e['overlap']}")
        if e["trial"] in counts[e["task_id"]]:
            raise ValueError(f"Repeated trial: task {e['task_id']} trial {e['trial']}")
        counts[e["task_id"]].add(e["trial"])
    for task in range(num_tasks):
        actual = counts.get(str(task), set())
        if actual != {str(t) for t in range(trials)}:
            raise ValueError(f"Task {task} has {len(actual)} trials; expected 0..{trials - 1}")
    if set(counts) != {str(t) for t in range(num_tasks)}:
        raise ValueError(f"Unexpected task IDs: {set(counts)}")


def aggregate_run(run_dir, suite, overlap, num_tasks, trials):
    episodes = load_csv(run_dir / "episodes.csv")
    inference_rows = load_csv(run_dir / "inference_requests.csv")
    trace_rows = load_csv(run_dir / "action_trace.csv")
    validate_episodes(episodes, overlap, num_tasks, trials)
    grouped_episode = group(episodes)
    grouped_infer = group(inference_rows)
    grouped_trace = group(trace_rows)

    by_task = [
        summarize(grouped_episode[str(task)], grouped_infer[str(task)],
                  grouped_trace[str(task)], suite, overlap, str(task))
        for task in range(num_tasks)
    ]
    write_csv(run_dir / "task_summary.csv", by_task)
    overall = summarize(episodes, inference_rows, trace_rows, suite, overlap, "ALL")
    return by_task, overall


def parse_args():
    ap = argparse.ArgumentParser(description="Run async overlap sweep and write task-level CSV summaries")
    ap.add_argument("--model", choices=tuple(MODELS), default="openvla_oft")
    ap.add_argument("--policy-url")
    ap.add_argument("--overlaps", type=float, nargs="+", default=[0.10, 0.25, 0.50, 0.75])
    ap.add_argument("--timeline", choices=("sim_continuous", "wall_continuous", "wall_action_only", "virtual_event"),
                    default=defaults.TIMELINE)
    ap.add_argument("--hold-between", choices=("zero_delta", "repeat_last", "hold_target"), default=defaults.HOLD_BETWEEN)
    ap.add_argument("--hold-stall", choices=("zero_delta", "repeat_last", "hold_target"), default=defaults.HOLD_STALL)
    ap.add_argument("--prefetch-timing", choices=("boundary_before_dispatch", "legacy_after_step"), default=defaults.PREFETCH_TIMING)
    ap.add_argument("--env-step-ms", type=float, default=defaults.ENV_STEP_MS)
    ap.add_argument("--step-budget", choices=("control", "env"), default=defaults.STEP_BUDGET)
    ap.add_argument("--env-horizon-policy", choices=("extend", "truncate"), default=defaults.ENV_HORIZON_POLICY)
    ap.add_argument("--observation-mode", choices=("all_ticks", "on_request", "native_on_request"), default=defaults.OBSERVATION_MODE)
    ap.add_argument("--warmup-inferences", type=int, default=defaults.WARMUP_INFERENCES)
    ap.add_argument("--sensor-latency-ms", type=float, default=defaults.SENSOR_LATENCY_MS,
                    help="Sensor delivery latency in virtual ms; native phase is preserved")
    ap.add_argument("--extra-transport-ms", type=float, default=defaults.EXTRA_TRANSPORT_MS,
                    help="Extra virtual response transport latency in ms")
    ap.add_argument("--stabilize-steps", type=int, default=None, help="Omitted means 500 ms physical stabilization")
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--checkpoint", default=None,
                    help="OpenVLA-OFT LIBERO checkpoint matching suite")
    ap.add_argument("--num-tasks", type=int, default=10)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=None,
                    help="Per-episode budget: number of env ticks if --step-budget env; "
                         "control opportunities if --step-budget control. "
                         "For comparable virtual deadlines across overlaps, use "
                         "--step-budget env --max-steps 1320 (66 s at 50 ms/tick).")
    ap.add_argument("--control-period-ms", type=float, default=defaults.CONTROL_PERIOD_MS,
                    help="Fixed-period comparison. Ignored if calibration is specified")
    ap.add_argument("--calibrate-from-sync-dir", type=Path, default=None,
                    help="Paper Eq.(5): compute a separate period for each overlap from sync RTTmax")
    ap.add_argument("--calibration-factor", type=float, default=1.5,
                    help="Eq.(5) safety factor (paper: 1.5)")
    ap.add_argument("--seed", type=int, default=7, help="Same seed across sync calibration and every overlap")
    ap.add_argument("--output-root", type=Path, default=None)
    ap.add_argument("--no-save-video", action="store_true", help="Disable video for every overlap consistently")
    ap.add_argument("--collect-only", action="store_true", help="Only aggregate existing CSV files; do not run the model")
    ap.add_argument("--resume", action="store_true", help="Skip runs with complete episodes.csv in output-root")
    ap.add_argument("--dry-run", action="store_true", help="Print calibrated periods and validation without launching inference")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.model != 'openvla_oft' and not args.policy_url:
        raise ValueError('Non-OpenVLA models require --policy-url')
    native_chunk = MODELS[args.model].chunk_size
    current_policy_metadata = None
    if args.policy_url and not args.collect_only:
        if args.dry_run and args.calibrate_from_sync_dir:
            current_policy_metadata = json.loads((args.calibrate_from_sync_dir / 'configuration.json').read_text()).get('policy_metadata')
        else:
            from beyond_eval.serving.client import RemoteInferenceWorker
            worker = RemoteInferenceWorker(args.policy_url, args.model, args.suite)
            current_policy_metadata = worker.metadata
            worker.close()
        if not current_policy_metadata:
            raise ValueError('Missing policy server metadata in remote calibration')
        if args.checkpoint is not None and args.checkpoint != current_policy_metadata['checkpoint']:
            raise ValueError('Expected checkpoint differs from server metadata')
        args.checkpoint = current_policy_metadata['checkpoint']
    if args.checkpoint is None:
        args.checkpoint = default_checkpoint(args.model, args.suite)
    if not math.isfinite(args.env_step_ms) or args.env_step_ms <= 0:
        raise ValueError("--env-step-ms must be finite and positive")
    if args.stabilize_steps is None:
        args.stabilize_steps = math.ceil(500.0 / args.env_step_ms)
    if not args.overlaps or len({round(o, 6) for o in args.overlaps}) != len(args.overlaps):
        raise ValueError("Overlap values must be unique")
    if any(not (0 < o <= 1) for o in args.overlaps):
        raise ValueError("Each overlap must satisfy 0.0 < overlap <= 1.0")
    paths = [overlap_dirname(o) for o in args.overlaps]
    if len(set(paths)) != len(paths):
        raise ValueError("Overlap values map to identical directories; use distinct values at 6 decimal precision")
    if args.observation_mode != "all_ticks" and not args.no_save_video and not args.collect_only:
        raise ValueError("camera-on-request modes require --no-save-video")
    if args.timeline == "virtual_event" and args.observation_mode == "on_request":
        raise ValueError("virtual_event requires native_on_request or all_ticks")
    if args.sensor_latency_ms < 0 or args.extra_transport_ms < 0 or not all(
            math.isfinite(v) for v in (args.sensor_latency_ms, args.extra_transport_ms)):
        raise ValueError("Sensor and transport delay must be finite and nonnegative")
    if args.stabilize_steps < 0:
        raise ValueError("--stabilize-steps must be nonnegative")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("--max-steps must be >= 1")
    if args.timeline == "virtual_event" and args.step_budget == "control" and len(args.overlaps) > 1:
        print("WARNING: --step-budget control with overlap-dependent periods gives "
              "unequal virtual episode deadlines. For fair comparisons, use "
              "--step-budget env --max-steps N and recalibrate with the "
              "same budget.", file=sys.stderr)
    if args.warmup_inferences < 0:
        raise ValueError("--warmup-inferences must be >= 0")
    if args.trials < 1 or args.trials > 50:
        raise ValueError("Use 1-50 trials; current LIBERO tasks have at most 50 initial states")
    if args.num_tasks < 1 or args.num_tasks > 10:
        raise ValueError("This runner assumes 1-10 tasks in this suite")
    if (args.collect_only or args.resume) and args.output_root is None:
        raise ValueError("--collect-only / --resume requires explicit --output-root")

    if args.calibration_factor <= 0 or args.control_period_ms <= 0:
        raise ValueError("Calibration factor and fixed control period must be >0")
    calibration = (load_sync_calibration(args.calibrate_from_sync_dir)
                   if args.calibrate_from_sync_dir is not None else None)
    if calibration is not None:
        base_cfg = json.loads((args.calibrate_from_sync_dir / "configuration.json").read_text(encoding="utf-8"))
        for key in ("timeline", "hold_between", "hold_stall", "step_budget",
                    "observation_mode", "env_horizon_policy", "warmup_inferences", "sensor_latency_ms",
                    "extra_transport_ms", "stabilize_steps", "max_steps", "seed", "suite", "checkpoint", "prefetch_timing", "env_step_ms", "model"):

            legacy_defaults = {"timeline": "sim_continuous", "hold_between": "zero_delta", "hold_stall": "zero_delta", "step_budget": "control", "observation_mode": "all_ticks", "warmup_inferences": 0, "env_horizon_policy": "extend", "prefetch_timing": "legacy_after_step", "env_step_ms": 50.0, "model": "openvla_oft"}
            baseline_value = base_cfg.get(key, legacy_defaults.get(key))
            expected_value = getattr(args, key)
            if key in ("sensor_latency_ms", "extra_transport_ms"):
                equal = baseline_value is not None and math.isclose(float(baseline_value), float(expected_value), abs_tol=1e-9)
            else:
                equal = baseline_value == expected_value
            if not equal:
                raise ValueError(f"Sync calibration mismatched field {key}: "
                                 f"sync={base_cfg.get(key)} sweep={getattr(args,key)}")
    if calibration is not None and args.policy_url:
        baseline_metadata = base_cfg.get('policy_metadata') or {}
        if baseline_metadata.get('contract_sha256') != current_policy_metadata.get('contract_sha256'):
            raise ValueError('Model server configuration changed since calibration; recalibrate')
    if calibration is not None and calibration.episode_count < 30:
        print("WARNING: paper uses 30 rollouts per task; calibration based on only "
              f"{calibration.episode_count} episodes.", file=sys.stderr)
    periods = {o: (calibration.period_ms(o, chunk_size=native_chunk, factor=args.calibration_factor)
                   if calibration is not None else args.control_period_ms)
               for o in args.overlaps}
    print("PERIODS:", {f"{o:.2f}": round(p, 3) for o,p in periods.items()}, flush=True)
    # Stage6 virtual clock operates on env.control_timestep=50 ms. Warn/refuse
    # impossible schedules BEFORE launching hours of GPU work.
    if args.timeline == "virtual_event" and any(p < args.env_step_ms - 1e-9 for p in periods.values()):
        raise ValueError(f"A calibrated virtual_event period is below {args.env_step_ms:g} ms: {periods}. "
                         "The current LIBERO control tick cannot dispatch it; change control resolution explicitly.")
    if args.dry_run:
        print("DRY RUN: calibration and configuration checks passed; no VLA inference executed.", flush=True)
        return

    root = args.output_root or Path("beyond_eval/results") / ("overlap_sweep_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    print(f"OUTPUT ROOT: {root.resolve()}", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    run_commands = []
    all_tasks = []
    all_overall = []

    for overlap in args.overlaps:
        run_dir = root / overlap_dirname(overlap)
        if not args.collect_only:
            if run_dir.exists():
                if not args.resume:
                    raise FileExistsError(f"Refusing to overwrite existing run directory: {run_dir}")
                existing = run_dir / "episodes.csv"
                if not existing.exists() or len(load_csv(existing)) != args.num_tasks * args.trials:
                    raise ValueError(f"Incomplete prior run in {run_dir}. Move it aside before retrying.")
                old_config = json.loads((run_dir / "configuration.json").read_text(encoding="utf-8"))
                if not math.isclose(float(old_config["control_period_ms"]), periods[overlap],
                                    rel_tol=1e-7, abs_tol=0.001):
                    raise ValueError(f"Resume would mix control periods for overlap={overlap}: "
                                     f"existing={old_config['control_period_ms']}, expected={periods[overlap]}")
                legacy_defaults = {"timeline": "sim_continuous", "hold_between": "zero_delta",
                                   "hold_stall": "zero_delta", "step_budget": "control",
                                   "observation_mode": "all_ticks", "warmup_inferences": 0, "env_horizon_policy": "extend", "prefetch_timing": "legacy_after_step", "env_step_ms": 50.0, "model": "openvla_oft"}
                for key in ("timeline", "hold_between", "hold_stall", "step_budget",
                            "observation_mode", "env_horizon_policy", "warmup_inferences", "sensor_latency_ms",
                            "extra_transport_ms", "stabilize_steps", "max_steps", "seed", "suite", "checkpoint", "prefetch_timing", "env_step_ms", "model"):
                    if old_config.get(key, legacy_defaults.get(key)) != getattr(args, key):
                        raise ValueError(f"Resume config mismatch for {key} at overlap={overlap}")
                if args.policy_url and (old_config.get('policy_metadata') or {}).get('contract_sha256') != current_policy_metadata.get('contract_sha256'):
                    raise ValueError('Resume would mix policy server configurations')
                print(f"SKIP completed: overlap={overlap:.2f}", flush=True)
            else:
                cmd = [
                    sys.executable, "-m", "beyond_eval.run_benchmark",
                    "--model", args.model,
                    *(["--policy-url", args.policy_url] if args.policy_url else []),
                    "--mode", "async", "--overlap", str(overlap),
                    "--suite", args.suite, "--checkpoint", args.checkpoint,
                    "--num-tasks", str(args.num_tasks),
                    "--trials", str(args.trials),
                    *(["--max-steps", str(args.max_steps)] if args.max_steps is not None else []),
                    "--control-period-ms", str(periods[overlap]),
                    "--output-dir", str(run_dir),
                    "--prefetch-timing", args.prefetch_timing, "--env-step-ms", str(args.env_step_ms),
                    "--timeline", args.timeline, "--hold-between", args.hold_between,
                    "--hold-stall", args.hold_stall, "--step-budget", args.step_budget,
                    "--env-horizon-policy", args.env_horizon_policy,
                    "--observation-mode", args.observation_mode,
                    "--warmup-inferences", str(args.warmup_inferences),
                    "--sensor-latency-ms", str(args.sensor_latency_ms),
                    "--extra-transport-ms", str(args.extra_transport_ms),
                    "--stabilize-steps", str(args.stabilize_steps),
                ]
                if args.seed is not None:
                    cmd.extend(["--seed", str(args.seed)])
                if args.no_save_video:
                    cmd.append("--no-save-video")
                print(f"RUN: overlap={overlap:.2f} : {' '.join(cmd)}", flush=True)
                run_commands.append(cmd)
                subprocess.run(cmd, check=True)
        task_rows, overall_row = aggregate_run(run_dir, args.suite, overlap, args.num_tasks, args.trials)
        all_tasks.extend(task_rows)
        all_overall.append(overall_row)
        # Write interim summaries too; completed runs are not lost if a later one fails.
        write_csv(root / "overlap_task_summary.csv", all_tasks)
        write_csv(root / "overlap_overall_summary.csv", all_overall)
        print(f"AGGREGATED overlap={overlap:.2f}: {len(task_rows)} tasks / {overall_row['trials']} trials, success={overall_row['success_rate_pct']:.2f}%", flush=True)

    manifest = {
        "description": "Async overlap sweep; existing benchmark CSVs preserved",
        "model": args.model, "policy_url": args.policy_url, "policy_metadata": current_policy_metadata,
        "chunk_size": native_chunk,
        "suite": args.suite,
        "checkpoint": args.checkpoint,
        "num_tasks": args.num_tasks,
        "trials_per_task": args.trials,
        "max_steps": args.max_steps,
        "budget_note": "For virtual_event, use step_budget=env and a common max_steps to fix virtual evaluation time across overlaps",
        "overlaps": args.overlaps,
        "mode": "async",
        "timeline": args.timeline,
        "prefetch_timing": args.prefetch_timing,
        "env_step_ms": args.env_step_ms,
        "hold_between": args.hold_between,
        "hold_stall": args.hold_stall,
        "step_budget": args.step_budget,
        "observation_mode": args.observation_mode,
        "warmup_inferences": args.warmup_inferences,
        "sensor_latency_ms": args.sensor_latency_ms,
        "extra_transport_ms": args.extra_transport_ms,
        "stabilize_steps": args.stabilize_steps,
        "control_period_ms": args.control_period_ms if calibration is None else None,
        "control_period_mode": "paper_eq5_calibrated" if calibration is not None else "fixed",
        "control_period_ms_by_overlap": {str(o): periods[o] for o in args.overlaps},
        "calibration": calibration.as_json() if calibration is not None else None,
        "calibration_factor": args.calibration_factor if calibration is not None else None,
        "note": "Calibration RTT is measured in local threads; does not include WebSocket latency",
        "seed_argument": args.seed,
        "no_save_video": args.no_save_video,
        "collect_only": args.collect_only,
        "run_commands": run_commands,
        "metric_notes": {
            "avg_*": "Unweighted arithmetic mean of episode-level values across trials",
            "success_rate_pct": "Mean task-level success rate * 100 (tasks equally weighted)",
            "stall_rate_pct": "Sum(stalled_control_opportunities) / Sum(control_opportunities) * 100",
            "deadline_miss_rate_pct": "Sum(missed_physics_deadlines) / Sum(physics_steps) * 100",
            "real_time_factor": "Sum(simulation_sec) / Sum(wall_sec); host throughput only for virtual_event, NOT virtual robot task speed",
            "avg_virtual_task_sec_success": "Mean of within-task successful virtual completion means; excludes tasks with zero successes, reported separately",
            "inference_ms_mean": "Mean of all inference requests (not episode means)",
            "action_staleness_ms_mean": "Mean over policy actions with a nonempty staleness_ms",
            "actual_step_interval_ms_mean": "Legacy: consecutive control trace samples separated by exactly one physics tick (undefined at longer control periods)",
            "actual_control_interval_ms_mean": "Mean interval between all successive action-dispatch opportunities within episodes",
            "realized_control_interval_sim_ms_mean": "Mean simulated interval between action-dispatch opportunities (quantized to env timestep)",
        },
    }
    (root / "sweep_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nFINISHED:", flush=True)
    print(" ", (root / "overlap_task_summary.csv").resolve(), flush=True)
    print(" ", (root / "overlap_overall_summary.csv").resolve(), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
