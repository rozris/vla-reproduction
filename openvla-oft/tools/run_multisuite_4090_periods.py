#!/usr/bin/env python3
"""RTX4090 paper-period intervention using local GPU; 4 suites x 10 tasks x 5 trials x 3 overlaps.

Never edits benchmark code or baseline results. Resume by completed audited task batches.
Run from the OpenVLA-OFT repository root with tools/run_multisuite_night.py installed.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import statistics
import sys

# Direct script execution starts sys.path at tools/, not the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beyond_eval.metrics import successful_task_mean, summarize_episodes

from run_multisuite_night import (
    SUITES, OVERLAPS, say, csv_rows, read_json, save_csv, overlap_name,
    evaluate, requirement, done, wait_for_idle,
)

PAPER_4090_PERIOD_MS = {0.10: 223.0, 0.25: 111.5, 0.50: 55.8}
DEFAULT_OUTPUT = Path("beyond_eval/results/multisuite_4090_period_pilot5")
DEFAULT_BASELINE = Path("beyond_eval/results/multisuite_pilot5")
TRIALS = 5


def good(row):
    return str(row.get("success", "")).lower() in ("true", "1")


def mean(rows, key, success_only=False):
    vals = []
    for r in rows:
        if success_only and not good(r):
            continue
        try:
            v = r.get(key, "")
            if v not in ("", None):
                vals.append(float(v))
        except (TypeError, ValueError):
            pass
    return round(statistics.fmean(vals), 5) if vals else ""


def percent(num, den):
    return round(100.0 * num / den, 4) if den else ""


def validate_reference(root, opts):
    manifest = root / "pilot_manifest.json"
    index = root / "pilot_episodes_index.csv"
    if not manifest.exists() or not index.exists():
        say(f"WARNING: older 600-episode baseline not found at {root}; new experiment can run, comparison will be skipped")
        return {}
    cfg = read_json(manifest)
    checks = {
        "seed": opts.seed, "trials": TRIALS, "sensor_latency_ms": opts.sensor_latency_ms,
        "short_max_steps": opts.short_max_steps, "long_max_steps": opts.long_max_steps,
    }
    for key, val in checks.items():
        if cfg.get(key) != val:
            raise RuntimeError(f"Baseline condition mismatch: {key}: {cfg.get(key)!r} vs {val!r}. Use matching options or different baseline")
    rows = csv_rows(index)
    lookup = {}
    for r in rows:
        key = (r["suite"], float(r["overlap"]), int(r["task_id"]), int(r["trial"]))
        if key in lookup:
            raise RuntimeError(f"Duplicate old trial in {index}: {key}")
        lookup[key] = r
    say(f"Baseline loaded: {len(lookup)} episodes from {index}")
    return lookup


def write_reports(root, baseline, opts):
    """Scans audited batches on disk and emits progress and matched baseline comparisons.

    Called after every completed batch, so interruption leaves useful reports.
    """
    episodes = []
    summary = []
    paired = []
    for suite in SUITES:
        for overlap in OVERLAPS:
            period = PAPER_4090_PERIOD_MS[overlap]
            full = []
            valid_tasks = []
            for task in range(10):
                limit = opts.long_max_steps if suite == "libero_10" else opts.short_max_steps
                dest = root / "overlaps" / suite / overlap_name(overlap) / f"task_{task:02d}"
                required = requirement(suite, opts, "async", overlap, period, limit, TRIALS, task)
                if not dest.exists():
                    continue
                if not done(dest, TRIALS, required):
                    continue
                current = csv_rows(dest / "episodes.csv")
                if len(current) != TRIALS:
                    continue
                valid_tasks.append(task)
                for r in current:
                    e = dict(r)
                    e["suite"] = suite
                    e["task_id"] = str(task)
                    e["overlap"] = str(overlap)
                    e["period_ms"] = str(period)
                    e["source_dir"] = str(dest)
                    episodes.append(e)
                full.extend(current)
                base = [baseline.get((suite, overlap, task, trial)) for trial in range(TRIALS)] if baseline else []
                if len(base) == TRIALS and all(base):
                    baseline_success = sum(good(b) for b in base)
                    new_success = sum(good(r) for r in current)
                    both = sum(good(base[trial]) and good(current[trial]) for trial in range(TRIALS))
                    paired.append({
                        "suite": suite, "task_id": task, "overlap": overlap,
                        "old_period_ms": float(read_json(opts.baseline_root / "pilot_manifest.json")["periods"][suite][str(overlap)]),
                        "paper4090_period_ms": period,
                        "episodes": TRIALS, "old_successes": baseline_success,
                        "new_successes": new_success,
                        "old_success_pct": percent(baseline_success, TRIALS),
                        "new_success_pct": percent(new_success, TRIALS),
                        "success_delta_pp": percent(new_success-baseline_success, TRIALS),
                        "both_successes": both,
                        "old_virtual_success_sec": mean(base,"virtual_task_sec", True),
                        "new_virtual_success_sec": mean(current,"virtual_task_sec", True),
                        "old_staleness_ms": mean(base,"mean_staleness_ms"),
                        "new_staleness_ms": mean(current,"mean_staleness_ms"),
                    })
            succeeded = sum(good(r) for r in full)
            stalls = sum(float(r.get("stalled_control_opportunities") or 0) for r in full)
            opportunities = sum(float(r.get("control_opportunities") or 0) for r in full)
            summary.append({
                "suite": suite, "overlap": overlap, "period_ms": period,
                "completed_tasks": len(valid_tasks), "episodes": len(full),
                "successes": succeeded, "success_rate_pct": summarize_episodes(full)["success_rate_task_equal_pct"] if full else "",
                "mean_virtual_success_sec": successful_task_mean(full, "virtual_task_sec"),
                "mean_staleness_ms": mean(full,"mean_staleness_ms"),
                "stall_pct": percent(stalls, opportunities),
                "mean_host_wall_sec": mean(full,"host_wall_sec"),
            })
    save_csv(root / "progress_summary.csv", summary)
    if episodes:
        save_csv(root / "episodes_index.csv", episodes)
    if paired:
        save_csv(root / "matched_comparison_by_task.csv", paired)
        pooled = []
        for suite in SUITES:
            for overlap in OVERLAPS:
                subset = [r for r in paired if r["suite"] == suite and float(r["overlap"]) == overlap]
                if not subset: continue
                n = sum(r["episodes"] for r in subset)
                old_n = sum(r["old_successes"] for r in subset)
                new_n = sum(r["new_successes"] for r in subset)
                pooled.append({
                    "suite": suite, "overlap": overlap, "matched_tasks": len(subset),
                    "matched_episodes": n, "baseline_successes": old_n,
                    "paper4090_successes": new_n,
                    "baseline_sr_pct": percent(old_n,n),
                    "paper4090_sr_pct": percent(new_n,n),
                    "delta_success_pp": percent(new_n-old_n,n),
                })
        save_csv(root / "matched_comparison_summary.csv", pooled)
    return len(episodes)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--baseline-root", type=Path, default=DEFAULT_BASELINE)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sensor-latency-ms", type=float, default=2.0)
    ap.add_argument("--short-max-steps", type=int, default=3000)
    ap.add_argument("--long-max-steps", type=int, default=5200)
    ap.add_argument("--suites", nargs="+", choices=list(SUITES), default=list(SUITES))
    ap.add_argument("--tasks", nargs="+", type=int, default=list(range(10)),
                    help="Subset for smoke test; rerun without this option to finish all 10 tasks")
    ap.add_argument("--overlaps", nargs="+", type=float, choices=OVERLAPS, default=list(OVERLAPS))
    ap.add_argument("--wait-idle", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if (not all(0<=t<10 for t in args.tasks) or len(set(args.tasks))!=len(args.tasks)
            or args.sensor_latency_ms<0 or args.short_max_steps<=0 or args.long_max_steps<=0):
        ap.error("Invalid task IDs or timing settings")
    cwd = Path.cwd().resolve()
    if not (cwd / "beyond_eval" / "run_benchmark.py").exists() or not (cwd / "tools" / "run_multisuite_night.py").exists():
        ap.error("Run from OpenVLA-OFT root and keep tools/run_multisuite_night.py installed")
    args.root = (cwd / args.root).resolve()
    args.baseline_root = (cwd / args.baseline_root).resolve()
    if args.root == args.baseline_root or args.root == (cwd / "beyond_eval/results/multisuite_paper_scale").resolve():
        ap.error("Never overwrite the baseline experiment results")
    os.environ.setdefault("HF_HOME", str(Path.home()/"vla-reproduction/hf-cache"))
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    say(f"RTX4090 PERIOD ONLY; inference GPU is still local (e.g., 4070 SUPER). 10%=223ms, 25%=111.5ms, 50%=55.8ms")
    say(f"PLAN: {len(args.suites)} suites * {len(args.tasks)} tasks * {len(args.overlaps)} overlaps * 5 trials = {len(args.suites)*len(args.tasks)*len(args.overlaps)*5} episodes")
    say(f"output={args.root}; baseline={args.baseline_root}")
    if args.dry_run:
        for suite in args.suites:
            for overlap in args.overlaps:
                print(f"  {suite} p={overlap} action_period={PAPER_4090_PERIOD_MS[overlap]}ms")
        return
    wait_for_idle(args.wait_idle)
    baseline = validate_reference(args.baseline_root, args)
    args.root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.root / "experiment_manifest.json"
    expected = {
        "name": "RTX4090 action periods on local GPU (not RTX4090 GPU reproduction)",
        "paper_version": "arxiv:2610.05062v2 Table 7 OpenVLA-OFT RTX4090",
        "paper_period_ms": {str(k):v for k,v in PAPER_4090_PERIOD_MS.items()},
        "seed": args.seed, "trials": TRIALS, "short_max_steps": args.short_max_steps,
        "long_max_steps": args.long_max_steps, "sensor_latency_ms": args.sensor_latency_ms,
        "mode":"async", "timeline":"virtual_event", "observation_mode":"native_on_request",
        "hold_between":"zero_delta", "hold_stall":"zero_delta", "step_budget":"env",
        "env_horizon_policy":"extend", "warmup_inferences":1, "stabilize_steps":10,
        "checkpoints": SUITES,
    }
    if manifest_path.exists():
        if read_json(manifest_path) != expected:
            raise RuntimeError(f"Experiment manifest differs: {manifest_path}. Change --root")
    else:
        manifest_path.write_text(json.dumps(expected, ensure_ascii=False, indent=2), encoding="utf-8")
    n = write_reports(args.root,baseline,args)
    say(f"INITIAL PROGRESS: {n}/600 audited episodes")
    for task in args.tasks:
        for suite in args.suites:
            limit = args.long_max_steps if suite == "libero_10" else args.short_max_steps
            for overlap in args.overlaps:
                dest = args.root / "overlaps" / suite / overlap_name(overlap) / f"task_{task:02d}"
                evaluate(dest, suite, args, limit, "async", overlap,
                         PAPER_4090_PERIOD_MS[overlap], TRIALS, cwd, task_id=task)
                n = write_reports(args.root,baseline,args)
                say(f"PROGRESS {n}/600 audited episodes; last={suite} task={task} p={overlap}")
    say(f"SELECTED WORK FINISHED. Total currently recorded={n}/600; {args.root}")
    if n == 600:
        say("ALL DONE: full 600-episode paper-period intervention and matched comparison")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        say("Interrupted; completed and audited batches remain. Rerun the same command to resume.")
        sys.exit(130)
    except Exception as e:
        say("ERROR: " + repr(e))
        raise
