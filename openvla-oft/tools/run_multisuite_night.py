#!/usr/bin/env python3
"""Checkpointed multi-suite Beyond LLM Section-5 reproduction study.

Runs suite-specific OpenVLA-OFT checkpoints; per-suite sync calibration; then
3 overlap levels x 10 tasks x N rollouts, storing each task atomically. It
never modifies the existing evaluator code or any running experiment output.

This runner is a research convenience, NOT a faithful reimplementation of
undocumented timing in the source paper. Use in the OpenVLA-OFT repo root.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
from pathlib import Path

import shutil
import statistics
import subprocess
import sys
import time

# Direct script execution starts sys.path at tools/, not the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beyond_eval.metrics import successful_task_mean, summarize_episodes

SUITES = {
    "libero_10": "moojink/openvla-7b-oft-finetuned-libero-10",
    "libero_spatial": "moojink/openvla-7b-oft-finetuned-libero-spatial",
    "libero_object": "moojink/openvla-7b-oft-finetuned-libero-object",
    "libero_goal": "moojink/openvla-7b-oft-finetuned-libero-goal",
}
DEFAULT_ORDER = tuple(SUITES)
OVERLAPS = (0.10, 0.25, 0.50)

def say(s):
    print(f"[{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {s}", flush=True)

def csv_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))

def match_config(cfg, required, path):
    for k, v in required.items():
        actual = cfg.get(k, {"prefetch_timing": "legacy_after_step", "env_step_ms": 50.0}.get(k))
        if isinstance(v, (float, int)) and not isinstance(v, bool):
            try:
                if not math.isclose(float(actual), float(v), rel_tol=1e-7, abs_tol=1e-6):
                    raise ValueError
            except (TypeError, ValueError):
                raise RuntimeError(f"既存結果の設定不一致: {path}, {k}: actual={actual!r}, expected={v!r}")
        elif actual != v:
            raise RuntimeError(f"既存結果の設定不一致: {path}, {k}: actual={actual!r}, expected={v!r}")

def done(directory, expected, required):
    config = directory / "configuration.json"
    ep = directory / "episodes.csv"
    req = directory / "inference_requests.csv"
    act = directory / "action_trace.csv"
    if not all(p.is_file() for p in (config, ep, req, act)):
        return False
    match_config(read_json(config), required, config)
    rows = csv_rows(ep)
    if len(rows) != expected or len({(r["task_id"], r["trial"]) for r in rows}) != expected:
        return False
    # Action traces can be very large. Avoid loading full traces whenever
    # progress is recomputed; the saved audit already validated their rows.
    if req.stat().st_size < 100 or act.stat().st_size < 100:
        return False
    audit = directory / "virtual_timing_audit.json"
    if not audit.is_file():
        return False
    audit_data = read_json(audit)
    return (audit_data.get("pass") is True and
            audit_data.get("stats", {}).get("episodes") == expected)

def archive_incomplete(directory):
    if not directory.exists():
        return
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    renamed = directory.with_name(directory.name + ".incomplete_" + stamp)
    idx = 1
    while renamed.exists():
        renamed = directory.with_name(directory.name + f".incomplete_{stamp}_{idx}")
        idx += 1
    directory.rename(renamed)
    say(f"不完全な出力を保管: {directory} -> {renamed}")

def run(args, logfile, cwd):
    logfile.parent.mkdir(parents=True, exist_ok=True)
    say("実行開始: " + " ".join(str(x) for x in args))
    with logfile.open("w", encoding="utf8") as f:
        f.write("COMMAND: " + " ".join(str(x) for x in args) + "\n")
        f.flush()
        cp = subprocess.run(args, cwd=cwd, stdout=f, stderr=subprocess.STDOUT,
                            text=True, check=False)
    if cp.returncode:
        lines = logfile.read_text(encoding="utf8", errors="replace").splitlines()
        for line in lines[-22:]:
            print(line, file=sys.stderr, flush=True)
        raise RuntimeError(f"評価コマンド失敗 exit={cp.returncode}: {logfile}")
    say(f"実行完了: {logfile}")

def active_eval_pids():
    try:
        r = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True,
                           check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    hits = []
    for line in r.stdout.splitlines():
        fields = line.strip().split(None, 1)
        if len(fields) != 2:
            continue
        pid, command = fields
        if pid == str(os.getpid()):
            continue
        if any(token in command for token in (
                "-m beyond_eval.run_benchmark", "python overlap_sweep.py",
                "python3 overlap_sweep.py", "bash run_stage7_overlap_study.sh")):
            hits.append((pid, command[:150]))
    return hits

def wait_for_idle(wait):
    busy = active_eval_pids()
    if busy and not wait:
        raise RuntimeError("実行中の評価を検出。重複起動を避けるため --wait-idle を指定してください: " + repr(busy))
    while busy:
        say("他の評価が実行中。終了を待機: " + repr(busy))
        time.sleep(45)
        busy = active_eval_pids()

def common(suite, args, limit):
    return ["--timeline", "virtual_event", "--prefetch-timing", "legacy_after_step", "--env-step-ms", "50", "--observation-mode", "native_on_request",
            "--suite", suite, "--checkpoint", SUITES[suite],
            "--step-budget", "env", "--max-steps", str(limit),
            "--env-horizon-policy", "extend", "--hold-between", "zero_delta",
            "--hold-stall", "zero_delta", "--sensor-latency-ms", str(args.sensor_latency_ms),
            "--extra-transport-ms", "0", "--warmup-inferences", "1",
            "--stabilize-steps", "10", "--seed", str(args.seed), "--no-save-video"]

def requirement(suite, args, mode, overlap, period, limit, trials, task_id=None):
    return {"mode":mode, "overlap":overlap, "control_period_ms":period,
            "timeline":"virtual_event", "observation_mode":"native_on_request",
            "suite":suite, "checkpoint":SUITES[suite], "num_tasks":1 if task_id is not None else 10,
            "task_id":task_id, "trials":trials, "seed":args.seed,
            "step_budget":"env", "max_steps":limit,
            "sensor_latency_ms":args.sensor_latency_ms, "warmup_inferences":1,
            "extra_transport_ms":0.0, "save_video":False,
            "hold_between":"zero_delta", "hold_stall":"zero_delta",
            "env_horizon_policy":"extend", "stabilize_steps":10,
            "prefetch_timing":"legacy_after_step", "env_step_ms":50.0}

def check_audit(directory, cwd):
    cmd = [sys.executable, "-m", "beyond_eval.verify_virtual_timing", str(directory)]
    run(cmd, directory / "audit_console.log", cwd)
    if not read_json(directory / "virtual_timing_audit.json").get("pass"):
        raise RuntimeError(f"時刻監査FAIL: {directory}")

def evaluate(directory, suite, args, limit, mode, overlap, period, trials, cwd, task_id=None):
    required = requirement(suite, args, mode, overlap, period, limit, trials, task_id)
    expected = trials if task_id is not None else trials*10
    if directory.exists() and done(directory, expected, required):
        say(f"SKIP 完了済み: {directory} ({expected} episodes)")
        return
    # If there is an existing config with different conditions, STOP, never archive it.
    if (directory / "configuration.json").exists():
        match_config(read_json(directory / "configuration.json"), required, directory)
    archive_incomplete(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "beyond_eval.run_benchmark", "--mode", mode,
           "--overlap", str(overlap), "--control-period-ms", str(period),
           *common(suite, args, limit), "--num-tasks", "1" if task_id is not None else "10",
           "--trials", str(trials),
           "--output-dir", str(directory)]
    if task_id is not None:
        cmd += ["--task-id", str(task_id)]
    run(cmd, directory / "console.log", cwd)
    check_audit(directory, cwd)
    if not done(directory, expected, required):
        raise RuntimeError(f"試行数・時刻監査が不一致: {directory}")

def rtt_calibration(directory, expected):
    episodes = csv_rows(directory / "episodes.csv")
    requests = csv_rows(directory / "inference_requests.csv")
    if len(episodes) != expected:
        raise RuntimeError(f"calibration episodes mismatch {directory}: {len(episodes)} != {expected}")
    keys = {(r["task_id"],r["trial"]) for r in episodes}
    if len(keys) != expected:
        raise RuntimeError("duplicate calibration episodes")
    maxima = {}
    for r in requests:
        key = (r["task_id"], r["trial"])
        if key not in keys:
            raise RuntimeError("request from an unregistered episode")
        rt = float(r["virtual_observation_to_ready_ms"])
        if not math.isfinite(rt) or rt <= 0:
            raise RuntimeError("invalid RTT")
        maxima[key] = max(maxima.get(key,0),rt)
    if set(maxima) != keys:
        raise RuntimeError("missing request in calibration")
    return statistics.fmean(maxima.values())

def overlap_name(p):
    return "overlap_" + str(int(p*100)).zfill(2) + "pct"

def save_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0])
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def summaries(root, suite_list, args, periods):
    rows = []
    for suite in suite_list:
        for overlap in OVERLAPS:
            base = root / "overlaps" / suite / overlap_name(overlap)
            complete = []
            for task_id in range(10):
                p = base / f"task_{task_id:02d}"
                req = requirement(suite,args,"async",overlap,periods[suite][overlap],
                                  args.long_max_steps if suite=="libero_10" else args.short_max_steps,
                                  args.trials,task_id)
                if p.exists() and done(p,args.trials,req):
                    complete.extend(csv_rows(p / "episodes.csv"))
            succeeded = [r for r in complete if r["success"].lower() in ("true","1")]
            mean = lambda arr: round(statistics.fmean(arr),4) if arr else ""
            stalls = sum(float(r["stalled_control_opportunities"]) for r in complete)
            controls = sum(float(r["control_opportunities"]) for r in complete)
            rows.append({"suite":suite,"task_group":"Long" if suite=="libero_10" else "Short",
                         "overlap":overlap,"period_ms":round(periods[suite][overlap],3),
                         "completed_tasks":len(complete)//args.trials,
                         "episodes":len(complete),"successes":len(succeeded),
                         "success_rate_pct":summarize_episodes(complete)["success_rate_task_equal_pct"] if complete else "",
                         "avg_virtual_success_sec":successful_task_mean(complete, "virtual_task_sec"),
                         "avg_episode_staleness_ms":mean([float(r["mean_staleness_ms"]) for r in complete
                                                            if r.get("mean_staleness_ms")]),
                         "stall_rate_pct":round(100*stalls/controls,3) if controls else "",
                         "avg_host_wall_sec":mean([float(r["host_wall_sec"]) for r in complete]),
                         "note":"only fully audited task batches counted"})
    save_csv(root / "progress_summary.csv",rows)
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suites", nargs="+", choices=tuple(SUITES), default=list(DEFAULT_ORDER))
    ap.add_argument("--root", type=Path, default=Path("beyond_eval/results/multisuite_paper_scale"))
    ap.add_argument("--seed",type=int,default=7)
    ap.add_argument("--calib-trials",type=int,default=10)
    ap.add_argument("--trials",type=int,default=30)
    ap.add_argument("--sensor-latency-ms",type=float,default=2.0)
    ap.add_argument("--short-max-steps",type=int,default=3000,help="150s virtual cap for Spatial/Object/Goal")
    ap.add_argument("--long-max-steps",type=int,default=5200,help="260s virtual cap for LIBERO-10")
    ap.add_argument("--wait-idle",action="store_true",help="Wait until an earlier Stage7 benchmark exits")
    ap.add_argument("--dry-run",action="store_true",help="Show plans, do not load models")
    ap.add_argument("--calibration-only",action="store_true")
    ap.add_argument("--skip-preflight",action="store_true",help="Use if model has already been tested for all four suites")
    ap.add_argument("--stop-after-task-batches",type=int,default=0,
                    help="Diagnostic: stop after this many task x overlap batches (0 means all)")
    args=ap.parse_args()
    if not (0 < args.trials <= 50 and 0 < args.calib_trials <= 50 and
            args.sensor_latency_ms >= 0 and args.short_max_steps > 0 and args.long_max_steps > 0):
        ap.error("invalid trials/latency/horizon")
    cwd=Path.cwd().resolve()
    if not (cwd / "beyond_eval/run_benchmark.py").is_file() or not (cwd/"beyond_eval/virtual_controller.py").is_file():
        ap.error("Execute from the OpenVLA-OFT repo root")
    root=(cwd/args.root).resolve() if not args.root.is_absolute() else args.root
    for suite in args.suites:
        limit=args.long_max_steps if suite=="libero_10" else args.short_max_steps
        say(f"PLAN {suite}: {SUITES[suite]}; {limit*0.05:g}s virtual limit; 10x{args.trials}x3={10*args.trials*3} episodes")
    say(f"PLAN total={len(args.suites)*10*args.trials*3} async episodes + {len(args.suites)*10*args.calib_trials} sync calibration")
    say(f"RESULT ROOT={root}")
    hfhome=Path(os.environ.get("HF_HOME", str(Path.home()/"vla-reproduction/hf-cache"))).expanduser()
    os.environ.setdefault("HF_HOME",str(hfhome))
    os.environ.setdefault("MUJOCO_GL","osmesa")
    if args.dry_run:
        return
    if shutil.disk_usage(cwd).free < 12 * 1024**3:
        say("WARNING: working disk has <12GiB free; downloaded checkpoints might fail")
    say(f"HF_HOME={os.environ['HF_HOME']}; MUJOCO_GL={os.environ['MUJOCO_GL']}")
    wait_for_idle(args.wait_idle)
    root.mkdir(parents=True,exist_ok=True)
    manifest=root/"night_manifest.json"
    manifest_now={"suites":args.suites,"checkpoints":{k:SUITES[k] for k in args.suites},
                  "seed":args.seed,"trials":args.trials,"calib_trials":args.calib_trials,
                  "sensor_latency_ms":args.sensor_latency_ms,"short_max_steps":args.short_max_steps,
                  "long_max_steps":args.long_max_steps,"overlaps":list(OVERLAPS),
                  "calibration_period_ms":50.0,"control_timestep_ms":50.0,
                  "timebase":"virtual_event","observation_mode":"native_on_request",
                  "hold_between":"zero_delta","hold_stall":"zero_delta",
                  "warning":"Modeled inference latency replay, not simultaneous GPU-physics execution; not paper-identical"}
    if manifest.exists():
        old=read_json(manifest)
        if old != manifest_now:
            raise RuntimeError(f"既存実験との条件不一致: {manifest}. 新しい --root を指定してください")
    else:
        manifest.write_text(json.dumps(manifest_now,indent=2,ensure_ascii=False),encoding="utf8")
    if not args.skip_preflight:
        for suite in args.suites:
            p=root/"preflight"/suite
            evaluate(p,suite,args,60,"sync",0.1,50.0,1,cwd,task_id=0)
    # Calibrate ALL suites before any sweeps, to avoid cross-suite RTT mixing.
    periods={}
    for suite in args.suites:
        lim=args.long_max_steps if suite=="libero_10" else args.short_max_steps
        cal=root/"calibration"/suite
        evaluate(cal,suite,args,lim,"sync",0.1,50.0,args.calib_trials,cwd)
        rtt=rtt_calibration(cal,10*args.calib_trials)
        periods[suite]={p:1.5*rtt/math.ceil(8*p) for p in OVERLAPS}
        if any(period < 50 - 1e-9 for period in periods[suite].values()):
            raise RuntimeError(f"{suite}: calibrated period < 50ms; current simulator cannot dispatch it")
        meta={"suite":suite,"checkpoint":SUITES[suite],"RTTmax_mean_episode_max_ms":rtt,
              "calibration_episode_count":10*args.calib_trials,
              "periods_ms":{str(k):v for k,v in periods[suite].items()},
              "simulation_time_cap_s":lim*0.05}
        (cal/"calibration_summary.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
        say(f"CALIBRATED {suite}: RTTmax={rtt:.3f}ms, periods="+
            ", ".join(f"{p:.2f}:{v:.3f}ms" for p,v in periods[suite].items()))
    if args.calibration_only:
        return
    # Round-robin by task ID, across suites and overlaps, to produce representative
    # data from LIBERO-Long as well as Short before full 3,600 episodes complete.
    batch_count=0
    for task_id in range(10):
        for suite in args.suites:
            lim=args.long_max_steps if suite=="libero_10" else args.short_max_steps
            for overlap in OVERLAPS:
                dest=root/"overlaps"/suite/overlap_name(overlap)/f"task_{task_id:02d}"
                evaluate(dest,suite,args,lim,"async",overlap,periods[suite][overlap],
                         args.trials,cwd,task_id=task_id)
                batch_count+=1
                table=summaries(root,args.suites,args,periods)
                for row in table:
                    if row["episodes"]:
                        say(f"PROGRESS {row['suite']} p={row['overlap']:.2f}, "
                            f"tasks={row['completed_tasks']}/10, SR={row['success_rate_pct']}%, "
                            f"successful virtual={row['avg_virtual_success_sec']}s")
                if args.stop_after_task_batches and batch_count>=args.stop_after_task_batches:
                    say(f"DELIBERATE STOP after {batch_count} batches; restart same command to resume")
                    return
    say("ALL DONE: " + str(root/"progress_summary.csv"))

if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        say("Interrupted; complete task batches remain intact. Run same command to resume.")
        sys.exit(130)
    except Exception as exc:
        say(f"ERROR: {exc}")
        raise
