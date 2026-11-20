#!/usr/bin/env python3
"""Paired BF16 H100 study: fixed-period sync vs async, then Eq.5 overlap sweep.

Only writes isolated run outputs; the pinned evaluator and main branch stay
unchanged. 'virtual_event' models temporal inference/robot overlap by replaying
measured GPU latency; this is NOT actual simultaneous host execution.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import run_sweep as core

GPU_UUIDS = {
    0: "GPU-42b71344-e33b-7098-6a17-316832e40bd3",
    1: "GPU-b0d51d59-4a63-409b-02d3-43791d745be3",
}
PCTS = (10, 25, 50)
PRECONDITIONS = [
    ("sync", None),
    ("async", 10),
    ("async", 25),
    ("async", 50),
]


def change_exact(path: Path, old: str, new: str):
    source = path.read_text()
    if source.count(old) != 1:
        raise RuntimeError(f"Unsafe overlay edit at {path}: anchor occurrences={source.count(old)}")
    path.write_text(source.replace(old, new, 1))


def add_start_fingerprints(overlay: Path):
    """Attach raw LIBERO initial-state hash and post-stabilization camera/EEF state."""
    runner = overlay / "beyond_eval" / "run_benchmark.py"
    change_exact(runner, "import argparse\n", "import argparse\nimport hashlib\n")
    change_exact(
        runner,
        'summary_rows.append({"task_id": task_id, "trial": trial_id,',
        'summary_rows.append({"task_id": task_id, "trial": trial_id, '
        '"initial_state_sha256": hashlib.sha256('
        'np.ascontiguousarray(initial_states[trial_id]).tobytes()).hexdigest(),',
    )
    controller = overlay / "beyond_eval" / "virtual_controller.py"
    # build_overlay.py already rewrites this import to include replace.
    # Match the generated overlay rather than the pinned upstream source.
    change_exact(controller, "from dataclasses import dataclass, replace\n",
                 "from dataclasses import dataclass, replace\nimport hashlib\n")
    change_exact(
        controller, "    latest_obs = obs\n",
        "    latest_obs = obs\n"
        "    start_eef_pos = np.asarray(obs.get('robot0_eef_pos', []), dtype=float).reshape(-1).tolist()\n"
        "    start_image_sha256 = hashlib.sha256("
        "np.ascontiguousarray(obs['agentview_image']).tobytes()).hexdigest()\n",
    )
    change_exact(
        controller,
        "        'success': succeeded,\n",
        "        'success': succeeded,\n"
        "        'start_eef_pos': start_eef_pos,\n"
        "        'start_image_sha256': start_image_sha256,\n",
    )
    for file in (runner, controller):
        subprocess.run([sys.executable, "-m", "py_compile", str(file)], check=True)


def parse_periods(text: str):
    try:
        periods = [float(part.strip()) for part in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Periods must be comma-separated numbers") from exc
    if not periods or not all(math.isfinite(p) and 2 <= p <= 1000 for p in periods):
        raise argparse.ArgumentTypeError("Periods must be 2..1000ms")
    if len(set(periods)) != len(periods):
        raise argparse.ArgumentTypeError("Duplicate period")
    return periods


def entry(name: str, group: str, mode: str, overlap: int | None, period: float | None):
    return {
        "name": name,
        "group": group,
        "mode": mode,
        "overlap_pct": overlap,
        "control_period_ms": period,
    }


def plan(args):
    groups = []
    if args.phase in ("fixed", "both"):
        for period in args.periods:
            for mode, pct in PRECONDITIONS:
                nm = f"fixed_{period:g}ms_{mode}" + (f"_p{pct}" if pct else "")
                groups.append(entry(nm, "fixed", mode, pct, period))
    if args.phase in ("eq5", "both"):
        groups.append(entry("calibration_sync50", "calibration", "sync", None, 50.))
        for pct in PCTS:
            groups.append(entry(f"eq5_async_p{pct}", "eq5", "async", pct, None))
    return groups


def execute(run: core.Sweep, task: int, cond: dict, trials: int, stall: str, rtt: float | None):
    name = cond["name"]
    group = cond["group"]
    outname = f"{group}/{name}/task_{task:02d}"
    args = [
        "--task-id", str(task),
        "--mode", cond["mode"],
        "--overlap", str((cond["overlap_pct"] or 10) / 100.),
        "--hold-between", "hold_target", "--hold-stall", stall,
        "--inference-clock", "replay",
        "--step-budget", "control", "--max-steps", "220",
        "--env-horizon-policy", "extend",
    ]
    if group == "eq5":
        if rtt is None:
            raise RuntimeError("Eq5 requires a measured synchronous RTTmax")
        args += ["--rtt-max-ms", str(rtt)]
    else:
        args += ["--control-period-ms", str(cond["control_period_ms"])]
    # Sweep.job already verifies BF16, applied period, hold settings, causal
    # timeline, full 8-action chunks (except legitimate terminal truncation).
    return run.job(f"{name}_t{task:02d}", outname, args)


def episode_summary(batch: Path, jobs: list[dict], tasks: int, trials: int, phase: str):
    all_rows = []
    summary = []
    initial_hashes = defaultdict(set)
    first_images = defaultdict(set)
    first_eefs = defaultdict(list)
    for condition in jobs:
        all_episodes = []
        for task in range(tasks):
            source = batch / condition["group"] / condition["name"] / f"task_{task:02d}" / "episodes.csv"
            if not source.exists():
                continue
            rows = core.rows(source)
            for row in rows:
                trial = int(row["trial"])
                key = (phase, task, trial)
                initial_hashes[key].add(row.get("initial_state_sha256", ""))
                first_images[key].add(row.get("start_image_sha256", ""))
                first_eefs[key].append((condition["name"], row.get("start_eef_pos", "")))
                all_rows.append({
                    "group": condition["group"], "condition": condition["name"],
                    "mode": condition["mode"], "overlap_pct": condition["overlap_pct"],
                    "period_ms": row["control_period_requested_ms"],
                    "task_id": task, "trial": trial,
                    "initial_state_sha256": row.get("initial_state_sha256", ""),
                    "start_image_sha256": row.get("start_image_sha256", ""),
                    "start_eef_pos": row.get("start_eef_pos", ""),
                    "success": row["success"],
                    "termination_reason": row["termination_reason"],
                    "virtual_episode_sec": row["virtual_episode_sec"],
                    "policy_actions": row["policy_actions"],
                    "stalled_control_opportunities": row["stalled_control_opportunities"],
                    "mean_inference_ms": row["mean_inference_ms"],
                    "mean_staleness_ms": row["mean_staleness_ms"],
                    "interstitial_zero_delta_ticks": row["interstitial_zero_delta_ticks"],
                    "stall_zero_delta_ticks": row["stall_zero_delta_ticks"],
                    "stall_hold_target_ticks": row["stall_hold_target_ticks"],
                })
            all_episodes.extend(rows)
        if not all_episodes:
            continue
        successful = [r for r in all_episodes if core.is_success(r)]
        summary.append({
            "group": condition["group"], "condition": condition["name"],
            "mode": condition["mode"], "overlap_pct": condition["overlap_pct"],
            "control_period_ms": core.avg(all_episodes, "control_period_requested_ms"),
            "trials_completed": len(all_episodes), "expected_trials": tasks * trials,
            "successes": len(successful),
            "success_rate_pct": round(100 * len(successful) / len(all_episodes), 3),
            "mean_success_virtual_sec": core.avg(successful, "virtual_task_sec"),
            "mean_all_virtual_sec": core.avg(all_episodes, "virtual_episode_sec"),
            "mean_policy_actions": core.avg(all_episodes, "policy_actions"),
            "mean_stalls": core.avg(all_episodes, "stalled_control_opportunities"),
            "mean_inference_ms": core.avg(all_episodes, "mean_inference_ms"),
            "mean_staleness_ms": core.avg(all_episodes, "mean_staleness_ms"),
            "hold_between": "hold_target",
            "hold_stall": all_episodes[0].get("hold_stall", ""),
            "complete": len(all_episodes) == tasks * trials,
        })
    # One-to-one within the same trial, fixed period, and initial state.
    paired = []
    indexed = {(r["group"], r["condition"], r["task_id"], r["trial"]):r for r in all_rows}
    fixed_syncs = [r for r in all_rows if r["group"] == "fixed" and r["mode"] == "sync"]
    for baseline in fixed_syncs:
        prefix = "fixed_" + str(float(baseline["period_ms"])).rstrip("0").rstrip(".") + "ms"
        for pct in PCTS:
            candidate = indexed.get(("fixed",prefix+"_async_p"+str(pct),
                                     baseline["task_id"],baseline["trial"]))
            if candidate is None:
                continue
            if candidate["initial_state_sha256"] != baseline["initial_state_sha256"]:
                raise RuntimeError("Mismatched initial state in paired analysis")
            def asbool(x):
                return str(x).lower() in ("true","yes","1")
            paired.append({
                "period_ms": baseline["period_ms"],
                "task_id": baseline["task_id"],"trial": baseline["trial"],
                "overlap_pct": pct,
                "sync_success": asbool(baseline["success"]),
                "async_success": asbool(candidate["success"]),
                "success_difference_async_minus_sync":
                    int(asbool(candidate["success"]))-int(asbool(baseline["success"])),
                "sync_stalls":baseline["stalled_control_opportunities"],
                "async_stalls":candidate["stalled_control_opportunities"],
                "sync_staleness_ms":baseline["mean_staleness_ms"],
                "async_staleness_ms":candidate["mean_staleness_ms"],
                "initial_state_sha256":baseline["initial_state_sha256"],
            })
    for label,records in [("paired_episodes.csv",all_rows),
                          ("paired_summary.csv",summary),
                          ("fixed_period_pairwise.csv",paired)]:
        if records:
            with (batch/label).open("w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=list(records[0]))
                w.writeheader();w.writerows(records)
    discrepancies = [dict(group=key[0],task_id=key[1],trial=key[2],hashes=sorted(vals))
                     for key, vals in initial_hashes.items() if len(vals)!=1 or "" in vals]
    image_changes = [dict(group=key[0],task_id=key[1],trial=key[2],hashes=sorted(vals))
                     for key, vals in first_images.items() if len(vals)>1]
    eef_spreads = []
    for key,values in first_eefs.items():
        vectors = []
        for condition,value in values:
            try:
                v=json.loads(value)
                if len(v)==3 and all(isinstance(x,(int,float)) for x in v):
                    vectors.append((condition,v))
            except (ValueError,TypeError):
                pass
        max_distance=0.0
        for i in range(len(vectors)):
            for j in range(i+1,len(vectors)):
                max_distance=max(max_distance,math.sqrt(sum(
                    (a-b)**2 for a,b in zip(vectors[i][1],vectors[j][1]))))
        if vectors:
            eef_spreads.append({"group":key[0],"task_id":key[1],
                                "trial":key[2],"comparisons":len(vectors),
                                "max_position_difference_m":round(max_distance,8)})
    report = {
        "same_libero_initial_states": not discrepancies,
        "initial_state_mismatch": discrepancies,
        "post_stabilization_camera_mismatch": image_changes,
        "post_stabilization_eef_spread": eef_spreads,
        "post_stabilization_eef_samples": {
            f"{key[0]}/{key[1]}/{key[2]}": values
            for key,values in first_eefs.items()
        },
        "note": "Initial state SHA256 verifies source arrays. Camera SHA256 checks post-stabilization visuals. Observations may differ if simulator rendering is nondeterministic.",
    }
    core.atomic(batch / "initial_state_pairing.json", report)
    if discrepancies:
        raise RuntimeError(f"Initial LIBERO state mismatches: {len(discrepancies)}; abort analysis")
    return summary, report


def calibrate(run: core.Sweep, batch: Path, tasks: int, trials: int, stall: str):
    cond = entry("calibration_sync50", "calibration", "sync", None, 50.)
    peaks = []
    for task in range(tasks):
        folder=execute(run, task, cond, trials, stall, None)
        by_trial = defaultdict(list)
        for r in core.rows(folder/"inference_requests.csv"):
            by_trial[int(r["trial"])].append(float(r["virtual_observation_to_ready_ms"]))
        if len(by_trial)!=trials or any(not v for v in by_trial.values()):
            raise RuntimeError(f"Missing calibration requests for task {task}")
        peaks.extend(max(v) for v in by_trial.values())
    rtt = statistics.mean(peaks)
    if not math.isfinite(rtt) or rtt<=0:
        raise RuntimeError("Invalid synchronization RTT")
    calib = {
        "rttmax_ms":rtt,"episodes":len(peaks),"hold_between":"hold_target",
        "hold_stall":stall,"calibration_period_ms":50.0,
        "calibration_method":"mean over per-episode maximum observation-to-ready RTT",
        "per_episode_max_rtt_ms":peaks,
        "eq5_periods_ms":{str(p):1.5*rtt/math.ceil(8*p/100) for p in PCTS},
    }
    core.atomic(batch/"calibration.json",calib)
    core.log("Paired-study RTTmax="+str(rtt)+"ms")
    return rtt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("fixed","eq5","both"),default="fixed")
    parser.add_argument("--gpu",type=int,choices=(0,1),default=0)
    parser.add_argument("--tasks",type=int,default=1)
    parser.add_argument("--trials",type=int,default=10)
    parser.add_argument("--periods",type=parse_periods,default=[50.,100.])
    parser.add_argument("--hold-stall",choices=("zero_delta","hold_target"),
                        default="zero_delta")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--preflight",action="store_true",
                        help="Build, instrument, and syntax-check isolated evaluator with no GPU")
    args=parser.parse_args()
    if not(1<=args.tasks<=10 and 1<=args.trials<=10):
        parser.error("1<=tasks,trials<=10")
    conditions=plan(args)
    total=sum((len([c for c in conditions if c["group"]==g])*args.tasks*args.trials)
              for g in ("fixed","calibration","eq5"))
    core.log(f"PLAN phase={args.phase}, GPU{args.gpu}, tasks={args.tasks}, "
             f"trials={args.trials}, stall={args.hold_stall}, "
             f"total episodes={total}")
    for c in conditions:
        core.log(f"  {c['name']}, {c['mode']}, {c['overlap_pct']}, {c['control_period_ms']}ms")
    if args.dry_run:
        return
    if args.preflight:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="h100-paired-preflight-") as temporary_dir:
            overlay = Path(temporary_dir)/"overlay"
            core.build(core.REPO,overlay)
            add_start_fingerprints(overlay)
            contract=subprocess.run(
                [str(core.BASE/".venv-libero-h100/bin/python"),
                 str(Path(__file__).with_name("verify_controller_contract.py"))],
                capture_output=True,text=True,check=True)
            core.log("PREFLIGHT PASS: overlay fingerprint injection + Python syntax")
            core.log("PREFLIGHT PASS: "+str(json.loads(contract.stdout)["tests"])+" controller contract tests")
        return
    if os.environ.get("H100_GPU_AUTHORIZED")!="YES":
        raise SystemExit("Explicit university GPU allocation authorization required.")
    # All paths are in an isolated run; no original code or git working tree edits.
    core.GPU = args.gpu
    core.UUID = GPU_UUIDS[args.gpu]
    if core.port_open():
        raise RuntimeError("Port 8000 busy; stop only your previous inference server")
    commit=subprocess.check_output(["git","-C",str(core.REPO),"rev-parse","HEAD"],text=True).strip()
    if commit!=core.PIN:
        raise RuntimeError("Pinned source changed: "+commit)
    for p in (core.BASE/".venv-oft-h100/bin/python",core.BASE/".venv-libero-h100/bin/python",
              core.BASE/"h100-state/spatial-checkpoint-01.json"):
        if not p.exists():
            raise RuntimeError("Missing required H100 environment item: "+str(p))
    core.gpu_state()
    stamp=datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    batch=core.RUNS/f"bf16-paired-{args.phase}-{stamp}-gpu{args.gpu}"
    batch.mkdir(parents=True,exist_ok=False)
    run=core.Sweep(batch,args)
    core.build(core.REPO,run.overlay)
    add_start_fingerprints(run.overlay)
    # Sweep.__init__ reads current GPU global; force explicit GPU env anyway.
    run.modelenv["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
    run.simenv["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
    run.simenv["MUJOCO_EGL_DEVICE_ID"]=str(args.gpu)
    contract=subprocess.run([str(run.simpy),str(Path(__file__).with_name("verify_controller_contract.py"))],
                            capture_output=True,text=True)
    if contract.returncode:
        raise RuntimeError("8-action control contract test failed: "
                           +contract.stdout[-1500:]+contract.stderr[-1500:])
    core.atomic(batch/"controller_contract.json",json.loads(contract.stdout))
    core.atomic(batch/"experiment_plan.json",{
        "source_commit":core.PIN,"precision":"bf16","seed":7,
        "phase":args.phase,"tasks":args.tasks,"trials":args.trials,
        "conditions":conditions,"fixed_periods_ms":args.periods,
        "hold_between":"hold_target","hold_stall":args.hold_stall,
        "env_step_ms":2,"warmup_inferences":2,"sensor_latency_ms":2,
        "chunk_size":8,"step_budget":"control","max_steps":220,
        "env_horizon_policy":"extend","inference_clock":"replay",
        "virtual_time_note":"Measured inference duration replayed virtually, GPU and MuJoCo not concurrent in host wall time",
        "causal_note":"Fixed-period sync-async pairs isolate prefetch effects. Eq5 sweep changes both overlap and period, like paper.",
    })
    (core.RUNS/"latest-h100-paired.txt").write_text(str(batch)+"\n")
    core.log("OUTPUT "+str(batch))
    try:
        if args.phase in ("fixed","both"):
            for period in args.periods:
                for mode,pct in PRECONDITIONS:
                    nm=f"fixed_{period:g}ms_{mode}"+(f"_p{pct}" if pct else "")
                    cond=entry(nm,"fixed",mode,pct,period)
                    for task in range(args.tasks):
                        execute(run,task,cond,args.trials,args.hold_stall,None)
                        episode_summary(batch,[c for c in conditions if c["group"]=="fixed"],args.tasks,args.trials,"fixed")
            core.event(batch,"fixed_complete")
        if args.phase in ("eq5","both"):
            rtt=calibrate(run,batch,args.tasks,args.trials,args.hold_stall)
            for pct in PCTS:
                cond=entry(f"eq5_async_p{pct}","eq5","async",pct,None)
                for task in range(args.tasks):
                    execute(run,task,cond,args.trials,args.hold_stall,rtt)
                    episode_summary(batch,[c for c in conditions if c["group"] in ("eq5","calibration")],
                                    args.tasks,args.trials,"eq5")
            core.event(batch,"eq5_complete")
        summaries,_=episode_summary(batch,conditions,args.tasks,args.trials,"final")
        core.event(batch,"all_complete",conditions=len(summaries))
        core.log("ALL COMPLETE")
    finally:
        run.release()
        core.stop_all()
        core.log("RESULT "+str(batch))


if __name__=="__main__":
    main()
