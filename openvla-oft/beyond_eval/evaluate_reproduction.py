"""Offline audit of a calibrated Beyond LLM Section 5-style experiment.

No result is automatically called an exact reproduction: published text lacks
full simulator timebase semantics and this runner uses local threads, not WS.
Usage: python -m beyond_eval.evaluate_reproduction RUN_DIR ...
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from .calibration import load_sync_calibration
from .metrics import robot_success_sec


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def mean_or_none(values):
    a = [float(x) for x in values if x not in (None, "") and math.isfinite(float(x))]
    return statistics.mean(a) if a else None


def load_run(path: Path, rtt_calib=None):
    cfg = json.loads((path / "configuration.json").read_text(encoding="utf-8"))
    episodes = read_csv(path / "episodes.csv")
    requests = read_csv(path / "inference_requests.csv")
    trace = read_csv(path / "action_trace.csv")
    if not episodes:
        raise ValueError(f"No episodes in {path}")
    tasks = defaultdict(list)
    successful_episode_wall_by_task = defaultdict(list)
    successful_robot_by_task = defaultdict(list)
    successful_episode_staleness_by_task = defaultdict(list)
    episode_ids = set()
    issues = []
    for row in episodes:
        key = (row["task_id"], row["trial"])
        if key in episode_ids:
            issues.append(f"duplicate episode task={key[0]} trial={key[1]}")
        episode_ids.add(key)
        is_success = row["success"].strip().lower() in ("1", "true", "yes")
        tasks[row["task_id"]].append(float(is_success))
        if is_success:
            successful_episode_wall_by_task[row["task_id"]].append(float(row["wall_sec"]))
            robot_time = robot_success_sec({**row, "timeline": cfg.get("timeline", "sim_continuous")})
            if robot_time is None:
                raise ValueError(f"Missing successful robot time at {key}")
            successful_robot_by_task[row["task_id"]].append(robot_time)
        if float(row["physics_step_ms"]) <= 0:
            issues.append(f"invalid env control timestep at {key}")
        if abs(float(row["simulation_sec"]) - float(row["physics_steps"]) * float(row["physics_step_ms"]) / 1000) > .003:
            issues.append(f"simulation time mismatch {key}")
        if "timeline" in row and row["timeline"] == "wall_action_only" and int(row["physics_steps"]) != int(row["control_opportunities"]):
            issues.append(f"action-only must have exactly one env.step per opportunity {key}")
    request_ids = {(r["task_id"], r["trial"], str(r["request_id"])) for r in requests}
    trace_by_episode = defaultdict(list)
    for row in trace:
        key = (row["task_id"], row["trial"])
        trace_by_episode[key].append(row)
        if row.get("source") == "policy":
            if (key[0], key[1], str(row["request_id"])) not in request_ids:
                issues.append(f"policy action refers to missing inference request {key}")
            if float(row["staleness_ms"]) < -0.1:
                issues.append(f"negative staleness {key}")
            if "applied_action" in row:
                try:
                    action = json.loads(row["applied_action"])
                    if len(action) != 7: issues.append(f"bad action dimensionality {key}")
                except (ValueError, TypeError):
                    issues.append(f"invalid applied_action JSON {key}")
    intervals = []
    sim_intervals = []
    all_control = 0
    all_policy = 0
    all_stall = 0
    all_steps = 0
    total_wall = 0.0
    total_sim = 0.0
    for ep in episodes:
        key = (ep["task_id"], ep["trial"])
        rows = trace_by_episode[key]
        if ep["success"].strip().lower() in ("1", "true", "yes"):
            values = [float(r["staleness_ms"]) for r in rows
                      if r.get("source") == "policy" and r.get("staleness_ms") not in (None, "")]
            if values:
                successful_episode_staleness_by_task[ep["task_id"]].append(statistics.mean(values))
        if len(rows) != int(ep["control_opportunities"]):
            issues.append(f"trace count != control opportunities {key}")
        if sum(r["source"] == "policy" for r in rows) != int(ep["policy_actions"]):
            issues.append(f"trace policy count mismatch {key}")
        if sum(r["source"] != "policy" for r in rows) != int(ep["stalled_control_opportunities"]):
            issues.append(f"trace stall count mismatch {key}")
        for a,b in zip(rows,rows[1:]):
            wall_delta = (float(b["wall_time_s"]) - float(a["wall_time_s"])) * 1000
            sim_delta = (float(b["sim_time_s"]) - float(a["sim_time_s"])) * 1000
            if wall_delta <= 0 or sim_delta <= 0:
                issues.append(f"non-monotonic action trace {key}")
            else:
                intervals.append(wall_delta)
                sim_intervals.append(sim_delta)
        all_control += int(ep["control_opportunities"])
        all_policy += int(ep["policy_actions"])
        all_stall += int(ep["stalled_control_opportunities"])
        all_steps += int(ep["physics_steps"])
        total_wall += float(ep["wall_sec"])
        total_sim += float(ep["simulation_sec"])
    overlaps = {round(float(e["overlap"]),7) for e in episodes}
    if len(overlaps) != 1: issues.append("mixed overlap values in one run")
    p = next(iter(overlaps))
    configured_period = float(cfg.get("control_period_ms", 0))
    measured_wall_interval = mean_or_none(intervals)
    measured_sim_interval = mean_or_none(sim_intervals)
    expected = rtt_calib.period_ms(p, int(cfg.get("chunk_size", 8))) if rtt_calib else None
    error = abs(configured_period-expected)/expected if expected is not None else None
    timeline = cfg.get("timeline", "sim_continuous")
    hold_between = cfg.get("hold_between", "zero_delta")
    hold_stall = cfg.get("hold_stall", "zero_delta")
    step_budget = cfg.get("step_budget", "control")
    robot_intervals = sim_intervals if timeline == "virtual_event" else intervals
    robot_by_task = {k:statistics.mean(v) for k,v in successful_robot_by_task.items()}
    return dict(
        dir=str(path), mode=cfg["mode"], overlap=p, timeline=timeline,
        model=cfg.get("model", "openvla_oft"),
        policy_contract_sha256=(cfg.get("policy_metadata") or {}).get("contract_sha256"),
        prefetch_timing=cfg.get("prefetch_timing", "legacy_after_step"),
        env_step_ms=cfg.get("env_step_ms", 50.0),
        robot_timebase="virtual" if timeline == "virtual_event" else "wall",
        successful_robot_by_task=robot_by_task,
        mean_successful_robot_sec_task_equal=statistics.mean(robot_by_task.values()) if robot_by_task else None,
        zero_success_tasks=sorted(set(tasks)-set(robot_by_task)),
        control_interval_robot_mean_ms=mean_or_none(robot_intervals),
        control_interval_robot_abs_error_pct=(100*statistics.mean(abs(v-configured_period) for v in robot_intervals)/configured_period if robot_intervals else None),
        checkpoint=cfg.get("checkpoint"), suite=cfg.get("suite"),
        seed=cfg.get("seed"), max_steps=cfg.get("max_steps"),
        stabilize_steps=cfg.get("stabilize_steps"),
        chunk_size=cfg.get("chunk_size", 8),
        gpu_name=cfg.get("gpu_name"),
        hold_between=hold_between, hold_stall=hold_stall, step_budget=step_budget,
        observation_mode=cfg.get("observation_mode", "all_ticks"),
        warmup_inferences=int(cfg.get("warmup_inferences", 0)),
        n_tasks=len(tasks), min_trials_per_task=min(len(v) for v in tasks.values()),
        total_episodes=len(episodes), total_steps=all_steps,
        n_control_opportunities=all_control, n_policy_actions=all_policy, n_stall=all_stall,
        success_rate_task_equal_pct=statistics.mean(statistics.mean(vals) for vals in tasks.values()) * 100,
        mean_wall_episode_sec=total_wall/len(episodes),
        mean_successful_episode_wall_sec_task_equal=(statistics.mean(statistics.mean(vals) for vals in successful_episode_wall_by_task.values()) if successful_episode_wall_by_task else None),
        successful_task_count=len(successful_episode_wall_by_task),
        successful_wall_by_task={key:statistics.mean(vals) for key,vals in successful_episode_wall_by_task.items()},
        successful_staleness_by_task={key:statistics.mean(vals) for key,vals in successful_episode_staleness_by_task.items()},
        mean_successful_episode_staleness_ms_task_equal=(statistics.mean(statistics.mean(vals)
            for vals in successful_episode_staleness_by_task.values()) if successful_episode_staleness_by_task else None),
        total_wall_sec=total_wall, real_time_factor=total_sim/total_wall if total_wall>0 else None,
        mean_staleness_ms=mean_or_none(r["staleness_ms"] for r in trace if r.get("source") == "policy"),
        control_period_requested_ms=configured_period,
        control_interval_wall_mean_ms=measured_wall_interval,
        control_interval_sim_mean_ms=measured_sim_interval,
        control_interval_wall_abs_error_pct=(100*statistics.mean(abs(v-configured_period) for v in intervals)/configured_period if intervals else None),
        calibration_eq5_expected_ms=expected, calibration_relative_error_pct=100*error if error is not None else None,
        issues=list(dict.fromkeys(issues)),
        task_ids=sorted(tasks),
        episodes_per_task={key: len(values) for key,values in tasks.items()},
        episode_ids=sorted([list(t) for t in episode_ids]),
    )


def evaluate(paths: list[Path], calibration_dir: Path | None, min_trials: int, period_tol_pct: float) -> dict:
    calib = load_sync_calibration(calibration_dir) if calibration_dir else None
    runs = [load_run(p, calib) for p in paths]
    groups = {(r["suite"],r["checkpoint"],r["timeline"],r["hold_between"],r["hold_stall"],r["step_budget"],
               r["observation_mode"],r["warmup_inferences"],r["seed"],r["max_steps"],
               r["stabilize_steps"],r["chunk_size"],r["gpu_name"],r["prefetch_timing"],r["env_step_ms"],r["model"],r["policy_contract_sha256"],tuple(r["task_ids"])) for r in runs}
    issues = []
    if not all(r["mode"] == "async" for r in runs):
        issues.append("Compare async sweep results only; sync runs belong to calibration")
    if not all(r["n_tasks"] >= 10 for r in runs):
        issues.append("Less than one complete LIBERO suite (10 tasks): task coverage is preliminary")
    if len(groups) > 1:
        issues.append("Runs differ in environment/model/timing/observation/seed/episode budget or task set: cannot attribute differences solely to overlap")
    overlap_set = {r["overlap"] for r in runs}
    if len(overlap_set) < 3 or not {0.1,0.25,0.5}.issubset({round(x,2) for x in overlap_set}):
        issues.append("Need overlap 10%, 25%, 50% for a paper-style trend comparison")
    if not calib:
        issues.append("No synchronous calibration: Eq.(5) cannot be verified")
    else:
        baseline_cfg = json.loads((calibration_dir / "configuration.json").read_text(encoding="utf-8"))
        for r in runs:
            for name in ("suite", "checkpoint", "timeline", "hold_between", "hold_stall", "step_budget",
                         "observation_mode", "warmup_inferences", "seed", "stabilize_steps", "chunk_size", "gpu_name", "prefetch_timing", "env_step_ms", "model"):
                old = baseline_cfg.get(name)
                if name == "observation_mode": old = baseline_cfg.get(name, "all_ticks")
                if name == "warmup_inferences": old = baseline_cfg.get(name, 0)
                if name == "prefetch_timing": old = baseline_cfg.get(name, "legacy_after_step")
                if name == "env_step_ms": old = baseline_cfg.get(name, 50.0)
                if name == "model": old = baseline_cfg.get(name, "openvla_oft")
                if old != r.get(name):
                    issues.append(f"{r['dir']}: sync baseline mismatch in {name}: {old!r} != {r.get(name)!r}")
    if calib:
        baseline_hash = (baseline_cfg.get("policy_metadata") or {}).get("contract_sha256")
        for r in runs:
            if r["policy_contract_sha256"] != baseline_hash:
                issues.append(f"{r['dir']}: policy contract differs from synchronous calibration")
    for r in runs:
        if r["min_trials_per_task"] < min_trials:
            issues.append(f"{r['dir']}: {r['min_trials_per_task']} trials/task < target {min_trials}")
        if r["calibration_relative_error_pct"] is not None and r["calibration_relative_error_pct"] > 2.0:
            issues.append(f"{r['dir']}: period not Eq.(5) calibrated (relative error >2%)")
        if r["timeline"] == "sim_continuous":
            issues.append(f"{r['dir']}: action dispatch uses simulated time, so wall-clock cadence must be checked separately")
        if r["observation_mode"] == "on_request":
            issues.append(f"{r['dir']}: on_request observation optimization requires state/image equivalence validation")
        if r["control_interval_robot_abs_error_pct"] is not None and r["control_interval_robot_abs_error_pct"] > period_tol_pct:
            issues.append(f"{r['dir']}: realized robot-time control cadence >{period_tol_pct}% mean absolute deviation")
        if r["issues"]:
            issues.append(f"{r['dir']}: {len(r['issues'])} episode/action trace consistency issues")
    trend = {}
    sorted_runs = sorted(runs,key=lambda x:x["overlap"])
    if len(groups)==1 and all(math.isfinite(r["success_rate_task_equal_pct"]) for r in sorted_runs) and len(sorted_runs)>=3:
        staleness_values = [r["mean_staleness_ms"] for r in sorted_runs]
        trend["action_weighted_staleness_non_decreasing"] = (
            all(a <= b for a,b in zip(staleness_values,staleness_values[1:]))
            if all(v is not None for v in staleness_values) else None)
        trend["success_nonincreasing"] = all(a["success_rate_task_equal_pct"] >= b["success_rate_task_equal_pct"] for a,b in zip(sorted_runs,sorted_runs[1:]))
        common_success_tasks = set.intersection(*(set(r["successful_robot_by_task"]) for r in sorted_runs))
        trend["common_successful_task_count"] = len(common_success_tasks)
        if common_success_tasks:
            times = [statistics.mean(r["successful_robot_by_task"][t] for t in common_success_tasks) for r in sorted_runs]
            trend["successful_robot_time_nonincreasing_on_common_tasks"] = all(a>=b for a,b in zip(times,times[1:]))
            trend["common_task_successful_robot_sec"] = times
        else:
            trend["successful_robot_time_nonincreasing_on_common_tasks"] = None
        common_staleness_tasks = set.intersection(*(set(r["successful_staleness_by_task"])
                                                   for r in sorted_runs))
        trend["common_successful_staleness_task_count"] = len(common_staleness_tasks)
        if common_staleness_tasks:
            means = [statistics.mean(r["successful_staleness_by_task"][t]
                                     for t in common_staleness_tasks) for r in sorted_runs]
            trend["task_equal_successful_staleness_ms_common_tasks"] = means
            trend["task_equal_successful_staleness_non_decreasing"] = (
                all(a <= b for a,b in zip(means, means[1:])))
        else:
            trend["task_equal_successful_staleness_non_decreasing"] = None
    issues.append("Paper does not specify full MuJoCo inter-action stepping/holding; exact temporal fidelity cannot be established from manuscript alone")
    if any(r["policy_contract_sha256"] is None for r in runs):
        issues.append("Local inference results exclude published WebSocket RTT / node separation")
    issues.append("Confirm recorded GPU, model precision and compilation against the paper; remote metadata does not establish paper-equivalent performance")
    return {
        "scope": "Section 5 closed-loop behavioral reproduction on fixed local hardware (not full 43,200-episode cross-model/platform reproduction)",
        "calibration":calib.as_json() if calib else None,
        "runs":[{k:v for k,v in r.items() if k!="episode_ids"} for r in sorted_runs],
        "paired_episodes_across_runs": (all(set(map(tuple, r["episode_ids"])) == set(map(tuple, runs[0]["episode_ids"])) for r in runs[1:]) if len(runs)>1 else None),
        "observed_overlap_trends":trend,
        "limitations_and_checks":issues,
        "interpretation":"Preliminary experiment; do not label 'exact Beyond LLM reproduction' without original simulator timebase/hold/termination specifications. Judge only Section5 local-device, model-specific behavioral replication if gates hold.",
    }


def markdown_report(result: dict) -> str:
    lines = ["# Beyond LLM Section 5 再現性監査", "", "この報告は *原著者と完全一致* を自動判定するものではありません。", "",
             "| Overlap | Timeline | 成功率(タスク等重み) | 成功時間 (タスク等重み・仮想/壁時計) | ホスト実行時間 | 指定Δt | ロボット時間のAction間隔 | 実測周期MAE | RTF |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in result["runs"]:
        fmt=lambda a,n=1: "未測定" if a is None else f"{a:.{n}f}"
        lines.append(f"| {r['overlap']*100:.0f}% | {r['timeline']} | {fmt(r['success_rate_task_equal_pct'])}% | {fmt(r['mean_successful_robot_sec_task_equal'])}s | {fmt(r['mean_wall_episode_sec'])}s | {fmt(r['control_period_requested_ms'])}ms | {fmt(r['control_interval_robot_mean_ms'])}ms | {fmt(r['control_interval_robot_abs_error_pct'])}% | {fmt(r['real_time_factor'],3)} |")
    lines += ["", "成功時間はvirtual_eventではvirtual_task_sec、それ以外ではwall_secを使い、成功試行のみのタスク等重み平均。ただし成功ゼロのタスクは集計できないため、各条件で成功したタスク数を確認する必要があります。", "", "## Overlap傾向", "", str(result["observed_overlap_trends"]), "", "## 未達・要検証事項", ""]
    lines += ["- "+v for v in result["limitations_and_checks"]]
    lines += ["", "## 評価の範囲", result["scope"], "", "原論文: https://arxiv.org/abs/2610.05062", ""]
    return "\n".join(lines)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dirs",nargs="+",type=Path)
    ap.add_argument("--calibration-dir",type=Path,default=None)
    ap.add_argument("--min-trials",type=int,default=30)
    ap.add_argument("--max-control-interval-mae-pct",type=float,default=20.0)
    ap.add_argument("--output-dir",type=Path,default=Path("beyond_eval/repro_audit"))
    args=ap.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    dirs = [d for d in args.run_dirs if d.is_dir()]
    if not dirs:
        ap.error("No run directories found among input paths")
    skipped = [str(d) for d in args.run_dirs if not d.is_dir()]
    if skipped:
        print("INFO: ignoring non-directory wildcard matches:", ", ".join(skipped))
    result=evaluate(dirs,args.calibration_dir,args.min_trials,args.max_control_interval_mae_pct)
    (args.output_dir/"reproduction_audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    (args.output_dir/"reproduction_audit.md").write_text(markdown_report(result),encoding="utf-8")
    print(f"Wrote {args.output_dir / 'reproduction_audit.json'}")
    print(f"Wrote {args.output_dir / 'reproduction_audit.md'}")
    for issue in result["limitations_and_checks"]:
        print("CHECK:", issue)

if __name__ == "__main__":
    main()
