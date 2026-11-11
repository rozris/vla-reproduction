"""Recalculate saved experiments without editing source results.

Index-based pilots select exactly the indexed trials, including reused batches.
Other experiments include only complete, saved-audit-passing task batches.
Reports expose zero-success tasks and common-success tasks/trials separately.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from .metrics import robot_success_sec, successful, summarize_episodes, task_key


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def resolve_source(value, results_root):
    # Original manifests contain the experiment host's absolute paths.
    normalized = str(value).replace("\\", "/")
    prefix = "beyond_eval/results/"
    if prefix in normalized:
        candidate = results_root / normalized.split(prefix, 1)[1]
    else:
        candidate = Path(value)
    candidate = candidate.resolve()
    if not candidate.is_relative_to(results_root.resolve()):
        raise ValueError(f"Source outside results root: {value}")
    return candidate


def load_experiment(root):
    results_root = root.parent
    provenance = {}
    exclusions = []
    cache = {}

    def load(directory):
        if directory in cache:
            return cache[directory]
        cfg = json.loads((directory / "configuration.json").read_text())
        rows = read_csv(directory / "episodes.csv")
        for filename in ("configuration.json", "episodes.csv", "virtual_timing_audit.json"):
            path = directory / filename
            if path.exists():
                provenance[str(path.relative_to(results_root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        enriched = [{**r, "suite": cfg["suite"], "timeline": cfg["timeline"],
                     "prefetch_timing": cfg.get("prefetch_timing", "legacy_after_step"),
                     "hold_between": cfg.get("hold_between", "zero_delta"),
                     "hold_stall": cfg.get("hold_stall", "zero_delta"),
                     "source_dir": str(directory.relative_to(results_root))} for r in rows]
        cache[directory] = enriched
        return enriched

    index = root / "pilot_episodes_index.csv"
    if index.exists():
        provenance[str(index.relative_to(results_root))] = hashlib.sha256(index.read_bytes()).hexdigest()
        selected = []
        for row in read_csv(index):
            directory = resolve_source(row["source_dir"], results_root)
            matches = [r for r in load(directory) if r["task_id"] == row["task_id"] and r["trial"] == row["trial"]]
            if len(matches) != 1:
                raise ValueError(f"Index does not select exactly one raw episode: {row}")
            raw = matches[0]
            if raw["suite"] != row["suite"] or float(raw["overlap"]) != float(row["overlap"]):
                raise ValueError("Index/raw condition mismatch")
            selected.append(raw)
    else:
        selected = []
        for path in sorted((root / "overlaps").glob("*/overlap_*/task_*/episodes.csv")):
            directory = path.parent
            cfg = json.loads((directory / "configuration.json").read_text())
            rows = load(directory)
            audit_path = directory / "virtual_timing_audit.json"
            audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
            expected = cfg["trials"] * (1 if cfg.get("task_id") is not None else cfg["num_tasks"])
            if len(rows) != expected or audit.get("pass") is not True or audit.get("stats", {}).get("episodes") != expected:
                exclusions.append({"directory": str(directory.relative_to(results_root)), "episodes": len(rows),
                                   "reason": "incomplete batch or missing/mismatched saved timing audit"})
                continue
            selected.extend(rows)
    # Fail rather than count duplicate episodes or mix controller semantics.
    seen = set()
    for row in selected:
        key = (row["suite"], row["task_id"], row["trial"], float(row["overlap"]))
        if key in seen:
            raise ValueError(f"Duplicate indexed episode {key}")
        seen.add(key)
    return selected, provenance, exclusions


def summarize(rows):
    by_condition = defaultdict(list)
    for row in rows:
        by_condition[(row["suite"], float(row["overlap"]))].append(row)
    for overlap in sorted({float(r["overlap"]) for r in rows}):
        short = [r for r in rows if r["suite"] != "libero_10" and float(r["overlap"]) == overlap]
        if short:
            by_condition[("Short", overlap)] = short
    summary, task_rows = [], []
    for (suite, overlap), values in sorted(by_condition.items()):
        semantics = {(r["prefetch_timing"], r["hold_between"], r["hold_stall"]) for r in values}
        if len(semantics) != 1:
            raise ValueError(f"Mixed controller semantics in {suite}/{overlap}")
        by_task = defaultdict(list)
        for row in values:
            by_task[task_key(row)].append(row)
        reductions = summarize_episodes(values)
        reductions["zero_success_tasks"] = json.dumps(reductions["zero_success_tasks"])
        summary.append({"suite": suite, "overlap": overlap, **reductions,
                        "prefetch_timing": next(iter(semantics))[0],
                        "expected_tasks": 30 if suite == "Short" else 10})
        if suite != "Short":
            for (_, tid), episodes in sorted(by_task.items()):
                task_rows.append({"suite": suite, "overlap": overlap, "task_id": tid,
                                  "episodes": len(episodes), "successes": sum(successful(r) for r in episodes),
                                  "successful_robot_sec": summarize_episodes(episodes)["successful_robot_sec_task_equal"]})
    comparisons = []
    for suite in sorted({key[0] for key in by_condition}):
        groups = {p: values for (s, p), values in by_condition.items() if s == suite}
        if len(groups) < 2:
            continue
        task_means = {}
        episode_times = {}
        for p, values in groups.items():
            times = defaultdict(list)
            episode_times[p] = {}
            for row in values:
                if successful(row):
                    t = robot_success_sec(row)
                    times[task_key(row)].append(t)
                    episode_times[p][(*task_key(row), row["trial"])] = t
            task_means[p] = {k: fmean(v) for k, v in times.items()}
        common_tasks = set.intersection(*(set(v) for v in task_means.values()))
        common_trials = set.intersection(*(set(v) for v in episode_times.values()))
        for p in sorted(groups):
            paired_by_task = defaultdict(list)
            for key in common_trials:
                paired_by_task[key[:2]].append(episode_times[p][key])
            comparisons.append({"suite": suite, "overlap": p,
                                "common_success_tasks": len(common_tasks),
                                "task_equal_success_sec_common_tasks": fmean(task_means[p][k] for k in common_tasks) if common_tasks else None,
                                "common_success_trials": len(common_trials),
                                "task_equal_success_sec_common_trials": fmean(fmean(v) for v in paired_by_task.values()) if paired_by_task else None})
    return summary, task_rows, comparisons


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiments", nargs="+", type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    args = p.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        p.error("Use a new, empty output directory; source results are never overwritten")
    out = args.output_dir.resolve()
    for source in args.experiments:
        if out.is_relative_to(source.resolve()):
            p.error("Output must be outside source experiment directories")
    out.mkdir(parents=True, exist_ok=True)
    provenance = {}
    lines = ["# 既存結果の再集計", "", "virtual_task_secを使用し、成功試行をタスク内で平均した後、タスクを等重みで平均。",
             "成功ゼロのタスクは完遂時間を定義できないため除外し、件数とIDを明示。共通成功タスク・試行は別表。",
             "旧ログを新しい保持・先読み方式で実行した結果に読み替えるものではありません。", ""]
    for experiment in args.experiments:
        rows, files, exclusions = load_experiment(experiment.resolve())
        summary, tasks, comparisons = summarize(rows)
        dest = out / experiment.name
        dest.mkdir()
        write_csv(dest / "summary.csv", summary)
        write_csv(dest / "tasks.csv", tasks)
        write_csv(dest / "common_success.csv", comparisons)
        (dest / "excluded_batches.json").write_text(json.dumps(exclusions, indent=2) + "\n")
        provenance[experiment.name] = files
        lines += [f"## {experiment.name}", "", f"採用 {len(rows)} 試行。除外 {len(exclusions)} バッチ。", "",
                  "|Suite|Overlap|Tasks|Episodes|SR task-equal %|Successful robot s task-equal|Successful tasks|",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for row in summary:
            t = row["successful_robot_sec_task_equal"]
            lines.append(f"|{row['suite']}|{row['overlap']:.0%}|{row['tasks']}|{row['episodes']}|{row['success_rate_task_equal_pct']:.2f}|{t:.4f}|{row['successful_task_count']}|" if t is not None else
                         f"|{row['suite']}|{row['overlap']:.0%}|{row['tasks']}|{row['episodes']}|{row['success_rate_task_equal_pct']:.2f}|undefined|0|")
        lines.append("")
    (out / "source_sha256.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    (out / "README.md").write_text("\n".join(lines).rstrip() + "\n")
    print(out)


if __name__ == "__main__":
    main()
