"""Paper §3.1 reductions. Missing successful tasks are explicit, never zero-filled."""
import math
from collections import defaultdict
from statistics import fmean


def successful(row):
    return str(row.get("success", "")).strip().lower() in ("true", "1", "yes")


def number(row, key):
    value = row.get(key)
    if value in (None, ""):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def robot_success_sec(row):
    key = "virtual_task_sec" if row.get("timeline") == "virtual_event" or (not row.get("timeline") and "virtual_task_sec" in row) else "wall_sec"
    return number(row, key)


def task_key(row):
    return (str(row.get("suite", "")), str(row["task_id"]))


def successful_task_mean(rows, key=None):
    values = defaultdict(list)
    for row in rows:
        if successful(row):
            value = robot_success_sec(row) if key is None else number(row, key)
            if value is not None:
                values[task_key(row)].append(value)
    means = {task: fmean(v) for task, v in values.items()}
    return fmean(means.values()) if means else None


def summarize_episodes(rows):
    rows = list(rows)
    tasks = defaultdict(list)
    times = defaultdict(list)
    seen = set()
    for row in rows:
        task = task_key(row)
        episode = (*task, str(row["trial"]))
        if episode in seen:
            raise ValueError(f"Duplicate episode {episode}")
        seen.add(episode)
        tasks[task].append(float(successful(row)))
        if successful(row):
            value = robot_success_sec(row)
            if value is None:
                raise ValueError(f"Missing successful robot time for {episode}")
            times[task].append(value)
    missing = sorted(set(tasks) - set(times))
    return {
        "episodes": len(rows), "tasks": len(tasks),
        "successes": sum(successful(r) for r in rows),
        "success_rate_task_equal_pct": 100 * fmean(fmean(v) for v in tasks.values()) if tasks else None,
        "successful_robot_sec_task_equal": fmean(fmean(v) for v in times.values()) if times else None,
        "successful_task_count": len(times),
        "zero_success_tasks": [f"{s}/{t}" for s, t in missing],
        "successful_time_task_coverage": len(times) / len(tasks) if tasks else 0,
    }
