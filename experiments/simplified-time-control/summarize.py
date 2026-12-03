"""Read only audited completion markers. Give each LIBERO task equal weight."""

import csv
import json
from pathlib import Path
from statistics import mean

TIMES = ("task_time_sum_sec", "elapsed_virtual_sec", "physics_elapsed_sec", "host_wall_sec")


def summarize(root):
    root = Path(root)
    plan = json.loads((root / "plan.json").read_text())
    if plan.get("schema") != "simplified-native50-v1":
        raise ValueError("expected simplified-time plan")
    results = []
    missing = []
    for overlap in plan["overlaps"]:
        task_successes = []
        task_times = {key: [] for key in TIMES}
        valid = successes = 0
        for task in plan["tasks"]:
            episodes = []
            for trial in range(plan["trials"]):
                name = f"task{task}-trial{trial}-p{overlap}"
                marker = root / (name + ".json")
                if not marker.is_file():
                    missing.append(name)
                    continue
                folder = root / json.loads(marker.read_text())["episode"]
                config = json.loads((folder / "configuration.json").read_text())
                if config["policy_metadata"].get("synthetic_fixture") or [
                    config[k]
                    for k in ("task_id", "trial", "overlap_pct", "virtual_rtt_mode", "fixed_rtt_ms")
                ] != [task, trial, overlap, plan["rtt_mode"], plan["fixed_ms"]]:
                    raise ValueError(f"invalid episode identity {folder}")
                passed = json.loads((folder / "trace/timing_audit.json").read_text())["passed"]
                with (folder / "trace/episodes.csv").open() as f:
                    (ep,) = csv.DictReader(f)
                if passed is not True or ep["valid"] != "True":
                    raise ValueError(f"incomplete audit {folder}")
                episodes.append(ep)
            successful = [row for row in episodes if row["success"] == "True"]
            valid += len(episodes)
            successes += len(successful)
            if episodes:
                task_successes.append(len(successful) / len(episodes))
            for key in TIMES:
                if successful:
                    task_times[key].append(mean(float(row[key]) for row in successful))
        results.append(
            dict(
                overlap_pct=overlap,
                valid_episodes=valid,
                successes=successes,
                planned_episodes=len(plan["tasks"]) * plan["trials"],
                tasks_with_success=len(task_times[TIMES[0]]),
                task_equal_success_rate=mean(task_successes) if task_successes else None,
                success_only_task_equal_sec={
                    k: mean(v) if v else None for k, v in task_times.items()
                },
            )
        )
    return dict(complete=not missing, missing=missing, by_overlap=results)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    result = summarize(parser.parse_args().run)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["complete"] else 1)
