"""Read-only p50 report. Missing cells remain visible; historical replays stay separate."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import mean
import sys
import subprocess
import zipfile

import numpy as np

from audit import audit, read_csv
from contract import (
    BASELINE,
    BASE_SHA,
    SCHEMA,
    SPATIAL_SHA,
    BUDGET,
    REV,
    completed_folder,
    design,
    marker,
    model_id,
    read,
)
from prefix import compare_prefix

spec = importlib.util.spec_from_file_location("legacy_native50_audit", BASELINE / "audit.py")
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)
WRAPPER_SHA = "4ad580cc33548d1135bf99416083d8591636c29b2d1f5959a12831e95033a882"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def run_identity(plan):
    suite = plan["suite"]
    require(
        plan["rtt_mode"] == "zero"
        and plan["fixed_ms"] is None
        and plan["policy_action_budget"] == BUDGET[suite]
        and plan["precision"] == "bf16"
        and plan["compile"] == "off"
        and plan["chunk"] == 8
        and plan["physics_ms"] == 50
        and plan["integrator_ms"] == 2
        and all(
            plan[k] == v
            for k, v in (
                ("gpu", 0),
                ("warmups", 2),
                ("stabilize_native_steps", 10),
                ("sensor_latency_ms", 0),
                ("sensor_phase_ms", 0),
                ("extra_transport_ms", 0),
            )
        )
        and plan["stall"] == "freeze"
        and plan["seed"] == 7
        and plan["env_seed"] == 0,
        "unexpected run contract",
    )
    if plan["schema"] == SCHEMA:
        require(plan["phase"] == "study", "use full study, not diagnostic trials")
        t, n, ps, policies, video = design(suite, "study")
        require(
            [plan[k] for k in ("tasks", "trials", "overlaps", "policies", "video", "episodes")]
            == [t, n, ps, policies, video, len(t) * n * len(ps) * len(policies)],
            "study design differs",
        )
        return False, policies[0]
    require(
        plan["schema"] == "simplified-native50-v1"
        and suite == "libero_spatial"
        and plan["git_commit"] == BASE_SHA
        and plan["manifest_sha256"] == SPATIAL_SHA
        and plan["trials"] == 10
        and plan["video"] is False,
        "invalid baseline",
    )
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in BASELINE.glob("*.py")}
    require(plan["scripts"] == hashes, "historical script hashes differ")
    if plan["phase"] == "study":
        require(
            plan["tasks"] == [0, 6]
            and plan["overlaps"] == [0, 10, 25, 50]
            and plan["episodes"] == 80,
            "historical study design",
        )
    else:
        require(
            plan["phase"] == "spatial-p50-extension"
            and plan["tasks"] == [1, 2, 3, 4, 5, 7, 8, 9]
            and plan["overlaps"] == [50]
            and plan["episodes"] == 80
            and plan["wrapper_sha256"] == WRAPPER_SHA,
            "unexpected Spatial extension",
        )
    return True, "fifo_full"


def outcome(root, name, suite, task, trial, policy, v1):
    if not (root / (name + ".json")).exists():
        failures = list(root.glob(f"attempt-*/{name}/invalid.json"))
        return dict(
            status="invalid" if failures else "missing", diagnostics=[str(p) for p in failures]
        )
    folder = completed_folder(root, name)
    cfg = read(folder / "configuration.json")
    require(
        [
            cfg[k]
            for k in (
                "suite",
                "task_id",
                "trial",
                "overlap_pct",
                "virtual_rtt_mode",
                "policy_action_budget",
            )
        ]
        == [suite, task, trial, 50, "zero", BUDGET[suite]],
        "marker/episode identity mismatch",
    )
    require(cfg.get("policy", "fifo_full") == policy, "marker/policy mismatch")
    md = cfg["policy_metadata"]
    require(
        not md.get("synthetic_fixture")
        and md["model_id"] == model_id(suite)
        and md["checkpoint_revision"] == REV[suite]
        and md["checkpoint_manifest_sha256"] == read(root / "plan.json")["manifest_sha256"]
        and md["precision"] == "bf16"
        and md["load_in_4bit"] is False
        and md["compilation"] == "disabled",
        "unexpected policy metadata",
    )
    tr = folder / "trace"
    (legacy.audit if v1 else audit)(tr, 50, BUDGET[suite])
    (ep,) = read_csv(tr / "episodes.csv")
    requests = read_csv(tr / "inference_requests.csv")
    actions = read_csv(tr / "action_trace.csv")
    require(all(float(r["virtual_rtt_s"]) == 0 for r in requests), "nonzero RTT trace")
    ages = [float(a["physical_staleness_s"]) for a in actions]
    detail = dict(
        status="valid",
        episode=str(folder),
        initial_sha=cfg["initial_state_sha"],
        success=ep["success"] == "True",
        actions=len(actions),
        requests=len(requests),
        skips=int(ep.get("alignment_skipped", 0)),
        physical_sec=float(ep["physics_elapsed_sec"]),
        end=ep["termination_reason"],
        staleness_sec=dict(
            mean=mean(ages), p50=float(np.median(ages)), p95=float(np.percentile(ages, 95))
        ),
    )
    if suite == "libero_spatial" and task in (0, 6):
        before = json.loads(actions[0]["state_before"])
        target = "akita_black_bowl_1"  # On(target, plate_1) in both task BDDL goals
        z0 = before["objects"][target][2]
        last = -1.0
        switches = []
        heights = []
        for a in actions:
            command = json.loads(a["applied"])[-1]
            state = json.loads(a["state_after"])
            if (last > 0) != (command > 0):
                switches.append(
                    dict(
                        n=int(a["completed"]),
                        close=command > 0,
                        apply_physics_s=float(a["physics_start_s"]),
                        eef_before=json.loads(a["state_before"])["eef"],
                    )
                )
            heights.append(state["objects"][target][2] - z0)
            last = command
        detail.update(
            gripper_switches=switches,
            first_close_command=next((x for x in switches if x["close"]), None),
            max_target_lift_m=max([0.0, *heights]),
            confirmed_first_grasp=None,
            video=str(folder / "physics.mp4") if (folder / "physics.mp4").exists() else None,
        )
    return detail


def report(roots, paired):
    expected = {
        (s, t, i, p)
        for s in (["libero_spatial"] if paired else BUDGET)
        for t in ([0, 6] if paired else range(10))
        for i in range(10)
        for p in (["fifo_full", "aligned_tail"] if paired else ["fifo_full"])
    }
    cells = {}
    plans = [(root, read(root / "plan.json")) for root in roots]
    study_pins = {
        hashlib.sha256((r / "plan.json").read_bytes()).hexdigest()
        for r, pl in plans
        if pl["schema"] == "simplified-native50-v1" and pl["phase"] == "study"
    }
    for root, pl in plans:
        if pl["phase"] == "spatial-p50-extension" and study_pins:
            require(
                pl["source_runs"]["study"]["plan_sha256"] in study_pins,
                "Spatial extension source differs",
            )
    v2_sources = set()
    for root, plan in plans:
        v1, policy = run_identity(plan)
        if not v1:
            v2_sources.add((plan["git_commit"], json.dumps(plan["scripts"], sort_keys=True)))
            require(len(v2_sources) == 1, "multiple v2 evaluators")
        require(
            any(
                k[0] == plan["suite"] and k[-1] == policy and k[1] in plan["tasks"]
                for k in expected
            ),
            "unrelated run",
        )
        for t in plan["tasks"]:
            for i in range(plan["trials"]):
                key = plan["suite"], t, i, policy
                if key not in expected:
                    continue
                require(key not in cells, f"duplicate trial {key}")
                name = f"task{t}-trial{i}-p50" if v1 else marker(t, i, 50, policy)
                try:
                    cells[key] = outcome(root, name, *key, v1)
                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    OSError,
                    EOFError,
                    IndexError,
                    subprocess.SubprocessError,
                    zipfile.BadZipFile,
                ) as exc:
                    cells[key] = dict(
                        status="invalid", diagnostics=[f"{type(exc).__name__}: {exc}"]
                    )
    missing = sorted(k for k in expected if k not in cells or cells[k]["status"] != "valid")
    groups = []
    for s, t, policy in sorted({(s, t, p) for s, t, _, p in expected}):
        valid = [
            v
            for (suite, task, _, p), v in cells.items()
            if (suite, task, p) == (s, t, policy) and v["status"] == "valid"
        ]
        successes = [v for v in valid if v["success"]]
        groups.append(
            dict(
                suite=s,
                task=t,
                policy=policy,
                valid=len(valid),
                success=len(successes),
                planned=10,
                sr_valid=len(successes) / len(valid) if valid else None,
                sr_planned=len(successes) / 10,
                budget_exhaustions=sum(v["end"] == "policy_budget" for v in valid),
                all_physics_sec=mean(v["physical_sec"] for v in valid) if valid else None,
                success_physics_sec=mean(v["physical_sec"] for v in successes)
                if successes
                else None,
            )
        )

    def avg(rows, col):
        xs = [x[col] for x in rows if x[col] is not None]
        return mean(xs) if xs else None

    totals = []
    for s, policy in sorted({(g["suite"], g["policy"]) for g in groups}):
        rows = [g for g in groups if (g["suite"], g["policy"]) == (s, policy)]
        totals.append(
            dict(
                suite=s,
                policy=policy,
                valid=sum(r["valid"] for r in rows),
                sr_valid_task_equal=avg(rows, "sr_valid"),
                sr_planned=avg(rows, "sr_planned"),
                success_time_task_equal=avg(rows, "success_physics_sec"),
                success_task_count=sum(r["success"] > 0 for r in rows),
            )
        )
    out = dict(
        complete=not missing,
        planned=len(expected),
        missing_or_invalid=missing,
        by_task=groups,
        by_suite=totals,
        episodes=[dict(key=k, **v) for k, v in sorted(cells.items())],
    )
    if not paired:
        out["short_task_equal_sr"] = avg(groups, "sr_valid") if not missing else None
        out["short_planned_sr"] = avg(groups, "sr_planned")
        out["short_success_task_equal_sec"] = avg(groups, "success_physics_sec")
        out["success_task_count"] = sum(g["success"] > 0 for g in groups)
    else:
        pairs = []
        for t in (0, 6):
            for i in range(10):
                a, b = [
                    cells.get(("libero_spatial", t, i, p), {})
                    for p in ("fifo_full", "aligned_tail")
                ]
                if a.get("status") == b.get("status") == "valid":
                    prefix = compare_prefix(Path(a["episode"]), Path(b["episode"]))
                    pairs.append(
                        dict(
                            task=t,
                            trial=i,
                            fifo=a["success"],
                            tail=b["success"],
                            matched_prefix=prefix,
                            delta_actions=b["actions"] - a["actions"],
                            delta_sec=b["physical_sec"] - a["physical_sec"],
                        )
                    )
        common = [v for v in pairs if v["fifo"] and v["tail"]]
        out.update(
            pairs=pairs,
            paired_count=len(pairs),
            outcomes={
                f"{a}->{b}": sum((p["fifo"], p["tail"]) == (a, b) for p in pairs)
                for a in (False, True)
                for b in (False, True)
            },
            paired_sr_delta=mean(int(p["tail"]) - int(p["fifo"]) for p in pairs) if pairs else None,
            common_success_delta_sec=avg(common, "delta_sec"),
            common_success_delta_actions=avg(common, "delta_actions"),
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paired", action="store_true")
    p.add_argument("runs", nargs="+", type=Path)
    a = p.parse_args()
    result = report(a.runs, a.paired)
    print(json.dumps(result, indent=2, allow_nan=False))
    sys.exit(0 if result["complete"] else 1)
