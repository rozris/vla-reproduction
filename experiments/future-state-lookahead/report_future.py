"""Read only audited studies. Produce task/trial-level comparisons and research figures."""

import argparse, csv, itertools, json
import math
import subprocess
import zipfile
from pathlib import Path
from statistics import mean
import numpy as np
from gate_future import validated, read, legacy_match
from evidence import check


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def manipulation(states, commands):
    check(len(states) == len(commands) + 1, "expected initial state and all endpoints")
    bowl = "akita_black_bowl_1"
    plate = "plate_1"
    start = states[0]["objects"]
    changes = []
    prev = False
    for j, (st, cmd) in enumerate(zip(states, commands)):
        close = cmd[-1] > 0
        if close != prev:
            diff = np.asarray(st["eef"]) - st["objects"][bowl][:3]
            changes.append(
                dict(
                    index=j + 1,
                    close=bool(close),
                    time_s=j * 0.05,
                    horizontal_m=float(np.linalg.norm(diff[:2])),
                    vertical_m=float(diff[2]),
                )
            )
        prev = close
    return dict(
        switches=changes,
        first_close=next((x for x in changes if x["close"]), None),
        max_lift_m=max(s["objects"][bowl][2] - start[bowl][2] for s in states),
        max_plate_displacement_m=max(
            float(np.linalg.norm(np.subtract(s["objects"][plate][:3], start[plate][:3])))
            for s in states
        ),
    )


def hist(root, task, trial, p, tail):
    from contract import completed_folder
    from results import legacy, run_identity
    from audit import audit
    from contract import SPATIAL_SHA, REV, BASE_SHA

    pl = read(root / "plan.json")
    run_identity(pl)
    check(
        pl["phase"] == "study"
        and pl["suite"] == "libero_spatial"
        and pl["manifest_sha256"] == SPATIAL_SHA
        and pl["rtt_mode"] == "zero"
        and pl["trials"] == 10
        and pl["tasks"] == [0, 6],
        "historical design",
    )
    check(
        pl["policies"] == ["aligned_tail"] if tail else pl["git_commit"] == BASE_SHA,
        "wrong baseline",
    )
    name = f"task{task}-trial{trial}-p{p}" + ("-aligned_tail" if tail else "")
    if not (root / (name + ".json")).exists():
        if list(root.glob(f"attempt-*/{name}/invalid.json")):
            raise ValueError("invalid baseline attempt")
        return None
    folder = completed_folder(root, name)
    cfg = read(folder / "configuration.json")
    md = cfg["policy_metadata"]
    check(
        (
            cfg["trial"],
            cfg["task_id"],
            cfg["overlap_pct"],
            md["checkpoint_revision"],
            md["precision"],
        )
        == (trial, task, p, REV["libero_spatial"], "bf16")
        and md["checkpoint_manifest_sha256"] == SPATIAL_SHA
        and md["load_in_4bit"] is False
        and md["compilation"] == "disabled"
        and not md.get("synthetic_fixture"),
        "historical identity",
    )
    tr = folder / "trace"
    (audit if tail else legacy.audit)(tr, p, 220)
    (ep,) = rows(tr / "episodes.csv")
    actions = rows(tr / "action_trace.csv")
    req = rows(tr / "inference_requests.csv")
    return dict(
        manipulation=manipulation(
            [json.loads(actions[0]["state_before"])]
            + [json.loads(a["state_after"]) for a in actions],
            [json.loads(a["applied"]) for a in actions],
        ),
        success=ep["success"] == "True",
        physical_s=float(ep["physics_elapsed_sec"]),
        virtual_s=float(ep["elapsed_virtual_sec"]),
        host_wall_s=float(ep["host_wall_sec"]),
        issued=len(req),
        used_requests=sum(int(r["used"]) > 0 for r in req),
        rtt_s=[float(r["measured_rtt_s"]) for r in req],
        age=[
            dict(
                source_age_s=float(a["physical_staleness_s"]),
                target_age_s=float(a["physical_staleness_s"]),
                alignment_error_s=float(a["physical_staleness_s"])
                - (int(a["action_index"]) - 1) * 0.05,
            )
            for a in actions
        ],
        reason=ep["termination_reason"],
        steps=len(actions),
        states=[json.loads(a["state_after"])["state_sha"] for a in actions],
        initial=cfg["initial_state_sha"],
        video=str(folder / "physics.mp4") if (folder / "physics.mp4").exists() else None,
    )


def current(root, task, trial, reference):
    marker = root / f"task{task}-trial{trial}.json"
    if not marker.exists():
        if list(root.glob(f"attempt-*/{marker.stem}/invalid.json")):
            raise ValueError("invalid attempt without completion")
        return None
    folder = validated(marker)
    cfg = read(folder / "configuration.json")
    if cfg["predictor"] == "oracle":
        legacy_match(folder, reference, 0, task, trial)
    ep = read(folder / "episode.json")
    events = [json.loads(x) for x in (folder / "events.jsonl").read_text().splitlines()]
    end = [e for e in events if e["kind"] == "action_end"]
    from evidence import audit

    obs = audit(folder)["observation_mae"]
    return dict(
        manipulation=manipulation(
            [cfg["start_state"]] + [e["state"] for e in end],
            [e["action"] for e in events if e["kind"] == "action_begin"],
        ),
        success=ep["reason"] == "success",
        steps=ep["applied"],
        initial=cfg["initial_hash"],
        states=[e["state"]["state_sha"] for e in end],
        observations=obs,
        video=str(folder / "physics.mp4"),
        **{
            k: ep[k]
            for k in (
                "reason",
                "physical_s",
                "virtual_s",
                "host_wall_s",
                "issued",
                "used_requests",
                "forecasts",
                "shadow_steps",
            )
        },
        age=[
            {k: e[k] for k in ("source_age_s", "target_age_s", "alignment_error_s")}
            for e in events
            if e["kind"] == "action_begin"
        ],
        service_s=[e["service_with_diagnostics_s"] for e in events if e["kind"] == "service_end"],
        rtt_s=[e["measured_rtt_s"] for e in events if e["kind"] == "receipt"],
    )


def interval(k, n):
    if not n:
        return None
    z = 1.95996398454
    center = (k + z * z / 2) / (n + z * z)
    margin = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return [center - margin, center + margin]


def summarize(paths, ref, tail):
    conditions = {}

    def collect(key, fn):
        check(key not in conditions, "duplicate condition")
        cells = {}
        for t, i in itertools.product((0, 6), range(10)):
            try:
                v = fn(t, i)
                cells[t, i] = dict(status="valid", **v) if v else dict(status="missing")
            except (
                ValueError,
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                EOFError,
                IndexError,
                subprocess.SubprocessError,
                zipfile.BadZipFile,
            ) as exc:
                cells[t, i] = dict(status="invalid", reason=str(exc))
        conditions[key] = cells

    for p in (0, 10, 25, 50):
        collect(("fifo", p, 0.0), lambda t, i: hist(ref, t, i, p, False))
    if tail:
        collect(("aligned_tail", 50, 0.0), lambda t, i: hist(tail, t, i, 50, True))
    versions = set()
    for root in paths:
        c = read(root / "plan.json")
        versions.add((c["git_sha"], json.dumps(c["scripts"], sort_keys=True)))
        check(
            len(versions) == 1 and c["phase"] == "study", "study source differs or smoke included"
        )
        collect((c["predictor"], c["p"], c["delta"]), lambda t, i: current(root, t, i, ref))
    groups = []
    trials = []
    for key, cells in conditions.items():
        for t in (0, 6):
            group = [v for (task, i), v in cells.items() if task == t]
            valid = [v for v in group if v["status"] == "valid"]
            k = sum(v["success"] for v in valid)
            groups.append(
                dict(
                    condition=key,
                    task=t,
                    planned=10,
                    valid=len(valid),
                    success=k,
                    sr=k / 10 if len(valid) == 10 else None,
                    wilson95=interval(k, len(valid)) if len(valid) == 10 else None,
                    missing=sum(v["status"] == "missing" for v in group),
                    invalid=sum(v["status"] == "invalid" for v in group),
                    unavailable=sum(v["reason"] == "prediction_unavailable" for v in valid),
                    success_physical_s=mean(v["physical_s"] for v in valid if v["success"])
                    if k
                    else None,
                )
            )
        trials.extend(dict(condition=key, task=t, trial=i, **v) for (t, i), v in cells.items())
    pairs = []
    for a, b in itertools.combinations(conditions, 2):
        for k, v in conditions[a].items():
            w = conditions[b][k]
            if v["status"] != w["status"] or v["status"] != "valid":
                continue
            check(v["initial"] == w["initial"], "unpaired initial states")
            first = next(
                (
                    j
                    for j, (x, y) in enumerate(itertools.zip_longest(v["states"], w["states"]), 1)
                    if x != y
                ),
                None,
            )
            pairs.append(
                dict(
                    a=a,
                    b=b,
                    task=k[0],
                    trial=k[1],
                    success=[v["success"], w["success"]],
                    first_divergence=first,
                    delta_physical_s=w["physical_s"] - v["physical_s"],
                    delta_requests=w["issued"] - v["issued"],
                )
            )
    equal = []
    for key in conditions:
        gs = [g for g in groups if g["condition"] == key]
        equal.append(
            dict(
                condition=key,
                sr=mean(g["sr"] for g in gs) if all(g["valid"] == 10 for g in gs) else None,
            )
        )
    contrasts = []
    for a, b in itertools.combinations(conditions, 2):
        matched = [r for r in pairs if r["a"] == a and r["b"] == b]
        up = sum(r["success"] == [False, True] for r in matched)
        down = sum(r["success"] == [True, False] for r in matched)
        discord = up + down
        prob = min(
            1.0, 2 * sum(math.comb(discord, j) for j in range(min(up, down) + 1)) / 2**discord
        )
        common = [r for r in matched if all(r["success"])]
        contrasts.append(
            dict(
                a=a,
                b=b,
                matched=len(matched),
                fail_to_success=up,
                success_to_fail=down,
                exact_mcnemar=prob if matched else None,
                common_success=len(common),
                common_success_delta_physical_s=mean(v["delta_physical_s"] for v in common)
                if common
                else None,
                common_success_delta_requests=mean(v["delta_requests"] for v in common)
                if common
                else None,
            )
        )
    return dict(tasks=groups, task_equal=equal, paired=pairs, contrasts=contrasts, trials=trials)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sync-fifo", required=True, type=Path)
    p.add_argument("--tail", type=Path)
    p.add_argument("studies", nargs="+", type=Path)
    a = p.parse_args()
    print(json.dumps(summarize(a.studies, a.sync_fifo, a.tail), allow_nan=False))
