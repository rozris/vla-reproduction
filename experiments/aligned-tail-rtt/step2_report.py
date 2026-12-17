"""Paired, task-balanced Step 2 candidate screening tables and report export."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import tarfile

from comparison import csv_rows
from object_report import avg, compare_loads
from step2_protocol import SPEC, audit, snapshot, uids
from tail_spec import check, publish, read

MODES = SPEC["modes"]
MODELS = SPEC["horizons"]
METRICS = (
    "P_ns", "V_ns", "W_ns",
    "received_per_s", "generated_with_drain_per_s",
    "gen_over_v_per_s", "gen_over_exec_rate",
    "replaced_active", "prefix_drop", "unused", "later_wait_ns",
)
TABLES = ("trials", "tasks", "summary", "comparisons", "calibrations", "missing", "invalid", "rounds")
FILES = ({t + ".csv" for t in TABLES}
         | {"coverage.json", "audit.json", "protocol.json", "code.sha",
            "screening.json", "load_pairs.csv", "loads.json", "step2-manifest.json"})


def enrich(root, h, rows):
    for r in rows:
        m, c = r["model"], r["condition_id"]
        path = root / m / c
        plan = read(path / "plan.json")
        condition = plan["condition"]
        k = condition["K"]
        entry = read(path / "ledger" / (r["uid"].replace("/", "-") + ".json"))
        events = path / "attempts" / entry["attempt"] / "events.jsonl"
        server = read(events.parent / "configuration.json")["server"]
        if "load_begin_ns" in server:
            check(server["load_begin_ns"] <= server["load_end_ns"] <= r["start_ns"], "model load boundary")
        r.update(load_begin_ns=server.get("load_begin_ns"), load_end_ns=server.get("load_end_ns"))
        trace = list(map(json.loads, events.read_text().splitlines()))
        received = sum(e["received"] <= r["end_ns"] for e in trace if e["event"] in ("install", "drain"))
        r.setdefault("replaced_active", 0)
        r.setdefault("max_late_arrival_steps", 0)
        r.setdefault("late_arrival_count", 0)
        r.update(
            H=k, K=k, L=condition["L"], D=condition["D"], target_ns=condition["target_ns"],
            offset_max=max(e["offset"] for e in trace if e["event"] == "action"),
            received=received, received_rows=k * received, adopted=k * r["installed"] - r["skipped"],
            received_per_s=1e9 * k * received / r["W_ns"],
            generated_with_drain_per_s=1e9 * r["generated"] / (r["W_ns"] + r["drain_ns"]),
            gen_over_v_per_s=1e9 * r["generated"] / r["V_ns"],
            gen_over_exec_rate=(r["generated"] * r["C_ns"]) / r["V_ns"],
            energy_j=None, revision=h["profiles"][m]["revision"], load_tag=h["profiles"][m]["load"],
        )


def paired(items, ids, group, m, task):
    results = []
    for a, b in combinations(MODES, 2):
        pairs = [(items[a, i], items[b, i]) for i in ids if (a, i) in items and (b, i) in items]
        check(all((x["initial"], x["seed"]) == (y["initial"], y["seed"]) for x, y in pairs), "pair identity")
        both = [(x, y) for x, y in pairs if x["success"] and y["success"]]
        left = sum(x["success"] and not y["success"] for x, y in pairs)
        right = sum(y["success"] and not x["success"] for x, y in pairs)
        row = dict(
            suite=group, model=m, task=task, left=a, right=b, planned=len(ids), paired=len(pairs),
            complete=len(pairs) == len(ids), both=len(both), only_left=left, only_right=right,
            neither=len(pairs) - len(both) - left - right,
            left_minus_right_pp=100 * (left - right) / len(pairs) if pairs else None,
        )
        for key in METRICS:
            row["both_success_delta_" + key] = mean(x[key] - y[key] for x, y in both) if both else None
        results.append(row)
    return results


def tables(rows, suites, scope):
    tasks, summary, comparisons, missing = [], [], [], []
    by = {(r["suite"], r["model"], r["condition_id"], r["uid"]): r for r in rows}
    check(len(by) == len(rows), "duplicate trial")
    ids = uids(scope)
    for suite in suites:
        for m in MODELS:
            items = {(c, u): by[suite, m, c, u] for c in MODES for u in ids if (suite, m, c, u) in by}
            comparisons.extend(paired(items, ids, suite, m, "all"))
            for t in sorted({i.split("/")[0] for i in ids}):
                group = [u for u in ids if u.startswith(t + "/")]
                comparisons.extend(paired(items, group, suite, m, t))
                for c in MODES:
                    key = dict(suite=suite, model=m, condition_id=c, task=t)
                    missing.extend(dict(key, uid=u) for u in group if (c, u) not in items)
                    valid = [items[c, u] for u in group if (c, u) in items]
                    wins = [r for r in valid if r["success"]]
                    full = len(group) == len(valid)
                    tasks.append(dict(
                        key, planned=len(group), valid=len(valid), successes=len(wins), complete=full,
                        valid_sr=len(wins) / len(valid) if valid else None,
                        sr=len(wins) / len(group) if full else None,
                        max_late_arrival_steps=max((r["max_late_arrival_steps"] for r in valid), default=0),
                        late_arrival_count=sum(r["late_arrival_count"] for r in valid),
                        **{k: avg(wins, k) for k in METRICS},
                        **{"all_" + k: avg(valid, k) for k in (
                            "gen_over_v_per_s", "gen_over_exec_rate",
                            "replaced_active", "prefix_drop", "unused", "later_wait_ns",
                        )},
                    ))
    check(sum(x["valid"] for x in tasks) == len(rows), "unexpected trial")
    for suite in suites:
        for c in MODES:
            duo = []
            for m in MODELS:
                ts = [x for x in tasks if x["suite"] == suite and x["model"] == m and x["condition_id"] == c]
                valid = sum(x["valid"] for x in ts)
                wins = sum(x["successes"] for x in ts)
                complete = all(x["complete"] for x in ts)
                duo.append(dict(
                    suite=suite, model=m, condition_id=c, planned=sum(x["planned"] for x in ts),
                    **{key: sum(r[key] for r in rows if (r["suite"],r["model"],r["condition_id"]) == (suite,m,c))
                       for key in ("replaced_active","prefix_drop","unused","later_wait_ns")},
                    **{key: avg(ts,"all_"+key) for key in ("gen_over_v_per_s","gen_over_exec_rate")},
                    valid=valid, successes=wins, valid_sr=wins / valid if valid else None, complete=complete,
                    task_count=len(ts), sr=avg(ts, "sr") if complete else None,
                    excluded_tasks=sum(not x["successes"] for x in ts),
                    max_late_arrival_steps=max((x["max_late_arrival_steps"] for x in ts), default=0),
                    late_arrival_count=sum(x["late_arrival_count"] for x in ts),
                    **{"successful_task_mean_" + k: avg(ts, k) for k in METRICS},
                    **{"all_task_mean_" + k: avg(ts, "all_" + k) for k in (
                        "gen_over_v_per_s", "gen_over_exec_rate",
                        "replaced_active", "prefix_drop", "unused", "later_wait_ns",
                    )},
                ))
            for r in duo:
                r["rank"] = 1 + sum(x["sr"] > r["sr"] for x in duo) if all(x["complete"] for x in duo) else None
            summary.extend(duo)
    return dict(tasks=tasks, summary=summary, comparisons=comparisons, missing=missing, trials=rows)


def screen(summary):
    """Descriptive Stage 2-A criteria only. Never feed results back to the scheduler."""
    cells = {(r["model"], r["condition_id"]): r for r in summary}
    if len(cells) != 12 or not all(r["suite"] == "libero_goal" and r["complete"]
                                  and r["planned"] == 50 for r in summary):
        return {"status": "unavailable"}
    result = {}
    for mode in MODES[1:]:
        oft, pi = (cells[m, mode] for m in ("openvla_oft", "pi05"))
        so, sp = (cells[m, "sync_k"] for m in ("openvla_oft", "pi05"))
        key = "successful_task_mean_V_ns"
        axes = dict(
            sr_band=.65 <= oft["sr"] <= .82 and .76 <= pi["sr"] <= .88,
            rank_and_drop=pi["sr"] > oft["sr"] and
                sp["successes"] - pi["successes"] < so["successes"] - oft["successes"],
            shorter_v=all(a[key] is not None and b[key] is not None and a[key] < b[key]
                          for a,b in ((oft,so),(pi,sp))),
            throughput=all(1.35 <= x["gen_over_exec_rate"] <= 1.60 for x in (oft,pi)))
        result[mode] = dict(axes, meets_all=all(axes.values()))
    return dict(status="descriptive", candidates=result)


def report(roots, out, aggregate=False):
    check(not any(out.is_relative_to(r) for r in roots), "external output only")
    suites, rows, audits, cals, rounds, invalid = [], [], {}, [], [], []
    for root in roots:
        before = snapshot(root)
        h, data, cov = audit(root)
        suite = h["suite"]
        if aggregate:
            check(suite in SPEC["budget"] and h["scope"] == "pilot" and h["schema"] == SPEC["schemas"][1],
                  "wrong pilot")
        check(suite not in suites, "duplicate suite")
        if suites:
            for m, p in h["profiles"].items():
                check(all(p[k] == first[m][k] for k in ("assets_sha", "revision", "device", "load", "server_sha")),
                      "mixed campaigns")
        else:
            first = h["profiles"]
        suites.append(suite)
        audits[suite] = cov
        enrich(root, h, data)
        rows.extend(data)
        cals.extend(dict(suite=suite, model=m, **x) for m, x in cov["calibrations"].items())
        for f in root.glob("rounds/*/round.json"):
            spec = read(f)
            end = f.parent / "end.json"
            rounds.append(dict(
                suite=suite, round_id=f.parent.name,
                **{k: spec.get(k) for k in ("mode", "models", "deadline", "cap", "reserve", "total_bytes", "approval")},
                end=read(end) if end.exists() else None,
            ))
        invalid.extend(dict(suite=suite, path=str(p.relative_to(root)), detail=read(p))
                       for p in root.glob("*/*/attempts/*/invalid.json"))
        check(before == snapshot(root), "source changed")
    data = tables(rows, suites, h["scope"])
    data.update(calibrations=cals, rounds=rounds, invalid=invalid)
    coverage = dict(
        planned=len(rows) + len(data["missing"]), valid=len(rows), missing=len(data["missing"]),
        invalid_attempts=len(invalid), energy="not_measured",
        max_late_arrival_steps=max((a["max_late_arrival_steps"] for a in audits.values()), default=0),
        late_arrival_count=sum(a["late_arrival_count"] for a in audits.values()),
        complete=not data["missing"] and all(a["complete"] for a in audits.values()),
        suites=audits,
    )
    out.mkdir(parents=True)
    if coverage["complete"] and not invalid and h["scope"] == "pilot":
        publish(out / "screening.json", screen(data["summary"]))
    for key, items in data.items():
        with (out / (key + ".csv")).open("x") as f:
            csv_rows(f, items)
    for key, obj in dict(coverage=coverage, audit=audits, protocol=SPEC).items():
        publish(out / (key + ".json"), obj)
    (out / "code.sha").write_text(first["pi05"]["revision"] + "\n")
    print(json.dumps(coverage))


def export(run, out):
    check(not out.is_relative_to(run), "external archive")
    with tarfile.open(out, "x:gz") as tar:
        for d in [run, run / "aggregate", *run.glob("libero_*/*-report"), *run.glob("libero_*/load-comparison")]:
            if not d.is_dir() or d.resolve() != d:
                continue
            for f in sorted(d.iterdir()):
                if f.name in FILES and f.is_file() and not f.is_symlink() and f.stat().st_nlink == 1:
                    tar.add(f, arcname=str(f.relative_to(run)), recursive=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    for cmd, args in [("aggregate", ["root"]), ("compare-loads", ["serial", "dual"]), ("export", ["run"])]:
        parser = sub.add_parser(cmd)
        for k in args + ["out"]:
            parser.add_argument("--" + k, type=lambda x: Path(x).resolve(), required=True,
                                action="append" if k == "root" else "store")
    a = p.parse_args()
    if a.command == "aggregate":
        report(a.root, a.out, True)
    elif a.command == "export":
        export(a.run, a.out)
    else:
        for path in (a.serial, a.dual):
            from step2_protocol import phase_review
            _, data, cov = phase_review(path, "dual" if path == a.dual else "serial")
            if path == a.dual:
                check(all(any(r["peer_fraction"] > 0 for r in data if r["model"] == m) for m in MODELS), "no overlap")
        compare_loads(a.serial, a.dual, a.out, tuple(SPEC["schemas"]))
