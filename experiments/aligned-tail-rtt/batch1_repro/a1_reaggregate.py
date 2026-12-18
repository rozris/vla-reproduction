#!/usr/bin/env python3
"""A1: Re-aggregate vla2 report.json or *-report.tar.gz with unified metrics.

Separates prefix discard (D/G), terminal unused (U/G), other drops
((selection_drop + replaced_active)/G), and post-terminal in-flight actions
(after_terminal/generated_total), alongside P, V, W, RTT, Offset, Age, Energy,
Q variants, later_wait_episodes, peer_fraction, and full denominators.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import mean, median
import sys
import tarfile


def to_float(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if not s:
        return None
    return float(Fraction(s))


def load_report(path: Path) -> tuple[str, dict]:
    if path.is_dir():
        p = path / "report.json"
        if not p.is_file():
            p = path / "vla2" / "report.json"
        return path.name, json.loads(p.read_text(encoding="utf-8"))
    if path.name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(path, "r:gz") as tf:
            for cand in ("vla2/report.json", "report.json"):
                if cand in tf.getnames():
                    return path.name, json.loads(tf.extractfile(cand).read().decode("utf-8"))
        raise FileNotFoundError(f"report.json not found in {path}")
    return path.name, json.loads(path.read_text(encoding="utf-8"))


def task_equal_mean(rows: list[dict], fn) -> float | None:
    by_task: dict[int, list[float]] = defaultdict(list)
    for r in rows:
        val = fn(r)
        if val is not None:
            by_task[r["task"]].append(val)
    if not by_task:
        return None
    return mean(mean(vs) for vs in by_task.values())


def quantile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(q * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def summarize_group(source: str, rows: list[dict]) -> dict:
    r0 = rows[0]
    planned = len(rows)
    valid_rows = [r for r in rows if r.get("valid")]
    valid = len(valid_rows)
    wins = [r for r in valid_rows if r.get("success")]
    n_win = len(wins)
    missing = planned - valid
    invalid_attempts = sum(int(r.get("invalid_attempts", 0)) for r in rows)
    retried_uids = sum(1 for r in valid_rows if r.get("attempts_before_valid", 0))
    later_wait_ep = sum(1 for r in valid_rows if (to_float(r.get("later_wait_ns")) or 0.0) > 0)

    # Pooled RTT statistics across all requests in valid trials (excluding chunk 1 for async steady-state too)
    all_rtts_ms = [x / 1e6 for r in valid_rows for x in (r.get("rtt_ns") or [])]
    all_rtts_ms.sort()
    sub_rtts_ms = [x / 1e6 for r in valid_rows for x in (r.get("rtt_ns") or [])[1:]]
    sub_rtts_ms.sort()

    def _pct(x):
        return ",".join(map(str, x)) if isinstance(x, list) else str(x)

    c_ns = to_float(r0.get("C_ns"))
    f_ns = to_float(r0.get("F_ns"))
    r_ns = to_float(r0.get("R_ns"))

    # Task-equal averages over successful episodes (matching paper §3.1)
    def te(fn):
        return task_equal_mean(wins, fn)

    rec = {
        "source": source,
        "condition": r0["condition"],
        "suite": r0["suite"],
        "model": r0["model"],
        "policy": r0["policy"],
        "overlap_pct": _pct(r0.get("requested_pct")),
        "K": r0.get("K"),
        "L": r0.get("L"),
        "C_ms": round(c_ns / 1e6, 4) if c_ns else None,
        "F_ms": round(f_ns / 1e6, 4) if f_ns else None,
        "R_cal_ms": round(r_ns / 1e6, 4) if r_ns else None,
        "planned": planned,
        "valid": valid,
        "successes": n_win,
        "failures": valid - n_win,
        "missing": missing,
        "invalid_attempts": invalid_attempts,
        "retried_uids": retried_uids,
        "later_wait_episodes": later_wait_ep,
        "sr": round(n_win / planned, 4) if missing == 0 and planned else None,
        "valid_sr": round(n_win / valid, 4) if valid else None,
        "peer_fraction_mean": round(mean(r["peer_fraction"] for r in valid_rows if r.get("peer_fraction") is not None), 4)
        if any(r.get("peer_fraction") is not None for r in valid_rows) else None,
        # Action & request counts (task-equal mean over successful episodes)
        "G_mean": round(te(lambda r: float(r["G"])), 2) if n_win else None,
        "G_total_issued_mean": round(te(lambda r: float(r["generated_total"])), 2) if n_win else None,
        "E_exec_mean": round(te(lambda r: float(r["N"])), 2) if n_win else None,
        "D_prefix_mean": round(te(lambda r: float(r["prefix_drop"])), 2) if n_win else None,
        "U_term_unused_mean": round(te(lambda r: float(r["terminal_unused"])), 2) if n_win else None,
        "other_drop_mean": round(te(lambda r: float(r["selection_drop"] + r["replaced_active"])), 2) if n_win else None,
        "after_term_mean": round(te(lambda r: float(r["after_terminal"])), 2) if n_win else None,
        "N_req_mean": round(te(lambda r: float(len(r["rtt_ns"]))), 2) if n_win else None,
        # Separated discard / unused rates (task-equal mean over successful episodes)
        "prefix_drop_rate_D_over_G": round(te(lambda r: r["prefix_drop"] / r["G"]), 4) if n_win else None,
        "term_unused_rate_U_over_G": round(te(lambda r: r["terminal_unused"] / r["G"]), 4) if n_win else None,
        "other_drop_rate_over_G": round(te(lambda r: (r["selection_drop"] + r["replaced_active"]) / r["G"]), 4) if n_win else None,
        "after_term_rate_over_issued": round(te(lambda r: r["after_terminal"] / r["generated_total"]), 4) if n_win else None,
        "one_minus_E_over_G": round(te(lambda r: 1.0 - r["N"] / r["G"]), 4) if n_win else None,
        # Throughput & Q variants (task-equal mean over successful episodes)
        "G_over_V_per_s": round(te(lambda r: to_float(r.get("G_over_V_per_s"))), 3) if n_win else None,
        "Q_vla2": round(te(lambda r: to_float(r.get("Q"))), 4) if n_win else None,
        "Q_issued_over_E": round(te(lambda r: r["generated_total"] / r["N"]), 4) if n_win else None,
        "Q_G_over_E": round(te(lambda r: r["G"] / r["N"]), 4) if n_win else None,
        # Clocks (seconds, task-equal mean over successful episodes)
        "P_s": round(te(lambda r: to_float(r["P_ns"]) / 1e9), 3) if n_win else None,
        "V_s": round(te(lambda r: to_float(r["V_ns"]) / 1e9), 3) if n_win else None,
        "W_s": round(te(lambda r: to_float(r["W_ns"]) / 1e9), 3) if n_win else None,
        "first_wait_ms": round(te(lambda r: to_float(r["first_wait_ns"]) / 1e6), 2) if n_win else None,
        # Offset & Age (task-equal mean over successful episodes)
        "offset_mean": round(te(lambda r: to_float(r.get("mean_offset"))), 3) if n_win else None,
        "offset_max": max((r["offset_max"] for r in wins if r.get("offset_max") is not None), default=None),
        "age_v_mean_ms": round(te(lambda r: to_float(r.get("mean_age_v_ns")) / 1e6), 2) if n_win else None,
        "age_v_max_ms": round(te(lambda r: to_float(r.get("max_age_v_ns")) / 1e6), 2) if n_win else None,
        # RTT (ms, pooled across all valid trials)
        "rtt_mean_ms": round(mean(all_rtts_ms), 2) if all_rtts_ms else None,
        "rtt_p50_ms": round(median(all_rtts_ms), 2) if all_rtts_ms else None,
        "rtt_p95_ms": round(quantile(all_rtts_ms, 0.95), 2) if all_rtts_ms else None,
        "rtt_max_ms": round(max(all_rtts_ms), 2) if all_rtts_ms else None,
        "rtt_sub_p50_ms": round(median(sub_rtts_ms), 2) if sub_rtts_ms else None,
        # Energy (J, task-equal mean over successful episodes with energy)
        "energy_j": round(te(lambda r: to_float(r.get("energy_j"))), 2)
        if any(r.get("energy_j") is not None for r in wins) else None,
    }
    return rec


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", type=Path, help="report.json, report dir, or *-report.tar.gz")
    ap.add_argument("--csv", type=Path, help="Write unified table to CSV")
    ap.add_argument("--json", dest="json_out", type=Path, help="Write unified table to JSON")
    args = ap.parse_args(argv)

    records = []
    for path in args.inputs:
        src, doc = load_report(path)
        by_cid: dict[str, list[dict]] = defaultdict(list)
        for t in doc["trials"]:
            by_cid[t["condition"]].append(t)
        for cid, rows in sorted(by_cid.items(), key=lambda kv: (
            kv[1][0]["suite"], kv[1][0]["model"], kv[1][0]["policy"], kv[1][0]["L"], kv[0]
        )):
            records.append(summarize_group(src, rows))

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            w.writeheader()
            w.writerows(records)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compact console table
    cols = [
        ("suite", 14), ("model", 11), ("policy", 14), ("overlap_pct", 4),
        ("valid", 5), ("sr", 6), ("Q_vla2", 6),
        ("prefix_drop_rate_D_over_G", 7), ("term_unused_rate_U_over_G", 7),
        ("other_drop_rate_over_G", 7), ("E_exec_mean", 6), ("V_s", 6), ("energy_j", 7),
    ]
    header = " | ".join(f"{name[:w]:>{w}}" for name, w in cols)
    print(header)
    print("-" * len(header))
    for r in records:
        vals = []
        for name, w in cols:
            v = r.get(name)
            s = "-" if v is None else str(v)
            vals.append(f"{s:>{w}}")
        print(" | ".join(vals))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
