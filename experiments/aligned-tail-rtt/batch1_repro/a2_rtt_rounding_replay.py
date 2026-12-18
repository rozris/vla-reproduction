#!/usr/bin/env python3
"""A2: CPU replay of RTT rounding rules (floor / half_up / ceil) on existing vla2 RTT logs.

Uses exact Fraction arithmetic identical to vla2/audit.py:_indices().
Optionally simulates paper RTX 4090 Table 7 control periods (--simulate-4090)
to preview C2 shift in discarded action counts before spending GPU time.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import mean
import sys
import tarfile

PAPER_4090_R_NS = {
    "openvla_oft": 1487 * 100_000,  # 148.7 ms
    "pi05": 1361 * 100_000,         # 136.1 ms
}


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


def round_rtt(rtt_ns: int, period_ns: Fraction, mode: str, k: int) -> int:
    raw = Fraction(rtt_ns) / period_ns
    q, rem = divmod(raw.numerator, raw.denominator)
    if mode == "floor":
        num = q
    elif mode == "half_up":
        num = q + int(2 * rem >= raw.denominator)
    elif mode == "ceil":
        num = q + int(rem > 0)
    else:
        raise ValueError(f"unknown mode: {mode}")
    return max(0, min(k - 1, num))


def quantile(vals: list[float], q: float) -> float:
    idx = max(0, min(len(vals) - 1, math.ceil(q * len(vals)) - 1))
    return vals[idx]


def analyze_group(source: str, rows: list[dict], simulate_4090: bool) -> list[dict]:
    r0 = rows[0]
    k = int(r0["K"])
    l = int(r0["L"])
    model = r0["model"]
    c_ns = Fraction(str(r0["C_ns"]))
    r_cal = Fraction(str(r0["R_ns"])) if r0.get("R_ns") is not None else None

    # Subsequent chunks only (chunk 1 always has skip=0)
    sub_rtts = [int(x) for r in rows if r.get("valid") for x in (r.get("rtt_ns") or [])[1:]]
    if not sub_rtts:
        return []

    period_variants = [("actual_C", c_ns)]
    if simulate_4090 and model in PAPER_4090_R_NS and l > 0:
        period_variants.append(("paper_4090_exact_C", Fraction(PAPER_4090_R_NS[model] * 3, 2 * l)))

    out = []
    for label, p_ns in period_variants:
        ratios = sorted(float(Fraction(x) / p_ns) for x in sub_rtts)
        exceed_cal = (
            sum(1 for x in sub_rtts if Fraction(x) > r_cal) / len(sub_rtts)
            if r_cal is not None else None
        )
        by_mode = {m: [round_rtt(x, p_ns, m, k) for x in sub_rtts] for m in ("floor", "half_up", "ceil")}
        base = by_mode["half_up"]
        entry = {
            "source": source,
            "condition": r0["condition"],
            "suite": r0["suite"],
            "model": model,
            "policy": r0["policy"],
            "overlap_pct": ",".join(map(str, r0["requested_pct"])) if isinstance(r0["requested_pct"], list) else str(r0["requested_pct"]),
            "K": k,
            "L": l,
            "period_label": label,
            "C_ms": round(float(p_ns) / 1e6, 4),
            "subsequent_chunks": len(sub_rtts),
            "rtt_over_C_p05": round(quantile(ratios, 0.05), 3),
            "rtt_over_C_p50": round(quantile(ratios, 0.50), 3),
            "rtt_over_C_p95": round(quantile(ratios, 0.95), 3),
            "exceed_R_cal_pct": round(100.0 * exceed_cal, 2) if exceed_cal is not None else None,
        }
        for m in ("floor", "half_up", "ceil"):
            ds = by_mode[m]
            d_mean = mean(ds)
            changed = sum(1 for a, b in zip(ds, base) if a != b) / len(ds)
            entry[f"{m}_D_mean"] = round(d_mean, 3)
            entry[f"{m}_D_dist"] = dict(sorted(Counter(ds).items()))
            entry[f"{m}_changed_vs_half_up_pct"] = round(100.0 * changed, 2)
            entry[f"{m}_Q_steady_approx"] = round(k / (k - d_mean), 4)
        out.append(entry)
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", type=Path, help="report.json, report dir, or *-report.tar.gz")
    ap.add_argument("--policy", default="rtt_drop_fifo", help="Filter policy name (default: rtt_drop_fifo; use 'all' for all async)")
    ap.add_argument("--simulate-4090", action="store_true", help="Also replay against exact paper RTX 4090 Eq.(5) periods")
    ap.add_argument("--json", dest="json_out", type=Path, help="Write detailed JSON output")
    args = ap.parse_args(argv)

    results = []
    for path in args.inputs:
        src, doc = load_report(path)
        by_cid: dict[str, list[dict]] = defaultdict(list)
        for t in doc["trials"]:
            if int(t.get("L", 0)) == 0:
                continue
            if args.policy != "all" and t.get("policy") != args.policy:
                continue
            by_cid[t["condition"]].append(t)
        for cid, rows in sorted(by_cid.items(), key=lambda kv: (
            kv[1][0]["suite"], kv[1][0]["model"], kv[1][0]["L"], kv[0]
        )):
            results.extend(analyze_group(src, rows, args.simulate_4090))

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for r in results:
        print(
            f"[{r['suite']} | {r['model']:11s} | p={r['overlap_pct']:>2s}% L={r['L']} | {r['period_label']:18s} C={r['C_ms']:7.3f}ms] "
            f"n_chunks={r['subsequent_chunks']:4d} RTT/C(p05/p50/p95)={r['rtt_over_C_p05']:.2f}/{r['rtt_over_C_p50']:.2f}/{r['rtt_over_C_p95']:.2f} "
            f"exceed_Rcal={r['exceed_R_cal_pct']}%"
        )
        for m in ("floor", "half_up", "ceil"):
            print(
                f"    {m:7s}: D_mean={r[f'{m}_D_mean']:.3f} Q_steady~={r[f'{m}_Q_steady_approx']:.4f} "
                f"chg_vs_half={r[f'{m}_changed_vs_half_up_pct']:6.2f}% dist={r[f'{m}_D_dist']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
