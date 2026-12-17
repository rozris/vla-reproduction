"""Deterministic metric extraction from local experiment outputs and logs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(str(val).strip())
    except ValueError:
        return None


def _to_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in {"1", "true", "yes", "pass", "passed", "success"}:
        return True
    if s in {"0", "false", "no", "fail", "failed"}:
        return False
    return None


def _read_csv_rows(path: Path, max_rows: int = 2000) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= max_rows:
                break
            rows.append(dict(row))
    return rows


def summarize_episodes_csv(path: Path) -> dict[str, Any]:
    rows = _read_csv_rows(path)
    if not rows:
        return {"file": str(path.name), "episodes": 0}

    success_flags: list[bool] = []
    numeric_cols: dict[str, list[float]] = {}
    candidate_numeric = (
        "virtual_time_s",
        "wall_time_s",
        "elapsed_s",
        "success_time_s",
        "stall_rate",
        "mean_staleness_ms",
        "p50_rtt_ms",
        "p95_rtt_ms",
        "p99_rtt_ms",
        "steps",
        "env_steps",
    )

    for row in rows:
        for key in ("success", "is_success", "passed"):
            if key in row:
                b = _to_bool(row[key])
                if b is not None:
                    success_flags.append(b)
                break
        for col in candidate_numeric:
            if col in row:
                num = _to_float(row[col])
                if num is not None:
                    numeric_cols.setdefault(col, []).append(num)

    summary: dict[str, Any] = {
        "file": path.name,
        "episodes": len(rows),
    }
    if success_flags:
        ok = sum(1 for x in success_flags if x)
        summary["success_count"] = ok
        summary["success_rate"] = round(ok / len(success_flags), 4)
    for col, vals in numeric_cols.items():
        if vals:
            summary[f"mean_{col}"] = round(sum(vals) / len(vals), 4)
            summary[f"max_{col}"] = round(max(vals), 4)
    return summary


def collect_metrics(output_dir: Path) -> dict[str, Any]:
    """Deterministically collect JSON/CSV summaries produced by an experiment run."""
    collected: dict[str, Any] = {
        "output_dir": str(output_dir),
        "files_found": [],
        "json_summaries": {},
        "csv_tables": {},
        "episodes_aggregates": [],
    }
    if not output_dir.exists():
        return collected

    all_files = sorted(p for p in output_dir.rglob("*") if p.is_file())
    collected["files_found"] = [str(p.relative_to(output_dir)) for p in all_files[:100]]

    for p in all_files:
        rel = str(p.relative_to(output_dir))
        name = p.name.lower()
        if name.endswith(".json") and (
            "summary" in name
            or "metrics" in name
            or "manifest" in name
            or "review" in name
            or name == "configuration.json"
        ):
            try:
                data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                collected["json_summaries"][rel] = data
            except Exception as exc:
                collected["json_summaries"][rel] = {"parse_error": str(exc)}
        elif name == "episodes.csv":
            try:
                agg = summarize_episodes_csv(p)
                agg["relative_path"] = rel
                collected["episodes_aggregates"].append(agg)
            except Exception as exc:
                collected["episodes_aggregates"].append({"relative_path": rel, "parse_error": str(exc)})
        elif name.endswith(".csv") and (
            "summary" in name or "comparison" in name or "progress" in name
        ):
            try:
                rows = _read_csv_rows(p, max_rows=50)
                collected["csv_tables"][rel] = rows
            except Exception as exc:
                collected["csv_tables"][rel] = [{"parse_error": str(exc)}]

    return collected


def read_log_tail(log_path: Path, max_lines: int = 80) -> str:
    if not log_path.exists():
        return ""
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])
