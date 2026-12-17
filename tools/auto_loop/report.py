"""Append-only run ledger and Japanese Markdown daily report writer."""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any
import urllib.request

from tools.auto_loop.analyzer import AnalysisResult


def load_ledger(ledger_path: Path, limit: int = 20) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries[-limit:] if limit > 0 else entries


def append_ledger(ledger_path: Path, record: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def has_successful_run(ledger_path: Path, sha: str, plan_hash: str) -> bool:
    for entry in load_ledger(ledger_path, limit=0):
        if (
            entry.get("status") == "success"
            and entry.get("plan_hash") == plan_hash
            and entry.get("git", {}).get("sha") == sha
        ):
            return True
    return False


def _format_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "_(なし)_"
    cols: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in cols:
                cols.append(k)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = [
        "| " + " | ".join(str(r.get(c, "")).replace("\n", " ") for c in cols) + " |"
        for r in rows
    ]
    return "\n".join([header, sep, *body])


def render_run_section(
    record: dict[str, Any],
    analysis: AnalysisResult,
    log_tail: str,
) -> str:
    git_info = record.get("git", {})
    metrics = record.get("metrics", {})
    vram = record.get("vram", {})
    status = record.get("status", "unknown")
    badge = "✅ SUCCESS" if status == "success" else f"❌ {status.upper()}"

    lines: list[str] = [
        f"## Run `{record['run_id']}` — {badge}",
        "",
        f"- **日時**: {record.get('timestamp', '')}",
        f"- **実験名**: `{record.get('experiment_name', '')}` (`plan_hash={record.get('plan_hash', '')}`)",
        f"- **Git Commit**: `{git_info.get('short_sha', '')}` ({git_info.get('branch', '')}) — {git_info.get('subject', '')}",
        f"- **所要時間**: {record.get('duration_sec', 0):.1f} 秒 / 終了コード: `{record.get('returncode')}`",
        f"- **出力先**: `{record.get('output_dir', '')}`",
    ]
    if vram:
        before = vram.get("before_experiment", {})
        after = vram.get("after_experiment", {})
        if before.get("available"):
            lines.append(
                f"- **GPU VRAM**: {before.get('name')} — 実験前 `{before.get('memory_used_mb')}/{before.get('memory_total_mb')} MiB` → 実験後 `{after.get('memory_used_mb')}/{after.get('memory_total_mb')} MiB`"
            )
    if record.get("preflight_results"):
        pf_summary = ", ".join(
            f"cmd#{i+1}:rc={r['returncode']}" for i, r in enumerate(record["preflight_results"])
        )
        lines.append(f"- **Preflight**: {pf_summary}")

    if git_info.get("diff_stat"):
        lines.extend(["", "### Git 変更サマリ", "```text", git_info["diff_stat"], "```"])

    lines.extend(["", "### 決定論的メトリクス"])
    ep_aggs = metrics.get("episodes_aggregates") or []
    if ep_aggs:
        lines.append("#### episodes.csv 集計")
        lines.append(_format_table(ep_aggs))
        lines.append("")

    csv_tables = metrics.get("csv_tables") or {}
    for rel, rows in csv_tables.items():
        lines.append(f"#### `{rel}`")
        lines.append(_format_table(rows[:20]))
        lines.append("")

    json_summaries = metrics.get("json_summaries") or {}
    if json_summaries:
        lines.append("#### JSON サマリ")
        for rel, data in json_summaries.items():
            snippet = json.dumps(data, ensure_ascii=False, indent=2)
            if len(snippet) > 2500:
                snippet = snippet[:2500] + "\n... (truncated)"
            lines.extend([f"**`{rel}`**", "```json", snippet, "```", ""])

    if not ep_aggs and not csv_tables and not json_summaries:
        lines.append("_(定型メトリクスファイルは見つかりませんでした)_")
        lines.append("")

    lines.extend(
        [
            f"### ローカルLLM分析 (`{analysis.model}`)",
            "",
            analysis.content.strip(),
            "",
        ]
    )

    if status != "success" and log_tail.strip():
        lines.extend(["### エラー時ログ末尾", "```text", log_tail[-3000:], "```", ""])

    return "\n".join(lines)


def write_daily_report(
    state_dir: Path,
    record: dict[str, Any],
    analysis: AnalysisResult,
    log_tail: str,
    now: dt.datetime | None = None,
) -> tuple[Path, Path]:
    now = now or dt.datetime.now().astimezone()
    day_str = now.strftime("%Y-%m-%d")
    reports_dir = state_dir / "reports"
    runs_dir = reports_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    section = render_run_section(record, analysis, log_tail)

    # Save standalone per-run report
    run_report_path = runs_dir / f"{record['run_id']}.md"
    run_report_path.write_text(
        f"# 実験レポート ({record['run_id']})\n\n{section}\n",
        encoding="utf-8",
    )

    # Append or create daily report
    daily_path = reports_dir / f"{day_str}.md"
    if not daily_path.exists():
        header = (
            f"# VLA ローカル実験日報 ({day_str})\n\n"
            "> 毎日この日報を確認し、`DIRECTION.md` の方針を更新してください。\n\n"
            "---\n\n"
        )
        daily_path.write_text(header + section + "\n---\n\n", encoding="utf-8")
    else:
        with daily_path.open("a", encoding="utf-8") as f:
            f.write(section + "\n---\n\n")

    latest_path = reports_dir / "latest.md"
    latest_path.write_text(daily_path.read_text(encoding="utf-8"), encoding="utf-8")
    return daily_path, run_report_path


def send_webhook_if_configured(webhook_env: str, record: dict[str, Any], daily_path: Path) -> bool:
    url = os.environ.get(webhook_env, "").strip()
    if not url:
        return False
    git_info = record.get("git", {})
    text = (
        f"[VLA AutoLoop] {record.get('status', '').upper()} | "
        f"{record.get('experiment_name')} @ {git_info.get('short_sha')} "
        f"({record.get('duration_sec', 0):.1f}s) -> {daily_path.name}"
    )
    # Compatible with both Discord ("content") and Slack ("text")
    payload = {"content": text, "text": text}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15):
            return True
    except Exception:
        return False
