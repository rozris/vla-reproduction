"""CLI orchestrator: GitHub fetch -> VRAM eviction -> local experiment -> local LLM daily report."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import datetime as dt
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

from tools.auto_loop.analyzer import AnalysisResult, analyze_with_local_llm
from tools.auto_loop.collector import collect_metrics, read_log_tail
from tools.auto_loop.config import AutoLoopConfig, load_config
from tools.auto_loop.git_sync import CommitInfo, remove_worktree, sync_and_prepare
from tools.auto_loop.report import (
    append_ledger,
    has_successful_run,
    load_ledger,
    send_webhook_if_configured,
    write_daily_report,
)
from tools.auto_loop.vram import (
    query_gpu_vram,
    unload_ollama_models,
    wait_for_vram_below,
)


def _format_cmd(args: list[str], vars_map: dict[str, str]) -> list[str]:
    return [a.format(**vars_map) for a in args]


def _run_subprocess(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    timeout_sec: int,
) -> tuple[int, bool, float]:
    """Run command in its own process group so timeouts cleanly kill child workers."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    timed_out = False
    with log_path.open("a", encoding="utf-8") as log_f:
        log_f.write(f"\n$ {' '.join(cmd)}\n")
        log_f.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            log_f.write(f"\n[auto_loop] TIMEOUT after {timeout_sec}s; terminating process group.\n")
            log_f.flush()
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
                proc.wait(timeout=5)
            rc = 124
    return rc, timed_out, round(time.monotonic() - t0, 2)


def run_once(
    repo_root: Path,
    cfg: AutoLoopConfig,
    *,
    dry_run: bool = False,
    force: bool = False,
    explicit_ref: str | None = None,
    skip_llm: bool = False,
    keep_worktree: bool = False,
) -> dict[str, Any]:
    state_dir = (repo_root / cfg.state_dir).resolve()
    ledger_path = state_dir / "ledger.jsonl"
    plan_hash = cfg.plan_hash()

    commit: CommitInfo = sync_and_prepare(
        repo_root, state_dir, cfg.git, explicit_ref=explicit_ref, dry_run=dry_run
    )

    if not force and not dry_run and has_successful_run(ledger_path, commit.sha, plan_hash):
        return {
            "status": "skipped_duplicate",
            "sha": commit.sha,
            "short_sha": commit.short_sha,
            "plan_hash": plan_hash,
        }

    now = dt.datetime.now().astimezone()
    run_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{commit.short_sha}_{cfg.experiment.name}"
    run_dir = state_dir / "runs" / run_id

    vars_map = {
        "repo_root": str(commit.checkout_path),
        "origin_repo_root": str(repo_root),
        "state_dir": str(state_dir),
        "run_dir": str(run_dir),
        "run_id": run_id,
        "sha": commit.sha,
        "short_sha": commit.short_sha,
        "python": sys.executable,
    }
    output_dir = Path(cfg.experiment.output_dir_template.format(**vars_map)).resolve()
    vars_map["output_dir"] = str(output_dir)

    workdir = (commit.checkout_path / cfg.experiment.workdir_rel).resolve()
    preflight_cmds = [_format_cmd(c, vars_map) for c in cfg.experiment.preflight_commands]
    exp_cmd = _format_cmd(cfg.experiment.command, vars_map)

    if dry_run:
        return {
            "status": "dry_run",
            "run_id": run_id,
            "plan_hash": plan_hash,
            "git": {
                "sha": commit.sha,
                "short_sha": commit.short_sha,
                "branch": commit.branch,
                "subject": commit.subject,
                "checkout_path": str(commit.checkout_path),
            },
            "workdir": str(workdir),
            "output_dir": str(output_dir),
            "preflight_commands": preflight_cmds,
            "command": exp_cmd,
        }

    state_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    log_path = run_dir / "run.log"
    run_env = os.environ.copy()
    for k, v in cfg.experiment.env.items():
        run_env[k] = v.format(**vars_map)

    unloaded_before: list[str] = []
    if cfg.llm.unload_before_experiment:
        unloaded_before = unload_ollama_models(cfg.llm.ollama_base, models=[cfg.llm.model])
        # Also evict any other loaded Ollama models to guarantee clean VRAM.
        extra = unload_ollama_models(cfg.llm.ollama_base)
        unloaded_before = list(dict.fromkeys([*unloaded_before, *extra]))

    vram_before = query_gpu_vram()
    if (
        cfg.experiment.require_gpu_idle_vram_mb is not None
        and vram_before.available
        and vram_before.memory_used_mb is not None
        and vram_before.memory_used_mb > cfg.experiment.require_gpu_idle_vram_mb
    ):
        vram_before = wait_for_vram_below(
            cfg.experiment.require_gpu_idle_vram_mb,
            timeout_sec=cfg.experiment.wait_vram_timeout_sec,
        )

    preflight_results: list[dict[str, Any]] = []
    status = "success"
    exp_rc: int | None = None
    exp_duration = 0.0

    try:
        for cmd in preflight_cmds:
            rc, timed_out, dur = _run_subprocess(
                cmd, workdir, run_env, log_path, cfg.experiment.preflight_timeout_sec
            )
            preflight_results.append(
                {"cmd": cmd, "returncode": rc, "timed_out": timed_out, "duration_sec": dur}
            )
            if rc != 0:
                status = "preflight_timeout" if timed_out else "preflight_failed"
                exp_rc = rc
                break

        if status == "success":
            rc, timed_out, dur = _run_subprocess(
                exp_cmd, workdir, run_env, log_path, cfg.experiment.timeout_sec
            )
            exp_rc = rc
            exp_duration = dur
            if timed_out:
                status = "timeout"
            elif rc != 0:
                status = "failed"
    finally:
        if commit.created_worktree and not keep_worktree:
            remove_worktree(repo_root, commit.checkout_path)

    vram_after = query_gpu_vram()
    metrics = collect_metrics(output_dir)
    log_tail = read_log_tail(log_path, max_lines=cfg.report.log_tail_lines)

    record: dict[str, Any] = {
        "run_id": run_id,
        "timestamp": now.isoformat(timespec="seconds"),
        "experiment_name": cfg.experiment.name,
        "plan_hash": plan_hash,
        "status": status,
        "returncode": exp_rc,
        "duration_sec": exp_duration,
        "workdir": str(workdir),
        "output_dir": str(output_dir),
        "log_path": str(log_path),
        "command": exp_cmd,
        "preflight_results": preflight_results,
        "vram": {
            "unloaded_before_experiment": unloaded_before,
            "before_experiment": asdict(vram_before),
            "after_experiment": asdict(vram_after),
        },
        "git": {
            "sha": commit.sha,
            "short_sha": commit.short_sha,
            "branch": commit.branch,
            "subject": commit.subject,
            "author": commit.author,
            "committed_at": commit.committed_at,
            "changed_files": commit.changed_files,
            "diff_stat": commit.diff_stat,
        },
        "metrics": metrics,
    }

    recent_history = load_ledger(ledger_path, limit=cfg.report.max_history_runs)
    direction_path = (repo_root / cfg.report.direction_file).resolve()
    direction_text = direction_path.read_text(encoding="utf-8") if direction_path.exists() else ""

    if skip_llm:
        analysis = AnalysisResult(
            ok=False,
            model=cfg.llm.model,
            content="*(CLI `--skip-llm` によりローカルLLM分析をスキップしました)*",
            error="skipped_by_cli",
        )
    else:
        analysis = analyze_with_local_llm(
            cfg.llm,
            direction_text=direction_text,
            run_record=record,
            recent_history=recent_history,
            log_tail=log_tail,
        )
        if cfg.llm.unload_after_report:
            unload_ollama_models(cfg.llm.ollama_base, models=[cfg.llm.model])

    record["llm_analysis"] = {
        "ok": analysis.ok,
        "model": analysis.model,
        "error": analysis.error,
    }

    append_ledger(ledger_path, record)
    daily_path, run_report_path = write_daily_report(
        state_dir, record, analysis, log_tail, now=now
    )
    webhook_sent = send_webhook_if_configured(cfg.report.webhook_url_env, record, daily_path)

    return {
        "status": status,
        "run_id": run_id,
        "sha": commit.sha,
        "daily_report": str(daily_path),
        "run_report": str(run_report_path),
        "ledger": str(ledger_path),
        "llm_ok": analysis.ok,
        "webhook_sent": webhook_sent,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="GitHub sync -> local GPU experiment -> local LLM analysis & daily report"
    )
    ap.add_argument("--config", required=True, help="Path to auto_loop JSON config")
    ap.add_argument("--repo-root", default=".", help="Git repository root (default: .)")
    ap.add_argument("--ref", default=None, help="Override target git ref/SHA instead of remote/branch")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved plan without running")
    ap.add_argument("--force", action="store_true", help="Run even if (sha, plan_hash) already succeeded")
    ap.add_argument("--skip-llm", action="store_true", help="Skip local LLM call (deterministic report only)")
    ap.add_argument("--keep-worktree", action="store_true", help="Keep detached worktree after run")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    result = run_once(
        Path(args.repo_root).resolve(),
        cfg,
        dry_run=args.dry_run,
        force=args.force,
        explicit_ref=args.ref,
        skip_llm=args.skip_llm,
        keep_worktree=args.keep_worktree,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") in {"success", "dry_run", "skipped_duplicate"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
