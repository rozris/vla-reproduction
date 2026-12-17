"""Unit and end-to-end tests for tools.auto_loop (using real local git + mock Ollama HTTP)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from tools.auto_loop.collector import collect_metrics
from tools.auto_loop.config import load_config
from tools.auto_loop.runner import run_once


class _MockOllamaServer:
    """In-process mock for Ollama /api/ps, /api/generate (unload), and /v1/chat/completions."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []
        self.loaded = ["qwen2.5-coder:14b"]
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/api/ps":
                    outer.events.append(("GET /api/ps", {}))
                    body = json.dumps(
                        {"models": [{"name": m} for m in outer.loaded]}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                payload = json.loads(raw)
                outer.events.append((f"POST {self.path}", payload))

                if self.path == "/api/generate":
                    if payload.get("keep_alive") == 0:
                        m = payload.get("model")
                        if m in outer.loaded:
                            outer.loaded.remove(m)
                    body = json.dumps({"done": True}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path == "/v1/chat/completions":
                    m = payload.get("model", "mock")
                    if m not in outer.loaded:
                        outer.loaded.append(m)
                    reply = (
                        "### 1. 要点（結論）\n"
                        "- テスト実験は正常終了し、成功率は 0.75 でした。\n\n"
                        "### 2. 前回比較・変更点との関連\n"
                        "- 初回実行のためベースライン登録。\n\n"
                        "### 3. 異常・注意点\n"
                        "- 特になし。\n\n"
                        "### 4. 明日の DIRECTION.md への提案（最大3点）\n"
                        "1. タスク数を増やして再現確認する。\n"
                    )
                    body = json.dumps(
                        {"choices": [{"message": {"role": "assistant", "content": reply}}]}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                self.send_response(404)
                self.end_headers()

        self._httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> _MockOllamaServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args], cwd=str(cwd), text=True, capture_output=True, check=True
    )
    return res.stdout.strip()


def _create_git_fixture(tmp: Path) -> tuple[Path, Path]:
    """Create a bare origin repo and a working clone with a local experiment script."""
    origin = tmp / "origin.git"
    repo = tmp / "work"
    origin.mkdir()
    _git(origin, "init", "--bare")

    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "tester@example.com")
    _git(repo, "config", "user.name", "Tester")
    _git(repo, "checkout", "-b", "main")
    _git(repo, "remote", "add", "origin", str(origin))

    exp_script = repo / "run_mock_exp.py"
    exp_script.write_text(
        """
import csv, json, sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["task_id", "success", "virtual_time_s", "stall_rate"])
    w.writeheader()
    w.writerow({"task_id": 0, "success": True, "virtual_time_s": 12.5, "stall_rate": 0.05})
    w.writerow({"task_id": 1, "success": True, "virtual_time_s": 15.0, "stall_rate": 0.02})
    w.writerow({"task_id": 2, "success": True, "virtual_time_s": 14.5, "stall_rate": 0.03})
    w.writerow({"task_id": 3, "success": False, "virtual_time_s": 30.0, "stall_rate": 0.10})
(out / "summary.json").write_text(json.dumps({"ok": True, "tasks": 4}), encoding="utf-8")
print("mock experiment finished cleanly")
""".strip()
        + "\n",
        encoding="utf-8",
    )
    (repo / "README.md").write_text("fixture\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Add mock experiment fixture")
    _git(repo, "push", "-u", "origin", "main")
    return origin, repo


class AutoLoopTests(unittest.TestCase):
    def test_config_rejects_unknown_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            p.write_text(json.dumps({"unknown_key": 1, "experiment": {"command": ["echo"]}}))
            with self.assertRaises(ValueError):
                load_config(p)

    def test_collector_computes_deterministic_episode_stats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / "episodes.csv").write_text(
                "success,virtual_time_s\ntrue,10.0\nfalse,20.0\n", encoding="utf-8"
            )
            (out / "summary.json").write_text('{"score": 0.5}', encoding="utf-8")
            metrics = collect_metrics(out)
            self.assertEqual(len(metrics["episodes_aggregates"]), 1)
            agg = metrics["episodes_aggregates"][0]
            self.assertEqual(agg["episodes"], 2)
            self.assertEqual(agg["success_count"], 1)
            self.assertAlmostEqual(agg["success_rate"], 0.5)
            self.assertAlmostEqual(agg["mean_virtual_time_s"], 15.0)
            self.assertEqual(metrics["json_summaries"]["summary.json"]["score"], 0.5)

    def test_e2e_worktree_vram_unload_analysis_and_duplicate_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td, _MockOllamaServer() as llm:
            tmp = Path(td)
            _, repo = _create_git_fixture(tmp)
            # Create untracked local asset to verify symlink into detached worktree
            (repo / "LIBERO").mkdir()
            (repo / "LIBERO" / "marker.txt").write_text("ok", encoding="utf-8")

            direction = repo / ".auto-loop-state" / "DIRECTION.md"
            direction.parent.mkdir(parents=True, exist_ok=True)
            direction.write_text("# 方針\n成功率0.7以上を確認すること。\n", encoding="utf-8")

            cfg_path = tmp / "config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "state_dir": ".auto-loop-state",
                        "git": {
                            "remote": "origin",
                            "branch": "main",
                            "checkout_mode": "worktree",
                            "fetch": True,
                            "symlink_paths": ["LIBERO"],
                        },
                        "experiment": {
                            "name": "mock_local",
                            "workdir_rel": ".",
                            "preflight_commands": [
                                [
                                    "{python}",
                                    "-c",
                                    "import pathlib; assert pathlib.Path('LIBERO/marker.txt').exists()",
                                ]
                            ],
                            "command": ["{python}", "run_mock_exp.py", "{output_dir}"],
                            "require_gpu_idle_vram_mb": None,
                        },
                        "llm": {
                            "enabled": True,
                            "api_base": f"{llm.base_url}/v1",
                            "ollama_base": llm.base_url,
                            "model": "qwen2.5-coder:14b",
                            "unload_before_experiment": True,
                            "unload_after_report": True,
                        },
                        "report": {
                            "direction_file": ".auto-loop-state/DIRECTION.md",
                        },
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)

            # 1) Dry-run creates no worktree or ledger
            dry = run_once(repo, cfg, dry_run=True)
            self.assertEqual(dry["status"], "dry_run")
            self.assertFalse((repo / ".auto-loop-state" / "ledger.jsonl").exists())
            self.assertFalse((repo / ".auto-loop-state" / "worktrees").exists())

            # 2) Real run
            res = run_once(repo, cfg)
            self.assertEqual(res["status"], "success")
            self.assertTrue(res["llm_ok"])

            # Verify Ollama unload happened BEFORE chat/completions and AFTER chat/completions
            post_paths = [ev[0] for ev in llm.events if ev[0].startswith("POST ")]
            self.assertIn("POST /v1/chat/completions", post_paths)
            chat_idx = post_paths.index("POST /v1/chat/completions")
            self.assertIn("POST /api/generate", post_paths[:chat_idx])
            self.assertIn("POST /api/generate", post_paths[chat_idx + 1 :])
            self.assertEqual(llm.loaded, [])

            # Verify daily report & latest.md contain deterministic metrics and LLM output
            daily_md = Path(res["daily_report"]).read_text(encoding="utf-8")
            self.assertIn("SUCCESS", daily_md)
            self.assertIn("0.75", daily_md)
            self.assertIn("明日の DIRECTION.md への提案", daily_md)
            self.assertTrue((repo / ".auto-loop-state" / "reports" / "latest.md").exists())

            # Verify detached worktree was cleaned up
            worktrees_dir = repo / ".auto-loop-state" / "worktrees"
            self.assertEqual(list(worktrees_dir.iterdir()), [])

            # 3) Second run on same commit & plan skips automatically
            res2 = run_once(repo, cfg)
            self.assertEqual(res2["status"], "skipped_duplicate")

            # 4) --force overrides duplicate skip
            res3 = run_once(repo, cfg, force=True)
            self.assertEqual(res3["status"], "success")

    def test_preflight_failure_skips_experiment_and_llm_fallback_works(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _, repo = _create_git_fixture(tmp)
            marker = tmp / "should_not_exist.txt"

            cfg_path = tmp / "config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "state_dir": ".auto-loop-state",
                        "git": {
                            "remote": "origin",
                            "branch": "main",
                            "checkout_mode": "current",
                            "fetch": False,
                        },
                        "experiment": {
                            "name": "preflight_fail_case",
                            "workdir_rel": ".",
                            "preflight_commands": [
                                ["{python}", "-c", "import sys; print('boom'); sys.exit(2)"]
                            ],
                            "command": [
                                "{python}",
                                "-c",
                                f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')",
                            ],
                            "require_gpu_idle_vram_mb": None,
                        },
                        "llm": {
                            "enabled": True,
                            "api_base": "http://127.0.0.1:1/v1",
                            "ollama_base": "http://127.0.0.1:1",
                            "model": "qwen2.5-coder:14b",
                            "timeout_sec": 2,
                            "unload_before_experiment": False,
                            "unload_after_report": False,
                        },
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            res = run_once(repo, cfg)
            self.assertEqual(res["status"], "preflight_failed")
            self.assertFalse(res["llm_ok"])
            self.assertFalse(marker.exists())
            daily_md = Path(res["daily_report"]).read_text(encoding="utf-8")
            self.assertIn("PREFLIGHT_FAILED", daily_md)
            self.assertIn("boom", daily_md)


if __name__ == "__main__":
    unittest.main()
