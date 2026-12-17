"""Local OpenAI-compatible LLM analyzer (Ollama / llama-server / vLLM)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Any
import urllib.error
import urllib.request

from tools.auto_loop.config import LLMConfig


SYSTEM_PROMPT = """あなたはVLA（Vision-Language-Action）閉ループ制御実験のローカル分析アシスタントです。
以下のルールを厳守して日本語で簡潔かつ正確に分析してください：
1. 与えられた決定論的メトリクス・JSON・CSV・ログ末尾・Git差分統計のみを根拠にする。存在しない数値や実験結果を絶対に推測・捏造しない。
2. 失敗・タイムアウト・テスト不合格の場合は、ログ末尾から直接読み取れる原因と最初に確認すべき点を箇条書きにする。
3. 過去の実行台帳（recent_history）がある場合は、直近の成功回と比較して改善・悪化・変化なしを明示する。
4. 出力は以下の4見出しのMarkdown構成にする：
   - ### 1. 要点（結論）
   - ### 2. 前回比較・変更点との関連
   - ### 3. 異常・注意点
   - ### 4. 明日の DIRECTION.md への提案（最大3点）
"""


@dataclass(frozen=True)
class AnalysisResult:
    ok: bool
    model: str
    content: str
    error: str | None = None


def _compact_json(data: Any, max_chars: int = 12000) -> str:
    text = json.dumps(data, ensure_ascii=False, indent=2)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n... (truncated)"


def build_user_prompt(
    direction_text: str,
    run_record: dict[str, Any],
    recent_history: list[dict[str, Any]],
    log_tail: str,
) -> str:
    compact_history = [
        {
            "run_id": h.get("run_id"),
            "timestamp": h.get("timestamp"),
            "short_sha": h.get("git", {}).get("short_sha"),
            "subject": h.get("git", {}).get("subject"),
            "status": h.get("status"),
            "duration_sec": h.get("duration_sec"),
            "episodes_aggregates": h.get("metrics", {}).get("episodes_aggregates", []),
            "csv_tables": h.get("metrics", {}).get("csv_tables", {}),
        }
        for h in recent_history
    ]

    parts = [
        "## 人間からの現在の方針 (DIRECTION.md)",
        direction_text.strip() or "(DIRECTION.md 未設定)",
        "",
        "## 今回の実行結果 (決定論的サマリ)",
        _compact_json(run_record, max_chars=14000),
        "",
        "## 過去の実行履歴 (直近)",
        _compact_json(compact_history, max_chars=6000),
    ]
    if log_tail.strip():
        parts.extend(["", "## 実行ログ末尾", "```text", log_tail[-4000:], "```"])
    return "\n".join(parts)


def analyze_with_local_llm(
    cfg: LLMConfig,
    direction_text: str,
    run_record: dict[str, Any],
    recent_history: list[dict[str, Any]],
    log_tail: str,
) -> AnalysisResult:
    if not cfg.enabled:
        return AnalysisResult(
            ok=False,
            model=cfg.model,
            content="*(ローカルLLM分析は無効化されています)*",
            error="llm.enabled is false",
        )

    url = f"{cfg.api_base.rstrip('/')}/chat/completions"
    api_key = os.environ.get(cfg.api_key_env, "ollama")
    user_prompt = build_user_prompt(direction_text, run_record, recent_history, log_tail)

    payload: dict[str, Any] = {
        "model": cfg.model,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=cfg.timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw)
        choices = parsed.get("choices") or []
        if not choices:
            raise ValueError(f"Empty choices in LLM response: {raw[:400]}")
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "").strip()
        if not content:
            raise ValueError("LLM returned empty content")
        return AnalysisResult(ok=True, model=cfg.model, content=content)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
        fallback = (
            "### 1. 要点（結論）\n"
            f"- ローカルLLM（`{cfg.model}` @ `{url}`）への接続・生成に失敗したため、決定論的メトリクスのみ記録しました。\n"
            f"- エラー詳細: `{exc}`\n"
        )
        return AnalysisResult(ok=False, model=cfg.model, content=fallback, error=str(exc))
