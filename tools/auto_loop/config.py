"""Configuration schema and loader for tools.auto_loop."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GitConfig:
    remote: str = "origin"
    branch: str = "slim/experiment-cli-v2"
    checkout_mode: str = "worktree"  # "worktree" | "ff_only" | "current"
    fetch: bool = True
    symlink_paths: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "local_vla_smoke"
    workdir_rel: str = "openvla-oft"
    preflight_commands: list[list[str]] = field(default_factory=list)
    command: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    timeout_sec: int = 7200
    preflight_timeout_sec: int = 600
    output_dir_template: str = "{run_dir}/outputs"
    require_gpu_idle_vram_mb: int | None = 1500
    wait_vram_timeout_sec: int = 60


@dataclass(frozen=True)
class LLMConfig:
    enabled: bool = True
    api_base: str = "http://localhost:11434/v1"
    ollama_base: str = "http://localhost:11434"
    model: str = "qwen2.5-coder:14b"
    api_key_env: str = "AUTO_LOOP_LLM_API_KEY"
    temperature: float = 0.2
    max_tokens: int = 2048
    timeout_sec: int = 300
    unload_before_experiment: bool = True
    unload_after_report: bool = True
    keep_alive: str = "0"


@dataclass(frozen=True)
class ReportConfig:
    direction_file: str = ".auto-loop-state/DIRECTION.md"
    max_history_runs: int = 10
    log_tail_lines: int = 80
    webhook_url_env: str = "AUTO_LOOP_WEBHOOK_URL"


@dataclass(frozen=True)
class AutoLoopConfig:
    state_dir: str = ".auto-loop-state"
    git: GitConfig = field(default_factory=GitConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    report: ReportConfig = field(default_factory=ReportConfig)

    def plan_hash(self) -> str:
        payload = {
            "experiment": {
                "name": self.experiment.name,
                "workdir_rel": self.experiment.workdir_rel,
                "preflight_commands": self.experiment.preflight_commands,
                "command": self.experiment.command,
                "env": self.experiment.env,
            },
            "git": {
                "remote": self.git.remote,
                "branch": self.git.branch,
            },
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:12]


def _pick(data: dict[str, Any], cls: type) -> Any:
    allowed = set(cls.__dataclass_fields__.keys())
    unknown = set(data.keys()) - allowed
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path) -> AutoLoopConfig:
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a JSON object")

    allowed_top = {"state_dir", "git", "experiment", "llm", "report"}
    unknown_top = set(raw.keys()) - allowed_top
    if unknown_top:
        raise ValueError(f"Unknown top-level config keys: {sorted(unknown_top)}")

    git_cfg = _pick(raw.get("git", {}), GitConfig)
    exp_cfg = _pick(raw.get("experiment", {}), ExperimentConfig)
    llm_cfg = _pick(raw.get("llm", {}), LLMConfig)
    rep_cfg = _pick(raw.get("report", {}), ReportConfig)

    if git_cfg.checkout_mode not in {"worktree", "ff_only", "current"}:
        raise ValueError(f"Unsupported git.checkout_mode: {git_cfg.checkout_mode}")
    if not exp_cfg.command:
        raise ValueError("experiment.command must be a non-empty argument list")

    return AutoLoopConfig(
        state_dir=str(raw.get("state_dir", ".auto-loop-state")),
        git=git_cfg,
        experiment=exp_cfg,
        llm=llm_cfg,
        report=rep_cfg,
    )
