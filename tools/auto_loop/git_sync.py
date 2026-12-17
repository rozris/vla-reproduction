"""Safe GitHub fetch & clean worktree preparation for local experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

from tools.auto_loop.config import GitConfig


@dataclass(frozen=True)
class CommitInfo:
    sha: str
    short_sha: str
    branch: str
    subject: str
    author: str
    committed_at: str
    diff_stat: str
    changed_files: list[str]
    checkout_path: Path
    created_worktree: bool


def _git(repo_root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        check=check,
    )


def ensure_clean_worktree(repo_root: Path) -> None:
    res = _git(repo_root, "status", "--porcelain")
    if res.stdout.strip():
        raise RuntimeError(
            "Working tree has uncommitted changes; refusing ff_only pull to protect local edits.\n"
            f"{res.stdout.strip()}"
        )


def _read_commit_metadata(repo_root: Path, ref: str) -> tuple[str, str, str, str, str, str, list[str]]:
    fmt = _git(repo_root, "show", "-s", "--format=%H%n%h%n%s%n%an%n%cI", ref).stdout.splitlines()
    sha, short_sha, subject, author, committed_at = (fmt + [""] * 5)[:5]
    stat = _git(repo_root, "show", "--stat", "--format=", ref).stdout.strip()
    files_raw = _git(repo_root, "diff-tree", "--no-commit-id", "--name-only", "-r", ref).stdout
    changed_files = [line.strip() for line in files_raw.splitlines() if line.strip()]
    return sha, short_sha, subject, author, committed_at, stat, changed_files


def _link_local_assets(repo_root: Path, worktree_path: Path, rel_paths: list[str]) -> None:
    for rel in rel_paths:
        src = (repo_root / rel).resolve()
        dst = worktree_path / rel
        if not src.exists():
            continue
        if dst.exists() or dst.is_symlink():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src)


def sync_and_prepare(
    repo_root: Path,
    state_dir: Path,
    cfg: GitConfig,
    explicit_ref: str | None = None,
    dry_run: bool = False,
) -> CommitInfo:
    """Fetch latest commit from remote and prepare an isolated checkout if requested."""
    if cfg.fetch and cfg.checkout_mode != "current" and not dry_run:
        _git(repo_root, "fetch", cfg.remote, cfg.branch)

    if explicit_ref:
        target_ref = explicit_ref
    elif cfg.checkout_mode == "current":
        target_ref = "HEAD"
    else:
        target_ref = f"{cfg.remote}/{cfg.branch}"

    sha, short_sha, subject, author, committed_at, diff_stat, changed_files = _read_commit_metadata(
        repo_root, target_ref
    )

    if cfg.checkout_mode == "current":
        return CommitInfo(
            sha=sha,
            short_sha=short_sha,
            branch=cfg.branch,
            subject=subject,
            author=author,
            committed_at=committed_at,
            diff_stat=diff_stat,
            changed_files=changed_files,
            checkout_path=repo_root,
            created_worktree=False,
        )

    if cfg.checkout_mode == "ff_only":
        if not dry_run:
            ensure_clean_worktree(repo_root)
            _git(repo_root, "checkout", cfg.branch)
            _git(repo_root, "merge", "--ff-only", target_ref)
        return CommitInfo(
            sha=sha,
            short_sha=short_sha,
            branch=cfg.branch,
            subject=subject,
            author=author,
            committed_at=committed_at,
            diff_stat=diff_stat,
            changed_files=changed_files,
            checkout_path=repo_root,
            created_worktree=False,
        )

    # Default: isolated detached worktree under state_dir/worktrees/<short_sha>
    wt_root = state_dir / "worktrees"
    wt_path = wt_root / short_sha
    created = False
    if not dry_run:
        wt_root.mkdir(parents=True, exist_ok=True)
        if not wt_path.exists():
            _git(repo_root, "worktree", "add", "--detach", str(wt_path), sha)
            created = True
        else:
            wt_sha = _git(wt_path, "rev-parse", "HEAD").stdout.strip()
            if wt_sha != sha:
                raise RuntimeError(
                    f"Existing worktree {wt_path} points to {wt_sha}, expected {sha}"
                )
        _link_local_assets(repo_root, wt_path, cfg.symlink_paths)

    return CommitInfo(
        sha=sha,
        short_sha=short_sha,
        branch=cfg.branch,
        subject=subject,
        author=author,
        committed_at=committed_at,
        diff_stat=diff_stat,
        changed_files=changed_files,
        checkout_path=wt_path,
        created_worktree=created,
    )


def remove_worktree(repo_root: Path, worktree_path: Path) -> None:
    if not worktree_path.exists():
        return
    _git(repo_root, "worktree", "remove", "--force", str(worktree_path), check=False)
