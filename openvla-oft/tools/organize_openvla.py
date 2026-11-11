#!/usr/bin/env python3
"""Conservative, reversible housekeeping for the user's OpenVLA-OFT repo.

NO production code, active experiment outputs, configs, or import paths are changed.
Only archival results and historical docs are relocated AFTER active runs have ended.

Commands:
    python tools/organize_openvla.py preview
    python tools/organize_openvla.py apply --confirm-idle
    python tools/organize_openvla.py undo --manifest .repo_maintenance/manifests/<filename>.json --confirm-idle

Run from repository root. Requires Python 3.8+, standard library only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys

# Each pair is relative to the repository root. Paths are intentionally limited.
MOVES = (
    ("README_STAGE7_OVERLAP_EVAL_JA.md", "docs/reproduction/stage7/README_OVERLAP_EVAL_JA.md"),
    ("STAGE7_1_FAIR_SWEEP_JA.md", "docs/reproduction/stage7/STAGE7_1_FAIR_SWEEP_JA.md"),
    ("STAGE7_HORIZON_FIX_JA.md", "docs/reproduction/stage7/STAGE7_HORIZON_FIX_JA.md"),
    ("STAGE5_REPRODUCTION_20261109.md", "docs/reproduction/stage5/STAGE5_REPRODUCTION_20261109.md"),
    ("STAGE5_PATCH_MANIFEST.json", "docs/reproduction/stage5/STAGE5_PATCH_MANIFEST.json"),
    ("REPRODUCTION_AUDIT_20261028.md", "docs/reproduction/audits/REPRODUCTION_AUDIT_20261028.md"),
    ("REDNE", "docs/reproduction/legacy_notes"),
    ("beyond_eval/results/~1109", "beyond_eval/results/archive/pre_stage7"),
    ("beyond_eval/results/stage7_sync_calib_pilot", "beyond_eval/results/archive/development/stage7_sync_calib_pilot"),
    ("beyond_eval/results/stage7_sync_calib_horizonfixed", "beyond_eval/results/archive/development/stage7_sync_calib_horizonfixed"),
    ("beyond_eval/results/stage7_sync_50ms_comparison", "beyond_eval/results/archive/development/stage7_sync_50ms_comparison"),
)

# By design, none of these paths may be moved or overwritten.
PROTECTED = (
    "beyond_eval/results/stage7_overlap_study",
    "beyond_eval/sim_settings.py",
    "beyond_eval/virtual_controller.py",
    "beyond_eval/run_benchmark.py",
    "beyond_eval/tests",
    "overlap_sweep.py",
    "run_stage7_overlap_study.sh",
    "summarize_stage7_overlap.py",
    ".git",
    "rollouts",
)

DOC_INDEX = """# OpenVLA-OFT / Beyond LLM 再現プロジェクト

ここは研究記録の案内です。**実験実行時にはリポジトリ直下からコマンドを実行してください。**

## 現在の研究実装（移動していません）

- `../beyond_eval/sim_settings.py`: 時間制御・センサー遅延などの共通設定
- `../beyond_eval/run_benchmark.py`: Sync/Async評価実行
- `../beyond_eval/virtual_controller.py`: 仮想時間の閉ループ実行
- `../overlap_sweep.py`: Overlap一括評価
- `../run_stage7_overlap_study.sh`: 校正・Pilot・本評価の入口
- `../summarize_stage7_overlap.py`: 結果の統計集計
- `../beyond_eval/tests/`: 回帰テスト

## 現在実行する結果（移動していません）

- `../beyond_eval/results/stage7_overlap_study/`
  - `sync_50ms_calibration/`
  - `pilot_eq5/`、`pilot_fixed50/`
  - `full_eq5/`、`full_fixed50/`

## 研究資料

- [Stage 7 Overlap評価手順](reproduction/stage7/README_OVERLAP_EVAL_JA.md)
- [Stage 7.1 時間上限・公平性の修正](reproduction/stage7/STAGE7_1_FAIR_SWEEP_JA.md)
- [Stage 7 環境上限の修正](reproduction/stage7/STAGE7_HORIZON_FIX_JA.md)
- [Stage 5観測最適化](reproduction/stage5/STAGE5_REPRODUCTION_20261109.md)
- [10月28日の再現監査](reproduction/audits/REPRODUCTION_AUDIT_20261028.md)
- [その他の過去メモ](reproduction/legacy_notes/README.md)

## 過去の実験結果

- `../beyond_eval/results/archive/pre_stage7/`: 11月9日以前にまとめた旧Sweep、旧Pilot、診断結果
- `../beyond_eval/results/archive/development/`: Stage 7開発・比較試行

旧パスを直接入力する解析スクリプトは、移動後のパスに更新してください。
元へ戻したい場合は、ルートにある `organize_openvla.py undo` を使用できます。
"""

REPRO_NOTES = """# 整理時の注意

**実験実行中は `apply` を行わないこと。**

この整理は、Stage 7本評価を実行するコードや`stage7_overlap_study`の出力先を変更しません。
変更対象は、旧実験アーカイブとルートに散在する過去のMarkdown/JSON資料のみです。

- 削除する実験結果やモデルファイルはありません。
- 旧パスを直接参照する個人用分析スクリプトは、アーカイブ後にパスの変更が必要な場合があります。
- `.git`、`LIBERO.md`、`ALOHA.md`、`SETUP.md`、`test_oft*.py` は維持します。
- `__pycache__`は自動生成ファイルですが、ここでは削除しません。
- すべての移動をマニフェストに記録し、変更がなければ逆操作で復元できます。
"""


ROOT_README = """# Beyond LLM再現: OpenVLA-OFT / LIBERO / MuJoCo

このリポジトリはOpenVLA-OFTの実装に、Beyond LLMの閉ループ評価用`beyond_eval/`を追加した研究用プロジェクトです。

- [研究資料と実験結果の案内](docs/README.md)
- [Overlap評価手順](docs/reproduction/stage7/README_OVERLAP_EVAL_JA.md)
- [OpenVLA-OFT元README（保存版）](docs/reproduction/legacy_notes/README.md)
- 公式に由来する環境説明: [SETUP.md](SETUP.md)、[LIBERO.md](LIBERO.md)、[ALOHA.md](ALOHA.md)

## 実験コマンド（ルートで実行）

```bash
source ~/vla-reproduction/.venv-oft/bin/activate
export HF_HOME=$HOME/vla-reproduction/hf-cache
export MUJOCO_GL=osmesa

bash run_stage7_overlap_study.sh test
bash run_stage7_overlap_study.sh audit
```

本評価の実行結果は`beyond_eval/results/stage7_overlap_study/`です。このフォルダの配置は変更していません。
過去実験は`beyond_eval/results/archive/`にまとめています。

**仮想時間と実際の計算時間は別の指標です。** 研究の再現性判定は単体テストとCSV時刻監査で行い、元論文との完全一致を仮定しません。
"""

def root_path() -> Path:
    root = Path.cwd().resolve()
    required = ("beyond_eval/run_benchmark.py", "beyond_eval/virtual_controller.py", "overlap_sweep.py", "run_stage7_overlap_study.sh")
    missing = [str(x) for x in required if not (root / x).is_file()]
    if missing:
        raise RuntimeError("OpenVLA-OFTのルートで実行してください。見つからないもの: " + ", ".join(missing))
    return root


def all_regular_files(path: Path):
    if path.is_symlink():
        raise RuntimeError(f"Symlink detected; refusing to move: {path}")
    if path.is_file():
        yield path
        return
    for p in sorted(path.rglob("*")):
        if p.is_symlink():
            raise RuntimeError(f"Symlink detected; refusing to move: {p}")
        if p.is_file():
            yield p


def fingerprint(path: Path) -> dict:
    sha = hashlib.sha256()
    total = count = 0
    for f in all_regular_files(path):
        rel = f.relative_to(path).as_posix() if path.is_dir() else "<single-file>"
        sha.update(rel.encode("utf-8")); sha.update(b"\x00")
        with f.open("rb") as stream:
            while True:
                chunk = stream.read(1024 * 1024)
                if not chunk: break
                sha.update(chunk)
                total += len(chunk)
        count += 1
    return {"sha256": sha.hexdigest(), "files": count, "bytes": total}


def active_processes() -> list[str]:
    """Best-effort detection for Linux/WSL active benchmark processes."""
    root = Path("/proc")
    if not root.is_dir():
        # On non-Linux hosts, do not pretend process checks succeeded.
        raise RuntimeError("プロセス確認は Linux/WSL を前提にしています。WSLから実行してください。")
    indicators = ("beyond_eval.run_benchmark", "overlap_sweep.py", "run_stage7_overlap_study.sh")
    hits = []
    for d in root.iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            parts = (d / "cmdline").read_bytes().split(b"\x00")
            args = [x.decode("utf-8", errors="replace") for x in parts if x]
        except (OSError, PermissionError):
            continue
        if not args:
            continue
        # Ignore shell command strings containing literal code; match actual invocation args.
        if any(("beyond_eval.run_benchmark" == a) or (a.endswith("/overlap_sweep.py") or a == "overlap_sweep.py") or (a.endswith("/run_stage7_overlap_study.sh") or a == "run_stage7_overlap_study.sh") for a in args[1:]):
            hits.append(f"pid={d.name}: {' '.join(args)[:220]}")
    return hits


def select_moves(root: Path):
    pending, missing = [], []
    for src, dst in MOVES:
        sp, dp = root / src, root / dst
        if not sp.exists() and not sp.is_symlink():
            missing.append(src)
            continue
        if sp.is_symlink() or dp.is_symlink():
            raise RuntimeError(f"Symlink present: {sp} or {dp}")
        if dp.exists():
            raise RuntimeError(f"移動先に既存ファイルがあります。中止: {dp}")
        pending.append((src, dst))
    return pending, missing


def preview(root: Path):
    pairs, missing = select_moves(root)
    print("=== 安全な整理計画（previewのみ。ファイルは移動しません） ===")
    print("保持: 実行コード / .git / beyond_eval/tests / beyond_eval/results/stage7_overlap_study")
    size = files = 0
    for src, dst in pairs:
        stats = fingerprint(root / src)
        size += stats["bytes"]; files += stats["files"]
        print(f"MOVE {src}  ->  {dst} [{stats['files']} files, {stats['bytes']/1048576:.2f} MiB]")
    for src in missing:
        print(f"SKIP (not present): {src}")
    print(f"Total: {len(pairs)} moves, {files} files, {size/1048576:.2f} MiB")
    print("本適用は実験終了後: python tools/organize_openvla.py apply --confirm-idle")


def require_idle():
    running = active_processes()
    if running:
        raise RuntimeError("実験プロセスの稼働を検出したため整理を拒否しました:\n" + "\n".join(running))


def apply(root: Path):
    require_idle()
    pending, missing = select_moves(root)
    if not pending:
        print("移動対象がありません。既に整理済みの可能性があります。")
        return
    index_path = root / "docs/README.md"
    notes_path = root / "docs/REORGANIZATION_NOTES_JA.md"
    main_readme_path = root / "README.md"
    for x in (index_path, notes_path, main_readme_path):
        if x.exists():
            raise RuntimeError(f"既存のファイルを上書きしません: {x}")
    print(f"Applying {len(pending)} planned moves. Active experiment outputs remain untouched.")
    entries = [(src, dst, fingerprint(root / src)) for src, dst in pending]
    moved = []
    created = []
    manifest_dir = root / ".repo_maintenance/manifests"
    tag = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{os.getpid()}"
    manifest_path = manifest_dir / f"organize_{tag}.json"
    try:
        for src, dst, stats in entries:
            sp, dp = root / src, root / dst
            dp.parent.mkdir(parents=True, exist_ok=True)
            sp.rename(dp)  # same-filesystem, contents remain unchanged
            moved.append((src, dst))
            if fingerprint(dp) != stats:
                raise RuntimeError(f"移動後のデータ検証に失敗: {dst}")
        for path, content in ((index_path, DOC_INDEX), (notes_path, REPRO_NOTES), (main_readme_path, ROOT_README)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            created.append((path.relative_to(root).as_posix(), fingerprint(path)))
        record = {
            "schema": 1,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "root": str(root),
            "protected_paths": list(PROTECTED),
            "moves": [{"source": a, "destination": b, "fingerprint": st} for a, b, st in entries],
            "created_files": [{"path": s, "fingerprint": fp} for s, fp in created],
            "skipped_missing": missing,
        }
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        for s, fp in reversed(created):
            path = root / s
            if path.exists() and fingerprint(path) == fp:
                path.unlink()
        for src, dst in reversed(moved):
            dp, sp = root / dst, root / src
            if dp.exists() and not sp.exists():
                sp.parent.mkdir(parents=True, exist_ok=True)
                dp.rename(sp)
        raise
    print(f"DONE: {len(moved)} paths moved, all fingerprints match.")
    print(f"MANIFEST: {manifest_path.relative_to(root)}")
    print("INDEX: README.md and docs/README.md")
    print("To undo: python tools/organize_openvla.py undo --confirm-idle --manifest " + str(manifest_path.relative_to(root)))


def undo(root: Path, manifest_name: str):
    require_idle()
    manifest = (root / manifest_name).resolve()
    allowed = (root / ".repo_maintenance/manifests").resolve()
    if manifest.parent != allowed:
        raise RuntimeError("undoマニフェストは .repo_maintenance/manifests/ 直下のみ指定できます")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("schema") != 1 or Path(data.get("root", "")).resolve() != root:
        raise RuntimeError("このリポジトリ用のマニフェストではありません")
    entries = data["moves"]
    for item in entries:
        src, dst = root / item["source"], root / item["destination"]
        if src.exists() or src.is_symlink():
            raise RuntimeError(f"復元先が既に存在: {src}")
        if not dst.exists() or fingerprint(dst) != item["fingerprint"]:
            raise RuntimeError(f"移動後に変更されたファイルあり。自動復元を中止: {dst}")
    for item in data["created_files"]:
        p = root / item["path"]
        if not p.exists() or fingerprint(p) != item["fingerprint"]:
            raise RuntimeError(f"整理後に文書が変更されています。自動復元を中止: {p}")
    for item in reversed(entries):
        src, dst = root / item["source"], root / item["destination"]
        src.parent.mkdir(parents=True, exist_ok=True)
        dst.rename(src)
    for item in data["created_files"]:
        (root / item["path"]).unlink()
    print("UNDONE: all moved paths restored to their original locations. Manifest retained:", manifest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("preview", "apply", "undo"))
    ap.add_argument("--confirm-idle", action="store_true", help="I confirm all benchmark processes have finished")
    ap.add_argument("--manifest", default=None, help="For undo: path to manifest relative to repo root")
    args = ap.parse_args()
    try:
        root = root_path()
        if args.action == "preview": preview(root)
        elif args.action == "apply":
            if not args.confirm_idle:
                raise RuntimeError("実験終了後に --confirm-idle を付けてください。")
            apply(root)
        else:
            if not args.confirm_idle or not args.manifest:
                raise RuntimeError("undoには --confirm-idle と --manifest が必要です。")
            undo(root, args.manifest)
    except (RuntimeError, OSError, ValueError) as exc:
        print("ERROR:", exc, file=sys.stderr)
        sys.exit(2)

if __name__ == "__main__":
    main()
