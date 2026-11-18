# evdevビルド修正と、途中失敗したH100用venvの再開

2026-11-18追記：研究室でsetup完了、既存worktree／tmuxが稼働中または終了確認待ちと報告されています。現在の作業で以下のbranch切替・applyを実行せず、[新review worktreeの手順](H100_SETUP_JA.md)を使ってください。以下は停止済み環境の回復手順です。

2026-11-16。対象は `e0e97ee` で `setup_h100.sh --apply` を実行し、evdev 1.9.3の `project.license` エラーになった環境。研究室H100には未接続で、実機検証は未実施。

## 原因と修正

evdev 1.9.3の配布sdistは `[build-system] requires=["setuptools>=77.0"]` と、SPDX文字列の `license="BSD-3-Clause"` を持つ。旧bootstrapは実行venvへsetuptools 70.0.0を導入し、`--no-build-isolation` によってその古いbackendでmetadataを生成していた。CPU上でも同じエラーを再現した。前回のCPU import確認では、このpipビルド経路を検証できていなかった。

今回の構成は次のとおり。

| 層 | 固定する内容 |
|---|---|
| インストーラ | pip 25.3。`--build-constraint` をサポートする版 |
| 一時的なPEP 517ビルド環境 | 別ファイル `deploy/h100/requirements/build-constraints.txt` でsetuptools 77.0.3／wheel 0.45.1／packaging 24.2を制約 |
| モデル／シミュレータ実行venv | 既存のruntime lockを維持。setuptools 70.0.0／wheel 0.43.0／evdev 1.9.3を変更しない |

build constraintsはビルド側が要求したツールの版を固定する。未要求のツールを追加導入するものではない。runtime lockをビルド環境へ `PIP_CONSTRAINT` で流用せず、`--no-build-isolation` も使用しない。新しいビルド要件が制約と衝突した場合は停止し、最新版へ自動fallbackしない。

## 1. 同じsource rootで専用ブランチへ更新する

新しいworktreeへ移すと、既存venvの管理stampの `source_root` と一致しなくなる。**再開時はstampに記録された元のディレクトリでGitを更新する**。モデルvenv・シミュレータvenv・管理stamp・既存結果を削除しない。

```bash
BASE="$HOME/vla-reproduction"
MODEL_VENV="$BASE/.venv-oft-h100"
SIM_VENV="$BASE/.venv-libero-h100"
STATE="$BASE/h100-state"

# package importやGPU初期化をせず、元のsource rootだけを読み出す。
REPO="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_root"])' \
  "$MODEL_VENV/.h100-managed.json")"
git -C "$REPO" status --short
git -C "$REPO" branch --show-current
git -C "$REPO" log -1 --oneline
```

`status --short` が空であることを確認する。変更がある場合はcheckoutを強行せず、変更を保存・整理する。研究室独自のcommitが追加されていれば差分も確認する。以下は初回の更新用で、同名local branchがあれば作成を繰り返さず既存branchを確認する。

```bash
git -C "$REPO" fetch origin codex/h100-isolated-builds
git -C "$REPO" switch --create h100-build-fix-20261116 origin/codex/h100-isolated-builds
git -C "$REPO" log -1 --oneline
```

元の `h100-experiment` や `codex/h100-openvla-port` のbranch refを上書きしない。mainへのマージも不要。

## 2. runtime lockと所有情報を確認する

**今回、両runtime lockのbytesを変更していない**。e0e97eeのstampはそのまま使える。

```bash
sha256sum "$REPO/deploy/h100/requirements/model.lock" \
  "$REPO/deploy/h100/requirements/simulator.lock"
```

期待値：

```text
model.lock      6c3046f3aeb5ec62c2b4e5d36cc72a13a643c96cd142f9f5790c9e8af2a7196c
simulator.lock  c5f4ee00f39ea41fa9693cfd87875113929899d2f9c0665f18493759d35a3775
```

ビルド設定のSHAはruntime所有stampと分離してplan・試行metadataへ記録する。build constraints変更だけを理由に既存venvを拒否しない。

もし **別のruntime SHA／role／source root** で拒否される場合は、このe0e97eeからの再開条件とは異なる。stampを削除・手編集して検査を回避しない。元のlock・checkout・stampを照合し、元と同一のsource root／runtime lockへ戻して再開する。意図的に別のruntime lockを導入する場合は、例えば `.venv-oft-h100-next`／`.venv-libero-h100-next` という新規venvへ構築し、旧venvを残して検証後に切り替える。未知のruntime間のin-place移行は自動承認しない。

## 3. Dry Run

```bash
bash "$REPO/tools/h100/setup_h100.sh" \
  --model-venv "$MODEL_VENV" \
  --simulator-venv "$SIM_VENV" \
  --state-root "$STATE" \
  --dry-run
```

これはファイル作成・pip install・モデルDL・GPU実行をしない。次を確認する。

- `apply: false`
- 途中失敗したモデルvenvは `action: resume_or_verify_managed`
- 未作成のシミュレータvenvは `create_new_venv`、作成済みの管理対象なら `resume_or_verify_managed`
- `build.isolation: true`、`build.pip_version: "25.3"` とconstraintsのパス・SHA
- `runtime_bootstrap_tools` はsetuptools 70.0.0／wheel 0.43.0
- `gpu_work: false`、`model_download: false`、`system_changes: false`

venvが単に作成済みで、管理stampがまだなくpip／setuptools／wheelだけなら `install_into_existing_empty_venv` になる。管理stampのない導入済み環境は従来どおり上書きしない。

## 4. 同じvenvへ安全に再適用

NFSの空き容量／quotaを確認してから実行する。前回と同じSTATEを使えば以前の試行logも残る。

```bash
bash "$REPO/tools/h100/setup_h100.sh" \
  --model-venv "$MODEL_VENV" \
  --simulator-venv "$SIM_VENV" \
  --state-root "$STATE" \
  --apply
```

途中失敗の管理stampを持つvenvは再作成せず、pipを25.3にしてruntime lockを再適用する。必要なsdistだけを制約付き分離環境でビルドし、`pip check` と全runtime version／VCS commit一致を確認した後で完了stampを保存する。すでに完了している同一runtimeのvenvは再ビルドせず検査のみ行う。

各試行の `$STATE/model-*/`／`simulator-*/` に以下を保存する。

- `build-profile.json`：pip pin、分離設定、constraintsのSHA、runtime lockのSHA、Python版
- `pip-install.log`：metadata生成・ビルドを含むpipのverboseログ。失敗時も保存
- `pip-install-report.json`：pipによる導入report（pip処理がそこまで完了した場合）
- `pip-freeze.txt`：導入・検証が完了した場合の実際のversion

システムPython・CUDA Toolkit・GPU driverには変更を加えない。このsetupはGPU計算やVLAモデルのロードを開始しない。

## 検証範囲と残る確認

詳細は [H100_BUILD_FIX_VALIDATION.json](H100_BUILD_FIX_VALIDATION.json)。両runtime lockのPython3.10.12向け依存解決、旧エラーの再現、実際のpip／PEP 517経路によるevdev・gym導入、モデル／シミュレータの役割ごとの途中再開と再実行、runtime setuptools 70維持をCPU環境で検証した。固定commitのTransformers／dlimpも、同じ制約下のmetadata生成を確認する。

研究室のUbuntu22.04／Python3.10.12での完全な両profile導入、H100上の重みロード・推論・閉ループ評価は **未検証**。今回のCPUビルド検証はPython3.10.22、依存解決のtargetは3.10.12。OSライブラリ、コンパイラ、wheel hashまでは固定していない。evdevのコンパイルに必要なgcc・Python headers・Linux input headersがなければ、勝手にOSパッケージを追加せず管理者へ確認する。
