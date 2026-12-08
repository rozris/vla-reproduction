# LIBERO-Spatial 全10タスクの閉ループ実験（Stage 0）

このディレクトリで実行できるのは、CPUでの計画生成、FIFO・モデル境界の試験、過去走行の棚卸し、証跡と承認の検査です。研究室で次に行う作業は、下記の棚卸し結果を保存し、欠損と重複を確認することです。実モデルサーバーの切替・全GPU測定を起動する入口は未提供です。

## CPU準備

Gitが参照できる固定コミットを使う。Git bundleで受け取った場合は、最初の fetch の取得元にそのファイルの絶対パスを使う。SIMには既存のLIBERO用Python、LIBERO_CONFIG_PATHには当該環境で使っている設定ディレクトリを指定する。

```bash
set -eu
BASE="$HOME/vla-reproduction"
REPO="$BASE/vla-reproduction"
BR=experiments/spatial10-multimodel-batch-20261208
git -C "$REPO" fetch origin "refs/heads/$BR"
REV=$(git -C "$REPO" rev-parse FETCH_HEAD)
TREE="$BASE/spatial10-$REV"
git -C "$REPO" worktree add --detach "$TREE" "$REV"
cd "$TREE/experiments/spatial10-multimodel-batch"
SIM="$BASE/.venv-libero-h100/bin/python"
OUT=$(mktemp -d "$BASE/spatial10-stage0.XXXXXXXX")
export PYTHONPATH="$TREE/openvla-oft:$TREE/LIBERO"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
"$SIM" -m unittest discover -v
"$SIM" batch.py plan --phase design --output "$OUT/design.json"
"$SIM" batch.py plan --phase design --tail --output "$OUT/design-tail.json"
"$SIM" batch.py plan --phase smoke --output "$OUT/smoke.json"
"$SIM" batch.py review --output "$OUT/technical-blocked.json"
"$SIM" batch.py inventory --historical "$BASE/h100-runs" --output "$OUT/inventory.json"
"$SIM" -c 'from collections import Counter; import json,sys; print(Counter((x["source"],x["status"]) for x in json.load(open(sys.argv[1]))["rows"]))' "$OUT/inventory.json"
df -h "$OUT"
if command -v quota >/dev/null; then quota -s || true; fi
```

全タスク初期化とカメラ取得回帰はソフトウェアEGLが動作するCPU環境で実施する。EGLドライバがGPUを使う環境では実行を保留する。

```bash
export LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
"$SIM" init_spatial.py "$OUT/initial.jsonl" --repo "$TREE"
"$SIM" capture_regression.py "$OUT/capture.jsonl" --repo "$TREE"
```

## 過去走行の監査

inventory の candidate は未採用。旧走行用には各旧版のクリーンな完全worktreeを用意する。次の例は基本計画用。Tailを加える場合は実測版のSHAと対応する追加worktreeが必要。ファイルのハッシュ検査には過去ログの読み取り時間がかかる。

```bash
for sha in ded5a498b6af7ed53a8fa80c3b50b0389564db74 433270b7cd6d1f69588c878d9d845e0e5d523b1a 08292f86bac56eac83e951a447c53b8a78f78dca; do
  path="$BASE/spatial10-auditor-$sha"
  if [ ! -d "$path" ]; then git -C "$REPO" worktree add --detach "$path" "$sha"; fi
done
"$SIM" - "$BASE" "$OUT/trees.json" <<'PY'
import json, sys
base = sys.argv[1] + "/spatial10-auditor-"
old = base + "ded5a498b6af7ed53a8fa80c3b50b0389564db74"
with open(sys.argv[2], "x") as f:
    json.dump(dict(ref=old, remaining=old, h12=base+"433270b7cd6d1f69588c878d9d845e0e5d523b1a", future=base+"08292f86bac56eac83e951a447c53b8a78f78dca"), f)
PY
"$SIM" legacy_audit.py "$OUT/inventory.json" "$OUT/trees.json" "$OUT/old-audits" --python "$SIM"
```

監査が止まった場合は最初に表示されたエラーと対象markerを保存する。監査済みセルは再開時にハッシュと旧auditor版を再検査する。旧結果と比較用の新しい証跡が揃った段階で以下の二つを使える。引数は実データの絶対パス。

```bash
"$SIM" bridge.py "$SYNC_EP" "$ORACLE_EP" --sync-wire oft-h8
"$SIM" a1_bridge.py "$OLD_A1" "$NEW_A1" "$OLD_H12_TREE" "$OLD_PLAN" "$NEW_PLAN" "$OUT/a1-equivalence.json"
```

## モデル契約と未解決事項

|モデル|固定する実装・研究条件|Stage 1に必要な実証|
|---|---|---|
|π0.5|openpi 215abfb217dbac7d5f1273282331b9b1866c0479、pi05_libero、JAX、H10/K10、10 steps|GCSの全object generation・hash・容量、同一noiseによる10行一致、公式K5同期と研究K10を個別測定|
|GR00T N1.6|Isaac-GR00T ead52833afbbf4243f8cd5e7664f48a94de03b19、LIBERO_PANDA、H16/K16、4 steps|対応するfine-tune重みの配布元・不変revision・正規化・利用条件が未同定。型が合うだけではゲートを通せない|
|Cosmos-Policy|cosmos-policy 18a2accadf4e7a3531e56754102af5a24d2316da、H16/K16、5 steps、request seed 7|nvidia/Cosmos-Policy-LIBERO-Predict2-2B、stats、T5 embeddings、画像処理、並列future/value設定、実際のrevision・ファイル一覧|
|OpenVLA-OFT|旧Spatial BF16、K8、H8またはH12。旧RNG監査を使用|旧A1再監査＋同じ20観測のH8/H12再生、Task別初期値、動画OFF等価性、旧同期参照|

新3モデルは別venvで、依存lock、重み・stats・環境設定のファイルごとのhashとbyte数が必要。容量見積りでは重み、venv、要求単位のモデルtrace、最大220 Actionの物理・shadow証跡、オフライン処理を分ける。個人用残容量は管理者または個人割当から確認する。共用FSの空きだけでは最終planを承認できない。

## 計画・証跡・承認

- designの各行は条件・task/trial・期待される旧run・依存のprovisional IDを持つ。最終planはモデル契約、sampling、初期状態、物理条件を追加してcell IDを発行する。各セルに採用証跡と依存cell IDを保存する。
- reviewは人が確認した証跡を取り込む。ゲート記録はstatusと絶対パス→SHA256を持つ。モデル別に immutable_checkpoint、sampling、normalization、environment_lock の証跡（先頭3項目は各1件の正規manifestのファイルSHA）、100個の initial_states、採用する旧監査＋等価性記録、必要byte・個人空きbyte・予想秒が必要。未測定値にはPASSを付けない。
- 以下は将来のレビュー後に使用するCPU用コマンド。preflightは承認、技術レビュー、計画、依存、成果物を照合する。台帳には有効失敗も記録し、同セルの重複完了を拒否する。人の明示承認が得られたSHAを使うこと。

```bash
"$SIM" batch.py review --records "$REVIEW_RECORDS" --output "$OUT/review.json"
"$SIM" batch.py plan --phase study --review "$OUT/review.json" --output "$OUT/study.json"
sha256sum "$OUT/study.json"
# 計画変更時
# "$SIM" plan_diff.py "$PREVIOUS_PLAN" "$OUT/study.json" "$OUT/diff.json"
"$SIM" batch.py approve --review "$OUT/review.json" --plan "$OUT/study.json" --expected-plan-sha256 "$USER_APPROVED_SHA256" --output "$OUT/approval.json"
"$SIM" batch.py preflight --plan "$OUT/study.json" --review "$OUT/review.json" --approval "$OUT/approval.json"
# 再開時は同じpreflightに --ledger "$COMPLETION_JSONL" を追加
```

Phase 0では実測SR・電力・GPU時間の集計値は発行しない。将来の結果集計では task/trial、initial hash、valid success、valid failure、invalid、missing、duplicate、物理秒、仮想秒、wall秒、RTT、観測年齢を区別する。実測とCPU fixtureの範囲は VALIDATION_JA.md に記録した。
