# OpenVLA-OFT Stage 1 — H100での旧資産照合と拡張Smoke

対象はSpatialの公開OFTを使うH8、同じ重みで生成範囲を拡張したH12、確定済み旧Actionのshadow rolloutによるOracleとgain_mismatch。Stage 1は技術レビュー用の測定である。

|監査箇所|今回の確認方法|
|---|---|
|旧A1とモデル|旧corpusの絶対パスを読み取り、Task 0・6各10以上の固有観測、4段階、観測と参照NPZのSHAを照合。元のJSONバイトをコピーし新しいA1でH8/H12を再推論。新旧の固定git版のgateを両方実行し、head重み、hidden、実効入力、量子化、unnorm key、attention・各dtype・runtime設定、全case NPZを比較する。|
|H8 FIFO|50 msのnative step（2 ms×25）。H=K=8、p=0/10/25/50でL=0/1/2/4。p10は実効12.5%、p50の通常のchunk先頭の観測年齢は200 ms。仮想RTTは0、実RTTは記録値。|
|H12|H=12、K=8。初回の初期状態・S0と先頭8 Actionの軌跡、S4の観測と全chunkを比較。Action 9はFIFO12で2回目chunkのindex 0、ALIGN12でindex 4。早期成功で未到達ならN/A。|
|観測と変換|OFTの公式prepare_observation、両カメラ、resize・center crop、proprio、L1 head、公式逆正規化とprocess_actionを継承。受信したcanonicalの全7列をrawと照合し、gripperは公式の符号変換を独立再計算。|
|Future|Oracleは旧auditorでliveとshadowの観測・状態・RNGを照合し、適用境界を同期H8のwire、軌跡、終端と比較。gain誤差は残す。旧gate_futureの動画検査はplanのvideoが真のときに実施。新規走行はvideo=false、MP4があれば失敗。|
|追加capture|Task 0・6のH8 FIFO50、H12 FIFO50、Oracle50の6組でencoderを起動せず各Action後に追加capture。omit側とのNPZ、実効signature、Action・状態、終端を比較。実RTTやhost時刻は一致条件から除外。|
|採用・登録|Stage 0のinventory、固定旧版のlegacy_audit、依存DAGを使う。register.pyの対象は新3モデルのFIFO。OFTのStudy登録・本測定runnerは後続作業。|

## コード取得とCPU検証

`REV` に納品時の40桁SHAを指定する。GPU0の旧ジョブが稼働中でも以下のCPU手順は実施できる。既存worktreeやvenvは読み取り用とする。

```bash
set -eu
BASE="$HOME/vla-reproduction"; REPO="$BASE/vla-reproduction"
SIM="$BASE/.venv-libero-h100/bin/python"; OFT="$BASE/.venv-oft-h100/bin/python"
: "${REV:?納品時の固定SHA}"
git -C "$REPO" fetch origin experiments/openvla-oft-stage1-20261210
git -C "$REPO" merge-base --is-ancestor "$REV" FETCH_HEAD
WT="$BASE/oft-stage1-$REV"; git -C "$REPO" worktree add --detach "$WT" "$REV"
cd "$WT/experiments/spatial10-stage1"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$WT/openvla-oft:$WT/LIBERO"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$SIM" -m unittest discover -s ../spatial10-multimodel-batch -v
"$SIM" -m unittest discover -v
D=$(mktemp -d "$BASE/h100-state/oft-stage1.XXXXXXXX")
B="$WT/experiments/spatial10-multimodel-batch"
"$SIM" "$B/batch.py" inventory --historical "$BASE/h100-runs" --output "$D/inventory.json"
```

旧候補と必要容量の算出には実体を使う。下記は各群の代表episodeを1件選ぶ例。Futureはshadow証跡が多いp50を優先する。代表試行が早期に終了して容量・時間を過小評価する場合は、より長い実測episodeを選び直す。動画を含む旧episode全体とmodel request sessionのサイズから72試行分に外挿し、A1ディレクトリ実体と余裕率を加える。時間はホスト壁時計の外挿で、モデル起動17回、A1×2、ハッシュ、NFS待ちの時間枠も別に見込む。

```bash
"$SIM" - "$D" "$BASE" <<'PY'
from collections import Counter
import json,sys
from pathlib import Path
d,base=map(Path,sys.argv[1:])
catalog=json.loads((d/"inventory.json").read_text())
print(Counter((r["source"],r["status"]) for r in catalog["rows"]))
print(catalog["discovery_errors"])
for kind in ("ref","h12","future"):
    candidates=[r for r in catalog["rows"] if r["source"]==kind and r["status"]=="candidate" and r["coordinate"]["p"]==50]
    if not candidates: raise ValueError("代表episode不足 "+kind)
    (d/kind).write_text(candidates[0]["episode"])
trees={"ref":"simple-time-ded5a498b6af","remaining":"simple-time-ded5a498b6af",
       "h12":"extended-433270b7cd6d","future":"future-rng-08292f86bac5"}
with (d/"trees.json").open("x") as f:json.dump({k:str(base/v) for k,v in trees.items()},f)
PY
"$SIM" "$B/legacy_audit.py" "$D/inventory.json" "$D/trees.json" "$D/old-audits" --python "$SIM"
df -h "$BASE"; if command -v quota >/dev/null; then quota -s || true; fi
: "${PERSONAL_BYTES:?個人残量}" "${RESERVE_BYTES:?保持するFS空き}" "${TIMEOUT_S:?OFT専用時間枠}" "${FACTOR:?1より大きい余裕率}"
PLAN="$D/profile.json"
"$SIM" oft_profile.py "$BASE" "$PLAN" --h8 "$(cat "$D/ref")" --h12 "$(cat "$D/h12")" --future "$(cat "$D/future")" \
  --available-bytes "$PERSONAL_BYTES" --reserve-bytes "$RESERVE_BYTES" --timeout-s "$TIMEOUT_S" --factor "$FACTOR"
"$SIM" smoke.py inspect "$PLAN" --only oft
"$SIM" smoke.py inspect "$PLAN" --only oft --full
sha256sum "$PLAN"
```

profileの旧A1既定は `$BASE/h100-runs/h12-433270b7cd6d-zdY42vdI/{a1,design.json}`。配置違いには実在する固定版の `--old-a1` と `--old-plan` を指定する。fullは旧3 worktreeのclean SHA、旧A1 gate、corpus依存、固定manifestの全重みサイズと配布digest、両venvのfreeze、旧OFTパッケージ版、SIM版、17個の実plan、localhost:8765をCPUで検査する。欠落した旧セルはinventoryの理由とともに開示する。A1または必須環境が欠ける場合はGPUへ進めない。

## 承認後のSmokeと再監査

次のrunはCosmos等のGPU0ジョブ終了後、UUID・個人容量・時間・profile SHAについて研究室の承認を得てから実施する。OFTだけを選択すると他3モデルの重み・環境は起動条件に入らない。

```bash
: "${APPROVED:?研究室で承認したprofile SHA256}"
OUT="$BASE/h100-runs/oft-stage1-$(basename "$D")"
"$SIM" smoke.py run "$PLAN" --only oft --approved-spec-sha256 "$APPROVED" --out "$OUT"
# 実行中は別端末で OUT を同じ値に設定して進捗を確認
tail -n 12 "$OUT/process.log"
find "$OUT" -name server.log -o -name invalid.json
CUDA_VISIBLE_DEVICES='' "$SIM" oft_audit.py "$OUT" --approved-spec-sha256 "$APPROVED"
cat "$OUT/oft-complete.json" "$OUT/smoke-summary.json"
```

GPU0 supervisorがUUID・外部PID・空き・時間を監視し、起動したPGIDを終了対象にする。旧サーバー側のGPU inventoryもGPU0に限定する。失敗時はinvalid.json・各server.log・部分結果を保存する。再試行は新規OUTで行う。A1と全72試行の比較証跡はoft-review.jsonのハッシュ対象。new-model-smokes.jsonの新モデル0件はOFT単独実行の結果で、oft-review.jsonのawaiting_reviewは人手レビュー待ちを表す。

|Study内訳|全件|旧監査・依存全PASS時の採用候補|その場合の新規|
|---|---:|---:|---:|
|H8 FIFO|400|160|240|
|H12|300|60|240|
|Oracle|300|60|240|
|Gain mismatch|1200|240|960|
|他3モデル|1200|0|1200|
|合計|3400|520|2880|

本実装時に研究室の旧データを検証・採用した件数は0。旧候補の欠損や重複、独立監査・依存DAGの結果で新規件数は変わる。Smokeの66基本条件と6追加capture、A1、aligned-tail、H2 offlineはこの旧採用数に算入しない。成功率の高低はSmoke合否条件に使わない。全4 subjectの技術レビュー、OFT Study登録機構の完成、最終plan SHAの承認が本測定の前提となる。
