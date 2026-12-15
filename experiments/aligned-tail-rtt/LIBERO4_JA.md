# 4 Suite の Aligned Tail 方式B

基準 `f5930b1dfdba73c54dd77fd98834ee18cc855420`。入口は `libero4_sweep.py`、schema は `libero4_b_v1`。旧 Spatial v3、GO v1、他scopeの出力先、試行、校正値は読み替えない。旧測定はその版で保管する。

|必須 --scope|TaskとTrial|同期|B 各p|合計|4条件の組数|最大wire数|
|---|---|---:|---:|---:|---:|---:|
|smoke|Task 0,6 × Trial 0|16|16|64|16|3,412|
|trials5|各10 Task × Trial 0〜4|400|400|1,600|400|85,300|
|trials10|各10 Task × Trial 0〜9|800|800|3,200|800|170,600|
|trials30|各10 Task × Trial 0〜29|2,400|2,400|9,600|2,400|511,800|

各scopeは独立した測定。5・10試行は30試行の先頭部分と初期条件が重なるため、合算して45独立試行と扱わない。最大wire数にはwarmup 2件を含む。再試行、イベント、ロード作業領域、監査・集計分の容量も別途必要。

## 1. 新規worktreeとCPU検査

Bashで実行。長時間の測定前に `tmux new -s libero4` などで接続断に備える。

```bash
set -euo pipefail
BASE="$HOME/vla-reproduction"
REPO="$BASE/vla-reproduction"
BR=experiments/libero4-aligned-tail-b-20261215
read -rp '納品された40桁のSHA ' SHA
[[ "$SHA" =~ ^[0-9a-f]{40}$ ]]
git -C "$REPO" fetch origin "refs/heads/$BR"
test "$(git -C "$REPO" rev-parse FETCH_HEAD)" = "$SHA"
WT="$BASE/libero4-${SHA:0:12}"
git -C "$REPO" worktree add --detach "$WT" "$SHA"
cd "$WT/experiments/aligned-tail-rtt"
test -z "$(git status --porcelain)"
test -f "$BASE/h100-state/libero-config/config.yaml"
bash h100.sh -m unittest -v test_tail test_go test_libero4
D=$(mktemp -d "$BASE/h100-runs/libero4-XXXXXXXX")
echo "$D"
git rev-parse HEAD > "$D/code.sha"
for s in smoke trials5 trials10 trials30; do
  bash h100.sh libero4_sweep.py --scope "$s" --out "$D/$s" --dry-run > "$D/$s.jsonl"
  wc -l "$D/$s.jsonl"
  test ! -e "$D/$s"
done
df -h "$D"
if command -v quota >/dev/null; then quota -s || true; fi
```

各32行。校正前のBはcontrol_period_nsがnull、physics_period_nsが50000000、physics_ticksが25。CPUのmock sweepはローカルWebSocketを使用する。実LIBEROの追加検査はソフトウェアMesa環境限定で、H100事前検査には不要。

## 2. 資産

既存のSimulatorとOFTのvenv、H10/K10のπ0.5承認済みprofileを使用。OFTは各Suite専用の `moojink/openvla-7b-oft-finetuned-libero-<末尾>`。表の上限は [公式評価器のTASK_MAX_STEPS](../../openvla-oft/experiments/robot/libero/run_libero_eval.py) に従う。

|Suite|末尾|Action上限|物理秒|固定revision|
|---|---|---:|---:|---|
|libero_spatial|spatial|220|11|6d0231af0e48c5985f1ff86908f4674b84bc049b|
|libero_goal|goal|300|15|c2d0f9fbbd82674683b397ff923168a12f6a307b|
|libero_object|object|280|14|4c89574e1c538b6c102f43f0526d60a9d3650148|
|libero_10|10|520|26|95220f9a3421a7ff12d4218e73d09ade830fa9a3|

`go_assets.py` のOFT_SOURCESは公開HF一覧のうち `tools/h100/prepare_checkpoint.py` が選ぶ各20ファイルの辞書（相対名から [bytes, LFS SHA256またはGit blob ID]）と、正規化キー配下のJSONのSHA-256を固定する。固定版はすべて `<suite>_no_noops`。モデルロード後も実際のキー、統計、プロンプト、メタデータ、BF16、非量子化、compile無効、K=8を確認する。π0.5は全Suiteで同じpi05_libero・H10/K10・BF16・10 steps・固定Autotuning。4つのOFT manifestとprofileの配置はサーバーで確認する。

```bash
find "$BASE/h100-state" -maxdepth 3 -name '*checkpoint*.json' -print
find "$BASE/h100-runs" -maxdepth 4 -name approved-profile.json -print
cp -n libero4_assets.example.json "$D/paths.json"
${EDITOR:-vi} "$D/paths.json"
draft="$D/draft-$(date +%s).json"
bash h100.sh go_assets.py --four-suites --paths "$D/paths.json" --draft "$draft"
cat "$draft"
```

不足時は終了コード2。旧profileはOFTの環境照合に使用する。PIのprofileは4群とも同じものを指定する。固定資産がなければ、研究室で取得元・ライセンス・容量の承認後に別途準備する。自動取得しない。例としてLongの推論ファイルは15,454,691,205 bytes。以下の関数は**新規取得の許可を得てから不足したSuiteだけ**に使う。既存のファイルは上書きしない。新しいmanifestをpaths.jsonに指定して新しいdraftで再検査する。

```bash
prepare_missing_oft() {
  local suite="$1" rev model
  rev=$(bash h100.sh -c 'from go_assets import OFT_SOURCES;import sys;print(OFT_SOURCES[sys.argv[1]][0])' "$suite")
  model="moojink/openvla-7b-oft-finetuned-${suite//_/-}"
  read -rp '承認済み取得上限GiB ' MAX_GIB
  read -rp '予約空きGiB ' KEEP_GIB
  "$BASE/.venv-oft-h100/bin/python" -B "$WT/tools/h100/prepare_checkpoint.py" \
    --model-id "$model" --revision "$rev" --cache-dir "$BASE/h100-state/huggingface/hub" \
    --manifest "$D/$suite-checkpoint.json" --max-download-gib "$MAX_GIB" \
    --reserve-free-gib "$KEEP_GIB" --download
}
# 許可後のみ prepare_missing_oft libero_10
```

8群の検証結果を確認してから承認者名を記録。以後、台帳は変更しない。

```bash
ASSETS="$D/assets.json"
test ! -e "$ASSETS"
cp -n "$draft" "$ASSETS"
${EDITOR:-vi} "$ASSETS"   # approved_by のみ記入
sha256sum "$ASSETS"
read -rp '本測定のscope (trials5/trials10/trials30) ' SCOPE
[[ "$SCOPE" =~ ^trials(5|10|30)$ ]]
SM=(bash h100.sh libero4_sweep.py --scope smoke --out "$D/smoke")
RUN=(bash h100.sh libero4_sweep.py --scope "$SCOPE" --out "$D/$SCOPE")
"${RUN[@]}" --assets "$ASSETS" --check-assets
```

issuesが空で、各Suiteに50/100/300件の初期状態があること。Task順は0。Trial iは公式ファイルのi番目を使い、同一Task内でSHAの重複を拒否する。安定化10回、環境seed 0、ベースseed 7。新schemaでは両モデルの試行seedを `["sha256-json32-v1",7,suite,model,task,trial]` の空白なしJSONのSHA-256先頭32 bit（big endian）で決定する。初期状態の内容、scope、p、実行順、再開時刻に依存しない。衝突時は停止する。同一Task・Trialの初期状態は両モデル共通。モデルごとに同期・Bの4条件のseedを揃え、warmup後に復元する。旧版のOFT固定7・π0.5の初期状態SHAを含むseedとは区別する。

## 3. 割当承認後のSmokeと測定

空き容量とNFS利用枠、他の利用者、GPU UUID・PCI、絶対終了時刻を確認する。1回に1枚のみ。上限は対象root全体のbytes。監視間隔分と実行中試行の余裕を取る。

```bash
allocate_libero4() {
  read -rp '承認済みGPU番号 (0/1) ' GPU
  [[ "$GPU" =~ ^[01]$ ]] || return 1
  nvidia-smi -i "$GPU" --query-gpu=index,uuid,pci.bus_id,name,memory.free --format=csv
  read -rp '承認済み終了時刻 YYYY-MM-DDTHH:MM:SS+09:00 ' END
  read -rp '出力上限 bytes ' CAP
  read -rp '予約空き bytes ' FREE
  read -rp '負荷区分 ' LOAD
  LIMITS=(--gpu-authorized --gpu-index "$GPU" --deadline "$END" --load-tag "$LOAD" --bytes "$CAP" --reserve "$FREE")
}
allocate_libero4
"${SM[@]}" --assets "$ASSETS" "${LIMITS[@]}"
"${SM[@]}" --report --analysis "$D/smoke-analysis"
du -sh "$D/smoke"
find "$D/smoke" -name 'wire-*.npz' -printf '%s\n' | awk '{if($1>m)m=$1} END{print "largest observed wire bytes",m}'
```

Smokeのcomplete=true、valid=64、quartets=16、calibrations=8を確認し、容量と監査をレビューする。成功率は合否条件に含めない。実測RTTは測定時の負荷に依存する。

```bash
python3 -c 'import json,sys;c=json.load(open(sys.argv[1]));sys.exit(0 if c["complete"] and c["valid"]==64 else 1)' "$D/smoke-analysis/coverage.json"
allocate_libero4
"${RUN[@]}" --phase sync --assets "$ASSETS" "${LIMITS[@]}"
"${RUN[@]}" --report --analysis "$D/$SCOPE-sync"
cat "$D/$SCOPE-sync/calibrations.csv"
"${RUN[@]}" --phase b --dry-run
```

sync_complete=trueで8群の校正を確認する。Suite×モデル単位に有効な失敗も含め、warmupを除く試行別最大RTTの算術平均Rを使用する。L=ceil(K×p/100) はp10/25/50でOFTが1/2/4、π0.5が1/3/5。Bの仮想周期は1.5R/Lを2 ms格子に切り上げる。初回は全採用、次のChunkから先頭L個を破棄。実際の物理進行は同期もBも1 Actionあたり2 ms×25、待機中は停止する。

```bash
"${RUN[@]}" --phase b --resume --assets "$ASSETS" "${LIMITS[@]}"
"${RUN[@]}" --report --analysis "$D/$SCOPE-report"
cat "$D/$SCOPE-report/coverage.json" "$D/$SCOPE-report/comparisons.csv"
```

## 4. STOP、再開、監査

別端末でDとSCOPEを同じ値に設定する。停止したい場合のみSTOPを作成する。

```bash
find "$D/$SCOPE" -path '*/ledger/*.json' | wc -l
touch "$D/$SCOPE/STOP"
```

試行終了とrunnerの停止を確認する。未完了時の非ゼロ終了は正常。再接続時は同じWT、D、SCOPE、ASSETS、配列と関数を復元する。承認済みGPU、負荷区分、コード、初期状態、資産の一致が必要。STOP解除後、元のphaseだけを指定してもよい。Smokeの停止・再開はrootと配列をsmokeに置き換える。

```bash
test "$(git rev-parse HEAD)" = "$(cat "$D/code.sha")"
if test -f "$D/$SCOPE/STOP"; then mv -n "$D/$SCOPE/STOP" "$D/$SCOPE/STOP.$(date +%s)"; fi
allocate_libero4
"${RUN[@]}" --resume --phase all --assets "$ASSETS" "${LIMITS[@]}"
"${RUN[@]}" --report --analysis "$D/$SCOPE-review-$(date +%s)"
```

再開時は元の同期ログと登録済み試行を再監査する。破損・校正差替えは停止、登録済み失敗は有効、未登録は別attemptで保存する。読取専用の監査はwire、状態、イベント、指令、各時計を照合するため大規模なNFS読出しが発生する。集計先は毎回新規にする。coverage.jsonと7種のCSVを回収し、生ログは元の絶対パスに残す。比較は同じSuite・モデル・Task・Trialで行う。drop_ppはp10−p50の成功率差（ポイント）。p25との比較も別列に記録する。未完了は欠測とし、4条件が揃った組数をquartetsで確認する。
