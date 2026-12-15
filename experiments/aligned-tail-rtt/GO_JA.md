# LIBERO-Goal・Object 同期校正と Aligned Tail 方式B

基準は `experiments/aligned-tail-ab-20261214` の `9633fd54f9ee30f00988a5754de8c76511d89505`。新しい `go_b_v1` の入口は `go_sweep.py`。既存Spatialの結果と校正は元のworktreeに保持し、この版から再開しない。

|校正群（ディレクトリ名）|上限|K|同期|B p10（L,D）|B p50（L,D）|
|---|---:|---:|---:|---:|---:|
|libero_goal__openvla_oft|300|8|50|50 (1,7)|50 (4,4)|
|libero_goal__pi05|300|10|50|50 (1,9)|50 (5,5)|
|libero_object__openvla_oft|280|8|50|50 (1,7)|50 (4,4)|
|libero_object__pi05|280|10|50|50 (1,9)|50 (5,5)|

pilotは各Task 0〜9のTrial 0〜4。Smokeは各群・条件でTask 0/6のTrial 0のみ。別々の校正・台帳を使う。成功・失敗とも有効な試行を含める。各群で同期の評価要求の試行別最大RTTを平均し、Rを分子（nsの和）と分母（件数）で保存する。warmup 2回と証跡転送は除外。同期のCは50 ms、BのCは1.5R/Lを最後に2 ms単位で切り上げる。物理時間は常に1指令50 ms（2 ms×25）、待機中は停止。Lは切り上げのためOFTのp10は実効12.5%。既存の初回全採用、次回から先頭L個破棄、未採用の終端応答回収を継承する。

## 1. 新規worktreeとCPU確認

H100のBashで同一セッションを使う。長時間実行には最初に `tmux new -s go-b`。以下のSHAは納品された40桁を入力する。

```bash
set -euo pipefail
BASE="$HOME/vla-reproduction"
REPO="$BASE/vla-reproduction"
BR=experiments/goal-object-b-20261214
read -rp '納品SHA ' SHA
[[ "$SHA" =~ ^[0-9a-f]{40}$ ]]
git -C "$REPO" fetch origin "refs/heads/$BR"
test "$(git -C "$REPO" rev-parse FETCH_HEAD)" = "$SHA"
WT="$BASE/go-b-${SHA:0:12}"
git -C "$REPO" worktree add --detach "$WT" "$SHA"
cd "$WT/experiments/aligned-tail-rtt"
test -z "$(git status --porcelain)"
test -f "$BASE/h100-state/libero-config/config.yaml"
bash h100.sh -V
bash h100.sh -m unittest -v test_tail test_go
bash h100.sh go_sweep.py --scope smoke --out /tmp/go-smoke --dry-run
bash h100.sh go_sweep.py --scope pilot --out /tmp/go-pilot --dry-run
df -h "$BASE/h100-runs"
if command -v quota >/dev/null; then quota -s || true; fi
D=$(mktemp -d "$BASE/h100-runs/go-b-XXXXXXXX")
echo "$D"
git rev-parse HEAD > "$D/code.sha"
```

Dry RunはJSONLを各12行出す。出力先は作らず、未校正のBはCがnull、Fが50000000 ns。pilotのwire数は全上限到達時、warmup込み最大28,250ファイル（再試行分を除く）。各wireは要求・応答・traceの3パケットを含む。Smoke後に実際のサイズ、ログ、セッションごとのモデル作業領域、再試行の余裕を含めて再見積もりする。空き容量とNFS利用枠は別に確認する。任意のCPU物理検査 `check_go_libero.py` はソフトウェアMesa限定で、H100での通常の事前検査には不要。

## 2. 資産不足と承認

```bash
find "$BASE/h100-state" -maxdepth 3 -type f -name '*checkpoint*.json' -print
find "$BASE/h100-runs" -maxdepth 4 -name approved-profile.json -print
cp -n go_assets.example.json "$D/paths.json"
${EDITOR:-vi} "$D/paths.json"
draft="$D/draft-$(date +%s).json"
if bash h100.sh go_assets.py --paths "$D/paths.json" --draft "$draft"; then
  cat "$draft"
else
  echo 'missing_or_invalid を確認。パス修正後、新しいdraftで再検査'
fi
```

- 例のパスは候補。実在する承認済みファイルに合わせる。OFTの旧profileはsimulatorとOFTのPythonパス・freezeの照合に限って使う。実際のパスは旧 `time-alignment-future-RAPqPa1u/study/review.json` の `oft` 配下も確認する。
- Goal用 `moojink/openvla-7b-oft-finetuned-libero-goal`、Object用 `moojink/openvla-7b-oft-finetuned-libero-object` の各HF snapshotと、`tools/h100/prepare_checkpoint.py` 形式の完了manifestが必要。例の `goal-checkpoint-01.json`、`object-checkpoint-01.json` は配置例。未取得の場合は対象ごとに取得元・ライセンス・固定revision・容量の許可を別途確認し、承認済みの新規manifestが用意されるまで停止する。Spatialのmanifestは使用できない。台帳生成も実行もダウンロードしない。
- manifestのモデルID・revision・SHAと取得時の承認記録を人手で照合する。ローカル検査は実体のサイズ、LFSまたはGit blob、全ファイルのSHA-256からの集約値、対象の正規化統計、コードを固定する。キーはsuite優先、存在しない場合だけ同じsuiteの `_no_noops`。readyとwireでもキーと入力トークンを照合。BF16、非量子化、compile無効。
- π0.5は両群で同じ承認済みH10/K10の `pi05_libero`、GCS generation、正規化、BF16、10 steps、固定AutotuningとJAX永続キャッシュ無効の契約を再検査する。旧K8は使用不可。共有資産の両suiteへの適合を確認する。初期状態とsuiteを含むseedを同群の3条件で一致させ、warmup後に復元する。
- この開発環境にはH100の両profileとOFTの2 manifestがない。研究室での有無は上記コマンドで確認する。4群すべての検査成功後、台帳の承認者を記録する。以後は同じファイルを維持する。

```bash
ASSETS="$D/assets.json"
test ! -e "$ASSETS"
cp -n "$draft" "$ASSETS"
${EDITOR:-vi} "$ASSETS"    # レビュー後、approved_by のみ記入
sha256sum "$ASSETS"
SMOKE=(bash h100.sh go_sweep.py --scope smoke --out "$D/smoke")
GO=(bash h100.sh go_sweep.py --scope pilot --out "$D/pilot")
"${GO[@]}" --check-assets --assets "$ASSETS"
```

issuesが空で初期状態が各50件であること。検査時に重みを全読込するのでNFS負荷に注意。モデルロードとGPU動作はSmokeで確認する。

## 3. 研究室承認後のみ実行

割当GPUとUUID・PCIを照合する。従来のGPU別lock、競合監視、CUDA論理0、EGL Display照合を使用する。時間はオフセット必須。容量は対象root全体の上限で、再開時も既存分を含む。監視間隔の余裕を確保する。

```bash
allocation_go() {
  read -rp '承認済みGPU番号 (0/1) ' GPU
  [[ "$GPU" =~ ^[01]$ ]] || return 1
  nvidia-smi -i "$GPU" --query-gpu=index,uuid,pci.bus_id,name,memory.free --format=csv
  read -rp '承認済み終了時刻 (YYYY-MM-DDTHH:MM:SS+09:00) ' END
  read -rp '承認済み出力上限 bytes ' CAP
  read -rp '確保する空き bytes ' FREE
  read -rp '負荷区分（他GPUの稼働など） ' LOAD
  LIMITS=(--gpu-authorized --gpu-index "$GPU" --deadline "$END" --load-tag "$LOAD" --bytes "$CAP" --reserve "$FREE")
}
allocation_go
"${SMOKE[@]}" --assets "$ASSETS" "${LIMITS[@]}"
"${SMOKE[@]}" --report --analysis "$D/smoke-analysis"
du -sh "$D/smoke"
find "$D/smoke" -name 'wire-*.npz' -printf '%s\n' | awk '{if($1>m)m=$1} END{print "max wire bytes",m,"pilot estimate bytes",28250*m}'
```

`coverage.json` のcomplete=true、valid=24、triples=8と4校正を確認する。成功率で合否を決めない。負荷・容量と監査のレビュー後にpilotの割当を入力する。

```bash
python3 -c 'import json,sys; c=json.load(open(sys.argv[1]));sys.exit(0 if c["complete"] and c["valid"]==24 else 1)' "$D/smoke-analysis/coverage.json"
allocation_go
"${GO[@]}" --phase sync --assets "$ASSETS" "${LIMITS[@]}"
"${GO[@]}" --report --analysis "$D/sync-analysis"
cat "$D/sync-analysis/calibrations.csv"
"${GO[@]}" --phase b --dry-run
```

同期200件でsync_complete=true、complete=false。4群の `calibration.json` の元ログ・R・SHA・p別Cを確認後、同じ割当の有効期間内にBを実行する。期間更新なら再度 `allocation_go`。GPU、負荷区分、台帳、コード、初期状態は同じものを指定する。

```bash
"${GO[@]}" --phase b --resume --assets "$ASSETS" "${LIMITS[@]}"
"${GO[@]}" --report --analysis "$D/pilot-analysis"
cat "$D/pilot-analysis/coverage.json" "$D/pilot-analysis/comparisons.csv"
```

最初から両phaseが承認済みなら、新規pilotに限り上の分割実行の代わりに `"${GO[@]}" --phase all --assets "$ASSETS" "${LIMITS[@]}"` も使用できる。同期全群が確定するまではBを起動しない。

## 4. 進捗・停止・再開

別シェルでも元のDを指定する。途中経過は軽量な登録数で確認する。

```bash
find "$D/pilot" -path '*/ledger/*.json' | wc -l
du -sh "$D/pilot"
# 停止を依頼するときだけ
touch "$D/pilot/STOP"
```

実行中の試行終了とrunner停止を確認する。未完了なら非ゼロ終了が正常。再接続時は上記と同じBASE、WT、Dを設定して作業ディレクトリへ移動し、ASSETS・GO・SMOKE配列と関数を再定義する。台帳を再生成しない。

```bash
test "$(git rev-parse HEAD)" = "$(cat "$D/code.sha")"
if test -f "$D/pilot/STOP"; then mv -n "$D/pilot/STOP" "$D/pilot/STOP.$(date +%s)"; fi
allocation_go
"${GO[@]}" --phase all --resume --assets "$ASSETS" "${LIMITS[@]}"
```

同期のみの再開には `--phase sync`、Bのみには `--phase b`。Smokeならrootと配列をsmokeに置き換える。登録済みの失敗も再測定しない。異常時は `attempts/*/invalid.json`、`sessions/*/server.log` を確認。校正・台帳・ログの改変時は停止し、既存ファイルを修正しない。

## 5. 独立監査と軽量回収

`--report` は元のwire、イベント、Action、状態、台帳、校正元を再読込するCPU監査。破損はエラーで停止する。集計先は毎回新規ディレクトリを指定する。未登録UIDは欠測、途中の比率は暫定値。終了時はvalid=600、triples=200、calibrations=4、complete=trueを確認する。

- summary、tasks、trials、paired、comparisons、calibrations、loadの各CSVとcoverage.json。時間はns。Pは物理、Vは仮想、Wは実壁時計。後処理のdrainはWに含めない。
- `drop_pp` は100×(p10成功率−p50成功率)。両成功の差はp50−p10。該当ゼロは空欄。G×C/VはTask等重みの診断値でtoken/sとは別指標。各suiteの5試行/Taskの予備評価をSpatialの10試行/Taskと混ぜない。

```bash
(
  cd "$D"
  test ! -e go-report.tar.gz
  { printf '%s\0' code.sha assets.json; find smoke-analysis sync-analysis pilot-analysis smoke pilot -type f \
      \( -name '*.csv' -o -name coverage.json -o -name plan.json -o -name sweep.json -o -name calibration.json -o -path '*/ledger/*.json' \) \
      ! -path '*/attempts/*' -print0; } | tar --null -czf go-report.tar.gz -T -
  sha256sum go-report.tar.gz > go-report.tar.gz.sha256
  pwd
)
```

allで同期単独の集計を作らなかった場合はfindからsync-analysisを外す。この軽量版には再監査用の生ログや重みは入らない。サーバー上の原本は保持する。以下は手元のPCで実行する。

```bash
read -rp '研究室SSH接続名 ' HOST
read -rp '上記のDの絶対パス ' REMOTE_D
mkdir go-results && cd go-results
scp "$HOST:$REMOTE_D/go-report.tar.gz" "$HOST:$REMOTE_D/go-report.tar.gz.sha256" .
sha256sum -c go-report.tar.gz.sha256
tar -xzf go-report.tar.gz
```
