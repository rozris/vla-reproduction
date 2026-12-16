# 全4 Suite 方式BのGPUエネルギー測定

基準 d5fcd9e45fe21e1534b98284357aff6f09ae6457。新規実験は `energy_sweep.py`、schema は `libero4_b_energy_v1`。ONとOFFは別の出力先に保存し、両方で各Suite・モデルの同期RTTを取り直す。旧版の試行・校正・Smokeを流用しない。資産台帳に限り従来の4 Suite用を再検証して使用できる。

## 1. 固定版の取得とCPU事前検査

Bashの新規tmuxセッションで実行。git、venv、既存結果の配置は [LIBERO4_JA.md](LIBERO4_JA.md) と共通。作業ディレクトリと出力先は別々に新設する。

```bash
set -euo pipefail
BASE="$HOME/vla-reproduction"
REPO="$BASE/vla-reproduction"
BR=experiments/libero4-b-energy-20261215
read -rp '納品コミットの40桁SHA ' SHA
[[ "$SHA" =~ ^[0-9a-f]{40}$ ]]
git -C "$REPO" fetch origin "refs/heads/$BR"
test "$(git -C "$REPO" rev-parse FETCH_HEAD)" = "$SHA"
WT="$BASE/energy-${SHA:0:12}"
git -C "$REPO" worktree add --detach "$WT" "$SHA"
cd "$WT/experiments/aligned-tail-rtt"
test -z "$(git status --porcelain)"
test -f "$BASE/h100-state/libero-config/config.yaml"
bash h100.sh -m unittest -v test_tail test_go test_libero4 test_energy
D=$(mktemp -d "$BASE/h100-runs/libero4-energy-XXXXXXXX")
echo "$D"
git rev-parse HEAD > "$D/code.sha"
for mode in off on; do
  for s in smoke trials5 trials10 trials30; do
    bash h100.sh energy_sweep.py --scope "$s" --energy "$mode" --interval-ms 50 \
      --out "$D/$s-$mode" --dry-run > "$D/$s-$mode.jsonl"
    test "$(wc -l < "$D/$s-$mode.jsonl")" -eq 32
    test ! -e "$D/$s-$mode"
  done
done
df -h "$D"
if command -v quota >/dev/null; then quota -s || true; fi
```

各32条件。片モードで Smoke 64件、trials5 1,600件、trials10 3,200件、trials30 9,600件。校正前のBの仮想周期は未確定。物理は常に2 ms×25。OFT H8/K8、π0.5 H10/K10、同期と方式B p10/25/50。初期状態・seedの規則、初期安定化10回、Warmup 2回とその後の乱数復元、先頭L個破棄は全4 Suite版と共通。

台帳がなければ [資産手順の第2節](LIBERO4_JA.md#2-資産) に従い、`go_assets.py --four-suites` のdraftを確認して承認済み台帳を作る。容量・取得許可を確認して不足分だけ別途準備する。自動取得はしない。以下の配列は再接続時も同じWT・Dで設定する。

```bash
read -rp '承認済み4 Suite assets.jsonの絶対パス ' ASSETS
test -f "$ASSETS"
E=(bash h100.sh energy_sweep.py --interval-ms 50)
OFF=("${E[@]}" --scope smoke --energy off --out "$D/smoke-off")
ON=("${E[@]}" --scope smoke --energy on --out "$D/smoke-on")
TEN=("${E[@]}" --scope trials10 --energy on --out "$D/trials10-on")
"${TEN[@]}" --assets "$ASSETS" --check-assets
```

issuesが空、8群、各Suite初期状態100件を確認。測定前に研究室の割当、NFS利用枠、絶対終了時刻を確認する。電力はボード全体の値なので他ジョブと共用しない。以下は**承認後のみ**。実行ごとの上限は対象の出力root全体に対するbytes。別途集計先と予約空きを確保する。

## 2. 同一物理GPUでOFF・ON Smokeを順次測定

```bash
allocate_energy() {
  read -rp '承認済み物理GPU番号 0/1 ' GPU
  [[ "$GPU" =~ ^[01]$ ]] || return 1
  nvidia-smi -i "$GPU" --query-gpu=index,uuid,pci.bus_id,name,memory.free --format=csv
  read -rp '研究室の承認済み終了時刻 YYYY-MM-DDTHH:MM:SS+09:00 ' END
  read -rp '出力上限 bytes ' CAP
  read -rp '予約空き bytes ' FREE
  read -rp '負荷区分（比較中は同一） ' LOAD
  LIMITS=(--gpu-authorized --gpu-index "$GPU" --deadline "$END" --load-tag "$LOAD" --bytes "$CAP" --reserve "$FREE")
}
allocate_energy
"${OFF[@]}" --phase all --assets "$ASSETS" "${LIMITS[@]}"
"${ON[@]}" --phase all --assets "$ASSETS" "${LIMITS[@]}"
"${OFF[@]}" --report --analysis "$D/off-report"
"${ON[@]}" --report --analysis "$D/on-report"
bash h100.sh energy_report.py --scope smoke --off "$D/smoke-off" --on "$D/smoke-on" --out "$D/paired"
cat "$D/"{off-report,on-report}/coverage.json "$D/paired/comparison.json"
du -sh "$D/smoke-"*
```

両方でcomplete=true、valid=64、quartets=16、calibrations=8を確認。ONはenergy_complete=true、loads_validとloads、warmup_valid・drain_validとvalidも照合する。evaluation_counter_validは累積値が有効な件数。非対応時は理由を確認する。OFFではenergy_completeはnull。タスク失敗は有効な試行。電力欠測は物理成否と分けて扱い、欠測を残したまま完全な電力測定と報告しない。

比較は全試行を再監査し、設定がON/OFF以外で一致する場合だけ生成する。pairs.csvは同一Suite・モデル・p・Task・Trial・初期状態・seedのペア。RTT平均と最大、実時間W、物理時間P、仮想時間V、周期、Action数の差はON−OFF。適用指令列、各Action終了時の保存状態列と成否も比較する。違いがあれば該当試行のactions.csvとrequests.csvを調べる。同期では制御周期が同じ。Bは再校正による周期差も含むため、計測処理単体の因果効果とは断定しない。GPU負荷・実行順・温度の影響にも注意する。

## 3. trials10 計測ON

Smokeの監査・電力の有効性と負荷を確認し、改めて割当承認を得て実行。同期800件の各試行最大RTTをSuite×モデル別に算術平均したRから、Bの周期1.5R/Lを2 ms格子に切り上げる。Warmupは校正に含めない。

```bash
allocate_energy
"${TEN[@]}" --phase sync --assets "$ASSETS" "${LIMITS[@]}"
"${TEN[@]}" --report --analysis "$D/sync-review"
cat "$D/sync-review/coverage.json" "$D/sync-review/calibrations.csv"
"${TEN[@]}" --phase b --dry-run
```

sync_complete=true、校正8件、評価とDrain込みの有効数各800件、負荷・残時間・容量を確認してからB 2,400件へ進む。

```bash
"${TEN[@]}" --phase b --resume --assets "$ASSETS" "${LIMITS[@]}"
"${TEN[@]}" --report --analysis "$D/ten-report"
cat "$D/ten-report/coverage.json"
```

## 4. 停止・再開・回収

別端末で同じDを設定し、停止したい場合だけSTOPを作る。実行中の試行終了を待つ。未完了時の非ゼロ終了は想定内。

```bash
find "$D/trials10-on" -path '*/ledger/*.json' | wc -l
touch "$D/trials10-on/STOP"
```

同じworktreeで配列と関数を復元後、元の承認範囲に応じてPHASEにsync、b、またはallを入力。再承認時もGPU・負荷区分・資産・コード・間隔・モードを維持する。SmokeはTENとtrials10-onを該当配列と出力名に置き換える。

```bash
test "$(git rev-parse HEAD)" = "$(cat "$D/code.sha")"
if test -f "$D/trials10-on/STOP"; then mv -n "$D/trials10-on/STOP" "$D/trials10-on/STOP.$(date +%s)"; fi
allocate_energy
read -rp '再開phase sync/b/all ' PHASE
"${TEN[@]}" --resume --phase "$PHASE" --assets "$ASSETS" "${LIMITS[@]}"
"${TEN[@]}" --report --analysis "$D/review-$(date +%s)"
```

登録済み試行は再監査してスキップする。監査済みの欠測も保持される。新規測定や設定変更は別rootを使う。解析先は毎回新規にする。再監査はNFSの読込負荷が大きいため測定中は避ける。元データは絶対パスを保ってサーバーに残し、手元から集計を取得する。

```bash
read -rp 'SSH接続先 ' HOST
read -rp 'サーバーのD絶対パス ' REMOTE
DEST=$(mktemp -d ./energy-reports-XXXXXXXX)
for part in code.sha off-report on-report paired sync-review ten-report; do
  scp -r "$HOST:$REMOTE/$part" "$DEST/"
done
```

## 5. 区間・欠測・集計の定義

* `sessions/*/energy.json` はモデルプロセス生成直前からready検証完了まで。モデルロードのほか起動待ちと検証を含む。model_loads.csvではセッションごとに1件。各試行に重複加算しない。
* `attempts/*/energy.json` はWarmupの最初の要求処理開始から2件目の保存完了、評価開始から終端、終端からclosedまでのDrain、評価開始からclosedまでの4区間を保存。Drainには未受信応答の回収と終端記録を含む。初期化・安定化・事後監査は評価外。
* `perf_counter_ns` が共通時計。物理GPU番号・UUID・PCIを照合し、NVMLをUUIDで開いて再照合する。ONはlibnvidia-ml.so.1必須。既存nvml_energyの監視スレッドと台形積分を使い、読取時刻の中点間を線形補間して両端で切る。別実装で各線分の中点積分を照合する。要求間隔5〜1000 ms、既定50 ms。実際の間隔は隣接t_nsの差。欠測・間隔4倍超・外挿が必要な区間は理由付きnull、CSVは空欄。OFFでは電力取得を行わず既存のデバイス安全監視を継続。
* NVML累積mJは起動時および試行開始時に可否を調べ、対応時は別時刻で読み、補間した差分をJで併記。未対応、リセット、増分なしは理由を保存する。主指標は電力積分。H100の電力値は約1秒の平均を反映し得る。短いDrainなどの精度や境界を越える平滑化に注意。モデル単独や瞬時値を表さない。
* trials.csv の evaluation_energy_j をE、inclusive_energy_jをDrain込みとする。mean_power_wはE/W、virtual_normalized_wはE/V（各時間は秒換算）。generated_per_jの分子は全発行要求×Kで、Drain中に届く生成分を含む。received_per_jは終端までの受信分、applied_per_jは適用数。Drain込みの分母を使った生成・適用効率も併記する。
* tasks.csvのsuccess_*は成功試行の有効値の平均、summary.csvのequal_task_success_*はそのTask等重み平均。成功なし・指標欠測だけのTaskは除き、success_n_*とsuccess_tasks_*で分母を示す。Action throughputは生成・適用数を壁時計秒または仮想秒で割った値。generation_efficiencyは生成数×仮想制御周期/V。物理時間Pは適用数×50 ms、Vは仮想待機を含む。WとDrainの合計は別に計算できる。

* 境界をそろえた壁時計スループットは `received_evaluation_per_wall_s`（終端までの受信行数 / 評価Wall時間）、`generated_inclusive_per_wall_s`（終端回収を含む全生成行数 / 評価＋DrainのWall時間）。分母は `evaluation_wall_ns` / `inclusive_wall_ns` に記録する。実測の壁時計境界が欠落または不整合なら空欄とし、仮想時間Vで代用しない。従来の `generated_per_wall_s` は終端回収込みの生成数を評価時間で割った指標として温存する。新列は分析CSVのみであり、校正や過去の監査台帳には変更を加えない。
