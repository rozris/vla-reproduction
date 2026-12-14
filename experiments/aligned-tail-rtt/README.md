# Aligned Tail と実測 RTT（LIBERO-Spatial）

調査基準 `987c700c8ccf` の後継である4モデル版 `67f97b69ab4991ea03b901ea2bb1dbcc9757724c` を親とした独立実験。既存の結果・台帳や仮想RTTゼロの実験とは集計を分ける。参照論文は [Beyond LLM Serving](https://arxiv.org/abs/2610.05062) の図2・11、表2・7、式(4)・(5)。採用時の先頭破棄、待機中の物理停止、2 ms単位の切り上げは今回の実装判断である。

|モデル|K|同期|非同期の各周期での p|L|採用後の定常実行数 D|
|---|---:|---|---|---|---|
|openvla_oft|8|0% 50 ms|10 / 25 / 50%|1 / 2 / 4|7 / 6 / 4|
|pi05|10|0% 50 ms|10 / 25 / 50%|1 / 3 / 5|9 / 7 / 5|

各モデルは同期1条件と非同期6条件（固定50 msと校正周期の各3水準）。SmokeはTask 0・6のTrial 0で計28件。StudyはTask 0〜9とTrial 0〜9で計1,400件。同期100件を校正と比較に共用する。StudyにSmokeや旧K8のπ0.5は算入しない。

## H100で最初に行うこと

新しいworktreeだけを使用する。SHAには納品時の40桁を指定する。既にある作業ツリー、venv、学習済み重みは変更しない。

```bash
set -euo pipefail
BASE="$HOME/vla-reproduction"
REPO="$BASE/vla-reproduction"
BR=experiments/aligned-tail-rtt-20261214
read -rp '納品SHA: ' SHA
[[ "$SHA" =~ ^[a-f0-9]{40}$ ]]
git -C "$REPO" fetch origin "refs/heads/$BR"
test "$(git -C "$REPO" rev-parse FETCH_HEAD)" = "$SHA"
WT="$BASE/tail-${SHA:0:12}"
git -C "$REPO" worktree add --detach "$WT" "$SHA"
cd "$WT/experiments/aligned-tail-rtt"
bash h100.sh -m unittest -v test_tail
bash h100.sh sweep.py --scope smoke --out /tmp/preview --dry-run
bash h100.sh sweep.py --scope study --out /tmp/preview --dry-run
df -h "$BASE/h100-runs"
```

CPUテストは合成データとlocalhostの一時ポートを使用する。Dry Runは出力先を作成せず、未校正の6条件には `ticks=null` と校正元予定パスを表示する。実資産の検証、空きGPU、実測周期はこの段階で確定しない。実GPUでの描画を避けるため、H100で `check_libero.py` を通常のCPUテストとして起動しない。

### 依存する既存資産

- Simulatorは `$BASE/.venv-libero-h100/bin/python`、LIBERO設定は `$BASE/h100-state/libero-config`。両モデルともSimulatorと各モデルのvenvに `websockets.sync` が必要。インストール処理は含まない。
- OFTは `spatial10-stage1/unified_design.profile` が参照する `time-alignment-future-RAPqPa1u/study`（承認記録がなければ `time-alignment-QGjp5pUM/study`）のreview、対応する承認済みprofile・A1・旧ツリー・freeze・`h100-state/spatial-checkpoint-01.json` を読み取り検証する。既存の `tools/h100/serve_oft.py` と `simplified-time-control/model_trace.py` のBF16、compile無効、H8を利用する。
- π0.5は `h100-runs/priority-YJaBCiNJ/pi-smoke/approved-profile.json` から公式H10のvenv、checkpoint、正規化と固定Autotuningを検証し、JAX永続キャッシュ無効、strict reuse、BF16、10 stepsで起動する。`policy_boundary.boundaries` の変換を使い、有限なgripper値を加工しない。どの資産も欠落・変更時は停止する。別の重みの探索や再取得はしない。
- プロファイルのSHA、モデルとサンプリング契約、初期状態、コード、GPU UUID・PCI・ドライバ、実行最適化、通信経路、負荷区分を一致させる。1回に物理GPUを1枚だけ明示する。既存のUUID固定表、CUDA論理0とEGL Displayの照合、他プロセスの検出、GPU別lockを使用する。運用上の負荷は変動するため同じ負荷区分でも同等の実測性能を保証しない。

## 許可を得た後の測定

研究室の割当、絶対終了時刻、NFS quota・空き容量、負荷条件を先に確認する。使用可能量は `df` だけでは確定できない。wire証跡は非圧縮で、220 Actionなら1試行あたり評価要求は最大55件、別途warmup 2件。Smokeの実消費量と各条件の要求数からStudyの容量を再見積もりする。保存上限は出力先全体に対する監視値で、30秒間隔の検査分の余裕を必ず取る。監視停止時の未完了試行は登録しない。

以下の関数は承認済みの値を入力し、実行引数を組み立てる。GPU番号は研究室の割当と照合する。負荷区分には他GPUの稼働有無などを含め、条件が変わる場合は別の測定として新たに校正する。

```bash
allocation() {
  read -rp '承認済みGPU番号 (0/1): ' GPU
  read -rp '承認済み終了時刻 (YYYY-MM-DDTHH:MM:SS+09:00): ' END
  read -rp '承認済み出力上限 bytes: ' CAP
  read -rp '確保する空き bytes: ' FREE
  read -rp '負荷区分: ' LOAD
  LIMITS=(--gpu-authorized --gpu-index "$GPU" --deadline "$END" --load-tag "$LOAD" --bytes "$CAP" --reserve "$FREE")
}
allocation
D=$(mktemp -d "$BASE/h100-runs/aligned-tail-XXXXXXXX")
echo "$D"
bash h100.sh sweep.py --scope smoke --out "$D/smoke" "${LIMITS[@]}"
bash h100.sh sweep.py --scope smoke --out "$D/smoke" --report
du -sh "$D/smoke"
```

Smoke結果をレビューする。14行すべてで `valid=2`、`provisional=False`、不正試行の有無、設定、実測RTT、壁時計上の並行実行、CPU・GPU負荷を確認する。成功率を合否条件にしない。新しい承認を得てからStudyを別途開始する。端末切断に備えtmux内で実行する。

```bash
allocation
bash h100.sh sweep.py --scope study --out "$D/study" "${LIMITS[@]}"
(set -C; bash h100.sh sweep.py --scope study --out "$D/study" --report > "$D/study.csv")
```

`--model pi05` などを追加すると1モデル7条件に限定できる。モデル別に実行する場合は別の出力先を使う。各モデルで同期→校正保存→固定3条件→校正3条件の順に進む。各条件ごとにサーバーを起動し、試行間で再利用する。出力先が既存なら再開指定を要求する。

### 進捗・停止・再開

```bash
S="$D/study"   # Smokeの場合は "$D/smoke"
find "$S" -path '*/ledger/*.json' | wc -l
find "$S" -name process.log -exec tail -n 2 {} \;
touch "$S/STOP"     # 現在の試行終了後、次の開始前に停止
```

停止時は未完了を示す非ゼロ終了になる。期限直前や競合時には監視が自分のプロセス群を終了する場合がある。既存の無効試行、途中ログは保存したまま、原因を調べる。停止確認後にSTOPを退避して同じ条件で再開する。再開では構成と校正を照合し、台帳掲載済みの証跡を再監査してから省略する。計測中の大規模な再監査はNFS負荷を増やすため避ける。

```bash
if test -e "$S/STOP"; then mv -n "$S/STOP" "$S/STOP.$(date +%s)"; fi
allocation
bash h100.sh sweep.py --resume --scope study --out "$S" "${LIMITS[@]}"
bash h100.sh run.py --audit "$S/openvla_oft/sync"
```

### 単一条件のCLI

固定周期は同期結果なしで起動できる。以下は新規の単独Smokeを実行する場合の例。各コマンドの `--bytes` はその条件の上限となる。同期から校正条件まで同じ割当と構成を用いる。

```bash
allocation
A=$(mktemp -d "$BASE/h100-runs/tail-one-XXXXXXXX")
bash h100.sh run.py --model openvla_oft --mode aligned_tail --overlap-pct 25 --period-mode fixed_50ms --out "$A/fixed_25" "${LIMITS[@]}"
bash h100.sh run.py --model openvla_oft --mode sync --overlap-pct 0 --period-mode fixed_50ms --out "$A/sync" "${LIMITS[@]}"
bash h100.sh calibrate.py --input "$A/sync" --out "$A/calibration.json"
bash h100.sh run.py --model openvla_oft --mode aligned_tail --overlap-pct 25 --period-mode rtt_calibrated --calibration "$A/calibration.json" --out "$A/cal_25" "${LIMITS[@]}"
```

## 観測と監査

- `timeline.py` は旧 `short-p50-alignment/evaluate.py` の採用順を一般化し、主スレッドが終端状態を複製して非同期送信する。要求時の適用済み数は c、適用直前は n、元の列内位置は i（0始まり）。常に n−c=i。未採用の要求は最大1件。終端を先に確定し、回収だけした列の全K個を未使用とする。
- 旧 `design.py` のsampling groupをK=H=8または10で使う。seed 7、env_seed 0。warmup ID −1, 0を除外し、仕様に従い評価要求1の直前にモデル側の乱数を再初期化する。旧Studyの条件ID・乱数列とは区別する。
- `tail_physics.py` は既存Physicsのscratch観測とStage Eの安定化10回を使い、その後に制御周期とOSC設定を切り替える。同期エピソード最大RTTの等重み平均Rは分数で保存する。L＝ceil(Kp/100)、q＝ceil(1.5R/(L×2 ms))。1指令1目標でq回積分する。待機中の物理更新はない。
- Pは評価区間の物理時間、VはPに初回・同期・期限超過の待ちを加えた値。Wは初回評価観測取得開始から終端Action完了まで。回収の時間を分ける。RTTはワーカーの送信直前からAction応答受信まで。入力の複製、NPZ化、証跡用の第2フレームと保存は別計時。サーバーの `predict` 区間は前後処理も含む。CSVの `concurrent_ns` は旧Action実行と通信の重なり、`server_overlap_ns` は旧Actionとサーバー処理の重なりを表す。Vから実時間の高速化を推定しない。
- 各条件の `plan.json`、`sessions/*/lease.json`、`ledger/`、`attempts/*`、`summary.json` を一緒に保持する。各試行の `configuration.json`、`warmup.json`、`wire-*.npz`、`events.jsonl`、`requests.csv`、`actions.csv`、`audit.json` を再計算する。無効試行は `invalid.json` または未登録の部分ログに残る。校正は同期の元パスも参照するため、再監査は元のディレクトリ構成で行う。
- `--report` は存在する条件の登録済み試行を再監査してCSVを出力する。未着手条件の行は出ない。暫定値は `provisional=True`。成功例ゼロの場合の成功時平均は空欄。時間はns、平均RTTはエピソードごとの平均を等重み集計する。raw/canonicalのハッシュと適用列の照合を含む。

### ログ例とCPU検証

以下は架空のR=130 ms、OFT 25%の例である。H100実測値には使わない。

```json
{"target_ns":[97500000,1],"ticks":49,"period_ns":98000000,"rounding_ns":[500000,1],"K":8,"L":2,"D":6}
```

同条件で220回未成功なら要求37、採用37、破棄72、終端未使用4、P=21560000000 ns。CPU単体試験は全3,080終了位置と未成功、遅延、異常入力、保留応答、ログ改変、模擬14条件の集計を検査する。CPUソフトウェアEGLを構成した別環境では `LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_VISIBLE_DEVICES='' python check_libero.py` で実LIBEROの物理時計を検査できる。ゼロ指令による物理検査で、タスク性能は測定しない。
