# Aligned Tail と実測 RTT（LIBERO-Spatial）

Objectのキュー比較・2 GPU測定と旧Spatialの追加診断は [CAUSAL_JA.md](CAUSAL_JA.md) を参照してください。

全4 SuiteでGPU電力を計測する場合とOFF対照には [エネルギー測定手順](ENERGY_JA.md) を使用してください。

新規の全4 Suite（Spatial・Goal・Object・Long）は [libero4 方式Bの手順](LIBERO4_JA.md) を使用してください。

Goal・Objectの追加実験は [方式BのH100手順](GO_JA.md) を使用してください。以下のコマンドはSpatial専用です。

基準は `experiments/aligned-tail-rtt-20261214` の `5aa72689aec38fd2268637d0f73ce308e84a3196`。新規ブランチでは測定ID、校正、台帳をv3として分離する。v2の28件はstep後の状態証跡とrevisionが異なるため、元の固定SHAで読み取り専用のまま保持し、v3 Smokeを40件取り直す。結果を移植したり、旧出力先で再開したりしない。

参照は [Beyond LLM Serving](https://arxiv.org/abs/2610.05062) の図2・11、表2・7、式(4)・(5)。先頭破棄、待機中の物理停止、2 ms格子、方式A/Bは本研究の比較規則。著者実装がどちらに相当するかは未確定。

|モデル|K|同期|非同期の各周期での p|L|採用後の定常実行数 D|
|---|---:|---|---|---|---|
|openvla_oft|8|0% 50 ms|10 / 25 / 50%|1 / 2 / 4|7 / 6 / 4|
|pi05|10|0% 50 ms|10 / 25 / 50%|1 / 3 / 5|9 / 7 / 5|

|区分|period_mode|仮想制御周期 C|物理周期 F|出力名|Study件数|
|---|---|---|---|---|---:|
|同期|`fixed_50ms`|50 ms|50 ms|sync|200|
|固定|`fixed_50ms`|50 ms|50 ms|fixed_10 等|600|
|A|`rtt_calibrated`|校正値|C|cal_10 等|600|
|B|`rtt_calibrated_physics50`|Aと同じ校正値|50 ms|cal_phys50_10 等|600|

全20条件。SmokeはTask 0・6のTrial 0で40件、うちBは12件。StudyはTask 0〜9とTrial 0〜9で2,000件。各モデルでStudyの同期100件から改めて校正し、比較にも使用する。Smokeや旧K8のπ0.5はStudyに算入しない。LIBERO-Spatial、seed 7、env_seed 0、初期安定化50 ms×10、warmup 2、予算220 Actionを維持する。

## H100で最初に行うこと

新しいworktreeだけを使用する。SHAには納品時の40桁を指定する。既にある作業ツリー、venv、学習済み重みは変更しない。

```bash
set -euo pipefail
BASE="$HOME/vla-reproduction"
REPO="$BASE/vla-reproduction"
BR=experiments/aligned-tail-ab-20261214
read -rp '納品SHA: ' SHA
[[ "$SHA" =~ ^[a-f0-9]{40}$ ]]
git -C "$REPO" fetch origin "refs/heads/$BR"
test "$(git -C "$REPO" rev-parse FETCH_HEAD)" = "$SHA"
WT="$BASE/tail-ab-${SHA:0:12}"
git -C "$REPO" worktree add --detach "$WT" "$SHA"
cd "$WT/experiments/aligned-tail-rtt"
bash h100.sh -m unittest -v test_tail
bash h100.sh sweep.py --scope smoke --out /tmp/ab-smoke --dry-run
bash h100.sh sweep.py --scope study --out /tmp/ab-study --dry-run
df -h "$BASE/h100-runs"
```

CPUテストは合成データとlocalhostの一時ポートを使用する。Dry Runは出力先を作成せず、未校正の12条件は `control_period_ns=null`。Aは物理周期も未確定。Bは `physics_period_ns=50000000`、`physics_ticks=25`。互換列 `period_ns` はC、`ticks` は物理ticksを示す。出力先に校正ファイルが既にあれば同期の元ログから再検証して予定値を表示する。実資産の検証、空きGPU、実測周期はこの段階で確定しない。実GPUでの描画を避けるため、H100で `check_libero.py` を通常のCPUテストとして起動しない。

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
D=$(mktemp -d "$BASE/h100-runs/aligned-tail-ab-XXXXXXXX")
echo "$D"
bash h100.sh sweep.py --scope smoke --out "$D/smoke" "${LIMITS[@]}"
bash h100.sh sweep.py --scope smoke --out "$D/smoke" --report --analysis "$D/smoke-analysis"
cat "$D/smoke-analysis/fixed_vs_b.json"
du -sh "$D/smoke"
```

Smoke結果をレビューする。固定とBの12組の対応と一致を確認し、差があれば下記の診断で切り分ける。20行すべてで `valid=2`、`provisional=False`、不正試行の有無、設定、実測RTT、壁時計上の並行実行、CPU・GPU負荷を確認する。成功率を合否条件にしない。新しい承認を得てからStudyを別途開始する。端末切断に備えtmux内で実行する。

```bash
allocation
bash h100.sh sweep.py --scope study --out "$D/study" "${LIMITS[@]}"
bash h100.sh sweep.py --scope study --out "$D/study" --report --analysis "$D/study-analysis"
```

`--model pi05` などを追加すると1モデル10条件に限定できる。モデル別に実行する場合は別の出力先を使う。各モデルで同期→校正保存→固定3条件→Aの3条件→Bの3条件の順に進む。各条件ごとにサーバーを起動し、試行間で再利用する。出力先が既存なら再開指定を要求する。

### 進捗・停止・再開

```bash
S="$D/study"   # Smokeの場合は "$D/smoke"
find "$S" -path '*/ledger/*.json' | wc -l
find "$S" -name process.log -exec tail -n 2 {} \;
touch "$S/STOP"     # 現在の試行終了後、次の開始前に停止
```

停止時は未完了を示す非ゼロ終了になる。期限直前や競合時には監視が自分のプロセス群を終了する場合がある。既存の無効試行、途中ログは保存したまま、原因を調べる。停止確認後にSTOPを退避して同じ条件で再開する。新しい端末ではBASE、WT、Dを復元し、上記ディレクトリに移動してallocation関数を再定義する。再開では構成と校正を照合し、台帳掲載済みの証跡を再監査してから省略する。計測中の大規模な再監査はNFS負荷を増やすため避ける。

```bash
if test -e "$S/STOP"; then mv -n "$S/STOP" "$S/STOP.$(date +%s)"; fi
allocation
bash h100.sh sweep.py --resume --scope "$(basename "$S")" --out "$S" "${LIMITS[@]}"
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
bash h100.sh run.py --model openvla_oft --mode aligned_tail --overlap-pct 25 --period-mode rtt_calibrated_physics50 --calibration "$A/calibration.json" --out "$A/cal_phys50_25" "${LIMITS[@]}"
```

## 観測と監査

- `timeline.py` は旧 `short-p50-alignment/evaluate.py` の採用順を一般化し、主スレッドが終端状態を複製して非同期送信する。要求時の適用済み数は c、適用直前は n、元の列内位置は i（0始まり）。常に n−c=i。未採用の要求は最大1件。終端を先に確定し、回収だけした列の全K個を未使用とする。
- 旧 `design.py` のsampling groupをK=H=8または10で使う。seed 7、env_seed 0。warmup ID −1, 0を除外し、仕様に従い評価要求1の直前にモデル側の乱数を再初期化する。旧Studyの条件ID・乱数列とは区別する。
- `tail_physics.py` は既存Physicsのscratch観測とStage Eの安定化10回を使い、その後に制御周期とOSC設定を切り替える。同期エピソード最大RTTの等重み平均Rは分数で保存する。L＝ceil(Kp/100)、T＝3R/(2L)、C＝ceil(T/2 ms)×2 ms。モデル内で同じcalibration.jsonとSHAをA・Bの全6条件が共有する。物理積分数はF/2 ms。BのMuJoCoとOSCは常に25 ticks、20 Hz。1指令1目標を検査し、物理増分と累積誤差の上限は各200 ns。待機中の物理更新はない。
- P＝N×F、V＝N×C＋S。Sは採用時の待ちの総和で、初回・同期はRTT全体、後続の先読みではmax(0, RTT−L×C)。終端後の未採用の応答は除く。BではV−PにN×(C−F)が含まれ、負でも正常。実時間性能や電力の分母にVを使わない。Wは初回評価観測取得開始から終端Action完了まで。回収の時間を分ける。RTTはワーカーの送信直前からAction応答受信まで。入力の複製、NPZ化、証跡用の第2フレームと保存は別計時。サーバーの `predict` 区間は前後処理も含む。CSVの `concurrent_ns` は旧Action実行と通信の重なり、`server_overlap_ns` は旧Actionとサーバー処理の重なりを表す。Vから実時間の高速化を推定しない。
- 各条件の `plan.json`、`sessions/*/lease.json`、`ledger/`、`attempts/*`、`summary.json` を一緒に保持する。各試行の `configuration.json`、`warmup.json`、`wire-*.npz`、`events.jsonl`、`requests.csv`、`actions.csv`、`audit.json` を再計算する。無効試行は `invalid.json` または未登録の部分ログに残る。校正は同期の元パスも参照するため、再監査は元のディレクトリ構成で行う。
- `--report` は存在する条件の登録済み試行を再監査してCSVを出力する。未着手条件の行は出ない。暫定値は `provisional=True`。成功例ゼロの場合の成功時平均は空欄。時間はns、平均RTTはエピソードごとの平均を等重み集計する。raw/canonicalのハッシュと適用列の照合を含む。

## 比較表の読み方

`--report --analysis 新規ディレクトリ` は保存済みwire、時系列、台帳、同期校正の再監査を行う。NFS I/Oが大きいので測定終了後に実行する。集計をやり直す場合は新しい出力先を選ぶ。

- `summary.csv` は条件別の成功率・上限時間 `budget_ns=220F`・上限到達率（220回目成功を含む）・未成功率、行動数、要求数、生成・適用・破棄・未使用、時計、初回と後続の待ち、観測年齢と整合誤差を示す。整合誤差は適用直前の年齢から i×F または i×C を引く。状態変化は1回目終了後からの手先とqpos全体の経路長。物理周期が異なると時間上限も異なるため、Nと併読する。
- `trials.csv` と `tasks.csv` は試行とTask別の内訳。未登録UIDを失敗に数えず、未完了の率は暫定値。`invalid_attempts`、`incomplete_attempts`、`retries` を区別する。`equal_task_success_*` は各Taskの成功試行平均を、成功があるTask間で等重み平均する。成功がなければ空欄。
- `comparisons.csv` はモデルとpごとにB−A・B−固定の対応試行を集計する。`delta_success_pp` は成功率差（ポイント）。両成功、Bのみ成功、対照のみ成功、両失敗を併記し、時間差は両成功ペアだけで平均する。
- `fixed_vs_b.json` は同一profile、初期状態SHA、seed、Task・Trialの固定対Bを比較する。観測、モデル入力、raw、canonical、受信値、適用列、各step後の関節・手先・グリッパ・物体姿勢、成否とNを照合する。時刻とセッションは比較対象外。差があれば最初のrid・n・配列・型・形状・最大絶対差を記録する。要求のnは撮影時の完了数、Actionのnは1始まり。形状相違など数値比較不能なら最大差はnull。実測差を自動で無効にしない。
- `load.csv` はwarmup前と終端回収後の単調時計・UTC・GPU使用率・使用メモリ・計算PID・ホスト負荷・取得できた瞬時電力の記録。区間平均電力やエネルギーは推定しない。

### 不一致を調べる

次の例は監査済み固定側の適用指令を両方の物理経路で再生し、毎stepの状態・成否を保存値と照合する。B側を使う場合は `--source b` と別の出力名にする。出力のfixedとbが両方nullなら再生先で元の物理列と一致したことを示す。保存済み観測または生成値の最初の差と合わせて調べる。描画バックエンドやCPUの差もあるため、再生の差だけで原因は断定しない。

```bash
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa bash h100.sh replay_physics.py \
  "$D/smoke/pi05" --uid 0/0 --p 50 --source fixed --out "$D/replay-pi05-p50-0-0.json"
```

OSMesaが利用できない場合は、CPUソフトウェアEGLが構成済みの環境で以下の環境変数を指定し、同じ再生コマンドを使う。CPU以外への自動切替はしない。実モデル推論、追加ダウンロード、台帳登録は行わない。

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
# ソフトウェアEGLの設定はCPU検査用の別シェルだけで使用
bash h100.sh check_libero.py
```

### ログ例とCPU検証

架空の同期最大値120、140 msなら `R_ns=[260000000,2]`。OFT・25%のBの抜粋を示す。

```json
{"target_ns":[97500000,1],"control_period_ns":98000000,"physics_period_ns":50000000,"physics_ticks":25,"rounding_ns":[500000,1],"K":8,"L":2,"D":6}
```

初回120 ms、後続197 ms、N=9の監査例は `P_ns=450000000, V_ns=1003000000, wait_ns=121000000`。π0.5・50%、C=32 ms、RTT=100 ms、N=11なら `P_ns=550000000, V_ns=452000000, wait_ns=100000000`。いずれも計算例である。

単体試験は20条件×220終了位置と未成功、遅延、異常入力、保留応答、ログ改変、模擬40件の対応分析を検査する。`expected_smoke_clocks.csv` は提供キットの回帰試験専用。参照計算スクリプトは実行系に組み込まない。
