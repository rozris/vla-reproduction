# Stage F：物理時計・スケジューラ時計の検証

既存Stage Eを保存したまま、新規フォルダだけでF0〜F5を準備する。
**GPU実験は自動実行しない。GPU0の進行中測定を停止しない。GPU1は使用禁止。**

- F0：論文/コード/提供されたarchive抜粋の[監査](reports/F0_AUDIT_JA.md)、既存CSVの読み取り専用再監査。
- F1：実MuJoCo CPUで自由落下・等速運動、20/50/100/200/400/800ms、Stall advance/freeze。
- F2：同じStage E制御ループで固定Action Chunkを再生。Table 7、表示RTTからのEq.(5)、50ms固定schedulerを区別。閉ループSRではない。
- F3：132.1207054872064ms、A/B、freeze、10 trial、**60episode**。過去100episodeとの対照。校正なし、compile/NVML OFF。
- F4：A/B/C × 4090/Thor/Orin相当固定RTT × 3 Overlap × 10 trial = **270episode**。最初はSpatial Task 0。
- F5：`real50` = **既存continuous2 + 50ms周期 + advance stalls**。3 RTT × 3 Overlap ×10 trial = **90episode**。

`real50` はschedulerと物理時計が整合する仮想時間対照であり、壁時計50ms周期の実時間/HIL実装ではない。
H100上の実際のモデル推論は各状態の観測で継続し、固定RTTだけを仮想的に移植する。
元プラットフォームの推論性能や消費電力をH100で再現したとは扱わない。
成功/horizonで最終slotが途中終了した場合は元Stage Eと同じ全slotのscheduler計上を保ち、実物理進行だけを短く記録する。
real50の時計一致は通常の完全slotについて検証し、終端打切りによる比の低下と継続的な減速を区別する。

## ファイルと保護範囲

| ファイル | 役割 |
|---|---|
| `common.py` | Stage E source SHA検証、排他的出力、コードprovenance |
| `instrumentation.py`, `telemetry.py` | disposable overlayだけに実時刻/積分回数/物体/EEF/host計測を追加 |
| `cpu_physics.py` | F1/F2のCPU実験。実際のmj_step、重力状態、固定Action再生 |
| `run_stage_f.py`, `baseline_f3.json` | F3/F4/F5計画・明示的実行、過去校正/モデル条件の固定 |
| `audit_logs.py` | Stage E/F CSVの独立再監査。元ログへ書き込まない |
| `analyze_logs.py`, `plot_cpu.py` | task等重み集計、ペア反転、軌跡/時計/性能のCSV・JSON・SVG・PNG |
| `preflight.py`, `tests/` | 実MuJoCo、既存Stage E/queue/競合対策、改ざん検出、plot入出力のCPU検証 |
| `requirements-cpu.lock` | 別CPU venv用の全依存バージョン・配布物hash固定 |

Stage E基準は `75b275b9c0a0aab91de6601b11f77658b3af4c75`。
評価元は `d1a5db35551d73de2f4b147588d287c25998fe11`、モデルサーバーfeatureは
`f2736064dc7266d1e805b8567661f8ec932073aa`。
元controller・runner・compile thread adapter・GPU requeue・NVMLを読み、保護された元ファイルへ書き込まない。
source SHAが違う場合は黙って別版を使わず停止する。

計測は `sim.step()` を一時的に包み、実際にモデル刻みだけtimeが進んだ呼出しを数える。
MuJoCo内部のRK4評価回数等ではなく、2msモデル刻みを進めたmj_step呼出し回数である。
位置・速度は元dataを変更せず、別のMjDataへ状態をコピーしてforwardした境界値を取る。
nativeセンサ値と別途ラベル付けし、CameraSamplerの位相を変更しない。
telemetryのhost計算負荷は増えるため、host時間は過去の軽量ログと同じ速度測定として比較しない。
固定RTT対照では、この負荷を仮想推論時間に加えない。

## 1. 新規worktree・CPU専用venv

研究室で使う既存cloneの実パスを `SOURCE` に設定する。checkout/reset/venv再作成をしない。
以下のfetch/worktree作成自体はGPUを使わない。

```bash
BASE="$HOME/vla-reproduction"
SOURCE="$BASE/vla-reproduction-h100-port"  # 実際の既存cloneのパスへ変更
BRANCH=experiments/h100-stage-f-physical-time-20261126
git -C "$SOURCE" fetch origin "$BRANCH"
F_SHA="$(git -C "$SOURCE" rev-parse FETCH_HEAD)"
F_DIR="$BASE/stage-f-${F_SHA:0:12}"
git -C "$SOURCE" worktree add --detach "$F_DIR" "$F_SHA"
F="$F_DIR/experiments/h100-stage-f"

# 同名がある場合は停止。再利用するならcommit/lock一致を確認し、再作成しない
CPU_ENV="$BASE/.venv-stage-f-cpu-${F_SHA:0:12}"
if [ -e "$CPU_ENV" ]; then
  echo 'CPU venv exists: verify before reuse'; false
else
  python3 -m venv "$CPU_ENV"
  "$CPU_ENV/bin/python" -m pip install --require-hashes --only-binary=:all: \
    -r "$F/requirements-cpu.lock"
fi
CPU_PY="$CPU_ENV/bin/python"
"$CPU_PY" -m pip check
export CUDA_VISIBLE_DEVICES=-1
export MUJOCO_GL=disable
export MPLCONFIGDIR="${TMPDIR:-/tmp}/stage-f-mpl-$USER"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/stage-f-cache-$USER"
```

ロックはPython 3.10用。model/simulatorの既存venvとは分離する。
ドライバ、CUDA Toolkit、システムPython、OSパッケージを変更しない。sudoは使わない。

## 2. CPU preflight・F1/F2・グラフ

```bash
RUN_ID="$(date +%Y%m%d-%H%M%S)-$$"
"$CPU_PY" "$F/preflight.py" --full \
  --output-dir "$BASE/h100-runs/stage-f-preflight-$RUN_ID"

CPU_OUT="$BASE/h100-runs/stage-f-cpu-$RUN_ID"
"$CPU_PY" "$F/cpu_physics.py" --stage both --policy-steps 24 --output-dir "$CPU_OUT"
"$CPU_PY" "$F/plot_cpu.py" "$CPU_OUT" --output-dir "$CPU_OUT-figures"
```

renderer・LIBERO assets・GPU・モデルdownloadは不要。画像はsyntheticであり、Pandaの代わりにscalar位置servoを使う。
ただし自由落下/等速物体は本物のMuJoCo状態であり、Stage Eのgrid/slot_steps/ActionQueue/hold制御を再利用する。
F1は540slot、F2は162再生case（policy budget 24）を記録する。
同一Action indexの軌跡不変性について、成立する条件もStallで破れる反例も `replay_invariance.csv` へ保存する。

主な出力：`free_motion.csv`, `replay_episodes.csv`, `replay_slots.csv`, `replay_requests.csv`,
`replay_invariance.csv`, `provenance.json`。グラフは別の新規ディレクトリへSVG/PNGで保存する。
CPU固定Action結果をSRへ変換する分析は拒否する。

## 3. 既存ログのF0再監査

過去100episodeのarchiveを**別フォルダへ展開したコピー**で実行する。
今回のクラウド作業では元archive本体を取得していないので、再監査済みとは報告しない。

```bash
REFERENCE="$BASE/h100-runs/physics-main-20261125-215247"
"$CPU_PY" "$F/audit_logs.py" "$REFERENCE" \
  --output-dir "$BASE/h100-runs/stage-f-audit-archive-$RUN_ID"
```

実際の物理増分は `physics_end_s - physics_start_s`、scheduler増分はslot境界差から独立に再計算する。
Step数だけから物理時刻を合成しない。新ログはraw MuJoCo時刻・実際の積分回数も照合する。
旧ログに実測積分回数がなければ未知値を保ち、timeからの推定値を別列へ出す。
入力hashを読み取り前後で照合するので、進行中のログではなく保存済みコピーを使う。

推論readyがslot内部なら物理ready時刻は空値のまま保存する。
物理capture境界、名目schedulerセンサ位相、正確に観測した境界、上下界を区別する。
既存ログに存在しないhost/EEF orientation/速度/物体状態は過去へさかのぼって補完しない。

## 4. GPUを使わないF3/F4/F5 Dry Run

既存のd1a5db3/f273606 worktreeを変数に指定する。
それがなければ `git worktree add --detach` で別の新規場所へ作成する。F_DIR自体を評価元/featureへ指定しない。

```bash
EVAL_REPO="$BASE/h100-evaluator-d1a5db3"
FEATURE_DIR="$BASE/h100-feature-f273606"
# 未作成の場合だけ：
# git -C "$SOURCE" worktree add --detach "$EVAL_REPO" d1a5db35551d73de2f4b147588d287c25998fe11
# git -C "$SOURCE" worktree add --detach "$FEATURE_DIR" f2736064dc7266d1e805b8567661f8ec932073aa

for STAGE in F3 F4 F5; do
  "$CPU_PY" "$F/run_stage_f.py" --stage "$STAGE" \
    --repo "$EVAL_REPO" --feature-dir "$FEATURE_DIR" --base-directory "$BASE" \
    --output-dir "$BASE/h100-runs/stage-${STAGE,,}-$RUN_ID" --dry-run
 done
```

デフォルトもDry Runであり、planをstdoutへ表示するだけ。GPU照会・出力作成・起動をしない。
F3は60、F4は270、F5は90episode（10trial時）。`--trials 1` はSmoke用に6/27/9episodeへ縮小する。
F3の正式対照は10trial。Smokeは正式なペア測定と分ける。
F5の `--budget policy` は同じ90episodeをpolicy budgetで実行し、`--budget both` は別条件として180episodeになる。
control数、policy数、Stall数、safety cap終了を別々に記録する。
F4で表示RTTから計算したEq.(5)を使う比較は `--period-source eq5` として別出力にする。

## 5. GPU0が空き、利用許可を確認した後だけ実行

**現在のGPU0本測定には触れない。GPU1を使わない。こちらでは以下を実行していない。**
許可後にGPU0が空いたこと、EGL device対応、既存ポート8000が自分以外に使われていないことを確認する。
元Stage Eの単一GPU/UUID/idle/PID確認・競合時の自身のprocess解放・保存・再試行を引き継ぐ。
他人のPIDをkillしない。idle windowを無効化するオプションはStage Fでは渡さない。

```bash
export CUDA_VISIBLE_DEVICES=0
export H100_GPU_AUTHORIZED=YES
# モデルとsimulatorのGL設定は元Sweepがそれぞれ明示する

# まずSmoke：6episode。出力は新規
SMOKE="$BASE/h100-runs/stage-f3-smoke-$RUN_ID"
"$CPU_PY" "$F/run_stage_f.py" --stage F3 --trials 1 \
  --repo "$EVAL_REPO" --feature-dir "$FEATURE_DIR" --base-directory "$BASE" \
  --output-dir "$SMOKE" --execute --gpu-authorized
```

F3は実行前に既存manifestのSHA/model ID/revisionと、モデルvenvのTorch、simulator venvのMuJoCo/robosuiteのバージョンを提供されたarchive条件と照合する。
違えばGPU処理へ進まない。checkpoint downloadやvenv修復を暗黙に行わない。
source SHA一致だけで初期画像まで同じとは認定せず、測定後のペア監査で確認する。

tmuxで正式測定（新しいsessionに入って同じ変数を設定してから実行）:

```bash
tmux new-session -s stage-f3
# tmux内で上記BASE/F/CPU_PY/EVAL_REPO/FEATURE_DIRを設定する
# 現在のGPU0測定が終了し、正式な割当を確認した後のみ：
export CUDA_VISIBLE_DEVICES=0
export H100_GPU_AUTHORIZED=YES
set -o pipefail
RUN="$BASE/h100-runs/stage-f3-$(date +%Y%m%d-%H%M%S)-$$"
test ! -e "$RUN" && test ! -e "$RUN.runner.log" && \
"$CPU_PY" "$F/run_stage_f.py" --stage F3 --trials 10 \
  --repo "$EVAL_REPO" --feature-dir "$FEATURE_DIR" --base-directory "$BASE" \
  --output-dir "$RUN" --execute --gpu-authorized 2>&1 | tee "$RUN.runner.log"
# detach: Ctrl-b d
```

F4/F5も同じ形式で `--stage F4` / `--stage F5` と新しいRUN名を使い、まず `--trials 1` のSmokeを分ける。
F4/F5は最初compile OFF・fixed RTT・NVML OFF。任意の `--nvml-energy on --episode-energy on` は
ピン留めNVML bindingを**新しい監視venv**へ導入してから明示的に使う。既存環境へ追加しない。
その電力はH100 boardのhost-wall値で、RTX/Thor/Orinの電力ではない。F3ではNVML ONを拒否する。
F5の `--latency measured` はH100実測RTTの別条件（3仮想platformの代わりに1条件）であり、固定RTTと混ぜない。
この場合、新しい同期RTTmaxは未校正なので `shared_rtt_max_ms` はnullとする。
元runnerの不要な同期校正を省略するためだけの既知の参考値は別名で記録し、仮想遅延には使わない。

監視と回収:

```bash
tmux capture-pane -pt stage-f3 -S -40
# 今回のRUNだけを調べる。過去のlatestポインタは使わない
find "$RUN" -name progress.jsonl -print
cat "$RUN/stage_f_result.json"
du -sh "$RUN"
# 保存後、archiveファイルも新規名だけにする
test ! -e "$RUN.tar.gz" && tar -C "$(dirname "$RUN")" -czf "$RUN.tar.gz" "$(basename "$RUN")"
# 自分の端末で：scp <研究室SSHホスト>:<RUNの絶対パス>.tar.gz .
```

snapshotのraw telemetry（qpos/qvel/全対象物体）でログ容量が増える。Smokeの `du` とNFS quotaを確認してから270episodeへ進む。
CPU rawログでも約十数MiBになる。モデル重みを新規コピーする必要はない。

## 6. 測定後の独立監査・集計・ペア反転

```bash
# GPU0不要。保存済みRUNに対して実施する
export CUDA_VISIBLE_DEVICES=-1
"$CPU_PY" "$F/analyze_logs.py" "$RUN" --output-dir "$RUN-analysis" \
  --reference "$BASE/h100-runs/physics-main-20261125-215247"
```

`--reference` はF3用。F4/F5は省略する。
`summary.csv/json` はtaskを等重みとし、成功時間は成功episodeだけをtask内/間平均する。
成功taskのcoverageと、成功episodeがないため未定義の値を保存する。未測定値は空値/null。
`paired_flips.csv` はtrial、初期state/image/observation/chunk hash、開始qpos/qvel/EEF差と成功反転を保存する。
全trialが一致しなければペア因果解釈をvalidatedとせず、分析出力を残して非0終了する。

グラフ：scheduler vs physical、同じscheduler/physical/Action indexのEEF軌跡、対象物体の境界軌跡、
Overlap vs SR/staleness、RTT vs時計比、platform条件 vs SR/Action数/成功時間、Stall率/物理進行量。
軌跡図は**全条件それぞれの最初の保存trial**を表示し、選択を `trajectory_selection.csv` に記録する。
全trialは元CSVとペア表へ保持する。Fig.12の数値を推測して重ねず、Task 0とShort群の差を明示する。

## 現時点の判定

コード・CPUで検証できる時計効果と、実Pandaの性能、論文著者の実装を分ける。
研究室H100のF3/F4/F5は未実施。過去100episode rawログの再監査も未実施。
CPU実験・自動テスト結果は [CPU検証報告](reports/CPU_RESULTS_JA.md) とCI artifactを確認する。
原論文の方式を特定した、またはBeyond LLM全体の十分な再現を完了した、とは主張しない。
