# beyond_eval — OpenVLA-OFT × LIBERO 実時間進行型の同期／非同期制御

**位置付け：研究用プロトタイプ。** Beyond LLM Serving 論文のシステム全体を忠実に複製したものではありません。既存の成功済み `test_oft.py` や公式コードを変更せず、新規の評価スクリプトを追加します。

## フォルダ構成

```text
openvla-oft/
  beyond_eval/
    __init__.py
    run_benchmark.py       # コマンド引数、学習済みモデル、10タスク評価、CSV
    inference_worker.py    # 1スレッドのVLA推論処理（MuJoCoには触らない）
    policy_types.py        # 推論結果データ型
    action_queue.py        # 同期／非同期の行動チャンク管理
    mujoco_controller.py   # 時間進行、ロボット制御、動画、計測
    tests/
      test_action_queue.py
    README.md
```

## 実行前の準備

ファイル一式を OpenVLA-OFT のルート (`~/vla-reproduction/openvla-oft`) に配置します。

```bash
cd ~/vla-reproduction/openvla-oft
source ~/vla-reproduction/.venv-oft/bin/activate
export HF_HOME=$HOME/vla-reproduction/hf-cache
export MUJOCO_GL=osmesa
```

追加の `pip install` は原則不要です。以前に `test_oft.py` が動作した `.venv-oft` を使います。

## GPUを使わずにキューのロジックをテスト

```bash
python -m unittest discover -s beyond_eval/tests -v
python -m beyond_eval.run_benchmark --help
```

## 最初は1タスクを試す

```bash
# 実時間進行型「同期」：キューが空になって初めて次の推論を発行
python -m beyond_eval.run_benchmark --mode sync --task-id 0 --trials 1 --control-period-ms 50

# 非同期：残り行動が ceil(8 × 0.10) = 1 個で次の推論を発行
python -m beyond_eval.run_benchmark --mode async --overlap 0.10 --task-id 0 --trials 1 --control-period-ms 50
```

## 10タスクを実行してMP4出力

```bash
python -m beyond_eval.run_benchmark --mode sync --num-tasks 10 --trials 1 --control-period-ms 50
python -m beyond_eval.run_benchmark --mode async --overlap 0.10 --num-tasks 10 --trials 1 --control-period-ms 50
```

各コマンドでモデルロードを1回行い、10タスクに使い回します。

`--overlap 0.25` / `--overlap 0.50` や `--control-period-ms 100` に変更可能です。動画による性能測定ノイズを減らすには `--no-save-video` とします。

論文の式(5)によって周期を計算する場合は、同期測定から得た **実際のRTTmax** を使います。

```bash
python -m beyond_eval.run_benchmark --mode async --overlap 0.10 --rtt-max-ms 800 --task-id 0
```

式は `control_period_ms = 1.5 * RTTmax_ms / ceil(chunk_size * overlap)` です。`--rtt-max-ms` は外部からの指定値で、ソフトが自動的にRTTmaxを推定するわけではありません。初回推論1141.9msをそのままRTTmaxとして使用しないでください。

**同期／非同期スケジューリングのみを公平に比較する場合は、両モードで同じ `--control-period-ms` を指定してください。**

## 保存ファイル

`beyond_eval/results/<日付>_<mode>_p.../` 以下に、

- `configuration.json` — 実験設定
- `episodes.csv` — 成功、物理ステップ、シミュレーション／実時間、推論待機、deadline miss
- `inference_requests.csv` — 各推論の実行時間、観測取得から結果完成までの時間
- `action_trace.csv` — 各行動タイミングの policy/hold と観測の古さ（staleness）
- `videos/taskNN_trialNN.mp4` — 推論中の待機動作も含めて録画した動画

を出力します。動画のMP4圧縮はエピソードの**後**に行い、実時間制御ループの負荷から分離します。動画のFPSはMuJoCo側の更新周波数に合わせるため、deadline missがある場合、動画再生時間は実際の経過時間と必ずしも一致しません。

## 動作原理

- 物理時間は `env.env.control_timestep` (標準20Hz、50ms) を基準に、実時間に合わせて `env.step()` します。処理が遅れた場合は実行期限の超過を記録します（OSのリアルタイム保証はありません）。
- 行動は `--control-period-ms` に1回適用します。物理更新の間には**ゼロの手先移動量**を与え、グリッパーの最後の命令だけ維持します。推論遅延時もこの命令でシミュレーションを進めます。
- `sync`: 現在の8行動を実行した後に、次の観測を取得し推論します。結果を待つ間もMuJoCoは進み続けます。
- `async`: 残り `ceil(K*p)` ステップとなったら現在の観測をコピーして推論します。次の結果が早く届いた場合は現在のチャンクの完了まで保持します。遅れた場合は結果が届くまで待機命令を出します。
- MuJoCo/OSMesaにはメインスレッドからしかアクセスしません。ワーカースレッドはコピーされた観測データを使ってGPU推論のみ行います。
- 公式の `prepare_observation`、`process_action`、`get_action` を使うため、画像向き・入力状態・グリッパー変換は公式と同じ方法です。

## 限界と評価時の注意

1. **公式のBeyond論文を完全再現していません。** 論文はWebSocketを介したシミュレータとモデルサーバの構成です。本実装は同じPCの1プロセスで、別スレッドによってGPU推論とMuJoCoを並行させています。通信時間、DVFS、遠隔環境は含みません。
2. この `hold` は**移動ゼロのOSC命令**という近似で、モーターの実際の保持制御や論文実装と同一とは限りません。センサー／モーター遅延や外乱も別途モデル化が必要です。
3. PyTorch推論、MuJoCo物理計算、CPUのOSMesaレンダリングが同時に動作するため、実時間周期を守れない場合があります。`missed_physics_deadlines` と `max_deadline_lateness_ms` を必ず確認してください。期限違反が多い結果を「実時間成功率」とは呼べません。
4. `env.step()` の制御周波数（標準20Hz）が物理更新の最小単位です。指定する `--control-period-ms` はこれ以上とし、行動開始は最も近い次の物理ステップに量子化されます。
5. `--max-steps` は**物理ステップ数**の上限です。推論待機や周期の変更で、公式の「最大220アクション」とは操作回数が異なり得ます。試行時間、アクション数、停止回数を併記してください。
6. 4bit量子化RTX4070 SUPERでの結果を、論文の非量子化RTX4090結果と同条件としては比較できません。
7. 動画撮影自体（毎物理ステップの画像コピー）には軽い負荷があります。純粋な性能測定では `--no-save-video` を使い、必要時だけ動画を撮影してください。
8. 現状の `sync` は実時間物理更新を止めずに推論を同期する設計です。公式のLIBEROデフォルト評価（推論中は物理時間停止）とは区別してください。

成功率を比較する際は、同じタスクと初期状態を使い、複数の試行・実時間deadline miss・観測の古さを併せて解析してください。

## 2026-10-28 再現監査後の更新（v2）

今回の修正は**学習済み重みや実行するアクション自体は変更しません**。旧`results/`の値も変更しません。

### 修正点

1. `overlap_sweep.py`に`--calibrate-from-sync-dir`を追加。同期測定の**各エピソード最大観測→推論完了RTT**を出し、それらの平均値を`RTTmax`として、各Overlapについて論文 Eq.(5) の`Δt = 1.5 * RTTmax / ceil(K * p)`を適用します。ローカル推論RTTなのでWebSocket送受信は含まない点に注意。
2. `mujoco_controller.py`の`max_action_steps`の上限を、MuJoCo更新tickではなく**制御機会**の回数で判定するよう修正。`Δt > env.control_timestep`でも、元のLIBERO評価と同じ数だけ操作機会を持てるようにします。50ms固定・50ms環境では旧コードと同じ上限です。
3. 旧`action_trace.csv`では`wall_time_s`が行動準備前の時刻でした。今回は実際の送出直前に近い時刻でStalenessを記録し直しています。旧CSVは変更されません。
4. 新しい`episodes.csv`には`mean_env_step_ms`, `p95_env_step_ms`, `mean_observation_prepare_ms`, `mean_video_frame_capture_ms`, `mean_wall_physics_tick_ms`, `mean_wall_control_interval_ms`, `mean_sim_control_interval_ms`, `env_step_exceeds_physics_tick_pct`, `real_time_factor`などを追加。WSL/OSMesa/robosuiteによる遅延箇所を切り分けます。
5. 集計の`deadline_miss_rate_pct`の分母をMuJoCo更新回数`physics_steps`に修正しました。制御周期が50msから変化しても成立します。新設の`actual_control_interval_ms_mean`と`realized_control_interval_sim_ms_mean`は、制御機会ごとの壁時計・シミュレーション時刻間隔を示します。旧`actual_step_interval_ms_mean`は後方互換用です。

### 作業順序（RTX 4070 SUPERで実行）

```bash
cd ~/vla-reproduction/openvla-oft
source ~/vla-reproduction/.venv-oft/bin/activate
export HF_HOME=$HOME/vla-reproduction/hf-cache
export MUJOCO_GL=osmesa
python -m unittest discover -s beyond_eval/tests -v

# フェーズ1: 小さな同期pilot。動画なし、推論・env.step等の時間を確認。
python -m beyond_eval.run_benchmark \
    --mode sync --task-id 0 --trials 1 --no-save-video \
    --output-dir beyond_eval/results/v2_sync_pilot

# フェーズ2: RTT校正に使う同期ベースライン（まず10 tasks x 10 trials）。
python -m beyond_eval.run_benchmark \
    --mode sync --num-tasks 10 --trials 10 --seed 42 --no-save-video \
    --output-dir beyond_eval/results/v2_sync_baseline

# フェーズ3: 上記の測定RTTmaxから各Overlapの制御周期を自動決定。
python overlap_sweep.py \
    --overlaps 0.10 0.25 0.50 --trials 10 --num-tasks 10 --seed 42 \
    --calibrate-from-sync-dir beyond_eval/results/v2_sync_baseline \
    --no-save-video \
    --output-root beyond_eval/results/v2_paper_period_sweep
```

**実験前のゲート条件：** `v2_sync_pilot/episodes.csv`の`real_time_factor`と`mean_env_step_ms`を最優先で確認してください。実時間倍率が依然0.4前後なら、同時にWebSocket化やタスク数拡大をするのではなく、先にMuJoCo/OSMesa/CPUボトルネックを調べます。ペースが守れない状況では`Δt`を設定するだけで論文の制御条件を再現したとは言えません。

**比較上の注意：** `--calibrate-from-sync-dir`は論文手順に沿う**周期決定ルール**を再現するだけです。論文はGPU RTX4090/CUDA 13.1とtorch.compileを利用し、クライアントとモデルサーバをWebSocket接続しています。現状のRTX4070 SUPER・4bit・ローカルスレッドはそのままなので、数値一致は期待しないでください。論文に合わせる30試行×40タスクと電力計測・通信の再現は、実時間性と観測→実行の意味づけを検証してから進めます。

## 2026-11-05 時間仕様の分離と再現性監査（Stage 4）

この追加実装では、**論文に記載されていない内部MuJoCo更新・Hold方法を、著者仕様として決めつけない**方針を採用します。論文のFigure 11/式(5)はAction Queueの構造と周期計算を示す一方、`env.step()`の頻度、デルタアクション保持方法、終了条件を明記していません。

| `--timeline` | Actionの時計 | `env.step()`の頻度 | 実験上の意味 |
|---|---|---|---|
| `sim_continuous` | MuJoCoの仮想時間 | envの50ms刻み相当で連続実行 | 既存実装互換。実壁時計でAction周期が遅れても続行 |
| `wall_continuous` | 壁時計の実時間 | envの50ms刻み相当を維持するよう試行 | 壁時計でAction周期を管理。envが遅いと制御機会を取り逃がす |
| `wall_action_only` | 壁時計の実時間 | **Action発行ごとに1回のみ** | 公式OpenVLA-OFTの1 Action/1 stepに近いが、命令間に仮想時間が停止（論文と同じとは未確認） |

追加オプション：
- `--hold-between {zero_delta,repeat_last}`: 連続方式でActionのない中間tickに何を入れるか。**repeat_lastはデルタ移動を繰り返すので本番推奨ではなくアブレーション専用**。
- `--hold-stall {zero_delta,repeat_last}`: 次のChunk待ち中の動作。0デルタでも内部OSC制御が働くため、力学的な完全停止ではありません。
- `--step-budget {control,env}`: `--max-steps` をAction制御機会数で制限するか、環境更新数で制限するか。前者がStage 2のデフォルト。公式評価の`env.step()`上限との比較では後者も試してください。
- `--checkpoint`: `overlap_sweep.py`でもsuite一致のOpenVLA-OFTチェックポイントを明示可能。ただし**異なるモデルアーキテクチャ（GR00T等）を直接読み込む機能ではありません**。

すべての方式で推論は`ThreadPoolExecutor`によるローカル同一プロセス実行です。論文のWebSocketクライアント/サーバ構成を実装したものではなく、RTTはローカル観測時刻から推論完了までの**近似値**です。

### まず実施する最小動作確認（各1エピソード）

```bash
cd ~/vla-reproduction/openvla-oft
source ~/vla-reproduction/.venv-oft/bin/activate
export HF_HOME=$HOME/vla-reproduction/hf-cache
export MUJOCO_GL=osmesa
python -m unittest discover -s beyond_eval/tests -v

for mode in sim_continuous wall_continuous wall_action_only; do
    python -m beyond_eval.run_benchmark --mode sync --timeline "$mode" \
        --task-id 0 --trials 1 --control-period-ms 300 \
        --max-steps 30 --no-save-video \
        --output-dir "beyond_eval/results/stage4_pilot_${mode}"
done
```

比較すべき列：`timeline`, `physics_steps`, `control_opportunities`, `interstitial_hold_ticks`, `missed_control_slots`, `mean_wall_control_interval_ms`, `mean_sim_control_interval_ms`, `mean_action_deadline_lateness_ms`, `real_time_factor`, `mean_env_step_ms`。**論文そのものの評価に300msを用いるのではなく、ここでは動作確認のため固定しています。**

### 論文Eq.(5)を用いた実験（候補方式ごとに同期RTTを再計測）

```bash
# 例: wall_action_only。まずpilot結果で安全に動くと確認した後。
python -m beyond_eval.run_benchmark \
  --mode sync --timeline wall_action_only --suite libero_spatial \
  --num-tasks 10 --trials 10 --seed 42 --no-save-video \
  --output-dir beyond_eval/results/stage4_sync_action_only

python overlap_sweep.py \
  --timeline wall_action_only --overlaps 0.10 0.25 0.50 \
  --suite libero_spatial --trials 10 --num-tasks 10 --seed 42 \
  --calibrate-from-sync-dir beyond_eval/results/stage4_sync_action_only \
  --no-save-video --output-root beyond_eval/results/stage4_sweep_action_only

python -m beyond_eval.evaluate_reproduction \
  beyond_eval/results/stage4_sweep_action_only/overlap_* \
  --calibration-dir beyond_eval/results/stage4_sync_action_only \
  --min-trials 10 --output-dir beyond_eval/results/stage4_sweep_action_only/audit
```

目標の30試行/タスクに上げるのは、上記のpilotでステップ数・時間関係・CSV一貫性を確認した後です。各実験は別の`--output-dir`に保存し、過去CSVを上書きしないでください。今の`overlap_sweep.py`は1スイートずつ処理します。

### 再現の合格範囲と判定基準（研究上の目安、原論文のSLOではない）

1. **構造妥当性**: Offlineテスト全件成功。Action QueueのFIFO/Overlap閾値、観測→推論→Actionのログ整合、タイムスタンプ単調性、7次元Actionの検査を通過。
2. **周期校正**: 同期RTTの各エピソード最大値を平均してEq.(5)に入力。`Δt`の式による計算誤差2%以内。RTX4070Sの数値をTable 7の4090値に無理に合わせない。
3. **実行周期**: 壁時計でAction実行する候補について、実測Action間隔の平均絶対誤差を設定周期の20%以内とすることを暫定基準にする。これは**研究者が設定した許容範囲**であり論文の保証値ではない。
4. **統計**: 10/25/50%の3条件、同じsuite/初期状態/seed/チェックポイント、原論文と同じタスク等重み集計。pilot 10試行/タスク、確認実験30試行/タスク。タスクごとの成功率も掲載。
5. **現象の再現**: Overlap増大に伴う成功率・観測Staleness・Episode時間の変化を検証（単調増減を**絶対条件にはしない**。ばらつきや停止条件の違いを併記）。CUDA電力計測がない場合は3-way energy tradeoffの再現とは呼ばない。
6. **不可避の差**: 4090/Thor/Orin、WebSocket、量子化・compile、他の3モデルを含む43,200試行すべての**原著者との数値完全一致・システム全体再現は主張しない**。まずは「単一GPUのSection 5閉ループ挙動の部分再現」と位置づける。

**特に重要:** 壁時計同期でAction周期を達成できても、`real_time_factor < 1`の連続方式ならMuJoCoの仮想世界は実時間より遅れており、そのまま実ロボット並みのエンドツーエンド実時間再現とは見なせません。一方`wall_action_only`は待ち時間中に仮想時間を進めないため、論文の連続物理環境と一致するとは限りません。両者は独立にレポートしてください。
