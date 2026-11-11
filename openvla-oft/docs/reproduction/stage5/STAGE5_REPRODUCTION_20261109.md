# Stage 5 — Beyond LLM Section 5 / LIBERO+MuJoCo 閉ループ再現

対象: `openvla-oft(1).zip` (2026-11-09)。RTX 4070 SUPER は固定。

## 研究目的と採否

本作業の主張対象は「原著者の全ハードウェア・モデルの絶対値の一致」ではなく、**LIBERO+MuJoCo の観測→推論→Action Queue→ロボット操作の仕組みを説明可能な形で実装し、Overlap を変えたときに成功率・観測 Staleness・速度の関係が原論文の Section 5 と整合すること**。

必ず区別すること：

- **論文に明記:** Action Chunk、`ceil(K*p)` で先読み開始、FIFO、Eq.(5) の制御周期、WebSocket での別ノード通信、各40タスクの4スイートとタスク等重み評価。
- **論文に未記載:** MuJoCo内部の更新頻度、Action間に送るコマンド、終了ステップを何で数えるか。`sim_continuous` / `wall_continuous` / `wall_action_only` は**著者コードとの一致を確認できていない比較条件**。
- **ハード・実装差:** RTX4070S、4bit量子化、ローカルスレッド（WebSocketなし）、torch.compile未確認、OSMesa/EGL等。この差は絶対値の比較制約だが、直ちに実験の失敗を意味しない。

## 今回の変更（従来設定は維持）

| ファイル | 変更 |
|---|---|
| `beyond_eval/observation_sampling.py` (新規) | `all_ticks` / `on_request`。後者はカメラobservableのみ更新を停止、要求の瞬間に再取得し、次の更新まで無効化。MuJoCo物理処理とproprioceptionは通常通り。 |
| `beyond_eval/mujoco_controller.py` | 観測モード切替、カメラ再取得時間・推論要求時のMuJoCo step/Sim timeの記録、オプションの事前推論warmup。 |
| `beyond_eval/run_benchmark.py` | `--observation-mode`、`--warmup-inferences` のCLIと設定出力。 |
| `overlap_sweep.py` | 同2オプションを子プロセスに伝搬。RTT校正用Sync runとの一致検査、resume時の設定照合。 |
| `beyond_eval/evaluate_reproduction.py` | 比較条件の一致検査、Staleness・成功試行時間のタスク別傾向解析を追加。 |
| `beyond_eval/verify_observation_equivalence.py` (新規) | 同じ初期状態・Action列でカメラ更新方式を切り替え、MuJoCo状態・画像・ロボット状態が一致するかを検証。 |
| `beyond_eval/tests/` | カメラobservableと制御ループのGPU不要単体テスト追加。 |

**注意：** `on_request` は最適化アブレーションであり論文に明記された手法ではない。実際のLIBEROで同等性検証に通るまでは、**本評価は `all_ticks` のまま**。

## 適用手順（差分ZIPを使用）

`stage5_timing_observation_patch.zip` の内容は OpenVLA-OFT ルートに相対パス通りに配置すること。Windowsからコピーする場合、ZIP内の `beyond_eval/` をプロジェクトの同名フォルダへ上書きする。

```bash
cd ~/vla-reproduction/openvla-oft
source ~/vla-reproduction/.venv-oft/bin/activate
export HF_HOME=$HOME/vla-reproduction/hf-cache
export MUJOCO_GL=osmesa
python -m unittest discover -s beyond_eval/tests -v
```

### Gate A — カメラ観測の物理・画像同等性（モデル不要）

```bash
python -m beyond_eval.verify_observation_equivalence \
  --suite libero_spatial --task-id 0 --trial 0 \
  --steps 20 --sample-every 4 --resolution 256
```

PASS条件（初期設定）: MuJoCo状態の最大差 <= 1e-7、proprioの最大差 <= 1e-7、画像画素の最大差 <= 1 (uint8)、2カメラのキーに欠損なし。この閾値は診断用暫定値。FAILなら`on_request`は本評価に使用禁止。

重要: Dummy Actionに対するPASSは、動的な把持動作等での一致を**まだ証明しない**。実際のAction Traceでも検証すること。

### Gate B — 単一タスクPilot（制御と画像コスト）

```bash
# 比較対象：完全な既存画像取得
python -m beyond_eval.run_benchmark \
  --mode sync --timeline wall_continuous \
  --observation-mode all_ticks \
  --task-id 0 --trials 1 --max-steps 30 \
  --control-period-ms 300 --no-save-video \
  --output-dir beyond_eval/results/stage5_sync_all_ticks

# Gate A PASSの場合に限り、オンデマンド画像取得
python -m beyond_eval.run_benchmark \
  --mode sync --timeline wall_continuous \
  --observation-mode on_request \
  --task-id 0 --trials 1 --max-steps 30 \
  --control-period-ms 300 --no-save-video \
  --output-dir beyond_eval/results/stage5_sync_on_request
```

確認: `episodes.csv`: `mean_env_step_ms`、`mean_camera_refresh_ms`、`mean_wall_control_interval_ms`、`real_time_factor`、`stalled_control_opportunities`。`inference_requests.csv`: `observation_sim_s`、`observation_physics_step`、`camera_refresh_ms`、`capture_to_finish_ms`。必ず**一度に複数条件を変更しない**こと。

### Gate C — Eq.(5)を使うSync RTT校正（Pilot後）

エピソードの初回推論が長い場合、`--warmup-inferences 1` を**SyncとAsyncで同じ値に設定**する（前処理を計測から除いたことを方法節で明記する）。少なくとも10タスク×10試行で様子を見る。

```bash
python -m beyond_eval.run_benchmark \
  --mode sync --timeline wall_continuous \
  --observation-mode on_request --warmup-inferences 1 \
  --num-tasks 10 --trials 10 --seed 42 --no-save-video \
  --control-period-ms 300 \
  --output-dir beyond_eval/results/stage5_sync_calibration
```

> `on_request` は Gate A/B に通った場合のみ。それ以外は上のコマンド・下のコマンド双方で `all_ticks` に変えること。

各エピソード最大`capture_to_finish_ms`の平均で`RTTmax`を定め、`Delta t = 1.5*RTTmax/ceil(K*p)`（K=8）を用いる。ローカルスレッドRTTなのでWebSocket遅延を含まない。

### Gate D — Overlap 10/25/50%のSweep

```bash
python overlap_sweep.py \
  --overlaps 0.10 0.25 0.50 --trials 10 --num-tasks 10 --seed 42 \
  --timeline wall_continuous --observation-mode on_request --warmup-inferences 1 \
  --calibrate-from-sync-dir beyond_eval/results/stage5_sync_calibration \
  --no-save-video --output-root beyond_eval/results/stage5_eq5_sweep
```

全体10試行で傾向・タイミングが安定すれば30試行に増やす。30試行時の校正は30試行のSync実験から改めて行い、**同じモデル・画像方式・計測設定**を使う。

### Gate E — 再現性監査

```bash
python -m beyond_eval.evaluate_reproduction \
  beyond_eval/results/stage5_eq5_sweep/overlap_0p10 \
  beyond_eval/results/stage5_eq5_sweep/overlap_0p25 \
  beyond_eval/results/stage5_eq5_sweep/overlap_0p50 \
  --calibration-dir beyond_eval/results/stage5_sync_calibration \
  --min-trials 10 --output-dir beyond_eval/results/stage5_audit
```

最低限確認すること：全条件で同一タスク・初期状態・モデル・観測方式・時間モード・Hold方針・終了条件；Eq.(5)の校正；Action Timestampが単調で目標周期と整合；観測時刻からのStaleness；タスク等重み成功率；成功エピソードのタスク等重み所要時間とサンプル数。速度は **成功エピソードの共通タスク** で比較し、条件間の成功タスク集合が異なる場合はその限界も報告。

## 再現成功判定（暫定）

- **機構:** 同期/非同期、FIFOと8-step Chunk、`ceil(K*p)`、結果をキューに入れる時刻、終了条件がテスト・ログで説明可能。
- **時間:** 真の時刻・仮想時刻の違いを記録。`wall_continuous`で著しい期限超過があれば、`on_request`等を検証後に再測定。著者未公開のHold仕様を一致と主張しない。
- **定性傾向:** Overlap上昇に伴う成功率低下・Staleness増加・成功試行の平均所要時間減少を観測。数値単体ではなくタスク別のばらつきと試行数を報告。
- **限界:** 量子化・4070S・非WebSocket・コンパイル条件・観測更新方式・論文で省略された仕様を明記。結果不一致の時は成功/失敗の打切り・RTF・Hold・サンプル数を確認。

従来400試行は成功率96/85/23%（10/25/50%）、平均Staleness706/748/938msで定性的に一致。しかし共通成功タスクの平均実時間は15.57/15.55/18.28秒で **速度改善の傾向は未再現**。旧50ms固定周期のため本評価には用いない。

## 実施済みテストと未実施確認

- この環境でGPU不要の `unittest` **21件成功**、Python構文検査成功、過去400試行の監査コードを実行済み。
- 実際のMuJoCo・LIBERO・RTX4070Sを備えたWSL上での変更版実行、画像/物理状態の同等性判定、Sync校正・Async Sweep **未実施**。

参考原論文: https://arxiv.org/abs/2610.05062
