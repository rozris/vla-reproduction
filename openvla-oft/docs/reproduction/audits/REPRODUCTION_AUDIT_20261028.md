# Beyond LLM Serving: LIBERO/MuJoCo再現監査と次段階（2026-10-28）

## 対象と制約

- 提供された `openvla-oft.zip` の既存`beyond_eval/`、`overlap_sweep.py`、2026-10-26の400 episodeに対応するCSVを監査。
- 論文：Jung et al., *Beyond LLM Serving: Characterizing Vision-Language-Action Workloads for Embodied AI System Design*, arXiv:2610.05062, ASPLOS'27 accepted. https://arxiv.org/abs/2610.05062
- 現在の再現環境（過去の作業記録）：Windows 11 / WSL2 Ubuntu 22.04、Ryzen 7 7800X3D、RTX 4070 SUPER 12GB、RAM 64GB、MuJoCo 3.3.2、robosuite 1.4.1、OpenVLA-OFT 7B、LIBERO-Spatial fine-tunedモデルの4bit量子化。
- ユーザーの担当範囲：閉ループシミュレーション／評価環境の再現。VLA学習やGPU変更は行わない。

## 監査判定

| 項目 | 進捗 | 根拠・残課題 |
|---|---|---|
| OpenVLA-OFT学習済み推論 | 実装・実行済 | `beyond_eval/inference_worker.py`; 4bitモデル、8×7行動。論文のコンパイル条件とは違う |
| LIBERO/MuJoCo閉ループ | 実装・実行済 | `mujoco_controller.py`; `env.step`を進め、定期的にロボット命令を入力 |
| sync/async ActionQueue | 単体試験済 | `action_queue.py`; 完了済chunkをFIFOで使い切り次chunkを採用 |
| Overlapトリガー | 実装・試験済 | 残数が`ceil(8×p)`以下で推論依頼。p=0.10/0.25/0.50で閾値1/2/4 |
| 400エピソード計測 | 実行済 | 10 tasks×10 trials×4 Overlap条件 |
| 論文式でのΔt自動校正 | 今回実装（GPU未検証） | `calibration.py`＋`overlap_sweep.py --calibrate-from-sync-dir`; CPU単体テスト通過 |
| 最大ステップ定義 | 今回修正（GPU未検証） | 旧コードは物理更新数。新コードはpolicy/holdを問わず制御機会数 |
| env.step処理時間の分解 | 今回実装（GPU未検証） | `episodes.csv`の新カラム。GPU実測はこれから |
| 実時間ペーシング | 未達 | 過去の実時間倍率RTF約0.40、tick deadline miss約99% |
| WebSocketクライアント／サーバ | 未再現 | ローカル同一プロセスの単一推論スレッド |
| WebSocketの往復遅延・センサ／モータ遅延 | 未再現 | 現在の`RTTmax`はローカル観測→推論完了のproxy |
| energy / DVFS / Roofline | 未再現 | NVML・NCU・GPU周波数設定は未導入 |
| LIBERO-10/Goal/Object追加 | 未検証 | CLIでsuite変更可能だが各々に適切なcheckpointが必要 |
| 動的外乱や双腕・ヒューマノイド | 将来の拡張 | 原論文の同一条件再現とは分離して実施 |

## 旧実測結果（変更前のCSVから再計算）

| overlap | 成功 | 推論時間平均ms | Staleness平均ms | Stall率% | RTF | 物理tickのdeadline miss率% |
|---|---:|---:|---:|---:|---:|---:|
| 0.10 | 96/100 | 260.95 | 705.88 | 14.84 | 0.420 | 99.25 |
| 0.25 | 85/100 | 277.00 | 747.72 | 4.78 | 0.396 | 99.30 |
| 0.50 | 23/100 | 279.33 | 938.14 | 1.17 | 0.405 | 99.52 |
| 0.75 | 7/100 | 273.79 | 1138.66 | 1.10 | 0.419 | 99.54 |

- 50msの物理tickに対して、1tickに平均約120–126msを要していた。動画無し3エピソードでもRTF約0.398。
- `physics_step_ms=50ms`, `control_period_requested_ms=50ms`は**設定値**。実時間の動作周波数を意味しない。
- 旧`action_trace.csv`のStalenessは`env.step`に入る前かつコマンド加工前の壁時計で計算しており、実行時刻の過小評価余地がある。
- 旧計測の`overlap=0.75`は原論文の主スイープ集合`{0.10,0.25,0.50}`外。比較の参考としてのみ維持。
- 高overlapで成功率が減る傾向は観察できるが、原論文と同じ閉ループ時間条件で測った成功率とはいえない。

## 論文との相違を特定

原論文はaction chunk `K=8`のOpenVLA-OFTについて（RTX4090実験）、同期時のepisode最大往復遅延をepisodeごとに取り平均した`RTTmax=148.7ms`から`Δt = 1.5 RTTmax / ceil(Kp)`を計算し、制御周期として p=10%:223.0ms、p=25%:111.5ms、p=50%:55.8ms（Table 7）と報告する。**この数値を4070 SUPERにコピーせず、4070 SUPER上の同期RTTで再校正する。**

ただし、ユーザー側モデルは4bit量子化、`torch.compile`挙動も論文と異なり、かつローカルスレッドで通信転送を含まない。したがって**周期計算ルールの再現**と**システム全体の同一条件再現**を区別する。

## 今回行ったコード修正

- `beyond_eval/calibration.py`新設（式(5)と同期RTTmax集計）。
- `overlap_sweep.py`に`--calibrate-from-sync-dir`等を追加、各overlapで異なる`--control-period-ms`を指定可能にし、収集のみと再開時の整合性にも対応。既存400エピソードの再集計を通過。
- `beyond_eval/mujoco_controller.py`で`--max-steps`を制御機会単位に変更、観測作成・env.step・画像コピー時間、実時間倍率、壁時計/シミュレーション制御間隔を記録。Action Staleness計測時刻をコマンド送出直前へ修正。
- `beyond_eval/run_benchmark.py`でCLI説明と新測定値の簡易表示を追加。
- 既存ActionQueue動作は変更せず、オフラインテスト7件を通過（GPUモデルを使用した新コード実走は未実施）。

## 優先して進める手順と完了判定

**P0 | 実時間性診断**：`README.md`のsync pilotを実行。`mean_env_step_ms`、`mean_wall_physics_tick_ms`、`mean_observation_prepare_ms`からボトルネックを特定。目標は物理tick50msに対してRTC実効レート20Hz相当、遅延超過率の改善。もしCPU/描画ボトルネックならOSMesaとEGLの比較、解像度/オフスクリーン描画条件、GPU競合、プロセス分離を検証。**画像を必要とするVLAの視覚条件は無断で縮小しない。**

**P1 | 周期校正と妥当性検査**：sync 10タスク×10試行（余裕があれば30試行）でRTTmaxを校正。`--calibrate-from-sync-dir`で10/25/50%のΔtを設定。`mean_sim_control_interval_ms`と`actual_control_interval_ms_mean`の双方を評価して、目標周期（シミュレーション/壁時計）が近いかを検証。

**P2 | 観測時刻→行動実行時刻の正しさ**：同一初期状態・seedでsync/async比較。Staleness `t_execute - t_capture`、推論実行時間、request RTT、hold率、deadline miss率を分離し、予測済みchunkが古くなる箇所をトレース。

**P3 | 原論文の閉ループ構成へ**：異プロセスのWebSocket推論サーバ、行動・観測のメッセージ化、ペイロード転送時間、非同期queue、通信RTTの実装。ネットワーク構成は研究目的に応じローカル別プロセスから検証。

**P4 | 評価の完成**：LIBERO-Goal/Spatial/Object/10合計40タスク、30独立試行/タスク、成功episode→タスクの順序による遅延/エネルギー集計、NVMLによるGPU消費電力と積分energy。RTX 4070 SUPER条件の再現として4090数値との比較の解釈を明記。

**P5 | 論文発展研究**：P0–P4の検証後、LIBERO-Plus・LIBERO-Dynamic・外乱、センサ遅延/アクチュエータ遅延、動作干渉や多アームへ拡張。これは**原論文再現の完了後**の実験群として分離する。

## 未検証の範囲

今回の作業環境にはCUDA対応GPU、学習済み重み、LIBERO、MuJoCoの実行環境がないため、**新コードによる実ロボットシミュレーションは実走未確認**。Linux/RTX4070 SUPER環境でのpilot実行が次の検証ゲート。新旧コードの比較時は同じ条件・seed・画像レンダリング設定・モデル・制御周期・max_steps定義を揃えること。
