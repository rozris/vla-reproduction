# Stage 6 — Beyond LLM再現のための仮想時間・計算時間分離

2026-11-09 実装。**Overlap本評価の前にSync Pilotと時刻監査で検証する段階**です。論文で指定されない内部MuJoCo運用は再現仮説として明記します。

## 1. 狙いと実装の限界

- `virtual_event` はロボット世界の時間 (`virtual_episode_sec`) とPCの実行時間 (`host_wall_sec`) を完全に分離します。MuJoCoが遅くても、１回の `env.step` は `control_timestep`（ユーザ環境では50ms）だけ仮想世界を進めます。
- VLAは**実際のGPUで推論し、実測所要時間を仮想時間に投影**します。計測中、ホスト側のMuJoCo処理は一旦停止しますが、仮想世界では未完了の推論結果は利用できず、既存ActionまたはHoldにより物理シミュレーションを進めます。このため、同期・非同期の**仮想的な重なり**を計算できます。GPUとMuJoCoを実ホスト時間で同時実行するベンチマークではありません。
- 推論パイプラインは、`prepare_observation` + workerキュー + GPU推論 + worker.result待ちを実測します。WebSocket通信やモーター応答は現時点では独立モデル化していません。サーバ/クライアント分離によるRTTと同一値ではありません。
- 物理状態の計算を省略したり、単に推論所要時間を `sim_time` に足したりしません。推論中も `env.step()` を必要な回数実行するため、重力・衝突・制御が進みます。
- Actionを適用できるのは `env.control_timestep` 境界のみです。制御周期Δtが50msの整数倍でない場合、次の境界まで最大50ms弱丸めます。`deadline_lateness_ms` に記録します。Δt<50msは不正確になるため、**黙って補正せずエラーで中断**します。

## 2. 変更するパラメータ：`beyond_eval/sim_settings.py`

**今後は、この１ファイルの大文字の値を書き換えて実験条件を調整します。** コマンドラインの明示指定がある場合、そちらが優先されます。

```python
TIMELINE = "virtual_event"
OBSERVATION_MODE = "native_on_request"
CONTROL_PERIOD_MS = 300.0      # Pilot用。論文Eq.(5)で後から校正
SENSOR_LATENCY_MS = 2.0        # 好きな非負の数値に変更可能
EXTRA_TRANSPORT_MS = 0.0       # VLAモデル返信側に追加する仮想通信遅延
HOLD_BETWEEN = "zero_delta"
HOLD_STALL = "zero_delta"
STEP_BUDGET = "control"
WARMUP_INFERENCES = 1
SAVE_VIDEO = False
STABILIZE_STEPS = 10
```

### 「2ms」の厳密な意味

- 実測された元のLIBEROでは、MuJoCoの物理積分刻みは2ms、環境制御ステップは50ms、**通常センサー値は `env.step` 完了の2ms前に取得**されています。
- `SENSOR_LATENCY_MS=2.0` は**センサー取得→VLA側で観測を利用できるまでの仮想遅延**です。元の2msのサンプリング位相と合わせ、既定値では追加待機を発生させません。
- `SENSOR_LATENCY_MS=102.0` とすれば、取得済みの画像/関節値を同じまま、推論で利用できる仮想時刻を**100ms後ろへ**移します。通信遅延モデルとして作用し、Actionの有効時刻・Stalenessに反映されます。
- `SENSOR_LATENCY_MS=0.0` も指定可能ですが、**元のカメラがすでに2ms前にサンプルしている事実は変えられません**。画像は最低2ms古く、観測は `env.step` が終わる時点までは送信できないため、実効年齢は2msです。このクランプは `virtual_effective_sensor_age_at_availability_ms` で確認できます。
- センサーの**撮像自体を0ms/10ms前にずらす**操作や、露光時間・ノイズのモデルは、この変数では変わりません。それらは次段階の別パラメータです。MuJoCoの2ms物理積分刻みは変更しません。

### 内部時刻式

各観測について：

```
t_sample = env_step_end_virtual - native_model_timestep  # 実測に基づく2ms位相
t_available = max(env_step_end_virtual, t_sample + SENSOR_LATENCY_MS / 1000)
measured_pipeline = measured(preprocess + local inference request-to-result)
t_prediction_ready = t_available + measured_pipeline + EXTRA_TRANSPORT_MS / 1000
```

**受信済みであっても、`virtual_time >= t_prediction_ready` になるまで新しいChunkを使用できません。** Task時間には推論と動作が重複している区間を2度足しません。

## 3. インストールとテスト

ダウンロードしたパッチZIPは**リポジトリルート**に展開します。ファイルは `beyond_eval/...` 等の相対パスになっています。事前に既存コードをバックアップしてください。

```bash
cd ~/vla-reproduction/openvla-oft
source ~/vla-reproduction/.venv-oft/bin/activate
export HF_HOME=$HOME/vla-reproduction/hf-cache
export MUJOCO_GL=osmesa

python -m unittest discover -s beyond_eval/tests -v
```

作成環境では **38件 PASS**（GPU不要、模擬MuJoCoを使った結合テストを含む）。特に「MuJoCo側の処理を遅くしても同じ仮想時間とAction履歴」「センサー遅延設定で予測有効時刻が変わる」「推論を重複加算しない」「Eq.(5)の同期校正で仮想RTTを使用」を検証しました。

## 4. 実機で観測同等性を再確認

`native_on_request` は、以前Task 0／20ステップで完全一致を確認しています。別タスクを含む次のチェックを推奨します：

```bash
for task in 0 4 9; do
  python -m beyond_eval.verify_observation_equivalence \
    --suite libero_spatial --task-id "$task" --trial 0 \
    --steps 80 --sample-every 1 --resolution 256 \
    --optimized-mode native_on_request
done
```

## 5. Sync Pilot（Overlap Sweepにはまだ移行しない）

```bash
python -m beyond_eval.run_benchmark \
  --mode sync --timeline virtual_event \
  --observation-mode native_on_request \
  --task-id 0 --trials 1 \
  --control-period-ms 300 \
  --sensor-latency-ms 2 \
  --max-steps 30 --no-save-video \
  --output-dir beyond_eval/results/stage6_virtual_sync_pilot

python -m beyond_eval.verify_virtual_timing \
  beyond_eval/results/stage6_virtual_sync_pilot
```

`virtual_timing_audit.json` が `"pass": true` になることを確認します。`pass` は記録時刻の**内部整合性**であり、実ロボットや原著者コードとの一致の証明ではありません。

### 2ms設定の比較テスト

```bash
python -m beyond_eval.run_benchmark \
  --mode sync --timeline virtual_event \
  --observation-mode native_on_request \
  --task-id 0 --trials 1 --control-period-ms 300 \
  --sensor-latency-ms 102 \
  --max-steps 30 --no-save-video \
  --output-dir beyond_eval/results/stage6_sensor102_pilot

python -m beyond_eval.verify_virtual_timing \
  beyond_eval/results/stage6_sensor102_pilot
```

両方の `inference_requests.csv` の `virtual_sensor_available_s` と `virtual_ready_sim_s` を比べます。推論実時間自体のばらつきがあるので、Action適用時刻が必ず100msだけ変わるとは限りません。まず**予定時刻の因果関係**を確認します。

## 6. CSVと時間の定義

| カラム | 内容 |
|---|---|
| `virtual_episode_sec` | 仮想世界で進んだ秒数。失敗時も記録 |
| `virtual_task_sec` | 成功時のみ記録する仮想タスク完遂時間。打ち切り失敗時は空欄 |
| `host_wall_sec`, `wall_sec` | 評価のPC実行に使った時間（モデル初期化や非計測ウォームアップは除外） |
| `physics_compute_wall_sec` | `env.step()` のPC処理時間合計 |
| `inference_compute_wall_sec` | モデルforwardを含むワーカー側の推論計測時間合計 |
| `inference_pipeline_wall_sec` | 画像前処理から推論結果取得までのPC処理時間合計 |
| `virtual_stall_sec` | 制御Actionが不足していた仮想時間の合計（50ms刻み） |
| `virtual_inference_overlap_sec` | 前チャンクActionが有効な間に次の推論が未完了だった仮想時間の合計 |
| `virtual_action_apply_s` | 各Actionを適用した仮想時刻 |
| `staleness_ms` | Action適用仮想時刻 − センサー観測仮想時刻 |
| `virtual_observation_to_ready_ms` | 観測取得から仮想的に推論結果が利用可能になるまでの時間 |
| `virtual_effective_sensor_age_at_availability_ms` | 元の2ms位相と設定通信遅延を反映した実効年齢 |

各時間の足し合わせには注意。MuJoCoの処理とVLAの処理はホスト上で重ならなくても、**仮想時間上では重なります**。仮想タスク時間は合計処理時間ではなく、一つの時計の開始から終了までの差です。

## 7. 再現研究上の未解決点

- 論文のMuJoCo内部周期、Action間Hold、終了条件は一意に記述されていません。ここでは元のLIBERO `env.step` を維持し、ステップ内のセンサー位相を変更していません。
- `native_on_request` は最適化比較条件であり、複数タスクの画像・関節状態の同等性を検証する必要があります。
- 計測したGPU推論はMuJoCo計算をホスト上で停止した状態で実施するため、**実並列稼働時のCPU/GPU競合や転送混雑は再現しません**。計算資源の干渉の少ない理想化されたTrace-driven評価です。
- `virtual_event` のAction適用時刻は50msグリッドに丸められます。精度が不足する場合は、robosuiteの制御周波数自体を変更する別途検証が必要です。
- 本Stageは**仮想時計の正しさの検証版**です。Overlap率での成功率・Staleness・速度の本評価は、Sync Pilotおよび監査がPASSした後に始めます。

原論文: https://arxiv.org/abs/2610.05062
