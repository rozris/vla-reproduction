# Stage 7: LIBERO/robosuite horizon 修正（2026-11-09）

## 発生したエラー

`ValueError: executing action in terminated episode` は、`virtual_event` の `--step-budget control` が制御機会を数える一方、robosuite は実際の `env.step()` 回数に対して `horizon=1000` を持っているために起こる可能性が高い。

LIBEROの `BDDLBaseDomain.step()` は親の `done` を `_check_success()` に上書きして返すため、タスク未達成で内部の `env.done=True` になっても戻り値の `done=False` となる。その後もう一度 `env.step()` すると例外が発生する。

Stage 7: `libero_spatial` の公式 `TASK_MAX_STEPS=220` は、通常は `env.step()` 数である。一方でStage 6以降のカスタム `--step-budget control` は、300msごとの制御機会220回として解釈する。50msの環境更新を続ける場合、必要な更新は `ceil((220-1)*0.300/0.050)+1=1315` 回。さらに安定化10回なので計1325回。既定の1000回を超過する。

## パッチの変更

- `beyond_eval/episode_horizon.py` **新規**：必要な環境更新回数を計算、エピソード中にだけ horizon を延長して、正常/例外を問わず元に戻す。
- `beyond_eval/virtual_controller.py`：内部の `core.done` を毎ステップ確認。タスク成功と環境上限打ち切りを区別し、二度目の `env.step()` を禁止。エピソード結果に `termination_reason`, `truncated_by_env_horizon`, `env_horizon_original`, `env_horizon_effective`, `env_horizon_required_steps`, `env_horizon_extended` を追加。
- `beyond_eval/sim_settings.py`： `ENV_HORIZON_POLICY = "extend"` を追加。
- `beyond_eval/mujoco_controller.py`： `EpisodeSettings` に新しいポリシーを追加。
- `beyond_eval/run_benchmark.py`：`--env-horizon-policy extend|truncate` を追加し、ログに終了理由・horizonを表示。
- `beyond_eval/verify_virtual_timing.py`：終了理由の整合性も監査。実験が失敗してCSVが無い場合に理由を明示。
- `overlap_sweep.py`：ポリシーを引き継ぎ、RTT校正データとの不一致を検出。
- ユニットテストに horizon=5 と実際の horizon=1000 / 220 control / 300ms ケースを追加。

`extend`（既定）: 上限を必要分だけ延長し、`--step-budget` 側の実験上限で終了。`truncate`: LIBERO元来の上限を保ち、到達した場合は `termination_reason=environment_horizon`, `success=False` で返す（例外にしない）。

**注意**: `extend` で LIBERO の horizonを一時的に変更するのは意図的なカスタム実験条件。論文の未公開設定が同じだったとは言えない。試行間・Overlap間で異なるタスク実行時間上限が混じると成功率が偏るため、本評価前に `--step-budget control` と `env` を比較し、成功判定の時間窓を固定する。

## WSLへの適用

```bash
cd ~/vla-reproduction/openvla-oft
cp -a beyond_eval "beyond_eval_backup_before_horizon_fix_$(date +%Y%m%d_%H%M%S)"
# WindowsからダウンロードしたZIPのパスに合わせて編集:
unzip -o /path/to/beyondllm_stage7_horizon_fix_20261109.zip -d .
source ~/vla-reproduction/.venv-oft/bin/activate
export HF_HOME=$HOME/vla-reproduction/hf-cache
export MUJOCO_GL=osmesa
python -m unittest discover -s beyond_eval/tests -v
```

## 再試行：元の Stage 7 同期校正

中断した古いディレクトリに混在しないよう新しい出力先を使う。

```bash
python -m beyond_eval.run_benchmark \
  --mode sync --timeline virtual_event \
  --observation-mode native_on_request \
  --suite libero_spatial --num-tasks 3 --trials 2 \
  --control-period-ms 300 --sensor-latency-ms 2 \
  --warmup-inferences 1 --seed 7 --no-save-video \
  --step-budget control --env-horizon-policy extend \
  --output-dir beyond_eval/results/stage7_sync_calib_horizonfixed

python -m beyond_eval.verify_virtual_timing \
  beyond_eval/results/stage7_sync_calib_horizonfixed
```

期待する状態：例外なく3タスク×2試行が終了し、`episodes.csv` に6行、`virtual_timing_audit.json`に`"pass": true`。予備校正のためタスク成功は要求しない。

この設定では `env_horizon_original` は通常1000、`env_horizon_effective` は条件に応じて1326まで増える。成功または指定された制御機会上限で終了する。環境によって値が異なる場合はCSVの実測値を優先する。

## 本番評価前に留意すること

OpenVLA-OFTの元の `TASK_MAX_STEPS[libero_spatial]=220` は `env.step()` の回数であり、Action周期300msの220制御機会という意味ではない。閉ループ制御時間をどう揃えるかは論文再現性の中心的な選択事項。`step_budget=control` のままOverlapごとのAction周期を変えると、各条件の仮想タスク時間上限も変わることに注意する。厳密な比較には共通の**仮想時間上限**を導入するか `step_budget=env` を採用する方針を、本評価前に固定する。

今回の変更ではモデル・2msセンサー位相・VLA推論・仮想時刻処理・Action Queue本体を変更しない。

## 検証

CPU不要モデルなしの模擬テスト54件すべて成功。実機のLIBERO＋OpenVLA-OFT＋4070 SUPER上の実行成功はまだ未確認。
