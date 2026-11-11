# OpenVLA-OFT：論文RTX 4090 Action周期の比較実験

## 目的
以前の4070 SUPER校正周期と、Beyond LLM Serving (arXiv:2610.05062v2) Table 7 のOpenVLA-OFT／RTX4090周期を比較する。GPU・モデル・タスク・試行番号・仮想時間上限・Hold方針などは同一で**Action周期だけを介入変数**にする。前提として旧Pilotは `beyond_eval/results/multisuite_pilot5` に保存されている。

## 論文の指定周期
- Overlap 10%: 223.0ms
- Overlap 25%: 111.5ms
- Overlap 50%: 55.8ms

**注意：RTX 4090を再現するのではない**。実測推論は4070 SUPERのまま。周期55.8msは環境制御tick50msにほぼ一致し、丸めと推論stallが増える可能性がある。論文式の1.5倍RTTバッファは4070 SUPERで保証されないため、4090論文値で実行した結果を、4090上の論文評価とそのまま比較しないこと。

## 準備
リポジトリルートで実行する。既存 `tools/run_multisuite_night.py` が必要（前回導入済み）。新コードは制御本体を変更しない。

```bash
cd ~/vla-reproduction/openvla-oft
source ~/vla-reproduction/.venv-oft/bin/activate
export HF_HOME=$HOME/vla-reproduction/hf-cache
export MUJOCO_GL=osmesa
unzip -o rtx4090_action_period_comparison_20261111.zip -d .
pgrep -af 'run_multisuite_pilot5.py|run_multisuite_night.py|beyond_eval.run_benchmark'
python tools/run_multisuite_4090_periods.py --dry-run
```

## まず1タスク×全Overlapで動作確認（15試行）

```bash
python -u tools/run_multisuite_4090_periods.py --suites libero_spatial --tasks 1
```

`beyond_eval/results/multisuite_4090_period_pilot5/` に収録。既存Pilotは読み取り専用で参照する。時刻監査に失敗したら停止する。

## 全40タスク×3Overlap×5試行（600試行）

```bash
mkdir -p logs
nohup python -u tools/run_multisuite_4090_periods.py \
  > logs/multisuite_4090_period.log 2>&1 < /dev/null &
echo "PID=$!"
```

すでに完了・時刻監査PASSした15試行は自動スキップ。残りの評価が終われば、再度同じコマンドを実行しても完了分を再実行しない。再開時には`experiment_manifest.json`で条件一致を検査する。

## ログと結果

```bash
tail -n 25 logs/multisuite_4090_period.log
cat beyond_eval/results/multisuite_4090_period_pilot5/progress_summary.csv
cat beyond_eval/results/multisuite_4090_period_pilot5/matched_comparison_summary.csv
```

成果物:
- `progress_summary.csv`: 新しい4090周期条件での成功率、Staleness、Stall率、成功時間
- `matched_comparison_by_task.csv`: 元Pilotと同一のsuite/task/trialで成功数を比較した表
- `matched_comparison_summary.csv`: スイート・Overlapごとのペア比較
- `episodes_index.csv`: 新規全試行の元エピソード列
- `overlaps/<suite>/<overlap>/task_<id>/{episodes.csv, action_trace.csv, inference_requests.csv, configuration.json, virtual_timing_audit.json}`

## 重要な実験上の留意点
- 論文は4090でRTTmax 148.7ms、4070 SUPERの校正はスイートにより約309〜328ms。論文周期の「推論時間に対する安全マージン」はこの実験では失われる。成功率変化は周期短縮による軌道改善と、stall増加の双方を含む。
- 4090値の10%,25%,50%はそれぞれ異なる周期であり、**Overlap単独の効果は測れない**。
- 初期条件の比較は同一 `seed=7`、各試行ID 0〜4を対応させる。ただし実際の初期MuJoCo stateの完全一致はトレースの追加確認が必要。
- `zero_delta`でAction間の環境tickを埋める現在の制御方式は維持する。これは原論文と同一と確認された方式ではない。
- Pilotは各条件5試行のため、結果からの一般化にはサンプル不足。決定的な「証明」ではなく因果仮説の検証。
