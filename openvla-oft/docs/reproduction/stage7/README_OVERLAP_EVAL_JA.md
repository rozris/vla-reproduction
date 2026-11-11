# Beyond LLM閉ループ再現：Overlap本評価実行手順

## 目的
- 環境: OpenVLA-OFT (`moojink/openvla-7b-oft-finetuned-libero-spatial`), LIBERO-Spatial, MuJoCo, RTX 4070 SUPER。
- `virtual_event`でVLA実測推論時間を仮想時間に再生し、MuJoCoの計算時間を仮想ロボット時間と分離。
- Overlap 10%, 25%, 50%の成功率、Action Staleness、仮想タスク完遂時間、Stall率を比較。
- 観測は`native_on_request`、センサ遅延2ms、物理制御刻み50ms、各エピソード66秒相当を共通上限として設定。
- 仮想時間の内部監査がPASSしてから結果を解釈する。

## 大切な2種類の実験

### A. 論文式(5)に基づく校正周期（主実験）
論文の`Δt = 1.5 × RTTmax / ceil(Kp)`、`K=8`に従い、OverlapごとにAction適用間隔も変更する。
学術的には論文の方法論との比較を主張しやすいが、VLAの行動出力が50ms近傍で訓練された可能性があり、長いΔtで成功率が落ちたとしてもOverlap単独の効果とは言い切れない。

### B. 50ms固定Action周期（補助実験）
3つのOverlapでもAction適用周期を50ms固定。先行するSync成功率100%報告と制御周期を揃えた、Overlapトリガー単独の感度実験。論文式(5)と同じ実験条件ではないため必ず別に記載する。

## 導入
- Stage 7.1（`beyondllm_stage7_1_fair_sweep_patch_20261109.zip`まで）を導入済みであること。
- このZIPの`run_stage7_overlap_study.sh`と`summarize_stage7_overlap.py`をOpenVLA-OFTルートに配置。
- 必要なWSL venvをactivateして `export MUJOCO_GL=osmesa`、必要なら`export HF_HOME=...`。
- ルートで `bash run_stage7_overlap_study.sh test` （GPU不要の単体テスト）。

## 推奨実行順序

```bash
cd ~/vla-reproduction/openvla-oft
source ~/vla-reproduction/.venv-oft/bin/activate
export MUJOCO_GL=osmesa
export HF_HOME=$HOME/vla-reproduction/hf-cache

# 1. Sync 50msでRTT校正：10タスク × 10試行、各エピソード66秒まで
bash run_stage7_overlap_study.sh calib

# 2. Overlap 10/25/50%の論文校正周期を表示（この段階は推論しない）
bash run_stage7_overlap_study.sh dryrun_eq5

# 3. Eq(5)予備実験：10タスク×2試行×3 overlap = 60 episode
bash run_stage7_overlap_study.sh pilot_eq5

# 4. 50ms固定の予備実験：10タスク×2試行×3 overlap = 60 episode
bash run_stage7_overlap_study.sh pilot_fixed50

# 5. 全Pilotを時刻監査・概況表示
bash run_stage7_overlap_study.sh audit

# 6. PilotがPASSし、終了理由・成功率の低下原因を確認した後、本評価
bash run_stage7_overlap_study.sh full_eq5
bash run_stage7_overlap_study.sh full_fixed50

# 7. 時刻監査と、成功試行のみの時間比較に伴うバイアスを考慮した集計
bash run_stage7_overlap_study.sh audit
bash run_stage7_overlap_study.sh report_eq5
bash run_stage7_overlap_study.sh report_fixed50
```

**注意**: 「full」は各Overlap 10タスク×30試行＝300エピソード、3Overlapで900エピソード。両条件を実施すると1,800エピソード（加えて校正・Pilot）。計算リソースとディスク空き容量を確認すること。

## 出力先
既定 `beyond_eval/results/stage7_overlap_study/`。
`STUDY_ROOT=beyond_eval/results/exp_任意 bash run_stage7_overlap_study.sh ...` で変更可能。
- `sync_50ms_calibration/`: `configuration.json`, `episodes.csv`, `inference_requests.csv`, `action_trace.csv`, `virtual_timing_audit.json`
- `pilot_eq5/overlap_*`、`full_eq5/overlap_*`、`pilot_fixed50/overlap_*`、`full_fixed50/overlap_*`: 条件別CSV。
- 各sweep直下: `overlap_task_summary.csv`, `overlap_overall_summary.csv`, `sweep_manifest.json`
- `full_*/analysis_overall_fair.csv`, `analysis_task_success.csv`, `analysis_paired_success.csv`, `analysis_report.md`: 追加の統計レポート。

## 評価の合否
1. 各`virtual_timing_audit.json`の`pass=true`。予定時刻以前のAction利用、仮想時間とphysics tickの不整合がない。
2. 各overlap条件に300試行があり、初期状態（task_id, trial）集合が一致する。
3. `termination_reason=environment_horizon`が発生していない。失敗と時間上限による打切りは別に記録。
4. Action適用間隔にMuJoCo50ms刻みの量子化があることを報告し、`mean_action_deadline_lateness_ms`を確認。
5. `success_rate_pct`とWilson95%信頼区間、Action Staleness（適用Actionの平均・P95）、`stall_rate_pct`、成功時`virtual_task_sec`を評価。
6. 成功時所要時間は成功条件に依存するので、「全成功試行の平均」「3Overlap共通で成功したタスクのtask-equal平均」「同一初期状態の全条件成功試行の平均」を併記。共通成功がないときは比較不能と表示。

## 注意すべき現時点の限界
- `virtual_event` は実測推論時間を仮想時間に再生する方式であり、GPUとMuJoCoがホスト上で真に同時実行されることを再現しない。
- モデルサーバ/WebSocket通信のRTTや電力は本実装で実測していない。
- `zero_delta`のAction間Hold、50ms制御刻みに対する周期の丸め、仮想タイムアウト66秒は比較条件として明記する。元論文の未公開実装を完全複製したとは主張しない。
- `run_stage7_overlap_study.sh`は結果の上書きを防止する。同一の`STUDY_ROOT`ですでに結果がある場合は、重複実行せず別名のSTUDY_ROOTを指定。途中クラッシュがあれば既存CSVを保持し、未完条件の再実行には該当ディレクトリを退避してから再実行する。
- `calib` は50ms Syncで行い、同期校正の`step_budget`、センサ遅延、モデル、seedなどをSweepに一致させる。

## 元論文
Jung et al., *Beyond LLM Serving: Characterizing Vision-Language-Action Workloads for Embodied AI System Design*, arXiv:2610.05062, §5.1–5.2. 本研究との絶対値比較ではなく傾向再現を目的とする。
