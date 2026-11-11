# OpenVLA-OFT / Beyond LLM 再現プロジェクト

ここは研究記録の案内です。**実験実行時にはリポジトリ直下からコマンドを実行してください。**

## 現在の研究実装（移動していません）

- `../beyond_eval/sim_settings.py`: 時間制御・センサー遅延などの共通設定
- `../beyond_eval/run_benchmark.py`: Sync/Async評価実行
- `../beyond_eval/virtual_controller.py`: 仮想時間の閉ループ実行
- `../overlap_sweep.py`: Overlap一括評価
- `../run_stage7_overlap_study.sh`: 校正・Pilot・本評価の入口
- `../summarize_stage7_overlap.py`: 結果の統計集計
- `../beyond_eval/tests/`: 回帰テスト

## 現在実行する結果（移動していません）

- `../beyond_eval/results/stage7_overlap_study/`
  - `sync_50ms_calibration/`
  - `pilot_eq5/`、`pilot_fixed50/`
  - `full_eq5/`、`full_fixed50/`

## 研究資料

- [Stage 7 Overlap評価手順](reproduction/stage7/README_OVERLAP_EVAL_JA.md)
- [Stage 7.1 時間上限・公平性の修正](reproduction/stage7/STAGE7_1_FAIR_SWEEP_JA.md)
- [Stage 7 環境上限の修正](reproduction/stage7/STAGE7_HORIZON_FIX_JA.md)
- [Stage 5観測最適化](reproduction/stage5/STAGE5_REPRODUCTION_20261109.md)
- [10月28日の再現監査](reproduction/audits/REPRODUCTION_AUDIT_20261028.md)
- [その他の過去メモ](reproduction/legacy_notes/README.md)

## 過去の実験結果

- `../beyond_eval/results/archive/pre_stage7/`: 11月9日以前にまとめた旧Sweep、旧Pilot、診断結果
- `../beyond_eval/results/archive/development/`: Stage 7開発・比較試行

旧パスを直接入力する解析スクリプトは、移動後のパスに更新してください。
元へ戻したい場合は、ルートにある `organize_openvla.py undo` を使用できます。
