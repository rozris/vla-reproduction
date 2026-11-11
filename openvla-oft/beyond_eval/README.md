# beyond_eval

現行の実行手順は[プロジェクトREADME](../README.md)、保持・先読み・時計・集計の仕様は[制御仕様v2](../docs/reproduction/CONTROL_CONTRACT_V2_JA.md)を参照してください。

- `virtual_controller.py`: 実測遅延を因果的に仮想時間へ反映
- `actuation.py`: 前回OSC位置・回転目標と補間器を維持して物理更新
- `environment.py`: 環境更新刻みを明示したLIBERO生成
- `metrics.py`: 成功時間の時計選択とタスク等重み集計
- `check_control_convergence.py`: 同一行動・初期状態の実LIBERO軌跡比較（VLA不要）
- `reaggregate_results.py`: 既存CSVを変更しない再集計と出典ハッシュ
- `verify_virtual_timing.py`: 受信・導入・初回実行時刻の整合性検査

CPUテスト: `python -m unittest discover -s beyond_eval/tests -v`

過去のStage文書・旧CSVは当時の仕様を示します。旧結果を新方式による実験と解釈しないでください。
