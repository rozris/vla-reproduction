# Beyond LLM Section 5：LIBERO 4スイート夜間実験（Stage 7.1互換）

## 目的と規模

- OpenVLA-OFT（各スイート専用チェックポイント）× RTX 4070 SUPER × 4スイート（各10タスク）× 3 Overlap（0.10/0.25/0.50）× 30ロールアウト = **3,600エピソード**。
- Beyond LLM論文の**1モデル・1計算環境分のロールアウト数**であり、4モデル×3プラットフォーム＝43,200エピソード全体を再現するものではない。
- 論文のWebSocket転送・実GPU/物理計算の真の並列動作は現行の`virtual_event`では再現していない。
- センサー遅延は既定2ms、local-thread推論、MuJoCo仮想時間とPC計算実時間は分離したまま使用する。

## 非常に重要：実行条件

**このツールは現在の `beyond_eval` や `overlap_sweep.py` を変更しません。** 利用するのはStage 7.1の`beyond_eval.run_benchmark`、`verify_virtual_timing`のみです。既存のPilot出力は触りません。

モデルは以下の4つを使います。

| スイート | CLI | Checkpoint |
|---|---|---|
| Long | `libero_10` | `moojink/openvla-7b-oft-finetuned-libero-10` |
| Spatial | `libero_spatial` | `moojink/openvla-7b-oft-finetuned-libero-spatial` |
| Object | `libero_object` | `moojink/openvla-7b-oft-finetuned-libero-object` |
| Goal | `libero_goal` | `moojink/openvla-7b-oft-finetuned-libero-goal` |

各スイート独立に **50msのSync ×10タスク×10試行**でRTTを校正し、論文の \(\Delta t=1.5 \overline{RTT_{max}}/\lceil8p\rceil\) でOverlapごとに制御周期を求めます。

比較対象の最大仮想時間は、Short（Spatial, Object, Goal）**150秒**（3,000 env tick）、Long **260秒**（5,200 env tick）。各スイート内ではOverlapに依らず固定します。**これは本研究で設定した公平な時間上限であり、論文がこの時間上限を明示したものではありません。** この設定は以前のSpatial 66秒Pilotと異なるので、両者を直接数値比較しないでください。

注意：Longの標準エピソード上限520は50ms動作時の設定です。仮想時間を長くした本評価では環境側上限を延長するため、論文同一の終了仕様であることはまだ検証できていません。`termination_reason`と失敗試行の制限時間到達率を必ず分析してください。

## 導入

このZIPを `~/vla-reproduction/openvla-oft` で展開します。

```bash
cd ~/vla-reproduction/openvla-oft
source ~/vla-reproduction/.venv-oft/bin/activate
export HF_HOME=$HOME/vla-reproduction/hf-cache
export MUJOCO_GL=osmesa
unzip -o stage7_multisuite_overnight_20261110.zip -d .

# ドライラン（GPUは使わない）
python tools/run_multisuite_night.py --dry-run

# HDD/SSD空き容量も確認。ほかの3モデルの初回ダウンロードが発生する
 df -h . "$HF_HOME"
```

## 夜間に起動する（既存Pilotが実行中でも安全）

```bash
mkdir -p logs
nohup python tools/run_multisuite_night.py --wait-idle \
  > logs/multisuite_night.log 2>&1 < /dev/null &
echo "PID=$!"
```

`--wait-idle` は他の `beyond_eval.run_benchmark` / `overlap_sweep.py` のプロセスが動いている間、着手を待ちます。**現在の実験出力を移動したり上書きしたりしません。** ただし、PCがスリープすると処理は継続できないため、Windowsの電源設定でスリープしないようにしてください。

進捗：

```bash
tail -f logs/multisuite_night.log
cat beyond_eval/results/multisuite_paper_scale/progress_summary.csv
```

順序：各スイートのTask0を1試行ずつ簡易確認 → 4スイートのSync校正（各100試行） → Task0についてLong→Spatial→Object→Goalの順に3Overlapを実行 → Task1、… Task9と進みます。最初の1晩で3,600試行が終了するとは限りません。継続・再開可能です。

## 安全な再開

中断した場合、**同じコマンドで再起動**すれば、監査がPASSしたTask×Overlapバッチ（30試行）はスキップされます。途中バッチの出力は`.incomplete_日付`フォルダへ保護したうえで、そのバッチのみ再実行します。

誤って異なるパラメータを混ぜないよう、同じ出力ルートに既存の異条件がある場合は停止します。条件を変更する場合は `--root beyond_eval/results/別の名前` で別々に実行してください。

例：Longのみ先に行う場合

```bash
python tools/run_multisuite_night.py --wait-idle --suites libero_10 \
 --root beyond_eval/results/long_only
```

## 出力構成

```text
beyond_eval/results/multisuite_paper_scale/
├── night_manifest.json             # 全条件
├── preflight/{suite}/              # モデル読み込みと1試行の確認
├── calibration/{suite}/            # 100試行・校正RTT・時刻監査
│   └── calibration_summary.json
├── overlaps/{suite}/overlap_10pct/task_00/
│   ├── configuration.json
│   ├── episodes.csv
│   ├── action_trace.csv
│   ├── inference_requests.csv
│   ├── virtual_timing_audit.json
│   └── console.log
├── overlaps/{suite}/overlap_25pct/task_00/...
├── overlaps/{suite}/overlap_50pct/task_00/...
└── progress_summary.csv            # 完了済みタスクだけの集計。各バッチ後に更新
```

実験中は`console.log`のサイズを確認し、PythonエラーやCUDA OOMに注意してください。ログファイルは保存され、エラー時はスクリプトが停止して原因を表示します。無限に失敗を繰り返すことはありません。

## 検証の範囲

コードが実行されたことと、原論文のシミュレータ時間管理仕様が忠実に一致することは別です。`virtual_timing_audit.json`は**内部整合性**の監査であり、論文同等性を証明しません。

必ず翌日、(1) 4suiteの全モデルの実行、(2) RTT校正、(3) 仮想時間上限・上限による失敗率、(4) 観測取得とAction間のStaleness、(5) 成功試行だけに限定された完遂時間の生存者バイアス、(6) LongとShortそれぞれの傾向を確認します。

特に今回のPilotのOverlap 50%の成功率低下は、成功した試行だけを測った平均時間を短く見せる可能性があります。成功率と時間は必ず併記してください。
