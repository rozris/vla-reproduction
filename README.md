# Beyond LLM Serving：VLA閉ループの部分再現

OpenVLA-OFT＋LIBERO＋MuJoCoを使い、Beyond LLM Serving（[論文](https://arxiv.org/abs/2610.05062)）の閉ループ推論・行動実行を検証する研究用リポジトリです。同期／非同期、Action Chunk、Overlap、Action Stalenessを同じ評価器で比較します。原著の未公開コードと同一であることを保証するものではありません。

**現在の重点はH100上のOpenVLA-OFT 1タスク試行です。** 研究室からは環境構築・CPU import・checkpoint取得まで成功したと報告されています。投入済みのGPU演算／4bitロードtmuxテストの最終結果は未確認です。GLFWのimport成功はヘッドレス描画の成功を意味しません。

## 全体構成

```text
tools/h100/                      環境構築・検査・OFT起動・1タスク評価
deploy/h100/requirements/        runtime lockと分離ビルド用constraints
openvla-oft/beyond_eval/         共通閉ループ評価、時計、queue、集計・監査
openvla-oft/beyond_eval/serving/ WebSocket契約と4モデルのadapter
openvla-oft/prismatic/           OFTのモデル実装
LIBERO/                         タスク・資産・初期state・シミュレータ
openvla-oft/docs/reproduction/   日本語手順・監査・実装解説
```

現行v2は `hold_target`、`boundary_before_dispatch`、`virtual_event` を使用します。標準のH100 wrapperは制御周期50ms、環境tick2ms、OFT chunk8です。**virtual_eventは実測した推論pipeline時間を仮想時間へ反映する実装です。GPUとMuJoCoを壁時計上で同時に実行する仕組みではありません。**

## Quick Start

研究室の既存worktree・venv・tmux実験を更新しないでください。新規review worktreeと独立した出力先を使う方法は[H100手順](openvla-oft/docs/reproduction/H100_SETUP_JA.md)に記載しています。取得済みcheckpointは既存manifestから再利用し、再ダウンロードしません。

```bash
# ソースだけで実行できる、読み取り専用の準備計画。
python3 tools/h100/plan_policy_env.py --sources-root /path/to/policy-sources \
  --driver-version 560.35.03

# 設定済みのCPU検証環境で。GPUやモデル重みは使わない。
cd openvla-oft
python -m unittest discover -s beyond_eval/tests -v
```

GPU割当と描画確認後、[OFT手順](openvla-oft/docs/reproduction/H100_SETUP_JA.md)の「ロード → 単発推論 → 1タスク → 同期／非同期」を進めます。tmuxは切断に耐える端末であり、ジョブスケジューラやGPU予約機構ではありません。

## 資料

| 内容 | 資料 |
|---|---|
| 初心者向けのコード・時系列解説 | [ARCHITECTURE_JA](openvla-oft/docs/reproduction/ARCHITECTURE_JA.md) |
| SSH再接続、GL、tmux、既存manifest、H100評価 | [H100_SETUP_JA](openvla-oft/docs/reproduction/H100_SETUP_JA.md) |
| 4bit／非量子化BF16の監査と実行 | [OFT_PRECISION_JA](openvla-oft/docs/reproduction/OFT_PRECISION_JA.md) |
| GR00T N1.6／π0.5／Cosmosの準備状況・driver制約 | [MULTI_MODEL_SERVER_JA](openvla-oft/docs/reproduction/MULTI_MODEL_SERVER_JA.md) |
| evdevエラー、中断venvの保護付き再開 | [H100_BUILD_RECOVERY_JA](openvla-oft/docs/reproduction/H100_BUILD_RECOVERY_JA.md) |
| 保持・先読み・時刻の契約 | [CONTROL_CONTRACT_V2_JA](openvla-oft/docs/reproduction/CONTROL_CONTRACT_V2_JA.md) |
| 旧結果の仮想時間・task等重み再集計 | [再集計記録](openvla-oft/docs/reproduction/validation_v2/recalculated/README.md) |
| 変更理由・CPU検証・H100未検証項目 | [更新監査](openvla-oft/docs/reproduction/READINESS_UPDATE_JA.md) |

旧4070 SUPERデータにはzero_deltaとlegacy_after_stepが含まれます。現行v2と同条件には扱いません。GPU、量子化、制御仕様、モデル、通信、time budgetを分離して比較し、未記録値はnull／空欄のまま残します。
