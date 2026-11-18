# VLA＋LIBERO閉ループ評価

評価入口は [`python -m beyond_eval.run_benchmark`](beyond_eval/run_benchmark.py) です。全体構成は[ルートREADME](../README.md)、コードを学ぶ入口は[ARCHITECTURE_JA](docs/reproduction/ARCHITECTURE_JA.md)です。

## 実行経路

- H100のOpenVLA-OFT：[`serve_oft.py`](../tools/h100/serve_oft.py) と [`run_one_task.py`](../tools/h100/run_one_task.py)。モデル／シミュレータは別venv、取得済みmanifestを再利用。
- 他モデル：既存 [`serving.server`](beyond_eval/serving/server.py) を各upstreamの固定source root／独立venvから起動し、同じ評価器へ `--model` と `--policy-url` で接続。
- `--policy-url` を省略する旧ローカルOFT経路は4bit固定。**BF16比較にはH100 launcherを使います。**

H100 1タスクwrapperはperiod50ms／env2ms／chunk8／hold_target／boundary_before_dispatch／virtual_event、仮想150秒のenv budgetです。CLI本体の既定周期は300msなので、wrapper以外では **50msを明示**してください。

```bash
# 設定済みSIM_VENVと環境変数を使用。下は計画表示のみ。
"$SIM_VENV/bin/python" "$REPRO_ROOT/tools/h100/run_one_task.py" \
  --mode sync --output-dir "$RUNS/spatial-sync50-4bit-review-01"
```

変数、GPU割当、描画、tmux、ログ確認は[H100_SETUP_JA](docs/reproduction/H100_SETUP_JA.md)へ。研究室のd1a5db3 worktreeと稼働中tmuxを変更せず、新しいreview worktreeで準備します。

## 正しく比較するために

`virtual_event` は実測推論pipeline時間を仮想時間へ反映し、原著の未公開実装との同一性は主張しません。[制御契約](docs/reproduction/CONTROL_CONTRACT_V2_JA.md)で保持と先読みを定義しています。

4bit／BF16は別runとし、全componentのBF16化はdtype監査を見て判断します。[精度監査](docs/reproduction/OFT_PRECISION_JA.md)にロード指定とCPUで確認した範囲を記載しています。

[4モデル準備表](docs/reproduction/MULTI_MODEL_SERVER_JA.md)には、固定revision、checkpoint、Python／CUDA、現行driverの制約、共通1タスクコマンドを掲載。4モデルの重み・H100実推論を検証済みとはしていません。

## CPUテストと旧結果

```bash
python -m unittest discover -s beyond_eval/tests -v
python -m unittest discover -s ../tools/h100/tests -v
```

precisionテストはCPU Torchが必要です。依存がなければskipとして報告し、合格扱いしません。[再集計](docs/reproduction/validation_v2/recalculated/README.md)は旧制御で収集したデータです。`tools/run_multisuite_{night,pilot5,4090_periods}.py` も旧方式の継続用で、新規v2実験とは分離します。

元OFTの資料：[SETUP](redme/SETUP.md)、[LIBERO](redme/LIBERO.md)、[ALOHA](redme/ALOHA.md)。一括導入を固定済みH100 venvや他モデルのvenvへ重ねないでください。
