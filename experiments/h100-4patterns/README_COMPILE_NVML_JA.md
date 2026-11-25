# `torch.compile`（Table 5）・NVML エネルギー計測 ON/OFF 分離モジュール

既存の `main`・`experiments/h100-bf16-4patterns-20261119`・`tools/h100/serve_oft.py`・`run_sweep.py`・`paired_study.py` を一切書き換えずに、論文（*Beyond LLM Serving*, ASPLOS '27）の以下2要素を **ON/OFF 切替可能** として分離追加したモジュール群です。

## 追加ファイル一覧

| ファイル | 役割 | ON/OFF 操作 |
| :--- | :--- | :--- |
| `compile_wrapper.py` | OpenVLA-OFT バックボーンに Table 5 準拠の `torch.compile`＋LIBERO 可変長プロンプト prewarm を適用する独立サーバ起動ラッパー | `--compile-mode off\|default\|reduce-overhead\|max-autotune`（既定 `off`）<br>`--prewarm-suite none\|libero_spatial\|...\|all` |
| `nvml_energy.py` | GPU 消費電力をバックグラウンド計測し台形積分でエネルギー（J）・平均/最大電力（W）を算出する独立モジュール（`pynvml` 優先、未導入時は `nvidia-smi` へ自動フォールバック） | `GpuEnergyMonitor(..., enabled=True/False)` または CLI `--off` |
| `run_paper_features.py` | `compile_wrapper.py` と `nvml_energy.py` をまとめて ON/OFF 指定できる入口スクリプト＋CPU 単体 preflight | `--compile-mode ...`、`--nvml-energy off\|on`、`--preflight`、`--dry-run` |

## 研究室 H100 サーバでの取得・検証手順（既存環境を壊さない方式）

```bash
BASE=/home/natsuki/vla-reproduction
REPO="$BASE/vla-reproduction-h100-port"
TOOLS="$BASE/h100-experiment-tools/experiments/h100-4patterns"

# 新ブランチから追加ファイルのみ個別取得（checkout / reset しない）
GIT_SSH_COMMAND="ssh -i $HOME/.ssh/id_ed25519_github -o IdentitiesOnly=yes" \
  git -C "$REPO" fetch origin experiments/h100-compile-nvml-20261125

for f in compile_wrapper.py nvml_energy.py run_paper_features.py README_COMPILE_NVML_JA.md; do
  git -C "$REPO" show "origin/experiments/h100-compile-nvml-20261125:experiments/h100-4patterns/$f" > "$TOOLS/$f"
done

# 1. GPU 不要の preflight テスト（compile ON/OFF・NVML 積分器の検証）
cd "$TOOLS"
python3 run_paper_features.py --preflight

# 2. NVML 単体スモーク（2秒間・ON と OFF）
python3 nvml_energy.py --gpu 0 --duration 2
python3 nvml_energy.py --gpu 0 --duration 1 --off

# 3. OpenVLA-OFT Table 5 準拠 compile + prewarm のロード単体確認（GPU 許可後）
H100_GPU_AUTHORIZED=YES "$BASE/.venv-oft-h100/bin/python" compile_wrapper.py \
  --repo "$REPO" \
  --manifest "$BASE/h100-state/spatial-checkpoint-01.json" \
  --precision bf16 \
  --compile-mode max-autotune \
  --prewarm-suite libero_spatial \
  --output-dir "$BASE/h100-runs/compile_smoke" \
  --load-only
```

## 注意事項
* `run_paper_features.py` は `paired_study.py` 全体をラップしてバッチ単位の GPU エネルギー（`batch_gpu_energy_summary.json` / `batch_gpu_energy.csv` / `batch_gpu_energy_trace.jsonl`）を記録します。
* エピソード単位の細かいエネルギー分離や、`paired_study.py` 内部からの `compile_wrapper.py` 自動起動を後から接続する場合も、`build_server_command()` と `GpuEnergyMonitor` をそのまま import して組み込めます。
