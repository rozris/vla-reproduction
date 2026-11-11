# Beyond LLM再現: OpenVLA-OFT / LIBERO / MuJoCo

このリポジトリはOpenVLA-OFTの実装に、Beyond LLMの閉ループ評価用`beyond_eval/`を追加した研究用プロジェクトです。

- [研究資料と実験結果の案内](docs/README.md)
- [Overlap評価手順](docs/reproduction/stage7/README_OVERLAP_EVAL_JA.md)
- [OpenVLA-OFT元README（保存版）](docs/reproduction/legacy_notes/README.md)
- 公式に由来する環境説明: [SETUP.md](SETUP.md)、[LIBERO.md](LIBERO.md)、[ALOHA.md](ALOHA.md)

## 実験コマンド（ルートで実行）

```bash
source ~/vla-reproduction/.venv-oft/bin/activate
export HF_HOME=$HOME/vla-reproduction/hf-cache
export MUJOCO_GL=osmesa

bash run_stage7_overlap_study.sh test
bash run_stage7_overlap_study.sh audit
```

本評価の実行結果は`beyond_eval/results/stage7_overlap_study/`です。このフォルダの配置は変更していません。
過去実験は`beyond_eval/results/archive/`にまとめています。

**仮想時間と実際の計算時間は別の指標です。** 研究の再現性判定は単体テストとCSV時刻監査で行い、元論文との完全一致を仮定しません。
