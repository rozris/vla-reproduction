# Beyond LLM closed-loop reproduction

OpenVLA-OFTとLIBEROを用い、Beyond LLM Serving (arXiv:2610.05062v2) §5の閉ループ動作を検証する研究用実装です。

- [4モデル切替・H100サーバ準備](openvla-oft/docs/reproduction/MULTI_MODEL_SERVER_JA.md)
- [実行入口・新しい制御仕様](openvla-oft/README.md)
- [時間・保持方式の契約と検証手順](openvla-oft/docs/reproduction/CONTROL_CONTRACT_V2_JA.md)
- [既存結果の再集計](openvla-oft/docs/reproduction/validation_v2/recalculated/README.md)

`LIBERO/`と`openvla-oft/prismatic/`等は実行に必要な同梱コードです。初期学習用の`mujoco-study/`、旧結果`results/archive/`、旧整理ツールは削除しました。現在の実験CSVと再集計元は保持しています。


## 軽量 H100 ブランチ

実験の開始手順・資産の固定・旧版の扱いは [軽量 H100 運用ガイド](repro/README_JA.md) を参照。
