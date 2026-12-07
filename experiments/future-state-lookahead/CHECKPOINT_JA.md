# 2026-12-07 作業中断地点

以下は中断時点の履歴。再開後の検証結果は [検証記録](VALIDATION_JA.md)、実行手順は [運用手順](README_JA.md) にまとめた。親は 1e3857b。

- 最初のCPU試験で、Spatial Task 0・6 × Trial 0・1、2つの分岐点から各4境界（計32）で、主環境・shadow・独立履歴再生の状態・観測digest・終端判定が一致した。evidence/ に結果を保存。別試験ではTask 0の指とボウルの接触から4ステップも照合した。
- 17 ActionのCPUテストポリシーで、4つのTask/Trialすべてについて同期p0とOracle p50の3 Chunk・主軌跡が一致した。初期の近似予測試験も実施した。これらは実OFTの成績ではない。
- 実装は shadow.py、engine.py、episode.py、evidence.py、run_future.py、gate_future.py、offline.py、report_future.py、figures.py 等。最初の単体試験は3件通過。以降に証跡ハッシュ、初期状態ID、誤差指標、集計等を追加したため、現コミット全体の受入は未完了。
- 再開は最終版のCPU単体・Oracle・符号別gain試験から。固定版回帰、監査の故障注入、オフライン再推論と集計・図の結合試験、段階別Dry Run、H100手順書および容量見積もりを完了させる。verify_policy.py は新しい出力ディレクトリを取る。実H100検証・本測定・成功率評価は未実施。
