# 今日の研究方針 (DIRECTION.md)

毎日日報（`.auto-loop-state/reports/latest.md`）を確認したあと、このファイルを書き換えて翌日の方針を指示します。

## 今日の目的
- GitHub の最新コミットを取り込み、ローカル（RTX 4070 Super / 4bit）での回帰有無・成功率・RTT/Stall の変化を確認する。

## 特に注目してほしい指標
- `success_rate`（前回比で低下していないか）
- `mean_virtual_time_s` / `mean_wall_time_s`
- `stall_rate` / `mean_staleness_ms`
- `beyond_eval/tests` の契約テスト結果

## 制約・前提（分析時に考慮すること）
- 4070 Super（4bit量子化）でのローカル実行は、H100 / 4090 非量子化と絶対速度が異なる。絶対値ではなく「同一マシンでの前回コミット比」を重視する。
- 新しいエラーやタイムアウトが出た場合は、ログ末尾から最初の例外箇所を特定して明日の確認手順を提案すること。

## 明日やりたい候補（人間メモ）
- [ ] Spatial 2タスク×2試行が安定したら 5タスク×3試行または `overlap_sweep.py` へ拡大する
- [ ] 次回コミットでのスケジュール変更の前後比較を取る
