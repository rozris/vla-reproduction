# H100 v2｜操作早見表

**リポジトリ直下で Bash。上半分は CPU のみ。** 出力先 D は未使用の場所にする。

~~~bash
V=./experiments/aligned-tail-rtt/vla.sh
D="$HOME/vla-reproduction/h100-runs/long-v2-01"
"$V" doctor --profile h100-dual
"$V" preview --model openvla_oft --rtt-ms 126.648 --overlap-pct 50 --skip-offset=-1,0,1
"$V" preview --model pi05 --rtt-ms 96.648 --overlap-pct 10:50:5
"$V" preview --model openvla_oft --rtt-ms 126.648 --overlap-pct 50 --order 'swap(0,1)'
"$V" plan --preset long-pilot --out "$D"
"$V" smoke --plan "$D" --load serial,dual --dry-run
"$V" run --plan "$D" --stage B --dry-run
~~~

**以下は実機用。** doctor、台帳、空き、排他、期日、容量、研究室承認を確認。各段階で結果を見てから次へ。

~~~bash
"$V" smoke --plan "$D" --load serial,dual
"$V" audit --plan "$D" --smoke --load dual --require-complete
"$V" run --plan "$D" --stage B
"$V" report --plan "$D"
"$V" run --plan "$D" --stage C --resume
"$V" run --plan "$D" --stage D --resume
"$V" audit --plan "$D" --require-complete
"$V" export --plan "$D" --out "$D-report.tar.gz"
~~~

- B＝同期100本の監査後に p50、累計300。C＝p10、累計500。D＝p25、累計700。校正は固定。
- 2モデル both：0=OFT、1=π0.5。1モデル both：空いた方にタスク塊。単独は --gpus 0 または 1 で serial。構成を替えたら別 Smoke・別校正。--resume で別構成の結果を合算しない。
- 異常時は touch "$D/STOP"。停止を確認して証拠を保存。成功・失敗ともに済んだ UID は再実行しない。
- valid_sr は暫定。sr は全件完了時。invalid_attempts と failure_to_success、sr_planned_lower / upper も確認。非同期の後続待機は strict で停止、record で記録。
- 30試行化： "$V" extend --from "$D" --out "$D-30" --trials 0-29 --calibration keep 。親フォルダを保持。

[詳細](README.md) ・ [制約](ACCEPTANCE_JA.md)
