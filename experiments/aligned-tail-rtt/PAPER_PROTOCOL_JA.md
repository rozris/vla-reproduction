# Beyond LLM Serving 再現監査 v1

[論文 v2](https://arxiv.org/pdf/2610.05062v2) の **論文に記載された仕様 / 図からの解釈 / 未特定 / ローカル実装の選択** を `paper_protocol_v1.json` で別々に管理する。ここでの「complete」はローカル試行の証跡の完備を示す。論文を再現できたという判定は出さない。仕様・仮定の変更時はバージョンと測定出力を分離する。

```bash
cd experiments/aligned-tail-rtt
bash h100.sh paper_protocol.py manifest
bash h100.sh paper_protocol.py table7
bash h100.sh paper_protocol.py dry-run --scope smoke --allocation dual --with-head
bash h100.sh paper_protocol.py audit --root "$OBJECT_DIAG_ROOT"
bash h100.sh -m unittest -v test_paper_protocol
```

どのコマンドも GPU を初期化しない。dry-run は割当の実地確認・計画ファイル作成・計測をしない。audit は `object_diag.py` の Object 専用単独/並列 root のみを対象に、標準出力へ JSON を返す。他の実験形式や軽量アーカイブを完全な実測入力としては受け入れない。計測中のNFS競合を避けるため停止後に実行する。計画、本来予定した UID、校正、試行登録、証跡は読み取るだけ。規定されたモデル・suite・scope・seed・K・L・C・F・先頭/末尾の採用規則と、下位検証器が再生した三時計を別々に報告する。

| 終了コード | 意味 |
|---|---|
| 0 | 表7の区間整合、dry-run、またはローカル試行監査完備 |
| 2 | 残試行または片側校正が未完了。予定分母を維持する |
| 3 | 入力形式、計画、校正、ログや独立照合の不一致。成功として扱わない |

**表7と実装の期間の区別。** 表7の R と C はいずれも小数第一位の ms 表示。各表示を±0.05 ms の区間に戻し、各機種・モデルの同じ R が p10/p25/p50 のすべてを説明するか検査する。この条件で36/36値が整合。これで実装の丸め規則や著者コードを特定できるわけではない。ローカルでは、保存した同期RTTから計算した有理数 C*、2 ms 切り上げ後の C、物理周期 F を独立に残す。

**次の判別。** 現行の Object では p50 内の方式を比較できるが、p10→p50 の成功率傾向や Figure 12 を再現したとはいえない。F=C と F=50 ms、先頭採用と末尾採用をそれぞれ独立に変える比較を行い、同じ初期状態・seed の組で最初の指令差と成否を追う。校正は各方式に使う正しい割当で実施し、PaperのRTX 4090値をH100の校正に代用しない。P（物理）・V（仮想）・W（実時間）を混同せず、論文の数値に合わせてパラメータを調整しない。

実機の割当・資産・MuJoCo/EGL・消費電力・再現精度は別途承認付きで検証する。既存の測定、資産、結果に書き込まない。
