# Step 2-A　Goal の候補比較

新設の Step 2 schema を使用する。Step 1 の run、台帳、校正を再開・転用しない。旧仕様の実行には旧SHAを使用する。計測対象は Goal のみ。ほかのSuiteは設計確認用のdry runに限る。

## CPU確認と準備

軽量版の [資産手順](../../repro/README_JA.md) と同じ既設venv、承認済み8群台帳、固定LIBEROを用いる。新規checkoutで実行する。既存重みをダウンロードしない。

```bash
set -euo pipefail
BASE="$HOME/vla-reproduction"
BR=slim/step2-queue-candidates-v1
read -rp '納品コミットSHA > ' REV
[[ $REV =~ ^[0-9a-f]{40}$ ]]
WT="$BASE/step2-${REV:0:12}"
git clone --depth 1 --single-branch --branch "$BR" https://github.com/rozris/vla-reproduction.git "$WT"
cd "$WT"
test "$(git rev-parse HEAD)" = "$REV"
test -z "$(git status --porcelain)"
bash experiments/aligned-tail-rtt/h100.sh -m unittest -v test_step2
python3 tools/h100/slim.py bind
read -rp '承認済み台帳の絶対パス > ' ASSETS
D="$(python3 tools/h100/slim.py prepare --suite libero_goal --assets "$ASSETS")"
export D
echo "$D"
cd experiments/aligned-tail-rtt
bash step2_h100.sh check libero_goal
```

prepare は資産・初期状態を確認する共通処理。実験の起動には Step 1 の slim.py run を使わず、必ず次の入口を使う。

## 研究室の明示承認後のみ

同じシェルで1行ずつ実行し、各段階の監査結果を確認する。OFTはGPU0、π0.5はGPU1。期限はオフセット付きISO8601。容量は実際の割当・NFS残量・inodeを確認して入力する。仕様の参考値は順に 64424509440 161061273600 107374182400 bytes。

```bash
bash step2_h100.sh serial libero_goal
bash step2_h100.sh dual libero_goal
bash step2_h100.sh loads libero_goal
cat "$D/libero_goal/load-comparison/loads.json"
# 各24試行、phase_pass とpeer重複を確認後
bash step2_h100.sh sync libero_goal
cat "$D/libero_goal/sync-report/calibrations.csv"
# 新規同期100件の校正確認・承認後
bash step2_h100.sh compare libero_goal
bash step2_h100.sh aggregate
cat "$D/aggregate/screening.json"
bash step2_h100.sh export
sha256sum "$D-report.tar.gz"
```

監査単独は `bash h100.sh step2_protocol.py audit --root "$D/libero_goal/pilot" --phase compare`。同期だけなら sync を指定する。phase指定時は合格0、不整合3。指定なしは未完2。STOPは実行中rootの STOP ファイルで通知する。異常・分割roundは自動合格させず、証跡を保存して原因調査し新しいDで再承認する。

## レビュー上の判断

- arr は要求後1 Actionを並行実行し、次の境界までに応答を確定する。正のRTTではこれが最初の切替可能点。仮想到着までバッファし、旧残を破棄する。壁時計上の並列度は保証できないため server_overlap_ns と peer_fraction を確認する。物理停止を伴う後続待ち、到着の見逃し、時計誤差は合格不可。
- RTT/Cの整数四捨五入を事前固定する。120/48 は3、120/50 は2。完了済みAction数の床関数、最初の到達境界の天井関数とは意味が異なる。論文の実装との一致は未確認。
- 残量L以下で未処理要求がない場合に一度だけ発火。RTT急増で採用長がL未満でも要求を失わない。置換直後に残量を問わず要求する方式は採用しない。
- 同じSHA・割当・scope内の同期最大RTT平均を使う。成功失敗を問わず全UIDで算出。各モデル50件×6条件、合計600件。Mode AのみF=C。上限は全方式300 Action。
- screening.json は完備したGoal pilotの記述的比較。成功率帯、πの順位と低下幅、成功Task等重みVの厳密な短縮、全Task等重み生成比を確認する。「明確な短縮」の最小差は未指定のため差の符号のみを判定する。統計的有意差を示さない。成功率による試行選別や自動昇格は行わない。
