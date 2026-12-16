# Step 1　p50 Queue機序対照

固定親 8e583e56696904fadb4e4c58a8e77f95c853fc25。Cycle1統合 ab40a553f1f3b769ecbd68587fbae23d29e16d79。パッチSHA256 439a0da9aa525fa99abf05038305bfded7beb93b3d55f2a2950ca0698011ac1b。H100ローカルの328553d8とのtree同一性は未確認。論文上の分類は PAPER_PROTOCOL_JA.md を参照。著者実装との同一性、成功率や順位を合否基準にしない。

## 取得とCPU事前確認

以下は同じシェルで実行する。納品SHAはGitHubの固定コミットを入力する。

```bash
set -euo pipefail
BASE="$HOME/vla-reproduction"
REPO="$BASE/vla-reproduction"
BR=experiments/libero4-p50-queue-cycle1-20261216
read -rp '納品SHA 40桁 > ' SHA
[[ $SHA =~ ^[0-9a-f]{40}$ ]]
git -C "$REPO" fetch origin "refs/heads/$BR"
test "$(git -C "$REPO" rev-parse FETCH_HEAD)" = "$SHA"
WT="$BASE/p50-cycle1-${SHA:0:12}"
git -C "$REPO" worktree add --detach "$WT" "$SHA"
cd "$WT/experiments/aligned-tail-rtt"
test -z "$(git status --porcelain)"
bash h100.sh -m unittest -v test_tail test_go test_libero4 test_energy test_energy_report_boundary test_object test_causal test_paper_protocol test_p50 test_p50_protocol
D=$(mktemp -d "$BASE/h100-runs/p50-cycle1-XXXXXXXX")
export D
echo "$D"
git rev-parse HEAD > "$D/code.sha"
read -rp '承認済みFOUR台帳の絶対path > ' ASSETS
test -f "$ASSETS"
ASSETS=$(realpath "$ASSETS")
echo "$ASSETS" > "$D/assets.path"
sha256sum "$ASSETS" > "$D/assets.sha256"
for S in libero_goal libero_10 libero_spatial; do bash p50_h100.sh check "$S"; done
```

既存 h100.sh の .venv-libero-h100 を使用。未承認時は LIBERO4_JA.md の go_assets.py --four-suites によるdraftまで。8群の不足は停止し自動取得しない。go_assetsとpolicy_serverの強い統計照合、既存π H10固定設定、OFT BF16 compile無効を使用。台帳パスは元のまま維持する。

## 承認後の1 Suiteごとの測定

GPU0 OFT、GPU1 π0.5。CAUSAL_JA.md のUUID/PCIと利用者、NFS quota、inode、予約空き、絶対期限を確認する。quotaコマンドなしの場合は管理者に枠を確認。各起動で明示承認。Dの総上限は同じ値を指定し、個別root上限には再開前の使用量を含める。2秒間隔の容量検査のため余裕を確保する。別Suiteを並行起動しない。

```bash
S=libero_goal
bash p50_h100.sh serial "$S"
bash p50_h100.sh dual "$S"
bash p50_h100.sh loads "$S"
cat "$D/$S/load-comparison/loads.json"
```

各12件と両側で正のpeer overlapを確認。load_pairs.csvでC、RTT、W、初期状態、軌跡を比較。C差があれば軌跡の差を分けて扱う。全時間の負荷一致は仮定しない。Smokeのduとround_elapsed_nsを各12件で割り300倍した値は粗い目安。短期成功が多いと過小になるため、試行ごとの容量とNから上限までの見積もりも確認。レビュー・再承認後に順次実行する。

```bash
bash p50_h100.sh sync "$S"
cat "$D/$S/sync-report/calibrations.csv"
bash h100.sh p50_diag.py --suite "$S" --scope pilot --out "$D/$S/pilot" --gpu-map openvla_oft=0,pi05=1 --phase compare --dry-run
# 同期100/300、校正2群、single_laneの有無をレビューし承認後
bash p50_h100.sh compare "$S"
cat "$D/$S/pilot-report/coverage.json"
```

続いて S=libero_10、S=libero_spatial の順に各ブロックを繰り返す。Smoke計72件は別枠。各Suite 10 Task×公式Trial 0〜4×2モデル×3条件。計900件。Objectの新規実行は追加承認が必要でラッパー対象外。

```bash
R="$D/$S/pilot"  # または smoke-serial / smoke-dual
find "$R" -path '*/ledger/*.json' | wc -l
touch "$R/STOP"
# 子プロセスの停止確認後だけ
mv -n "$R/STOP" "$R/STOP.$(date +%s)"
# 元のphaseを指定。例
bash p50_h100.sh sync "$S" resume
```

再接続時は元のWT、D、Sに戻す。台帳修正・ログ削除禁止。同一host/boot、SHA、初期状態、資産、割当のみ再開。完了済みrootの再実行不要。分析先も既存なら別名を指定。正式測定と大規模集計を重ねない。

## 読み取り専用監査・回収

```bash
bash h100.sh p50_protocol.py audit --root "$D/$S/pilot"
export OLD="$BASE/h100-runs/causal-overnight-H4J7nLX0"
for r in serial dual pilot; do bash h100.sh paper_protocol.py audit --root "$OLD/$r"; done
bash p50_h100.sh aggregate
bash p50_h100.sh export
echo "$D-report.tar.gz"
```

監査終了値は0完備、2不足、3矛盾。旧Objectの原本がなければ unset OLD で新規分のみ集計。互換性不成立はcompatibility.jsonに理由を出しShortから除外。回収側で scp を使い表示パスと末尾 .sha256 を取得し sha256sum で照合する。生wireは元絶対パスに保持。

## 判定と境界

tail_spec、object_spec、object_diag、object_processで新schemaだけ3条件に限定。runのQueue・物理・barrier経路とcalibrateの同期条件を拡張。object_queueとObjectWorldの演算そのものは固定。tail_audit、object_audit、p50_protocolで保存入力、端点、先頭破棄、収支、校正と時刻を再計算する。既存FOURの独立seedは維持。今回はobject-go-legacy-seed-v1。OFT=7、πはdesign.samplingのgroupにsuiteを設定し初期状態SHAを含むdigestの先頭32bit。旧FOURとの自動ペアリング不可。

H=K=8/10。同期は全K。p50で残りL=4/5のpop前に要求、旧残量を完遂し、tail_bは先頭L破棄、fifo_kは全採用。再要求頻度も変わる。遅着は物理停止で仮想wait。Cは同期全UIDの要求最大RTT平均×1.5/Lを2msに切上げ。Fは常に50ms、25物理tick。P=NF、V=NC+wait。Wは単調実時間の評価区間。received_per_sは終了までに受信した行数/W秒、generated_with_drain_per_sは全生成行数/(W+Drain)秒。J未測定。成功時間と速度は成功内平均をTask等重み、成功なしTaskを除外し数を表示。valid_srは暫定、srは完備時のみ。比較は左−右、同一Task内の相関に注意。Shortは互換Objectを含む30 Task、Longは10 Task。

## Step 2 仕様のみ

別承認・別schema・別ブランチでObject 50UID×2モデル×2方式、同期・対照を別途新規校正。ready_v=capture_v+確定RPC RTTが境界v以下の最初の不可分Action境界で旧残量を捨て、同時刻はinstall優先。実時間割込みと区別。d=n_switch−n_capture。arrival_alignは初回全K、後続d以降、arrival_headは全K。空queueは物理停止、終了後Drainのみ。残量L以下で1 pending、同一境界の無限再提出禁止、d>=Kは異常。旧残破棄、新先頭破棄、採用収支、早着・同時・遅着・終端を独立監査。全Suiteなら方式分800件。Step 1には一切導入しない。
