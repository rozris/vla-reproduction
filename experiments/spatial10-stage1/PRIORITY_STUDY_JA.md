# H100 GPU0 部分Study（OFT・π0.5）

**SSH接続直後は手順1・2（CPU）まで。** 締切と容量は研究室の実割当を使う。P1はOFT H8 400件＋π0.5 400件で、旧160件がすべて合格した場合に640件を新規測定する。P2はH12 300件、P3はOracle 300件、P4はgain_mismatch 1200件。全2600件で旧候補520件。未採用の候補とその不成立の対照は新規へ戻る。実験の成功・失敗はいずれも有効な終端として扱う。

## 1. 固定版を取得する

以下は研究室H100上のbashで実行する。REVには納品時の40桁SHAを設定する。

```bash
set -eu
BASE="$HOME/vla-reproduction"; REPO="$BASE/vla-reproduction"
STATE="$BASE/h100-state/stage1.Xz37Hn6R"
SIM="$BASE/.venv-libero-h100/bin/python"; OFT="$BASE/.venv-oft-h100/bin/python"
: "${REV:?納品コミットSHAを指定}"
git -C "$REPO" fetch origin experiments/spatial10-priority-study-20261211
git -C "$REPO" merge-base --is-ancestor "$REV" FETCH_HEAD
WT="$BASE/priority-$REV"
if [ ! -e "$WT" ]; then git -C "$REPO" worktree add --detach "$WT" "$REV"; fi
test "$(git -C "$WT" rev-parse HEAD)" = "$REV"
cd "$WT/experiments/spatial10-stage1"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$WT/openvla-oft:$WT/LIBERO" LIBERO_CONFIG_PATH="$BASE/h100-state/libero-config"
D=$(mktemp -d "$BASE/h100-runs/priority-XXXXXXXX")
PREP="$D/prep"; W="$D/study"; PISMOKE="$D/pi-smoke"; OFTSMOKE="$D/oft-smoke"
export W SIM WT
printf '保管先 %s\n' "$D"
```

## 2. CPU事前検証・準備

```bash
"$SIM" -m unittest discover -s ../spatial10-multimodel-batch -q
"$SIM" -m unittest discover -q
df -h "$D"; if command -v quota >/dev/null; then quota -s || true; fi
: "${PERSONAL_BYTES:?個人残量}" "${RESERVE:?FSに残すbyte}" "${OFT_SECONDS:?OFT Smoke割当秒}" "${PI_SECONDS:?pi Smoke割当秒}" "${PI_BYTES:?pi Smoke予算byte}" "${FACTOR:?OFT容量の余裕係数 > 1}"
EXTRA=()
# 旧profileに記録がない場合のみ、v4で実際に使用した環境変数JSON・ファイルを指定する例
# EXTRA=(--env "$V4_RUNTIME_ENV_JSON" --asset "ptxas=$PTXAS" --asset "libdevice=$LIBDEVICE" --asset "tokenizer=$TOKENIZER" --asset "autotuning=$STATE/pi05/autotune-fixed.pbtxt")
"$SIM" priority_prepare.py "$PREP" --base "$BASE" --state "$STATE" "${EXTRA[@]}" \
  --available-bytes "$PERSONAL_BYTES" --reserve-bytes "$RESERVE" --oft-seconds "$OFT_SECONDS" \
  --pi-seconds "$PI_SECONDS" --pi-trace-bytes "$PI_BYTES" --factor "$FACTOR"
sha256sum "$PREP"/{oft,pi}.json
```

旧profileは `$STATE/profile-pi05-autotune-fixed.json`。生成先は新規ディレクトリ。strict reuseのXLA_FLAGS、固定Autotuning、JAX永続コンパイルキャッシュの無効化、トークナイザー、ptxas、libdevice、uv.lock、freezeと両モデルの重みを検査する。環境変数やファイルが特定できない場合はv4の起動ログ・sampling/normalization契約を照合する。OFTのA1候補と旧worktreeの既定パス・容量外挿の方法は [OFT_STAGE1_JA.md](OFT_STAGE1_JA.md) を参照。旧パスの不一致はH100上で解決し、profileを新規生成する。

π0.5 v4では固定Autotuningのstrict reuseを有効にし、JAX永続コンパイルキャッシュを `JAX_ENABLE_COMPILATION_CACHE=false` で無効にする。`JAX_COMPILATION_CACHE_DIR` の指定は不要。旧sampling契約・profileに実値が足りない場合は、成功したv4の起動ログ／スクリプトと照合し、次の4キーの実値をJSONに転記して手順2の `EXTRA=(--env "$V4_RUNTIME_ENV_JSON")` に渡す。

- `CUDA_ROOT` と `OPENPI_DATA_HOME` は絶対パス。
- `XLA_FLAGS` は成功時の文字列全体。`JAX_ENABLE_COMPILATION_CACHE` は文字列 `"false"`。
- `PATH` 自体は転記不要。起動時に検証済み `CUDA_ROOT/bin` をπ0.5子プロセスだけのPATH先頭に置く。libdeviceおよびopenpiの `big_vision/paligemma_tokenizer.model` が各資産と同じファイルであることを照合する。
- 旧記録が不足する場合は移行を停止する。新しい作業ディレクトリでprofileを生成し、表示された新SHAをレビューする。Smoke後は各episodeの `handshake.json` の `pi_v4` に実効JAX設定とptxasの解決先が残る。

## 3. GPU割当・各Smoke profileのSHA承認後

```bash
: "${OFT_SMOKE_SHA:?承認済みOFT profile SHA}" "${PI_SMOKE_SHA:?承認済みpi profile SHA}"
"$SIM" smoke.py run "$PREP/oft.json" --only oft --approved-spec-sha256 "$OFT_SMOKE_SHA" --out "$OFTSMOKE"
"$SIM" smoke.py run "$PREP/pi.json" --only pi05 --approved-spec-sha256 "$PI_SMOKE_SHA" --out "$PISMOKE"
```

順次実行する。OFTはA1、拡張66件、追加capture 6件。π0.5は現行コードで独立プロセス再起動を含むSmokeを実施する。次のCPUレビューがv4と新SmokeのTask 0・6 × 4 overlapの条件・乱数・観測・出力・軌跡を比較する。旧reviewのSHAを修正する作業は不要。SmokeはStudyの完了件数に含めない。

## 4. 部分Studyのレビュー・plan・承認

```bash
"$SIM" priority_plan.py review "$W" "$OFTSMOKE" "$PISMOKE" --reviewer "$USER"
# inventory.json、review.jsonのexcluded理由、採用数、各Smoke結果を確認
: "${REVIEW_SHA:?確認したreview.jsonのSHA}" "${STUDY_SECONDS:?割当秒}" "${STUDY_BYTES:?Studyディレクトリの承認済み総byte}" "${MARGIN:?セル・終了処理に残す余裕秒}"
"$SIM" priority_plan.py plan "$W" --review-sha "$REVIEW_SHA" --priority 4 \
  --deadline '2026-12-13T18:00:00+09:00' --max-seconds "$STUDY_SECONDS" \
  --margin "$MARGIN" --bytes "$STUDY_BYTES" --reserve "$RESERVE"
: "${APPROVED_PLAN_SHA:?研究室が承認したplan.jsonのSHA}"
"$SIM" priority_plan.py approve "$W" --plan-sha "$APPROVED_PLAN_SHA" --subject "$USER"
```

deadlineは例。実際の利用期限が早ければその時刻を指定する。最大時間は初回開始からの経過時間。再開で枠をリセットしない。余裕秒にはモデル起動、遅いセル、NFS監査・終了処理を見込む。新規セルの着手条件には直近5件の最大壁時計時間も加える。初めての条件には時間の実測がないため、余裕を取り、進捗を確認する。ハード期限を迎えた未完了セルは保存したまま次回の監査対象から除外する。

## 5. tmuxで一括測定

```bash
export W SIM WT
tmux new-session -d -s spatial-priority -c "$WT/experiments/spatial10-stage1" \
  "exec env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' LIBERO_CONFIG_PATH='$LIBERO_CONFIG_PATH' PYTHONPATH='$PYTHONPATH' '$SIM' priority_runner.py '$W' --priority 4 >>'$W/runner.log' 2>&1"
tail -f "$W/runner.log"
```

P1だけ実行するには `--priority 1`。上限4ならP1がすべて揃ってからP2以降へ進む。GPU0 UUID・外部PID・容量・時間は親supervisorが監視する。異常時はそのセルで停止し、入力・ログ・部分出力を保持する。GPU割当切れの状態で自動再投入する機構はない。

## 6. 進捗・中断・再開

```bash
"$SIM" priority_report.py "$W" --resources
touch "$W/STOP"                     # 実行中セルを監査・登録してから停止
# 割当が有効な範囲で再開する際は、停止フラグだけを退避
mv "$W/STOP" "$W/stop-history-$(date +%s)"
"$SIM" priority_runner.py "$W" --priority 4
```

ledgerは `$W/ledger/<canonical cell ID>.json` の集合。ファイルの新規作成と実行ロックで重複を防ぎ、plan SHA・依存receipt SHAを結ぶ。再開時は監査receiptをhash検査し、各成果物は記録済みファイルID・サイズ・mtime/ctimeを照合し、変化分の内容を再hashする。CPUで全体Studyへ登録する際は独立監査と内容hash照合を再実行する。Study用profile・plan・review・approvalと元の絶対パスを維持する。

## 7. 分析・回収・後日の統合

```bash
REPORT="$D/analysis-$(date +%Y%m%d-%H%M%S)"
"$SIM" priority_report.py "$W" --out "$REPORT"
# matplotlibがある既存CPU環境で任意実行
"$SIM" priority_plots.py "$REPORT"
# 自宅PCから REPORT を取得する例
# rsync -a "lab-host:/absolute/path/to/analysis-YYYYMMDD-HHMMSS/" ./analysis/
```

episodes.csvには有効な失敗を含む旧・新の測定値とSHA、conditions.csvには条件別の進捗とタスク等重みSR、paired.csvには同じTask/Trial・初期状態で両モデルが完了したFIFO対を出力する。条件100件未満はprovisional。欠測を失敗として扱わない。成功時物理時間は成功episodeのみ。未来予測では予測元からの経過をmean_source_age_ms、予測対象時刻からの経過をmean_observation_age_msとする。実RTTには各評価器で測った壁時計を使う。物理時間は適用Action数×0.05秒。π0.5のepisode_wall_sは初期化からStudy評価器が戻るまで、OFTは旧評価器が保存したhost wall。両者の計時区間差を残したまま集計する。

全4モデルStudyの技術レビューでは `$W/review.json` のmodels/pins・100初期状態を参照し、同じcheckpoint、sampling、normalization、環境lockを指定する。全4 subjectのレビューと全体planの承認後、**Stage 1ディレクトリから**次を実行する。

```bash
CUDA_VISIBLE_DEVICES='' "$SIM" priority_import.py "$W" "$FULL_PLAN" "$FULL_REVIEW" "$FULL_APPROVAL" "$FULL_LEDGER"
```

旧採用セルは全体planの旧採用ゲートを通し、新規測定セルは上記コマンドで再監査して登録する。評価コードに差分のある版は自動採用を停止し、その版との互換性証明が必要となる。部分Studyの承認だけで全体Studyを開始することはできない。

## 861fc76の失敗runからPriority 1を先行する場合

手順1で修正版の新規worktreeと出力先を用意する。旧runを読み取り専用の入力として使う。次のコマンドはCPUのみ。旧ディレクトリ名を変更していた場合は実際の配置に合わせる。

```bash
OLD="$BASE/h100-runs/priority-YJaBCiNJ"
PISMOKE="$OLD/pi-smoke"
FAILED="$OLD/oft-smoke"
"$SIM" priority_plan.py audit-pi "$PISMOKE"
"$SIM" oft_audit.py "$FAILED" --approved-spec-sha256 "$(sha256sum "$FAILED/approved-profile.json" | cut -d' ' -f1)" \
  --capture-pair "$FAILED/h8-fifo-0-0/attempt/task0-trial0-p50-fifo_full"
"$SIM" priority_plan.py refresh-oft "$FAILED/approved-profile.json" "$D/oft.json" --fifo-only
```

π0.5の再利用対象は指定の861fc76版のみ。旧receiptの全スクリプトSHA、Git差分、評価器・モデル・監査コード、実行資産、独立監査14件、再起動と追加capture、旧v4とのFIFO 8条件のbitwise比較を検査する。結果はreview時に再確認し、pi_compatibilityに記録する。旧OFTの比較は診断専用。指定SHAには可能なら実行時に控えた承認済みprofile SHAを用いる。失敗runの試行は登録対象外。

refresh-oftは元profileの容量・時間上限を引き継ぐ。再割当と空き容量を確認し、新profileのSHAを承認後に次を実行する。A1 H8/H12とH8全12試行、追加capture 2試行を新規実行する。

```bash
: "${OFT_SMOKE_SHA:?新しいOFT profileの承認SHA}"
"$SIM" smoke.py run "$D/oft.json" --only oft --approved-spec-sha256 "$OFT_SMOKE_SHA" --out "$OFTSMOKE"
"$SIM" priority_plan.py review "$W" "$OFTSMOKE" "$PISMOKE" --reviewer "$USER"
```

手順4のplan生成以降は全コマンドで `--priority 1` を指定する。reviewはP1の旧候補160件だけを採用判定し、planには全2600件の共通IDを保持する。上限を超える承認・実行は拒否する。H12閉ループ・Futureまで進める場合は別の新規ディレクトリで `--fifo-only` を外して完全なOFT Smoke、review、plan、承認が必要。別の部分plan同士でのledger自動移行は未対応。全体Studyへの移行は手順7の独立監査を使用する。

### 監査に使用する出力

- H8とH12はtrace/inference_requests.csvの行数、request_id、capture_countを照合する。H12はepisodes.csvのissued_requestsも必須。H8の終了情報はsuccess、termination_reason、policy_actions、physics_elapsed_sec。H12のAction 9比較にはgenerated_index0、start_n、end_nを用いる。
- Futureはepisode.jsonのissued・used_requests・applied・physical_s・virtual_sとevents.jsonlのmodel_request、receipt、install、action_begin、action_endを使用する。先読み済みで未適用の要求を区別する。同期H8との比較は実際にinstallした要求が対象。実RTTはreceipt.measured_rtt_s、予測元と対象の経過時間はsource_age_sとtarget_age_s、ずれはalignment_error_s。
- 旧採用は元revisionのauditorに続いて現行の条件・gripper・要求監査を通す。新規Studyは同じ要求監査と各評価器の独立監査を通してから登録する。
