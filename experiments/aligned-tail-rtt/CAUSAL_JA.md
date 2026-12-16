# H100での原因切り分け実験

実装の親は全4 Suite＋電力版 `c3db43ed8d9e6eac388ed731fe0968afbfcb7531`。GO版 `f5930b1dfdba73c54dd77fd98834ee18cc855420` から増えた4 Suite・独立seed・電力計測は従来の入口に残す。今回のObjectはGOと同じ入力、重み、初期化、モデル別samplingを使い、電力比較と4 Suite一括実行は含めない。Spatial v3は当時の版だけで動かす。

## 1. 新規worktreeとCPU検査

新しいtmuxセッションのBashで実施する。既存の測定中の作業ツリーや出力先には書き込まない。以下はベース版 `8e583e56` に同梱パッチを適用し、専用のローカルコミットを作る例。すでに適用済みなら、新しいworktreeで `SHA=$(git rev-parse HEAD)` を設定し `cd` 以降を実施する。

```bash
set -euo pipefail
BASE="$HOME/vla-reproduction"
REPO="$BASE/vla-reproduction"
BR=experiments/object-causal-dual-20261216
BASE_SHA=8e583e56696904fadb4e4c58a8e77f95c853fc25
PATCH="$HOME/H100_prefix_audit.patch"
test -f "$PATCH"
git -C "$REPO" fetch origin "refs/heads/$BR"
test "$(git -C "$REPO" rev-parse FETCH_HEAD)" = "$BASE_SHA"
WT="$BASE/causal-audit-${BASE_SHA:0:12}"
git -C "$REPO" worktree add --detach "$WT" "$BASE_SHA"
git -C "$WT" apply --check "$PATCH"
git -C "$WT" apply --index "$PATCH"
git -C "$WT" commit -m "Check declared Prefix coverage and resolve frozen run inputs"
SHA=$(git -C "$WT" rev-parse HEAD)
cd "$WT/experiments/aligned-tail-rtt"
test -z "$(git status --porcelain)"
test -f "$BASE/h100-state/libero-config/config.yaml"
bash h100.sh -m unittest -v test_causal test_object test_tail test_go test_libero4 test_energy
D=$(mktemp -d "$BASE/h100-runs/causal-XXXXXXXX")
echo "$D"
git rev-parse HEAD > "$D/code.sha"
df -h "$D"
if command -v quota >/dev/null; then quota -s || true; fi
```

保存したD、WT、SHA、選んだ条件、負荷区分、承認記録を控える。再接続時は同じDとWTを指定する。ローカルWebSocketと一時ディレクトリが必要。テスト用 `queue_expected.csv` は提供キットの参照値を改行だけLFに統一したもの。評価器・監査器は参照CSVを読まない。

## 2. Spatialの棚卸しとPrefix

旧版の清潔なworktreeが同じGitリポジトリにあれば自動選択する。見つからない場合のみ該当SHAを追加する。別cloneの場合は各コマンドに `--source-wt /path/to/old-checkout` を指定する。旧版のh100.shで元の監査器を起動するため、出力は元の絶対パスのまま参照する。監査はNFSの読込負荷が大きい。GPU測定と重ねない。

```bash
V3=9633fd54f9ee30f00988a5754de8c76511d89505
GO=f5930b1dfdba73c54dd77fd98834ee18cc855420
git -C "$REPO" worktree list
# 必要な場合だけ実行
# git -C "$REPO" worktree add --detach "$BASE/audit-v3" "$V3"
# git -C "$REPO" worktree add --detach "$BASE/audit-go" "$GO"
STUDY=$(bash h100.sh causal_paths.py study)
RUN=$(bash h100.sh causal_paths.py go)
EXTRA="$D/spatial-extra"
SP=(bash h100.sh spatial_plan.py --study "$STUDY" --extra "$EXTRA")
"${SP[@]}" --dry-run
bash h100.sh prefix_report.py --root "$RUN" --out "$D/prefix-go"
bash h100.sh prefix_report.py --root "$STUDY" --spatial-baseline --out "$D/prefix-spatial"
```

`causal_paths.py` は標準の `h100-runs/aligned-tail-ab-*/study`、`h100-runs/go-b-*/pilot` を読み取り専用で探索し、旧版SHA・対象・校正元の整合する候補が一つの場合だけ返す。候補がない、複数ある、または標準外のパスの場合は該当コマンドに `--study /path/to/study` または `--go /path/to/pilot` を追加する。最新のディレクトリを自動採用しない。パス確認は以降の元版監査の代わりにはならない。

PrefixはGOの `sweep.json` を照合し、p10/p50の8条件（pilotなら400件）を予定分母とする。Spatialの `--spatial-baseline` は両モデルのp10/p50を必須とし、p25は実在するときだけ数える。条件全体の欠落は `missing`、wire欠落は `unavailable`。同じsuite・model・pの重複も不合格とし、二重に加算しない。単一条件だけ調べるときはその条件ディレクトリを `--root` にして `--spatial-baseline` を付けない。宣言のない部分集合のPASSはその範囲に限り、Study全体の完了を意味しない。

Spatialは各モデルのsync・fixed_50・cal_phys50_10・cal_phys50_50各100件を前提として検査する。必須群不足や破損はconflictで停止。追加はcal_10/25/50とcal_phys50_25のみで最大800件。旧版の校正からC・Fを復元する。追加先は必ず専用の新規rootにする。元の部分完了条件は監査済み試行だけ追加先へ複製し旧版のresumeで補うため、容量に複製分も含める。imports.jsonに記録した同一監査SHAの複製だけを一度数える。元と追加で独立に完了した重複UIDは拒否する。旧版の資産・GPU・profileの実在照合は実行直前にも行う。

PrefixはBのみを対象とし、観測時点から採用までの先頭L予測と対応する旧指令を比較する。並進・回転は指令空間L2、gripperは正で閉、負で開、0は中立。切替差は別列。prefix_steps/chunks/trials.csvとprefix_coverage.jsonを確認する。失敗例と両成功例を両方残す。wire未収録の軽量アーカイブはunavailable。推論で補わず元のディレクトリを指定する。1条件の監査に失敗した場合はその条件を全件除外して非ゼロ終了する。

## 3. 新規Object計画と資産

承認済みの `go_b_v1.assets` 台帳からObjectの両モデルを再検査する。作成は [GOの手順](GO_JA.md) を参照。4 Suite用台帳・旧測定セル・既存校正値の流用は不可。OFTはObject専用BF16 H8、π0.5はpi05_libero BF16 H10。新規取得・更新はしない。

```bash
ASSETS=$(bash h100.sh causal_paths.py assets --go "$RUN")
test -f "$ASSETS"
OD=(bash h100.sh object_diag.py)
MAP=(--gpu-map openvla_oft=0,pi05=1)
for s in smoke pilot; do
  for plus in standard head; do
    opt=()
    if [[ "$plus" == head ]]; then opt=(--with-head); fi
    "${OD[@]}" --scope "$s" --out "$D/preview" "${opt[@]}" --dry-run
    "${OD[@]}" --scope "$s" --out "$D/preview" "${opt[@]}" "${MAP[@]}" --dry-run
  done
done
test ! -e "$D/preview"
# 採用位置を比較する場合は以下を維持。標準のみなら最初に HEAD_OPT=() とする。
HEAD_OPT=(--with-head)
SS=("${OD[@]}" --scope smoke --out "$D/serial" "${MAP[@]}" --serial "${HEAD_OPT[@]}")
DS=("${OD[@]}" --scope smoke --out "$D/dual" "${MAP[@]}" "${HEAD_OPT[@]}")
PILOT=("${OD[@]}" --scope pilot --out "$D/pilot" "${MAP[@]}" "${HEAD_OPT[@]}")
"${PILOT[@]}" --assets "$ASSETS" --check-assets
```

GOのpilotと同じ親の `assets.json` に対し、承認欄・全グループ・pilotに保存された台帳SHA・各profileのSHAを照合する。別の保存先なら `--assets /path/to/assets.json` を明示する。承認は新規作成しない。パス解決後も上の `--check-assets` は必須。GPUの実行承認は別に必要。

空ディレクトリでのDry Runは書込みなし。allocation_checked=false、未校正のCと方式AのFはnull。Smokeは各モデルでTask 0,6のTrial 0、pilotは各Task 0〜9のTrial 0〜4。同じTask順、初期状態SHA、言語、seedを方式間で照合する。GOと同じseed 7、env_seed 0、安定化10回、Warmup 2回と乱数復元。280適用まで。K=8/10、p50のL=D=4/5。

|条件|C / F (ms)|採用規則|
|---|---|---|
|sync_k|50 / 50|毎回全K。唯一の校正元|
|tail_a|C50 / C50|初回全K、後続は末尾D|
|tail_b|C50 / 50|初回全K、後続は末尾D|
|fifo_k|C50 / 50|毎回全K|
|sync_d|50 / 50|毎回先頭D、先読みなし|
|head_d（任意）|C50 / 50|初回全K、後続は先頭D|

C50は失敗も含む当該モデルのsync_k試行最大RTTの平均Rから1.5R/Lを最後に2ms格子に切り上げる。Warmupは除外。標準20/500件、head_d込み24/600件。選ぶのは一方の計画だけ。単一GPUで両モデルを直列実行する場合はMAPを `--gpu-index 0` 等に置き換える。2枚の同一割当での直列対照はMAPに `--serial` を併用する。逆割当では両方のSmokeをその割当で再検証する。

## 4. 研究室の明示承認後に限る実行操作

GPU番号・UUID・PCI、他の利用者、利用時間、総容量、NFS枠を確認する。OFT 0・π0.5 1のときGPU0はGPU-42b71344-e33b-7098-6a17-316832e40bd3 / 0000:98:00.0、GPU1はGPU-b0d51d59-4a63-409b-02d3-43791d745be3 / 0000:a8:00.0。各プロセスの論理CUDAは0。既存のUUID指定とEGLデバイス照合を使う。

```bash
allocate_diag() {
  read -rp '承認済み期限 YYYY-MM-DDTHH:MM:SS+09:00 ' END
  read -rp '対象出力root全体の上限 bytes ' CAP
  read -rp '予約空き bytes ' FREE
  read -rp '承認済み負荷区分 ' LOAD
  LIMITS=(--gpu-authorized --deadline "$END" --bytes "$CAP" --reserve "$FREE" --load-tag "$LOAD")
}
```

### 旧Spatial不足分を先に補う場合

モデルごとに元のGPU番号と元の負荷区分を指定する。1モデルずつ直列に行う。元の方式A/Bの条件へ追加する際に並列化しない。

```bash
read -rp '対象モデル openvla_oft または pi05 ' MODEL
read -rp '棚卸しで確認した元の物理GPU番号 ' OLD_GPU
allocate_diag
"${SP[@]}" --run --model "$MODEL" --gpu-index "$OLD_GPU" "${LIMITS[@]}"
"${SP[@]}" --analysis "$D/spatial-analysis-$(date +%s)"
```

追加分停止は `touch "$EXTRA/STOP"`。実行中の条件にもSTOPを伝播する。停止確認後にEXTRA内のSTOPのみを別名で保存し、同じ--runを再実行する。π0.5 p25はC=F=50 msなら一致対照。spatial_pairs.csvで初期状態とseedの一致を要求し、最初の観測・モデル出力・指令・状態差および乱数差のridを調べる。

### 新規Objectの単独・並列Smoke

両方の割当を承認済みの場合に実施する。異なる出力先で同期から取り直す。

```bash
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,memory.free,utilization.gpu --format=csv
allocate_diag
"${SS[@]}" --assets "$ASSETS" "${LIMITS[@]}"
"${SS[@]}" --report --analysis "$D/serial-report"
allocate_diag
"${DS[@]}" --assets "$ASSETS" "${LIMITS[@]}"
"${DS[@]}" --report --analysis "$D/dual-report"
bash h100.sh object_report.py --serial "$D/serial" --dual "$D/dual" --out "$D/load-comparison"
cat "$D/"{serial-report,dual-report}/coverage.json "$D/load-comparison/loads.json"
du -sh "$D/serial" "$D/dual"
```

監査complete、件数、GPU割当、全体時間、各モデルのW、sync最大RTT平均、C・F、後続待ち、適用列と軌跡を照合する。load_pairs.csvには並列−単独の差を記録。trials.csvのpeer_fractionは同一roundの相手の監査済み評価区間の和集合との交差/W。起動時間・Warmup・Drainは含めない。相手の最終評価後の時間はafter_peer_last_eval_ns、相手に残件がない再開はsingle_laneで確認する。対象のない場合に相手の試行を補わない。重複不足や片側区間のある校正はそのまま完全な同時負荷と解釈せず、必要なら別rootで再校正する。モデル間の速度差にはGPUの割当も影響し得る。

### pilot

Smoke結果・負荷・容量の確認後、改めて承認を得る。--phase syncで両モデルのsync_kだけを実行し、比較4/5条件を新しい校正に固定する。

```bash
allocate_diag
"${PILOT[@]}" --phase sync --assets "$ASSETS" "${LIMITS[@]}"
"${PILOT[@]}" --report --analysis "$D/pilot-sync"
cat "$D/pilot-sync/calibrations.csv"
"${PILOT[@]}" --phase compare --dry-run
```

条件ごとの両モデル合流で進む。各モデル50件の校正と両者の実際の重複、保存余裕を確認後に開始する。

```bash
"${PILOT[@]}" --phase compare --resume --assets "$ASSETS" "${LIMITS[@]}"
"${PILOT[@]}" --report --analysis "$D/pilot-report"
cat "$D/pilot-report/coverage.json" "$D/pilot-report/comparisons.csv"
```

## 5. 監視・停止・再開

別端末でDを復元する。STOPは停止時のみ作成。出力先ごとに独立する。

```bash
find "$D/pilot" -path '*/ledger/*.json' | wc -l
find "$D/pilot/rounds" -name '*.log' -print
touch "$D/pilot/STOP"
```

試行の保存と両プロセスの停止を確認する。未完了や異常では非ゼロ終了する。急な安全停止は未登録attemptを残す。再開時は同じWT・D、配列、資産、負荷区分、割当、ホストと起動セッションを使う。ホスト再起動を跨いだ単調時計の比較は拒否する。コード変更・校正変更・head有無変更・単独並列変更も拒否。両GPUの利用時間を再確認する。

```bash
test "$(git rev-parse HEAD)" = "$(cat "$D/code.sha")"
if test -f "$D/pilot/STOP"; then mv -n "$D/pilot/STOP" "$D/pilot/STOP.$(date +%s)"; fi
allocate_diag
read -rp '再承認されたphase sync / compare / all ' PHASE
"${PILOT[@]}" --phase "$PHASE" --resume --assets "$ASSETS" "${LIMITS[@]}"
"${PILOT[@]}" --report --analysis "$D/pilot-review-$(date +%s)"
```

## 6. 保存指令の観測診断と回収

GPUの要らない別検査。ソフトウェアMesa EGLが利用できる場合のみ行う。未導入ならシステムを変更せず対応環境に回す。OFTの公式prepare_observation比較には元の承認済みモデルvenvのPythonを明示する。重みは読まない。π0.5は既存の監査用前処理を使う。

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
bash h100.sh check_object_cpu.py
bash h100.sh observation_check.py --root "$D/dual/pi05/tail_b" --uid 0/0 --out "$D/obs-pi.json"
bash h100.sh observation_check.py --root "$D/dual/openvla_oft/tail_b" --uid 0/0 \
  --oft-python "$BASE/.venv-oft-h100/bin/python" --out "$D/obs-oft.json"
unset MUJOCO_GL PYOPENGL_PLATFORM LIBGL_ALWAYS_SOFTWARE EGL_PLATFORM __EGL_VENDOR_LIBRARY_FILENAMES
```

同じ初期状態から別環境で再生し、安定化10指令と時間、初回と各適用後の画像・180度反転・前処理・姿勢・グリッパ・積分状態、最初の差を照合する。completeは再生完了を示し、一致を意味しない。元ログとの状態差・例外も確認する。env_done、task_success、内部horizonと外部上限は別項目。first_close_commandは正の閉指令、first_two_pad_contactはrobosuiteで両指が同じ物体に接触した最初の適用番号であり、安定した持ち上げの証明には使えない。

A対Bは物理周期・OSC・物理予算を含む差。B対FIFOは更新間隔と採用位置が変わる。採用位置はB対head_dを主比較とする。sync_k対sync_dは実行長と再計画回数が変わる。B対sync_dは初回長、観測時点と採用位置が異なる。今回のp50だけでOverlapの低下幅は決められない。正式比較は両側が揃ったUIDで行い、暫定結果の分母と欠測数を併記する。

元データとwireはH100の元の絶対パスに保管する。完了した集計だけを軽量回収する。下記の一覧は実際の出力先に合わせて選ぶ。

```bash
ARCHIVE="$D/report-$(date +%s).tar.gz"
test ! -e "$ARCHIVE"
tar -C "$D" -czf "$ARCHIVE" code.sha serial-report dual-report load-comparison pilot-sync pilot-report
sha256sum "$ARCHIVE"
echo "$ARCHIVE"
```

手元の端末で実行する。

```bash
read -rp 'SSH接続先 ' HOST
read -rp '上記アーカイブ絶対パス ' REMOTE
LOCAL=$(mktemp -d ./causal-XXXXXXXX)
scp "$HOST:$REMOTE" "$LOCAL/"
sha256sum "$LOCAL/"*.tar.gz
```
