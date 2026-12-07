# 未来状態の先読み評価

主環境の旧Chunkに残るActionを独立したLIBERO環境で先に実行し、予測した境界の2画像・Proprioから次の8 Actionを生成する。モデルや主環境への指令は共通。親版は `1e3857b4596b2029b381bc17bf378b2f2714c34d`。[CPU検証結果](VALIDATION_JA.md)

| 条件 | 新Chunkへの入力 | 定常適用数／推論 |
|---|---|---:|
| A 同期 p0 | 主環境の次Chunk開始状態 | 8 |
| B FIFO | L Action前の主環境 | 8 |
| C Oracle | 残りL Actionをnative stepしたshadowの終端観測 | 8 |
| D gain_mismatch | shadowだけXYZ指令を(1+δ)倍、native範囲へclip。同じ対象時刻 | 8 |
| E aligned_tail | 既存の比較用ログ | 4 |

p=0/10/25/50ではL=0/1/2/4。真値とのビット単位の一致はCに要求し、Dは符号付きδ=−0.25/−0.10/+0.10/+0.25を別runに固定する。閉ループ精度の仮想サービス時間はzero。ホスト上の先読み→推論→主環境の順序は逐次。Dで予測だけが成功しても主環境は継続する。予測不能で次Chunkを適用できない場合は有効失敗。主環境の成功・予算到達が優先する。

## CPUで再現する

既存のCPU検証用Python、LIBERO設定、Mesa EGLを使う。空き領域に新規の出力先を作る。研究室GPUのpaneとは別シェルで実行する。

```bash
cd "$WT/experiments/future-state-lookahead"
export PYTHONPATH="$WT/openvla-oft:$WT/LIBERO" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=''
OUT=$(mktemp -d)
"$SIM" -m unittest discover -v
"$SIM" verify_shadow.py --output "$OUT/clone"
"$SIM" verify_contact.py "$OUT/contact.json"
"$SIM" verify_policy.py "$OUT/policies"
```

`shadow.py` は固定版3.3.2のネイティブ `mj_copyData` を使用する。独立生成したモデルの可変body位置・姿勢、site色を同期し、コンパイル済みモデルのバイナリを照合してからデータを転写する。OSCの目標・履歴、robotの各buffer、gripper.current_action、環境の時刻・done・観測キャッシュ、Observableのサンプリング状態を個別に複製する。補間器ありのOSCは拒否。Python・NumPyのグローバルRNGはshadow専用の保存／復元区間に閉じる。GL・sim・controllerは独立生成し、step/capture時に所有するGL contextを選択する。対象環境外のcontrollerや確率的ポリシーへの一般化は未検証。

## H100の取得とDry Run

WSLから普段のSSH設定名で接続する。サーバー側のBashで以下を実行する。

```bash
BASE="$HOME/vla-reproduction"
OLD="$BASE/simple-time-ded5a498b6af"
WT="$BASE/future-lookahead-20261207"
read -rp "使用する配布コミットの40桁SHA: " REV
[[ $REV =~ ^[[:xdigit:]]{40}$ ]] &&
  git -C "$OLD" fetch origin experiments/future-state-lookahead-20261207 &&
  git -C "$OLD" merge-base --is-ancestor "$REV" FETCH_HEAD &&
  git -C "$OLD" worktree add --detach "$WT" "$REV"
git -C "$WT" rev-parse HEAD
source "$WT/experiments/future-state-lookahead/lab_env.sh"
ls "$REF/plan.json" "$TAIL/plan.json"
sha256sum "$BASE/h100-state/spatial-checkpoint-01.json"
quota -s
df -h "$BASE"
ffmpeg -version | head -1
```

既存Spatial manifestの期待SHA256は `2ca38e6a23c4e883334e8dcc1642e54c603b9668831b110b83f3114817b0becd`、revisionは `6d0231af0e48c5985f1ff86908f4674b84bc049b`。モデルはOpenVLA-OFT BF16。Spatial追加80件の報告パスは `simple-spatial-p50-20261204-193625`。今回のTask 0・6は `REF` と `TAIL` を使う。

```bash
future_run smoke fifo 0 0
for p in 50 10 25; do
  future_run smoke fifo "$p" 0
  future_run smoke oracle "$p" 0
  future_run study oracle "$p" 0
  for d in -0.10 +0.10 -0.25 +0.25; do
    future_run smoke gain_mismatch "$p" "$d"
    future_run study gain_mismatch "$p" "$d"
  done
done
```

すべて既定は計画表示。各SmokeはTask 0・6 × Trial 0で2件、各Studyは同2 Task × 10で20件。p50でA/B/C Smoke 6件、D Smoke 8件、C Study 20件、D Study 80件。p10/25のC/D Studyは追加200件。各pの追加Smokeは別枠。δ表記はファイル名にも使うので、再開時も例の符号と小数桁を維持する。

## 利用許可後のSmoke・Study・再開

サーバーで `tmux new -s future-v2` を開始し、以下をpane内で実行する。物理GPU0の指定UUID、10秒連続idle、外部PID・port 8765の監視を行う。

```bash
source "$HOME/vla-reproduction/future-lookahead-20261207/experiments/future-state-lookahead/lab_env.sh"
export CUDA_VISIBLE_DEVICES=0
go=(--execute --gpu-authorized)
future_run smoke fifo 0 0 "${go[@]}"
future_run smoke fifo 50 0 "${go[@]}"
future_run smoke oracle 50 0 "${go[@]}"
```

3 Smokeの動画・生成元・監査を確認する。C Studyには同じpのC/B SmokeとA Smokeを渡す。ゲートが新旧FIFO回帰、同期とOracleの全軌跡・モデル入力を照合し、Oracle Studyでは試行ごとに既存同期とも照合する。過去の全NPZが必要。結果の人数や成功数だけではゲートを通過できない。

```bash
# レビュー・許可後、H1
future_run study oracle 50 0 "${go[@]}"
# Dは同じδのSmokeを追加。各段階でログ・空き容量・実行許可を確認
future_run smoke gain_mismatch 50 -0.10 "${go[@]}"
future_run study gain_mismatch 50 -0.10 "${go[@]}"
```

DのSmoke後に `"$SIM" "$EXP/storage_future.py" "$(future_dir smoke gain_mismatch 50 -0.10)"` で20件分のオンラインとオフライン成果物を見積もる。残る3つのδにも同じ手順を使う。p10/25への拡張はp50の結果確認・別途承認後。新規runの作成は排他的で、完了markerは監査後に作る。別paneで下記を使う。

```bash
source "$HOME/vla-reproduction/future-lookahead-20261207/experiments/future-state-lookahead/lab_env.sh"
RUN=$(future_dir study gain_mismatch 50 -0.10)
find "$RUN" -maxdepth 1 -name 'task*.json' | wc -l
find "$RUN" -name invalid.json -o -name model.log
du -sh "$RUN"
```

離脱はCtrl-b d、再接続は `tmux attach -t future-v2`。停止はランナーのpaneでCtrl-C。再開例は `CUDA_VISIBLE_DEVICES=0 future_run study gain_mismatch 50 -0.10 --execute --gpu-authorized --resume`。同一planのmarkerを再監査して、未完了分を新規attemptに保存する。

## 証跡・全target再推論・集計

`events.jsonl` の連番と単調時計から観測生成・モデル受領・適用順を再構築する。`input-N.npz` は実際の要求、`chunk-N.npz` はraw/canonical、`pred-N` と `true-N` は同じ主Action境界の予測と真値。`checksums.json` は保存NPZのSHA256。モデル側の入力テンソルは別sessionのserver JSON/NPZにある。初回要求はforecastに含めず、残予算≤LならC/Dの次要求を省略する。p50・220 Action非成功ならmain 5500 ticks、shadow 2700 ticks、28要求、27 forecast。安定化とwarmupは別。

```bash
D=$(future_dir study gain_mismatch 50 -0.10)
C=$(future_dir study oracle 50 0)
O="$RUNS/future-offline-p50-minus010"
"$SIM" "$EXP/offline.py" "$D" --output "$O"    # 計画表示
# オンライン終了・GPU再利用許可後、別サーバーの別sessionで全install済み予測を再推論
CUDA_VISIBLE_DEVICES=0 "$SIM" "$EXP/offline.py" "$D" --output "$O" --execute --gpu-authorized
EXPORT=$(mktemp -d "$BASE/future-export.XXXXXXXX")
"$SIM" "$EXP/report_future.py" --sync-fifo "$REF" --tail "$TAIL" "$C" "$D" > "$EXPORT/report.json"
EP=$("$SIM" -c 'import json,pathlib,sys; r=pathlib.Path(sys.argv[1]); print(r/json.loads((r/"task0-trial0.json").read_text())["episode"])' "$D")
"$SIM" "$EXP/figures.py" "$EXPORT/report.json" "$EXPORT/figures" --offline "$O" --episode "$EP"
```

集計には全対象Studyパスを指定する。欠測、invalid、予測不能を分け、Task等重みSRは全計画試行が有効な場合に出す。オフラインでは予測入力を先に再推論してオンライン出力・入力テンソルと照合し、同じTrial・targetの実観測からの出力と比較する。参照Actionとの差は精度の補助指標。閉指令のタイミングだけでは把持成立は判定できない。図6にはn=8に到達した動画付き試行を選ぶ。

## 結果の回収

全run停止後に、上の変数が有効なシェルで対象を指定する。他の符号・pのrunやSmokeも必要分を配列に加える。NFS個人quotaのほか、保存済みデータ＋アーカイブ＋分割版の容量を確認する。

```bash
(
  set -euC
  cd "$RUNS"
  dirs=("${REF##*/}" "${TAIL##*/}" "${C##*/}" "${D##*/}" "${O##*/}")
  for dir in future-v2-smoke-*; do [[ ! -d "$dir" ]] || dirs+=("$dir"); done
  tar --exclude='*/checkpoint-view' -czf - "${dirs[@]}" -C "$EXPORT" report.json figures \
    -C "$BASE/h100-state" spatial-checkpoint-01.json > "$EXPORT/runs.tar.gz"
  cd "$EXPORT"
  tar -tzf runs.tar.gz > members.txt
  sha256sum runs.tar.gz > SHA256SUMS
  sha256sum -c SHA256SUMS
)
echo "$EXPORT"
```

tarの既定でsymlinkは追跡しない。WSL側では `scp "$LAB:$REMOTE/runs.tar.gz" "$LAB:$REMOTE/SHA256SUMS" .` を新規ディレクトリで実行して `sha256sum -c SHA256SUMS`。LABはSSH接続名、REMOTEは表示されたEXPORTの絶対パス。200MiB分割が必要ならサーバーのEXPORTで `zip -0 -s 200m split.zip runs.tar.gz && sha256sum split.z* > SPLIT-SHA256SUMS`。WSL側でsplit.z*と両チェックサムを取得し、`sha256sum -c SPLIT-SHA256SUMS && zip -s 0 split.zip --out joined.zip && unzip joined.zip && sha256sum -c SHA256SUMS` を実行する。
