# OpenVLA-OFTの出力長と適用indexの比較

基準は `08292f86bac56eac83e951a447c53b8a78f78dca`。原論文v2のFIFOは残りceil(Kp)で次を要求する。本実験はnative50、仮想RTTゼロ、K=8を固定し、学習horizonが8の同一BF16モデルから12行を生成する。H12の追加位置・双方向Attentionは学習範囲外。5〜12番を使って時間indexが合っても旧Actionによる実際の状態が予測prefixの想定と一致する保証はない。[原論文v2](https://arxiv.org/abs/2610.05062v2)

|条件|観測境界|初回|定常|試行数|
|---|---|---|---|---|
| SYNC12 | 0,8,16,… | 1〜8 | 1〜8 | 2 Smoke＋20 Study |
| FIFO12 | 0,4,12,… | 1〜8 | 1〜8 | 同上 |
| ALIGN12 | 0,4,12,… | 1〜8 | 5〜12 | 同上 |

p50は4/8。定常は20 Action/s、2.5要求/s、観測年齢200〜550 ms。生成horizonを切り替えるのは独立したモデルプロセスの実ロード済み2モジュールだけ。チェックポイントのパラメータ数・MLPの1 Actionあたり7D入力幅は共通。モデル内部の56/84 placeholderとhead入力形状を各推論で検査し、normalized、raw、canonical、モデル入力を追跡する。実環境は従来の2画像・proprio、グリッパ変換、初期安定化10 step、warmup 2、seed7、budget220。WebSocketはRNG対策済みConnectionを使う。

## H100での手順

GPU作業はGPU0の割当確認後に行う。既存worktreeからfetchし、配布コミットの完全SHAを指定して別worktreeを作る。新しいtmux内のBashで実行する。

```bash
set -euo pipefail
BASE="$HOME/vla-reproduction"
OLD="$BASE/future-rng-08292f86bac5"
read -rp '配布SHA: ' REV
[[ $REV =~ ^[0-9a-f]{40}$ ]]
git -C "$OLD" fetch origin experiments/extended-horizon-fifo-20261208
git -C "$OLD" merge-base --is-ancestor "$REV" FETCH_HEAD
WT="$BASE/extended-${REV:0:12}"
git -C "$OLD" worktree add --detach "$WT" "$REV"
cd "$WT"
source experiments/future-state-lookahead/lab_env.sh
EXP="$WT/experiments/extended-horizon-fifo"
OFT="$BASE/.venv-oft-h100/bin/python"
OUT=$(mktemp -d "$RUNS/h12-${REV:0:12}-XXXXXXXX")
A1="$OUT/a1"; mkdir "$A1"
export PYTHONHASHSEED=7 CUDA_VISIBLE_DEVICES=0
show_space() {
  df -h "$OUT"
  if command -v quota >/dev/null && quota -s; then
    return 0
  fi
  echo '個人quotaを取得できません。dfの空きは共有FS全体の値です。'
}
show_space
nvidia-smi
"$SIM" -m unittest discover -s "$EXP" -p "test_*.py"
COMMON=(--suite libero_spatial --compatibility-root "$A1" --base "$BASE")
"$SIM" "$EXP/launch.py" "${COMMON[@]}" --output "$OUT/smoke" --phase smoke > "$OUT/design.json"
"$SIM" "$EXP/launch.py" "${COMMON[@]}" --output "$OUT/study" --phase study
```

### Task 0・6の固定観測を選ぶ

動画が保存されている既存H8 Spatial aligned-tail Studyの完了markerから、観測と動画の対応表を作る。対象はTask 0・6、trial 0〜9。H12出力を確認する前に選ぶ。

```bash
"$SIM" "$EXP/select_observations.py" list "$TAIL" "$OUT/candidates.tsv"
```

1. 各Taskでtrial 0から順に、表のepisodeにある `physics.mp4` を開く。`video_s` の前後をコマ送りし、`trace/action_trace.csv` の `completed`、`applied` のグリッパ指令、`state_after` の手先・対象物位置を突き合わせる。動画の第1フレームは最初のAction終了状態なので、境界nは0始まりのフレームn−1。n=0には動画フレームがなく、表のsnapshot列のNPZにある `agentview_image` と `robot0_eye_in_hand_image` で確認する。
2. 選択する行のstage列だけを編集する。各Taskの目安はS0を1件（initial）、接近中3件（before）、対象を把持している区間3件（grasp）、保持して運搬する区間3件（move）。閉指指令だけで把持成立と判定しない。曖昧な行は空欄にし、足りない区間を次のtrialから補う。
3. TSVを保存し、以下で選択リストと固定corpusを作る。各Taskで4段階がそろい、異なる観測SHAが10個以上あることを既存のfreeze処理が検証する。元のエピソードと動画は読み取り専用で使う。

```bash
"$SIM" "$EXP/select_observations.py" export "$OUT/candidates.tsv" "$OUT/selection.json"
"$SIM" "$EXP/compatibility.py" "$OUT/selection.json" "$A1/corpus.json"
# GPU0占有許可・空きを確認。2プロセスは逐次実行。
for H in 8 12; do
  "$OFT" "$EXP/serve.py" --plan "$OUT/design.json" --manifest "$BASE/h100-state/spatial-checkpoint-01.json" \
    --output-dir "$A1/h$H" --gpu-authorized --load-only --corpus "$A1/corpus.json" --horizon "$H"
done
sha256sum "$A1/corpus.json" "$A1"/h{8,12}/compatibility.json
"$SIM" "$EXP/launch.py" "${COMMON[@]}" --output "$OUT/smoke" --phase smoke --execute --gpu-authorized
"$SIM" "$EXP/report.py" "$OUT/smoke" "$OUT/smoke-report"
du -sh "$OUT"/{a1,smoke}
show_space
# 6件の監査・容量をレビュー後に実行
"$SIM" "$EXP/launch.py" "${COMMON[@]}" --output "$OUT/study" --phase study --smoke-run "$OUT/smoke" --execute --gpu-authorized
"$SIM" "$EXP/report.py" "$OUT/study" "$OUT/study-report" --references "$RUNS"
```

監視は `tail -F "$OUT"/smoke/attempt-*/model.log` と各試行log。Ctrl-Cでsupervisorを停止。再開は同じSHA・出力・引数に `--resume` を追加する。過去attemptを保持し、完了markerは再監査、未完了セルは新attemptへ。A1の差異は失敗ログを保持して停止。SRはゲートに使わない。実容量は試行長依存。最初の概算はSmokeのモデル参照用symlinkを辿らず、エピソードの使用量をAction・要求数ごとに測り最大220 Action、最大28要求、60試行に外挿する。

集計は監査済セルのWilson 95%、同一初期状態のMcNemar、成功時と共通成功の物理秒、要求RTT、index、観測年齢、prefixと同時刻の旧4 ActionのRMSEをCSV/JSONとPNGに出力する。first_close_commandは指令であり接触成立時刻とは区別する。旧比較元は `$RUNS/simple-study-20261204-021214`、`simple-spatial-p50-20261204-193625`、`short-20261205-libero_spatial-study`、`oracle-rng-08292f86bac5/new-runs`。新しいH12ペアと旧H8参考集団は別に扱う。

[CPU検証・Phase B調査](VALIDATION_JA.md)
