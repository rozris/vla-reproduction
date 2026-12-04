# H100でShort p50とChunk先頭skipを比較する

この手順は、Spatial・Object・Goal全30 Taskの**FIFO成功率**と、Spatial Task 0・6に限定した**同一TrialのFIFO対aligned_tail**を別々に測る。各Task 10試行。原論文 Figure 12 の約76%は図からの概算で、論文は各Task 30試行。先頭skipが論文の実装であるかは未確定。 [Beyond LLM Serving](https://arxiv.org/abs/2610.05062)

| 測定 | Smoke（動画あり） | Study | Action上限・最大物理時間 |
|---|---|---|---|
| Spatial FIFO | 既存Smokeを照合 | 既存Task 0・6のp50を20件、別runから残り8 Taskを80件。動画なし | 220・11秒 |
| Object FIFO | Task 0・6、Trial 0、p0/p50の4件 | 全10 Task × 10、p50、動画なし | 280・14秒 |
| Goal FIFO | 同じ4件 | 全10 Task × 10、p50、動画なし | 300・15秒 |
| Spatialの適用方式 | Task 0・6、Trial 0、p50、FIFO/tailの4件 | tailのみ同じ2 Task × 10、動画あり。対照は既存FIFO 20件 | 220・11秒 |

基準コミットは `ded5a498b6af7ed53a8fa80c3b50b0389564db74`。suite対応は `6ac9a77`、skip比較は `be15306`。本ディレクトリのlauncher・episode・evaluator・監査は固定版の `experiments/simplified-time-control/`、suite別サーバーは `tools/h100/serve_oft.py` を元にした。物理、初期安定化、モデル境界の記録には固定版の `physics.py`、`model_trace.py` を使う。上限は同梱OFTの `TASK_MAX_STEPS` に対応する。[評価器の基準版](https://github.com/rozris/vla-reproduction/tree/ded5a498b6af7ed53a8fa80c3b50b0389564db74/experiments/simplified-time-control) · [OFT公式評価コード](https://github.com/moojink/openvla-oft/blob/main/experiments/robot/libero/run_libero_eval.py)

## 1. 独立worktreeとDry Run

WSLなどのローカル端末から、普段使っている研究室向けSSH設定名で接続する。

```bash
read -rp '研究室のSSH接続名: ' LAB
ssh "$LAB"
```

以下は研究室サーバーのBashで実行する。初回だけ独立worktreeを作る。すでに途中版用のworktreeがある場合も別パスになる。

```bash
BASE="$HOME/vla-reproduction"
OLD="$BASE/simple-time-ded5a498b6af"
WT="$BASE/short-p50-20261205"
BR=experiments/short-p50-alignment-20261204
git -C "$OLD" fetch origin "$BR" &&
  git -C "$OLD" worktree add --detach "$WT" FETCH_HEAD
git -C "$WT" rev-parse HEAD
git -C "$WT" status --short
source "$WT/experiments/short-p50-alignment/h100_env.sh"
```

`h100_env.sh` はrun名・venv・環境変数を復元する。再接続時も**同じworktreeでsource**する。以後の手順はこのBashを使う。まずvenvとFFmpegの実体、LIBERO設定を確認し、6通りの計画を表示する。Dry RunはGPU照会・run出力先作成・重み取得を行わない。

```bash
"$MOD" -V
"$SIM" -V
"$SIM" -c 'from importlib.metadata import version; print({k: version(k) for k in ("mujoco","robosuite","numpy")})'
"$MOD" -c 'from importlib.metadata import version; print(version("torch"))'
command -v ffmpeg
ffmpeg -version | head -1
ffmpeg -hide_banner -encoders 2>/dev/null | grep libx264
ls "$LIBERO_CONFIG_PATH"
for suite in libero_object libero_goal libero_spatial; do
  for phase in smoke study; do short_run "$suite" "$phase"; done
done
```

既存実験の版はTorch 2.2.0+cu121、MuJoCo 3.3.2、robosuite 1.4.1、NumPy 1.26.4、FFmpeg 7.0.2-static。Object/Goalのpin作成前の計画では `manifest_sha256` はnull。例としてGoal Studyの計画は `suite=libero_goal, episodes=100, policy_action_budget=300, policies=["fifo_full"], video=false`。

## 2. CheckpointとNFS容量

| suite | 固定revision | 必要ファイルの合計（公開メタデータ） |
|---|---|---:|
| Spatial | `6d0231af0e48c5985f1ff86908f4674b84bc049b` | 既存manifestを再利用 |
| Object | `4c89574e1c538b6c102f43f0526d60a9d3650148` | 20ファイル、15,454,691,252 bytes |
| Goal | `c2d0f9fbbd82674683b397ff923168a12f6a307b` | 20ファイル、15,454,691,061 bytes |

モデルIDは `moojink/openvla-7b-oft-finetuned-libero-{spatial,object,goal}`。Spatial manifestのSHA256は `2ca38e6a23c4e883334e8dcc1642e54c603b9668831b110b83f3114817b0becd`。ObjectとGoalは次のブロックを**1 suiteずつ**使う。quotaコマンドで個人枠が分からない場合、取得前に研究室で確認する。 [Object](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-object) · [Goal](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-goal)

```bash
suite=libero_object                # 次は libero_goal
case "$suite" in
  libero_object) rev=4c89574e1c538b6c102f43f0526d60a9d3650148 ;;
  libero_goal)   rev=c2d0f9fbbd82674683b397ff923168a12f6a307b ;;
esac
model="moojink/openvla-7b-oft-finetuned-${suite/_/-}"
manifest="$STATE/${suite#libero_}-checkpoint-01.json"
prep=("$MOD" "$WT/tools/h100/prepare_checkpoint.py" --model-id "$model"
      --revision "$rev" --cache-dir "$HF_HOME/hub")
df -h "$BASE"
quota -s
ls -ld "$HF_HOME/hub/models--${model/\//--}/snapshots/$rev"
"${prep[@]}"                       # 計画のみ。snapshotがまだなければlsは失敗する
```

既存manifestがあればそのID・revision・snapshotを確認する。新規取得は個人quota、取得予算、アーカイブ用余裕を確認して許可を得た後に行う。モデルごとの上限GiBを `APPROVED_GIB` に設定する。

```bash
# 新規取得が必要な場合だけ
"${prep[@]}" --download --max-download-gib "${APPROVED_GIB:?取得承認済みの上限GiBを設定}" \
  --manifest "$manifest"
```

次の確認は既存・新規manifestに共通。出力するpinは初回だけ作成し、以後は照合する。実行時にサーバーはsnapshotの実ファイルのサイズ・digestも照合する。モデルのロードに必要な書き換えはrun固有の `checkpoint-view` 上で行う。

```bash
pin_checkpoint() {
  python3 - "$manifest" "$model" "$rev" <<'PY' || return 1
import json, pathlib, sys
p, model, rev = sys.argv[1:]
m = json.loads(pathlib.Path(p).read_text())
if (m["model_id"], m["resolved_revision"]) != (model, rev) or not pathlib.Path(m["snapshot"]).is_dir():
    raise SystemExit("checkpoint identity or snapshot mismatch")
print(len(m["files"]), "files", m["snapshot"])
PY
  local pin="$manifest.short-p50.sha256"
  if test -e "$pin"; then sha256sum -c "$pin"; else (set -C; sha256sum "$manifest" > "$pin"); fi
}
pin_checkpoint
```

実ログの大きさは画像・入力テンソル・圧縮率で変わる。既存H100の完了markerから1試行を選び、データ本体の容量を見積もる。動画ありの見積もりには新規Smokeの動画付き試行を使う。予算まで実行する仮定で、観測済み最大の1要求を使う。検証fixture、失敗attempt、アーカイブ・コピー、ファイルシステムの使用量を別に確保する。

```bash
episode_from_marker() {
  python3 - "$1" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
print(p.parent / json.loads(p.read_text())["episode"])
PY
}
ref=$(episode_from_marker "$ORIGINAL/task0-trial0-p50.json")
for suite in libero_object libero_goal; do "$SIM" "$EXP/storage.py" "$ref" --suite "$suite" --phase study; done
# Spatialの動画付きSmoke完了後
ref=$(episode_from_marker "$(short_run_dir libero_spatial smoke)/task0-trial0-p50-aligned_tail.json")
"$SIM" "$EXP/storage.py" "$ref" --suite libero_spatial --phase study
```

## 3. Spatialの追加80件

添付の `run_spatial_p50_remaining.py` は固定worktreeの外に置く。下記は `$BASE/run_spatial_p50_remaining.py` に置いた例。元のSmoke・Studyの計画と全件完了を読み、Task 1,2,3,4,5,7,8,9 のみを列挙する。既存の動画再測定は標本に加えない。

```bash
wrapper="$BASE/run_spatial_p50_remaining.py"
printf '%s  %s\n' 4ad580cc33548d1135bf99416083d8591636c29b2d1f5959a12831e95033a882 "$wrapper" | sha256sum -c -
"$SIM" "$wrapper" --output "$EXTENSION"     # Dry Run
```

実行許可後に次節と同じtmux内で `CUDA_VISIBLE_DEVICES=0 "$SIM" "$BASE/run_spatial_p50_remaining.py" --output "$EXTENSION" --execute --gpu-authorized` を実行する。再開は同じコマンドに `--resume` を加える。検証用の固定Actionで対象Taskが早期終了した場合は、そのTaskのverifyログを保全して調べる。

## 4. GPU0でSmoke、レビュー後にStudy

以下は研究室でGPU0の利用許可を得た後の操作。suiteを逐次実行する。モデルとEGLは同じ物理GPU0（UUID `GPU-42b71344-e33b-7098-6a17-316832e40bd3`）。実行器は開始前に10秒間の利用率0%・compute PIDなしを確認する。同時に他ユーザーが起動できる共有機なので、予約は研究室の運用に従う。モデルのportは `127.0.0.1:8765`。

```bash
tmux new-session -s short-p50
# tmux内。再接続先や別paneでも同じ行でパスを復元
source "$HOME/vla-reproduction/short-p50-20261205/experiments/short-p50-alignment/h100_env.sh"
suite=libero_object               # 次に libero_goal、方式比較は libero_spatial
export CUDA_VISIBLE_DEVICES=0
short_run "$suite" smoke --execute --gpu-authorized
```

Smoke終了後は4つのmarker、各 `timing_audit.json`、動画、p0/p50の成否、モデルID・revision・実効 `unnorm_key`、初期状態、仮想RTTを確認する。Spatialでは両方式の初回Chunk、最初の8 Actionと状態を比較する。Object/Goalでp0から成績が悪ければ、本測定の前にcheckpoint・正規化・操作動画を確認する。p0の2試行だけでsuiteの同期成功率は推定できない。次のゲートはGPUを使わず、Studyのplanと照合してSmokeを再監査する。

```bash
smoke=$(short_run_dir "$suite" smoke)
(set -o pipefail; short_run "$suite" study | "$SIM" "$EXP/gate.py" "$smoke")
find "$smoke" -name physics.mp4 -o -name episodes.csv -o -name policy_metadata.json
# レビューと本測定の許可後
short_run "$suite" study --execute --gpu-authorized
```

tmuxから離れるときは `Ctrl-b d`、戻るには `tmux attach -t short-p50`。新規paneで進捗を見る例を示す。既存run名は上書きできない。中断はランナーのpaneで `Ctrl-C`。自分が起動した子プロセスをランナーが片付けたら、同じworktree・pin・suite・phaseのまま再開する。監査済みmarkerを再検査し、残りは新しいattemptに書く。別プロセスがport/GPUを使用中なら解放を待つ。

```bash
source "$HOME/vla-reproduction/short-p50-20261205/experiments/short-p50-alignment/h100_env.sh"
suite=libero_object
phase=study
out=$(short_run_dir "$suite" "$phase")
find "$out" -maxdepth 1 -name 'task*.json' | wc -l
find "$out" -name invalid.json -o -name model.log -o -name 'verify-*.log'
# 既に中断したrunを再開する場合だけ
CUDA_VISIBLE_DEVICES=0 short_run "$suite" "$phase" --execute --gpu-authorized --resume
```

## 5. 集計とデータ辞書

```bash
export_dir=$(mktemp -d "$BASE/short-export.XXXXXXXX")
obj=$(short_run_dir libero_object study)
goal=$(short_run_dir libero_goal study)
tail_study=$(short_run_dir libero_spatial study)
"$SIM" "$EXP/results.py" "$ORIGINAL" "$EXTENSION" "$obj" "$goal" > "$export_dir/short.json"
"$SIM" "$EXP/results.py" --paired "$ORIGINAL" "$tail_study" > "$export_dir/paired.json"
```

`short.json` は既存20＋追加80＋Object 100＋Goal 100を再監査する。全300件有効で正式なShort SRを出す。`by_task` の `sr_valid` と `sr_planned` は、有効数・計画数をそれぞれ分母にする。成功時間は成功試行の平均をTask等重みで集計し、成功0件のTaskはnull、寄与したTask数は `success_task_count`。欠測・invalidでは `complete=false`、終了コード1。予算到達は有効な失敗。重複や設計の混在はエラー。並行して測定中のJSONは中間値として扱う。

`paired.json` は20ペアについて初期状態・初回Chunk・先頭8 Actionまでの軌跡を照合し、成否の対応表、B−Aの成功率差、共通成功試行の時間・Action数の差を出す。要求頻度は定常状態でAが8 Action毎、Bが4 Action毎。先頭skipは相対Actionとグリッパ指令にも及ぶ。動画上の初回把持を確認するときは、最初の閉指令と把持成立を区別する。接触力は保存していないため `confirmed_first_grasp` はnull。動画があれば対象物の持ち上がりを確認したフレーム、物理時刻、EEF位置を記載し、判別不能も記録する。既存FIFOの動画再測定は参考映像として元Trialと紐付ける。

| 出力 | 読み方 |
|---|---|
| run直下の `plan.json`、`task*-*.json` | commit・コードSHA、suite・予算・pin・設計と、監査を完了した試行への相対パス |
| `attempt-*/model/{startup,policy_metadata}.json`、試行の `configuration.json` | GPU・ライブラリ情報、実dtype・正規化、初期状態hash、model session・warmup参照 |
| `trace/observations/*.npz`、`model/requests/<session>/*.{json,npz}` | L0の2画像・proprio、モデルに渡した実テンソル（BF16は全bitをuint16保存）、予測rawとcanonicalの全8×7、SHA。要求IDの最初の2件はwarmup |
| `trace/inference_requests.csv`、`trace/actions/*.npz` | capture完了数・時刻、install・first apply、予定index、使用・skip・終端未使用index、全生成Action |
| `trace/action_trace.csv`、`trace/events.jsonl` | request ID・生成元の1始まりindex・適用順、raw・環境に渡した値、適用前後の状態、stalenessと同時刻のイベント順 |
| `trace/episodes.csv`、`timing_audit.json`、`physics.mp4` | 成否・予算・各時計・監査。動画はAgentview 256×256・20fps。1始まりのフレームnはn番目のAction終了状態 |

共通設定はBF16・compile OFF・仮想RTT zero・seed 7・環境seed 0・500ms安定化・warmup 2回。Actionごとに50msの物理が進む（2ms積分×25）。終了判定が先で、stall中は物理停止。zero条件では適用N回に対して `physics_elapsed_sec`、`elapsed_virtual_sec`、`task_time_sum_sec` はいずれも0.05N。実推論とI/Oを含む壁時計は `host_wall_sec` 等で別に読む。

Bの例はn=0でAを要求、n=4でBを要求、n=8でBをinstallしてB1..4をskipし、**B5の適用前**にCを要求する。各要求で `8 = used + alignment_skipped + terminal_unused`。未installのpendingは8個すべてが終端未使用。220 Actionで未成功なら要求55（warmup別）、install 54、skip 212、終端未使用8、物理11秒。定常の物理stalenessはFIFOで200–550ms、tailで200–350ms。初回Chunkや終端を含む全試行平均とは区別する。

## 6. アーカイブとWSL回収

全run停止・集計完了後、同じシェルの `export_dir` を使う。以下は研究の入力となった旧run、新しいSmoke/Study、manifest、添付wrapper、集計の一式。旧動画再測定を添える場合は別runのまま入れる。NFSの空き枠を再確認する。GNU tarは既定でsymlinkをたどらない。次の例はcheckpoint-viewのみ除外する。

```bash
(
  set -eu
  cd "$BASE"
  roots=("h100-runs/${ORIGINAL##*/}" "h100-runs/${EXTENSION##*/}" h100-runs/simple-smoke-20261204-010910)
  for suite in libero_object libero_goal libero_spatial; do
    for phase in smoke study; do dir=$(short_run_dir "$suite" "$phase"); roots+=("h100-runs/${dir##*/}"); done
  done
  if [[ -d h100-runs/simple-p50-video-20261204-170840 ]]; then roots+=(h100-runs/simple-p50-video-20261204-170840); fi
  set -C
  tar --exclude='*/checkpoint-view' -czf - "${roots[@]}" \
    run_spatial_p50_remaining.py h100-state/{spatial,object,goal}-checkpoint-01.json \
    h100-state/{object,goal}-checkpoint-01.json.short-p50.sha256 \
    -C "$export_dir" short.json paired.json > "$export_dir/runs.tar.gz"
  cd "$export_dir"
  tar -tzf runs.tar.gz > members.txt
  sha256sum runs.tar.gz > SHA256SUMS
  sha256sum -c SHA256SUMS
)
echo "$export_dir"                  # WSL側で指定する絶対パス
```

WSLのBashで新しい保存先へ取得し、検算する。

```bash
read -rp '研究室のSSH接続名: ' LAB
read -rp 'サーバーのexport_dir絶対パス: ' REMOTE_DIR
local_dir=$(mktemp -d "$PWD/short-results.XXXXXXXX")
scp "$LAB:$REMOTE_DIR/runs.tar.gz" "$LAB:$REMOTE_DIR/SHA256SUMS" "$local_dir/"
(cd "$local_dir" && sha256sum -c SHA256SUMS)
```

200MiBごとの分割ZIPが必要な場合は、サーバーで追加容量を確認し、完成したtarを `(cd "$export_dir" && zip -0 -s 200m runs-split.zip runs.tar.gz && sha256sum runs-split.z* > SPLIT-SHA256SUMS)` とする。WSLでは `scp "$LAB:$REMOTE_DIR/runs-split.z*" "$LAB:$REMOTE_DIR/SPLIT-SHA256SUMS" "$LAB:$REMOTE_DIR/SHA256SUMS" "$local_dir/"` で全巻を取得する。新規ディレクトリ内で `sha256sum -c SPLIT-SHA256SUMS`、`zip -s 0 runs-split.zip --out joined.zip`、`unzip joined.zip`、`sha256sum -c SHA256SUMS` の順に検算する。

## 7. CPUでの再検証

実行環境はLinux、Python 3.10、MuJoCo 3.3.2、robosuite 1.4.1、NumPy 1.26.4、Torch 2.2.0+cpu、Mesa llvmpipe。Cloudで使った条件を下に示す。`SIM` はこれらが入ったPython、`LIBERO_CONFIG_PATH` は利用可能なBDDL・assets・初期状態への設定、`WT` はこのworktree、`EXP` は本ディレクトリとする。CPU版のWebSocket試験にはTorchとwebsocketsの同期APIも必要。

```bash
export PYTHONPATH="$WT/openvla-oft:$WT/LIBERO"
export CUDA_VISIBLE_DEVICES='' LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
out=$(mktemp -d)
(
  set -e
  cd "$EXP"
  "$SIM" -m unittest discover -v
  for suite in libero_object libero_goal; do
    for task in 0 6; do
      "$SIM" verify_libero.py --suite "$suite" --task "$task" --output "$out/$suite-$task"
    done
  done
  for task in 0 6; do "$SIM" verify_alignment.py --task "$task" --output "$out/spatial-$task"; done
  cd "$WT/experiments/simplified-time-control"
  "$SIM" -m unittest test_scheduler test_operations test_model_trace -v
)
```

CPU用のシェル設定をH100の実行paneへ持ち込まないこと。サーバーでのFFmpeg・EGL・BF16実モデルの経路は各suiteのSmokeで初めて確認する。Cloud側で実行した範囲と測定値は [検証記録](VALIDATION_JA.md) を参照。
