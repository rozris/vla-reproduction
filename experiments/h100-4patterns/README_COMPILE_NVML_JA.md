# compile・GPU電力計測の分離ラッパー（修正版）

`ed67e95` の追加モジュールを修正したものです。モデル起動には既存の
`tools/h100/serve_oft.py` を再利用します。既存の `run_sweep.py`、`paired_study.py`、
`build_overlay.py`、閉ループ評価コード、H100の2つのruntime lock、既存結果は変更しません。
修正は別ブランチ `codex/fix-compile-nvml-integration` にあります。mainへのマージは行いません。

**研究室H100でのcompile・モデルロード・NVML実測・LIBERO実行は未検証です。**
GPU利用許可と割当GPUを確認してから、後述のGPUスモークを実行してください。
CPU確認の内容と制約は [検証報告](VALIDATION_COMPILE_NVML_JA.md) を参照してください。

## 動作と依存関係

| 機能 | 修正後の動作 |
|---|---|
| compile OFF（既定） | 元の起動処理を実行。compile・prewarmを呼ばない。4bit/BF16可 |
| compile ON | BF16限定。`backend.parts[0].vision_backbone.forward` と `language_model.forward` をcompile。実際の `predict_action()` から到達する経路を対象とする |
| compile mode | `off / default / reduce-overhead / max-autotune` |
| prewarm | ON時はLIBERO-Spatial全タスクの異なる言語指示で推論し、各回CUDA同期・(8,7) Actionを検証。Python/NumPy/PyTorch RNGを復元 |
| 起動保護 | 単一GPU、利用許可、既存出力拒否、Transformers/dlimp fork検証、manifestのimmutable snapshotからruntime view作成、TF GPU無効化、seed/cuDNN設定を元のlauncherから引き継ぐ |
| 通信 | 元のprotocol/action_space・checkpoint revision・server_instance等を保持。compile情報追加後に契約hashを再計算し、保存JSONとhandshakeに同じdictを使用 |
| study接続 | 子プロセス内で実際の `Sweep.start()` のPopenを差し替え。初回・再起動ともwrapperを起動。シミュレータの引数と評価処理は維持 |
| NVML OFF（既定） | NVML import・電力照会・サンプリングthreadを使わない。無効/未測定はJSON `null` |
| NVML ON | physical GPU UUIDを照合。`pynvml`優先、初期化不可なら同じUUIDへの`nvidia-smi`（timeout付き）にfallback |
| 出力 | 呼出しごとの新しい `--output-dir` が必須。古いlatestポインタを読まない。子プロセス失敗時も今回の出力だけに記録 |

モデル側は既存lockの `torch==2.2.0+cu121`、`triton==2.2.0`、専用Transformers fork、
`numpy==1.26.4`、`websockets==15.0.1` をそのまま使います。CUDA Toolkit 12.5やdriverを変更しません。
Inductor/TritonのH100実行には実機確認が必要です。ホストのC++コンパイラ（`c++ --version`）も確認してください。
不足時は環境情報を記録し、管理者に相談してください。

任意のNVML bindingは `requirements-energy.txt` で `nvidia-ml-py==12.560.30` と
pure-Python wheelのSHA256を固定しています。Pythonの追加依存はありません。
既存venvには追加せず、監視用venvへインストールできます。`pynvml` という別distributionの導入は不要です。

Table 5のmax-autotuneを試すための実装ですが、論文のコンパイル範囲と完全同一とは断定しません。
画像/言語バックボーンのforwardが対象で、マルチモーダルprojector・proprio projector・Action Headはeagerです。
`fullgraph=False` のためgraph break、再compile、cache上限によるeager実行があり得ます。
prewarm完了だけで高速化を認定せず、H100のログ・定常RTTで確認してください。
現在の対象はLIBERO-Spatialのみです。4bitではcompile OFFを使ってください。

## 1. 既存ファイルを上書きせず取得

下記は研究室で使われているディレクトリ構成の例です。実際のcloneの場所に合わせて `SOURCE` を指定してください。
秘密鍵のパスや認証情報をスクリプトへ書く必要はありません。

```bash
BASE="$HOME/vla-reproduction"
SOURCE="$BASE/vla-reproduction-h100-port"  # 既存clone。実際の場所へ変更可

git -C "$SOURCE" fetch origin codex/fix-compile-nvml-integration
FEATURE_SHA="$(git -C "$SOURCE" rev-parse FETCH_HEAD)"
FEATURE_DIR="$BASE/h100-feature-fix-${FEATURE_SHA:0:12}"
# 既存ディレクトリがある場合は上書きせず停止する
# fetchは既存作業ブランチを動かさない。add --detachは新しい作業場所を作る
git -C "$SOURCE" worktree add --detach "$FEATURE_DIR" "$FEATURE_SHA"
TOOLS="$FEATURE_DIR/experiments/h100-4patterns"

# 既存のpaired studyが要求する評価元はd1a5db3に固定。
# 既存checkoutが別commitでも切替・resetせず、評価専用worktreeを新設する
EVAL_REPO="$BASE/h100-evaluator-d1a5db3"
git -C "$SOURCE" worktree add --detach "$EVAL_REPO" \
  d1a5db35551d73de2f4b147588d287c25998fe11
MODEL_PY="$BASE/.venv-oft-h100/bin/python"
SIM_PY="$BASE/.venv-libero-h100/bin/python"
```

再利用するworktreeが既にある場合は `git rev-parse HEAD` と `git status --short` で
commit一致・tracked変更なしを確認して、そのパスを変数へ設定します。上記addを繰り返す必要はありません。
4ファイルだけを過去のTOOLSへ上書きする旧手順は使いません。
`paired_study.py / run_sweep.py / build_overlay.py / verify_controller_contract.py / verify_action_chunks.py`
も同じfeature checkoutにある必要があります。元ファイルは変更せず、監査用contractスクリプトのパスだけを
今回の出力へ作ったコピーで調整します。

## 2. CPU確認と監視環境

```bash
# モデルvenvに既存のnumpy/websockets/torchが入っていることが前提。
# real model / CUDA / NVMLは使わず、実通信とCPU Torch Dynamo経路を検証する
CUDA_VISIBLE_DEVICES=-1 "$MODEL_PY" "$TOOLS/run_paper_features.py" --preflight

# NVML binding専用venv。既存モデル・シミュレータvenvには触れない
MONITOR_ENV="$BASE/.venv-h100-monitor"
if [ ! -x "$MONITOR_ENV/bin/python" ]; then
  python3 -m venv "$MONITOR_ENV"
fi
MONITOR_PY="$MONITOR_ENV/bin/python"
"$MONITOR_PY" -m pip install --no-deps --only-binary=:all: --require-hashes \
  -r "$TOOLS/requirements-energy.txt"
"$MONITOR_PY" -m pip check

# OFF確認はGPU不要。出力先は毎回新しくする
"$MONITOR_PY" "$TOOLS/nvml_energy.py" --gpu 0 --duration 1 --off
```

NVML bindingを導入せず標準Pythonでrunnerを動かす場合も、同じUUIDの `nvidia-smi` にfallbackできます。
ただし50msごとのプロセス起動は監視負荷を増やすため、測定にはNVMLを推奨します。
`--preflight` はNumPy/websocketsが必要で、Torch不在時は実Dynamo経路の2テストをskipします。
監視専用venvではなくモデルvenvでpreflightを実行してください。

## 3. GPUを使わないDry Run

```bash
GPU_INDEX=0  # 利用許可されたphysical nvidia-smi index。2枚同時使用しない
RUN_ID="$(date +%Y%m%d-%H%M%S)-$$"
OUT="$BASE/h100-runs/feature-smoke-$RUN_ID"
"$MONITOR_PY" "$TOOLS/run_paper_features.py" \
  --repo "$EVAL_REPO" --base-directory "$BASE" --output-dir "$OUT" --gpu "$GPU_INDEX" \
  --compile-mode max-autotune --nvml-energy on \
  --phase fixed --periods 50 --tasks 1 --trials 1 --hold-stall zero_delta --dry-run
```

Dry Runは起動予定コマンド・source SHA256・設定を表示するだけです。
GPU照会・モデルダウンロード・出力作成は行いません。コマンド内の `BATCH` は実行時に決まるstudyフォルダのプレースホルダです。

## 4. GPU利用許可後のロード・計測スモーク

以下は利用許可・割当を確認した後に実行します。割当が異なるなら `GPU_INDEX` を変更してください。
EGLのphysical device対応は別途 `tools/h100/check_simulator.py` の既存手順で確認してください。
モデルは測定対象UUIDで起動し、シミュレータの数値EGL選択は元のstudyどおりです。

```bash
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export H100_GPU_AUTHORIZED=YES
# OFTのhelper importではEGLコンテキストを作らない。既存モデル起動と同じ設定
export MUJOCO_GL=glfw
unset PYOPENGL_PLATFORM
export PYTHONHASHSEED=7
export LIBERO_CONFIG_PATH="$BASE/h100-state/libero-config"

# NFS容量・書込み負荷を避け、許可された一時領域に利用者専用cacheを作る
COMPILE_CACHE="$(mktemp -d "${TMPDIR:-/tmp}/oft-compile-${USER}-XXXXXX")"
export TORCHINDUCTOR_CACHE_DIR="$COMPILE_CACHE/inductor"
export TRITON_CACHE_DIR="$COMPILE_CACHE/triton"

# NVML read-onlyスモーク。エラー/欠測はnull、valid=false、終了code非0
"$MONITOR_PY" "$TOOLS/nvml_energy.py" --gpu "$GPU_INDEX" --duration 2 \
  --output-dir "$BASE/h100-runs/nvml-smoke-$RUN_ID"

# まずOFFで既存モデルロードを確認。出力は新規
"$MODEL_PY" "$TOOLS/compile_wrapper.py" --repo "$EVAL_REPO" \
  --manifest "$BASE/h100-state/spatial-checkpoint-01.json" --precision bf16 \
  --compile-mode off --gpu-authorized --load-only \
  --output-dir "$BASE/h100-runs/load-off-$RUN_ID"

# 次にON。全Spatial言語指示のprewarmを完了後にmetadataを書いて終了
# 初回compileは重いので、未確認のまま本測定へ進まない
"$MODEL_PY" "$TOOLS/compile_wrapper.py" --repo "$EVAL_REPO" \
  --manifest "$BASE/h100-state/spatial-checkpoint-01.json" --precision bf16 \
  --compile-mode max-autotune --prewarm-suite libero_spatial --gpu-authorized --load-only \
  --output-dir "$BASE/h100-runs/load-compile-$RUN_ID"
```

モデル取得済みmanifestの `snapshot / resolved_revision / files` を使います。暗黙のHF downloadはしません。
元cacheのconfig/codeを変更せず、新規出力の `checkpoint-view` へコピーし、重みはsymlinkします。
追加モデルコピーは不要です。NFS quotaとcache/ログ容量は利用者側でも確認してください。
standalone wrapperで数値CUDA指定を使うときはCUDAとnvidia-smiの対応を確認するか、割当GPUのUUIDを指定してください。

## 5. 同期・非同期スモークとEq.(5)

ロードとEGLの確認後、同じ1タスクに対して同期1条件・非同期Overlap 3条件を各1試行（計4エピソード）で実行します。
下の例は50ms、BF16、Action Chunk=8、seed=7です。
`--hold-stall zero_delta` は既存paired studyの既定値です。過去比較には保存済み設定と同じ値を指定してください。
`hold_target` を使う比較は別出力へ保存します。

```bash
"$MONITOR_PY" "$TOOLS/run_paper_features.py" \
  --repo "$EVAL_REPO" --base-directory "$BASE" --gpu "$GPU_INDEX" --gpu-authorized \
  --output-dir "$OUT-off" --compile-mode off --nvml-energy off \
  --phase fixed --periods 50 --tasks 1 --trials 1 --hold-stall zero_delta

"$MONITOR_PY" "$TOOLS/run_paper_features.py" \
  --repo "$EVAL_REPO" --base-directory "$BASE" --gpu "$GPU_INDEX" --gpu-authorized \
  --output-dir "$OUT-compile-energy" --compile-mode max-autotune --nvml-energy on \
  --phase fixed --periods 50 --tasks 1 --trials 1 --hold-stall zero_delta
```

compile/電力監視の影響を切り分ける場合はOFF/OFF・ON/OFF・OFF/ON・ON/ONを別出力で比較してください。
50/100ms比較は `--periods 50,100`、同じ実行条件での同期RTT再校正とEq.(5)は `--phase eq5`、
両方は `--phase both` です。compile ON/OFFの間で以前の校正値を使い回しません。
制御周期・2msの物理更新・仮想時間replay・Action Staleness・queue処理・集計定義は変更していません。
1 Actionで50msだけ物理を進める別仕様は、この修正には追加していません。

出力は次の構成です。古い `latest-h100-paired.txt` は参照・更新しません。
今回の `study/latest-h100-paired.txt` だけが元スクリプトによって生成されます。

```text
<output-dir>/
  launch.json                       # 起動引数、source hash、GPU UUID、評価元commit
  result.json                       # study終了code、completed、energy_valid、失敗理由
  batch_gpu_energy_summary.json     # ON/OFFどちらも作成。無効/未測定はnull
  batch_gpu_energy_summary.csv
  batch_gpu_energy_trace.jsonl      # OFFなら空
  verify_controller_contract.py     # 今回の評価元パスを指定した新規コピー
  study/bf16-paired-.../
    model_server/start_*/policy_metadata.json
    .../configuration.json, episodes.csv, action_trace.csv, action_chunk_audit.json
```

`completed=true` はstudy終了と、ONなら電力測定の有効性を示します。タスク成功率100%を意味しません。
子プロセス失敗でも、今回のバッチが消費した測定値は保存し、study失敗を併記します。
電力測定失敗だけの場合もrunnerは終了code 2を返します。既存出力指定は拒否します。
通信契約・precision・checkpoint revision・compile対象・prewarm件数は各policy metadataで確認してください。

## 電力値の意味と残る制限

- **物理GPU全体の壁時計上のエネルギー**です。同じGPUの他プロセス・アイドル電力を含み、プロセス専有の値ではありません。
- バッチはモデルロード・compile・prewarm・空き待ち・校正・評価・終了処理を含みます。エピソード別Jや論文と同条件のJには変換しません。
- 台形積分は最初から最後の有効sample間だけ。`duration_s` はその区間、`monitor_wall_s` はmonitor開始〜終了です。仮想ロボット時間で割りません。
- H100のNVML `nvmlDeviceGetPowerUsage` / `nvidia-smi power.draw` は約1秒平均です。50msポーリングは50ms瞬時電力計ではありません。peakは取得した平均sampleの最大値です。
- 2点未満、read error、非数/負値、過大gap（`max(4×interval, 0.25s)`）、sample区間がmonitor壁時間の90%未満、thread終了timeoutは無効とします。J/Wは `null`、errorsを保存します。生traceは診断用に残します。
- `nvidia-smi` は照会timeout 2秒、sampling thread停止待ちは最大5秒です。遅い/詰まる照会の結果を正常値として扱いません。
- compile起動は元studyの900秒timeoutを引き継ぎます。超過時は今回のserver logを確認し、条件を見直してください。
- Ctrl-C時はworkerへSIGTERMを伝え、自分が起動したserver/simulatorを解放する猶予を設けます。ホスト障害や強制killの後は自分のPIDだけを確認してください。

電力監視OFFでも既存studyの割当確認・GPU空き待ちは必要です。2枚の同時占有、ドライバ/CUDA/OS変更、
既存venv再作成、既存実験結果の再集計・上書きは、この手順では行いません。
