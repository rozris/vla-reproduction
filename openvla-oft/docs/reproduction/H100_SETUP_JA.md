# H100移植・運用：既存実験を守って1タスクまで進める

2026-11-18。研究室の運用基準は `d1a5db3`／`h100-build-fix-20261116`。**そのworktreeとtmux実験は更新しない**。Codexから研究室への接続・GPU実行は行っていない。以下の研究室状況は依頼者の報告であり、Codexの実測ではない。

## 1. 確認済み／未確認

| 項目 | 研究室からの報告／残る確認 |
|---|---|
| ホスト | Ubuntu22.04.5、Python3.10.12、H100 NVL×2、driver560.35.03、nvcc12.5 |
| 分離venv | モデル用・LIBERO用の導入と両方のpip checkが完了 |
| LIBERO | 専用config、Spatial10タスク、OFT chunk8のCPU import確認済み |
| GL | OSMesa共有ライブラリ未検出、osmesa import失敗。glfwのCPU import成功。EGLライブラリ検出済み、描画未確認 |
| checkpoint | Spatial固定revision、20ファイル／15,454,691,186 bytes、manifest生成まで取得済み |
| GPU | 2枚とも他processで高負荷。単一GPU演算と4bitロードをtmuxへ投入したが最終成否は未確認 |
| 管理 | Slurm／PBS CLI未検出。tmuxは利用可能。割当・予約ルールは別途確認が必要 |

GPUを隠したCPU検査のTensorFlow cuInit警告だけで成功／失敗を断定しない。exit codeと最終検査結果を見る。**GLFWのimport成功はヘッドレス描画成功を意味しない**。

## 2. 作業場所と、変更しないもの

```text
$LAB_ROOT/
  .venv-oft/                   旧venv、保持
  .venv-oft-h100/              導入済みモデルvenv、変更しない
  .venv-libero-h100/           導入済みシミュレータvenv、変更しない
  vla-reproduction/            既存checkout、保持
  vla-reproduction-h100-port/  稼働中d1a5db3 worktree、保持
  vla-reproduction-review/    今回の新しいreview worktree
  h100-state/                 pip記録、GL/config、HF cache、既存manifest
  h100-runs/                  各runの設定・ログ・結果
```

研究室での新規review準備例。実際の配置に変数を合わせる。同名reviewディレクトリがあれば作成を繰り返さず、別名を選ぶ。

```bash
export LAB_ROOT="$HOME/vla-reproduction"
export LIVE_REPO="$LAB_ROOT/vla-reproduction-h100-port"
export REPRO_ROOT="$LAB_ROOT/vla-reproduction-review"
git -C "$LIVE_REPO" fetch origin codex/h100-docs-bf16-model-readiness
git -C "$LIVE_REPO" worktree add --detach "$REPRO_ROOT" origin/codex/h100-docs-bf16-model-readiness
```

fetch／worktree追加はGit metadataを更新するが、稼働中worktreeのtracked codeをcheckoutし直さない。既存tmuxへsend-keys、kill、再起動はしない。今回の新コードを評価するときは、新しいprocessと出力先を使う。

## 3. SSH再接続後・新しいtmux paneでの環境変数

activate状態やexportはSSH再接続で維持されない。tmux serverが以前の環境を引き継ぐ場合もあるので、新paneでも再設定する。

```bash
export LAB_ROOT="$HOME/vla-reproduction"
export REPRO_ROOT="$LAB_ROOT/vla-reproduction-review"
export BRIDGE_ROOT="$REPRO_ROOT/openvla-oft"
export MODEL_VENV="$LAB_ROOT/.venv-oft-h100"
export SIM_VENV="$LAB_ROOT/.venv-libero-h100"
export STATE="$LAB_ROOT/h100-state"
export RUNS="$LAB_ROOT/h100-runs"
export HF_HOME="$STATE/huggingface"
export LIBERO_CONFIG_PATH="$STATE/libero-config-review"
export MPLCONFIGDIR="$STATE/matplotlib-review"
export NUMBA_CACHE_DIR="$STATE/numba-review"
export MESA_SHADER_CACHE_DIR="$STATE/mesa-review"
export PYTHONHASHSEED=7
# 新sourceを既存venvの.pthより優先。既存venvの.pthは書き換えない。
export PYTHONPATH="$BRIDGE_ROOT:$REPRO_ROOT/LIBERO"
# 実際に生成済みのmanifestパスへ合わせる。新規DLはしない。
export CHECKPOINT_MANIFEST="$STATE/spatial-checkpoint-01.json"
test -f "$CHECKPOINT_MANIFEST"
```

モデルloaderのcode同期はcwdにも依存するので、OFT起動前は `cd "$BRIDGE_ROOT"`。今回のreview worktreeに既存venvを指定して **setup --applyを再実行しない**。venvの所有stampは元source rootを記録しており、異なるsource rootを拒否する設計。上のPYTHONPATHを使う読み取り専用の再利用と、所有stampを伴う環境構築は別である。

依存を作り直す必要がある場合は、稼働processを使わない別venv・別STATEで[build profile](../../../deploy/h100/README.md)を準備する。runtime lockはe0e97eeから変更なし。pip25.3の分離ビルドと固定constraintsを使用し、[evdev再開手順](H100_BUILD_RECOVERY_JA.md)は将来の停止済み環境向けに参照する。システムPython・driver・Toolkitを変更しない。

## 4. まず投入済みtmuxテストの結果を読む

```bash
tmux ls
# 実在するsession名を指定する。存在確認だけで再投入しない。
tmux capture-pane -p -t SESSION_NAME -S -100
# 元のテストで指定した実際のログ／出力dirを確認する。
tail -n 80 /path/to/existing-test.log
```

tmux sessionが消えたこと、ログファイルがあること、`policy_metadata.json` があることだけでは完了としない。CUDA tensor testは正常exitと `gpu_test.pass=true`、ロードは正常exitと最終 `model_loaded: true` を確認する。`--observation` 付きならprediction checkと精度probeも確認する。元のコマンドがexit codeを保存していない場合は「不明」のまま残し、Traceback／OOM／CUDA／bnb errorと最終markerを照合する。結果不明のまま同名runを上書きしない。

tmuxは端末切断対策であり、GPUを予約・順番待ちさせるものではない。高負荷GPUに投入したテストのRTTを比較用校正に使わない。

## 5. GL検査を分ける

| backend | 意味・今回の状態 |
|---|---|
| osmesa | CPUソフトウェア描画。研究室では共有ライブラリ未検出、現状使用不可 |
| egl | ヘッドレスGL。NVIDIA GPUまたはMesaを使う。共有ライブラリ検出だけではcontext生成・描画の成功は不明 |
| glfw | 通常はdisplay／window-systemが必要。モデルhelperのimportには成功したが、offscreen描画は未検証 |

重み／GPUを使わないimport検査は現在の研究室条件に合わせてglfwで行う。

```bash
export MUJOCO_GL=glfw
export PYOPENGL_PLATFORM=glx
"$SIM_VENV/bin/python" "$BRIDGE_ROOT/tools/configure_libero_paths.py" \
  --libero-root "$REPRO_ROOT/LIBERO/libero/libero" --config-dir "$LIBERO_CONFIG_PATH"
"$MODEL_VENV/bin/python" "$REPRO_ROOT/tools/h100/check_imports.py" --role model --output "$RUNS/import-model-review-01.json"
"$SIM_VENV/bin/python" "$REPRO_ROOT/tools/h100/check_imports.py" --role simulator --output "$RUNS/import-sim-review-01.json"
```

不足ライブラリは管理者へ確認する。sudo／apt／driver変更で自動修復しない。`check_simulator.py` と `run_one_task.py` はosmesaまたは明示許可したeglを受け付け、glfwの描画成功を仮定しない。

## 6. 単一GPU割当と、EGLの実描画

read-onlyの `nvidia-smi` で使用状況を確認しても割当にはならない。研究室のGPU・時間枠の利用承認を先に確保する。以下のindexは実際の割当に合わせる。2枚占有しない。

```bash
nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total --format=csv
# ここからは割当済みの場合だけ。CUDAの可視番号とEGLの実device対応を確認する。
export CUDA_VISIBLE_DEVICES=1
export MUJOCO_EGL_DEVICE_ID=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
"$MODEL_VENV/bin/python" "$REPRO_ROOT/tools/h100/check_runtime.py" \
  --tensor-test --gpu-authorized --output "$RUNS/tensor-review-01.json"
"$SIM_VENV/bin/python" "$REPRO_ROOT/tools/h100/check_simulator.py" \
  --gpu-authorized --output-dir "$RUNS/simulator-review-01"
```

CUDA_VISIBLE_DEVICESだけではEGLのGPUは制限できない。helperは同じ数値indexを要求するが、EGL側の列挙対応は実機で確認する。UUID／MIGとEGL番号の対応が不明なら管理者に確認する。成功時のnative RGB形状、初期state hash、tick／dtと `observation.npz` を確認する。

## 7. 既存checkpointと4bit／BF16

取得済みmodel IDは `moojink/openvla-7b-oft-finetuned-libero-spatial`、revisionは `6d0231af0e48c5985f1ff86908f4674b84bc049b`。20ファイル／15,454,691,186 bytesは依頼者報告。manifestのsnapshot、revision、ファイル一覧を確認し **prepare_checkpoint --downloadを再実行しない**。

`serve_oft.py` はofflineで既存snapshotを参照し、runごとに設定・コードをcopy、重みをsymlinkしたviewを作る。重みの二重コピー／再取得は不要。4bitとBF16は同じmanifestを使い、別process・metadata・出力先で比較する。[精度の監査と受け入れ条件](OFT_PRECISION_JA.md)を参照。

```bash
cd "$BRIDGE_ROOT"
# 最初はロードのみ。4bit確認後にbf16へ進む。各出力名は未使用名にする。
"$MODEL_VENV/bin/python" "$REPRO_ROOT/tools/h100/serve_oft.py" \
  --manifest "$CHECKPOINT_MANIFEST" --precision 4bit --gpu-authorized \
  --load-only --output-dir "$RUNS/load-4bit-review-01"
"$MODEL_VENV/bin/python" "$REPRO_ROOT/tools/h100/serve_oft.py" \
  --manifest "$CHECKPOINT_MANIFEST" --precision bf16 --gpu-authorized \
  --load-only --observation "$RUNS/simulator-review-01/observation.npz" \
  --output-dir "$RUNS/predict-bf16-review-01"
```

## 8. tmuxで新しいprobeを実行し、exit codeを残す

既存sessionは触らず、未使用名で `tmux new-session -s oft-review-probe`。そのpaneでも節3と割当済みの節6の変数を設定する。GPU利用許可後、次の例は新しい出力親dirを作れた場合だけ実行する。

```bash
cd "$BRIDGE_ROOT"
OUT="$RUNS/tmux-bf16-review-01"
if mkdir "$OUT"; then
  set +e
  set -o pipefail
  "$MODEL_VENV/bin/python" "$REPRO_ROOT/tools/h100/serve_oft.py" \
    --manifest "$CHECKPOINT_MANIFEST" --precision bf16 --gpu-authorized \
    --load-only --output-dir "$OUT/model" 2>&1 | tee "$OUT/console.log"
  probe_status=${PIPESTATUS[0]}
  printf '%s\n' "$probe_status" > "$OUT/exitcode"
fi
```

Ctrl-b dでdetach、再接続は `tmux attach -t oft-review-probe`。新しいSSH端末でも変数を再設定し、exitcodeが0、console末尾がmodel_loaded、precision_auditにissueがないことを確認する。OOM等で失敗したdirは残し、次は別名。run中にcode／venvを切り替えない。

## 9. 1タスク → 同期／非同期 → Overlap

端末A：割当・描画の確認後に前面起動。seed7、loopback、既存serverと競合しないportを選ぶ。

```bash
cd "$BRIDGE_ROOT"
"$MODEL_VENV/bin/python" "$REPRO_ROOT/tools/h100/serve_oft.py" \
  --manifest "$CHECKPOINT_MANIFEST" --precision 4bit --seed 7 --gpu-authorized \
  --port 8010 --output-dir "$RUNS/server-4bit-review-01"
```

端末B：同じ変数・描画設定を再設定。標準wrapperはSpatial task0／trial1回／period50ms／env2ms／virtual150秒上限。壁時計150秒の終了保証ではない。

```bash
# 最初はplanのみ。接続／描画／GPU推論なし。
"$SIM_VENV/bin/python" "$REPRO_ROOT/tools/h100/run_one_task.py" \
  --policy-url ws://127.0.0.1:8010 --mode sync --output-dir "$RUNS/sync50-4bit-review-01"
# 割当時間に余裕がある場合だけ同じコマンドに --execute --gpu-authorized を付ける。
"$SIM_VENV/bin/python" "$REPRO_ROOT/tools/h100/run_one_task.py" \
  --policy-url ws://127.0.0.1:8010 --mode sync --output-dir "$RUNS/sync50-4bit-review-01" --execute --gpu-authorized
"$SIM_VENV/bin/python" "$REPRO_ROOT/tools/h100/run_one_task.py" \
  --policy-url ws://127.0.0.1:8010 --mode async --overlap .10 \
  --output-dir "$RUNS/async50-p010-4bit-review-01" --execute --gpu-authorized
```

Overlap .25／.50も別runで確認する。BF16はserverも出力も別にする。1タスク1試行の同期RTTはpilotであり、suite校正ではない。50ms固定とEq.5で周期自体を変える評価を混同しない。

## 10. 結果・監査・比較

wrapper出力の `migration_run.json` は実行コマンドとsim環境、`benchmark/configuration.json` は全設定とpolicy metadata。`episodes.csv`、`inference_requests.csv`、`action_trace.csv` に成功・時間・staleness等を保存し、`virtual_timing_audit.json` と `task_equal_summary.json` を生成する。失敗でCSVがなければbenchmark.logを確認する。既存dirは上書きしない。

`virtual_event` のphysics deadline missは非適用（空欄）で、0に補完しない。real_time_factorは仮想進行／host実行時間で、ロボット速度ではない。モデル名・precision・revision・GPU・driver・数値設定と、virtual time／wall timeを分けて読む。

旧4070 SUPERにはzero_delta／legacy_after_stepが含まれ、現行hold_target／boundary_before_dispatch・env2ms・WebSocket・TF CPU前処理・env budgetとの差がある。GPU単独差と断定せず、同じlauncher／source／manifest／精度／task・seed集合で4070側も再測定する。`compare_runs.py` は相違と未記録値を列挙する。詳しくは[アーキテクチャ](ARCHITECTURE_JA.md)と[更新監査](READINESS_UPDATE_JA.md)。
