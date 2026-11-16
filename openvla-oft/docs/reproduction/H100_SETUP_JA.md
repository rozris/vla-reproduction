# H100 NVL：OpenVLA-OFT＋LIBERO-Spatialの移植・運用

まず1タスク1試行の起動・閉ループ・ログを確認する。4bit・chunk8から開始し、BF16は別runにする。**研究室H100では未実行**。GPU割当ルールを確認するまでは「GPU利用許可後」を実行しない。sudo、driver／CUDA Toolkit／OSパッケージの変更は行わない。

監査は [H100_AUDIT_JA.md](H100_AUDIT_JA.md)、検証範囲は [H100_VALIDATION.json](H100_VALIDATION.json)。4モデル構成は [MULTI_MODEL_SERVER_JA.md](MULTI_MODEL_SERVER_JA.md)。今回はOFT専用で進める。

`e0e97ee` でevdevの `project.license` エラーが発生した場合は、[ビルド修正・安全な再開手順](H100_BUILD_RECOVERY_JA.md) から更新してください。既存venvは削除せず、同じsource rootで再開します。

## 1. 既存checkoutとvenvを保護する

研究室サーバーで実行する例。既存 `h100-experiment` を切り替えず、専用worktreeを作る。同名worktreeがあれば作成を繰り返さず、`git worktree list` で確認する。

```bash
BASE=/home/natsuki/vla-reproduction
git -C "$BASE/vla-reproduction" fetch origin codex/h100-isolated-builds
git -C "$BASE/vla-reproduction" worktree add --detach \
  "$BASE/vla-reproduction-h100-port" origin/codex/h100-isolated-builds
REPO="$BASE/vla-reproduction-h100-port"
MODEL_VENV="$BASE/.venv-oft"
SIM_VENV="$BASE/.venv-libero-h100"
STATE="$BASE/h100-state"
RUNS="$BASE/h100-runs"
```

既存 `.venv-oft` は削除しない。pip／setuptools／wheelだけなら明示的な `--apply` で利用できる。ほかのパッケージが入っている場合は上書きを拒否するので、`MODEL_VENV="$BASE/.venv-oft-h100"` など別の未使用パスを選ぶ。既存venvをactivateしたまま一括pip installしない。

STATE／RUNSは許可されたユーザー領域を選ぶ。NFSなら `df -h "$BASE"` と、利用可能なら `quota -s` で確認する。quota不明なら管理者に上限を確認する。cache・pip cache・2つのvenv・結果の合計容量が必要。空き容量の自動検査はquotaの保証にはならない。

## 2. CPUで依存関係を構築する（GPU計算なし）

```bash
cd "$REPO"
python3 tools/h100/check_runtime.py

# 計画表示だけ。venv作成・pip install・モデルDLは行わない。
bash tools/h100/setup_h100.sh \
  --model-venv "$MODEL_VENV" --simulator-venv "$SIM_VENV" --state-root "$STATE"

# 対象パスと容量を確認した後に実行。
bash tools/h100/setup_h100.sh \
  --model-venv "$MODEL_VENV" --simulator-venv "$SIM_VENV" --state-root "$STATE" --apply
```

Pythonは3.10.12以上の3.10系。新規venv用interpreterは既定 `python3.10`、必要なら `--python /usr/bin/python3.10`。既存venvを再作成せず、システムPythonには導入しない。public PyPI／PyTorch配布元／固定commitのGitHubから取得する。

モデル側はTorch 2.2.0+cu121、vision 0.17.0+cu121、audio 2.2.0+cu121。物理側はTorch 2.5.1+cpu。両方ともNumPy 1.26.4、Robosuite 1.4.1、MuJoCo 3.3.2。**旧LIBERO requirementsやOFTの全学習用pyprojectを追加導入しない**。専用Transformers forkを通常版で上書きしない。flash-attnビルドは不要。

setupはlockのSHAとsource rootをvenv内に記録する。同じ構成で再実行すればpip checkとversion／VCS commit検査だけを行う。途中失敗は同じlockで再開できる。異なるlock・role・source rootなら別venvを要求する。各試行のpip report／freezeは `$STATE/model-*/` または `$STATE/simulator-*/`、pip cacheは `$STATE/pip-cache`。古い試行は自動削除しない。

ビルドはpip 25.3の `--build-constraint` 付きPEP 517分離環境で行います。ビルド用setuptools 77.0.3／wheel 0.45.1／packaging 24.2と、実行venvのsetuptools 70.0.0／wheel 0.43.0は別です。build constraintsは要求されたツールに適用され、未要求のツールを追加導入するものではありません。各試行の `build-profile.json` と `pip-install.log` に設定と実際のビルドログを保存し、失敗時にも残します。

lockを意図的に更新するときだけ `tools/h100/resolve_locks.sh` を使う（生成時uv 0.13.5）。通常のsetupでは再解決しない。全推移versionを固定しているが、wheel hash／OS共有ライブラリは固定外。

## 3. LIBEROパスとimportの確認（重みロードなし）

```bash
export LIBERO_CONFIG_PATH="$STATE/libero-config"
export HF_HOME="$STATE/huggingface"
export MPLCONFIGDIR="$STATE/matplotlib"
export NUMBA_CACHE_DIR="$STATE/numba"
export MESA_SHADER_CACHE_DIR="$STATE/mesa"
export PYTHONHASHSEED=7
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa

"$SIM_VENV/bin/python" "$REPO/openvla-oft/tools/configure_libero_paths.py" \
  --libero-root "$REPO/LIBERO/libero/libero" --config-dir "$LIBERO_CONFIG_PATH"
"$MODEL_VENV/bin/python" "$REPO/tools/h100/check_runtime.py" --output "$STATE/inventory-model-01.json"
"$SIM_VENV/bin/python" "$REPO/tools/h100/check_runtime.py" --output "$STATE/inventory-simulator-01.json"
"$MODEL_VENV/bin/python" "$REPO/tools/h100/check_imports.py" --role model --output "$STATE/import-model-01.json"
"$SIM_VENV/bin/python" "$REPO/tools/h100/check_imports.py" --role simulator --output "$STATE/import-simulator-01.json"
```

config生成は既存ファイルを保存する。既存configが別worktreeを指すなら新しいconfig-dirを選ぶ。setupが両source rootを `.pth` に登録するので任意のcwdで利用できる。手動環境では `PYTHONPATH="$REPO/LIBERO:$REPO/openvla-oft"` が必要。

`check_imports.py` はプロセス内のCUDAを隠し、offlineでimport・専用fork・chunk8を確認する。GPU／重みの検証ではない。`check_runtime.py` の既定動作はTorchをimportせず、package metadata、nvidia-smi、nvccを読み取るだけ。

OSMesaがなければ勝手にaptを実行しない。管理済みライブラリ／コンテナを管理者に確認する。EGLを使う場合はGPU許可とdevice指定が必要であり、この段階では停止してよい。

## 4. モデル容量の確認と固定revisionの取得（GPU計算なし）

2026-11-13にpublic HF metadataで存在を確認したrevisionを使う。まず計画だけを表示し、必要容量とquotaを確認する。

```bash
"$MODEL_VENV/bin/python" "$REPO/tools/h100/prepare_checkpoint.py" \
  --revision 6d0231af0e48c5985f1ff86908f4674b84bc049b --cache-dir "$HF_HOME/hub"

# 容量確認後。16GiBはDL上限で、実測VRAM量ではない。
"$MODEL_VENV/bin/python" "$REPO/tools/h100/prepare_checkpoint.py" \
  --revision 6d0231af0e48c5985f1ff86908f4674b84bc049b --cache-dir "$HF_HOME/hub" \
  --download --max-download-gib 16 --reserve-free-gib 5 --manifest "$STATE/spatial-checkpoint-01.json"
```

既定model IDは `moojink/openvla-7b-oft-finetuned-libero-spatial`。rootのmerged safetensors、action head、proprio projector、tokenizer、設定、コードを取得し、学習用LoRA副本を除外する。APIの個々のbytes、LFS情報、解決済みrevisionをmanifestに記録。上限超過・サイズ不明・空き不足は停止する。4bitでも元の重みを取得する。

manifestは新しいファイル名が必要。転送失敗時は同じrevision/cacheで再実行しHF cacheを再利用する。snapshotは直接ロードせず、launcherが新しい結果dir内に実行用viewを作る。重みはsymlink、loaderが変更するJSON／Pythonはcopyする。トークンをコマンド・結果・Gitに書かない。

ローカルviewでは既存loaderがリポジトリ側のmodel codeを同期するため、HF IDを直接使った過去の経路と実行コードが異なる場合がある。revisionだけでなく実行後code hashも比較し、GPU差の検証では4070側も同じlauncherで再測定する。

## 5. GPU利用許可後：H100の最小演算

研究室の運用で**利用GPUと時間枠を確保した後だけ**実行。以下の `1` は割り当てられたindexまたはUUIDへ置き換える。2枚占有やGPU 0の自動選択はしない。

```bash
export CUDA_VISIBLE_DEVICES=1
"$MODEL_VENV/bin/python" "$REPO/tools/h100/check_runtime.py" \
  --tensor-test --gpu-authorized --output "$STATE/h100-tensor-01.json"
```

GPU名・認識したVRAM bytes・compute capability・BF16対応・Torch／CUDA build／CUDA runtime package／cuDNN、nvidia-smiのdriverを確認。32×32のBF16演算のみ。申告値を測定値として補完しない。`nvidia-smi` のCUDA対応版、nvcc版、TorchのCUDA buildは別情報。

## 6. MuJoCo初期化・native観測取得

CPU OSMesaが利用できる場合：

```bash
"$SIM_VENV/bin/python" "$REPO/tools/h100/check_simulator.py" --output-dir "$RUNS/simulator-01"
```

EGLなら割当GPUとEGL deviceの対応を確認し、両processで以下を設定する。**CUDA_VISIBLE_DEVICESだけではEGLのGPUを制限できない**。UUID選択でEGL番号対応が不明ならOSMesaまたは管理者確認。

```bash
export CUDA_VISIBLE_DEVICES=1
export MUJOCO_EGL_DEVICE_ID=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
"$SIM_VENV/bin/python" "$REPO/tools/h100/check_simulator.py" \
  --gpu-authorized --output-dir "$RUNS/simulator-01"
```

Spatial task0／init state0で数tickを進め、raw observation NPZとJSONを保存する。policy成功試行ではない。初期state hash、画像形状、dtを確認する。

## 7. 重みロード、その後1回の推論

```bash
"$MODEL_VENV/bin/python" "$REPO/tools/h100/serve_oft.py" \
  --manifest "$STATE/spatial-checkpoint-01.json" --precision 4bit --gpu-authorized \
  --load-only --output-dir "$RUNS/load-4bit-01"

"$MODEL_VENV/bin/python" "$REPO/tools/h100/serve_oft.py" \
  --manifest "$STATE/spatial-checkpoint-01.json" --precision 4bit --gpu-authorized \
  --load-only --observation "$RUNS/simulator-01/observation.npz" --output-dir "$RUNS/predict-4bit-01"
```

actual 4bit flag、component dtype、quantization config、attention実装、chunk8、revision、実行コードhash、GPU割当／実測メモリを記録する。`one_prediction.npy` が有限 `(8,7)` であることを検査。TensorFlowはCPUに限定。暗黙DLはoffline設定で抑止する。

seed設定は既存local evaluatorの `set_seed_everywhere` を使用し、cuDNN deterministic／benchmark、TF32等の実際の設定も保存する。Pythonのhash seedは起動前の値を記録するため、上の `PYTHONHASHSEED=7` を両端末に設定する。完全なbit単位の決定性を保証する設定ではない。

BF16は別dir・`--precision bf16` で後から確認する。まず4bit条件の受け入れを完了させる。

## 8. 1タスク1試行：同期、その後非同期とOverlap

端末Aでserverを前面起動する。loopbackが既定、Ctrl-Cで終了する。

```bash
"$MODEL_VENV/bin/python" "$REPO/tools/h100/serve_oft.py" \
  --manifest "$STATE/spatial-checkpoint-01.json" --precision 4bit --gpu-authorized \
  --seed 7 --output-dir "$RUNS/server-4bit-01" --port 8000
```

端末BにもREPO／venv／LIBERO_CONFIG_PATH／描画関連の変数を設定。OSMesaならsimulatorはGPU不要だが、`--execute` はserverのGPU推論を呼ぶため明示フラグが必要。

```bash
# 計画表示だけ。接続・描画・推論・ファイル生成はしない。
"$SIM_VENV/bin/python" "$REPO/tools/h100/run_one_task.py" \
  --mode sync --output-dir "$RUNS/spatial-sync50-4bit-01"

"$SIM_VENV/bin/python" "$REPO/tools/h100/run_one_task.py" \
  --mode sync --output-dir "$RUNS/spatial-sync50-4bit-01" --execute --gpu-authorized

# 同じserverを維持し、同じtask/seed/budgetで非同期を確認。
"$SIM_VENV/bin/python" "$REPO/tools/h100/run_one_task.py" \
  --mode async --overlap 0.10 --output-dir "$RUNS/spatial-async50-p010-4bit-01" --execute --gpu-authorized
```

標準 `v2_virtual50` はperiod50ms／env dt2ms／hold_target／boundary_before_dispatch／chunk8／native_on_request／sensor2ms／warmup2回。仮想150秒が上限で、task成功で早期終了。**ホスト実行時間の150秒上限ではない**。割当終了までに余裕がなければ開始しない。`--virtual-budget-sec 2` は短い配線確認用で、成功率評価には使わない。

新dirに以下を保存する。既存dirの再利用は拒否。エラー時の不完全dirも残すので、ログ確認後は別名で再試行する。

- `migration_run.json`：simulatorの環境／Git情報、実行コマンド、描画backend、割当指定。
- `benchmark/configuration.json`：全評価設定とserver metadata。model ID／revision／精度／GPU／driver／Torch／CUDA情報を含む。
- `benchmark/{episodes,inference_requests,action_trace}.csv`：既存の各指標。
- `benchmark/virtual_timing_audit.json`：既存 `verify_virtual_timing` の結果。
- `benchmark/task_equal_summary.json`：仮想時間・task等重み集計。
- 同期のみ `benchmark/calibration_summary.json`：episode最大RTTの平均とEq.5周期候補。**1task1trialのpilot値**で、50ms固定評価の周期は変更しない。

監査の再実行にも新しい出力名を使う。

```bash
"$SIM_VENV/bin/python" -m beyond_eval.verify_virtual_timing \
  "$RUNS/spatial-sync50-4bit-01/benchmark" --output "$RUNS/audit-sync50-rerun-01.json"
```

成功率0でも処理完了・契約・時刻監査は確認できるが、学習済みpolicyの再現成功とは別判定。最初の受け入れでは実重みの1試行が正常完了することを確認する。成功率の科学的比較にはtask／seed集合と反復を増やす。

## 9. RTX 4070 SUPERとの比較

```bash
"$SIM_VENV/bin/python" "$REPO/tools/h100/compare_runs.py" \
  /path/to/4070-recorded-run "$RUNS/spatial-sync50-4bit-01" \
  --output "$RUNS/4070-vs-h100-conditions-01.json"
```

旧runはconfiguration.jsonのあるdir、新runはwrapper出力dir。未記録値はnullのまま。旧結果のGPU型番／revision／driver／precisionを推測しない。

| 比較軸 | 固定／分離する内容 |
|---|---|
| GPU | 同じcommit、revision、4bit config、Torch／TF、transport／前処理、task／seedで両GPUを再測定 |
| 精度 | 同一H100で4bit／BF16を別runにする |
| 制御仕様 | v2と `--profile legacy_virtual50` を別runにする。legacyも過去の全設定に自動一致はしない |
| 環境刻み | 既存の軌跡安定性監査で別検証。GPU移植に刻み差を混ぜない |
| RTT | local-threadとWebSocketを分ける。server再起動・精度／suite変更後は同期校正し直す |
| 時間指標 | 仮想task time同士、host wall同士を比較。virtual_eventのphysics deadline空欄を0にしない |

## トラブルシューティング

| 症状 | 対処 |
|---|---|
| unmanaged venv／lock mismatch | 削除せず新venvパスを選ぶ |
| Python／venv module不足 | 管理済みinterpreterを確認。勝手にOSパッケージを追加しない |
| 通常版Transformers／fork mismatch | model venvとlockを確認。旧LIBERO requirementsを導入しない |
| NumPy／protobuf／TFDS import error | pip check、freeze、lockを確認。無条件upgradeしない |
| OSMesa／GL／EGL不足 | inventoryのshared_librariesを確認し管理者へ。Toolkit再導入では解決しない |
| 意図しないGPU描画 | EGL deviceの対応を確認。CUDA_VISIBLE_DEVICESだけに依存しない |
| libero import error／対話入力 | `.pth` と専用config.yamlを確認 |
| datasets path warning | bundled BDDL/assets/init statesで評価する。全学習datasetのDLは不要 |
| CUDA／bnb error | allocated device、Torch cu121、driver、pip checkを確認。システムCUDAは変更しない |
| OOM | 他利用者のprocessを止めない。割当と実測VRAMを確認し、4bit・1processから再開 |
| config／code書換えログ | 実行view内なら既存loaderの挙動。snapshotを直接指定しない。hashを比較 |
| quota超過 | 許可されたディスクへSTATEを移す。旧結果や他利用者のcacheを削除しない |
| CSVなし／監査失敗 | benchmark.logを確認し新dirで再試行。モデル実行成功とは報告しない |
| 同期／非同期で結果差 | period、overlap、RTT、staleness、hold、budget、seed、TF配置、transportを照合 |

`--gpu-authorized` は割当システムそのものではない。実際の利用規則を確認した作業者が指定するためのガードである。
