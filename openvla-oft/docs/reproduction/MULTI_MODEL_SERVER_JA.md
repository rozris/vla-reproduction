# H100 / Ubuntu用の4モデル切替

OpenVLA-OFTをH100で最初に動かす場合は、依存関係を固定した [H100_SETUP_JA.md](H100_SETUP_JA.md) から開始してください。既存venvの保護、GPU割当ガード、1タスク評価、移植監査を含みます。以下は4モデルの共通契約と個別導入の概要です。

共通のLIBEROシミュレータからWebSocketモデルサーバを選択します。GPU側はモデルごとにプロセス・仮想環境を分けます。共通環境へGR00T/openpi/Cosmosの依存をまとめてインストールしません。

## 対応する契約

| CLIモデル名 | 政策 | K | denoising | LIBERO用重み |
|---|---|---:|---:|---|
| `openvla_oft` | OpenVLA-OFT L1 | 8 | なし | 各suite用`moojink/openvla-7b-oft-finetuned-libero-*` |
| `gr00t_n16` | GR00T N1.6 | 16 | 4 | **明示的な学習済みローカルパスが必要** |
| `pi05` | π0.5 | 10 | 10 | `gs://openpi-assets/checkpoints/pi05_libero` |
| `cosmos_policy` | Cosmos-Policy | 16 | 5 | `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` |

GR00T N1.6のLIBERO重みは調査した公式公開一覧では確認できませんでした。公式LIBERO例は自分でfinetuneしたcheckpointを指定しています。`GR00T-N1.6-3B`のベース重みやN1.7-LIBEROを代用しません。既存の学習済み重みが必要です。`LIBERO_PANDA`、単一観測、16行動のモダリティとN1.6のmodel_typeを検査します。

サーバ側はOFT/GR00Tでは画像180度回転、π0.5では180度回転＋公式resize-with-pad、Cosmosでは**上下反転のみ**と公式JPEG/resize処理を使用します。OFT/GR00Tのグリッパーは公式の正規化・二値化・反転後、π0.5/Cosmosは公式評価どおり直接適用できる行動を返します。シミュレータで再変換しません。

線上はnative uint8 RGB、位置3D、xyzw quaternion4D、gripper qpos2D、指示文です。正規化やモデル固有状態構築はサーバ側だけで行います。返答は`(K,7)`のOSC delta xyz/axis-angleとgripper（-1=open、+1=close）。有限値・形状・モデル・suite・チャンク長・プロトコル版を検査し、不一致時は停止します。

## 1. ソースを準備

このPRは制御仕様v2のPR #1を土台にしています。mainには未マージなので、このPRのブランチを使用してください。

リポジトリのルートで、以下の変数は自分の配置先へ置き換えます。

```bash
export REPRO_ROOT="$PWD"
export BRIDGE_ROOT="$REPRO_ROOT/openvla-oft"
export POLICY_SOURCES="$REPRO_ROOT/../vla-policy-sources"
python "$BRIDGE_ROOT/tools/prepare_policy_sources.py" --root "$POLICY_SOURCES" --dry-run
python "$BRIDGE_ROOT/tools/prepare_policy_sources.py" --root "$POLICY_SOURCES"
```

固定revisionは`beyond_eval/serving/registry.py`に保存しています。

- GR00T: `ead52833afbbf4243f8cd5e7664f48a94de03b19`（`n1.6-release`）
- openpi: `215abfb217dbac7d5f1273282331b9b1866c0479`
- Cosmos: `18a2accadf4e7a3531e56754102af5a24d2316da`

既存ディレクトリのrevisionや変更状態が異なる場合は上書きせず拒否します。サーバも実行時のupstream revisionを検査するので、下記の**指定されたupstreamルートから起動**してください。

## 2. 環境を分離

H100に対応したNVIDIAドライバと`nvidia-smi`を確認します。次は環境構築コマンドの準備であり、このクラウドCPU環境でGPU用ライブラリをインストール・モデル推論した記録ではありません。

共通モジュールは`PYTHONPATH`で読み込みます。bridge自身の`pyproject.toml`をGR00T/openpi/Cosmos環境にeditable installするとOFTの古い依存が入るため、行いません。

### GR00T N1.6

```bash
cd "$POLICY_SOURCES/gr00t_n16"
git submodule update --init --recursive
uv sync --python 3.12
uv pip install -e .
uv pip install -r "$BRIDGE_ROOT/beyond_eval/serving/requirements.txt"
export PYTHONPATH="$BRIDGE_ROOT"
.venv/bin/python -m beyond_eval.serving.server \
  --model gr00t_n16 --suite libero_spatial \
  --checkpoint /path/to/libero_spatial/checkpoint-20000 --port 8001
```

### π0.5（公式JAX checkpoint）

```bash
cd "$POLICY_SOURCES/pi05"
GIT_LFS_SKIP_SMUDGE=1 uv sync --python 3.11
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
uv pip install -r "$BRIDGE_ROOT/beyond_eval/serving/requirements.txt"
export PYTHONPATH="$BRIDGE_ROOT"
.venv/bin/python -m beyond_eval.serving.server --model pi05 --suite libero_spatial --port 8002
```

JAXがGPUを使用できることを検査します。CPUへ自動fallbackしません。

### Cosmos-Policy

先に固定revisionの[公式SETUP](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/SETUP.md)に従ってCUDA 12.8/PyTorch 2.7用コンテナ・ネイティブ依存を準備します。bridgeをコンテナ内へ読み取り可能にマウントし、`BRIDGE_ROOT`は**コンテナ内のパス**を指定してください。公式コンテナ内のCosmosソースルートで:

```bash
uv sync --extra cu128 --group libero --python 3.10
uv pip install -r "$BRIDGE_ROOT/beyond_eval/serving/requirements.txt"
export PYTHONPATH="$BRIDGE_ROOT"
.venv/bin/python -m beyond_eval.serving.server --model cosmos_policy --suite libero_spatial --port 8003
```

必要なベースモデル等のHugging Faceアクセス承認がある場合は、サーバ側で公式の認証方法を使います。チェックポイント・dataset stats・T5 embedding cacheを読み込みます。ローカル重みの場合、`--checkpoint`、`--dataset-stats`、`--text-embeddings`で明示できます。1回のpolicy呼び出しだけを使い、best-of-Nや別のplanning modelは追加しません。

### OpenVLA-OFT

既存のOFT用環境を利用します。H100上のサーバは既定で4bitを使いません。過去の4bit比較を行う場合のみ`--load-in-4bit`を付けます。

```bash
cd "$BRIDGE_ROOT"
# OFT用環境をactivateしてから
python -m pip install -r beyond_eval/serving/requirements.txt
python -m beyond_eval.serving.server --model openvla_oft --suite libero_spatial --port 8000
```

共通WebSocket版を追加した後は、`uv run`による自動syncで依存を戻さないよう、上の`.venv/bin/python`を使います。必要なモデルを1つずつ起動する構成です。同時に全重みをH100へ常駐させる必要はありません。

## 3. シミュレータから選択

シミュレータは既存のLIBERO環境（CPU版PyTorchでも可）に`websockets==15.0.1`を追加します。モデル側のTransformers/JAX/TransformerEngineは不要です。GLバックエンド・LIBEROの設定・資産は従来どおり必要です。

新しいUbuntuサーバーでシミュレータ環境も作る場合の例です（ここで実接続確認に使用した組合せ）。既存環境が動いていれば不要です。EGLを使えるMesa/NVIDIAのOSライブラリは別途必要です。

```bash
uv venv --python 3.12 "$REPRO_ROOT/.venv-sim"
uv pip install --python "$REPRO_ROOT/.venv-sim/bin/python" torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$REPRO_ROOT/.venv-sim/bin/python" \
  numpy==1.26.4 robosuite==1.4.1 mujoco==3.3.2 bddl==1.0.1 gym==0.26.2 \
  cloudpickle easydict matplotlib pyyaml imageio h5py future websockets==15.0.1
uv pip install --python "$REPRO_ROOT/.venv-sim/bin/python" -e "$REPRO_ROOT/LIBERO"
export LIBERO_CONFIG_PATH="$REPRO_ROOT/.libero-config"
python "$BRIDGE_ROOT/tools/configure_libero_paths.py" \
  --libero-root "$REPRO_ROOT/LIBERO/libero/libero" --config-dir "$LIBERO_CONFIG_PATH"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
source "$REPRO_ROOT/.venv-sim/bin/activate"
export PYTHONPATH="$BRIDGE_ROOT:$REPRO_ROOT/LIBERO"
```

サーバは既定でlocalhostのみ待受します。同じサーバ上なら下記URLをそのまま使えます。別ノードからはSSHポート転送等を用いてlocalhostへ接続します。WebSocketはHTTP_PROXYを使いません。

```bash
cd "$BRIDGE_ROOT"
python -m pip install websockets==15.0.1

# π0.5の例。モデルとURLを変えれば他3モデルも同じ評価器。
python -m beyond_eval.run_benchmark \
  --model pi05 --policy-url ws://127.0.0.1:8002 \
  --suite libero_spatial --mode sync --env-step-ms 2 \
  --step-budget env --max-steps 75000 --num-tasks 1 --trials 1 \
  --output-dir beyond_eval/results/pi05_smoke --no-save-video
```

`--chunk-size`はモデル別に自動設定します。remote評価ではフルK以外の指定を拒否します。各モデルのsuiteとcheckpointはサーバ起動時に選択し、異なるsuiteのクライアントを拒否します。

## 4. モデルごとに同期RTTを測り直す

上のsmokeでログ・画像向き・グリッパー・タスク動作を確認してから、新規出力先で同期校正します。

```bash
python -m beyond_eval.run_benchmark \
  --model pi05 --policy-url ws://127.0.0.1:8002 \
  --suite libero_spatial --mode sync --env-step-ms 2 \
  --step-budget env --max-steps 75000 --num-tasks 10 --trials 5 \
  --output-dir beyond_eval/results/pi05_sync --no-save-video
python -m beyond_eval.verify_virtual_timing beyond_eval/results/pi05_sync

python overlap_sweep.py \
  --model pi05 --policy-url ws://127.0.0.1:8002 --suite libero_spatial \
  --overlaps 0.10 0.25 0.50 --env-step-ms 2 --step-budget env --max-steps 75000 \
  --num-tasks 10 --trials 5 --calibrate-from-sync-dir beyond_eval/results/pi05_sync \
  --output-root beyond_eval/results/pi05_sweep --no-save-video
```

式(5)のKもモデル別に計算します。校正・再開時にはモデルID、checkpoint、保持・時計設定とサーバ契約SHA256を照合します。量子化、denoising、seed、ソースrevision等が変わったサーバの校正値を流用しません。旧ローカルOFTの校正をremoteに流用することも拒否します。契約SHAにはサーバ起動インスタンスIDも含めるため、再起動後は同じ重みでも同期RTTを校正し直します。

`inference_ms`はサーバ側で同期を含めて測定したpredict全体の時間（モデル側前後処理を含む）です。`capture_to_finish_ms`と仮想ready時刻には要求エンコード・ネットワーク往復・応答デコードも含みます。異なるノードの時計を引き算しません。実通信のRTTを仮想ロボット時間に反映する設計であり、シミュレータと推論を壁時計上で同時実行する測定ではありません。

## 検証範囲

CPUテスト79件で実WebSocket往復、4モデルのK、入出力契約、copy・request ID、エラー伝播、モデル不一致、π0.5の式(5)、共通評価器への接続を確認しました。実LIBERO Spatial task 0・trial 0を各2秒、スクリプト政策を共通サーバから送るCLI統合確認も行っています（`MULTI_MODEL_CPU_VALIDATION.json`参照）。接続確認の再実行は`python -m beyond_eval.tests.integration_remote_libero --output-dir /tmp/remote-smoke`です。実重みとH100での動作確認・閉ループ成功率は未実施です。サーバに接続可能になり、GR00T N1.6のLIBERO重みがそろってから実施します。

native precisionと公式前後処理を優先していますが、原論文のtorch.compile/max-autotuneを追加再現したものではありません。π0.5は公式JAX checkpointを使用します。記録したbackend、精度、compilerを明示して比較してください。checkpoint参照名だけでは重みrevisionの固定にはならないため、本実験では事前ダウンロードしたimmutable snapshotとチェックサムを併せて管理してください。

公式APIの参照元:

- [GR00T N1.6 LIBERO](https://github.com/NVIDIA/Isaac-GR00T/blob/ead52833afbbf4243f8cd5e7664f48a94de03b19/examples/LIBERO/README.md)
- [openpi LIBERO](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/main.py)
- [Cosmos LIBERO](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/cosmos_policy/experiments/robot/libero/run_libero_eval.py)
