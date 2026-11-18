# 4モデルの準備状況と、同じLIBERO評価器への接続

2026-11-18。既存の [`serving/`](../../beyond_eval/serving/) と[registry.py](../../beyond_eval/serving/registry.py)を使う。モデルごとにsource・venv・checkpoint・serverを分離し、共通シミュレータ／時計／queue／指標を維持する。**今回は4モデルの重み取得や研究室GPUテストを実行していない**。OFTの最初の1タスクは[H100手順](H100_SETUP_JA.md)から進める。

## 現状と不足事項

| model引数 | K／denoising | Python・主要依存（固定sourceの指定） | LIBERO checkpoint | 現状／不足 |
|---|---|---|---|---|
| openvla_oft | 8／なし | 3.10.12+、Torch2.2.0+cu121、専用Transformers4.40.1 | moojink/openvla-7b-oft-finetuned-libero-spatial | adapter・分離環境・checkpoint取得済みと依頼者報告。H100 4bitロード結果は未確認、BF16実重み未検証 |
| gr00t_n16 | 16／4 | 選定3.12（上流>=3.10,<3.13）、Torch2.7.1+cu128、vision0.22.1、flash-attn2.7.4.post1 | LIBERO_PANDA用N1.6 finetune済みcheckpointが必要 | adapter実装済み。LIBERO用学習済み重みは未確保。ベースN1.6やN1.7を代用しない |
| pi05 | 10／10 | 選定3.11（上流>=3.11）、JAX/JAXlib/CUDA12 plugin0.5.3、Torch2.7.1も上流依存 | gs://openpi-assets/checkpoints/pi05_libero | 公式JAX checkpoint参照あり。adapter実装済み、取得・GPU環境・実推論未検証 |
| cosmos_policy | 16／5 | 選定3.10、Torch2.7.0+cu128、CUDA12.8、公式Dockerは12.8.1／Ubuntu24.04 | nvidia/Cosmos-Policy-LIBERO-Predict2-2B | adapter実装済み。stats／T5 embeddings／base依存／利用条件／GPU環境の確認が必要 |

固定source revision：

- GR00T N1.6：[`ead52833afbbf4243f8cd5e7664f48a94de03b19`](https://github.com/NVIDIA/Isaac-GR00T/tree/ead52833afbbf4243f8cd5e7664f48a94de03b19)
- openpi：[`215abfb217dbac7d5f1273282331b9b1866c0479`](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)
- Cosmos：[`18a2accadf4e7a3531e56754102af5a24d2316da`](https://github.com/NVlabs/cosmos-policy/tree/18a2accadf4e7a3531e56754102af5a24d2316da)

公開metadataだけの確認では、NVIDIA名義のGR00T-N1.6検索結果8モデルにLIBERO名の重みはなかった。これは非公開・別名を含む不存在の証明ではなく、今回のLIBERO重みは未確保という扱い。Cosmos policy repoはrevision `cb689ec0e3347c13667d70a78a3447388f5c3bb8` のmetadataを確認したが重みを取得していない。[metadata記録](MODEL_METADATA_AUDIT.json)を参照。

OFTは同梱source＋専用forkのcommitをH100 runtime lockで固定する。モデル重みはsource commitとは別にrevision／checksumを記録する。OFTの取得済みrevisionは `6d0231af0e48c5985f1ff86908f4674b84bc049b`。π0.5のGCSパスやHFのmodel名だけではimmutableではない。取得する際にGCS generation／ファイルhash、HF commitを保存する。

## Driver560.35.03をそのまま使えるか

OFTのcu121は現行driverで実行候補だが、投入済み実機テストのexit結果を先に確認する。他3モデルへこの結果を一般化しない。

GR00TとCosmosのcu128について、CUDA12.8 GAの対応driverはLinux570.26以降。一方、CUDA12系minor compatibilityの最低条件は525.60.13以降なので、560を見て「全く起動不可能」とは断定できない。ただし新しいPTX、NVRTC、Triton、Flash Attention等には制限があり、**560で全推論経路が動く保証はない**。Cosmos Dockerは12.8.1であり、そのupdateの要件・containerの互換条件も確認する。コンテナでもホストdriverは置き換わらない。

π0.5はJAX CUDA12の一般的なdriver下限525を満たすが、固定uv.lockにはnvcc12.9.41、x86_64 runtime12.6.77等の混在がある。JIT／PTX経路を含む実機確認が必要で、単純な「CUDA12だから可」にはしない。

管理者が承認した対応driverの別サーバー／既存container／互換パッケージがあるか確認する。今回のスクリプトはdriver・Toolkitを変更せず、互換性検査を飛ばす環境変数や未検証CUDA downgradeも提案しない。根拠：[CUDA12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)、[minor compatibilityとPTX制約](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)、[JAX installation](https://docs.jax.dev/en/latest/installation.html)。一般資料と、この固定版が実機で動くかの判定は区別する。

## VRAM・ディスクの予算

| モデル | 参考値と見積の限界 | ディスク |
|---|---|---|
| OFT | H100での4bit／BF16ピーク未確認。7B×2bytes≒14GBは単なるBF16重み下限の参考で、vision/head、activations、workspaceを含まない | 取得済み推論20ファイルは15,454,691,186 bytes（依頼者報告）。venv／pip cache／各ログは別 |
| GR00T N1.6 | 3B×2bytes≒6GBは粗い重み下限で必要VRAMではない。LIBERO重み未確保のため実推論予算は未見積 | 対象finetuned checkpointがないので不明。ベース重みサイズで埋めない |
| π0.5 | 上流READMEの一般推論目安は>8GB。固定π0.5設定・JAX preallocationでの実ピークは未検証 | GCS checkpoint／依存／cacheをmetadata確認してから予算化。今回は取得しない |
| Cosmos | 上流READMEはLIBERO推論6.8GBを提示。本adapter、denoising5、同時描画での実測値ではない | policy repoは6ファイル計3,954,991,761 bytes（metadataのみ）。別途base／venv等があり、全依存量は未見積 |

上流参考：[openpiのGPU要件](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/README.md)、[CosmosのGPU要件](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/README.md)。未測定のVRAMやdiskを0にしない。NFSはdfだけでなくquota確認が必要。4モデルを同時常駐させる計画にはしない。

## 非破壊の準備計画

[H100手順](H100_SETUP_JA.md)のreview worktree／環境変数を利用する。既存sourceやvenvはsyncし直さない。

```bash
export POLICY_SOURCES="$LAB_ROOT/policy-sources-review"
# 読み取り専用：ネットワーク、GPU import、ファイル生成、DLはしない。
python3 "$REPRO_ROOT/tools/h100/plan_policy_env.py" \
  --sources-root "$POLICY_SOURCES" --driver-version 560.35.03
python3 "$BRIDGE_ROOT/tools/prepare_policy_sources.py" \
  --root "$POLICY_SOURCES" --dry-run
```

sourceの取得が必要になった時だけ既存prepare_policy_sourcesの `--models` で1つ選び、dry-runを外す。GIT_LFS_SKIP_SMUDGE=1でsourceだけを取得する。既存sourceのrevision／dirty状態が違えば拒否する。新plannerも既存 `.venv` があればinstallコマンドを出さず保持する。

新しいsourceディレクトリ・未作成のvenv・容量・driver条件を確認してから、上流uv.lockを固定した `uv sync --frozen` を選択する。例は実行準備用で、今回実行済みではない。

```bash
# GR00T：独立したsource/.venv。LIBERO重みとdriver条件の解決後。
cd "$POLICY_SOURCES/gr00t_n16"
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.12
# π0.5：別source/.venv。JAXのGPU割当は起動前に確認。
cd "$POLICY_SOURCES/pi05"
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11
# Cosmos：管理者承認済みの対応container内、独立source/.venvで。
cd "$POLICY_SOURCES/cosmos_policy"
uv sync --frozen --extra cu128 --group libero --python 3.10
```

uv.lockのhash、uv／Python／pip版、source commit、pip freezeを記録する。上流submoduleやnative buildが必要なら固定commitの公式手順を確認し、sudo部分は実行しない。このbridgeのpyprojectを他3モデルのvenvへeditable installしない。追加のWebSocket依存は `beyond_eval/serving/requirements.txt` の固定版を、そのモデル専用環境だけへ導入する。上流環境全体の導入テスト・Pythonライブラリとnative ABIの完全固定は今回未実施。

## 変換契約

[`protocol.py`](../../beyond_eval/serving/protocol.py) はnative uint8 RGBの外部／手先画像、位置3、xyzw quaternion4、gripper qpos2と指示をlossless NPZで送る。出力は有限 `(K,7)` のOSC delta xyz／axis-angle／gripper（-1=open、+1=close）。request IDとmodel／suite／K／versionを検査する。

| adapter | 画像 | proprio／action |
|---|---|---|
| OpenVLA | 180度回転、公式resize・center crop | 8D状態、学習stats正規化。公式gripper正規化・二値化・反転 |
| GR00T | 180度回転、LIBERO modality辞書 | 8Dのxyz／axis-angle／gripper。N1.6／LIBERO_PANDA／単一観測／K16を検査。RLDS gripperを変換 |
| π0.5 | 180度回転＋公式resize-with-pad | observation/state8D。公式policy出力を直接使用 |
| Cosmos | 上下反転のみ＋公式JPEG/resize | xyz／xyzw／gripperの9D、公式normalize／unnormalize。出力は直接使用 |

変換は [`backends.py`](../../beyond_eval/serving/backends.py) と [`transforms.py`](../../beyond_eval/serving/transforms.py)。共通sim側で再変換しない。

## ロード → 1推論 → 1タスク → 同期／非同期

実行前に割当・driver・独立venv・**準備済みのローカルcheckpoint**を確認する。OFTは専用launcherと既存manifestを使う。他3モデルのserver例は共通で、必ず対応する固定upstream rootをcwdにする。

```bash
# 例：π0.5。GR00Tはgr00t_n16／port8011、Cosmosはcosmos_policy／port8013へ変更。
export CUDA_VISIBLE_DEVICES=1  # 実際に確保した1枚のみ
export XLA_PYTHON_CLIENT_PREALLOCATE=false  # π0.5の共有環境での運用条件として記録
export PYTHONPATH="$BRIDGE_ROOT"
cd "$POLICY_SOURCES/pi05"
.venv/bin/python -m beyond_eval.serving.server --model pi05 --suite libero_spatial \
  --checkpoint /path/to/immutable-local-pi05-checkpoint --seed 7 --port 8012
```

`listening` とmetadataが出ればbackend初期化まで到達した。これは1推論やtask成功の証拠ではない。共通serverはOFT用launcherのGPU許可ガードを持たないので、手動起動前に必ず運用上の割当を確認する。GR00TはLIBERO-finetuned local checkpointを指定し、Cosmosは `--dataset-stats` と `--text-embeddings` で既存ファイルを明示する。暗黙の追加base取得が必要なモデルでは、起動前に依存取得・許諾・容量を別途確認する。

GR00Tの実行形（必要なN1.6 LIBERO重みを別途確保し、環境・driver・割当を確認した後のみ）：

```bash
cd "$POLICY_SOURCES/gr00t_n16"
.venv/bin/python -m beyond_eval.serving.server --model gr00t_n16 --suite libero_spatial \
  --checkpoint /path/to/libero-finetuned-N1.6/checkpoint-20000 --denoising-steps 4 --port 8011
```

Cosmosのlocal `--checkpoint` はpolicyの `.pt` ファイルを指定する。statsとT5はそのファイルの子パスではなく独立ファイルなので、両optionも明示する。例（対応container／source／venv／割当と全依存が準備済みの場合のみ）：

```bash
cd "$POLICY_SOURCES/cosmos_policy"
.venv/bin/python -m beyond_eval.serving.server --model cosmos_policy --suite libero_spatial \
  --checkpoint /path/to/Cosmos-Policy-LIBERO-Predict2-2B.pt \
  --dataset-stats /path/to/libero_dataset_statistics.json \
  --text-embeddings /path/to/libero_t5_embeddings.pkl --port 8013
```

sim側は元のLIBERO config・描画設定・別SIM_VENVを使う。OFTで取得したnative observationを再利用できる。

```bash
# 最初はplan。execute時だけ接続し、observationがあれば1回だけ推論。
"$SIM_VENV/bin/python" "$REPRO_ROOT/tools/h100/probe_remote.py" --model pi05 \
  --policy-url ws://127.0.0.1:8012 --observation "$RUNS/simulator-review-01/observation.npz" \
  --output "$RUNS/pi05-one-prediction-review-01.json"
# 同じコマンドに --execute --gpu-authorized を付けるのは割当確認後だけ。

cd "$BRIDGE_ROOT"
# このコマンドはGPU推論を呼ぶ実評価。planではない。
"$SIM_VENV/bin/python" -m beyond_eval.run_benchmark --model pi05 --policy-url ws://127.0.0.1:8012 \
  --suite libero_spatial --task-id 0 --trials 1 --seed 7 --mode sync \
  --timeline virtual_event --env-step-ms 2 --control-period-ms 50 \
  --hold-between hold_target --hold-stall hold_target --prefetch-timing boundary_before_dispatch \
  --observation-mode native_on_request --step-budget env --max-steps 75000 \
  --no-save-video --output-dir "$RUNS/pi05-sync50-review-01"
"$SIM_VENV/bin/python" -m beyond_eval.verify_virtual_timing "$RUNS/pi05-sync50-review-01"
```

同じ設定で `--mode async --overlap .10` と別outputへ変更し、その後 .25／.50を比較する。Kはregistryから自動選択され、remoteでのK切詰めは拒否する。1タスクは受け入れ確認で、suite成功率や校正値ではない。

モデル・精度・denoising・suite・source・数値設定を変えたら同期RTTを再測定する。server契約SHAには起動instanceも含むので、再起動後も校正し直す。固定50ms評価と `overlap_sweep.py --calibrate-from-sync-dir ...` のEq.5周期評価を分離する。local-thread校正をWebSocketへ流用しない。

全モデルでvirtual_eventは実測pipelineの仮想時間再生であり、GPUと物理の実並行性能テストではない。native precision／公式前後処理を維持しているが、原論文のtorch.compile／max-autotune等は追加再現していない。

## 検証区分

実装済み：4adapter、共通protocol／評価器、scripted policyによるCPU接続試験、OFT精度audit、planと単発remote probe。未実装：他3モデルの完全なH100環境lock・全依存artifact固定、GR00T LIBERO重みの確保。未検証：他3モデルの環境導入・実重みロード・1推論・1タスク・同期／非同期成功率、OFT BF16のH100実推論。詳しくは[更新監査](READINESS_UPDATE_JA.md)。
