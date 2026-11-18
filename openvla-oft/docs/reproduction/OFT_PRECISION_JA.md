# OpenVLA-OFT：4bit／非量子化BF16の確認

対象はL1／Spatial／chunk8。既存 [`serve_oft.py`](../../../tools/h100/serve_oft.py) → [`backends.OpenVLA`](../../beyond_eval/serving/backends.py) → 公式 [`initialize_model()`](../../experiments/robot/libero/run_libero_eval.py) を維持する。今回、重みの再取得、演算dtypeの強制変更、評価中の計測フックは追加していない。

## sourceで確認した伝播

| 項目 | 既存実装での指定 |
|---|---|
| precision | 4bitならload_in_4bit=True、bf16ならFalse。backend→GenerateConfigへ渡しload_in_8bitはFalse |
| VLA | get_vla()がfrom_pretrainedへtorch_dtype=torch.bfloat16と上記flagを渡す。非量子化ならcudaへ移動 |
| Action Head | get_action_head()がL1RegressionActionHeadをBF16へ移してstate_dictをロード |
| Proprio Projector | get_proprio_projector()がProprioProjectorをBF16へ移してstate_dictをロード |
| 入力 | get_vla_action()がprocessorの浮動入力をBF16へ。整数token IDは整数。proprioはVLA側でtensor化 |
| 出力 | protocol.validate_actionsが有限8×7とgripper範囲を検査。canonical actionのfloat64をモデル演算精度と呼ばない |

これはコードの指定であり、実重みの全parameterがBF16である証拠ではない。4bitには量子化storage／計算dtypeがあり、BF16でもbufferや内部accumulationにFP32があり得る。

## ロード後の監査

[`precision_audit.py`](../../../tools/h100/precision_audit.py) は先頭parameterだけでなく、VLA／vision／head／proprioの全parameterとbufferを調べる。

- dtype別要素数、device、BF16以外のfloating parameter例を保存する。
- is_loaded_in_4bit／is_loaded_in_8bit／is_quantized、bitsandbytes moduleを検査。bf16要求に量子化があれば停止する。
- head／proprioのfloating parameterがBF16かを検査。不一致は停止。backboneのFP32混在はそのまま報告し、勝手にcastしない。
- memory_after_loadにallocated／reserved／peak bytesを保存。PyTorch allocatorの値で、CUDA contextや他processを含む全VRAM使用量ではない。

`precision`／`precision_requested` は要求値。`precision_audit.json` とmetadataのhistogram／flags／`all_components_floating_parameters_bf16` を併せて判断する。VLAとvisionのparameter storageは重複するので、要素数から計算したbytesを足してVRAMとしない。

## 実行境界dtypeを単発で見る

[H100手順](H100_SETUP_JA.md)のreview worktree・変数・GPU割当・EGL・既存manifestを先に確認する。稼働中d1a5db3 processには適用しない。

```bash
cd "$BRIDGE_ROOT"
"$MODEL_VENV/bin/python" "$REPRO_ROOT/tools/h100/serve_oft.py" \
  --manifest "$CHECKPOINT_MANIFEST" --precision 4bit --gpu-authorized --load-only \
  --observation "$RUNS/simulator-review-01/observation.npz" --output-dir "$RUNS/precision-4bit-review-01"
"$MODEL_VENV/bin/python" "$REPRO_ROOT/tools/h100/serve_oft.py" \
  --manifest "$CHECKPOINT_MANIFEST" --precision bf16 --gpu-authorized --load-only \
  --observation "$RUNS/simulator-review-01/observation.npz" --output-dir "$RUNS/precision-bf16-review-01"
```

同じmanifest／snapshotを参照し、設定・コードだけcopy、重みはsymlink。再取得しない。manifest SHA、model ID、resolved revision、実行後config／code hashも照合する。local loaderはsourceをviewへ同期するため、HF ID直接指定の旧経路とコードが異なる場合がある。サイズを検査するが、全重みの毎回の再hashではない。

| ファイル | 確認する内容 |
|---|---|
| startup.json | Python／GPU／driver／Torch／CUDA／Git／実行コマンド |
| precision_audit.json | 全parameter／bufferのdtype、量子化、issues |
| policy_metadata.json | 数値設定、manifest／revision／code hash、load後memory |
| one_prediction.npy／prediction_check.json | 有限8×7 actionと観測hash。task成功の証拠ではない |
| inference_precision_probe.json | vision／language／head MLP／proprioの入出力dtype・shape、単発推論前後memory |

OFTはpredict_action()からhead.model(...)を呼び、head本体のforwardを通らない。probeは実際に呼ぶhead MLP／vision／language／proprioへhookを付け、kwargsも観測し、終了・例外時とも解除する。missing_component_hooksがあれば、その経路の実行を確認できていない。

これは境界tensorの観測であり、kernel内部のsoftmax／accumulation精度の完全証明ではない。**hookはload-only＋observationのときだけ**で、通常serverのtimed predictには残らない。単発probe値を速度比較やRTT校正にしない。推論peakはprobe直前にresetして測り、load後のpeakとは区別する。

## 閉ループ比較と検証範囲

4bitの正常ロード→1推論→1taskを確認してからBF16へ進む。BF16は別process／output／metadataとし、同時常駐を前提にしない。同じmanifest、code、suite／task／seed、chunk8、period50ms、env2ms、hold／prefetch／budget／sensor／transportを固定し、precisionやserver起動が変われば同期RTTを再測定する。

CPUテストでは既存backendのFalse／True伝播、quantization検出、mixed dtype報告、hookの実経路と解除を検証する。公式の小さいhead／proprioのCPU BF16確認は[更新監査](READINESS_UPDATE_JA.md)を参照。**H100実重みの最終成否・VRAM・action・成功率はCodexでは未検証**。投入済み4bit tmuxテストも結果未確認とする。
