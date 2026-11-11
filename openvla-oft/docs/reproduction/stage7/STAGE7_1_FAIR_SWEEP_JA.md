# Stage 7.1: Overlap 比較前の監査修正

対象: Stage 7 horizon-safe 版に適用する差分パッチ。`openvla-oft/` 直下で展開する。

## 今回の実測結果の要約
- `virtual_timing_audit.json`: 6 episode / 134 inference / 1,169 control trace, PASS (内部の因果関係のみ)
- success 1/6、残り5件は `control_budget` 終了。環境上限に起因するクラッシュや打ち切りは 0 件
- host時間と仮想時間が分離: 成功 episode は 20.60s (virtual) / 8.19s (host)
- 6 episode の最大 `virtual_observation_to_ready_ms` の平均 = 307.118733 ms
- Eq.(5)から Δt: overlap 10% =460.678ms, 25%=230.339ms, 50%=115.170ms（**予備値**）

## 修正内容
1. `beyond_eval/virtual_controller.py`: 同期実行なのに `virtual_inference_overlap_sec` が約6秒と記録される集計誤りを修正。Asyncで前のaction chunkが残っている間の次推論だけを重複と数える。**Syncの結果自体・action時刻・成功判定は変更しない**。
2. `overlap_sweep.py`: `--max-steps` を追加し、各 overlap の `run_benchmark.py` に引き継ぎ、manifest に記録。校正の比較条件にも含める。
3. `--step-budget control` で複数の異なる制御周期を比較すると各条件の仮想episode上限が変わる点を警告。
4. 新しいGPU不要の回帰テスト2件。

**注意**: 既に作成した同期実験CSV中の `virtual_inference_overlap_sec` は修正されない。古い同期CSVの同列は比較に使わないこと。RTT・成功率・他の仮想時刻列に影響はない。

## 導入
```bash
cd ~/vla-reproduction/openvla-oft
cp -a beyond_eval beyond_eval_before_stage7_1
cp overlap_sweep.py overlap_sweep_before_stage7_1.py
# ZIPをこのフォルダにダウンロード/コピーした場合
unzip -o beyondllm_stage7_1_fair_sweep_patch_20261109.zip -d .
python -m unittest discover -s beyond_eval/tests -v
```

## まず既存データで校正式を DRY RUN (実験結果として採用しない)
```bash
python overlap_sweep.py \
  --timeline virtual_event \
  --observation-mode native_on_request \
  --overlaps 0.10 0.25 0.50 \
  --num-tasks 1 --trials 1 \
  --sensor-latency-ms 2 --warmup-inferences 1 --seed 7 \
  --calibrate-from-sync-dir beyond_eval/results/stage7_sync_calib_horizonfixed \
  --no-save-video --dry-run
```
これは `control` budget の既存同期ベースラインに合わせるので、仮想episode時間上限の不公平性について警告する。

## 公平な仮想episode上限を使う再校正
```bash
python -m beyond_eval.run_benchmark \
  --mode sync --timeline virtual_event \
  --observation-mode native_on_request \
  --suite libero_spatial --num-tasks 3 --trials 2 \
  --control-period-ms 300 --sensor-latency-ms 2 \
  --warmup-inferences 1 --seed 7 \
  --step-budget env --max-steps 1320 \
  --env-horizon-policy extend --no-save-video \
  --output-dir beyond_eval/results/stage7_1_sync_env66s
python -m beyond_eval.verify_virtual_timing beyond_eval/results/stage7_1_sync_env66s
```
※ env上限1320×50ms=66.0s。追加の安定化10 tickはタスク時間の計測開始前であり、環境内部のhorizonは自動拡張される。

## 校正周期と条件の検証（新しい同期ベースラインで）
```bash
python overlap_sweep.py \
  --timeline virtual_event --observation-mode native_on_request \
  --overlaps 0.10 0.25 0.50 \
  --step-budget env --max-steps 1320 \
  --num-tasks 1 --trials 1 \
  --sensor-latency-ms 2 --warmup-inferences 1 --seed 7 \
  --calibrate-from-sync-dir beyond_eval/results/stage7_1_sync_env66s \
  --no-save-video --dry-run
```

## 少数試行の実行（DRY RUNが成功してから）
以下のコマンドは3つのoverlap条件を各task 1 trial実行する。成功率の結論は出さず、まず各条件の時間監査と物理状態進行を検証する。
```bash
python overlap_sweep.py \
  --timeline virtual_event --observation-mode native_on_request \
  --overlaps 0.10 0.25 0.50 \
  --step-budget env --max-steps 1320 \
  --num-tasks 1 --trials 1 \
  --sensor-latency-ms 2 --warmup-inferences 1 --seed 7 \
  --calibrate-from-sync-dir beyond_eval/results/stage7_1_sync_env66s \
  --no-save-video \
  --output-root beyond_eval/results/stage7_1_overlap_pilot
for d in beyond_eval/results/stage7_1_overlap_pilot/overlap_*; do
  [ -d "$d" ] && python -m beyond_eval.verify_virtual_timing "$d"
done
```

## 未検証・既知の制約
- RTX 4070 SUPER + LIBERO でのStage 7.1コード実行は未確認。GPU不要の単体テスト56件と既存同期CSVからのdry-runを確認した。
- 50msのenv制御刻みに対して、校正周期115.17ms等は量子化される。実際のvirtual action間隔・latenessを結果から必ず確認。
- 推論は仮想時間へ計測遅延を再生。真のGPU/物理計算同時実行やWebSocket通信を再現していない。
- `zero_delta`などAction Holdが原論文と厳密に一致するかは未確定。成功率やstalenessに影響する可能性がある。
- 仮想成功時間は「成功したエピソードだけの平均」なので、Overlap間では成功タスクを揃えた分析も必要。
