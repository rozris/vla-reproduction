# Beyond LLM §5: VLA + LIBERO

4モデル切替: [H100 / Ubuntu用セットアップと評価手順](docs/reproduction/MULTI_MODEL_SERVER_JA.md)。`--model`と`--policy-url`でGR00T N1.6、π0.5、OpenVLA-OFT、Cosmos-Policyを選択できます。実モデルのGPU検証は別途必要です。

現在の入口は`python -m beyond_eval.run_benchmark`です。旧Stageノートは過去の条件を説明しており、現行仕様は[CONTROL_CONTRACT_V2_JA.md](docs/reproduction/CONTROL_CONTRACT_V2_JA.md)を参照してください。

既定の`virtual_event`は、実測推論時間を仮想時刻へ反映する因果的な閉ループです。`hold_target`で前回OSC目標を保持し、`boundary_before_dispatch`で残りm行動を消費する前に先読みします。原論文の未公開実装と同一であることを主張するものではありません。

```bash
cd openvla-oft
python -m unittest discover -s beyond_eval/tests -v

# 新しい条件では新しい出力先と同期RTT校正を使用する。
python -m beyond_eval.run_benchmark \
  --mode sync --timeline virtual_event --env-step-ms 2 \
  --step-budget env --max-steps 75000 --num-tasks 10 --trials 5 \
  --output-dir beyond_eval/results/v2_sync_2ms --no-save-video

python overlap_sweep.py \
  --overlaps 0.10 0.25 0.50 --timeline virtual_event --env-step-ms 2 \
  --step-budget env --max-steps 75000 --num-tasks 10 --trials 5 \
  --calibrate-from-sync-dir beyond_eval/results/v2_sync_2ms \
  --output-root beyond_eval/results/v2_sweep_2ms --no-save-video
```

上はSpatialチェックポイント、仮想150秒の例です。スイート変更時は対応する`--suite`と`--checkpoint`を指定します。環境刻みを変える場合、`--max-steps`も同じ物理時間になるよう変更します。安定化は省略時500 msです。モデル重みは現状4bitのままで、論文の非量子化・compile条件の同一性は別途検証が必要です。

[既存結果の再集計](docs/reproduction/validation_v2/recalculated/README.md)は旧制御方式で収集したデータです。成功時間は仮想時間・タスク等重みで修正しています。

`tools/run_multisuite_{night,pilot5,4090_periods}.py`は旧結果の継続・比較用で、明示的に旧保持と`legacy_after_step`を使用します。新制御の検証には上記入口を使用してください。

元OpenVLA-OFTのセットアップとモデル利用法は[SETUP](redme/SETUP.md)、[LIBERO](redme/LIBERO.md)、[ALOHA](redme/ALOHA.md)を参照してください。
