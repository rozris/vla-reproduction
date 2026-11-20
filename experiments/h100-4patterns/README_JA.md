# H100 BF16：8 Action × 校正周期 × Overlap 比較（修正版）

## 変更点（zero-delta診断40エピソード後）

このブランチは**元の評価コードを変更しません**。基準コミット `d1a5db35551d73de2f4b147588d287c25998fe11` の評価コードを各RUNの `overlay/` にコピーして実行します。

- 物理更新：**2ms**（MuJoCo `env-step-ms`）
- VLA Action適用：**制御周期 Δt ごとに1個**（8 ActionのChunk）
- Action間：**必ず`hold_target`**。OSC目標を2msごとにzero-deltaで上書きしない
- 非同期プリフェッチ開始：残り`ceil(8×p)` Action＝10%:1、25%:2、50%:4
- 現在のChunkの未実行Actionは破棄せず、次のChunkが先に完成したらPending Queueに保持
- 8個のActionを最後まで実行する時間は **8×Δt**（Action適用時刻は0, Δt, ...,7Δt）。**Task成功や設定したエピソード制限で最後のChunkだけ未完了になる場合は例外**
- 物理更新の2ms境界に合わせた最大2ms未満のスケジューリング誤差は監査で許容・計測
- 同期RTT校正時は`hold_between=hold_target`、`hold_stall=hold_target`、50ms、BF16、`warmup=2`を固定
- RTTmax = **同期エピソードそれぞれの最大観測〜Action準備完了RTTの平均**。10タスク×5回の場合50エピソード
- H100評価は`--rtt-max-ms`を評価プログラムへ渡し、内部の式5 `Δt=1.5×RTTmax/ceil(8×p)`で周期算出
- RTX4090固定周期は10%=223.0ms、25%=111.5ms、50%=55.8ms
- 評価後に `configuration.json` の実際の周期を要求値と照合し、`action_trace.csv` から**8Actionの実行・Chunk内周期・Action間Hold**を監査

## 比較4条件 × Overlap3値

| 周期 | 推論中のシミュレーション時刻 | Action間Hold | Queue枯渇時 |
|---|---|---|---|
| RTX4090論文周期 | replay | hold_target | zero_delta |
| RTX4090論文周期 | freeze | hold_target | hold_target |
| H100校正周期 | replay | hold_target | zero_delta |
| H100校正周期 | freeze | hold_target | hold_target |

どの条件も**実行中のActionはΔtの間OSC目標を保持**します。`zero_delta`はQueueが空の制御境界でのみ投入し、次の制御境界までその目標を保持します。freezeは推論時間をロボットの仮想時計に加えない反実仮想アブレーションです。freezeとzero_deltaは**単一要因だけの比較ではありません**。

`virtual_event`はGPU推論遅延を仮想時刻に因果的に再生する形式で、実時間のCPU/GPU同時実行ではありません。論文との相違（モデルのコンパイル無効等）も引き続き残ります。

## サーバー側の実験スクリプトだけ更新

既存の成功済み実験コードやmainブランチは変更しません。`git checkout`や`reset --hard`は使いません。

```bash
BASE=/home/natsuki/vla-reproduction
REPO="$BASE/vla-reproduction-h100-port"
TOOLS="$BASE/h100-experiment-tools/experiments/h100-4patterns"
cp "$TOOLS/run_sweep.py" "$TOOLS/run_sweep.py.pre_chunk_fix"
GIT_SSH_COMMAND="ssh -i $HOME/.ssh/id_ed25519_github -o IdentitiesOnly=yes" git -C "$REPO" fetch origin experiments/h100-bf16-4patterns-20261119
for f in run_sweep.py launch.sh verify_controller_contract.py verify_action_chunks.py README_JA.md; do git -C "$REPO" show "FETCH_HEAD:experiments/h100-4patterns/$f" > "$TOOLS/$f" || break; done
```

## GPUを使わないテスト

```bash
cd "$TOOLS"
python3 run_sweep.py --gpu 0 --tasks 1 --trials 1 --dry-run
"$BASE/.venv-libero-h100/bin/python" verify_controller_contract.py
```

`verify_controller_contract.py`はCPU上で実際の`ActionQueue`と`VirtualControlClock`を使って、Overlap 3値×4090周期/H100相当周期の6ケースを検査します。

## tmuxの13エピソード確認

**共有GPU0の正式な利用許可があり、自分の古いモデルサーバーが停止していること**を確認後、以下を実行：

```bash
tmux new-session -d -s h100-chunk-smoke 'cd /home/natsuki/vla-reproduction/h100-experiment-tools/experiments/h100-4patterns && H100_GPU_AUTHORIZED=YES GPU_INDEX=0 TASKS=1 TRIALS=1 bash launch.sh 2>&1 | tee -a /home/natsuki/h100-chunk-smoke.log'
```

2秒ごとではなく2msの物理更新、校正周期ごとに8 Actionが順番に適用されていることを `action_chunk_audit.json` と `action_chunks.csv` で確認してください。

## 650エピソード本測定

13エピソードの再検証と監査が正常であれば、`TASKS=10 TRIALS=5` で同じ`launch.sh`を実行します。

```bash
tmux new-session -d -s h100-4p 'cd /home/natsuki/vla-reproduction/h100-experiment-tools/experiments/h100-4patterns && H100_GPU_AUTHORIZED=YES GPU_INDEX=0 TASKS=10 TRIALS=5 bash launch.sh 2>&1 | tee -a /home/natsuki/h100-4p.log'
```

ログ：`tmux capture-pane -pt h100-4p -S -40`、集計：`cat $(cat /home/natsuki/vla-reproduction/h100-runs/latest-h100-4patterns.txt)/comparison_summary.csv`。

**CPUスクリプトの静的照合と実装登録は実施していますが、研究室H100で修正後の13エピソード実機確認は未実施です。**
