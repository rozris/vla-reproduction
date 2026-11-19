# H100 BF16 LIBERO-Spatial 4条件×Overlap 10/25/50%

研究室H100用の隔離した予備評価スクリプトです。**既存のGitHubリポジトリ、メインブランチ、サーバーの実験コードは変更しません。**

## 構成
- モデル: OpenVLA-OFT LIBERO-Spatial、**BF16非量子化**
- LIBERO-Spatial 10タスク × 5試行。**同期RTT校正50試行＋比較600試行＝計650エピソード**
- 制御周期: 論文RTX 4090の 223.0 / 111.5 / 55.8 ms と、H100で同期校正した RTTmax の式(5)に基づく周期
- 各周期でOverlap 10%, 25%, 50%を実行
- 二つの時間条件: zero_delta（推論遅延を仮想時刻に再生）、freeze（推論時間を仮想時刻へ加算しない対照実験）
- freezeは**論文に存在する方式だと主張するものではなく、反実仮想アブレーション**です
- 2msのMuJoCo tick、control budget=220、seed=7、warmup=2、sensor=2ms、EGL GPU1を使用
- 元コードはコミット d1a5db35551d73de2f4b147588d287c25998fe11 で固定
- Torch compile無効など、原論文と一致しない設定は残ります

## サーバーで取得（Windowsからscp不要）

```bash
BASE=/home/natsuki/vla-reproduction
REPO="$BASE/vla-reproduction-h100-port"
git -C "$REPO" fetch origin experiments/h100-bf16-4patterns-20261119
git -C "$REPO" worktree add --detach "$BASE/h100-experiment-tools" FETCH_HEAD
cd "$BASE/h100-experiment-tools/experiments/h100-4patterns"
python3 run_sweep.py --dry-run
```

別worktreeに置くので、サーバー側の現在のチェックアウトは変わりません。

## tmuxでGPUの空きを待つ

**GPU 1を正式に使用してよいと研究室から許可された場合のみ**、以前の自分のBF16推論サーバー（bf16-smokeなど）が動いていないことを確認してから：

```bash
tmux new-session -d -s h100-4p 'cd /home/natsuki/vla-reproduction/h100-experiment-tools/experiments/h100-4patterns && H100_GPU_AUTHORIZED=YES bash launch.sh'
```

GPU1の使用率が10%以下かつCUDA計算プロセスがゼロの状態が連続10秒続くまで待機し、その後モデルサーバーを自動起動して同期校正・比較測定を実行します。これはGPU割当機構ではありません。**正式な使用許可があることが必須**です。

他のGPU計算プロセスを検知した場合、自分の評価とモデルサーバーを停止し、再び空き待ちします。他人のプロセスは終了しません。

## 監視・結果

```bash
tmux capture-pane -pt h100-4p -S -50
RUNS=/home/natsuki/vla-reproduction/h100-runs
BATCH=$(cat "$RUNS/latest-h100-4patterns.txt")
tail -n 30 "$BATCH/progress.jsonl"
cat "$BATCH/comparison_summary.csv"
```

結果は $BATCH 内の calibration.json、各条件の episodes.csv / inference_requests.csv / action_trace.csv、virtual_timing_audit.json に保存します。

## 中止・注意

```bash
tmux send-keys -t h100-4p C-c
```

実験中にGPUを共有するとRTT校正や成功率に影響するため注意してください。virtual_eventは実測推論時間を仮想時計へリプレイする方式であり、物理シミュレーションと推論を実時間で同時実行するわけではありません。

**事前にスモークテストを推奨します**：`TASKS=1 TRIALS=1` として検証し、意図した時間軸と監査結果を確認した後に本測定を行ってください。
