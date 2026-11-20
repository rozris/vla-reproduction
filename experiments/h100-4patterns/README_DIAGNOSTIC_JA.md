# BF16のHold方式・10試行診断（600エピソード本測定前）

2026-11-20 の pilot は 13/13 実行・時間監査合格、13/13 failure。別途 BF16 + sync50 + hold_target/hold_target は Task 0 Trial0 で success=True、5.816s。**制御方式とstep budgetが同時に違ったため、同一条件下の対照比較を先に行う。**

## 第1段階（本スクリプト）

Task 0の同じ10初期状態を全条件で使用。各10試行・計40エピソード。BF16、sync、50ms Action周期、2ms MuJoCo tick、control budget220、native_on_request、sensor 2ms、seed7、warmup2、EGLを統一。

| Name | hold-between | hold-stall |
|---|---|---|
| target_target | hold_target | hold_target |
| target_zero | hold_target | zero_delta |
| zero_target | zero_delta | hold_target |
| zero_zero | zero_delta | zero_delta |

全条件で `episodes.csv`、`inference_requests.csv`、`action_trace.csv`、`configuration.json`、`virtual_timing_audit.json` を保存。診断用overlayに限りActionトレースに次を追加します。

- `diagnostic_eef_before` / `diagnostic_eef_after_tick`: 制御時点と直後2msのエンドエフェクタ位置
- `diagnostic_osc_goal_before` / `diagnostic_osc_goal_after_tick`: OSC制御目標の推移
- `paired_trial_diagnostics.csv`: 同一初期状態ごとの成否・RTT・Staleness・Stall・Hold tick数・EEF移動量
- `paired_successes.json`: どのtrialでどの条件が成功したか

位置は各制御時点でのサンプリングであり、連続した全物理軌道ではない。目標値が取得できない場合は空欄で残します。物理的同等性の証明ではありません。

## コード取得（既存worktreeを変更せずファイルを追加）

すでに専用worktreeがあり、カスタマイズ済みのrun_sweep.pyを残したい場合：

```bash
BASE=/home/natsuki/vla-reproduction
REPO="$BASE/vla-reproduction-h100-port"
TOOLS="$BASE/h100-experiment-tools"
GIT_SSH_COMMAND="ssh -i $HOME/.ssh/id_ed25519_github -o IdentitiesOnly=yes" git -C "$REPO" fetch origin experiments/h100-bf16-4patterns-20261119
git -C "$TOOLS" restore --source=FETCH_HEAD -- experiments/h100-4patterns/diagnose_holds.py
```

注意: 上の `FETCH_HEAD` は `$REPO` 側で作られるため、別worktreeの `$TOOLS` では同じGit object storeでもFETCH_HEAD解決が異なる場合があります。**確実なのは**同じ `$REPO` で以下のコマンドを使うこと：

```bash
git -C "$REPO" show FETCH_HEAD:experiments/h100-4patterns/diagnose_holds.py > "$TOOLS/experiments/h100-4patterns/diagnose_holds.py"
```

この方法は変更済みのGPU0版run_sweep.pyを上書きしません。

## 実行前

正式なGPU0使用許可を確認し、自分の`bf16-hold-check`を停止します。前回の`h100-test`／`h100-4p`等が空き待ちしている場合は二重起動を避けて停止してください。他人のプロセスは停止しないこと。

```bash
tmux ls
ss -ltnp | grep ':8000' || echo "port8000 free"
nvidia-smi -i 0
```

## 最初はGPUを使わない計画確認

```bash
cd /home/natsuki/vla-reproduction/h100-experiment-tools/experiments/h100-4patterns
python3 diagnose_holds.py --gpu 0 --trials 10 --dry-run
```

## tmuxに登録

GPU0の使用許可がある場合のみ：

```bash
tmux new-session -d -s h100-holds 'cd /home/natsuki/vla-reproduction/h100-experiment-tools/experiments/h100-4patterns && H100_GPU_AUTHORIZED=YES python3 -u diagnose_holds.py --gpu 0 --trials 10'
```

GPU0利用率10%以下が連続10秒かつCUDA Compute PID不在を確認してからロードし、実行中に別のcompute PIDが出たら自身のサーバーと測定を一時停止します。**GPUが空いたことは利用許可ではありません。**

## 監視と成果物

```bash
tmux capture-pane -pt h100-holds -S -50
RUNS=/home/natsuki/vla-reproduction/h100-runs
BATCH=$(cat "$RUNS/latest-h100-hold-diagnostic.txt")
cat "$BATCH/paired_trial_diagnostics.csv"
```

データ本体は `$BATCH/conditions/...` にあります。

## 次の意思決定

Aが成功し、BとCの成否が分かれれば、Stall時とAction間のどちらのHoldが効いているか判別しやすい。各条件10試行は探索的であり、成否差の確定には追加測定が必要。**この結果を解析してから**4090/H100周期×Overlap×freeze本比較に進む。
