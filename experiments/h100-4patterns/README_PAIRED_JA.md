# 同期vs非同期の同一条件比較と、論文式(5)の校正実験

新規ツール: paired_study.py。既存main、基準コミットd1a5db35551d73de2f4b147588d287c25998fe11、従来の600エピソード実験の設定は書き換えない。

## 共通の物理条件

BF16 OpenVLA-OFT、LIBERO-Spatial、seed=7、chunk=8、MuJoCo tick=2ms、sensor latency=2ms、virtual_event、native_on_request、warmup inference=2、stabilization=500ms。Action間のOSC目標はhold_target。Queue枯渇時は同期も非同期もzero_deltaを1制御周期だけ適用し、その間の2ms ticksはhold_target。最大制御機会220、horizon=extend、Action Queue先読みは残りceil(8p)。

推論と物理計算がホスト時間で同時実行されるわけではなく、測定した推論遅延を仮想時刻へ因果的に再生する方式。

## Phase fixed: 80 episodes

- 制御周期 50ms × sync/async10%/async25%/async50% × Task0の10初期状態 = 40 episodes
- 制御周期100ms × 上記4条件 × Task0の10初期状態 = 40 episodes
- 同一Task ID / Trial IDで比較。元のLIBERO初期状態SHA256と安定化後のカメラSHA256、EEF位置も保存する。

固定周期でOverlap率を増加しても成功率が必ず単調減少するわけではない。同期/非同期の因果差を先に検証する。

## Phase eq5: 40 episodes

- 同期50ms、Task0 ×10 trialsを用いて各episodeのmax RTTを測定
- RTTmax は各episode max RTTの平均
- p = 10/25/50% ごとに control_period_ms = 1.5 * RTTmax / ceil(8p)
- 非同期3条件×10 trials = 30 episodes
- Eq5はOverlap率と周期を同時に変更するため、固定周期Phaseとは解釈を分ける。
- 原論文Figure 12では各task30 rolloutsで、ShortはSpatial/Goal/Object 30 tasks。本実験はまずTask0のスモークであり、論文全体の再現値とは違う。

## サーバー取得（GPUでなくshellで実行）

    BASE=/home/natsuki/vla-reproduction
    REPO="$BASE/vla-reproduction-h100-port"
    TOOLS="$BASE/h100-experiment-tools/experiments/h100-4patterns"
    GIT_SSH_COMMAND="ssh -i $HOME/.ssh/id_ed25519_github -o IdentitiesOnly=yes" git -C "$REPO" fetch origin experiments/h100-bf16-4patterns-20261119
    git -C "$REPO" show FETCH_HEAD:experiments/h100-4patterns/paired_study.py > "$TOOLS/paired_study.py"

既存worktreeを保全し、run_sweep.pyもmainも変更しない。run_sweep.pyは2026-11-21の8-action監査対応版を用いること。

## CPU側の確認

    cd "$TOOLS"
    python3 -m py_compile paired_study.py
    python3 paired_study.py --phase fixed --tasks 1 --trials 10 --gpu 0 --dry-run
    "$BASE/.venv-libero-h100/bin/python" verify_controller_contract.py

## 実行前

必ず共有H100 GPU 0の正式利用許可を得る。自分のBF16 server（8000番ポート）が残っていれば、過去の結果保全後、自分のサーバーのみ停止。GPUが空いていることと利用許可は別。

    tmux ls
    ss -ltnp | grep ':8000' || echo "port8000 free"
    nvidia-smi -i 0

## まず8エピソードのsmoke

    tmux new-session -d -s h100-paired-smoke 'cd /home/natsuki/vla-reproduction/h100-experiment-tools/experiments/h100-4patterns && H100_GPU_AUTHORIZED=YES python3 -u paired_study.py --phase fixed --gpu 0 --tasks 1 --trials 1 2>&1 | tee /home/natsuki/h100-paired-smoke.log'

すべてのAction監査に合格したら80エピソードに進む。

## 80エピソード固定周期比較

    tmux new-session -d -s h100-paired-fixed 'cd /home/natsuki/vla-reproduction/h100-experiment-tools/experiments/h100-4patterns && H100_GPU_AUTHORIZED=YES python3 -u paired_study.py --phase fixed --gpu 0 --tasks 1 --trials 10 2>&1 | tee /home/natsuki/h100-paired-fixed.log'

## 40エピソード論文式(5)比較

    tmux new-session -d -s h100-paired-eq5 'cd /home/natsuki/vla-reproduction/h100-experiment-tools/experiments/h100-4patterns && H100_GPU_AUTHORIZED=YES python3 -u paired_study.py --phase eq5 --gpu 0 --tasks 1 --trials 10 2>&1 | tee /home/natsuki/h100-paired-eq5.log'

同時起動させず、前のrunが完全に終了していることを確認する。

## 分析

    RUNS=/home/natsuki/vla-reproduction/h100-runs
    BATCH=$(cat "$RUNS/latest-h100-paired.txt")
    cat "$BATCH/paired_summary.csv"
    cat "$BATCH/fixed_period_pairwise.csv"
    cat "$BATCH/initial_state_pairing.json"
    tail -n 15 "$BATCH/progress.jsonl"

Phase eq5ではcalibration.jsonも確認する。時刻は成功エピソードのみの平均と全体終了時間を分けて解釈。10 trialの結果は探索的、複数タスク・30 trial以上への拡張は後で行う。
