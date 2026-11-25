# H100 Stage E — 物理進行時間仮説の対照測定（2026-11-25）

## 目的・参照コード

- 原論文 Beyond LLM Serving (ASPLOS'27) §5.1、Table 7、Figure 11/12 の実装は、1 Action の内部物理時間を明記していない。標準LIBEROの50ms `env.step` を1回ずつ用いた可能性は仮説であり、著者実装を確認したわけではない。
- Codex `codex/fix-compile-nvml-integration` の `f2736064dc7266d1e805b8567661f8ec932073aa` をレビュー。`compile_wrapper.py`（実際の画像・言語forwardのcompile、元launcherのBF16/metadata契約維持）、`nvml_energy.py`（UUID照合、欠測invalid、GPUボード全体の壁時計batch energy）、`run_paper_features.py`（起動/再起動へのhook、隔離出力）を再利用。これらはCodexのCPU検証報告では132テスト成功だが、H100でcompile・NVML・実モデル・LIBEROを動かした結果は未確認。
- 評価基準 `d1a5db35551d73de2f4b147588d287c25998fe11`。既存の `ActionQueue`, `actuation`, `CameraSampler`, `Prediction`, `VirtualControlClock`, `schedule_prediction`、WebSocketクライアント、`run_benchmark.py` の環境初期化・trial選択を再利用。
- **GitHubと既存worktree、既存venv、既存実験結果は一切変更しない。** 本ZIPは別ディレクトリに配置。実行時に新しい出力フォルダ内だけに評価コードのコピーと独立したcontrollerを作る。

## 実験設計

| mode | scheduler | LIBERO env.step | Policy ActionあたりのMuJoCo時間 | 役割 |
|---|---|---|---|---|
| continuous2 | 共通Δt、2ms格子 | 2ms/500Hz | Δt（2ms丸め） | 現行方式に相当 |
| fixed2_50 | 同上 | 2ms/500Hz ×25 | 50ms | 物理進行量だけの対照 |
| native50 | 同上 | 50ms/20Hz ×1 | 50ms | 標準LIBERO方式の仮説 |

全方式で内部積分2ms、BF16 OFT、chunk=8、seed7、Spatial task/trial対応、初期安定化500ms、warmup inference=2、センサ遅延2ms（nominal）、追加転送0、先読み残りceil(8p)、旧Chunkを順次消化、同じstall policy、`hold_target`。初期状態の元データ・安定化後qpos/qvel・画像・最初の8Actionのハッシュを保存する。native50の安定化やOSC/観測更新の違いは交絡になり得るため、中間対照fixed2_50を使う。50ms固定であっても、終了成功/horizon時の最後のスロットは途中終了することがある。native50の成功判定はenv.step単位。全方式でエピソード時間は最終制御スロット末尾まで計上する。従来virtual_eventは最終制御予算の直後の1tickで止めるため、以前のログと末尾の時刻定義は同一ではない。

- `--latency fixed`（既定）：同期50ms・continuous2の各episode最大実測観測→ready RTTを平均し、各方式共通のRTTとして仮想スケジューラに再生する。GPU推論は実施し実測値も記録する。共通RTTを使用したEq.(5)は `Δt=1.5×RTTmax/ceil(8p)`。比較間でRTT変動を排除するための人工的な制御条件。実時間性能の評価ではない。
- `--latency measured`：同じ共有校正値で周期を固定するが、各推論の測定遅延を仮想時間へ反映する。論文の時間設計に近い検証。物理計算とGPUは壁時計で同時実行しない。
- `--rtt-ms 128.47134205326438` は以前の値を使って校正を省略する選択肢。原則新規校正を推奨。compile ON/OFF間の使い回しは禁止。`--period-source paper4090` はTable 7の223/111.5/55.8msを移植する別比較（主実験と混ぜない）。
- `--stall-physics advance`（既定）：Queue枯渇時にzero_deltaを制御境界で与え、各方式の物理時間を進める。固定方式もStall1回で50ms進む。`--stall-physics freeze` は待機時の物理進行を全方式で0にする別対照。物理進行中のzero_delta連続上書きは行わない。
- `--budget control --max-steps 220`（既定）：過去の上限と一致。`--budget policy --max-steps 220 --max-control-slots 880` はStallをPolicy Action予算に含めない追加対照。安全上限880は実験仕様として記録。
- `--compile-mode off --nvml-energy off`（既定）：物理時間の因果検証に集中。Codexの機能を使う追加実験は `--compile-mode max-autotune` と `--nvml-energy on`。設定を混ぜず校正をやり直す。電力はロード/compile/prewarm/idle/calibration/evaluationを含むバッチ全体であり、Figure 12のepisode Jと直接比較できない。

## 1. ローカルから研究室サーバーへ転送

Windows DownloadsへZIPを保存した後、ローカルWSLで実行:

```bash
scp -P 10024 -i ~/.ssh/id_ed25519_lab \
  /mnt/c/Users/natsu/Downloads/h100_physics_hypothesis.zip \
  natsuki@133.5.17.138:~/h100_physics_hypothesis.zip
```

## 2. サーバーで既存ファイルを壊さず準備

```bash
BASE="$HOME/vla-reproduction"
SOURCE="$BASE/vla-reproduction-h100-port"
FEATURE_SHA=f2736064dc7266d1e805b8567661f8ec932073aa
EVAL_SHA=d1a5db35551d73de2f4b147588d287c25998fe11
FEATURE="$BASE/h100-feature-fix-${FEATURE_SHA:0:12}"
EVAL="$BASE/h100-evaluator-d1a5db3"
DEST="$BASE/h100-physics-hypothesis-$(date +%Y%m%d-%H%M%S)"

# fetchのみ。既存checkoutのブランチは変更しない。
GIT_SSH_COMMAND="ssh -i $HOME/.ssh/id_ed25519_github -o IdentitiesOnly=yes" \
  git -C "$SOURCE" fetch origin codex/fix-compile-nvml-integration
# 固定commitを使用。既に同一worktreeが存在する場合は再作成しない。
git -C "$SOURCE" cat-file -e "$FEATURE_SHA^{commit}"
git -C "$SOURCE" cat-file -e "$EVAL_SHA^{commit}"
[ -e "$FEATURE" ] || git -C "$SOURCE" worktree add --detach "$FEATURE" "$FEATURE_SHA"
[ -e "$EVAL" ] || git -C "$SOURCE" worktree add --detach "$EVAL" "$EVAL_SHA"
mkdir "$DEST" && unzip -n "$HOME/h100_physics_hypothesis.zip" -d "$DEST"

# 接続し直した場合用に現在のDESTを表示して記録
printf 'BASE=%s\nFEATURE=%s\nEVAL=%s\nDEST=%s\n' "$BASE" "$FEATURE" "$EVAL" "$DEST"
```

## 3. 事前検証（GPUを使用しない）

```bash
python3 "$DEST/run_physics_study.py" --feature-dir "$FEATURE" --repo "$EVAL" \
  --base-directory "$BASE" --preflight
python3 "$DEST/run_physics_study.py" --feature-dir "$FEATURE" --repo "$EVAL" \
  --base-directory "$BASE" --trials 1 --dry-run
```

PREFLIGHT PASS と、3方式×3Overlap=9比較episode + 校正1が表示されることを確認。preflightは同じ実ファイルを使った隔離overlay生成・構文・CPU模擬環境試験。実際のLIBEROカメラタイミング、物理エンジン、H100の実モデルはGPU smokeで検証する。別commitやtracked変更のあるworktreeは拒否する。

## 4. 10エピソード smoke（正式に割り当てられたGPUのみ）

GPU 0に正式な利用許可があることを確認する。GPU空きだけでは利用許可ではない。`ss -ltnp | grep ':8000'` と `nvidia-smi -i 0` で他ジョブを確認する。他の利用者のプロセスを止めない。

```bash
GPU=0
RUN_ID=$(date +%Y%m%d-%H%M%S)
OUT="$BASE/h100-runs/physics-smoke-$RUN_ID"
# tmuxの起動コマンドに設定を明示する
printf -v CMD 'export CUDA_VISIBLE_DEVICES=%q H100_GPU_AUTHORIZED=YES; python3 -u %q --feature-dir %q --repo %q --base-directory %q --output-dir %q --gpu %q --gpu-authorized --trials 1 --latency fixed --compile-mode off --nvml-energy off' \
  "$GPU" "$DEST/run_physics_study.py" "$FEATURE" "$EVAL" "$BASE" "$OUT" "$GPU"
LOG="$BASE/h100-runs/physics-smoke-$RUN_ID.log"
mkdir -p "$BASE/h100-runs"
tmux new-session -d -s "physics-smoke-$RUN_ID" "set -o pipefail; $CMD 2>&1 | tee '$LOG'"
echo "$OUT"
tail -n 30 "$LOG"
```

`OUT/result.json`の`study_complete=true`、`study/progress.jsonl`末尾の`all_complete`、`find "$OUT/study" -name physics_timing_audit.json`の10件のpassを確認。全件のタスク成功を要求しているわけではない。初期状態の一致・物理advance・Stall・最初のAction hashを確認する。p50でscheduler Δtが50ms未満でも、native50は50ms物理を進める人工的な二時計モデルとして許容する。エラーならログとauditを回収し、本試験へ進まない。

最小6比較 + 校正1で済ませたい場合は `--modes continuous2,native50`。ただし中間対照を含む9条件を推奨。

## 5. 本比較（90比較 + 校正10 = 100episode）

smokeが通ったら、上記と同様の起動コマンドで `OUT` を新しくし、`--trials 10` に変更。`--tasks 1`が既定。H100実測結果から判定した後で、`--latency measured`（新規OUT）を実施。必要に応じて`--stall-physics freeze`、`--budget policy`、`--period-source paper4090`をそれぞれ独立した出力で試す。先に成功率の傾向を得る目的で条件を選別しない。最終的なFigure 12比較は複数task・suite・30 trials/taskと、論文に近いcompile/エネルギー計測が必要。

## 6. 結果と回収

```bash
cat "$OUT/result.json"
cat "$OUT/study/calibration.json"
cat "$OUT/study/summary.csv"
cat "$OUT/study/paired_comparisons.csv"
tail -n 15 "$OUT/study/progress.jsonl"
# 大きいモデル重みへのsymlink/overlayを含めない
ARCHIVE="$HOME/$(basename "$OUT").tar.gz"
tar -czf "$ARCHIVE" --exclude='./study/overlay' --exclude='*/checkpoint-view' -C "$OUT" .
echo "$ARCHIVE"
```

ローカルWSLから上記ファイル名を指定してscp。ここにアップロードする。

### ログ定義

- `virtual_episode_sec`: 仮想スケジューラの最終スロット末尾。壁時計ではない。
- `simulation_sec`: `core.sim.data.time`から測定した実際のMuJoCo物理時間。初期安定化を除く。
- `host_wall_sec`: ホスト上の実経過時間。シミュレータ計算と推論の壁時計時間を含む。
- `staleness_ms`: scheduler時刻差（観測の名目センサ位相2msを含む）。
- `physical_staleness_ms`: 物理境界時刻差。ネイティブ画像の2ms位相は含めない（50ms環境での厳密な画像サンプル位相は別途実機確認が必要）。
- `policy_step_staleness`: 観測境界からPolicy Action適用直前までに消化したPolicy Action数。
- `physical_advance_ms`: `sim.data.time`実測差。計画ticksとactual ticksも各slotに保存。
- `paired_comparisons.csv`: task/trial/overlap対応、元初期状態、画像・観測・初回chunkの一致、qpos/qvel/EEF差、成功差を確認。まず同一制御周波数のcontinuous2対fixed2_50で物理時間量の影響を見る。
- `physics_timing_audit.json`: 旧監査を偽装せず、新しい二時計の監査。ready前適用禁止、FIFO 8Action、prefetch、各slot・物理実測時間、clock/physics/step Staleness、予算の整合性を確認する。

### 仮説の評価基準

連続物理方式でp10の失敗が多く、固定2ms×25の方式でp10が改善するか。両者は同じ500Hz環境なので、初期状態・共通仮想RTT・制御周期が一致していれば、主に1 Actionの物理進行量の効果を評価できる。native50だけ改善する場合、50ms標準制御（OSC・グリッパー・観測更新）そのものが原因候補。固定物理でOverlap増加に伴う物理/ActionステップStaleness増加・成功率低下・成功例時間短縮を確認する。Task0のみの成功率改善は論文の著者実装を証明しない。複数初期状態のペアごとの成否を集計し、Stallと終了予算の効果も分離する。論文のEq.(1)は時刻差を定義しており、ステップ数だけの定義ではない。

## 実行済み検証と未検証

チャット環境で、ユーザー提供 `h100-hold-diagnostic.tar.gz` の保存overlayから取り出した実際のqueue/clock/actuation/camera APIを用い、隔離overlayのinstrumentation、Python構文、CPU模擬環境の9 unittestを確認。9条件の物理時間/FIFO監査、物理Stalenessの理論方向、camera proxy、freeze、policy budget、終了途中の物理slot、改変検出を含む。`CPU_TEST_RESULTS.txt`を同梱。Codexの最新featureコードはGitHubで読み取ったが、ここでは研究室H100でのlauncher統合動作、実LIBERO/robosuiteのセンサ位相、BF16実モデル、NVMLやcompileは実行していない。GPU smokeが必要。
