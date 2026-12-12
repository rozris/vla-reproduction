# π0.5 K8 を物理 GPU1 で実行する

基準は 484bb0ba31bbab9cbb5611565926ede4fca94254。新しい worktree と新しい D を使う。GPU0 の OFT には操作を行わない。旧 π0.5 H10/K10 は固定観測と環境の参照専用。

## 1. CPU事前確認

研究室サーバーの tmux 内で実施する。納品 SHA を PIN に設定しておけば違う版での実行を拒否する。

```bash
set -euo pipefail
BASE="$HOME/vla-reproduction"
REPO="$BASE/vla-reproduction"
git -C "$REPO" fetch origin experiments/pi05-gpu1-20261212
SHA=$(git -C "$REPO" rev-parse FETCH_HEAD)
test "$SHA" = "${PIN:-$SHA}"
git -C "$REPO" merge-base --is-ancestor 484bb0ba31bbab9cbb5611565926ede4fca94254 "$SHA"
WT="$BASE/pi-gpu1-$SHA"
if [ ! -e "$WT" ]; then git -C "$REPO" worktree add --detach "$WT" "$SHA"; fi
test "$(git -C "$WT" rev-parse HEAD)" = "$SHA"
cd "$WT/experiments/spatial10-stage1"
bash gpu1_batch.sh new
```

表示された D を控える。既存の .venv-libero-h100 と priority-YJaBCiNJ/pi-smoke/approved-profile.json の π0.5 専用環境を使用する。CPUテスト、固定資産と環境、初期状態、ffmpegを確認する。事前確認だけ再試行する場合は `bash gpu1_batch.sh preflight "$D"`。D は同一コード版の候補が1つなら省略できる。新規作成は初回だけ。

## 2. 研究室の割当承認後

物理GPU1のUUIDを自動取得する。上限秒数、今回のD全体に許可されたバイト数、空き容量の下限バイト数を入力する。共有NFSでは df の空き容量とユーザーの割当が異なる場合がある。停止処理に十分な余裕を残す。各段階で対象を確認してから yes を入力する。未承認の段階では入力待ちになる。

```bash
bash gpu1_batch.sh run
```

手動で番号とUUIDを渡す場合の同等の入口。SEC、CAP、FREE は研究室の承認値を使う。

```bash
GPU_UUID=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader,nounits)
"$HOME/vla-reproduction/.venv-libero-h100/bin/python" -B pi_batch.py run "$D" \
  --gpu-index 1 --gpu-uuid "$GPU_UUID" --seconds "${SEC:?}" --bytes "${CAP:?}" --reserve "${FREE:?}"
```

- H10 は GPU0 の fifo-smoke-0-0 の最初の warmup の観測、言語、初期乱数キーを再使用する。GPU1で既存固定Autotuningをstrict reuseし、独立2プロセスと保存済みnative Actionをビット比較する。比較はこの入力についてのみ成立する。compatibility/comparison.json を確認する。
- 固定ファイルが使えない場合は原因を調べる。再生成の別承認を取得した場合のみ新規 D を作り、`bash gpu1_batch.sh run "$D" --retune-h10` を実行する。h10-tuning 以下に独立生成し、固定後も同じ比較を要求する。再開時も同じ指定を使う。H12 は tuning 以下に別途生成し、probe で重み、BF16、noise、先頭8行RMSE、独立プロセス再現性を確認する。
- H10/K8 400件、H12/K8 300件、Oracle 300件、Gain Mismatch 1200件。各SmokeはStudyに登録しない。H12で停止した場合、同じ D と `--parts h10,future` で継続できる。FutureはH10の400件完了が前提。正式条件のIDとsampling groupにGPU情報は含めない。
- GPU0 の既存 OFT が runner.lock を保持している場合、time-alignment-future-RAPqPa1u/study の plan SHA ef2e05d3f18cdbf44381298c556e7e7567b2a5b643020042eeaa1e8799f7b03c、GPU0 UUID、対象モデル、承認記録を確認する。未知の稼働中planは拒否する。対象GPUの外部計算プロセスを検出したら停止する。モデル通信は継承した socketpair を使い、TCPポートを開かない。
- allocation.json は物理GPU、PCI、型式、Compute Capability、ドライバを記録する。profile の gpu0_uuid は参照元の情報。実際の起動先は allocation。UUIDでCUDAを隔離し、論理0のUUIDとPCI、JAX GPU数・番号・型式を検査する。CUDA Runtime が動的ロードされていない場合はバージョン欄をnullとする。ptxasとlibdeviceはSHA検証する。
- EGL はデバイスUUIDまたはDRMのsysfs PCIで照合する。robosuite 1.4.1 の import 時の番号検査とUUID指定を両立するため、CUDA制限を維持して import した後、描画開始前に EGL 番号を指定する。実際の main と shadow の current display を再照合する。識別できない場合は中止し、番号の推測で続行しない。configuration.json と handshake.json が証跡になる。
- CPUスレッドは主要なBLASとOpenMPを1に制限し、TMPDIRとCUDAキャッシュを出力先内で分離する。CPU・RAM・NFS帯域は共有。各試行の開始と終了時にOFTロックの状態を記録する。実RTTは並行負荷を含み得るため、単独測定との性能比較には留保が必要。

## 3. 進捗、停止、再開

同じ worktree の experiments/spatial10-stage1 に移動する。別シェルから各コマンドを個別に実行できる。

```bash
bash gpu1_batch.sh status
```

```bash
bash gpu1_batch.sh stop
```

STOP は次のセル境界で確認する。技術試験とH10診断は処理単位で待つ。終了を確認後、新しい利用枠を承認する。resume は実行ロックを確認し、STOPを退避する。中断attemptを残し、監査済みセルを再利用する。

```bash
bash gpu1_batch.sh resume
```

## 4. 両測定の終了後にCPU集計

```bash
bash gpu1_batch.sh report
```

実行中のOFTや本ブランチのπ0.5がある間は統合再監査を拒否する。元の987c700版OFTを固定worktreeで再監査する。Stage 3に取り込まれた対照700件は重複計上しない。CSV、JSON、SVGを含むexport-*.tar.gzとSHAを出力する。未完了はprovisional。pairedの差はtargetからreferenceを引いたpp。集計はNFS負荷が大きい。ローカルで `scp H100のSSH別名:表示された絶対パス .` を実行し、sha256sumで照合する。
