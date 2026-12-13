# π0.5 K8 を物理 GPU1 で実行する

基準は 470d2f0b3e56e6781606a4becf599be0fa3f23b4。新しい worktree と新しい D を使う。GPU0 の OFT には操作を行わない。旧 π0.5 H10/K10 は固定観測と環境の参照専用。

## 1. CPU事前確認

研究室サーバーの tmux 内で実施する。納品 SHA を PIN に設定しておけば違う版での実行を拒否する。

```bash
set -euo pipefail
BASE="$HOME/vla-reproduction"
REPO="$BASE/vla-reproduction"
git -C "$REPO" fetch origin experiments/pi05-unattended-20261213
SHA=$(git -C "$REPO" rev-parse FETCH_HEAD)
test "$SHA" = "${PIN:-$SHA}"
git -C "$REPO" merge-base --is-ancestor 470d2f0b3e56e6781606a4becf599be0fa3f23b4 "$SHA"
WT="$BASE/pi-egl-$SHA"
if [ ! -e "$WT" ]; then git -C "$REPO" worktree add --detach "$WT" "$SHA"; fi
test "$(git -C "$WT" rev-parse HEAD)" = "$SHA"
cd "$WT/experiments/spatial10-stage1"
bash gpu1_batch.sh new
```

表示された D を控える。既存の .venv-libero-h100 と priority-YJaBCiNJ/pi-smoke/approved-profile.json の π0.5 専用環境を使用する。CPUテスト、固定資産と環境、初期状態、ffmpegを確認する。事前確認だけ再試行する場合は `bash gpu1_batch.sh preflight "$D"`。D は同一コード版の候補が1つなら省略できる。新規作成は初回だけ。

## 事前一括承認で実行する場合

節1の新規 D だけを使う。既存の測定中の D に適用しない。現在のGPU1測定が終了し、研究室から次の割当を得た後、tmux 内で実行する。既存の外部承認ツールは使わない。下記の変数は研究室の許可値を設定する。END は UTC オフセット付きの絶対時刻（書式 YYYY-MM-DDTHH:MM:SS+09:00）、CAP はこの D 全体の最大バイト数、FREE は維持する空きバイト数。新規 D と同じ SHA の候補が1件なら D の引数は省略できる。

```bash
LIMITS=(--deadline "${END:?}" --bytes "${CAP:?}" --reserve "${FREE:?}")
bash gpu1_batch.sh auto "${D:?}" "${LIMITS[@]}"
```

コード、実行先、期限、容量、全条件と初期状態・セル列のハッシュを確認し、許可するときだけ一度 yes と入力する。期限の180秒前には入力待ちを打ち切る。GPU1の識別・描画、pi-k8-hlpe914v の固定観測再監査、H10 400件、H12専用Autotuningと独立プロセス検証、H12 300件、Future 1500件の順。各Study前にSmokeを実行し、正常終了、証跡のハッシュ、全監査PASSとrestartを要求する。タスク失敗は監査失敗とは区別する。H12検証失敗時も停止する。自動スキップやH10再調整、レポート生成は許可範囲に含めない。以降の節2・3の個別承認手順は不要。

`unattended.json` が承認範囲、各 `*.authority.json` がそのSHAに結び付く承認根拠。各段階の `approval.json` と `study.json` にplan SHA、後者と `smoke-pass.json` にSmoke SHAを保存する。GPU競合や容量不足を監督し、残り180秒以下では新段階を開始しない。容量監視は定期検査なので書き込みの余裕を確保する。NFSの個人quotaは別途確認する。

以下は必要時だけ個別に実行する。再開時は同じ D と同一の LIMITS を指定する。STOP はセル境界等で有効になる。プロセスの終了を待ってから再開する。

```bash
bash gpu1_batch.sh status "$D"
bash gpu1_batch.sh stop "$D"
bash gpu1_batch.sh resume-auto "$D" "${LIMITS[@]}" </dev/null
```

期限の延長、容量や条件の変更は同じ承認で行えない。正常停止後の再開は台帳を検証し、確定セルを再利用する。Smoke出力後に異常終了して正常終了の証跡がない場合は停止する。承認ファイルを編集して続行しない。別SHAの正式測定の台帳は自動取り込みしない。

## 2. 個別承認方式のGPU1診断と旧証跡の再監査

GPU1の割当承認後、同じworktreeで順に実行する。各GPU診断は別の明示承認を要求し、監督下の子プロセスは最大120秒、ログ等の上限は各64MiB。識別と描画の両方が通るまで本測定の起動を拒否する。GPU0に対する描画、推論、プロセス操作は行わない。

```bash
bash gpu1_batch.sh identify &&
bash gpu1_batch.sh render &&
bash gpu1_batch.sh import-h10
```

1. identify は物理GPU1のUUID GPU-b0d51d59-4a63-409b-02d3-43791d745be3 と PCI 0000:a8:00.0 を固定照合する。CUDA_VISIBLE_DEVICES でUUIDを指定し、単一の論理CUDA 0を確認する。描画コンテキストやモデルを作成しない。EGL_NV_device_cuda の eglQueryDeviceAttribEXT(0x323A) が返す値は CUdevice ハンドルとして扱う。成功した0は有効。失敗した問い合わせは識別根拠にしない。CUDA Driver APIで可視ハンドル・UUID・PCIを検査し、EGL UUID・DRM PCIとも照合する。矛盾、候補なし、重複は停止する。
2. render は再列挙後、robosuiteのEGLコンテキストを2個作り、MuJoCoの32×32オフスクリーンバッファで赤と緑を読み戻す。両方の現在のDisplayと最初に戻した際のDisplayを照合する。正式測定のmainとshadowでも実際のDisplayを検証する。失敗時は表示された identify-* または render-* 内の process.log とデバイス別のJSONを確認する。成功した検査は同じDで再利用される。
3. import-h10 はCPU上で pi-k8-hlpe914v の旧 H10 plan SHA 66ca750cf3693fb511d32a582513d16f32a115bbf98832dcf56f0398908d6110 を起点に再監査する。元の承認、spec、資産、固定観測、初期キー、2回の推論の保存済み重みハッシュとActionを照合する。BF16重みの再ロードは行わない。旧データは参照元として保持し、移動しないこと。新しいDには互換性の監査記録を作成し、旧試行・承認は継承しない。取り込みに失敗しても自動的には再推論しない。原因を確認し、独立再検証が必要なときだけ新しいDで両EGL検証後に run --recheck-h10 を選ぶ。

## 3. 2,200件の実行と新しいplanの承認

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

- 取り込み成功時はH10固定観測試験を省略し、H10/K8の新plan承認とSmokeへ進む。再検証を明示した場合、H10 は GPU0 の fifo-smoke-0-0 の最初の warmup の観測、言語、初期乱数キーを再使用する。GPU1で既存固定Autotuningをstrict reuseし、独立2プロセスと保存済みnative Actionをビット比較する。比較はこの入力についてのみ成立する。compatibility/comparison.json を確認する。
- 固定ファイルが使えない場合は原因を調べる。再生成の別承認を取得した場合のみ新規 D を作り、`bash gpu1_batch.sh run "$D" --recheck-h10 --retune-h10` を実行する。h10-tuning 以下に独立生成し、固定後も同じ比較を要求する。再開時も同じ指定を使う。H12 は tuning 以下に別途生成し、probe で重み、BF16、noise、先頭8行RMSE、独立プロセス再現性を確認する。
- H10/K8 400件、H12/K8 300件、Oracle 300件、Gain Mismatch 1200件。各SmokeはStudyに登録しない。H12で停止した場合、同じ D と `--parts h10,future` で継続できる。FutureはH10の400件完了が前提。正式条件のIDとsampling groupにGPU情報は含めない。
- GPU0 の既存 OFT が runner.lock を保持している場合、time-alignment-future-RAPqPa1u/study の plan SHA ef2e05d3f18cdbf44381298c556e7e7567b2a5b643020042eeaa1e8799f7b03c、GPU0 UUID、対象モデル、承認記録を確認する。未知の稼働中planは拒否する。対象GPUの外部計算プロセスを検出したら停止する。モデル通信は継承した socketpair を使い、TCPポートを開かない。
- allocation.json は物理GPU、PCI、型式、Compute Capability、ドライバを記録する。profile の gpu0_uuid は参照元の情報。実際の起動先は allocation。UUIDでCUDAを隔離し、論理0のUUIDとPCI、JAX GPU数・番号・型式を検査する。CUDA Runtime が動的ロードされていない場合はバージョン欄をnullとする。ptxasとlibdeviceはSHA検証する。
- EGL はNV CUDA・デバイスUUID・DRMのsysfs PCIから得られる識別情報を照合する。robosuite 1.4.1 の import 時の番号検査とUUID指定を両立するため、CUDA制限を維持して import した後、描画開始前に EGL 番号を指定する。実際の main と shadow の current display を再照合する。識別できない場合は中止し、番号の推測で続行しない。configuration.json と handshake.json が証跡になる。
- CPUスレッドは主要なBLASとOpenMPを1に制限し、TMPDIRとCUDAキャッシュを出力先内で分離する。CPU・RAM・NFS帯域は共有。各試行の開始と終了時にOFTロックの状態を記録する。実RTTは並行負荷を含み得るため、単独測定との性能比較には留保が必要。

## 4. 進捗、停止、再開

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

## 5. 両測定の終了後にCPU集計

```bash
bash gpu1_batch.sh report
```

実行中のOFTや本ブランチのπ0.5がある間は統合再監査を拒否する。元の987c700版OFTを固定worktreeで再監査する。Stage 3に取り込まれた対照700件は重複計上しない。CSV、JSON、SVGを含むexport-*.tar.gzとSHAを出力する。未完了はprovisional。pairedの差はtargetからreferenceを引いたpp。集計はNFS負荷が大きい。ローカルで `scp H100のSSH別名:表示された絶対パス .` を実行し、sha256sumで照合する。
