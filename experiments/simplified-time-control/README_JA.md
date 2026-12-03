# OpenVLA-OFT用の50 ms閉ループ評価器

LIBERO-Spatialの標準20 Hzで、生成した8個のActionを順に適用する。各Actionは物理50 ms、MuJoCoの内部積分は2 ms×25回。仮想時計はActionが終了するたびに50 ms進む。Queueが空で推論結果が未Readyの間は、物理を止めて仮想時計をReadyへ進める。これにより先読みの観測位置を変えたとき、どの入力、どのActionから軌跡が分かれるかを調べられる。

## 検証結果

2026年12月3日に検証コード `c3752bde5af0f50f13883c3794d3db95f6064cea` を実行した。各試行はSpatial Trial 0、画像256×256、Mesa llvmpipe。実LIBEROの標準センサを独立の参照に使い、評価後に保存済みの終了状態を復元し、forwardと強制更新を行って比較した。評価本体でlive環境にこの参照操作を行うのは試験終了後のみ。

|タスク|固定Action再生|独立参照との境界照合|両カメラの最大画素差|EEF位置・quat・グリッパの最大絶対差|EEFの始点・終点距離|
|---|---:|---:|---:|---:|---:|
|0|8条件×16 Action|24|0|0|45.64 mm|
|6|8条件×16 Action|24|0|0|44.59 mm|

各タスクで、R=0でp0/10/25/50、p50でR=0/125/237/250 ms、p50/R=237で追加観測の有無を比較した。8条件は安定化後の初期状態と各Action終了時の全積分状態hashがタスク内で一致した。2タスクで256 Action・実測6,400内部積分。境界照合には各タスクの初期境界1回を含む。合格閾値は画像差0、proprio最大絶対差1e-7。測定値とソースSHAは [Task 0](evidence/task0.json) · [Task 6](evidence/task6.json)。

実LIBEROとテスト用のCPUポリシーをWebSocketで接続したTask 0の統合試験では、p50・R=237 msで評価要求28件、warmup 2件、220 Action、動画220フレームを確認した。P=11.000 s、露出待ち=1.236 s、仮想経過=12.236 s、全RTT加算型=17.636 s。CPU試験はOFTの重みをロードしていない。H100でのモデル推論、EGL描画との照合、タスク成功率の測定は実機レビュー後の段階。 [統合試験の時間監査](evidence/cpu_pipeline_audit.json) · [新規12テストの実行ログ](evidence/cpu_tests.txt)

固定版Stage Fの既存preflightも別worktreeで再実行し、Stage F 25、Stage E 24、閉ループ既存79、H100ヘルパー28の計156テストが通過した。新しい実験コードはこの独立ディレクトリにある。

## Stage Eとの対応

|処理|測定系Stage E|独立評価器|
|---|---|---|
|初期化|reset、同じTask/Trialの初期状態を復元、最初のdummy Actionで目標設定、残り9回はOSC目標を保持。native50で計500 ms|同じ手順。最後のnative観測で2回warmupし、評価用の初回観測を新たに取得。環境seed 0、モデルseed 7|
|取得|指定した外部stepの内部でカメラを有効にし、標本時刻に名目位相を付与|終了状態を独立の `MjData` にコピーして `mj_forward`。両カメラ、EEF位置・姿勢、グリッパを同じ状態から取得。物理時計の評価原点は安定化直後|
|周期・予算|仮想deadlineを2 ms格子に切り上げ、control予算ではStallも1 slotを消費|50 msのActionと任意時刻のReady。220個の**完了Policy Action**で終了、成功は各Action終了時に判定|
|先読み|Queue残数で発火、先に届いた結果を保留|完了数で発火。p0/p10/p25/p50はA8/A7/A6/A4終了直後。旧Chunkの全Actionを消費してから次Chunkを開始|
|Stall|freeze/advance、slot単位で仮想時間が進む|初回待ちを含む待機中の積分0回。結果がAction途中でReadyになってもそのActionは最後まで実行|
|推論|実モデル、サーバーで公式Action変換|同じBF16 checkpoint・公式変換・compile OFF。外部呼び出し境界を記録し、内部の学習済み制御は継承|
|機器・ログ|既存モデル/シミュレータvenv、GPUのUUID・PID確認|同じvenv、GPU0のみ。新しいrunとattemptに保存。NVML計測なし|

比較元はStage E `75b275b`、evaluator `d1a5db3`、feature `f273606`。初期化はStage Eの `physics_controller.py` 97–115行、要求とdispatchは134–226行、物理進行は234–259行を参照。新実装での対応箇所は以下。行番号は検証版 `c3752bd`。

- 初期安定化、終了状態のコピー、レンダリング、内部積分の実測。[physics.py](physics.py#L27)
- 完了数、Ready、FIFO、終了優先、時間の集計。[evaluate.py](evaluate.py#L38)
- モデルに渡す最終入力と出力の記録。[model_trace.py](model_trace.py#L16)
- 要求とモデル側記録の突合、warmup、動画。[run_episode.py](run_episode.py#L25)
- 実行後の独立監査と実LIBEROによる照合。[audit.py](audit.py#L44) · [verify_libero.py](verify_libero.py#L18)

## 時刻と実trace

|変数|生成と利用|保存先と列|
|---|---|---|
|物理時刻 P|実際の `sim.data.time − origin`。各Actionの前後を採取|action_trace.csv の physics_start_s / physics_end_s、各Actionの internal_ticks|
|仮想経過 S|初期値0、完了で+0.050、Queue枯渇でReadyまで進める|action_trace.csv の start_s / end_s、events.jsonl の virtual_s|
|capture・request|初回または規定のAction完了境界。人工センサ位相と遅延は0|inference_requests.csv の capture_physics_s / capture_virtual_s / request_virtual_s / sensor_available_s|
|実測RTT・仮想RTT R|実測はクライアントsubmit直前から有効な応答取得まで。zero=0、fixed=指定値、measured=各要求の実測値|同CSVの measured_rtt_s / virtual_rtt_s / ready_virtual_s / install_s / first_apply_s|
|Staleness|適用開始時のP・S・完了数から、そのActionの入力を取得したP・S・完了数を引く|action_trace.csv の physical_staleness_s / virtual_staleness_s / policy_step_staleness|
|エピソード時間|全発行RTT加算型=P+ΣR、並行進行の仮想経過=P+露出待ち。終端までに未使用だった要求にも全Rを計上|episodes.csv の task_time_sum_sec / elapsed_virtual_sec / exposed_wait_sec / hidden_rtt_before_terminal_sec / unrealized_rtt_after_terminal_sec|
|壁時計|warmup後の評価ループ。実際のモデル待ち、診断処理、各フレームの書き込みを含む|episodes.csv の host_wall_sec。サーバー側の推論区間は要求別JSONの server_inference_ms|

次の図はTask 0の実LIBERO・固定Action再生ログのB要求からB1適用まで。単位はms。R=237では初回待ちを含めたSも併記した。

```text
                   A開始       B要求/観測           A8終了      B開始
p10, R=0       S    0 ──────────350 (A7終了,B Ready)──400 ──────400
               P    0            350                 400       400
p50, R=0       S    0 ──200 (A4終了,B Ready)──────────400 ──────400
               P    0    200                         400       400
p50, R=237     S  237 ──437 (A4終了)─────────────────637 ─待37─674 (B Ready)
               P    0    200                         400       400
```

最後の行でB1開始は**A開始から437 ms後**。初回要求からは674 ms。図中のReadyは理論上の仮想イベントで、モデルの実処理はホスト上で逐次実行する。

## モデル入力から適用までを読む

1. 各episodeの `trace/inference_requests.csv` で `request_id` と `snapshot` を選ぶ。NPZは2枚の生画像と位置・姿勢・グリッパの独立コピー。モデルサーバーで受信した5入力のhashも照合する。
2. 同じ行の `model_trace` は `trace/` からの相対パス。サーバーのsession IDとwire request IDで一意になる。最初の2 wire要求はwarmup。以降のJSONと同名NPZに、実際の `predict_action` に渡した画像・トークン・attention mask（指定時）・正規化済みproprio、入力の型と形、生成Action、公式変換後Actionがある。BF16テンソルの配列は全ビットをuint16として保存する。PyTorch 2.2では `torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16)` で復元できる。
3. `trace/actions/` には未使用分を含む全Chunk、`trace/action_trace.csv` には実際に `env.step` に渡した7値とChunk内番号がある。監査はモデル側NPZのSHA256、サーバー出力、通信後のChunk、適用値を照合する。
4. `zero` でも毎回推論する。measured RTTには入力テンソルの診断コピー・CPU転送が含まれる。モデル側のNPZ保存は最初の結果応答後に行い、別の保存完了応答を待ってから次へ進む。この待ちはホスト時間に入る。
5. Smoke動画は各Actionの**終了直後**を20 fpsで保存する。動画の第1フレームは最初のAction終了で、動画フレーム番号（1始まり）をCSVの `completed` に結ぶとP/S両方の時刻が読める。物理停止中の追加フレームは0枚。

## 導入・Dry Run

既存のクローンから専用worktreeを追加する。以降の `BASE` は既存の2つのvenvと `h100-state` があるディレクトリ。

```bash
BASE="$HOME/vla-reproduction"
BR=experiments/simplified-time-control-20261203
git -C "$BASE/vla-reproduction" fetch origin "$BR"
git -C "$BASE/vla-reproduction" worktree add --detach "$BASE/simple-time-worktree" FETCH_HEAD
cd "$BASE/simple-time-worktree"
D="$PWD/experiments/simplified-time-control"
PY="$BASE/.venv-libero-h100/bin/python"
export PYTHONPATH="$PWD/openvla-oft:$PWD/LIBERO"
export LIBERO_CONFIG_PATH="$BASE/h100-state/libero-config"
OUT="$BASE/h100-runs/simple-smoke-$(date +%Y%m%d-%H%M%S)"
python3 "$D/launch.py" --base "$BASE" --output "$OUT"
(cd "$D" && "$PY" -m unittest -v test_scheduler test_model_trace test_operations)
```

Dry RunはGPU照会も出力先の作成も行わず、プランを標準出力に表示する。依存関係は既存の `deploy/h100/requirements/{model,simulator}.lock`。CPU試験にはPython 3.10、NumPy 1.26.4、MuJoCo 3.3.2、robosuite 1.4.1、PyTorch 2.2.0、websockets 15.0.1を使用した。動画試験には既存のffmpeg（libx264）が必要。

CPUで描画を含む試験を再現する例（Mesa EGLを利用できるマシン）。Cloudでは `llvmpipe` を確認した。LIBERO設定ファイルのassets・bddl_files・init_statesが対象リポジトリのデータを指す環境で実行する。

```bash
(
  export CUDA_VISIBLE_DEVICES='' MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl
  export PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless
  export LP_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  CHECK=$(mktemp -d)
  "$PY" "$D/verify_libero.py" --task 0 --output "$CHECK/task0" &&
  "$PY" "$D/verify_libero.py" --task 6 --output "$CHECK/task6" &&
  "$PY" "$D/verify_pipeline.py" --output "$CHECK/pipeline"
)
```

## H100での運用

実機実行はGPU0の利用許可とレビュー後。初回条件はRTT=0、Spatial Task 0・6、各1試行、p0/10/25/50の8エピソード。実行器は両タスクの固定Action観測照合を実機rendererでも行い、通過後にBF16モデルをロードする。実験用ポートは127.0.0.1の8765。チェックポイント・manifest・2つのvenvは従来のものを読む。ディスクはNFS上の余裕を先に確認する。画像、実テンソル、未使用Chunkも保存するため、Smokeの実容量を後続80試行の見積りに使う。

```bash
CUDA_VISIBLE_DEVICES=0 python3 "$D/launch.py" --base "$BASE" --output "$OUT" \
  --phase smoke --mode zero --gpu-authorized --execute
python3 "$D/summarize.py" "$OUT"
du -sh "$OUT"
```

開始前にGPU0のUUIDと、使用率0%・compute PIDなしが10秒連続することを検査する。起動中・試行中にも他のcompute PIDを検出すると、その起動器が開始したプロセスを停止する。手動停止は起動器にCtrl-C。完了マーカーはCSV・モデル記録・時間監査に通過した試行だけに付く。再開は同じworktree・引数・出力先で次を実行する。古いattemptはそのまま残り、新attemptでは完了済み結果を再監査して残りの試行を実行する。

```bash
CUDA_VISIBLE_DEVICES=0 python3 "$D/launch.py" --base "$BASE" --output "$OUT" \
  --phase smoke --mode zero --resume --gpu-authorized --execute
```

8試行を確認後、各10試行の80エピソードを別出力に実行する例。fixedの例は `--mode fixed --fixed-ms 237`、measuredは `--mode measured`。RTT条件ごとにSmokeとstudyの出力先を分ける。

```bash
STUDY="$BASE/h100-runs/simple-study-$(date +%Y%m%d-%H%M%S)"
CUDA_VISIBLE_DEVICES=0 python3 "$D/launch.py" --base "$BASE" --output "$STUDY" \
  --phase study --mode zero --smoke-run "$OUT" --gpu-authorized --execute
python3 "$D/summarize.py" "$STUDY"
```

結果回収は完了後にrun全体を対象にする。モデル入力と映像を含む原本はepisodeとmodelの相対配置を維持する。モデルのcheckpoint-viewには既存の重みファイルへのリンクがある。次の例ではこの再生成可能なビューを除外する。

```bash
(set -C; tar -czf - --exclude='*/checkpoint-view' -C "$(dirname "$OUT")" "$(basename "$OUT")" > "$OUT.results.tar.gz")
```

集計は完了マーカーをたどり、欠けた試行IDを明示する。SRはタスク等重み、成功時間は成功試行のみでタスク内平均した後にタスク等重みで集計する。成功タスク数を併記し、成功ゼロの条件では成功時間をnullにする。試験用ポリシーの結果は研究用のSR集計から除外する。
