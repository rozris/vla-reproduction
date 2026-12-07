# Oracle の RNG 不一致を保存Actionで調べる

旧版が使用する websockets 15.0.1 の同期クライアントは、既定20秒間隔のkeepaliveスレッドから `ping(ack_on_close=True)` を呼ぶ。データを省略すると、ライブラリがプロセス共通のPython RNGから `random.getrandbits(32)` を1回取得する。推論要求を送っていない最中にも起きる。予測環境と主環境が異なる壁時計時刻に同じActionを実行するため、その間のPingはOracleの比較に現れ得る。WebSocketフレームのマスクは別途OSの乱数を使う。

修正版はこの実験のクライアントでPingペイロードをOSの乱数から作る。keepalive・タイムアウト・推論要求・Actionには従来の処理を使う。主環境のRNGへの書き戻しは追加していない。Oracleは状態、観測、success、Python・NumPy両RNGと旧形式の合成ハッシュの一致を要求する。

## 研究室で保存ログを照合する

GPU0のEGL利用許可を確認してから、サーバーのBashで実行する。作業ツリー・診断出力とも新規に作成する。配布SHAは今回のコミットの40桁を入力する。

```bash
set -e
BASE="$HOME/vla-reproduction"
OLD="$BASE/vla-reproduction"
read -rp '配布コミットの40桁SHA: ' REV
[[ $REV =~ ^[[:xdigit:]]{40}$ ]]
git -C "$OLD" fetch origin experiments/future-state-lookahead-20261207
git -C "$OLD" merge-base --is-ancestor "$REV" FETCH_HEAD
WT="$BASE/future-rng-${REV:0:12}"
git -C "$OLD" worktree add --detach "$WT" "$REV"
source "$WT/experiments/future-state-lookahead/lab_env.sh"
export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONHASHSEED=7
FAIL="$RUNS/future-v2-smoke-oracle-p50-d0/attempt-e2eefa98a9444b2690750a547188ae21/task6-trial0"
OUT=$(mktemp -d "$RUNS/oracle-rng-${REV:0:12}-XXXXXXXX")
"$SIM" "$EXP/replay_rng.py" "$FAIL" "$OUT/clean" --stop 96
cat "$OUT/clean/replay_report.json"
"$SIM" "$EXP/replay_rng.py" "$FAIL" "$OUT/ping" --stop 96 --inject-legacy-ping
cat "$OUT/ping/replay_report.json"
```

両コマンドは同じ初期化・安定化、EGLでの2カメラ取得、ffmpeg動画、旧runの予算・先読み境界、保存済みcanonical Chunkを使う。モデル・外部モデルサーバーは不要。旧runの初期状態、各要求の入力、適用Action、全境界のtelemetry・success、出力NPZの配列を照合する。初期warmup推論は省略する。再生ではモデル通信の実時間や旧バックグラウンドスレッドの発火時刻は再現しない。

- `clean` の `single_ping_match` は、再生時のNumPy状態を固定し、Pythonの32ビット抽出を1回進めると旧shadow・main両方のSHA256全文が一致するかを示す。以前のPingに備えて再生状態から最大2048回分を探索する。見つからなければ原因の特定は保留する。
- 一致時はAction 96終了状態から独立したshadowを2回初期化し、それぞれの候補RNGで、残っている同一canonical Actionを再生する。`future_steps` と `future_exact` を一緒に確認する。判定は手元に残ったActionの範囲に限る。長期のタスク成功率は測定しない。
- `ping` は95番目の動画取得後、ローカル接続で旧実装のPingを1回だけ送る対照試験。96でPython RNGのみが不一致となり、合成ハッシュの全文と保存軌跡まで一致した場合だけ `reproduced: true` を出す。途中のOracle停止をそのまま記録するため、この場合の `invalid.json` は意図した故障注入の記録。例外で停止するため96番目の動画フレームは旧runと同様に書かれない。
- 旧ログはハッシュのみのため、元プロセスのスレッドスタックやPingが発生した正確な命令は復元できない。

## 修正版の新規Smoke

同じシェルで、まずDry Runを実行する。旧runの再開や混在を避けるため、新規の親ディレクトリを使用する。

```bash
RUNS="$OUT/new-runs"
future_run smoke oracle 50 0
# GPU0測定許可後
future_run smoke oracle 50 0 --execute --gpu-authorized
```

`events.jsonl` の `live_forecast_match` に `expected`・`actual`・`matches` を項目別に保存する。`rng_probe` の `world,n,operation,before,after` はnative step、観測、telemetry、状態保存、動画、モデル呼出しの各区間を示す。バックグラウンド処理との時間的重なりだけでは呼出元を断定できない。`rng-states/` にはPythonの完全状態をJSON、NumPyのMT状態・位置・GaussianキャッシュをNPZに重複排除して保存する。モデル接続・warmupは `model_setup_rng.jsonl` に記録する。同期監査の追加コストを含む区間の壁時計時間を旧版と直接比較しない。

```bash
"$SIM" - "$OUT/clean/events.jsonl" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    e = json.loads(line)
    if e["kind"] == "rng_probe" and e["before"] != e["after"]:
        print(e["n"], e["world"], e["operation"], [k for k in e["before"] if e["before"][k] != e["after"][k]])
PY
```

## CPUで得た照合値

Task 6・Trial 0、実LIBERO・CPU EGL・動画あり、試験ポリシーの保存ChunkでAction 8の直前に旧Pingを投入した。合成ハッシュは `c01ffafaea55cc58d2de82b7ad7c576fd633ff479a1f479afad5d8d3b3631392` から `9e06b06d6be8f2900ab483d73a1309657a05946f269439637e99a16929de0adc` に変わった。2種類の再生コマンドで全文一致とPython RNGだけの不一致を確認。比較可能だった次の1 Actionは物理制御状態・観測・successが一致した。H100の96番目に対する照合は研究室の旧ログで実行する必要がある。
