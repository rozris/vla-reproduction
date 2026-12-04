# Short p50 の評価と Chunk 先頭 skip 比較

2026-12-04 の中間保存。基準は `ded5a498b6af7ed53a8fa80c3b50b0389564db74`。新しいランナーが参照する物理・初期安定化・モデル境界記録は `experiments/simplified-time-control/{physics,model_trace}.py` の固定版。suite ごとの通信・予算・manifest と aligned_tail の監査を本ディレクトリで追加した。

| suite | smoke（動画あり） | study | Action 上限 |
|---|---|---|---:|
| Object / Goal | 各 Task 0,6 × p0,p50 × 1 | 各10 Task × 10、p50 FIFO、動画なし | 280 / 300 |
| Spatial | Task 0,6 × FIFO,tail × 1、p50 | 同じ2 Task × 10、tail、動画あり | 220 |

いずれも BF16、仮想 RTT zero、Chunk 8、1 Action 50 ms、内部2 ms × 25。aligned_tail は最初の8 Actionを適用し、n=4で次Chunkを要求する。n=8からはinstall時に1..4を破棄し、同じ境界で次を要求して5..8を適用する。終了を優先する。要求頻度も変わるため、SR差を先頭破棄だけの効果と解釈できない。

## サーバーでの Dry Run

研究室サーバーに SSH 接続してから、新しい worktree を一度だけ作る。

```bash
BASE="$HOME/vla-reproduction"
OLD="$BASE/simple-time-ded5a498b6af"
BR=experiments/short-p50-alignment-20261204
WT="$BASE/short-p50-20261204"
git -C "$OLD" fetch origin "$BR"
git -C "$OLD" worktree add --detach "$WT" FETCH_HEAD
git -C "$WT" rev-parse HEAD
cd "$WT/experiments/short-p50-alignment"
for suite in libero_object libero_goal libero_spatial; do
  for phase in smoke study; do
    python3 launch.py --suite "$suite" --phase "$phase" --output "$BASE/h100-runs/short-20261204-$suite-$phase"
  done
done
```

Dry Run は実行計画を標準出力へ出す。Object/Goal の manifest 作成前は `manifest_sha256` が null。実行時には manifest の実ファイルと固定した SHA256 が必要。

## Checkpoint 容量の確認

```bash
MOD="$BASE/.venv-oft-h100/bin/python"
SIM="$BASE/.venv-libero-h100/bin/python"
export HF_HOME="$BASE/h100-state/huggingface"
quota -s
df -h "$BASE"
suite=libero_object
rev=4c89574e1c538b6c102f43f0526d60a9d3650148
# Goal の場合は suite=libero_goal、rev=c2d0f9fbbd82674683b397ff923168a12f6a307b
"$MOD" "$WT/tools/h100/prepare_checkpoint.py" --cache-dir "$HF_HOME/hub" \
  --model-id "moojink/openvla-7b-oft-finetuned-${suite/_/-}" --revision "$rev"
```

公開メタデータの選択対象は各20ファイル。Object は15,454,691,252 bytes、Goal は15,454,691,061 bytes。上のコマンドは計画表示。取得には quota と明示的予算の確認後に `--download --max-download-gib "$APPROVED_GIB" --manifest "$BASE/h100-state/${suite#libero_}-checkpoint-01.json"` を追加し、新規manifestのSHA256を別途記録する。Spatialは既存manifestを使う。

## 検証記録と再開地点

- 新規CPUテスト11件成功。Object/Goalのsuite別WebSocket、テスト用モデルのBF16入力保存、raw/canonicalと適用Actionの監査、誤予算・欠測・重複の検査を含む。実行方法は `PYTHONPATH="$WT/openvla-oft:$WT/LIBERO" "$SIM" -m unittest discover -v`。固定版単純化評価器の既存テスト12件も成功。
- 先行する実LIBERO・ソフトウェアEGL検証では、Object/Goal各 Task 0,6 の4組×8条件で、2画像・EEF位置/姿勢・gripper位置の参照との差の最大値は0。Spatial Task 0,6でテスト用ポリシーの両方式の先頭8 Actionと状態が一致。最終整形後の全組再検証は未完了。再開時は同時実行数を抑え、各試験に新規出力先を使う。
- 添付のSpatial追加wrapper（SHA256 `4ad580cc33548d1135bf99416083d8591636c29b2d1f5959a12831e95033a882`）は、固定版と模擬の過去run・manifestを使ったDry Runで、残り8 Task、80試行、動画なしを確認した。研究室の実ログ照合は未実施。元の固定worktree外に置くこと。
- 220フレームの既存CPU fixture動画でFFmpeg監査に成功し、219指定では不一致を検出した。H100でのOFT実推論・モデル取得・SR測定は未実施。
- 次回は最終コミットの実LIBERO逐次再検証、運用手順の完成（tmux、Smoke→Study、resume、監視、統合集計、回収）、実ログによる容量見積もりを行う。GPU使用許可とSmokeの人手確認は研究室側で実施する。
