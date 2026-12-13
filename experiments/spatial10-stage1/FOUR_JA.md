# 4モデル Spatial10 統合評価

## 運用の境界

既存の実験を停止・変更せず、独立した worktree と four-* 出力を使用する。H100 の双方の旧測定が終了するまで、サーバーでは inventory だけを推奨する。GPU利用枠・時間・容量は別途研究室の許可を得る。自動取得や環境更新は行わない。実GPUでの統合動作、過去データの監査結果、所要時間は未確認。

## 実行手順

固定版の取得には納品時の SHA を PIN に入れる。tmux 内で実行する。

```bash
set -euo pipefail
BASE="$HOME/vla-reproduction"
REPO="$BASE/vla-reproduction"
git -C "$REPO" fetch origin experiments/four-model-unified-20261213
SHA=$(git -C "$REPO" rev-parse FETCH_HEAD)
test "$SHA" = "${PIN:?}"
WT="$BASE/four-$SHA"
git -C "$REPO" worktree add --detach "$WT" "$SHA"
cd "$WT/experiments/spatial10-stage1"
bash four.sh inventory
```

inventory は旧台帳の公開済み行、plan、プロファイルを読み取る。旧採用分や対照の二重計数に注意。正式件数は import 後に確認する。以降は両測定終了後のCPU監査枠で実行する。

```bash
D=$(bash four.sh new | tail -1)
echo "$D"
bash four.sh preflight "$D"
bash four.sh import "$D"
```

D を控える。simulator は $BASE/.venv-libero-h100/bin/python を使う。OFT は旧reviewの approved-profile.json、π0.5 は pi-k8-9lgdnj8_ の各profile、Cosmos は cosmos-stage1-fed60201f1b1-20261209-220013 の approved-profile.json を参照する。GR00T は h100-state/stage1.Xz37Hn6R/gr00t-plan.*/profile.json が1件のとき自動選択する。複数ある場合は preflight と plan の両方に --groot-profile "$PLAN" を付ける。独立来歴審査を済ませたファイルがなければ [GR00T_JA.md](GR00T_JA.md) を参照する。準備未完了のモデルは --models から外す。import は OFT・π0.5 のうち選択したものだけを対象にする。新規モデルだけの場合は不要。

研究室から承認された絶対時刻・総容量・空き容量を指定する。bytes は監査用ローカルcloneと再利用台帳を含む D 全体の上限。容量は定期監視のためNFS quotaと書込余裕を別途確保する。日時は ISO 8601 で +09:00 等を含める。

```bash
read -rp '終了時刻 YYYY-MM-DDTHH:MM:SS+09:00 > ' END
read -rp 'D 最大 bytes > ' CAP
read -rp '残す空き bytes > ' FREE
LIMIT=(--deadline "$END" --bytes "$CAP" --reserve "$FREE")
bash four.sh plan "$D" --gpus 0,1 --quarantine "${LIMIT[@]}"
bash four.sh auto "$D"
```

plan は固定ファイル。GPU UUID とPCIは照合する。auto の最初に全条件、件数上限、技術検証、承認範囲とplan SHAを確認し、許可する場合だけ yes と答える。承認待ちは終了180秒前に打ち切る。以後標準入力は不要。上記の既定順は GPU0 が OFT → GR00T、GPU1 がπ0.5 → Cosmos。順序を変えるには plan 行を以下から1つ選んで置き換える。各例には新しい D を使う。

```bash
# GPU0 OFT→Cosmos、GPU1 π0.5→GR00T
bash four.sh plan "$D" --models openvla_oft,pi05,cosmos_policy,gr00t_n16 --gpus 0,1 "${LIMIT[@]}"
# 1GPU、全モデル順次
bash four.sh plan "$D" --gpus 1 "${LIMIT[@]}"
# Cosmosだけで先行Smoke。preflight にも --models cosmos_policy を付ける
bash four.sh plan "$D" --models cosmos_policy --gpus 1 --smoke-only "${LIMIT[@]}"
# GR00Tの特定条件と不足している対照だけ
bash four.sh plan "$D" --models gr00t_n16 --gpus 1 --parts gain-h16-p50-d25 "${LIMIT[@]}"
```

--parts は all、sync、fifo、align、oracle、gain または下記の詳細名をカンマ区切りで指定する。sync は p0、fifo は p>0。--smoke-only は Study を許可しない。技術検証が必要なら同一plan内のSmokeを推奨する。別planのSmokeを自動採用しない。前モデルを終了しGPU上のPIDと開始時VRAM水準への復帰（32 MiBの余裕）を確認する。OFTだけ localhost:8765、他は socketpair。モデルは重複指定できない。

```bash
bash four.sh status "$D"
bash four.sh stop "$D"
# 旧プロセスの終了確認後、同じ承認期限内
bash four.sh resume "$D" </dev/null
# 以下はGPU測定終了後のCPU監査枠で個別に実行
bash four.sh audit "$D"
bash four.sh report "$D"
bash four.sh export "$D"
```

stop はセル境界で作用する。モデル起動や一部診断中はその終了を待つ。期限直前は所有プロセス群だけを終了し、未公開attemptは残す。上限変更や別の承認への自動延長はしない。--quarantine は識別可能なモデル起動EOF・再起動比較の失敗を隔離し、残りのモデルへ進める。π0.5のH12技術承認がまだない場合も --quarantine に限りH12を事前に除外し、対象範囲と理由を承認画面に示す。既存証跡の不一致や混同の恐れがある技術検証失敗、権限・資産・GPU・容量・監査異常は全停止。隔離ありの終了は非ゼロ。再開時は隔離条件も再試行する。status の無効数は異常worker記録数。並行フラグは各GPUの利用ロックを示し、瞬間の演算有無とは異なる。推定は既知の条件別実測時間から計算し、データ不足分は別件数で表示する。

report と export はそれぞれ audit を含むため、まとめて回収する場合は export だけでよい。表示されたパスとSHAを使い、手元で以下を実行する。圧縮対象は集計・plan・承認・出典情報。原本NPZや重みはサーバーに残す。

```bash
scp "$HOST:$ARCHIVE" .
sha256sum "$(basename "$ARCHIVE")"
```

## 固定版と役割

|固定版|統合先と採用条件|
|---|---|
|987c700c8ccfd905bb67a2ce80154221460560c2|OFT は pi_import_oft から旧版の priority_plan、priority_runner、旧Smoke・旧世代別監査器を実行。Stage 3の取り込み済み対照はStage 1の元plan、receipt、パス、metricsを照合|
|de7c3166eb1a69226ccfa2b2321114dd5c37ecac|π0.5 は unified_replay から旧版 pi_batch.restore(deep=True) でモデル入力、境界、依存、承認、証跡を再監査。EGLの同一GPU alias対応を継承|
|a0387f1cd660dff8851db3e9a9e01cd289d922fe|実装ベース。期限付き事前同意と不変ファイル発行を再利用。旧 import_h10 のEGL限定変更許可は拡大しない|
|f67a54b416a684477db6892253e2a171a2cf3397|GR00Tの来歴、内部生成50行、公式Processor出力16行、固定A/Bを継承。固定入力の資産レコードから path を読むよう修正|
|fed60201f1b1c8341617577024fe8fa1755f00c8|Cosmos の固定VAE、登録時限定resolver、T5コピー、実RNGと固定seedの分離を継承|

unified_design は公式registryと CLOCK、stage_rows、sampling を使う。unified_engine は既存 runtime・episode・fifo・pi_alignment・future-state-lookahead・verify を共有する。OFTの数値経路は priority_runner.oft_server と oft_child を継承する。共通runner unified.py がGPUごとの排他、承認、監督、台帳を管理する。各段階の authority.json は親plan、job、承認、Study時のSmoke証明を参照する。元の正式接続用 worktree は変更しない。旧監査器は D 内の独立した固定版cloneを使用する。監査中は元Gitの履歴を保持する。

## モデル契約

|モデル・公式経路|画像・言語・状態|H / K・変換|環境・sampling・固定資産|
|---|---|---|---|
|OpenVLA-OFT、moojink/openvla-7b-oft-finetuned-libero-spatial 6d0231af0e48c5985f1ff86908f4674b84bc049b|旧A1のカメラ2視点・指示・proprio。実入力とheadを旧契約で照合|8/8、拡張12/8。unnorm_keyと統計、gripperは −sign(2g−1)|.venv-oft-h100、Torch 2.2.0+cu121、BF16、非量子化、compile off、seed 7、回帰head。旧manifestとfreeze|
|π0.5、openpi 215abfb217dbac7d5f1273282331b9b1866c0479、gs://openpi-assets/checkpoints/pi05_libero|上下左右反転2視点を224へ、prompt、位置・軸角・指|10/8、12/8。公式同期診断は5行。公式逆正規化後の有限な7列を維持|Python 3.11、JAX、BF16、10 steps、group上位32bit。tokenizer・ptxas・libdevice・Autotuning strict reuse、永続cache無効。既存H12証跡が必要|
|GR00T N1.6、Isaac-GR00T ead52833afbbf4243f8cd5e7664f48a94de03b19、TJ-chen/GR00T-N1.6-LIBERO-Spatial 94cd87ad49fad958ad86a1c6b164fc02be24f729|反転2視点、annotation、分割state|内部50→LIBERO_PANDA 16/8、公式例8、旧診断16。正規化prefix、逆変換、−sign(2g−1)|公式lockのTorch 2.7.1 cu128、BF16、4 steps、group上位64bit。Eagle・statistics・processor・独立審査。第三者fine-tuneで論文同一性未確認|
|Cosmos Policy、18a2accadf4e7a3531e56754102af5a24d2316da、nvidia/Cosmos-Policy-LIBERO-Predict2-2B cb689ec0e3347c13667d70a78a3447388f5c3bb8|上下反転2視点、言語、指・位置・quat、公式JPEG|16/8、旧診断16。公式statsで逆正規化後の7列を維持|専用Torch環境、BF16、5 steps、固定7。VAE f50c09f5d8ab133a90cac3f4886a6471e9ba3f18、T5、cuDNN deterministic|

各Python・CUDA・JAXの実機版はprofile、freeze、handshake等の記録を参照し、未測定値を埋めない。GR00Tの旧sampling.json内のK16は元のネイティブ契約として固定し、統合条件とgroupには実行K8を記録する。既存H10互換性証跡 pi-k8-hlpe914v、旧Cosmos 8件、その他のSmokeはStudy対象外。GR00Tの資産審査またはGPU適合性が未確定なら実行を見送る。各モデルの外部依存は env_setup.sh、make_profile.py、cosmos_profile.py、gr00t_profile.py で分離した既存環境を前提とする。

## 正式条件と集計

全てSpatial10×10、seed 7、env_seed 0、安定化10、warmup 2、予算220、仮想RTT・センサー・通信追加遅延0、stall freeze、50 ms = 25×2 ms、動画なし。名称は方式-h生成長-p公称率-dゲイン誤差。条件ごとに100件。

|条件|OFT|π0.5|GR00T|Cosmos|
|---|---:|---:|---:|---:|
|native sync p0 と fifo p10,25,50|400|400|400|400|
|追加H12 sync p0 と fifo p50|200|200|0|0|
|align p50、初回0..7、以降4..11|100 (H12)|100 (H12)|100 (H16)|100 (H16)|
|native oracle p10,25,50|300|300|300|300|
|native gain p10,25,50 × d−25,−10,10,25|1200|1200|1200|1200|
|合計|2200|2200|2000|2000|

Lは0,1,2,4。実効率は0,12.5,25,50%。ALIGNの対照は同じHのFIFO p50。Oracleは同期と同率FIFO、gainは加えて同率Oracleが必要。shadowのみ並進を変更する。モデル入力・全生成行は model/、適用行は events.jsonl に保存する。Futureのindexは1始まりで元の行番号に一致する。H16の通常・ALIGNはgenerated_indexが0始まり。既存コードの条件IDは割当やSHAから独立。

報告された完了分はOFT 700、π0.5 400。監査前の確定採用数は不明。両方の全件採用なら残り7300件から追加の採用分を控除し、旧2モデル全完了・全採用時は4000件。採用判定で不一致があれば停止して原因を調査する。別の統合runの自動連結や新規H12 Autotuning生成はこの入口には含めない。

CSV/JSONと12図を出力する。* は暫定値。成功率は観測済みのタスク等重みとpooled、Wilson 95%区間はpooled。成功時のみの物理時間、全試行物理時間、RTT、実測wallを分ける。pairedは同一モデル・H・初期状態・samplingの組に限定。gainは設定値と境界で実測したEEF等の誤差を区別する。Oracleは理想的な未来観測であり学習済み予測器の性能を示さない。ロックの並行記録はCPU/RAM/NFS負荷の直接実測ではない。
