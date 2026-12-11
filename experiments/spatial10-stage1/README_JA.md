# Stage 1 実モデルSmoke

Stage 0の固定SHA `b3ab47dc21fb40dcc72431f5e3b239a6163c0e57` の設計を使う。Study用のセル数は3400。Smoke専用起動器はStudyを投入しない。モデル・シミュレータ間の通信は同じホストの専用Unix socketと要求別NPZを使う。RTTにはこの保存・通信時間も含まれる。

## 1　CPUで準備する

```bash
set -eu
REPO="$HOME/vla-reproduction"
BASE="$HOME/vla-reproduction"
BR=experiments/spatial10-stage1-smoke-20261208
git -C "$REPO" fetch origin "refs/heads/$BR"
REV=$(git -C "$REPO" rev-parse FETCH_HEAD)
TREE="$HOME/spatial10-stage1-$REV"
git -C "$REPO" worktree add --detach "$TREE" "$REV"
cd "$TREE/experiments/spatial10-stage1"
SIM="$BASE/.venv-libero-h100/bin/python"
STATE=$(mktemp -d "$BASE/h100-state/stage1.XXXXXXXX")
export PYTHONPATH="$TREE/openvla-oft:$TREE/LIBERO"
export LIBERO_CONFIG_PATH="$BASE/h100-state/libero-config" PYTHONDONTWRITEBYTECODE=1
CUDA_VISIBLE_DEVICES='' "$SIM" -m unittest discover -v
"$SIM" make_profile.py "$BASE" "$STATE" "$STATE/profile.json"
"$SIM" batch.py plan --phase design --output "$STATE/design.json"
git -C "$REPO" worktree add --detach "$STATE/old-h12" 433270b7cd6d1f69588c878d9d845e0e5d523b1a
```

## 2　取得元・容量を確認して許可を得る

配布元のファイル一覧だけを取得した結果を sources-reviewed.json に保存した。重み・venvの取得実績はまだない。

|対象|取得元と版|重みの配布容量|
|---|---|---:|
|π0.5|gs://openpi-assets/checkpoints/pi05_libero/、16 objectのgenerationを記録。コードは Physical-Intelligence/openpi、215abfb217dbac7d5f1273282331b9b1866c0479|12,439,085,481 byte|
|Cosmos|nvidia/Cosmos-Policy-LIBERO-Predict2-2B、cb689ec0e3347c13667d70a78a3447388f5c3bb8。コードは NVlabs/cosmos-policy、18a2accadf4e7a3531e56754102af5a24d2316da|3,954,991,761 byte（stats・T5を含む）|
|GR00T|NVIDIA/Isaac-GR00T、ead52833afbbf4243f8cd5e7664f48a94de03b19。第一検証候補はTJ-chen/GR00T-N1.6-LIBERO-Spatial、94cd87ad49fad958ad86a1c6b164fc02be24f729。採用レビュー・実機検証待ち|6,574,395,788 byte|
|OFT|既存のBF16 Spatial checkpoint、既存OFT/sim venv、旧A1 corpus|既存資産を読む|

重み2種だけで16,394,077,242 byte。別途、各モデルのvenv、wheelhouse、コンパイルキャッシュ、trace、旧A1再生出力が必要。管理者から個人割当の残量・GPU0のUUID・時間枠を得る。代表走行の保存上限は下記で見積もる。future、各モデル、A1を別に積み上げ、共有FSのfreeを個人割当として転記しない。

```bash
df -h "$STATE"
if command -v quota >/dev/null; then quota -s || true; fi
"$SIM" estimate.py --cells 66 --factor 2 "$REPRESENTATIVE_EPISODE"
sha256sum sources-reviewed.json
```

取得許可を受けた後だけ、pi05またはcosmos_policyについて次を実行する。途中失敗時の出力は保存される。新しい空ディレクトリで再試行できる。GCSはgeneration指定、HFは不変revision指定。ファイル一覧、長さ、公開digestとローカルSHAを確認する。

```bash
MODEL=pi05
mkdir -p "$STATE/$MODEL"
"$SIM" acquired.py "$MODEL" sources-reviewed.json "$STATE/$MODEL/weights" "$STATE/$MODEL/checkpoint.json" \
  --approved-source-sha256 "$LAB_APPROVED_SOURCE_SHA256"
```

依存導入も個別の許可後に実行する。make_profile.pyが示す各upstreamパスに固定SHAの公式checkoutを用意する。π0.5/GR00Tは公式uv環境、Cosmosは公式Docker環境に依存する。研究室で承認済みのユーザー領域venv相当の環境を使用する。別案として、承認済みローカルwheelhouse（モデル依存・pipを含む）とハッシュ付きlockがある場合は以下で新規venvを作成できる。共通の動作確認済みH100 lockは未取得。

```bash
./env_setup.sh "$MODEL" "$MODEL_BASE_PYTHON" "$STATE/$MODEL/venv" "$WHEELHOUSE" "$HASHED_LOCK" "$LAB_APPROVED_LOCK_SHA256"
"$STATE/$MODEL/venv/bin/python" -m pip freeze --all > "$STATE/$MODEL/freeze.txt"
du -sb "$WHEELHOUSE" "$STATE/$MODEL/venv"
```

## 3　実モデルSmokeを起動する

編集対象は新規生成された profile.json。各モデルのsampling.jsonにはsampler、実精度、steps、RNG・warmup契約、normalization.jsonには実ファイルのSHA、画像変換、state表現、gripper変換を記載する。contracts の4ファイルのSHAを contract_sha256 に、実測または承認済み見積もりを venv_bytes・trace_budget_bytes に記入する。old_a1_planには旧A1実行に使った実plan、old_h12_treeにはクリーンな旧SHAのworktreeを指定する。offset、seed、Kをprofileで上書きする入口はない。

gpu0_uuid、reserve_bytes、approved_available_bytes、oft_trace_budget_bytes、timeout_s（モデル群またはOFT全体の秒数）、code_commit、approved_scopeを埋める。scopeには pi05 / gr00t_n16 / cosmos_policy / oft / all のいずれかを指定し、その条件・容量・取得元とprofileのSHA256を研究室で承認する。先にpi05のみを実行する例を示す。

```bash
cd "$TREE/experiments/spatial10-stage1"
"$SIM" smoke.py inspect "$STATE/profile.json" --only pi05
sha256sum "$STATE/profile.json"
OUT="$BASE/h100-runs/stage1-$REV-$(date +%Y%m%d-%H%M%S)"
"$SIM" smoke.py run "$STATE/profile.json" --only pi05 --out "$OUT" \
  --approved-spec-sha256 "$LAB_APPROVED_PROFILE_SHA256"
```

3モデルとOFTがすべて準備できたら、approved_scope=allの別profileの承認SHAで同じrunコマンドから `--only pi05` を外し、新しいOUTで実行する。GR00Tについては配布元、immutable revision、LIBERO_PANDA・N1.6のfine-tune出典、全ファイルhash、採用判断が必要。モデル設定の gr00t_provenance_review と gr00t_review_sha256 に独立した採用記録を指定する。採用記録の decision は `approved LIBERO_PANDA N1.6 fine-tune`、reviewer、source、revision、checkpoint_manifest_sha256 を必須とする。

|実行群|内容|
|---|---|
|新3モデル|各モデルでTask 0/6、Trial 0、p0/10/25/50の8件。2 warmup、 native50、予算220。別枠の固定観測では初回warmup入力を共有して公式policyの全native行と照合する。公式入力変換による同期診断は各2件。π0.5は公式H10/K5と研究H10/K10を分ける。物理環境の初期化と成功判定は全条件で既存LIBEROを使う|
|RNG・capture|Task 6/p50を連続実行、追加取得あり、意図した中断後のモデル再起動、別前置セル後の新attemptで照合。全requestのwire・実効入力・native・canonical、RNG前後、状態遷移・Action・終端を比較。interruptのinvalid.jsonは故障注入の証跡|
|OFT|既存20観測以上でH8/H12のA1を新規再生し、旧新版のgateとcase配列を照合。Task 0/1/6でH8 12件、H12 9件、Oracle・gain_mismatch 45件。動画エンコードOFF。Task 0/6でH8 FIFO50・H12 FIFO50・Oracle50のkeep/omitを比較。同期参照・H12第9 Action・S4の監査を実施|
|監督・出力|GPU0のUUID、起動前10秒idle、foreign compute PID、時間・容量を監視。同じプロセス群のchildのみ停止。localhost:8765はOFT用。新3モデルは専用socket。失敗はOUTに残し、自動再試行しない|

```bash
tail -f "$OUT/process.log"
tail -f "$OUT/pi05/progress.jsonl"
```

## 4　結果レビュー

各モデルの `*-review.json` とOFTの `oft-review.json` は技術レビュー用の証跡。固定観測、公式同期、RNG・capture、invalid理由、低SRを含めた全結果、容量実測を確認する。SRの低さを理由に取り直さない。Stage 1版 batch.py のreview recordsには旧契約に加え、4 subjectの smoke_reviews を含める。各値の形は `{"decision":"PASS","reviewer":"担当者","receipt":{"/絶対パス/pi05-review.json":"SHA256"}}`。独立実行した場合は各OUTのreceiptを指定する。

```bash
"$SIM" batch.py review --records "$TECH_RECORDS" --output "$STATE/technical-review.json"
"$SIM" batch.py plan --phase study --review "$STATE/technical-review.json" --output "$STATE/final-plan.json"
sha256sum "$STATE/final-plan.json"
```

採用済み旧セルの依存不足は最終plan生成で停止する。全Smokeの技術レビュー後、利用者が別途その最終plan SHAを承認する。将来のStudy用 register.py はStudy phaseのエピソード・契約・モデル受信証跡・乱数・全適用列・終端・保存監査を再読し、ロック下で追記する。今回対応する新規完了証跡は新3モデルのFIFO schema。OFTのStudy完了記録は対応する独立監査の統合まで受理しない。このディレクトリに本測定の起動コマンドはない。

### Stage 1のAction受信契約

全モデルで受信形状は H×7、全成分は有限値。各要求の受信JSON（例 `00001.json`）の `gripper` に全H行を対象とする `outside_unit_range`（厳密に−1未満または+1超の行数）、`minimum`、`maximum` を保存する。Warmupと本要求は同じ集計で、適用前に終端で余った行も含む。

- π0.5は公式policy出力の7列をそのまま使う。公式LIBERO clientはキューから取り出した行をenv.stepに渡す。Stage 1でも有限なgripperの大きさと符号を保存してFIFOに渡す。[LiberoOutputs](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/policies/libero_policy.py)・[公式適用箇所](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/main.py#L148-L153)
- Cosmos-Policyの固定版は潜在表現からActionを平均で抽出し、dataset statsで線形に逆正規化する。この演算は範囲を保証せず、公式LIBERO clientはその行を直接適用する。Stage 1では先頭の単一バッチ次元があれば外し、受信値をそのまま使う。実重みでの範囲外の頻度は未測定。[出力生成](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/cosmos_policy/experiments/robot/cosmos_utils.py#L1122-L1138)・[env.step](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/cosmos_policy/experiments/robot/libero/run_libero_eval.py#L598-L607)
- GR00Tは従来どおりXYZ、roll/pitch/yaw、gripperを連結し、gripperを `-sign(2*g-1)` で環境の指令へ変換する。変換後には既存共通プロトコルの範囲検査を適用する。
- 環境側ではPhysics.stepが受け取ったActionをenv.stepへ渡し、robosuite 1.4.1のPandaGripperが符号から内部制御値の増分を決めて内部値をclipする。モデル出力とこの内部制御値は別々の量である。[PandaGripper.format_action](https://github.com/ARISE-Initiative/robosuite/blob/v1.4.1/robosuite/models/grippers/panda_gripper.py#L43-L58)

### 既存のH100資産からCosmos専用プロファイルを作る

CPUで次を実行する。OLD_PROFILEにはGPU0の割当情報と3モデルの欄を含む手元のStage 1プロファイルを指定する。ここで生成するプロファイル・contracts・実行ログはすべて新しい場所に置く。

```bash
set -eu
BASE="$HOME/vla-reproduction"
STATE="$BASE/h100-state/stage1.Xz37Hn6R"
BR=experiments/spatial10-stage1-smoke-20261208
git -C "$BASE" fetch origin "refs/heads/$BR"
REV=$(git -C "$BASE" rev-parse FETCH_HEAD)
TREE="$HOME/spatial10-stage1-$REV"
git -C "$BASE" worktree add --detach "$TREE" "$REV"
cd "$TREE/experiments/spatial10-stage1"
SIM="$BASE/.venv-libero-h100/bin/python"
PLAN_DIR=$(mktemp -d "$BASE/h100-state/cosmos-plan.XXXXXXXX")
PLAN="$PLAN_DIR/profile.json"
"$SIM" cosmos_profile.py "$OLD_PROFILE" "$STATE" "$PLAN"
# 個人残容量、trace_budget_bytes、venv_bytes、reserve_bytes、timeout_s、GPU0 UUIDを実際の割当に合わせて確認
"$SIM" smoke.py inspect "$PLAN" --only cosmos_policy
sha256sum "$PLAN"
```

GPU0の利用許可と、このプロファイルSHAの承認後にだけ次を実行する。

```bash
OUT="$BASE/h100-runs/cosmos-stage1-$REV-$(date +%Y%m%d-%H%M%S)"
"$SIM" smoke.py run "$PLAN" --only cosmos_policy --approved-spec-sha256 "$LAB_APPROVED_PROFILE_SHA256" --out "$OUT"
```

起動時にLIBERO重みmanifest、ファイル一覧、VAEのmanifest・revision・実体を照合する。T5をOUT内のワーカー固有ディレクトリに複製し、公式キャッシュのlockをそこに作る。未登録の指示は推論前に停止する。正常終了時に元ファイルとコピーを再検査する。各要求の cosmos-NNNNN.json に記録する fixed_seed_digest は毎要求seed=7の設定識別子で、actual_before/actual_after はPython・NumPy・Torch CPU・可視GPU0それぞれの実状態SHA。公式同期の初回は比較用推論も含む区間。cuDNN設定は各要求の推論後に照合する。診断runの性能値は正式Smokeの測定値に転記しない。

π0.5用の既存profileを移行する場合は、新しいprofileのmodels.pi05.runtime_assetsに autotuning / ptxas / libdevice / tokenizer の4役を登録する。各葉を `{"path":"/absolute/file","bytes":実サイズ,"sha256":"承認済みSHA"}` とし、複数ファイルは名前でネストする。既存のsampling・normalization契約内のpath/sha256レコードも再帰照合する。runtime_envには実際の承認済みXLA_FLAGS等を記載する。新しいSHAの承認が必要。重み・既存venvを更新する必要はない。

GR00Tの候補照合・内部生成50／公式Policy出力16／実行16の契約・専用worktreeの実行手順は [GR00T_JA.md](GR00T_JA.md) を参照。

OFT単独の旧資産照合、66件と追加capture 6件の実行、CPU再監査には専用手順を使う。[OFT Stage 1 手順](OFT_STAGE1_JA.md)

OFT・π0.5の期限付き部分Studyは [週末測定手順](PRIORITY_STUDY_JA.md) を参照。
