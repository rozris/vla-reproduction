# Stage 1 GR00T N1.6（採用保留）

## 公開ファイルの確認結果

2026-12-09にHFのファイル目録と小さなconfig・processor・学習設定・statisticsを読み取った。固定revisionの全ファイル名、サイズ、Git blob ID、LFS SHA256、公開条件を gr00t-candidates.json に収録。下表はスナップショット全体のbyte数で、venv・HFキャッシュ・実行traceは別に必要。

|候補|revision|byte|確認結果|
|---|---|---:|---|
|TJ-chen/GR00T-N1.6-LIBERO-Spatial|94cd87ad49fad958ad86a1c6b164fc02be24f729|6,574,395,788|カードはNVIDIA N1.6-3Bからのfine-tune。学習設定はSpatial no-noops。Apache-2.0|
|RLinf/RLinf-Gr00t-N1.6-SFT-Spatial|e39614af19b50feebee0310a31665995ad68f4fd|9,813,945,201|Spatial no-noopsのSFT配布。カードのrecipe説明は限定的。Apache-2.0|
|0xAnkitSingh/GR00T-N1.6-LIBERO|d690a226ad06e81736786f56cf879d2ed1dd3f0f|9,813,920,596|N1.6-3Bから4 suiteのfine-tune。MIT|
|nvidia/GR00T-N1.6-3B|d0814e7ecb19202e7c8468b46098b0b7ef3a6d61|6,573,788,038|baseのprocessorにlibero_pandaが存在しない。ライセンス本文は配布元LICENSE|

fine-tune 3件はmodel_type=Gr00tN1d6、libero_panda ID=2、statisticsあり。両カメラ・stateはindex 0、action indicesは0..15。いずれもconfig.action_horizon=50。固定upstreamのheadはこの値で乱数テンソルを生成し、公式processorがdecode時に16行を選択する。仕様の生成H=16と一致しないため全候補BLOCKED。重みのロード結果・論文と同一の来歴は未確認。将来「公式50生成/16実行」を別条件にする判断には研究者の承認が必要。今回のゲートはH設定を書き換えない。[公式head](https://github.com/NVIDIA/Isaac-GR00T/blob/ead52833afbbf4243f8cd5e7664f48a94de03b19/gr00t/model/gr00t_n1d6/gr00t_n1d6.py#L310)・[公式processor](https://github.com/NVIDIA/Isaac-GR00T/blob/ead52833afbbf4243f8cd5e7664f48a94de03b19/gr00t/model/gr00t_n1d6/processing_gr00t_n1d6.py#L243)

公式実装はEagle-Block2A-2B-v2のprocessor/configを固定checkoutの gr00t/model/modules/nvidia/ 以下から読む。GR00T checkpointに入ったbackbone重みを使用する。外部Eagle HF APIへの匿名照会は401だった。別のEagle重みを採用していない。upstream内の実ファイル、uv.lockを追加資産としてhash化する。公式policyはeval・GPU BF16・inference_modeでtorch.randnを使う。公式の180度反転・axis-angle・7列順序・グリッパ符号は現行adapterと一致。g=0.5の符号値は0。[公式環境変換](https://github.com/NVIDIA/Isaac-GR00T/blob/ead52833afbbf4243f8cd5e7664f48a94de03b19/gr00t/eval/sim/LIBERO/libero_env.py)

## 研究室での段階的な準備

```bash
BASE="$HOME/vla-reproduction"; REPO="$BASE/vla-reproduction"
STATE="$BASE/h100-state/stage1.Xz37Hn6R"; G="$STATE/gr00t_n16"
SIM="$BASE/.venv-libero-h100/bin/python"
git -C "$REPO" fetch origin refs/heads/experiments/gr00t-n16-stage1-20261209
REV=$(git -C "$REPO" rev-parse FETCH_HEAD)
WT="$HOME/spatial10-gr00t-$REV"; git -C "$REPO" worktree add --detach "$WT" "$REV"
cd "$WT/experiments/spatial10-stage1"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$WT/openvla-oft:$WT/LIBERO"
CUDA_VISIBLE_DEVICES='' "$SIM" -m unittest discover -v
```

以下は適合するcheckpoint・取得元のレビュー後の手順。現候補に採用・GPU実行の承認は出ていない。公式lockはPython >=3.10,<3.13、torch 2.7.1 cu128、flash-attn 2.7.4.post1（x86_64配布wheelはcp310/cp312）。driver 560.35.03での実際のCUDA kernelサポートは未確認。新専用環境でのみ、必要なソース・wheel取得の許可後に進める。既存venvにuv syncを実行しない。

```bash
# G/upstream は固定SHA ead52833afbbf4243f8cd5e7664f48a94de03b19 の新規checkout（必要なsubmoduleを含む）
export UV_PROJECT_ENVIRONMENT="$G/venv" UV_CACHE_DIR="$G/uv-cache"
test ! -e "$G/venv" && uv sync --project "$G/upstream" --locked --dry-run --python python3.10
df -h "$G"; if command -v quota >/dev/null; then quota -s || true; fi
# wheel/cacheと個人容量の確認・依存導入許可後のみ、新規venvに実行
test ! -e "$G/venv" && uv sync --project "$G/upstream" --locked --python python3.10 --seed
"$G/venv/bin/python" -m pip freeze --all > "$G/freeze.txt"
CUDA_VISIBLE_DEVICES='' "$G/venv/bin/python" -c 'import torch, flash_attn, gr00t; print(torch.__version__, torch.version.cuda)'
```

取得リストは `{"gr00t_n16":{...}}` とし、採用対象の不変revision目録に finetune_provenance と source_review（reviewer、decision="approved for acquisition"）を添える。小設定でのH/embodiment検査の後にだけ重みを取得する。HF認証は正規クライアントの既存認証を利用する。HF cacheとweightsに最大2部の容量が必要。取得後、利用者がcheckpoint manifest SHAに結び付けた独立review.jsonを用意する。schemaはStage 1 READMEのGR00T採用記録に従う。

```bash
"$G/venv/bin/python" acquired.py gr00t_n16 "$SOURCE" "$G/weights" "$G/checkpoint.json" --approved-source-sha256 "$APPROVED_SOURCE"
D=$(mktemp -d "$STATE/gr00t-plan.XXXXXXXX"); PLAN="$D/profile.json"
"$SIM" gr00t_profile.py "$OLD_PROFILE" "$STATE" "$G/review.json" "$PLAN" --available "$PERSONAL_BYTES" --timeout "$SECONDS_LIMIT" --budget "$TRACE_BYTES"
CUDA_VISIBLE_DEVICES='' "$SIM" smoke.py inspect "$PLAN" --only gr00t_n16 --full
sha256sum "$PLAN"
# GPU0 UUID・個人残容量・時間・上記SHAを研究室が承認した後に限る
"$SIM" smoke.py run "$PLAN" --only gr00t_n16 --approved-spec-sha256 "$APPROVED" --out "$OUT"
CUDA_VISIBLE_DEVICES='' "$SIM" audit_gr00t.py "$OUT"
```

runでは既存のGPU0 supervisor配下でBF16 kernelと実ロードを検査し、指定π0.5保存観測の固定A/Bを別workerで実行する。各要求でprocessor後の実効tensorのshape・dtype・SHA、生成H、native出力、RNG連続性を検証。FIFO 8、公式同期2、追加capture・restart・alternate-prefix・new-attempt各1、中断注入1の台帳を分ける。Task失敗も有効な終端。Studyへの算入は0件、全subjectのレビューと別承認が必要。
