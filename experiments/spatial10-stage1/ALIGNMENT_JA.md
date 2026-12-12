# K=8 時間整合実験

Stage 1はOFT単独のA1 H8/H12、21基本試行、4 capture比較を要求する。H12のprefix・第9 Action監査を含む。元の成功率に関係なく旧候補220件を固定版auditorで判定する。全件採用時のStage 1新規測定は480件。π0.5やFutureのGPU試験はStage 1の依存条件に含めない。Smokeの容量見積もりとsupervisorの旧表示は完全Smoke用の保守的な値。

専用worktreeの experiments/spatial10-stage1 で実行する。既存のOFT profileは861fc76版を使用する。

```bash
BASE="$HOME/vla-reproduction"
SIM="$BASE/.venv-libero-h100/bin/python"
WT=$(git rev-parse --show-toplevel)
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$WT/openvla-oft:$WT/LIBERO" LIBERO_CONFIG_PATH="$BASE/h100-state/libero-config"
D=$(mktemp -d "$BASE/h100-runs/time-alignment-XXXXXXXX")
"$SIM" alignment_design.py
"$SIM" -m unittest test_alignment_design
"$SIM" priority_plan.py refresh-oft "$BASE/h100-runs/priority-YJaBCiNJ/oft-smoke/approved-profile.json" "$D/profile.json" --alignment-stage1
```

割当とprofile SHAを承認した後のコマンド。利用時間、空き容量、marginは研究室の承認値を指定する。

```bash
"$SIM" smoke.py run "$D/profile.json" --only oft --approved-spec-sha256 "${PROFILE_SHA:?}" --out "$D/oft"
"$SIM" priority_plan.py alignment-review "$D/study" "$D/oft" --reviewer "$USER"
"$SIM" priority_plan.py plan "$D/study" --review-sha "${REVIEW_SHA:?}" --priority 1 --deadline "${DEADLINE:?}" --max-seconds "${SECONDS_APPROVED:?}" --margin "${MARGIN:?}" --bytes "${BYTES_APPROVED:?}" --reserve "${RESERVE:?}"
"$SIM" priority_plan.py approve "$D/study" --plan-sha "${PLAN_SHA:?}" --subject "$USER"
"$SIM" priority_runner.py "$D/study" --priority 1
```

進捗は priority_report.py "$D/study"。停止は touch "$D/study/STOP"。再開はSTOPを退避して同じrunnerを呼ぶ。H10/K8のSmokeは現行承認済みπ0.5 profileを新規ファイルへ複製し、models.pi05.alignment_k8=true、code_commitを新SHAに設定して新profile SHAをレビューする。smoke.py run --only pi05 で正式出力10行を記録しFIFOに先頭8行を供給する。official-syncのみ既存の公式診断。K変更はsampling groupとseedに反映される。

Stage 3用には同じ固定SHAから refresh-oft を --alignment-stage1 なしで実施し、完全Smokeを承認・実行する。別ディレクトリで次を実行してからStage 1と同じplan/approve/run手順を使う。

```bash
"$SIM" priority_plan.py alignment-review "$STAGE3/study" "$STAGE3/oft" --controls "$D/study" --reviewer "$USER"
```

同一SHA・同一条件のStage 1完了700件のreceiptを再検査する。旧採用証跡は全ファイルhashと条件、今回測定したセルは評価器を再監査する。Stage 3 planには対照700件とFuture 1500件を含む。別のSHAの既存部分Study ledgerからの移行は対象外。現行reportでは取り込んだ対照もlegacyと表示されるので、元のStage 1のledgerで旧測定／新規測定を区別する。

GainとOracleの対応境界の比較はCPUで実行する。

```bash
"$SIM" boundary_errors.py "$GAIN_EPISODE" "$PAIRED_ORACLE_EPISODE" "$NEW_OUTPUT_JSON"
```

生成ActionのRMSEは同一Task・Trial・発行対象時刻のOracleとの比較であり、軌跡の分岐も含む。対応する要求が終了により存在しない場合はnull。

π0.5 H12技術試験は同じ固定観測・重みを用いる。H12専用の承認済みstrict reuseファイルを事前に用意する。probeはこれを生成しない。spec JSONに profile（成功したπ0.5 profile）、wire（sent-00001.npz）、configuration（同じepisodeのconfiguration.json）、h12_autotune の絶対パスと各キーに _sha256 を付けたファイルSHAを指定する。gpu_uuid、seconds、reserve_bytes、budget_bytesも明記する。承認後の呼出しは次の通り。

```bash
"$SIM" pi_horizon_probe.py "$PROBE_SPEC" "$NEW_PROBE_OUT" --approved-sha "$APPROVED_PROBE_SHA"
```

H10/H12ごとに2プロセスで公式モデルをロードし、全パラメータのBF16・内容hash、生成形状、乱数split、同じkeyで再計算した初期ノイズhash、各horizonのbitwise再現性、先頭8行のRMSEを検査する。H12実機結果・新規K8 Smoke・π0.5のStage 2/4正式登録は未検証。H12試験の合格だけで本測定は承認されない。
