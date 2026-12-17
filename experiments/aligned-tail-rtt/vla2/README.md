# H100 閉ループ評価 v2

**入口は別系統**。リポジトリ直下から Bash と Python 3.10 以上で実行する。計画・プレビューは標準ライブラリだけで動く。実測にはこのコミット専用の clean な Git checkout、承認済み8群の資産台帳、固定 LIBERO、既設の3環境、H100 NVL の割当が要る。旧結果への書き込み、旧スキーマの再解釈、モデルの自動取得はしない。

- [操作早見表](QUICK_JA.md)
- [入力スキーマ](../examples/vla2/config.schema.json) / [Long](../examples/vla2/long.json) / [対応指定](../examples/vla2/cases.json) / [入力 RTT](../examples/vla2/sync.csv)
- [受入試験と制約](ACCEPTANCE_JA.md)
- 旧版は元の入口のまま。旧ファイルの変更は step2_report.py の successes=wins 追加のみ。

## 1. 準備と最初の確認

以下の3変数を同じシェルで設定。D は未使用の新しいパスにする。ここでの引用符付き変数に続くハイフンはパス名の一部。

~~~bash
V=./experiments/aligned-tail-rtt/vla.sh
D="$HOME/vla-reproduction/h100-runs/long-v2-01"
E=./experiments/aligned-tail-rtt/examples/vla2
~~~

~~~bash ci
"$V" list --all
"$V" list --policies
"$V" doctor --profile h100-dual
"$V" preview --model openvla_oft --rtt-ms 126.648
"$V" preview --model pi05 --rtt-ms 96.648 --overlap-pct 10,15,20,25,37.5,50
"$V" preview --model openvla_oft --rtt-file "$E/sync.csv"
"$V" preview --model openvla_oft --rtt-table paper --platform rtx4090
~~~

doctor は未準備なら exit 2。各 checks の fix を確認する。モデル用の承認済み台帳が重複する場合は doctor と plan の両方に --assets /絶対パス/assets.json を指定。既設固定資産がある新しい checkout には、管理者が確認した後、リポジトリ直下から python3 tools/h100/slim.py bind を1回だけ使う。旧設定へは戻らない。シミュレータは ~/vla-reproduction/.venv-libero-h100/bin/python。vla.sh は PYTHONPATH、LIBERO_CONFIG_PATH、オフライン設定、CPU スレッド数を設定する。

台帳のない PC での計画も可能だが H100 実行許可にはならない。実測用プランは必ず H100 で作り直す。全コマンドが --help、--json 対応。数値は単位なしの十進文字列を推奨。指定しない実測値は未確定のまま。推定容量は --bytes-per-trial を与えた時だけ試行数との積で示す（Smoke・セッションは別）。

## 2. Long を先に進める

~~~bash ci
"$V" plan --preset long-pilot --profile h100-dual --out "$D"
"$V" smoke --plan "$D" --load serial,dual --dry-run
"$V" run --plan "$D" --stage B --dry-run
"$V" status --plan "$D"
~~~

**ここからは実機用**。まだ測定しない場合は実行しない。以下の smoke/run に --dry-run を加えれば計画表示だけ。割当・対象 GPU の空き・クォータ・時刻・容量を確認し、対話承認は本人が行う。TTY のない環境からの本実行は禁止。承認期限は明示した ISO8601、または承認済み時間に合致するときだけ空欄で24時間後（JST）。次に今回の追加上限／D 総上限／予約空き（バイト3値）、最後に表示された確認語を入力。段階をまとめて無人起動しない。

~~~bash ci
"$V" smoke --plan "$D" --load serial,dual
"$V" audit --plan "$D" --smoke --load serial
"$V" audit --plan "$D" --smoke --load dual
"$V" run --plan "$D" --stage B
"$V" report --plan "$D"
"$V" run --plan "$D" --stage C --resume
"$V" run --plan "$D" --stage D --resume
"$V" audit --plan "$D"
"$V" report --plan "$D" --compare rtt_drop_fifo,tail_b --pair-by task,trial,seed --out "$D-report"
"$V" export --plan "$D" --out "$D-report.tar.gz"
~~~

|区分|中身|追加|累計|
|---|---|---:|---:|
|Smoke|各条件 Task 0/6・Trial 0、負荷別に独立|各28|本試行外|
|B|同期100本を全件監査・校正封印、その後 p50 × 2方式|300|300|
|C|p10 × 2方式、同一校正|200|500|
|D|p25 × 2方式、同一校正|200|700|

各方式は OFT/π0.5、各10タスク×5試行。実行対象を明示するため Long は --stage 必須。旧 Step 2 の Smoke 各24件は新しい Long の代用不可。実行前の審査は serial/dual の完全性、無効なし、同一資産・割当、並列実働区間の重なりを確認し、それぞれの R を表示する。負荷差と量子化境界（C/F変更）を人が確認する。紙面条件と同一ハードとは扱わない。

再開は同じ命令を繰り返すか --resume。完了済みかつ再監査済みの UID は飛ばす。新規開始時・途中停止後とも設定・実装・権限・固定資産・R の再確認を行う。D/STOP があれば停止する。明示的な停止は別のシェルで touch "$D/STOP"。停止後は残プロセス・容量・ログを確認し、本人が STOP を解除してから再承認。破損した確定記録は自動消去・再実行しない。証跡を保全し、新しい D を使う。

## 3. GPU・水準を切り替える

~~~bash ci
"$V" plan --preset custom --gpus both --suite libero_10 \
  --model openvla_oft --policy tail_b,rtt_drop_fifo \
  --overlap-pct 10,25,50 --tasks 0-9 --trials 0-4 --out "$D-oft-2gpu"
"$V" smoke --plan "$D-oft-2gpu" --load serial,dual --dry-run
"$V" run --plan "$D-oft-2gpu" --dry-run
"$V" smoke --plan "$D-oft-2gpu" --gpus 0 --load serial --dry-run
"$V" run --plan "$D-oft-2gpu" --gpus 0 --resume --dry-run
"$V" smoke --plan "$D-oft-2gpu" --gpus 1 --load serial --dry-run
"$V" run --plan "$D-oft-2gpu" --gpus 1 --resume --dry-run
"$V" plan --preset custom --profile h100-dual --suite libero_goal \
  --model openvla_oft,pi05 --policy tail_b,rtt_drop_fifo \
  --rtt-ms openvla_oft=126.648,pi05=96.648 --overlap-pct 10,25,50 \
  --tasks 0-9 --trials 0-4 --out "$D-manual"
"$V" plan --preset paper-grid --policy tail_b,rtt_drop_fifo --profile h100-dual --out "$D-grid"
~~~

|指定|プロセス配置|校正と再開|
|---|---|---|
|--gpus 0 または 1|選択した1台のみ、2モデルは順番に実行|各自の serial Smoke、single_gpu0 / single_gpu1|
|both・2モデル|0=OFT、1=π0.5。逆なら --gpu-map openvla_oft=1,pi05=0|dual_hetero|
|both・1モデル|同じモデルを両方にロードし、空いたワーカーが原子的に次の塊を取得|dual_homo|

物理0は PCI 0000:98:00.0、物理1は 0000:a8:00.0。各 CUDA プロセスから見えるのはそれぞれ論理0のみ。UUID は list と各レコードに保存。分配単位は --dispatch-unit task（条件×タスク）または condition。並列 Smoke で実際に重なるだけの仕事がなければ実行を拒否する。1タスクだけなら単独 GPU を使う。単独 GPU は --load serial。実行時に GPU を変更した場合、同じ D 内の別領域で新規 Smoke と再校正が必要で、切替前の完了数は合算しない。集計にも同じ --gpus／--gpu-map／--load を指定する。

paper-grid は Short=Goal・Spatial・Object、Long=LIBERO-10、タスク10×30試行、p10/25/50。非同期14,400と同期2,400で16,800。1方式なら非同期7,200。GR00T、Cosmos、4090/Thor/Orin 本体は実行対象外。4モデル3機種の43,200件とは別。--rtt-table paper は表の参照値を移植するだけで、実機名を変更しない。

## 4. Action 列を変える

~~~bash ci
"$V" preview --model openvla_oft --policy tail_b --overlap-pct 50 \
  --rtt-ms 126.648 --skip-offset=-1,0,1 --show-actions 20
"$V" recipe save swap-first --base tail_b --order 'swap(0,1)' --scope subsequent
"$V" recipe show swap-first
"$V" preview --model openvla_oft --policy swap-first --overlap-pct 50 --rtt-ms 126.648
"$V" recipe export swap-first --out "$D-swap.json"
"$V" recipe import swap-copy --source "$D-swap.json"
"$V" recipe list
"$V" plan --preset custom --profile h100-dual --suite libero_10 \
  --model openvla_oft,pi05 --tasks 0-9 --trials 0-4 --policy rtt_drop_fifo \
  --overlap-pct 10,25,50 --switch drain,arrival --round floor,half_up,ceil \
  --skip-offset=-1,0,1 --bounds clamp --rtt-source auto --out "$D-search"
"$V" plan --config "$E/cases.json" --out "$D-cases"
"$V" plan --preset paper-grid --profile h100-dual --policy tail_b,swap-first \
  --rtt-source auto --out "$D-swap"
~~~

OFT p50 は初回 0～7。次の開始は offset -1/0/+1 に対し 3/4/5。先頭2個の交換は 5,4,6,7。元の Action 値は変更しない。--request-ms 80,120 はプレビューで交互に仮置きする RTT であり、実測成功率ではない。

- p は 0 超～50%、--overlap-pct 10:50:5、または --lead-actions、--all-leads。同期専用の 0 は除算しない。同じ L で演算が一致する水準は requested_pct に併記し1回だけ実行。
- 要求 → 切替 → 開始位置 → 採用上限 → 並べ替えの順。T=L+trigger_offset。--switch drain または arrival。後者は到着後の境界で切替、--switch-delay-actions N で N 手だけ旧列を優先。
- --skip zero/lead/elapsed/rtt/fixed:N。rtt のときのみ --round floor/half_up/ceil。補正後の --bounds error または clamp。--indices '0,2,1,3:7' は元列を直接指定し終端を含まず、明示 skip とは排他。
- --take all または個数。--order は identity、swap(i,j)、move(i,j)、rotate(n)（正=左）、reverse、perm(2,0,1) を採用列内で適用。--scope first/subsequent/all。カンマ入り式はシェルで引用。可変長候補の一つでも無効なら開始前に拒否。--ops は順序付き take/order/scope オブジェクト配列。
- 設定は既定 < preset < --config < CLI。--cases は個別の対応指定、通常の列挙は直積。--order-mode shuffle --seed 7 で同期先行を保ったシャッフル。レシピ保存は ~/.config/vla2/recipes または VLA_RECIPE_DIR、同名上書き不可。保存後に名前を変更しても凍結済み計画は変わらない。

## 5. 校正、延長、監査

~~~bash ci
"$V" extend --from "$D" --out "$D-30" --trials 0-29 --calibration keep
"$V" report --plan "$D" --compare rtt_drop_fifo,tail_b --pair-by task,trial,seed
~~~

上の keep は校正完了後のみ。30試行に増やした4,200件のうち、完了済みなら700件を参照し3,500件を新規実行。親は削除・移動しない。--calibration recompute（既定）は別群とし旧結果を転用しない。追加水準は --overlap-pct で指定。旧結果を変更せず、新しい D について改めて Smoke を通す。

R は成功・失敗を問わず各同期エピソードの最大 RTT の算術平均。--rtt-ms は倍率適用前。--rtt-file は校正 JSON または episode_id,request_id,rtt_ns の CSV。複数群には suite,model 必須。ウォームアップは phase=warmup とし、欠損を0で埋めない。手入力・ファイル・表の競合と二重校正は拒否。実際の各要求の受信−送信は R と独立に測る。外部値の serial Smoke は同一デバイス配列での明示的な周期移植に限る。

C_target=R×1.5/L、L=ceil(Kp/100)。2ms刻み切上げ。--multiplier、--control-ms、--quantize exact、--physics-ms 50/control が選べる。exact の仮想時計は厳密有理数（整数または分数字列）。F が2msの整数倍でない時は --physics-round ceil を別途指定。同期は50ms。待機で物理ステップは増えない。P=N×F、V=N×C+全待機、W=実経過を区別する。

- Long・論文グリッドの標準は --wait-policy strict。初回以降の非同期待機が発生すれば**実験条件の不適合**として記録し停止。ログ破損とは別問題。探索時は既定 record、待機込みで集計する。両方を比較するなら別々の新規計画を作り、事後に都合のよい方だけ採用しない。
- Action 上限（Long 520、Goal 300、Spatial 220、Object 280）まで未達は有効な失敗。最終手で成功なら成功。RPC エラー、状態・seed・UID・時間収支・元 index・証跡不一致は別。再開では保存済みの正常な失敗を再抽選せず、未確定 UID だけを対象にする。
- 正式 sr は全予定 UID が有効な場合のタスク等重み、valid_sr は有効試行だけの暫定値。未確定の下限～上限は成功/予定～(成功+未確定)/予定。再試行前に失敗を観測した UID、成功へ変わった数、無効理由、全再試行を非成功とみなす保守値を併記。--require-complete は無効・未確定も拒否。95%区間はプールした有効試行の Wilson 区間。
- 成功時の P/V/W は各タスク内平均→タスク等重み。成功ゼロ・未完タスクを併記。G は終端までの受信済み生成数、終了後受信は別枠。G/V、G/W は秒換算で Q=G×C/V とは異なる。エネルギー未測定は null。--metrics timing,actions,energy 指定時だけ実 GPU 別 NVML 電力台形積分と累積 mJ 差を分けて出す。計測は安定化・warmup後の最初の観測直前～最終 Action 実行終了。drain は別。利用不可時に他の指標で代用しない。
- --trace summary は最小の再監査イベントと収支、events（既定）は Action 値も、full は NPZ パケット・元列・物理状態も保持。summary/events でも既存の検証用パケットを一時作成するため空き容量が必要。レポートは生パケット・モデルを含めない。
- 別名プリセット legacy-tail-ab、legacy-p50、legacy-step2a は条件比較用。既存結果は list --legacy PATH で識別。Step 2 のエクスポート済み表のみ再集計できる。旧生データの本監査には表示された旧入口を使用。

## 6. CPU 再検証

~~~bash
python3 -B experiments/aligned-tail-rtt/vla2/readme_ci.py
(cd experiments/aligned-tail-rtt && python3 -B -m unittest -v test_vla2 test_vla2_runtime test_vla2_campaign)
~~~

README の ci 指定ブロックはスクリプトが一時 HOME で直接トークン化し、実測命令に必ず --dry-run を追加。校正前 keep と未準備 doctor の明示的な拒否も確認する。本番測定に置き換える経路はない。
