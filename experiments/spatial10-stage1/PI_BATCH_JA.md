# π0.5 K8 一括測定とOFTの統合

基準は 987c700c8ccfd905bb67a2ce80154221460560c2。OFTの実行中worktreeはそのまま残す。旧H10/K10は固定観測と環境設定の取得にだけ使用する。実測条件は alignment_design.py の44条件各100試行。Stage 2は400+300、Stage 4は1500。合否は独立監査で判断し、タスク失敗を含める。

## 1. 研究室サーバーで最初に実行するCPU作業

tmux内で実施する。下の取得ではブランチのSHAを一度解決して固定する。納品時のSHAを環境変数 PIN に設定すれば別版を拒否する。研究室で別のOFT測定が動いている間は大容量の再監査やGPU起動を待つ。

```bash
set -euo pipefail
BASE="$HOME/vla-reproduction"
REPO="$BASE/vla-reproduction"
BR=experiments/pi05-batch-20261212
git -C "$REPO" fetch origin "$BR"
SHA=$(git -C "$REPO" rev-parse FETCH_HEAD)
test "$SHA" = "${PIN:-$SHA}"
git -C "$REPO" merge-base --is-ancestor 987c700c8ccfd905bb67a2ce80154221460560c2 "$SHA"
WT="$BASE/pi-k8-$SHA"
if [ ! -e "$WT" ]; then git -C "$REPO" worktree add --detach "$WT" "$SHA"; fi
test "$(git -C "$WT" rev-parse HEAD)" = "$SHA"
cd "$WT/experiments/spatial10-stage1"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$WT/openvla-oft:$WT/LIBERO"
export LIBERO_CONFIG_PATH="$BASE/h100-state/libero-config" HF_HOME="$BASE/h100-state/huggingface"
SIM="$BASE/.venv-libero-h100/bin/python"
"$SIM" alignment_design.py
"$SIM" -m unittest -q test_alignment_design test_pi_batch
D=$("$SIM" pi_batch.py new)
printf 'SHA=%s\nD=%s\n' "$SHA" "$D"
declare -p BASE WT SIM SHA D > "$D/session.bash"
"$SIM" pi_batch.py preflight "$D"
```

新規作成した D を控える。既存の priority-YJaBCiNJ/pi-smoke/approved-profile.json と pi05/fifo-smoke-0-0 を使用する。既存のprofileとcheckpoint、uv.lock、freeze、正規化、tokenizer、CUDA_ROOT、ptxas、libdevice、H10固定Autotuningを照合する。ffmpegはPATH、simple-time-tools、imageio_ffmpegの順に探索する。最後の場合はD/binにリンクする。markerのある旧Future動画を発見した場合は代表1件をデコードしてAction数と照合する。採用済み動画は統合時に各旧版で監査する。外部ツール不足は環境の問題として停止する。ffprobeは不要。

## 2. GPU0利用許可後の一括実行

GPU0のUUIDは GPU-42b71344-e33b-7098-6a17-316832e40bd3。研究室の許可時間とNFS割当を確認する。dfの空きはユーザーquotaを保証しない。容量上限は前回分も含むD全体のバイト数。停止余裕を引いた秒数を指定する。GPU1へ切り替えない。

```bash
read -rp '承認時間内の残り秒数 ' SEC
read -rp 'D 全体の上限 bytes ' CAP
read -rp '維持する空き bytes ' FREE
"$SIM" pi_batch.py run "$D" --seconds "$SEC" --bytes "$CAP" --reserve "$FREE" --report
```

実行枠、各plan、各Smoke完了後のStudy承認、H12のtuningとprobeに対して表示された対象を確認し、許可時のみ yes を入力する。承認待ちも時間に含む。未生成planの自動承認は禁止。SSHを離れる前に次の承認待ちがいつ発生するか確認する。単独実行は同じコマンドに --parts h10、--parts h12、--parts future のいずれかを追加する。--report は最後にCPU再監査と集計を行う。GPU枠終了後のCPU処理が許可されていない場合は外す。

- h10 は14件の診断と意図した中断を実施。official-sync診断のみ公式K5。正式Studyは全10行を保存し先頭8行を実行する。
- h12 は別ファイル tuning/h12.pbtxt を生成し固定する。probeでは各Hを2プロセスで比較。通常推論のnoiseハッシュは再計算値。H12は明示noise再推論と比較する。H10との先頭8行RMSEは観測量。重み、BF16、乱数消費、形状、再現性の違反では停止する。6件のSmokeと再起動を通してから300件へ進む。ALIGN12の第9 Actionは生成元の0始まりindex 4。
- future はh10の400件を対照として要求する。H12は不要。14件のSmokeと再起動後、Oracle対照を先に実行する。Gainはshadowの並進だけを変更する。各Oracleを同じSYNCと比較する。
- 失敗時はprocess.log、tuning/process.log、probe/process.log、各partのprogress.jsonlとモデルログを確認する。H12技術試験が失敗した場合はH12を未完了のまま保ち、--parts h10,future で続行できる。中断した未公開の技術試験は再実行時にincomplete-*へ保存する。HやKの代替は行わない。

## 3. 進捗・停止・再開

別のシェルでは最初にDを復元する。候補が複数なら表示した一覧から今回の session.bash のみを選択する。

```bash
mapfile -t S < <(find "$HOME/vla-reproduction/h100-runs" -path '*/pi-k8-*/session.bash' -maxdepth 2)
select SESSION in "${S[@]}"; do [ -f "$SESSION" ] && break; done
source "$SESSION"
cd "$WT/experiments/spatial10-stage1"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$WT/openvla-oft:$WT/LIBERO"
export LIBERO_CONFIG_PATH="$BASE/h100-state/libero-config" HF_HOME="$BASE/h100-state/huggingface"
"$SIM" pi_batch.py status "$D"
```

statusは監査前の速報。直近10件を外挿した秒数には未測定条件の不確実性がある。GPU0の利用率とメモリは監督端末に表示する。正常停止は次のセルの開始を止める。H10診断と技術試験は処理単位の区切りまで待つ。時間・容量上限では中断され得る。

```bash
touch "$D/STOP"
```

終了確認後、以下を実行してから手順2を同じDで繰り返す。新しい利用枠は直前の承認SHAを参照する。既存のplanは変更しない。完了台帳は独立監査後にatomicに公開する。台帳未登録の途中結果は残し別attemptで測り直す。

```bash
mv -n "$D/STOP" "$D/STOP.$(date +%s)"
```

## 4. CPU統合分析と回収

```bash
"$SIM" pi_batch.py report "$D"
```

time-alignment-QGjp5pUM/studyと、最大1件の承認済みtime-alignment-future-*/studyを元SHAで照合する。新旧の契約、コード、依存関係、旧監査器、receipt、動画等を再検査するためNFS負荷が大きい。Stage 3の対照700件は重複させない。π0.5はStudy承認済みのpartの完了セルだけを再監査する。未完了はprovisional。oft.jsonのtimingは最初のbeginから最後のcompleteまでで、中断時間を含む。未記録の時間を仮定しない。

export-*.tar.gzにCSV・JSON・SVGを含める。conditionsのsuccess_physics_sは成功試行平均、task_weighted_success_sは成功のあるTaskの等重み平均。pairedの差はtargetからreferenceを引いたpp。RMSEは共通要求順・共通行までの生成列比較。実RTTには通信と証跡保存を含む。API時間には初回コンパイルを含み得る。main_step_sとFutureのstep_sなど重複する計測は合算しない。ローカルでは出力された絶対パスとSHAを用いて回収する。

```bash
read -rp 'SSH alias ' HOST
read -rp 'archive absolute path ' FILE
read -rp 'archive SHA256 ' HASH
scp "$HOST:$FILE" .
printf '%s  %s\n' "$HASH" "$(basename "$FILE")" | sha256sum -c -
```
