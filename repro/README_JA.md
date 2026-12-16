# 軽量 H100 運用ガイド

対象は、固定スイート・2モデル・p50 の現行診断です。旧履歴は保持し、作業ツリーから外すのは LIBERO 一式と過去の測定結果だけです。旧実験をこの版から再開しないでください。モデルの重みはもともとGit管理されておらず、H100の承認済み資産を再利用します。

## CPUだけの準備・点検

実機に切り替える前に、既存のシミュレータ用venvで次を実行できます。未バインドのcloneでも、計画とCPU回帰試験は動きます。認証・モデル取得・GPU確保は不要です。

```bash
python3 tools/h100/slim.py doctor
python3 tools/h100/slim.py plan --suite libero_goal
python3 -B -m unittest discover -s tools/h100/tests -p test_slim_assets.py -v
cd experiments/aligned-tail-rtt
bash h100.sh -m unittest -v \
  test_tail test_go test_libero4 test_energy test_energy_report_boundary \
  test_object test_causal test_paper_protocol test_p50 test_p50_protocol test_slim_review
```

開発端末で `h100.sh` を使う場合、`$HOME/vla-reproduction/.venv-libero-h100/bin/python` が必要です。CIでは専用の一時HOMEとPythonを使います。軽量ZIPからはGit履歴やリポジトリSHAが分からないため、bind・doctor・運用はZIP展開先ではなく、コミットを取得したクリーンなGit checkoutで行います。

## 実機で一度だけ固定する資産（許可後のみ）

1. 既存の測定は、元のworktree・SHA・Dのまま続行。GitHubから新SHAを取り込む際にも、稼働中checkoutでpullしない。
2. 研究室が許可した新SHAのクリーンなcheckoutで `python3 tools/h100/slim.py bind`。標準の検証済み資産場所は `$HOME/vla-reproduction/h100-state/immutable/libero/<Git-tree-id>/LIBERO`。
3. 固定パッケージがなく、既存のフルリポジトリに固定コミットがあるなら、初回だけ明示して固定する。既存checkoutは読み取りのみ。旧設定・モデルキャッシュ・計測結果は変更しない。

```bash
python3 tools/h100/slim.py bind \
  --materialize-from "$HOME/vla-reproduction/vla-reproduction"
```

ファイル集合とハッシュを全照合し、新規専用ステージを読み取り専用化します。既設資産の一括chmodはしません。更新は新たなGitツリーIDと新しいコードSHAで行います。書き込み禁止の既存資産と、読み取り専用化・設定生成が終わっていない資産は区別します。中断で新IDの不完全な専用フォルダが残る場合があります。出所・所有者・状態を確認するまで利用・削除・上書きをしないでください。旧測定には影響しません。

`LIBERO` はこのcheckoutだけの無追跡リンクです。設定・検証票はこのcheckoutの `.slim-runtime/` に入ります。どちらもgitignore対象。専用設定が使えない場合、旧グローバル設定には切り替えません。依存するデータセット（デモデータなど）は今回のp50ロールアウトには不要で、別リンクや自動ダウンロードを作りません。

## 証跡を作り、段階別に実行する（GPUは別の承認）

`prepare` はGPUを起動せず、承認済み資産台帳の8群・venv・指定Suiteのタスク/初期状態を照合して、新しいDを作ります。既存の台帳を作り直しません。内容の違う候補が複数なら `--assets /.../assets.json` を明示。未承認や不一致がある場合は先に解消します。

```bash
D="$(python3 tools/h100/slim.py prepare --suite libero_goal --assets /ABSOLUTE/PATH/assets.json)"
printf '%s\n' "$D"
```

測定段階は `serial`（Smoke単独12件）、`dual`（Smoke並列12件）、`sync`（Pilot同期100件）、`compare`（Pilot比較200件、既存の同期から継続）の順。以下は段階ごとに、選んだGPU・ストレージ・時間枠の承認を持つときだけ実行してください。単独/並列Smokeの正しい正常終了と並列重なりが確認できるまでPilotを開始しません。結果に不整合があれば次の段階を起動しません。

```bash
python3 tools/h100/slim.py run serial --suite libero_goal --run "$D" \
  --authorize libero_goal/serial
python3 tools/h100/slim.py review serial --suite libero_goal --run "$D"
```

別段階を実行する際は、段階名と `--authorize <suite>/<phase>` の両方を変えます。自動では続けません。初期値は猶予24時間、実験先上限10 GiB、D上限100 GiB、空き予約100 GiB。承認済み枠に合わせ、必要に応じ `--deadline 2026-12-17T22:00:00+09:00`・`--bytes`・`--total-bytes`・`--reserve` を変更します。日時例は形式説明で、期限の承認ではありません。Linuxの `quota` がない場合でも、ファイルシステムの空きと実行中の監視は行います。利用者別クォータの有無は研究室で別途確認します。再開の際は無条件に異常な試行を消さず、まず元の `STOP`・各round・子プロセス終了・台帳を調べます。

```bash
python3 tools/h100/slim.py review compare --suite libero_goal --run "$D"
python3 tools/h100/slim.py export --suite libero_goal --run "$D"
```

exportは監査・集計用出力のみをDの外側へ新規作成し、旧測定や生ログを消しません。参照パス等を含む出力は共有先を確認してください。未完了データをexportしても完全な結果にはなりません。p50が一致しても、論文図12全体（p10/p25やエネルギー含む）が揃ったとは判断できません。

第三者提供のLIBEROの出典は [Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)。固定元の [ライセンス写し](LIBERO-LICENSE.txt)。個別アセットはGit履歴上の旧版で来歴確認し、この軽量版から再配布しません。
