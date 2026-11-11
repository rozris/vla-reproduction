# OpenVLA-OFT リポジトリ整理ツール（2026-11-09）

## 目的

現在実行中のStage 7 Overlap評価を壊さず、研究メモや過去の実験結果を整理します。**実験の実行中は `apply` を行わないでください。** `preview` だけなら実行中でも安全です。

このツールはアップロードされた `openvla-oft(2).zip` を元に作成し、コピー上で適用・復元・回帰テストを確認しています。

## 使い方（WSL）

配布ZIPを `~/vla-reproduction/openvla-oft/` に置き、以下を実行します。

```bash
cd ~/vla-reproduction/openvla-oft
unzip -o openvla_cleanup_tool_20261109.zip -d .

# 実験中でも可能：移動予定の確認だけ
python tools/organize_openvla.py preview
```

実行中のシミュレーション・校正・Sweepがすべて終了したことを確認してから：

```bash
# 念のため現在の状態をバックアップ（任意・推奨）
# このコマンドは保存先のサイズが大きくなるため空き容量に注意
# cp -a beyond_eval/results beyond_eval/results_backup_20261109

python tools/organize_openvla.py apply --confirm-idle

# 研究コードはそのまま。従来のコマンドで確認できます
source ~/vla-reproduction/.venv-oft/bin/activate
python -m unittest discover -s beyond_eval/tests -v
bash run_stage7_overlap_study.sh audit
```

`apply` は実験プロセスの稼働を可能な範囲で検出し、検出した場合は拒否します。ただし完全な検出保証はないため、実際に終了したことを人間が確認してください。

## 整理されるファイル

| 元 | 移動先 |
|---|---|
| `README_STAGE7_OVERLAP_EVAL_JA.md` | `docs/reproduction/stage7/README_OVERLAP_EVAL_JA.md` |
| `STAGE7_1_FAIR_SWEEP_JA.md`、`STAGE7_HORIZON_FIX_JA.md` | `docs/reproduction/stage7/` |
| `STAGE5_REPRODUCTION_20261109.md`、`STAGE5_PATCH_MANIFEST.json` | `docs/reproduction/stage5/` |
| `REPRODUCTION_AUDIT_20261028.md` | `docs/reproduction/audits/` |
| `REDNE/` | `docs/reproduction/legacy_notes/` |
| `beyond_eval/results/~1109/` | `beyond_eval/results/archive/pre_stage7/` |
| `beyond_eval/results/stage7_sync_calib_pilot/`等 | `beyond_eval/results/archive/development/` |

加えて、研究用の新しい`README.md`と文書一覧`docs/README.md`を生成します。

**変更しない重要パス：**

- `beyond_eval/results/stage7_overlap_study/`（現在のOverlap実験結果）
- `beyond_eval/*.py`、`beyond_eval/tests/`
- `overlap_sweep.py`、`run_stage7_overlap_study.sh`、`summarize_stage7_overlap.py`
- `beyond_eval/sim_settings.py`
- `.git/`、`prismatic/`、`experiments/`、`rollouts/`
- `SETUP.md`、`LIBERO.md`、`ALOHA.md`、`test_oft*.py`

既存の実験結果・過去動画・診断データは削除されません。移動したファイルの内容のSHA-256ハッシュを検証します。

## 復元方法（Undo）

`apply` 後に次のような案内が表示されます。

```text
MANIFEST: .repo_maintenance/manifests/organize_YYYYMMDDTHHMMSSZ_PID.json
```

その出力された**実際のファイル名**を使います。こちらは例です：

```bash
python tools/organize_openvla.py undo --confirm-idle \
  --manifest .repo_maintenance/manifests/organize_YYYYMMDDTHHMMSSZ_PID.json
```

復元時も実験を停止してください。整理後に移動先のファイルを編集していた場合は、安全のため復元を拒否します。`.repo_maintenance/manifests/`のJSONは保持されます。

## 重要な注意事項

- 過去ログのフォルダを直接参照する独自の解析プログラムは、整理後の新しいパスに変更が必要です。
- `REDNE/README.md`など過去の文書に記載された**相対リンク**は、移動後にずれる場合があります。必要な公式文書はルートの`SETUP.md`等を参照してください。
- シミュレーション実行中の作業によって現在の結果を失うことがないよう、**現在使用中の結果フォルダは整理対象にしていません。**
- 将来Git管理する場合、実験結果を誤って大量にコミットしないよう、必要に応じて`.gitignore`へ`beyond_eval/results/`と`.repo_maintenance/`を追加することを推奨します（このツールは勝手に変更しません）。
- この整理で評価ロジックや論文再現の数値は変更されません。
