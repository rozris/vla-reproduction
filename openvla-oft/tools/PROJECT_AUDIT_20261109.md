# アップロードされたプロジェクトのファイル監査（2026-11-09）

監査対象: `openvla-oft(2).zip`。ZIPには**1,038エントリ**、展開後およそ**66.18MiB**が収録されています。

## 発見した主要な構成

| 現在の場所 | 内容 | 分類 |
|---|---|---|
| `prismatic/` | VLAモデルのプログラム | 上流コード・変更しない |
| `experiments/robot/` | OpenVLA-OFT・LIBEROの評価実装 | 上流コード・変更しない |
| `beyond_eval/` | 自作の同期・非同期・仮想時間制御と診断 | **研究コード・変更しない** |
| `beyond_eval/tests/` | 時間制御等の回帰テスト | 維持 |
| `overlap_sweep.py` | Overlap比較の実行・集計 | ルート維持 |
| `run_stage7_overlap_study.sh` | Stage 7実験ランナー | ルート維持 |
| `summarize_stage7_overlap.py` | 統計レポート | ルート維持 |
| `beyond_eval/results/stage7_overlap_study/` | 現行の50ms Sync校正、Pilot/Fullの出力先 | **絶対に移動しない** |
| `beyond_eval/results/~1109/` | 旧Overlap Sweep・診断・旧Pilot・動画 | アーカイブへ移動 |
| `STAGE*.md`等 | Stageごとの研究ノート | `docs/reproduction/`へ移動 |
| `REDNE/` | 上流READMEや旧補足資料 | `docs/reproduction/legacy_notes/`へ移動 |

ルートに正式な `README.md` がなく、READMEが `REDNE/README.md` に入っていたため、研究用の入口ドキュメントを作成します。

## 移動予定のボリューム

- 移動: **11パス**、**610ファイル**、合計 **約58.37MiB**。
- うち大半: `beyond_eval/results/~1109/` 内の**590ファイル、約57.73MiB**。
- 削除するファイル: **0**。
- 動かさない現行校正結果: `beyond_eval/results/stage7_overlap_study/sync_50ms_calibration/`。

**注意:** このZIPはアップロード時点のスナップショットです。現在進行中のOverlap Pilotの出力ファイルはZIPにまだ含まれていない可能性があります。整理ツールはスナップショットにある旧ファイルの名前だけを対象とし、実行中の新しい出力には触れません。

## 整理後の想定構造

```text
openvla-oft/
├── README.md                         # 研究用の入口（新規）
├── SETUP.md / LIBERO.md / ALOHA.md   # 上流公式ガイドを維持
├── overlap_sweep.py                  # 既存コマンドを維持
├── run_stage7_overlap_study.sh       # 既存コマンドを維持
├── summarize_stage7_overlap.py       # 既存コマンドを維持
├── prismatic/                        # VLAモデル
├── experiments/                      # LIBERO / OpenVLA-OFT
├── beyond_eval/
│   ├── sim_settings.py               # 設定値
│   ├── run_benchmark.py              # 評価入口
│   ├── virtual_controller.py         # 仮想時間
│   ├── ...                            # その他コードは配置変更なし
│   ├── tests/                        # 回帰テスト
│   └── results/
│       ├── stage7_overlap_study/     # ★現在の実験（移動しない）
│       └── archive/
│           ├── pre_stage7/          # 旧Sweep・動画・診断
│           └── development/         # Stage 7開発中の比較
├── docs/
│   ├── README.md                     # 資料の目次（新規）
│   └── reproduction/
│       ├── stage5/
│       ├── stage7/
│       ├── audits/
│       └── legacy_notes/
├── tools/
│   └── organize_openvla.py           # 整理 / 復元ツール
└── .repo_maintenance/manifests/      # 移動の復元記録
```

## 安全性検証

コピーしたZIPを実際に展開し、整理スクリプトの`preview`、`apply`、`undo`、再`apply`を実行しました。各移動でファイル内容をハッシュ比較し、逆操作で元の場所へ復元できることを確認しています。

整理後、`python -m unittest discover -s beyond_eval/tests -q` で **52件のテストがPASS**。主要な実行スクリプトと現行Sync校正CSVが元のZIPとバイト単位で一致することも確認しています。

実際のWSLで稼働中のジョブは停止していないため、ユーザー環境そのものにはまだ適用していません。
