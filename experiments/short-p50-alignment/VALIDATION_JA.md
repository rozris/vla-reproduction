# 2026-12-05 JST の検証記録

## 実LIBEROと観測

研究室のデータセットと同じ形式のLIBERO初期状態、実MuJoCo、ソフトウェアEGLで、試験を1本ずつ実行した。物理・観測・Actionスケジューラの検証版は `5542769c0b1f1cd651ddde1ccf36e3a1b2b0c72e`。後続の `45d9c44` はStudy開始前のSmoke設定照合とそのテストのみを変更した。[実行手順](README_JA.md#7-cpuでの再検証)

| suite・Task | 固定Action再生 | 独立参照との境界照合 | 両画像の最大画素差 | Proprioの最大絶対差 | EEF移動量 |
|---|---:|---:|---:|---:|---:|
| Object 0 | 8条件 × 16 | 24 | 0 | 0 | 45.04 mm |
| Object 6 | 8条件 × 16 | 24 | 0 | 0 | 45.08 mm |
| Goal 0 | 8条件 × 16 | 24 | 0 | 0 | 46.54 mm |
| Goal 6 | 8条件 × 16 | 24 | 0 | 0 | 43.57 mm |

4組ともTrial 0。固定Actionでロボットを動かし、評価終了後に保存状態を復元してforwardとLIBEROセンサの強制更新を行い、scratch MjDataから取得したAgentview、Wrist、EEF位置・姿勢、gripper位置と比較した。照合数は初期境界を含み、4組合計96回。各組で追加撮影あり・なしを含む8条件の軌跡hashが一致した。512 Action、内部積分12,800回。固定Action診断には人工RTTを含む。Studyは仮想RTT zeroで実行する。

Spatial Task 0・6では、同一のTrial 0からFIFOとaligned_tailをそれぞれ16 Action再生した。テスト用ポリシーの出力は要求ID・生成元indexで異なる。両Taskとも初期状態、最初の観測・全Chunk、先頭8 Actionと各終了状態が一致した。第9 Actionで適用する生成元indexはFIFOが1、tailが5。スケジューラの単体試験では早期成功、終端pending、端数と220 Action予算も確認した。

## CPU・Dry Run・運用

| 試験 | 実測結果 |
|---|---|
| 新規 `unittest discover` | `5542769` で11件成功。設定照合強化後の `45d9c44` で12件成功。suite別WebSocket、実際に渡されたCPUテンソルの保存、監査、集計、改変検出を含む |
| 固定版の `test_scheduler test_operations test_model_trace` | 12件成功。既存のRTTモード、先読み、終了、WebSocket、GPU利用許可のガードを含む |
| 3 suite × Smoke・Study | 6計画が正常終了。予定試行数はSmokeが各4、StudyがObject/Goal各100、Spatial tail 20。Dry Runの指定出力先の新規作成は0 |
| 添付Spatial追加wrapper | 固定worktree、模擬manifest・模擬の過去runと完了markerで残り8 Task × 10、p50、動画OFFを確認。wrapper SHA256は `4ad580cc33548d1135bf99416083d8591636c29b2d1f5959a12831e95033a882` |
| 運用コマンド | 一時領域でmanifestのpin作成・再照合、シェル関数による6計画、checkpoint-viewの除外・symlink保持、ZIP再結合・元tarのSHA256照合を実行 |
| 過去の回帰記録 | 別固定worktreeのStage F 25件、Stage E 24件、閉ループ79件、H100ヘルパー28件の計156件成功。今回再実行した12＋12件と別に記載 |

Smoke設定照合では、env seed、warmup回数、初期安定化step数、センサ位相・遅延、輸送時間、fixed RTT欄もStudyと一致させる。不一致を1項目ずつ注入して拒否を確認した。適用Action・時計・計測値の定義は `5542769` と同じ。照合コードのSHA256、実行環境、計画と検証値は [機械可読な検証結果](validation_cpu.json) に記録した。

## 容量と未測定項目

既存の実LIBERO＋CPUテストモデルの動画付き220 Action・28要求のログでは、モデル側1要求の最大サイズが397,014 bytes、同じ要求の観測NPZ＋Chunk NPZの合計の最大値が396,050 bytes。この標本のサイズと各Studyの最大Action数を使うと、エピソード成果物の概算はObject 100件が2.92 GiB、Goal 100件が3.08 GiB、Spatial tail 20件が0.86 GiB。実OFTは入力テンソルのサイズが異なる。研究室NFSの必要枠は、同じsuiteのH100 Smokeの成果物に `storage.py` を適用し、検証用出力、失敗attempt、アーカイブ分も加えて決める。

H100の実重みの取得・ロード、GPU版EGLでの照合、OFT推論とタスク成功率、研究室での実行時間・NFS空き枠、SSH・tmux・WSL間の実転送はCloudから未検証。既存のSpatial p50の9/20は依頼者報告値であり、元H100ログはこの環境で再監査していない。300件のShort SRと20ペアの方式差は研究室で測定後に集計する。
