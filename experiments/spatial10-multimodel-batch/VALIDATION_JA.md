# Stage 0 検証記録（2026-12-08）

|検査|期待値|CPUで確認した結果|
|---|---|---|
|基本計画と任意Tail計画|各条件100セル、重複なし、依存セルが先行|34条件で3400/520/2880、35条件で3500/540/2960（総数/期待再利用/期待新規）。両方のCLI dry-run成功|
|FIFO実行|K8/10/16 × p0/10/25/50、終端後の先読み禁止|request/install境界、適用行、年齢誤差、1・中間・境界・220 Action終端、誤horizonの拒否を確認|
|H12 Action 9|FIFO index0=0、ALIGN index0=4。行が同値でもindexで判定|正しい同値行はPASS、誤index・改変行・不正な早期終端は拒否。8 Actionでの成功はN/A|
|Oracleとの比較|必須テンソル・signature・型・shape・全bit・順序・状態が一致|既知schema間の追加normalizedを許容。attention_mask欠損、BF16格納ビット、誤request、状態改変等を拒否|
|A1再生比較|同じcorpusの全case・全headを比較|合成20観測×H8・H12の正例と最後のH12 payloadの改変拒否。外部旧ゲートはmock|
|モデル境界|同じwire入力から保存nativeを再変換し適用候補行に一致|GR00T mockと既存観測変換を使用し、gripper反転と列入替を拒否|
|セル再開・乱数|同一セルの全軌跡一致、p違いで同ordinalの乱数一致|新3モデル用CPU sampler doubleで別前置セル・新attemptを比較。warmup増減、誤seed、キー順序欠損を拒否。公式ランタイム再起動試験は未実施|
|棚卸し|候補・欠損・重複・invalidを識別|仮設archiveで不完全attempt、候補、誤checkpoint、同一条件の重複runを確認|
|承認・再開|承認と技術レビューの両方に一致したplanのみを受理|承認欠損、plan末尾1 byte変更、重複完了、成果物喪失を拒否。正常台帳1件で残り3399（合成データ）|
|実LIBERO初期化|全Task×全Trialを同じ初期化で復元|100/100。安定化直後のsuccessは0/100。各タスク言語・物体・初期状態/開始状態SHA・両カメラ・proprioのshape/dtypeを保存|
|追加カメラ取得の副作用|同一固定方策でkeep/omitが一致|Task 0・6のTrial 0、K8/p50、各17 Action・3要求。両タスクで観測・適用列・telemetry・成功・RNGを含むイベントdigestが一致|

CPU unittestは12テストメソッド（複数の条件・故障注入を含む）。実LIBERO試験は別プロセスで実施。Python 3.10.22、NumPy 1.26.4、MuJoCo 3.3.2、robosuite 1.4.1、ソフトウェアEGL。CPU環境のLIBEROおよびnative50実装の参照worktreeは 08292f86bac56eac83e951a447c53b8a78f78dca。生の結果は evidence/cpu-initial.jsonl と evidence/cpu-capture.jsonl。これらはH100上の再利用証跡やタスク精度の実測ではない。

## Smoke設計の内訳

新3モデルのFIFOは24走行（各モデルTask 0・6のTrial 0、4 overlap）。公式同期6走行、固定観測3モデル、resume比較3組、旧A1のH8/H12各1 corpusを別に数える。OFT拡張の境界確認はTask 0・1・6で66セル、Tail込み69セル。extra_captureのkeep/omitは12ケース（Tail込み16）。corpusとresume比較は複数回の推論・再起動を含む単位であり、これらを足した数をStudyエピソード数にしない。

## 次段階の未検証項目

- 研究室の旧runは未マウント。旧監査、実際の再利用可能件数、旧A1の実データ再生、旧新Smokeのplan差分、H8/H12/future全軌跡の動画OFF等価性は未確認。
- π0.5公式JAXキー、GR00Tのsampler、Cosmosの固定seedは実重み・実依存での独立プロセス試験が必要。wire/official境界はモデル別に固定観測と同じ乱数で検証する。CPU試験はモデル互換性の合格を付与しない。
- H100の実runtime lock・重みmanifest・実容量・GPUメモリ・同期時間・RTTは未取得。GR00T LIBERO_PANDA N1.6重みの同定は一括Studyのブロッカー。
- Smokeの実行オーケストレーション、GPUリースと停止・再起動、H100本測定・集計・オフラインH2は後続段階。新しい最終Study plan、技術合格、利用者承認、GPU測定結果は発行していない。
