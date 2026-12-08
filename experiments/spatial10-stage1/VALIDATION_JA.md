# CPU検証結果

|検査|実施内容|結果|
|---|---|---|
|既存テスト|固定SHAのStage 0ディレクトリでunittestを再実行|12件合格|
|Stage 1のテスト|unittest discover。実際の送受信、ファイル記録、終端・乱数監査、モデルプロセスの終了・再生成を運用コード経由で実行。方策と環境状態遷移はCPU double|4件合格|
|故障注入|入力画像を1ビット変更してpayload SHAも更新、cell/attempt/server/ordinal取り違え、SmokeをStudyとして登録、終端改変、任意ファイル完了台帳、採用セルの依存欠損、foreign PID|拒否を確認|
|再起動|連続実行C、途中中断後に子プロセスを実際に終了し新規起動してC、別前置セル後のC。CPU doubleで全要求・状態・適用Action・RNGを比較|一致|
|計画|design・smoke CLI、H8/H12/futureの旧plan生成入口を実行|3400/520/2880、FIFO Smoke 24。旧3系統はTask 0/1/6、動画OFF|
|取得元|GCS/HFから小さい登録情報だけ取得|sources-reviewed.jsonに保存。GR00Tの配布同一性は未確定|

H100上での実モデルロード、公式同期・24エピソードの成功率、GPUドライバとEGLのデバイス対応、A1再生、H12/Oracle/近似予測の実軌跡、許容容量、各新規モデルのfreezeは未検証。H100の本番依存インストール・重み取得・Smoke・Studyは未実施。公式同期診断は固定版policyの入出力と実行長を共通LIBERO環境で比較する構成。ベンダー配布の評価CLIをそのまま実行した結果とは区別する。
