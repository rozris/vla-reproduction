# 検証と限界

固定基準のモデルコードではAction token maskの先頭7要素がcurrent、残りがnext。stopは除外される。HF側のplaceholder・hidden slice・reshapeとL1 headのreshapeはそれぞれのmodule globalを参照する。共有MLPの重みを拡張する必要はない。新しいserveは実ロードファイルをローカル固定版の内容と比較し、module path・SHA、全headパラメータの名前・形状・dtype・SHAを保存する。strict読み込みは元のloaderを継承。H8の既存wire記録と入力テンソル・raw・canonicalをバイト比較し、失敗時は停止する。H12のprefix差や追加4行の値・正規化値の絶対値1以上の割合は観測値として記録する。この割合は実際のクリップ処理を実行した回数ではない。

CPUでは固定形状の本体メソッドを使い、同じ入力と同じ試験用線形headでH8/H12を比較した。3条件×9終端境界で生成index、適用順、保存NPZ、時計、全12行の分類を確認した。イベント順、skip、H/Kの故障注入を拒否。Smoke 6件・Study 60件のDry Runを確認した。実チェックポイントの固定観測、CUDA、H100、実OFTの品質・RTT、実ログのゲートと集計は研究室での検証対象。実測SRや図の値はまだない。仮想ゼロ比較から電力・実時間サービス性能・Figure 12の再現は判断できない。

原論文の参照はローカル保存済みarXiv:2610.05062v2 (10 Oct 2026)、PDF SHA256 `64fbdcff58a0d999d245f7c23954c1b4f76e8b27008bb0e3b640a0a2437a1908`。2026-12-08確認、元のダウンロード日時不明。Eq.5のRTTは同期各episodeの最大値の平均。H12先頭破棄は本研究の仮説条件。ハードウェアや対象2タスクも論文のShort全体と異なる。

## Phase B の引き継ぎ

コード基準のregistry/backendsには3つのadapterがある。π0.5はopenpi `215abfb217dbac7d5f1273282331b9b1866c0479`、GPU JAX、pi05_libero、2カメラを180°回転し224へpad、state8、10 denoising steps。次は公式観測から同一seed/noiseの出力と、公式LIBEROの実行horizonとFIFO側K=10の関係を確認する。重み候補は `gs://openpi-assets/checkpoints/pi05_libero`。モデル固有の出力長を検査し、暗黙に切り詰めない。[公式openpi](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)

GR00T N1.6はLIBERO_PANDA、16 Action、4推論step、版識別とgripper変換を既存bridgeが検査する。対象LIBERO-finetuned重みのimmutable revisionは要同定。CosmosはLIBERO-Predict2-2B、16 Action、5 step候補、別CUDA/PyTorch環境。いずれも論文と同一の重み・精度・公式同期結果は未確認。[Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T/tree/ead52833afbbf4243f8cd5e7664f48a94de03b19) · [Cosmos-Policy](https://github.com/NVlabs/cosmos-policy/tree/18a2accadf4e7a3531e56754102af5a24d2316da)

Aレビュー後、公式同期のAction表現、初期状態、正規化、カメラ、予算、成功判定を固定観測で検証。モデルごとに別venv・manifest・ライセンスと実ファイルサイズを確認してから取得する。現在の必要容量は未測定。まずπ0.5の通常FIFOでp0/10/25/50（K10、L0/1/3/5）を8 Smoke→80 Study。GR00T、Cosmosは順次レビューする。Phase Bの依存導入・測定は今回の範囲外。

実LIBERO・Mesa EGLのTask 0でも、CPU試験ポリシーでALIGN12を17 Actionまで動かした。3要求、425物理tick、全境界・適用値のディスク監査に合格した。OFTの成功率測定は含まない。

ローカルWebSocketを使ったH12のCPU結合試験では、2回のwarmupからmodel trace・RPC・適用Action・動画13フレームを照合し、CSV/JSONと5種のPNG生成まで確認した。CPU単体・結合試験は計4件（境界別のサブケースを含む）。試験用headと実チェックポイントの合否は別扱い。
