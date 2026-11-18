# README・BF16・4モデル準備の更新監査

2026-11-18。基点は `d1a5db35551d73de2f4b147588d287c25998fe11`。専用branch `codex/h100-docs-bf16-model-readiness` で作業した。研究室には接続せず、稼働中worktree／tmux／venv／既存結果／checkpointを変更していない。mainへのマージは行わない。

## 先に調べた既存機能

共通4adapter／WebSocket契約／K・denoising指定、manifestからのoffline OFTロード、4bit／BF16 flag切替、50ms wrapper、hold_target／boundary_before_dispatch、仮想ready event、task等重み・CSV監査は実装済みだった。これらの再実装はしない。

追加が必要だった点は、先頭parameterだけだったdtype記録、単発推論後memory、他モデル用のread-only準備計画、共通1推論probe、稼働中worktreeを触らないreview運用、研究室からの最新報告と結果未確認の区別である。

## 変更ファイルと理由

| ファイル | 変更理由 |
|---|---|
| root README.md／openvla-oft/README.md | 研究目的・構成・Quick Start・資料入口を整理。旧local4bitとremote BF16、CLI本体300msとwrapper50msを区別 |
| H100_SETUP_JA.md | user報告のsetup／GL／checkpoint／tmux状況、新review worktree、SSH再接続変数、割当・exit code・1タスク手順 |
| H100_BUILD_RECOVERY_JA.md | 既存運用が稼働中の場合にbranch切替／applyを実行しない注意と、個人home pathの変数化 |
| MULTI_MODEL_SERVER_JA.md | 固定upstreamとdriver/PTX条件、VRAM参考値とdisk未見積、checkpoint不足、共通probe／1task手順 |
| ARCHITECTURE_JA.md | 実関数・相対リンク・Mermaidでqueue、物理、時計、通信、指標を解説 |
| OFT_PRECISION_JA.md | flag伝播、全parameter／buffer、quantization、単発dtype hook、memoryの意味を明示 |
| tools/h100/precision_audit.py | 演算をcastせず全parameterを調査。bf16誤ラベルと量子化・head不一致を検出。単発時のみ実経路hook |
| tools/h100/serve_oft.py | 既存backendを使い、startup精度監査とmemory metadata、load-onlyの単発probeを追加 |
| tools/h100/plan_policy_env.py | registryを再利用。source／既存venv／供給driverを読むだけ。install・GPU・重みDLを実行しない |
| tools/h100/probe_remote.py | 既存client／protocolでhandshakeと1推論。既定は接続しないplanで、実行は許可flagが必要 |
| tools/h100/tests/test_precision.py／test_readiness.py | mixed dtype・量子化、flag伝播、hook経路・解除、planの非破壊性、実WS packetをCPU検証 |
| .github/workflows/closed-loop-tests.yml | Python3.10 jobへCPU Torchを追加し、precisionテストのskipを避ける。GPUは使わない |
| MODEL_METADATA_AUDIT.json／READINESS_VALIDATION.json | metadataだけの調査と、今回実行したテストの範囲を保存 |

runtime model.lock／simulator.lock／build constraintsを変更していない。既存venvへ新しい依存を導入せず使えるコード変更である。review側のsourceはPYTHONPATHで明示し、所有stamp／.pthは触らない。

## 計測・制御の影響

`beyond_eval`のcontroller／queue／timer／protocol／backend／metricsと、run_one_taskの設定は変更していない。通常のserver predictにはhookを付けず、startupのparameter情報収集だけを追加した。GPU synchronizeを含む既存RTT／仮想pipeline計算は維持する。

新しい単発probeのhookは処理時間を変え得るので、速度比較・校正には使わない。誤った精度のロードは新auditで起動前に停止する。backboneのFP32混在は報告し、全BF16と断定も強制castもしない。新serverはmetadata／実装revision／起動instanceが変わるので、旧校正を流用しない。

## CPUで実施した検証

- 既存閉ループテスト79件、helperテスト42件。precision9件を含み、CPU Torch2.2.0環境ではskipなしで通過。
- 同じcheckpoint文字列を保持したまま、既存backendへload_in_4bit=False／Trueが伝播し、load_in_8bit=False・chunk8を維持することを確認。初期化はstubで、実重みは未ロード。
- 公開公式の小さいL1RegressionActionHead／ProprioProjectorをCPU BF16でforwardし、有限1×8×7 action／1×16 proprio出力とBF16 dtypeを確認。乱数重みであり学習済みVLAの検証ではない。
- production WebSocket handler／clientでhandshakeとscripted 10×7 actionを往復。接続planがサーバー接続・ファイル生成をしないことを確認。
- 4モデルのread-only plan、既存venv保持、driver560のcu128注意、compileall、bash構文、Markdown相対リンク、runtime lock維持を確認。
- GR00T公開model一覧・Cosmos repoのmetadataだけを取得。4モデルのcheckpoint／base weightsは取得していない。

コマンド・数値の詳細は [READINESS_VALIDATION.json](READINESS_VALIDATION.json)。以前のbuild修正の検証は別の [H100_BUILD_FIX_VALIDATION.json](H100_BUILD_FIX_VALIDATION.json) に残す。

## 未実施・受け入れ前に確認すること

1. 研究室の投入済みGPU演算／4bitロードtmuxのexit結果。今回の依頼では未確認。
2. EGL context／実際のnative画像取得。GLFW import成功で代用しない。
3. H100上の実重み4bit／BF16ロード、全component dtype／VRAM／action、LIBERO 1taskと成功率。
4. 他3モデルの完全環境構築・local immutable checkpoint／base dependenciesの取得と許諾、driver/JIT/PTX互換性。
5. 4モデルの実推論と同期／非同期・Overlap比較、suite規模の同期RTT再校正、4070同条件再測定。

研究室からのpip check／CPU import／checkpoint取得済み報告はREADMEへ反映したが、Codex自身の実測とは区別した。未測定値を0や推定の測定値で補完しない。
