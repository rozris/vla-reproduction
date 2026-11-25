# compile/NVML修正の監査・CPU検証報告

実施日: 2026-11-25。対象元commit: `ed67e95ea0c551ef0c214261621f9e06d0005491`。
修正先: `codex/fix-compile-nvml-integration`。研究室サーバーへの接続・適用は行っていません。

## 検出した問題と修正

| 元の問題 | 修正と検証 |
|---|---|
| `.vla` を期待するが実backendは `.parts[0]` | 実modelの画像・言語forwardをcompile。CPU Torch Dynamoで直接 `predict_action()` → 2つの対象経路への到達を検査 |
| VLA全体をcompileしても直接の `predict_action()` は対象外になり得る | forwardを対象にして既存module/state_dict構造を保持。Action Headはeager。GPU高速化は未認定 |
| `build_server_command()` が実行経路につながっていない | 子workerのprocess-local hookで実 `Sweep.start()` の起動コマンドを接続。初回・再起動とも検査 |
| manifestの `snapshot` を使わずmodel_idへfallback | 元の `serve_oft.main()` に委譲し、immutable snapshotからruntime viewを作成。fixtureの実ファイルで元config不変と重みsymlinkを検査 |
| protocol_version/action_space等がmetadataに欠落 | 元のmetadataを維持しcompile情報追加後に契約hash再計算。元launcherを実行した出力でproduction handler ↔ RemoteInferenceWorkerの実WebSocket通信を検査 |
| seed/TF CPU設定/単一GPU制限が元launcherと異なる | 元launcherに委譲。prewarm時はPython/NumPy/Torch RNGを保存・復元。異なるprecisionの暗黙fallbackをしない |
| 全電力read失敗でも0 J/0 Wとして成功 | 欠測・read error・過大gap・coverage不足はvalid=false/J・Wはnull。起動失敗はresultのerrorへ保存 |
| CUDA論理indexとphysical GPU indexの混同 | nvidia-smiのphysical index→UUIDを確定し、モデル起動とNVML照会に同じUUIDを使用。シミュレータEGL対応は既存設定を保持し、実機確認事項として明記 |
| 子評価失敗後、古いlatestポインタを使い旧結果へ上書き | runnerは新規outputを必須化。今回だけのstudy rootへ出力し、旧ポインタを読まない。失敗/再実行拒否時の旧ファイル不変を検査 |
| nvidia-smiにtimeoutなし、monitor停止後にthreadが残る | read timeout 2秒、thread join最大5秒。遅延終了/欠測は無効化し、保存後のsample変更を防止 |
| 瞬時電力・episode energyとの混同 | sample区間の壁時計積分と定義。H100の約1秒平均、board全体、load/compile/idleを含むbatchという制限をmetadata/手順書へ明記 |

## 実行済みテスト

CPU環境: CPython **3.10.22**、`torch==2.2.0+cpu`、`numpy==1.26.4`、
`websockets==15.0.1`、`imageio==2.34.2`、`pillow==10.3.0`。
研究室のPython 3.10.12/CUDA wheelとは異なります。テスト用venvはこの作業環境だけに作成しました。

| 検証 | 結果 |
|---|---|
| 新規 `run_paper_features.py --preflight` | **25件すべて成功**、Torchあり、skipなし |
| 既存 `beyond_eval/tests` | **79件すべて成功** |
| 既存 `tools/h100/tests` | **28件すべて成功** |
| 合計 | **132件成功** |
| 新しい監視venvへのNVML binding導入 | wheel SHA256検証付きで `nvidia-ml-py==12.560.30` の導入成功、追加依存なし |
| 2つのテストvenvの `uv pip check` | 成功。H100 runtime lock全体を再インストールした検証ではない |
| 監視専用venvからのNVML OFF CLI | GPUなしで成功、energy_j=null、trace空、JSON/CSVを新規出力 |
| 監視専用venvからのDry Run CLI | max-autotuneが実serverコマンドに含まれる、GPU照会・出力作成なし |
| Python構文/`git diff --check` | 成功 |

CPU Dynamoテストのcompiler backendはグラフの `forward` を返す検査用backendです。
実際のTorch trace・dispatchを通して対象への到達を検証していますが、Inductorコード生成・
Triton・CUDA Graphs・GPU速度の検証ではありません。元launcher統合テストではMLモデル・
TensorFlow・CUDA inventoryをfixtureへ差し替えています。実モデルをロードしたテストではありません。

新規テストは実WebSocket契約、実 `Sweep.start()` の再起動、prewarm例外、RNG復元、
電力ON/OFF、UUID指定、read失敗、gap、出力競合、子失敗後の旧結果不変、
study成功でもenergy無効なら終了code 2、Ctrl-Cの解放猶予を含みます。

再実行コマンド:

```bash
python experiments/h100-4patterns/run_paper_features.py --preflight
(cd openvla-oft && python -m unittest discover -s beyond_eval/tests -v)
python -m unittest discover -s tools/h100/tests -v
python -m compileall -q experiments/h100-4patterns
git diff --check
```

新規CI `.github/workflows/compile-nvml-cpu.yml` ではPython 3.10 + CPU Torch 2.2.0で
preflightを実行します。GitHub上のCI結果はPRのChecksを確認してください。

## 依存関係と既存資産の保護

以下の既存ファイルは元commitとbyte一致です。`openvla-oft/beyond_eval` 配下の
全Pythonファイルも一致を確認しました。評価定義・集計ロジックは変更していません。

| ファイル | SHA256 |
|---|---|
| `tools/h100/serve_oft.py` | `11fd19d6fdcc91d880de85890c6b678e1ff50da178641a2113fa83300f7ff69d` |
| `run_sweep.py` | `b314a39d016b91395b69c01583f9abe14e069f27fdd4a043725222c6154518c2` |
| `paired_study.py` | `3b2d12e483562e32cf5bab5a61bba5c00b427b0f424baf59a6977966817b8e6a` |
| `build_overlay.py` | `e8e54087f6783002429fa32aef3adfe7f4e3732401c9f14e2186f5fbf534e9c7` |
| `deploy/h100/requirements/model.lock` | `6c3046f3aeb5ec62c2b4e5d36cc72a13a643c96cd142f9f5790c9e8af2a7196c` |
| `deploy/h100/requirements/simulator.lock` | `c5f4ee00f39ea41fa9693cfd87875113929899d2f9c0665f18493759d35a3775` |

モデルlockのTorch 2.2.0+cu121 / Triton 2.2.0 / 専用Transformers fork、両環境の
NumPy 1.26.4 / websockets 15.0.1は維持します。任意bindingのwheelだけを固定した新規
requirementsを加えています。既存venvのlock fingerprint変更・再作成・runtime依存upgradeは不要です。
システムPython/CUDA/driver/OSパッケージは変更していません。研究室の既存venvや結果にもアクセスしていません。

## 未実施・残る確認事項

- H100のBF16モデルロード、全Spatial指示のprewarm、Inductor/Triton/max-autotune動作、graph break/cache上限、速度・ピークメモリ。
- 実機NVML readの成功、sampling overhead/coverage、選択GPU UUIDの対応と測定値。APIの平均化制限はCPUテストでは検証できない。
- EGLとphysical GPUの対応、LIBERO/MuJoCo初期化、1タスク同期/非同期の4エピソード、action/timing監査、実CSVの整合性。
- compile ON/OFF・電力監視ON/OFFを各別出力で比較し、各条件のRTTを再校正する。compile cacheのcold/warmを記録する。
- board全体のbatch Jを論文のepisode Jとして比較しない。定常推論のepisode別電力境界は今回未実装。
- この修正は既存の2ms物理更新・仮想時間replayを維持する。物理時間を1 Actionあたり50msに固定する別実装や論文と同一の物理仕様は今回検証しない。
- 本格的な共有GPU実験は研究室の割当確認後のみ。実機未検証の現時点で「Beyond LLM全体を十分再現した」とは認定しない。

サーバーでの安全な取得と段階的スモークは [運用手順](README_COMPILE_NVML_JA.md) に記載しています。
