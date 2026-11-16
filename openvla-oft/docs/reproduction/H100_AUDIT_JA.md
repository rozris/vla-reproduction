# H100移植のコード監査（2026-11-13）

2026-11-16追記：e0e97eeのpipビルド経路にsetuptools／evdevの非互換を確認し、runtime lockを維持したまま制約付きビルド分離へ修正した。[原因・再開手順](H100_BUILD_RECOVERY_JA.md) と [追加検証記録](H100_BUILD_FIX_VALIDATION.json) を参照。

対象は `b3356ab78d0073639911674b1fe1c378d6de6b39` のOpenVLA-OFT＋LIBERO閉ループ評価。追加実装は専用ブランチ `codex/h100-openvla-port`。研究室の `h100-experiment`、main、既存結果は変更しない。研究室サーバーへの接続はなく、以下の「実行済み」はCodexのCPU環境での確認を指す。

## 依存関係と修正方針

| 対象 | 調査結果 | 今回の対応 |
|---|---|---|
| `openvla-oft/pyproject.toml` | Torch 2.2.0／vision 0.17.0／audio 2.2.0。TransformersとdlimpのGit参照が未固定。一括導入には学習用依存も含む | 評価用の独立profileを作成。既存pyprojectは維持 |
| Transformers | OFTはbidirectional attention対応の専用forkが必要。通常版への置換は不適切 | `moojink/transformers-openvla-oft@bc339d9ad707454c0c115970db43c260067c61ab`（4.40.1）を固定し、実際のVCS commitを検査 |
| dlimp | 旧TF/RLDSパイプラインのimportに必要 | `moojink/dlimp_openvla@040105d256bd28866cc6620621a3d5f7b6b91b46` 固定 |
| `LIBERO/requirements.txt` | NumPy 1.22.4、Transformers 4.21.1、Robosuite 1.4.0はOFT側と衝突 | このrequirementsは導入しない。OFT公式LIBERO手順に合わせRobosuite 1.4.1を使用 |
| `LIBERO/setup.py` | `install_requires=[]`。editable installだけでは必要依存が揃わない。外側の `libero` はnamespace構成 | 両venvにsourceのrootを `.pth` で登録。古いrequirementsを経由しない |
| NumPy/OpenCV/TF | TF 2.15はNumPy 2系と非互換。新しいOpenCVのNumPy要求にも注意 | NumPy 1.26.4、OpenCV 4.9.0.80、TF 2.15.0固定 |
| Python 3.10 | imageio 2.38.1はPython≥3.11。既存CPU CIの3.11向け指定を3.10に流用できない | imageio 2.34.2固定。既存CIは変更せず追加テストを接続 |
| TF metadata/protobuf | TFDS 4.9.3と最新metadataの組合せは不安定。metadata 1.15.0はPython<3.11でprotobuf<4.21を要求 | metadata 1.15.0、protobuf 3.20.3、TFP 0.23.0、addons 0.23.0を固定。resolverとCPU importで確認 |
| MuJoCo | 旧mujoco-pyではなく `mujoco` Python bindingsを使用。Robosuiteのモデルdtとの整数倍条件が重要 | 既存CPU検証に使ったMuJoCo 3.3.2を固定。既存factoryのdt検査を使用 |
| Flash Attention | 既存 `get_vla()` の `attn_implementation="flash_attention_2"` 指定はコメント化されている | 最小profileに追加しない。実ロード時のattention実装を記録。導入・選択変更は別比較条件 |
| モデルと物理環境の分離 | 既存WebSocket backendで分離可能。ただしOFT公式helperはTF、LIBERO、Robosuiteもimportする | モデルvenvにもimportに必要な依存を固定。物理stepはCPU Torch 2.5.1の別venv。モデルはTorch 2.2.0+cu121 |
| ローカルcheckpoint | `get_vla()` が `update_auto_map()`／`check_model_logic_mismatch()` でJSON/Pythonファイルを更新する | HF snapshotへ直接ロードしない。設定／コードのcopy＋重みのsymlinkからなる実行用viewを毎回新設 |
| NFS容量 | 重みの4bitロードでも、元の非量子化ファイルのダウンロードは必要 | metadataから容量を取得し上限・空き容量を検査。LoRA学習用副本を除外。quotaは自動判定できない |

`deploy/h100/requirements/{model,simulator}.in` は直接依存の選定、同名 `.lock` はPython 3.10.12／Linux x86_64用の全推移依存のversion固定。Git依存もcommit固定。wheelのhashやOS共有ライブラリまでは固定しておらず、完全なhermetic imageではない。pipの実インストールreportとfreezeを保存する。

## CUDA互換性

PyTorch公式の2.2.0配布に合わせ、モデルprofileは **CUDA 12.1 wheel** を選択する。Torch／vision／audioはcu121で統一する。ユーザー申告のdriver 560.35.03はCUDA 12系の互換条件を満たす候補だが、研究室実機での確認完了を意味しない。

`nvidia-smi` 表示の12.6はドライバの対応CUDA、`nvcc` 12.5はシステムToolkit、`torch.version.cuda` はPyTorchビルドのCUDA版で、別の情報である。今回のwheel実行にnvccの一致は要求しない。ソースCUDA extensionを追加するときは別途互換性を検討する。driver／Toolkitは変更しない。

根拠：[PyTorch previous versions](https://pytorch.org/get-started/previous-versions/)、[NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)、[OFT setup](https://github.com/moojink/openvla-oft/blob/main/SETUP.md)、[OFT LIBERO](https://github.com/moojink/openvla-oft/blob/main/LIBERO.md)。専用fork固定版が、このリポジトリのローカル変更と完全一致するかは、重みロード・推論での追加確認が必要。

## 閉ループ実装の確認

- **Chunk=8**：`prismatic/vla/constants.py` のLIBERO定数、公式GenerateConfig、既存OFT backend、protocol handshakeが8を使う。出力は有限の `(8,7)` とgripper範囲を検証する。今回のlauncherでもロード後に8をassertする。
- **同期／非同期**：既存 `run_benchmark → mujoco_controller → virtual_controller` をそのまま使用。同期はchunk枯渇後に要求し、非同期は残数 `ceil(chunk×overlap)` の境界で先読み。queue/pop、staleness、hold_targetの実装は変更しない。
- **入出力契約**：native RGB uint8 HWCの外部／手先2画像、eef位置3、xyzw quaternion4、gripper qpos2をlossless NPZで送信。server側の既存adapterが回転、crop、proprio、gripper変換を行う。OSC delta xyz／axis-angle／gripper[-1,+1]が返る。変換の二重適用を追加しない。
- **50ms**：新wrapperはaction dispatch周期50msを固定し、Eq.5の自動周期指定を渡さない。標準profileは環境dt2ms、目標保持、境界前先読み。旧方式の比較用profileはdt50ms、zero_delta、legacy_after_stepを明示する。
- **計測**：CSVの意味、時刻計算、task等重み集計は変更しない。新wrapperは実行metadata、既存時刻監査、既存集計、同期pilot RTT集計を追加するだけ。
- **時間予算の意味**：新wrapperは `--step-budget env` で仮想時間150秒の上限を既定にする。2msなら75000 ticks、50msなら3000 ticks。従来のcontrol回数上限と異なるので、過去の設定と一致したものとして扱わない。

`virtual_event` は実測推論pipeline latencyを、進行を止めた仮想物理時間へ因果的に再生する。GPU／物理の実並行実行性能の測定ではない。`missed_physics_deadlines` はこのモードでは非適用（空欄）であり0に補完しない。`real_time_factor` は仮想進行時間／ホスト壁時計時間で、実ロボットの速度向上率ではない。

WebSocketのRTTはclient/server変換と通信を含む。過去のlocal-thread RTTとは同一条件でない。server inference時間は別に返す。launcherではTensorFlowをCPUに限定し、PyTorchとのGPUメモリ競合を避けるが、これも旧環境で未記録なら条件差である。

新launcherは既存local evaluatorと同じ `set_seed_everywhere` を呼び、cuDNN deterministic／benchmark設定を合わせる。共通serverの簡略seed設定との差もあるため、TF32等を含む実際の数値設定と起動前hash seedを記録する。完全な決定性は保証しない。

HF IDを直接指定する旧ロード経路と、ローカルviewを指定する経路では、上記のloaderによるコード同期の有無が異なる。model revisionが同じでも実行Pythonコードが同一とは限らない。実行後のconfig／code hashも比較し、未記録の旧結果とのGPU単独比較を避ける。4070側も同じlauncherで再測定するのが確実である。

## 比較と未解決事項

1. まず **H100 4bit・chunk8** を実行し、その後同一コード／profile／モデルrevisionで4070 SUPERを再測定する。BF16化は別実験にする。
2. 過去結果にはhold、dt、先読み時刻、time budget、モデルrevision等の欠落／相違がある。移植後との差をGPU差だけに帰属させない。`compare_runs.py` は相違と未記録値を列挙する。
3. 1タスク1試行は環境の受け入れ確認であり、成功率の再現やsuite全体のRTT校正ではない。GPU利用条件確認後、同一suite/task/seed集合・モデルrevision・実装で同期校正と本評価を行う。
4. serverのcontract hashは起動instanceも含む。再起動やprecision変更後の校正流用を避ける。非同期の50ms固定評価と、同期RTTからのEq.5周期評価を分ける。
5. 研究室のGPU割当ルール、NFS quota、OSMesa／EGLの利用可否、利用可能な作業ディスク、HFネットワーク制限は未確認。自動変更せず、実機の検査結果で判断する。
6. GR00T N1.6、π0.5、Cosmos-Policyの既存protocol/adaptersは維持した。今回のlockをこれらへ流用しない。重みとGPU動作の検証は次段階。

実行済み／未実施の詳細は [H100_VALIDATION.json](H100_VALIDATION.json)、実機での操作は [H100_SETUP_JA.md](H100_SETUP_JA.md) を参照。
