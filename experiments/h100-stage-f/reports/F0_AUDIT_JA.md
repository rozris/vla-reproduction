# Stage F0：証拠の分類と仕様監査

2026-11-26。論文は[arXiv v2](https://arxiv.org/pdf/2610.05062v2)を対象とする。
PDF SHA256: `64fbdcff58a0d999d245f7c23954c1b4f76e8b27008bb0e3b640a0a2437a1908`。
添付分析Markdownは仮説の資料として扱い、そこに書かれた結論を測定済み事実とは扱わない。

## 1. 論文に明記された範囲

| 箇所 | 確認した事項 | 今回の判定への意味 |
|---|---|---|
| §2.2、Eq.(1) | stalenessはcaptureからexecuteまでの差 | その時計とMuJoCo物理時刻の対応は別途必要 |
| §3 | taskを等重み化。時間等は成功episodeをtask内平均してからtask平均 | Task 0だけをShort全体の値としない |
| §5.1、Eq.(4)(5) | 残り`ceil(Kp)`で先読み。周期は`1.5 RTTmax / ceil(Kp)`。RTTmaxは同期episodeの最大RTTをepisode間平均 | 全要求の最大/平均とは違う |
| Table 7、Fig.11（PDF p.10） | 周期表、WebSocket、queue、MuJoCo 3.3.2 | 1周期あたりenv.step回数・物理進行量・待機方式は確定しない |
| Fig.12（p.11） | suite群別のSR・時間・energyの傾向 | 今回は数値デジタイズをしていない。定量一致を主張しない |
| Simulation Scope（p.13） | 同じMuJoCo dynamics下で比較し、実ロボット検証は範囲外 | 同じdynamicsという記述だけでは、物理時間とscheduler時間の比が1とは言えない |

§2.2の実時間に関する議論も、シミュレータの実際のstep呼出し方を示す直接証拠ではない。
H1（連続進行）、H2（50ms固定）、H3（Stall時停止等）の実装特定は未確定。
論文、著者研究室の公開情報、公開コード検索の今回の範囲では、当該benchmarkの実行コードやログへの直接リンクを確認できなかった。
「著者がH2を使った」と断定しない。著者への連絡も行っていない。

Table 7の表示RTTからEq.(5)を計算する値と、表示周期は別の入力として保持する。
例：Thorの306.8msからはp10=460.2msだが表の周期は460.1ms。
丸め前のRTTは未確認であり、表の値を勝手に置換しない。
なお論文§3.2のPyTorch 2.10/CUDA 13.1（4090）と研究室のTorch 2.2.0+cu121は異なる。
Stage F4はH100上の仮想RTT移植であり、元ハードウェアの推論/電力再現ではない。

## 2. ソースコードで確認した事項

- 同梱LIBEROの `env_wrapper.py:27` とデモ収集 `collect_demonstration.py:290` は `control_freq=20`。
- 同梱公式OFTの `libero_utils.py:17` は標準OffScreenRenderEnvを作り、`env.seed(0)` を使う。再現用 `beyond_eval/environment.py` も同じ環境seedを保持する。CLI/modelのseed=7とは区別する。
- robosuite **1.4.1のPyPI wheel**の `macros.py:11` は内部刻み0.002s。`environments/base.py:178,184,391` はモデル刻み、`1/control_freq`、その整数比だけの内部ループを設定する。`binding_utils.py:1092` のsim.stepは実際の `mujoco.mj_step` を呼ぶ。
- 同wheelのOSC `controllers/osc.py:202,264` はdeltaからgoalを更新する。`zero_delta` は現在位置基準の新しいgoal、既存の `hold_target` はset_goalだけを抑制しトルク/グリッパ/物理更新を継続する。
- Stage Eの `slot_steps` はcontinuous2でslot時間、fixed2_50/native50で50msを進め、freezeのStallでは0回にする。schedulerは2ms格子へ切上げ、実物理時間はsim.data.timeから測る。

robosuite参照は[公式PyPI 1.4.1](https://pypi.org/project/robosuite/1.4.1/)のwheelをSHA256検証して確認した。
wheel: `robosuite-1.4.1-py3-none-any.whl`、SHA256:
`62587cd5888d9d3d813f3ffcc7017f6f77efa618952527a0b9bb139ffd0a3741`。
GitHubの`v1.4.1` tagは存在確認できなかったため、存在するtagとしては引用しない。
監査用にwheel内のソースだけを読み、既存venvへrobosuiteを導入していない。

デモ収集・評価の20Hzは50msの標準間隔を支持する。しかし個々のモデル学習データのtimestamp/除去されたframeまで監査したものではない。
またOSCのdelta Actionは「必ず50ms後に目標へ到達する命令」ではない。50msで運動が完了するという添付資料の表現は未確認の仮定である。
fixed2_50とnative50のLIBERO同値性も、observable、OSC policy_step、グリッパ境界が異なるため別途実機ログで検証する。

## 3. 測定版の特定

| 対象 | 確認範囲 |
|---|---|
| 過去100episode | ユーザー提供archive抜粋 `physics-main-20261125-215247`。archive本体は未取得 |
| 過去runner内容 | 提供SHA `3b8b3942…` はGit履歴の `f0b374b4…` で最初に一致。README/test追加のみの後続commitも同内容を持ち得るため、測定HEADを1つに断定しない |
| 添付の91b9585 | runner内容は提供された過去100episode SHAと異なる。過去測定版として採用しない |
| 最新完了確認済みcompile Smoke | ユーザー報告 `stage-e-compile-smoke-20261126-132238-192574`、`75b275b9…`。提供コードSHAはローカルGit内容と一致 |
| 進行中GPU0測定 | run名/HEADは未確認。停止・変更・GPU使用をしていない |
| Stage Fの基準 | compile thread、NVML、競合requeueを含む `75b275b9…` を新ブランチの親とし、Stage Eファイルはbyte一致で保持 |

controller SHA `cb39a749…` は過去測定・最新compile修正版で同じ。
旧runner→75b275bでは、任意NVML、GPU競合時の保存/再試行、任意compile thread経路が追加されている。
F3はcompile/NVML OFFであり、元の制御ループ、環境初期化、250tick=500ms安定化、warmup 2回、trial 0..9、220 control budgetを保つ。
元のTask 0のmode順ABC/BCA/CABからA/Bだけを取り出すとAB/BA/ABであり、F3の2mode交互順と一致する。
GPU競合による再起動や画像/初回chunkの差は、結果後のペア監査で確認する。

校正値はユーザー提供の **132.1207054872064ms** をそのまま採用し、10個のepisode最大値の平均と一致することをCPUで再計算した。
周期は198.1810582308096 / 99.0905291154048 / 49.5452645577024ms。
104.28802193887532ms（新compile Smoke）はF3へ流用しない。
`baseline_f3.json` に出典、hash、モデルrevision、条件を記録した。元archiveの再監査は未実施。

## 4. 実測結果から言えること・言えないこと

CPUの実MuJoCoと同じStage E slot/queue/holdロジックを使ったF1/F2は、二時計の減速・加速、freeze、固定Action列の条件付き不変性と反例を検証する。
これは実Panda、接触、画像処理、VLAの閉ループ成功率の検証ではない。
同じ制御ロジックの時計効果と、著者コードの実装特定を区別する。

- **A**：コードとCPUの実物理状態で時計分離を実証できる。研究室の既存CSVの独立再監査は、まだ未実施。
- **B**：タスク性能への因果効果はF3の60episodeと初期状態/初回chunkペア監査後に評価する。今回はGPU未実施。
- **C**：Fig.12への説明力はF4の比較後に検討する。Task 0の結果をShort群平均へ一般化しない。
- **D**：著者が実際に採用した方式は直接証拠がないため未確定。

添付のstaleness式は定常状態・同じイベント順・Stallなし・境界時刻という仮定下の近似である。
実画像の物理capture時刻は境界時刻と同一ではない。schedulerの名目2msセンサ位相と物理capture boundaryを別々に保存する。
slot内部の推論readyに対応する物理時刻は補間せず未知値とし、観測できた境界/上下界だけを記録する。
