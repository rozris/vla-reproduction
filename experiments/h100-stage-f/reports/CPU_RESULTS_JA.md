# Stage F：CPU実行結果と残る検証

実験コードcommit: **`ac891f8b43f46c2099e6170530ef03ab7578c71a`**。
実験開始時のworking treeはclean。研究室H100への接続・GPU使用はしていない。
実験provenance、コンパクトなCSV、6つのSVGを [cpu_ac891f8](cpu_ac891f8/) に保存した。
全slot/requestのraw CSV・PNGも生成し、CI artifactまたは同じコマンドで取得できる。
GitHub用のCSV改行とSVG行末空白だけを整形し、数値と図形の同一性を確認した。

## 実行済み

| 内容 | 結果 |
|---|---|
| Stage F自動テスト | 25件成功 |
| 既存Stage E（physics/energy/compile thread/requeue） | 24件成功 |
| 既存閉ループ評価 | 79件成功 |
| H100環境構築helper | 28件成功 |
| 合計 | **156件成功** |
| ハッシュ固定CPU lockから空の別venvへ導入 | 成功、23パッケージ、依存整合性check成功 |
| F1 | **540 slot**、全て実MuJoCoの時刻・位置・速度を計測 |
| F2 | **162 case**、各24 Policy Action、108組のプラットフォーム間比較 |
| Dry Run | F3=60、F4=270、F5=90 episode。GPU照会・起動・出力作成なし |

CPU環境はPython 3.10.22、MuJoCo 3.3.2、NumPy 1.26.4、Matplotlib 3.8.4。
研究室のPython 3.10.12とはpatch版が異なる。既存のモデル/simulator venvを更新せず、新規CPU venvだけを使用した。

MuJoCo worldは接触なしの自由空間、重力9.81m/s²、Euler、2ms。
自由落下球、等速slider、scalar位置servoを使い、画像はsynthetic。
Panda/OSC・LIBEROの接触/画像・VLAの成功率を検証するものではない。

## F1：時計分離を実物理状態で確認

通常の完全Policy slotで得られた physical/scheduler 比は次の通り。

| 要求周期 | continuous2 | fixed2_50 / native50 |
|---|---:|---:|
| 20ms | 1 | **2.5（加速）** |
| 50ms | 1 | 1 |
| 100ms | 1 | 0.5 |
| 200ms | 1 | 0.25 |
| 400ms | 1 | 0.125 |
| 800ms | 1 | **0.0625（減速）** |

free_motion_summary.csvは全54条件を保存している。advance/freezeも区別する。
freeze Stallは実積分0回、MuJoCo timeと完全integration stateのhashが不変。
advance Stallでは落下球・等速物体が物理時計に従って運動した。
理論自由落下との最大差は **0.0784800000681m**。最大物理8秒のsemi-implicit Eulerで予想される
`0.5*g*dt*t`と浮動小数点許容差の範囲に、全540行が入った。
これは測定の不一致ではなく、指定した積分法の誤差を明示的に検査した結果である。

![実MuJoCoの二時計](cpu_ac891f8/f1_two_clocks.svg)

![Stall中の外部物体運動](cpu_ac891f8/f1_stall_external_motion.svg)

## F2：条件付き不変性と反例

全108比較でraw初期状態hashと適用Action列hashが一致した。
EEFだけでなく、全qpos/qvelのAction indexごとの差も照合した。
66比較は不変、42比較は非不変となった。**42件は自動テスト失敗ではなく、不変性仮説への反例**である。

| 条件 | 比較結果 |
|---|---|
| Table 7または表示RTT由来Eq.(5)、fixed2_50/native50 | 同じOverlapではStall数も一致し、物理進行量/Action列が同じため不変（48比較） |
| 同じ周期設定、continuous2 | Actionごとの物理時間がRTTに依存し、freezeでも非不変（24比較） |
| scheduler 50ms固定、Stall advance | RTT差でStall数と追加物理進行が変わり、3方式とも非不変（18比較） |
| scheduler 50ms固定、Stall freeze | 待機中の物理状態が変わらず、3方式とも不変（18比較） |

これは小規模CPU worldでの結果である。LIBEROのcamera/OSC/接触の境界差、モデルの観測依存Actionは別の検証を要する。
成功条件を持たない固定Action replayなので、SRを計算・報告していない。分析ツールもreplay入力をSR集計から拒否する。

![同じAction indexの物理軌跡](cpu_ac891f8/f2_action_index_trajectories.svg)

![RTTと時計比](cpu_ac891f8/f2_rtt_time_ratio.svg)

stalenessはschedulerと物理capture境界で別々に計算した。
名目sensor phaseと実物理capture境界は一致すると仮定しておらず、slot内部readyの物理時刻は未知値を保存した。

## 維持したもの・未実施

- 同じStage E controllerにtelemetryを加えた前後で、qpos/qvel軌跡、Action数、Stall数、scheduler/physical timeが一致することをCPUで検証した。
- Stage Eの全既存ファイルは75b275bとbyte一致。5つのCodex feature SHAも、提供されたarchive抜粋と一致する。
- 成功/horizonで最終slotだけ途中終了した場合、元の全slot scheduler計上と実物理時間を両方保存する。通常slotの時計比を別計算し、この終端差を継続的な減速とは混同しない。
- F3のRTT **132.1207054872064ms**、周期3値、モデルrevision/manifest/stackを固定した。Smokeの104.288…msを使用していない。
- **H100のF3/F4/F5は未実施**。過去100episodeのraw archive独立再監査も未実施。現在実行中のGPU0 runは未特定。
- 固定RTTでも実VLA Actionを毎観測から生成するF4/F5は、GPU Smoke後に検証する。NVMLを有効化してもH100実消費電力でありJetson等の電力にはならない。
- SRへの因果効果（B）とFig.12への説明力（C）はGPU対照後の課題。著者が使った方式（D）は直接証拠がなく未確定。

取得・CPU再実行・GPU0が空いた後のSmoke/本測定・tmux・結果回収は [README](../README_JA.md) を参照。
