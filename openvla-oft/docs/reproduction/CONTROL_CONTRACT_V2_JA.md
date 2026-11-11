# 閉ループ制御仕様 v2

対象はBeyond LLM Serving (arXiv:2610.05062v2) §5の単一OpenVLA-OFT・単一プラットフォームの部分再現です。この変更は保持・先読み・時計・集計の契約を固定します。原著者の未公開コードとの同一性、非量子化モデルとの同等性、エネルギー測定は別の検証事項です。

## 保持と物理時間

新規評価の既定値は`virtual_event`、`hold_between=hold_stall=hold_target`、環境更新刻み2 msです。MuJoCoモデル自体の2 ms刻みは変更しません。`--env-step-ms`はモデル刻みの整数倍であり、行動周期以下であることを要求します。

政策の7次元行動は公式`process_action`を一度だけ通し、OSCへ新しい目標として設定します。中間tickと推論待ちでは、`actuation.step_with_hold`がその1回の`env.step()`の間だけOSCの`set_goal`を抑制します。既存の位置・回転目標と補間器は維持され、`run_controller`・トルク計算・接触・グリッパー更新は継続します。例外時も元のメソッドを復元します。未対応のロボット／コントローラはエラーにします。

`zero_delta`は現在位置に位置目標を設定し直す旧方式、`repeat_last`はデルタ再加算のアブレーションです。`hold_target`の代用ではありません。壁時計を使う旧timelineは新しい保持アダプタに対応しないため、指定時は拒否します。

安定化は省略時500 msの物理時間です。新しい保持方式では最初のゼロ指令で目標を設定した後、その目標を保持します。全tickでゼロを再送すると、環境更新刻みを変えただけで安定化後の初期姿勢まで変わります。明示的な`--stabilize-steps`は従来どおり環境tick数です。

## 先読みと時計

`prefetch_timing=boundary_before_dispatch`を既定とします。

1. 仮想時刻に到達した推論結果だけを受信する。
2. 行動の制御境界で、**pop前**の未実行キュー長が`m=ceil(Kp)`以下なら、その境界の観測で次推論を開始する。
3. 旧チャンクをFIFOで実行する。早着した次チャンクはpendingとして保持し、旧チャンクを上書きしない。
4. `m`個残っている境界から次チャンク先頭までは、stallがなければ`mΔt`。環境tickへの切り上げによる誤差は別途記録する。
5. 次チャンクが間に合わなければ同じOSC目標を保持し、stallを記録する。

初回は空キューから推論します。同期モードもチャンク実行が終了した制御境界で次の推論を開始します。旧`legacy_after_step`は比較用に残し、残り`m`に対し概ね`(m+1)Δt−env_dt`の余裕を持つ旧タイミングであることを区別します。

`native_on_request`は新方式では全制御境界の直前の環境tickでカメラを有効にします。次の結果受信によって要求可能になる場合も、新しい観測を利用できます。物理tickすべてで画像を生成する必要はありません。観測のnative位相は既存のモデル刻み1回分という仮定を継続しています。別robosuite版・センサー設定では再検証してください。

推論はホストで測定したパイプライン時間を仮想未来へ配置します。シミュレータ計算のホスト所要時間は仮想時間を進めません。真のGPU/物理同時実行・WebSocket資源競合の測定ではありません。

ログは`control_semantics_version=2`と保持方式・先読み方式・環境刻みを保存します。`virtual_received_sim_s`は結果受信、`virtual_actual_install_sim_s`は実際のキュー導入、`virtual_first_action_sim_s`は初回行動適用を表します。旧ログの`virtual_actual_install_sim_s`は実際には受信時刻なので、監査はバージョンを区別します。旧CSVは変更しません。

## 集計

`virtual_event`の成功時間は`virtual_task_sec`、制御間隔は`sim_time_s`です。`wall_sec`／`host_wall_sec`はホスト実行性能の診断として別に残します。`evaluate_reproduction`の速度傾向と周期MAEもロボット時間を使います。

成功率はタスク別成功率の等重み平均。成功時間は各タスク内の成功試行平均を計算した後、タスクを等重みで平均します。成功ゼロのタスクは時間が未定義であり、ゼロとして埋めません。対象タスク数・成功ゼロのIDを報告します。Short群は3スイート30タスクを等重みで扱い、同じtask IDをスイート間で混同しません。

速度比較には、各条件で成功したタスク全体の集計に加え、共通成功タスク／同じ試行の別表を出します。これらも成功条件付きの指標であり、成功率と一緒に解釈します。

## 検証コマンド

OpenVLA-OFTルートで実行します。実シミュレータ検証は既存LIBERO環境と利用可能なGLバックエンドが必要です。CPUで実行でき、VLAチェックポイントは使いません。

```bash
python -m unittest discover -s beyond_eval/tests -v

# 同一初期状態・処理済み非ゼロ行動・物理時刻の固定リプレイ。
# 終了コード1なら位置/回転/関節の細かい刻み同士の比較が未達。
python -m beyond_eval.check_control_convergence \
  --trace beyond_eval/results/multisuite_paper_scale/overlaps/libero_spatial/overlap_10pct/task_00/action_trace.csv \
  --suite libero_spatial --task-id 0 --trial 0 --duration-s 10 \
  --steps-ms 50 10 2 --sample-ms 50 \
  --output /tmp/convergence-spatial.json

# 実カメラ・物理・OSC・新virtual_controllerの統合スモーク。
# 政策部分のみスクリプト行動へ置換。VLA成功率の検証ではない。
python -m beyond_eval.tests.integration_libero_smoke --output-dir /tmp/libero-smoke

# 元CSVは書き換えず、新規ディレクトリに再集計する。
python -m beyond_eval.reaggregate_results \
  beyond_eval/results/multisuite_pilot5 \
  beyond_eval/results/multisuite_paper_scale \
  beyond_eval/results/multisuite_4090_period_pilot5 \
  --output-dir /tmp/recalculated
```

軌跡比較は事前に固定した位置5 mm、回転0.05 rad、関節0.05 radの最大誤差を使用します。出力は元trace・初期状態・軌跡配列のSHA256、使用バージョン、比較結果を保存します。`--save-trajectories`で全配列も保存できます。比較時の初期状態ID、安定化の物理時間、行動数、サンプル物理時刻をそろえます。

収録結果は[validation_v2/README.md](validation_v2/README.md)を参照してください。固定入力のリプレイが一致しても、閉ループVLA成功率や全タスクの接触安定性を証明するものではありません。また収録行動時刻は50 ms格子に乗るので、任意の非整数周期の丸めは別途制御ログで確認します。新規評価は2 ms刻みを既定にして丸めの上限を抑えています。

旧結果の継続用`tools/run_multisuite_*.py`と`run_stage7_overlap_study.sh`は明示的に50 ms・zero_delta・legacy_after_stepを使用します。新方式は新しい出力先で同期RTTを測り直し、`run_benchmark`／`overlap_sweep`を使ってください。再開・校正照合は保持方式・先読み方式・環境刻みも検査し、旧結果との混在を拒否します。
