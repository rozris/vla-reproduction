# コードから理解するVLA閉ループ評価

この資料は `d1a5db3` を基にした現行v2を説明する。原著未公開コードの説明ではない。まず[ルートREADME](../../../README.md)と[実行手順](H100_SETUP_JA.md)を読み、以下の相対リンクで実装へ進む。

## 1. ディレクトリと入口

| 場所 | 役割・最初に読む関数 |
|---|---|
| [run_benchmark.py](../../beyond_eval/run_benchmark.py) | CLI `options()`／`main()`。workerを選び、suite・task・trialを回しCSVとconfigurationを保存 |
| [mujoco_controller.py](../../beyond_eval/mujoco_controller.py) | `EpisodeSettings`／`run_episode()`。timelineに応じてcontrollerへ委譲 |
| [environment.py](../../beyond_eval/environment.py) | `create_libero_env()`。BDDL／画像解像度／control_freq、MuJoCo dtとの整数倍を検査 |
| [virtual_controller.py](../../beyond_eval/virtual_controller.py) | `run_episode_virtual()`／`_run_episode_virtual_impl()`。実測推論を仮想時間へ置く中心処理 |
| [virtual_timebase.py](../../beyond_eval/virtual_timebase.py) | `VirtualControlClock`、`VirtualReadyEvent`、`schedule_prediction()`、`native_sensor_phase_s()` |
| [action_queue.py](../../beyond_eval/action_queue.py) | `Command`／`ActionQueue`。chunk保持、先読み、受信とinstallとpop |
| [observation_sampling.py](../../beyond_eval/observation_sampling.py) | `CameraSampler`／`Snapshot`。native画像とセンサー位相を管理 |
| [actuation.py](../../beyond_eval/actuation.py) | `step_with_hold()`。OSC目標保持と物理step |
| [controller_io.py](../../beyond_eval/controller_io.py) | `prepare_observation()`／`process_action()`。remoteとlocalの境界 |
| [serving/](../../beyond_eval/serving/) | registry、protocol、client、server、各モデルadapter |
| [metrics.py](../../beyond_eval/metrics.py) | `summarize_episodes()`／`successful_task_mean()`。task等重みの集計 |
| [verify_virtual_timing.py](../../beyond_eval/verify_virtual_timing.py) | `check()`。CSVの時刻・因果・行動数整合性 |
| [tools/h100](../../../tools/h100/) | setup、OFT server、runtime／precision検査、1タスクwrapper |
| [LIBERO](../../../LIBERO/) | benchmark、BDDL、assets、init_files。学習datasetの全取得は評価に不要 |

OFTモデルの本体は `prismatic/`、公式評価helperは `experiments/robot/`。venvはPython依存、Git worktreeはsource、HF snapshotは重み、run directoryは設定・結果を持つ。これらを同じものとして扱わない。

主な入口は次の3つ。

1. `tools/h100/serve_oft.py`：既存manifestからモデルをロード。通常はWebSocket待受、`--load-only` なら検査後終了。
2. `tools/h100/run_one_task.py`：まずコマンド計画を表示。`--execute` で既存 `run_benchmark` を1task／1trialとして呼ぶ。
3. `python -m beyond_eval.run_benchmark`：suite・task集合を指定できる共通CLI。remoteは `--model`／`--policy-url` を指定。BF16にしたい場合、4bit固定の旧local経路を使わない。

## 2. LIBERO初期化とObservation

`run_benchmark.main()` が `benchmark.get_benchmark_dict()[suite]()` からsuite、`get_task()` と `get_task_init_states()` からtaskと初期stateを得る。`create_libero_env()` はBDDLパスを組み、OffScreenRenderEnvを作る。env seedは公式規約と同じ0。trialごとのinit stateと、モデル／試行seedは別の情報である。

controllerは `env.reset()`、`env.set_init_state()` を行い、安定化stepを実行する。省略時の安定化は500ms。モデルwarmup inferenceも行うが、仮想エピソードとRTT集計の対象には入れない。

native observationの共通入力は、外部画像 `agentview_image`、手先画像 `robot0_eye_in_hand_image`、`robot0_eef_pos`、xyzw順 `robot0_eef_quat`、`robot0_gripper_qpos`。画像はuint8 HWC RGB、stateは3／4／2要素。`protocol.validate_observation()` が形状・有限値・quaternion normを検査する。

`CameraSampler` の `native_on_request` は必要なcontrol境界にnative観測が得られるようsamplingを制御する。`all_ticks` は毎tick描画。`on_request` は確認済みのセンサー位相不整合がありvirtual_eventでは拒否する。観測時刻はrequest時刻と同一と仮定せず、native_sensor_phaseを差し引いた時刻を保存する。

remoteの `controller_io.prepare_observation()` はraw observationを渡し、前処理をsim側で重複しない。モデル側の画像回転・crop・正規化は[4モデル契約](MULTI_MODEL_SERVER_JA.md)を参照。

## 3. Policy ServerとOFT推論

[`RemoteInferenceWorker`](../../beyond_eval/serving/client.py) は接続時にmodel／suite／chunk／action convention／protocol versionを照合する。`submit()` は観測のcopyとrequest IDを作り、単一worker threadで送受信する。別nodeの壁時計を引き算しない。

[`make_handler()`](../../beyond_eval/serving/server.py) はbatch1のlock内でbackend.predictを実行し、GPU synchronizeを含むpredict全体の時間を返す。NPZはlosslessでpickleを使わない。応答の `(K,7)`・有限値・gripper範囲・request IDをclientでも検査する。

OFT [`OpenVLA`](../../beyond_eval/serving/backends.py) は公式 [`initialize_model()`](../../experiments/robot/libero/run_libero_eval.py) を再利用する。VLA、L1 Action Head、Proprio Projector、processorをロードしevalへ置く。`predict()` は公式prepare_observation → get_action → process_actionを呼び、8行のactionを返す。

[`get_vla_action()`](../../experiments/robot/openvla_utils.py) は指示文、2画像、8D proprioを準備し、`vla.predict_action()` とL1 headを使う。processorの浮動tensorとhead／projectorはBF16指定。ただし4bit VLAと非量子化VLAは別の精度条件。[精度監査](OFT_PRECISION_JA.md)で実際のparam／buffer／quantizationと実行境界を見る。

## 4. 仮想時間：hostで終わっても仮想readyまでは使えない

```mermaid
sequenceDiagram
    participant C as Virtual controller
    participant P as Policy server
    participant Q as ActionQueue
    participant E as MuJoCo
    C->>Q: wants_request / mark_requested
    C->>P: raw observation and task
    Note over C,E: GPU推論の間は仮想物理を進めない
    P-->>C: K actions and measured inference time
    C->>C: schedule_prediction with measured pipeline time
    loop env tick until virtual ready
        C->>E: step with policy action or hold
        E-->>C: observation and task done
    end
    C->>Q: complete when VirtualReadyEvent is due
    Note over C,Q: 旧chunkが残ればpendingに置く
    C->>Q: pop at control deadline
    C->>E: apply action, then continue physics
```

`submit_prediction()` は `worker.submit(...).result()` を待つ。したがってhost上では推論とenv.stepが実並行していない。準備・worker・通信を含むpipelineの実測wall durationを `schedule_prediction()` へ渡して、仮想future eventにする。

秒単位で、観測sample時刻s、要求時刻r、sensor latency L、実測pipeline時間P、追加transport時間Tなら：

```text
available = max(r, s + L)
ready = available + P + T
```

env.stepの計算にhostで何秒かかっても、その計算時間をreadyや仮想物理時間へ加算しない。native観測の生成位相と設定したsensor latencyを扱うため、readyは単なるrequest＋GPU kernel時間ではない。WebSocket時のPにはserialization／通信／応答処理も含まれる。

仮想時刻は `physics_steps * env.control_timestep`。実hostで計算済みの結果でも、readyへ到達するまでqueueへ渡さない。receiptはenv tickへ量子化される。receipt、実際のchunk install、最初のaction適用は別々に記録する。

## 5. Chunk・同期・非同期・Overlap

`ActionQueue.queue` はdeque、`pending` は早く返ってきた次chunk、`request_outstanding` は未受信の要求。古いchunkの未実行actionを勝手に捨てて置換しない。`complete()` は旧chunkが残ればpendingへ、空なら `_install()`。`pop()` は空のqueueへpendingをinstallしてから1actionを取り出す。

- 同期：queueが空になってから要求する。
- 非同期：残数が `m=max(1,ceil(K*p))` 以下なら先読みする。1chunkにつき先読み1回、同時outstandingは最大1件。
- `boundary_before_dispatch`：control境界で、これから実行する旧actionも残数に含めて判定してからpopする。
- 旧 `legacy_after_step`：env.step後の先読み。観測時刻・余裕時間が異なるので現行と混同しない。

K8ならp=.10でm1、.25でm2、.50でm4。Overlapは「推論が実際にその割合だけ隠れる」という保証ではなく、要求する残数の設定である。推論が遅ければqueueが空になりhold-stallが増える。

## 6. 50ms周期、2ms tick、保持方式

`VirtualControlClock` のdeadlineでactionをdispatchする。period50msとenv2msなら25tickに1回が名目上のcontrol機会で、その間も物理を進める。50msはVLAを必ず50msごとに呼ぶ意味ではない。chunk再要求と物理tickも別である。

| hold | 実装上の意味 |
|---|---|
| hold_target | `step_with_hold()` がそのstepのOSC `set_goal` だけ抑制。既存目標・補間器を保持し、controller torque計算とgripper処理は続く |
| zero_delta | xyz／回転deltaを0として新しい目標を現在姿勢に設定。元の未到達目標保持とは異なる |
| repeat_last | 最後の処理済みdeltaを再適用。移動量が積み重なり得るので比較用ablation |

`hold_between` はcontrol機会の間、`hold_stall` はcontrol機会にpolicy actionがない場合。hold_targetは単一armのRobosuite1.4 OSCを対象とし、未初期化／別controllerを拒否する。reset後安定化の初回は目標を初期化する。

## 7. Action Stalenessと指標

policy actionのstalenessは `(virtual_action_apply_s - virtual_captured_at_s)*1000` ms。同じchunk内でも後のactionほど古くなる。`prediction_to_execution_ms` はreadyから適用までで、stalenessとは違う。holdのstalenessはpolicy観測由来でないため空欄にする。

LIBEROのdoneをtask成功として扱い、別途robosuite側horizon終了を失敗・truncationとして記録する。予算終了を成功にしない。`managed_episode_horizon()` は必要な予算を満たすhorizonを一時設定し、終了後に戻す。env budgetは物理tick数、control budgetはdispatch機会数で、異なる上限条件である。

[`summarize_episodes()`](../../beyond_eval/metrics.py) はtaskごとの成功率を平均し、taskを等重みにする。成功時間は成功試行をtask内で平均してから成功task間で平均する。成功0のtaskを0秒にせず、zero_success_tasksとcoverageを併記する。

| 指標 | 意味 |
|---|---|
| virtual_task_sec | 成功時の仮想完了時間。失敗時は空欄 |
| virtual_episode_sec／simulation_sec | 実際に進めた仮想物理時間 |
| host_wall_sec | ホストでのエピソード実行時間。virtual_task_secと混ぜない |
| mean_env_step_ms／physics_compute_wall_sec | env.stepのhost処理コスト |
| inference_ms／virtual_inference_pipeline_ms | server predict時間と、virtual readyに使用するpipeline時間を区別 |
| real_time_factor | 仮想進行時間／host実行時間。実ロボットの速度ではない |
| missed_physics_deadlines | virtual_eventでは非適用。空欄＋applicable=falseを0へ補完しない |

## 8. ログ・監査・未再現部分

`configuration.json` に全設定とpolicy metadata、`episodes.csv` に試行結果、`inference_requests.csv` にsample／request／receipt／ready／install、`action_trace.csv` にdispatch／request ID／staleness／holdを残す。[verify_virtual_timing.check()](../../beyond_eval/verify_virtual_timing.py) は因果関係・時間加算・tick量子化・action数を検査する。wrapperはtask等重みsummaryも生成する。

[calibration.load_sync_calibration()](../../beyond_eval/calibration.py) は同期runからepisode最大RTTを求め、その平均を校正値にする。全requestの単純平均や最大1件とは違う。Eq.5の周期は `1.5*RTTmax/ceil(K*p)`。固定50ms比較とは別実験で、server再起動・model／precision／transport変更後は流用しない。

監査passはログ内部の整合性を示すが、学習済みpolicyの成功率、原論文との同一性、実GPU・物理の同時実行性能を保証しない。実ネットワーク混雑・GPU／renderの同時競合、実ロボット制御、原著非公開実装、torch.compile／max-autotuneは追加再現していない。legacy timelineもあるが、remote policyは現在virtual_eventに限定される。

旧4070 SUPERのzero_delta／legacy時刻と、現行v2の保持・先読み・tick・budget・精度・モデル・通信を揃えずにGPU差と呼ばない。未記録値はnull／空欄とし、比較の限界を結果と一緒に保存する。
