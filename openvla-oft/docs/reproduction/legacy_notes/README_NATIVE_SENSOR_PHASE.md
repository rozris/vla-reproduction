# Beyond LLM — native sensor-phase camera experiment (2026-11-09)

## Motivation and evidence

In `sensor_phase_20261109_150332.json` (LIBERO-Spatial task 0, 256px, MuJoCo step 0.002 s, robosuite control step 0.050 s), the two cameras and several proprioceptive sensors are read at **2.000 ms before** each `env.step()` return. A subsequent `_get_observations(force_update=True)` runs them **at the end of the step**, producing small but nonzero image/proprio differences without changing physical state. The earlier `on_request` uses exactly that forced post-step read and failed the equivalence check.

## New experimental mode `native_on_request`

- Existing `all_ticks` stays the baseline. Existing `on_request` stays as a legacy *non-equivalent* comparison.
- **No extra `_get_observations(force_update=True)`**: take the observation returned by the normal `env.step()` when a new request is due.
- Keep each camera `Observable` continuously enabled so robosuite's sampling clock is **not reset**. This is important: `Observable.set_enabled()` calls `reset()` in robosuite 1.4.1.
- During non-request steps, the camera `_sensor` callable is replaced by a proxy returning a cached blank image of the same shape/dtype; during a request step the proxy delegates to the original sensor. The original sensor is restored in `CameraSampler.close()`, including after errors caught by the controller's `finally` block.
- The simulation still calls `env.step()` at the original frequency, applies the same actions, and reads noncamera/proprio observables normally.
- This relies on private robosuite `_sensor` internals. It is experimental until validated with the exact installed robosuite + LIBERO code, not an asserted implementation of the original Beyond LLM authors.
- `mean_camera_refresh_ms` reports *post-step* refresh time. It will be zero for `native_on_request` because camera work occurs **inside** `env.step()`; compare `mean_env_step_ms` / real-time factor instead.

## Apply patch (WSL)

Back up modified files first. Extract this ZIP at the root `~/vla-reproduction/openvla-oft`, keeping the directory structure `beyond_eval/...` and `overlap_sweep.py`.

```bash
cd ~/vla-reproduction/openvla-oft
source ~/vla-reproduction/.venv-oft/bin/activate
export MUJOCO_GL=osmesa
python -m unittest discover -s beyond_eval/tests -v
```

### Stage A — verify same observation, **no VLA model**

```bash
python -m beyond_eval.verify_observation_equivalence \
  --suite libero_spatial --task-id 0 --trial 0 \
  --steps 20 --sample-every 4 --resolution 256 \
  --optimized-mode native_on_request
```

The script writes an `observation_equivalence_*.json`. Pass only if all of the following hold: simulation state difference <= 1e-7, image max channel difference <= 1 (8-bit), robot observation max diff <= 1e-7, no missing keys. More stringent (zero diff) is ideal. If fail, **do not** use native_on_request for production evaluation; share the JSON and keep `all_ticks`.

Even a dummy-action pass does not guarantee real-policy equivalence: then repeat with several tasks / initial states and comparable action traces.

### Stage B — one timed Pilot **only if Stage A passes**

```bash
python -m beyond_eval.run_benchmark \
  --mode sync --timeline wall_continuous \
  --observation-mode native_on_request \
  --task-id 0 --trials 1 --max-steps 30 \
  --control-period-ms 300 --no-save-video \
  --output-dir beyond_eval/results/native_phase_pilot
```

Compare with same-seed `all_ticks` baseline; sync 30-step pilot is only a scheduling smoke test and cannot verify success rate or the Beyond LLM overlap trend. No change to fixed hardware or policy checkpoint.

## Files in patch

- `beyond_eval/observation_sampling.py`
- `beyond_eval/mujoco_controller.py`
- `beyond_eval/verify_observation_equivalence.py`
- `beyond_eval/run_benchmark.py`
- `overlap_sweep.py`
- `beyond_eval/tests/test_native_camera_sampling.py`
- `beyond_eval/tests/test_camera_controller_integration.py`

## Validation before sending

Syntax compilation passed. 25 Python unit tests passed using a fake environment (no actual LIBERO/MuJoCo runtime). Real-hardware sensor equivalence is still **unverified**.
