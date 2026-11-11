# Beyond LLM / Stage 5: observation mismatch diagnostics

The 2026-11-09 comparison reported simulator-state diff=0, image max diff=60,
and robot-observation max diff=0.000145. **Do not enable `on_request` in
production until the discrepancy is resolved**. The old `all_ticks` baseline
remains unchanged.

Root causes to distinguish:

- Baseline-to-baseline mismatch: non-deterministic image rendering or scene
  setup across separate environment instances.
- Baseline to `baseline_force`: forced update of **all** robosuite observables
  (camera *and* proprioception) changes sampled values/sampling phase.
- Baseline to `on_request`: Stage 5 camera observable enable/disable and
  force-update behavior taken together.
- Baseline to `camera_only_probe`: experimental force-update only camera
  observables (while copying non-camera values returned by `env.step`).

## Install

From your OpenVLA-OFT directory, merge the supplied ZIP so that
`beyond_eval/diagnose_observation_mismatch.py` exists. It only adds a
**new** diagnostic file; it does not modify existing evaluation code.

## Run

```bash
cd ~/vla-reproduction/openvla-oft
source ~/vla-reproduction/.venv-oft/bin/activate
export MUJOCO_GL=osmesa
python -m beyond_eval.diagnose_observation_mismatch \
  --suite libero_spatial --task-id 0 --trial 0 \
  --steps 20 --sample-every 4 --resolution 256
```

Please return `beyond_eval/results/observation_mismatch_*.json`.

This script runs five independent environments with identical dummy actions.
The camera-only probe directly invokes robosuite Observable.update(force=True),
which is a diagnostic test of the implementation hypothesis, **not a validated
method suitable for production evaluation**.

### Interpret

| comparison | meaning |
|---|---|
| `baseline_b` non-zero | even the unchanged pipeline is non-deterministic |
| `baseline_force` differs | forced resampling produces a different result |
| `on_request` differs | reproduces the observed failure |
| `camera_only_probe` better | updating non-camera observables was at least part of the issue |
| camera-only still differs | investigate render-time sampling phase and camera reset semantics |

All comparisons are at the same simulated step; a zero MuJoCo state delta
does not prove that sensor history and observations are equal.
