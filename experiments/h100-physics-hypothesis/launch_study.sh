#!/usr/bin/env bash
# Run one phase, or the complete sequential measured/compile evaluation series.
set -euo pipefail

PHASE="${1:-}"
case "$PHASE" in
  all|measured|spatial|compile-smoke|compile) ;;
  *)
    printf 'Usage: H100_GPU_AUTHORIZED=YES GPU=0 bash %s {all|measured|spatial|compile-smoke|compile}\n' "$0" >&2
    exit 2
    ;;
esac
if [[ "${H100_GPU_AUTHORIZED:-}" != YES ]]; then
  printf 'Set H100_GPU_AUTHORIZED=YES after confirming the assigned GPU.\n' >&2
  exit 2
fi

if [[ "$PHASE" == all ]]; then
  for NEXT_PHASE in measured spatial compile-smoke compile; do
    bash "$0" "$NEXT_PHASE"
  done
  exit 0
fi

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SOURCE="$(git -C "$HERE" rev-parse --show-toplevel)"
RUNNER_SHA="$(git -C "$SOURCE" rev-parse HEAD)"
BASE="${BASE:-$HOME/vla-reproduction}"
GPU="${GPU:-0}"
WORK="$BASE/stage-e-next-${RUNNER_SHA:0:12}"
FEATURE="$WORK/feature"
EVAL="$WORK/eval"
FEATURE_SHA=f2736064dc7266d1e805b8567661f8ec932073aa
EVAL_SHA=d1a5db35551d73de2f4b147588d287c25998fe11

if [[ -n "$(git -C "$SOURCE" status --porcelain --untracked-files=no)" ]]; then
  printf 'Stage E checkout has tracked edits. Use a clean detached worktree.\n' >&2
  exit 2
fi
mkdir -p "$WORK" "$BASE/h100-runs"
if [[ ! -e "$FEATURE" ]]; then
  git -C "$SOURCE" worktree add --detach "$FEATURE" "$FEATURE_SHA"
fi
if [[ ! -e "$EVAL" ]]; then
  git -C "$SOURCE" worktree add --detach "$EVAL" "$EVAL_SHA"
fi

TASKS=1
TRIALS=10
COMPILE=off
ENERGY=off
PYTHON=python3
case "$PHASE" in
  spatial) TASKS=10 ;;
  compile-smoke) TRIALS=1; COMPILE=max-autotune; ENERGY=on ;;
  compile) TASKS=10; COMPILE=max-autotune; ENERGY=on ;;
esac

if [[ "$ENERGY" == on ]]; then
  MONITOR_ENV="$WORK/monitor-env"
  if [[ ! -x "$MONITOR_ENV/bin/python" ]]; then
    python3 -m venv "$MONITOR_ENV"
  fi
  PYTHON="$MONITOR_ENV/bin/python"
  "$PYTHON" -m pip install --disable-pip-version-check --no-deps --only-binary=:all: \
    --require-hashes -r "$FEATURE/experiments/h100-4patterns/requirements-energy.txt"
  "$PYTHON" -m pip check
  COMPILE_CACHE="$(mktemp -d "${TMPDIR:-/tmp}/stage-e-compile-${USER}-XXXXXX")"
  export TORCHINDUCTOR_CACHE_DIR="$COMPILE_CACHE/inductor"
  export TRITON_CACHE_DIR="$COMPILE_CACHE/triton"
fi

OUT="$BASE/h100-runs/stage-e-$PHASE-$(date +%Y%m%d-%H%M%S)-$$"
ARGS=(--feature-dir "$FEATURE" --repo "$EVAL" --base-directory "$BASE"
      --gpu "$GPU" --gpu-authorized --skip-gpu-idle-window
      --tasks "$TASKS" --trials "$TRIALS" --calibration-trials "$TRIALS"
      --modes continuous2,fixed2_50,native50 --period-source eq5 --latency measured
      --compile-mode "$COMPILE" --nvml-energy "$ENERGY" --episode-energy "$ENERGY"
      --hold-stall zero_delta --stall-physics advance --budget control --max-steps 220)

"$PYTHON" "$HERE/run_physics_study.py" "${ARGS[@]}" --preflight
"$PYTHON" "$HERE/run_physics_study.py" "${ARGS[@]}" --dry-run
printf 'PHASE=%s\nOUT=%s\nLOG=%s.runner.log\n' "$PHASE" "$OUT" "$OUT"
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u "$HERE/run_physics_study.py" \
  "${ARGS[@]}" --output-dir "$OUT" 2>&1 | tee "$OUT.runner.log"
