#!/usr/bin/env bash
set -euo pipefail
base="$HOME/vla-reproduction"
here="$(cd "$(dirname "$0")" && pwd)"
wt="$(cd "$here/../.." && pwd)"
unset MUJOCO_EGL_DEVICE_ID
export GIT_OPTIONAL_LOCKS=0
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=7
export PYTHONPATH="$wt/openvla-oft:$wt/LIBERO"
if [[ -e "$wt/repro/assets.lock.json" || -L "$wt/repro/assets.lock.json" ]]; then
  export LIBERO_CONFIG_PATH="$wt/.slim-runtime/libero-config"
  if [[ ! -f "$LIBERO_CONFIG_PATH/config.yaml" ]]; then
    # Diagnostics that cannot load the simulator still work on a clean clone.
    case "${1:-}" in
      p50_diag.py|step2_diag.py|object_diag.py|libero4_sweep.py|energy_sweep.py|go_sweep.py|sweep.py)
        allowed=false
        for arg in "$@"; do
          case "$arg" in --dry-run|--report) allowed=true ;; esac
        done
        "$allowed" || { echo "slim: missing local LIBERO config; run tools/h100/slim.py bind" >&2; exit 2; } ;;
      -m)
        [[ "${2:-}" = unittest ]] || { echo "slim: missing local LIBERO config" >&2; exit 2; } ;;
      p50_protocol.py|p50_report.py|step2_protocol.py|step2_report.py|slim_review.py|paper_protocol.py) ;;
      *) echo "slim: missing local LIBERO config; run tools/h100/slim.py bind" >&2; exit 2 ;;
    esac
  fi
else
  export LIBERO_CONFIG_PATH="$base/h100-state/libero-config"
fi
export HF_HOME="$base/h100-state/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$here"
exec "$base/.venv-libero-h100/bin/python" "$@"
