#!/usr/bin/env bash
set -euo pipefail
base="$HOME/vla-reproduction"
here="$(cd "$(dirname "$0")" && pwd)"
wt="$(cd "$here/../.." && pwd)"
unset MUJOCO_EGL_DEVICE_ID
export GIT_OPTIONAL_LOCKS=0
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=7
export PYTHONPATH="$wt/openvla-oft:$wt/LIBERO" LIBERO_CONFIG_PATH="$base/h100-state/libero-config"
export HF_HOME="$base/h100-state/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$here"
exec "$base/.venv-libero-h100/bin/python" "$@"
