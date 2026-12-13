#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
WT=$(git rev-parse --show-toplevel)
BASE="$HOME/vla-reproduction"
export PYTHONPATH="$WT/openvla-oft:$WT/LIBERO" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export LIBERO_CONFIG_PATH="$BASE/h100-state/libero-config" HF_HOME="$BASE/h100-state/huggingface"
export GIT_OPTIONAL_LOCKS=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset MUJOCO_EGL_DEVICE_ID
exec "$BASE/.venv-libero-h100/bin/python" unified.py "$@"
