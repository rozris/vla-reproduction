#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
wt="$(cd "$here/../.." && pwd)"
base="$HOME/vla-reproduction"
unset MUJOCO_EGL_DEVICE_ID
export CUDA_VISIBLE_DEVICES='' GIT_OPTIONAL_LOCKS=0 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=7
export PYTHONPATH="$wt/openvla-oft:$wt/LIBERO"
export LIBERO_CONFIG_PATH="$wt/.slim-runtime/libero-config"
export HF_HOME="$base/h100-state/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python="$base/.venv-libero-h100/bin/python"
if [[ ! -x "$python" ]]; then python=python3; fi
exec "$python" -B "$here/vla_cli.py" "$@"
