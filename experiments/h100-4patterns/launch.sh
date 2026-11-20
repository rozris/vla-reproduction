#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${H100_GPU_AUTHORIZED:-}" != "YES" ]]; then
  echo "STOP: lab GPU allocation approval required" >&2
  exit 2
fi
exec python3 -u "$HERE/run_sweep.py" --gpu "${GPU_INDEX:-0}" --tasks "${TASKS:-10}" --trials "${TRIALS:-5}"
