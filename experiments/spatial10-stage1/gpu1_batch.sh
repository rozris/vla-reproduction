#!/usr/bin/env bash
# This wrapper has no GPU0 launch path. Never infer consent from a free GPU.
set -euo pipefail
cd "$(dirname "$0")"
BASE="$HOME/vla-reproduction"
WT=$(git rev-parse --show-toplevel)
SIM="$BASE/.venv-libero-h100/bin/python"
export PYTHONPATH="$WT/openvla-oft:$WT/LIBERO" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export LIBERO_CONFIG_PATH="$BASE/h100-state/libero-config" HF_HOME="$BASE/h100-state/huggingface"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset MUJOCO_EGL_DEVICE_ID
SHA=$(git rev-parse HEAD)
case "${1:-}" in
    new)
        "$SIM" -m unittest -q test_alignment_design test_pi_batch test_pi_device test_egl_nv test_unattended
        D=$("$SIM" pi_batch.py new)
        printf '%s\n' "$SHA" > "$D/gpu1-revision"
        printf 'D=%q\n' "$D"
        exec "$SIM" pi_batch.py preflight "$D"
        ;;
    identify|render|import-h10|auto|resume-auto|run|status|stop|resume|report|preflight) op=$1; shift ;;
    *) echo 'usage: bash gpu1_batch.sh new | {preflight,status,auto,resume-auto,run,stop,resume,report} [D] [--parts h10,h12,future] [--retune-h10]' >&2; exit 2 ;;
esac
if [[ $# -gt 0 && $1 != --* ]]; then
    D=$1
    shift
else
    shopt -s nullglob
    candidates=()
    for file in "$BASE"/h100-runs/pi-k8-*/gpu1-revision; do
        if [[ $(cat "$file") == "$SHA" ]]; then candidates+=("${file%/*}"); fi
    done
    if (( ${#candidates[@]} != 1 )); then
        printf 'Specify one run directory explicitly. Candidates: %s\n' "${candidates[*]}" >&2
        exit 2
    fi
    D=${candidates[0]}
fi
[[ $(cat "$D/gpu1-revision") == "$SHA" && $(realpath "$D") == "$BASE"/h100-runs/pi-k8-* ]]
echo "D=$D SHA=$SHA"
case "$op" in
    identify|render) exec "$SIM" egl_check.py "$op" "$D" ;;
    import-h10) exec "$SIM" import_h10.py "$D" ;;
    stop) touch "$D/STOP"; exit ;;
    status|report|preflight) exec "$SIM" pi_batch.py "$op" "$D" ;;
esac
args=()
while (( $# )); do
    case "$1" in
        --deadline|--bytes|--reserve) args+=("$1" "${2:?value}"); shift 2 ;;
        --parts) args+=("$1" "${2:?parts}"); shift 2 ;;
        --retune-h10|--recheck-h10) args+=("$1"); shift ;;
        *) echo "Unexpected argument: $1" >&2; exit 2 ;;
    esac
done
if [[ ( "$op" == resume || "$op" == resume-auto ) && -f "$D/STOP" ]]; then
    ( flock -n 9 || exit 1; mv -n "$D/STOP" "$D/STOP.$(date +%s%N)" ) 9>>"$D/runner.lock"
fi
[[ ! -e "$D/STOP" ]] || { echo 'STOP set; use resume after shutdown'; exit 1; }
GPU_UUID=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader,nounits)
printf 'Physical GPU1 %s\n' "$GPU_UUID"
if [[ "$op" == auto || "$op" == resume-auto ]]; then
    if [[ "$op" == resume-auto ]]; then test -f "$D/unattended.json"; fi
    exec "$SIM" pi_batch.py run "$D" --unattended --gpu-index 1 --gpu-uuid "$GPU_UUID" "${args[@]}"
fi
read -rp 'Approved seconds remaining (allow shutdown margin): ' SEC
read -rp 'Approved total run bytes: ' CAP
read -rp 'Minimum free bytes: ' FREE
exec "$SIM" pi_batch.py run "$D" --gpu-index 1 --gpu-uuid "$GPU_UUID" \
    --seconds "$SEC" --bytes "$CAP" --reserve "$FREE" "${args[@]}"
