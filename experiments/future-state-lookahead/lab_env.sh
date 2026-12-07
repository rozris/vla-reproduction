# Source in Bash on the H100 server. No reservation or process is started here.
EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
WT=$(cd "$EXP/../.." && pwd -P)
BASE="$HOME/vla-reproduction"
RUNS="$BASE/h100-runs"
SIM="$BASE/.venv-libero-h100/bin/python"
REF="$RUNS/simple-study-20261204-021214"
TAIL="$RUNS/short-20261205-libero_spatial-study"
export HF_HOME="$BASE/h100-state/huggingface" LIBERO_CONFIG_PATH="$BASE/h100-state/libero-config"
export PYTHONPATH="$WT/openvla-oft:$WT/LIBERO"
export PATH="$BASE/simple-time-tools/ffmpeg-0.6.0/bin:$PATH"

future_dir() { printf '%s/future-v2-%s-%s-p%s-d%s\n' "$RUNS" "$1" "$2" "$3" "$4"; }

future_run() {
    local phase=$1 mode=$2 overlap=$3 delta=$4
    shift 4
    local -a gates=()
    if [[ $phase == study ]]; then
        gates=(--reviewed-smokes "$(future_dir smoke fifo 0 0)" "$(future_dir smoke fifo "$overlap" 0)" "$(future_dir smoke oracle "$overlap" 0)")
        if [[ $mode == gain_mismatch ]]; then gates+=("$(future_dir smoke "$mode" "$overlap" "$delta")"); fi
    fi
    "$SIM" "$EXP/run_future.py" --base "$BASE" --phase "$phase" --predictor "$mode" \
        --p "$overlap" --delta "$delta" --output "$(future_dir "$phase" "$mode" "$overlap" "$delta")" \
        --historical "$REF" "${gates[@]}" "$@"
}
