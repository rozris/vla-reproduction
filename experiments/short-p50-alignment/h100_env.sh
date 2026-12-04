# Source from Bash on the lab server. Paths only; sourcing does not start a run.
EXP=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
WT=$(cd -- "$EXP/../.." && pwd -P)
BASE="$HOME/vla-reproduction"
STATE="$BASE/h100-state"
RUNS="$BASE/h100-runs"
OLD="$BASE/simple-time-ded5a498b6af"
SIM="$BASE/.venv-libero-h100/bin/python"
MOD="$BASE/.venv-oft-h100/bin/python"
ORIGINAL="$RUNS/simple-study-20261204-021214"
EXTENSION="$RUNS/simple-spatial-p50-remaining-20261205"
export LIBERO_CONFIG_PATH="$STATE/libero-config" HF_HOME="$STATE/huggingface"
export PYTHONPATH="$WT/openvla-oft:$WT/LIBERO"
export PATH="$BASE/simple-time-tools/ffmpeg-0.6.0/bin:$PATH"

short_run_dir() {
    printf '%s/short-20261205-%s-%s\n' "$RUNS" "$1" "$2"
}

short_run() {
    local suite=$1 phase=$2 manifest pin_file sha
    shift 2
    local -a opts=()
    manifest="$STATE/${suite#libero_}-checkpoint-01.json"
    pin_file="$manifest.short-p50.sha256"
    if [[ $suite != libero_spatial && -f $pin_file ]]; then
        read -r sha _ < "$pin_file" || return 1
        opts+=(--manifest-sha256 "$sha")
    fi
    if [[ $phase == study ]]; then
        opts+=(--smoke-run "$(short_run_dir "$suite" smoke)")
    fi
    "$SIM" "$EXP/launch.py" --base "$BASE" --suite "$suite" --phase "$phase" \
        --manifest "$manifest" --output "$(short_run_dir "$suite" "$phase")" "${opts[@]}" "$@"
}
