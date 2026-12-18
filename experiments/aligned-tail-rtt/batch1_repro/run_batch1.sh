#!/usr/bin/env bash
# Safe, gated H100 Batch 1 orchestrator for vla-v2-2ad0cb1 (calc-server-01).
# Never modifies existing campaign directories or worktrees.
# Holds downstream campaigns automatically if upstream calibration/audit fails.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
CFG_DIR="$HERE/configs"

# Default H100 paths (override via env vars if needed)
BASE="${VLA_BASE:-$HOME/vla-reproduction}"
WT="${VLA_WT:-$BASE/vla-v2-2ad0cb1}"
VLA="$WT/experiments/aligned-tail-rtt/vla.sh"
RUNS="${VLA_RUNS:-$BASE/h100-runs}"
ASSETS="${VLA_ASSETS:-$RUNS/energy-c3db43ed8d9e-gpu1/assets.json}"
LONG_CAL_RUN="${VLA_LONG_CAL_RUN:-$RUNS/obs-step2-2ad0cb1-1300}"

# Fixed, unique write-once campaign directories for Batch 1
DIR_A0="$RUNS/obs-step2-2ad0cb1-1300"
DIR_ALL="$RUNS/batch1-unified-all-2000"
DIR_ALL_FULL="$RUNS/batch1-unified-all-2200"
DIR_B2="$RUNS/batch1-b2-short-p25-900"
DIR_B1="$RUNS/batch1-b1-long-round-400"
DIR_B1_FULL="$RUNS/batch1-b1-long-round-600"
DIR_B3="$RUNS/batch1-b3-short-rtt-p10p50-600"
DIR_C2="$RUNS/batch1-c2-long-4090period-60"
DIR_C2_CTRL="$RUNS/batch1-c2-long-h100ctrl-60"

dir_for() {
  case "$1" in
    a0)       echo "$DIR_A0" ;;
    all)      echo "$DIR_ALL" ;;
    all-full) echo "$DIR_ALL_FULL" ;;
    b2)       echo "$DIR_B2" ;;
    b1)       echo "$DIR_B1" ;;
    b1-full)  echo "$DIR_B1_FULL" ;;
    b3)       echo "$DIR_B3" ;;
    c2)       echo "$DIR_C2" ;;
    c2-ctrl)  echo "$DIR_C2_CTRL" ;;
    *) echo "Unknown target: $1 (use a0|all|all-full|b2|b1|b1-full|b3|c2|c2-ctrl)" >&2; exit 2 ;;
  esac
}

require_clean_upstream() {
  local upstream="$1"
  local name="$2"
  if [[ ! -f "$upstream/resolved.json" ]]; then
    echo "HOLD: Upstream $name has no sealed resolved.json at $upstream/resolved.json" >&2
    exit 1
  fi
  echo "==> Auditing upstream $name ($upstream) before planning downstream..."
  "$VLA" audit --plan "$upstream" --require-complete >/dev/null
  echo "==> Upstream $name passed --require-complete."
}

cmd="${1:-help}"
shift || true

case "$cmd" in
  doctor)
    "$VLA" doctor --assets "$ASSETS" --energy
    ;;

  a0-status)
    "$VLA" status --plan "$DIR_A0"
    ;;

  a0-export)
    "$VLA" audit --plan "$DIR_A0" --require-complete
    out="$RUNS/obs-step2-2ad0cb1-1300-report.tar.gz"
    "$VLA" export --plan "$DIR_A0" --out "$out"
    (cd "$RUNS" && sha256sum "$(basename "$out")" > "$(basename "$out").sha256")
    ls -lh "$out" "$out.sha256"
    ;;

  plan-all)
    "$VLA" plan \
      --config "$CFG_DIR/batch1_unified_all.json" \
      --assets "$ASSETS" \
      --out "$DIR_ALL" "$@"
    ;;

  plan-all-full)
    "$VLA" plan \
      --config "$CFG_DIR/batch1_unified_all_with_halfup.json" \
      --assets "$ASSETS" \
      --out "$DIR_ALL_FULL" "$@"
    ;;

  plan-b2)
    "$VLA" plan \
      --config "$CFG_DIR/b2_short_p25.json" \
      --assets "$ASSETS" \
      --out "$DIR_B2" "$@"
    ;;

  plan-b1)
    require_clean_upstream "$LONG_CAL_RUN" "Long calibration ($LONG_CAL_RUN)"
    "$VLA" plan \
      --config "$CFG_DIR/b1_long_round.json" \
      --rtt-file "$LONG_CAL_RUN/resolved.json" \
      --assets "$ASSETS" \
      --out "$DIR_B1" "$@"
    ;;

  plan-b1-full)
    require_clean_upstream "$LONG_CAL_RUN" "Long calibration ($LONG_CAL_RUN)"
    "$VLA" plan \
      --config "$CFG_DIR/b1_long_round_with_halfup.json" \
      --rtt-file "$LONG_CAL_RUN/resolved.json" \
      --assets "$ASSETS" \
      --out "$DIR_B1_FULL" "$@"
    ;;

  plan-b3)
    require_clean_upstream "$DIR_B2" "B2 Short 25% ($DIR_B2)"
    "$VLA" plan \
      --config "$CFG_DIR/b3_short_rtt_p10p50.json" \
      --rtt-file "$DIR_B2/resolved.json" \
      --assets "$ASSETS" \
      --out "$DIR_B3" "$@"
    ;;

  plan-c2)
    "$VLA" plan \
      --config "$CFG_DIR/c2_long_4090period.json" \
      --assets "$ASSETS" \
      --out "$DIR_C2" "$@"
    ;;

  plan-c2-ctrl)
    require_clean_upstream "$LONG_CAL_RUN" "Long calibration ($LONG_CAL_RUN)"
    "$VLA" plan \
      --config "$CFG_DIR/c2_long_h100ctrl.json" \
      --rtt-file "$LONG_CAL_RUN/resolved.json" \
      --assets "$ASSETS" \
      --out "$DIR_C2_CTRL" "$@"
    ;;

  smoke)
    target="${1:?Specify target: all|all-full|b2|b1|b1-full|b3|c2|c2-ctrl}"
    shift
    "$VLA" smoke --plan "$(dir_for "$target")" "$@"
    ;;

  run)
    target="${1:?Specify target: all|all-full|b2|b1|b1-full|b3|c2|c2-ctrl}"
    shift
    "$VLA" run --plan "$(dir_for "$target")" "$@"
    ;;

  status)
    target="${1:?Specify target: a0|all|all-full|b2|b1|b1-full|b3|c2|c2-ctrl}"
    "$VLA" status --plan "$(dir_for "$target")"
    ;;

  export)
    target="${1:?Specify target: a0|all|all-full|b2|b1|b1-full|b3|c2|c2-ctrl}"
    d="$(dir_for "$target")"
    "$VLA" audit --plan "$d" --require-complete
    out="$RUNS/$(basename "$d")-report.tar.gz"
    "$VLA" export --plan "$d" --out "$out"
    (cd "$RUNS" && sha256sum "$(basename "$out")" > "$(basename "$out").sha256")
    ls -lh "$out" "$out.sha256"
    ;;

  help|*)
    cat <<'USAGE'
Usage: run_batch1.sh <command> [args]

Stage 1 (A0):
  doctor                  Verify H100 environment, asset ledger, and NVML energy
  a0-status               Check obs-step2-2ad0cb1-1300 coverage
  a0-export               Audit & export obs-step2-2ad0cb1-1300-report.tar.gz + sha256

Stage 2 (Unified Batch 1 Plans — single smoke + single run, vla2 unmodified):
  plan-all                Unified B2(600) + B3(600) + B1 floor/ceil(400) + auto sync(400) = 2,000
  plan-all-full           Same as plan-all plus Long 10/50% half_up with energy = 2,200

Stage 2 (Individual Plans — optional):
  plan-b2                 Short 3 suites x 25% (rtt_drop_fifo, tail_b) + auto sync (900)
  plan-b1                 Long 10/50% (floor, ceil) reusing Long resolved.json (400)
  plan-b1-full            Long 10/50% (floor, half_up, ceil) reusing Long resolved.json (600)
  plan-b3                 Short 3 suites x 10/50% (rtt_drop_fifo) reusing B2 resolved.json (600)
  plan-c2                 Long tasks 0,6 x 10/25/50% RTX 4090 exact Table 7 periods (60)
  plan-c2-ctrl            Optional Long tasks 0,6 x 10/25/50% H100 period energy control (60)

Execution & Retrieval (separate interactive approvals per campaign):
  smoke <target>          Run smoke gate (e.g. smoke all --load serial,dual)
  run <target> [--resume] Run main campaign (e.g. run all)
  status <target>         Read-only coverage check
  export <target>         Audit --require-complete, export report.tar.gz + sha256
USAGE
    ;;
esac
