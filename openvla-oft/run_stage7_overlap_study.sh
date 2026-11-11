#!/usr/bin/env bash
# Beyond LLM Section 5 / LIBERO-Spatial on RTX 4070 SUPER.
# Uses the user's existing Stage 7.1 code; does not modify Python sources.
set -euo pipefail

MODE="${1:-help}"
BASE="${STUDY_ROOT:-beyond_eval/results/stage7_overlap_study}"
CALIB_DIR="$BASE/sync_50ms_calibration"
SEED="${SEED:-7}"
MAX_STEPS="${MAX_STEPS:-1320}" # 1320 * 0.05s = 66s of virtual robot time
SENSOR_LATENCY_MS="${SENSOR_LATENCY_MS:-2}"
WARMUP="${WARMUP:-1}"
CALIB_TRIALS="${CALIB_TRIALS:-10}"
PILOT_TRIALS="${PILOT_TRIALS:-2}"
FULL_TRIALS="${FULL_TRIALS:-30}"
CKPT="moojink/openvla-7b-oft-finetuned-libero-spatial"

if [[ ! -f overlap_sweep.py || ! -f beyond_eval/run_benchmark.py || ! -f beyond_eval/virtual_controller.py ]]; then
  echo 'ERROR: OpenVLA-OFT repository root から実行してください。' >&2
  exit 2
fi
if ! grep -q 'max-steps' overlap_sweep.py || ! grep -q 'virtual_event' overlap_sweep.py; then
  echo 'ERROR: Stage 7.1 の overlap_sweep.py が必要です。' >&2
  exit 2
fi
export HF_HOME="${HF_HOME:-$HOME/vla-reproduction/hf-cache}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"

COMMON=(--timeline virtual_event --prefetch-timing legacy_after_step --env-step-ms 50 --observation-mode native_on_request
  --suite libero_spatial --checkpoint "$CKPT"
  --step-budget env --max-steps "$MAX_STEPS"
  --env-horizon-policy extend
  --hold-between zero_delta --hold-stall zero_delta
  --sensor-latency-ms "$SENSOR_LATENCY_MS"
  --extra-transport-ms 0 --warmup-inferences "$WARMUP"
  --stabilize-steps 10 --seed "$SEED")

run_calib() {
  if [[ -e "$CALIB_DIR/episodes.csv" ]]; then
    echo "ERROR: calibration already exists: $CALIB_DIR (既存結果を保護)" >&2
    exit 2
  fi
  python -m beyond_eval.run_benchmark \
    --mode sync --control-period-ms 50 \
    "${COMMON[@]}" --num-tasks 10 --trials "$CALIB_TRIALS" \
    --no-save-video --output-dir "$CALIB_DIR"
  python -m beyond_eval.verify_virtual_timing "$CALIB_DIR"
}

run_sweep() {
  local purpose="$1" trials="$2" period_mode="$3"
  local out="$BASE/${purpose}"
  if [[ -e "$out" ]]; then
    echo "ERROR: output exists: $out (上書き回避のため STUDY_ROOT を変更してください)" >&2
    exit 2
  fi
  local period_args=()
  if [[ "$period_mode" == eq5 ]]; then
    [[ -f "$CALIB_DIR/episodes.csv" ]] || { echo "ERROR: run 'calib' first: $CALIB_DIR" >&2; exit 2; }
    period_args=(--calibrate-from-sync-dir "$CALIB_DIR" --calibration-factor 1.5)
  else
    period_args=(--control-period-ms 50)
  fi
  python overlap_sweep.py "${COMMON[@]}" --overlaps 0.10 0.25 0.50 \
    --num-tasks 10 --trials "$trials" --no-save-video \
    "${period_args[@]}" --output-root "$out"
  for d in "$out"/overlap_*; do
    [[ -d "$d" ]] || continue
    python -m beyond_eval.verify_virtual_timing "$d"
  done
  echo "FINISHED: $out/overlap_overall_summary.csv"
}

run_dryrun() {
  [[ -f "$CALIB_DIR/episodes.csv" ]] || { echo "ERROR: run 'calib' first" >&2; exit 2; }
  python overlap_sweep.py "${COMMON[@]}" --overlaps 0.10 0.25 0.50 \
    --num-tasks 10 --trials 2 --no-save-video \
    --calibrate-from-sync-dir "$CALIB_DIR" --calibration-factor 1.5 --dry-run
}

run_audits() {
  local found=0
  for purpose in pilot_eq5 full_eq5 pilot_fixed50 full_fixed50; do
    local p="$BASE/$purpose"
    if [[ -d "$p" ]]; then
      for d in "$p"/overlap_*; do
        if [[ -f "$d/episodes.csv" ]]; then
          echo "AUDIT $d"
          python -m beyond_eval.verify_virtual_timing "$d"
          found=1
        fi
      done
      if [[ -f "$p/overlap_overall_summary.csv" ]]; then
        echo "SUMMARY $p/overlap_overall_summary.csv"
        python - "$p/overlap_overall_summary.csv" <<'PY'
import csv, sys
with open(sys.argv[1], newline='', encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        print('  overlap={:<5} n={:<4} successes={:<4} SR={:<7} virtual_success_s={} staleness_ms={} stall%={}'.format(
            row.get('overlap',''), row.get('trials',''),row.get('successes',''),
            row.get('success_rate_pct',''), row.get('avg_virtual_task_sec_success',''),
            row.get('action_staleness_ms_mean',''),row.get('stall_rate_pct','')))
PY
      fi
    fi
  done
  [[ "$found" -eq 1 ]] || echo "No finished overlap episodes found under $BASE"
}

case "$MODE" in
  test) python -m unittest discover -s beyond_eval/tests -v ;;
  calib) run_calib ;;
  dryrun_eq5) run_dryrun ;;
  pilot_eq5) run_sweep pilot_eq5 "$PILOT_TRIALS" eq5 ;;
  full_eq5) run_sweep full_eq5 "$FULL_TRIALS" eq5 ;;
  pilot_fixed50) run_sweep pilot_fixed50 "$PILOT_TRIALS" fixed ;;
  full_fixed50) run_sweep full_fixed50 "$FULL_TRIALS" fixed ;;
  audit) run_audits ;;
  report_eq5) python summarize_stage7_overlap.py "$BASE/full_eq5" ;;
  report_fixed50) python summarize_stage7_overlap.py "$BASE/full_fixed50" ;;
  help|*) cat <<'HELP'
Usage (OpenVLA-OFT repo root):
  bash run_stage7_overlap_study.sh test
  bash run_stage7_overlap_study.sh calib           # 10 tasks x 10 trials, Sync at 50ms
  bash run_stage7_overlap_study.sh dryrun_eq5      # calibrated 10/25/50% periods only
  bash run_stage7_overlap_study.sh pilot_eq5       # 10 tasks x 2 trials x 3 overlaps
  bash run_stage7_overlap_study.sh pilot_fixed50   # control, same periods at 50ms
  bash run_stage7_overlap_study.sh full_eq5        # 10 tasks x 30 trials x 3 overlaps
  bash run_stage7_overlap_study.sh full_fixed50    # supplementary fixed-period ablation
  bash run_stage7_overlap_study.sh audit           # time causality audit + summary
  bash run_stage7_overlap_study.sh report_eq5     # confidence intervals, task-equal, paired success
  bash run_stage7_overlap_study.sh report_fixed50 # same report for fixed cadence

Environment overrides: STUDY_ROOT, SEED, MAX_STEPS, SENSOR_LATENCY_MS,
                       WARMUP, CALIB_TRIALS, PILOT_TRIALS, FULL_TRIALS
NOTE: Paper Eq5 changes action dispatch period with overlap. Fixed-50 control
isolates overlap trigger timing from this cadence difference.
HELP
  ;;
esac
