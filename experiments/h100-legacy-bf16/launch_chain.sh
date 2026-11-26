#!/usr/bin/env bash
# Run only after Stage E completes and GPU0 is formally allocated.
set -Eeuo pipefail
BASE="$HOME/vla-reproduction"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "$HERE" rev-parse --show-toplevel)"
F="$ROOT/experiments/h100-stage-f"
OLD="$BASE/local-baseline-20261111"
EVAL="$BASE/h100-evaluator-d1a5db3"
FEATURE="$BASE/h100-feature-f2736064dc72"
CPU_ENV="$BASE/.venv-stage-f-cpu-$(git -C "$ROOT" rev-parse --short=12 HEAD)"
OUT="${1:?Provide a new absolute output directory}"
[[ "$OUT" = /* && ! -e "$OUT" ]]
[[ "${H100_GPU_AUTHORIZED:-}" = YES ]]
shift
REQUIRE_IDLE_10S=0
while (( $# )); do
  case "$1" in
    --require-idle-10s) REQUIRE_IDLE_10S=1 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
wait_gpu0_idle() {
  if [[ "$REQUIRE_IDLE_10S" = 0 ]]; then return 0; fi
  python3 -u - <<'PY'
import csv, subprocess, time

def query(*args):
    return subprocess.check_output(
        ["nvidia-smi", *args, "--format=csv,noheader,nounits"],
        text=True, timeout=15)

print("GPU0 idle gate: require 10 seconds at 0% and no compute PIDs")
since = None
last = None
while True:
    gpu = list(csv.reader(query("-i", "0", "--query-gpu=uuid,utilization.gpu").splitlines()))
    if len(gpu) != 1 or len(gpu[0]) != 2:
        raise RuntimeError("Cannot verify GPU0 utilization")
    uuid, util = (v.strip() for v in gpu[0])
    util = int(util)
    if not 0 <= util <= 100:
        raise RuntimeError("Invalid GPU utilization")
    pids = []
    for row in csv.reader(query("--query-compute-apps=gpu_uuid,pid").splitlines()):
        if not row:
            continue
        if len(row) != 2:
            raise RuntimeError("Cannot verify GPU compute process list")
        if row[0].strip() == uuid:
            pids.append(int(row[1]))
    now = time.monotonic()
    if util == 0 and not pids:
        if since is None:
            since = now
        elapsed = now - since
        print(f"GPU0 idle: {min(elapsed,10):.1f}/10.0 s", flush=True)
        if elapsed >= 10:
            print("GPU0 idle gate passed", flush=True)
            break
    else:
        since = None
        state = (util, tuple(pids))
        if state != last:
            print(f"GPU0 busy: util={util}% compute_pids={pids}; timer reset", flush=True)
        last = state
    time.sleep(1)
PY
}
for spec in "$OLD:382928e52d2b89ee8f7f3eba642d71e60b8e8025" "$EVAL:d1a5db35551d73de2f4b147588d287c25998fe11" "$FEATURE:f2736064dc7266d1e805b8567661f8ec932073aa"; do
  repo="${spec%:*}"; sha="${spec##*:}"
  [[ "$(git -C "$repo" rev-parse HEAD)" = "$sha" ]]
  [[ -z "$(git -C "$repo" status --porcelain --untracked-files=no)" ]]
done
mkdir -p "$OUT"
trap 'rc=$?; printf "%s exit=%s\n" "$(date -Is)" "$rc" > "$OUT/chain_status.txt"; exit "$rc"' EXIT
export PYTHONHASHSEED=7 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=-1 MUJOCO_GL=disable
export MPLCONFIGDIR="$OUT/mpl-cache"
if [[ ! -e "$CPU_ENV" ]]; then
  python3 -m venv "$CPU_ENV"
  "$CPU_ENV/bin/python" -m pip install --require-hashes --only-binary=:all: -r "$F/requirements-cpu.lock"
else
  echo "CPU venv exists; preflight validates it"
fi
CPU_PY="$CPU_ENV/bin/python"
"$CPU_PY" -m pip check
python3 -m py_compile "$HERE/run_legacy.py"
"$CPU_PY" "$F/preflight.py" --full --output-dir "$OUT/preflight"
"$CPU_PY" "$HERE/run_legacy.py" --repo "$OLD" --base "$BASE" --output "$OUT/legacy-main"
for stage in F3 F4 F5; do
  "$CPU_PY" "$F/run_stage_f.py" --stage "$stage" --repo "$EVAL" --feature-dir "$FEATURE" --base-directory "$BASE" --output-dir "$OUT/${stage,,}-main" --dry-run
done
export CUDA_VISIBLE_DEVICES=0
unset MUJOCO_GL
printf "%s Legacy smoke\n" "$(date -Is)"
wait_gpu0_idle
"$CPU_PY" -u "$HERE/run_legacy.py" --repo "$OLD" --base "$BASE" --output "$OUT/legacy-smoke" --smoke --execute
printf "%s Legacy main\n" "$(date -Is)"
wait_gpu0_idle
"$CPU_PY" -u "$HERE/run_legacy.py" --repo "$OLD" --base "$BASE" --output "$OUT/legacy-main" --execute
REFERENCE="$BASE/h100-runs/physics-main-20261125-215247"
test -f "$REFERENCE/study/calibration.json"
CUDA_VISIBLE_DEVICES=-1 "$CPU_PY" "$F/audit_logs.py" "$REFERENCE" --output-dir "$OUT/reference-audit"
for stage in F3 F4 F5; do
  for trial in 1 10; do
    kind=smoke; [[ "$trial" = 1 ]] || kind=main
    printf "%s %s %s\n" "$(date -Is)" "$stage" "$kind"
    wait_gpu0_idle
    "$CPU_PY" -u "$F/run_stage_f.py" --stage "$stage" --trials "$trial" \
      --repo "$EVAL" --feature-dir "$FEATURE" --base-directory "$BASE" \
      --output-dir "$OUT/${stage,,}-$kind" --execute --gpu-authorized
    python3 - "$OUT/${stage,,}-$kind/stage_f_result.json" <<'PY'
import json,sys
assert json.load(open(sys.argv[1]))["complete"] is True
PY
  done
done
export CUDA_VISIBLE_DEVICES=-1 MUJOCO_GL=disable
"$CPU_PY" "$F/analyze_logs.py" "$OUT/f3-main" --output-dir "$OUT/f3-analysis" --reference "$REFERENCE"
for stage in f4 f5; do
  "$CPU_PY" "$F/analyze_logs.py" "$OUT/$stage-main" --output-dir "$OUT/$stage-analysis"
done
echo "All measurements and analyses completed: $OUT"
