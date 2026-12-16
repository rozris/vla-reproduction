#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${D:?set D to your new absolute campaign directory}"
[[ $D = /* && -d $D ]]
test "$(git rev-parse HEAD)" = "$(cat "$D/code.sha")"
sha256sum -c "$D/assets.sha256"
assets=$(cat "$D/assets.path")
cmd=${1:?check, serial, dual, loads, sync, compare, aggregate or export}
suite=${2:-}
base="$D/$suite"
run() { bash h100.sh "$@"; }
case "$cmd" in
  export)
    run p50_report.py export --run "$D" --out "$D-report.tar.gz"
    sha256sum "$D-report.tar.gz" > "$D-report.tar.gz.sha256"
    exit ;;
  aggregate)
    args=()
    for s in libero_goal libero_10 libero_spatial; do
      if [[ -d "$D/$s/pilot" ]]; then args+=(--root "$D/$s/pilot"); fi
    done
    if [[ -n ${OLD:-} ]]; then args+=(--legacy-object "$OLD/pilot"); fi
    run p50_report.py aggregate "${args[@]}" --out "$D/aggregate"
    exit ;;
esac
case "$suite" in libero_goal|libero_10|libero_spatial) ;; *) exit 2;; esac
args=(p50_diag.py --suite "$suite" --gpu-map openvla_oft=0,pi05=1)
phase=all
load=dual_peer_active
case "$cmd" in
  check)
    for scope in smoke pilot; do
      run "${args[@]}" --scope "$scope" --out "$D/preview/$suite/$scope" --dry-run
    done
    test ! -e "$D/preview"
    run "${args[@]}" --scope pilot --out "$D/preview/$suite" --check-assets --assets "$assets"
    exit ;;
  loads)
    run p50_report.py compare-loads --serial "$base/smoke-serial" --dual "$base/smoke-dual" --out "$base/load-comparison"
    du -sh "$base"/smoke-*
    exit ;;
  serial|dual)
    scope=smoke
    root="$base/smoke-$cmd"
    if [[ $cmd = serial ]]; then args+=(--serial); load=serial_peer_idle; fi ;;
  sync|compare)
    scope=pilot
    phase=$cmd
    root="$base/pilot"
    test -s "$base/load-comparison/loads.json" ;;
  *) exit 2 ;;
esac
args+=(--out "$root" --scope "$scope")
opts=()
if [[ $cmd = compare || ${3:-} = resume ]]; then opts+=(--resume); fi
df -h "$D"
df -i "$D"
quota -s || true
nvidia-smi --query-gpu=index,uuid,pci.bus_id,memory.free,utilization.gpu --format=csv
read -rp '承認済み期限 ISO8601 +09:00 を含む > ' end
read -rp '承認済 bytes 3値（今回root上限 D総上限 予約空き）> ' cap total free
read -rp "研究室承認済・枠と事前監査を確認後のみ $suite/$cmd を入力 > " approval
test "$approval" = "$suite/$cmd"
run "${args[@]}" --phase "$phase" --assets "$assets" --load-tag "$load" --deadline "$end" \
    --bytes "$cap" --total-bytes "$total" --reserve "$free" --gpu-authorized "${opts[@]}"
rc=0
run p50_protocol.py audit --root "$root" || rc=$?
if [[ $cmd = sync ]]; then
    test "$rc" = 2
    dest="$base/sync-report"
else
    test "$rc" = 0
    dest="$root-report"
fi
run "${args[@]}" --report --analysis "$dest"
cat "$dest/coverage.json" "$dest/calibrations.csv"
