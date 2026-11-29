#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
variant=${1:-mmq}
[[ "$variant" == mmq || "$variant" == cublas ]] || exit 2
bash "$ROOT/scripts/build.sh" "$variant"
run=$(date -u +%Y%m%dT%H%M%SZ)
bash "$ROOT/scripts/benchmark.sh" stock "$run-A1"
bash "$ROOT/scripts/benchmark.sh" "$variant" "$run-B"
bash "$ROOT/scripts/benchmark.sh" stock "$run-A2"
python3 "$ROOT/scripts/compare.py" "$ROOT/results/$run-A1" "$ROOT/results/$run-B" "$ROOT/results/$run-A2" | tee "$ROOT/results/$run-comparison.md"
