#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
variant=${1:-mmq}
case "$variant" in
  mmq|cublas) baseline=stock ;;
  mmq-cuda12|pascal-auto|pascal-mmq) baseline=stock-cuda12; bash "$ROOT/scripts/build.sh" "$baseline" ;;
  *) echo 'Usage: ab.sh mmq|cublas|mmq-cuda12|pascal-auto|pascal-mmq' >&2; exit 2 ;;
esac
bash "$ROOT/scripts/build.sh" "$variant"
run=$(date -u +%Y%m%dT%H%M%SZ)
bash "$ROOT/scripts/benchmark.sh" "$baseline" "$run-A1"
bash "$ROOT/scripts/benchmark.sh" "$variant" "$run-B"
bash "$ROOT/scripts/benchmark.sh" "$baseline" "$run-A2"
python3 "$ROOT/scripts/compare.py" "$ROOT/results/$run-A1" "$ROOT/results/$run-B" "$ROOT/results/$run-A2" | tee "$ROOT/results/$run-comparison.md"
