#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
variants=(stock-cuda12 mmq-cuda12 pascal-auto pascal-mmq)
for variant in "${variants[@]}"; do
  bash "$ROOT/scripts/build.sh" "$variant"
done
run=$(date -u +%Y%m%dT%H%M%SZ)-matrix
# Forward and reverse sweeps: each cell sampled twice in symmetric order.
for i in 0 1 2 3; do
  bash "$ROOT/scripts/benchmark.sh" "${variants[i]}" "$run-${variants[i]}-1"
done
for i in 3 2 1 0; do
  bash "$ROOT/scripts/benchmark.sh" "${variants[i]}" "$run-${variants[i]}-2"
done
# Two matched comparisons per contrast; do not silently average unmatched runs.
report="$ROOT/results/$run-comparison.md"
{
  for pair in "stock-cuda12:mmq-cuda12" "stock-cuda12:pascal-auto" "stock-cuda12:pascal-mmq" "mmq-cuda12:pascal-mmq" "pascal-auto:pascal-mmq"; do
    a=${pair%:*}; b=${pair#*:}
    for repeat in 1 2; do
      printf "\n## %s vs %s (candidate sweep %s; baseline bracketed)\n\n" "$a" "$b" "$repeat"
      python3 "$ROOT/scripts/compare.py" "$ROOT/results/$run-$a-1" "$ROOT/results/$run-$b-$repeat" "$ROOT/results/$run-$a-2"
    done
  done
} | tee "$report"
printf "\nReport: %s\n" "$report"
