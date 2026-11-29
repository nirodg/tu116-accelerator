#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
[[ $# == 1 && -s "$1" ]] || { echo "Usage: quality.sh /path/to/nonempty-corpus.txt" >&2; exit 2; }
corpus=$(realpath "$1")
ctx=${QUALITY_CTX:-512}; chunks=${QUALITY_CHUNKS:-8}
[[ "$ctx" =~ ^[1-9][0-9]*$ && "$chunks" =~ ^[1-9][0-9]*$ ]] || exit 2
(( ctx >= 512 )) || { echo "QUALITY_CTX must be at least 512" >&2; exit 2; }
(cd "$MODELS" && sha256sum -c SHA256SUMS)
out="$ROOT/results/$(date -u +%Y%m%dT%H%M%SZ)-quality"
mkdir "$out"
cp -- "$corpus" "$out/corpus.txt"
sha256sum "$out/corpus.txt" > "$out/corpus.sha256"
cp "$MODELS/SHA256SUMS" "$MODELS/revision" "$WORK/llama-revision" "$out/"
args=(-ngl 99 -t "${THREADS:-8}" -c "$ctx" -b 512 -ub 512 -fa auto --chunks "$chunks")
printf "%s\n" "${args[@]}" > "$out/args.txt"
for variant in stock-cuda12 pascal-mmq; do
  bash "$ROOT/scripts/build.sh" "$variant"
  build="$WORK/build-$variant"
  (
    compiler=$(sed -n 's/^CMAKE_CUDA_COMPILER:[^=]*=//p' "$build/CMakeCache.txt")
    export CUDA12_CUDACXX="$compiler"
    resolve_variant_cuda "$variant"
    cmake --build "$build" --target llama-perplexity --parallel "${JOBS:-8}"
    mkdir "$out/$variant"
    cp "$build/CMakeCache.txt" "$build/cuda-version.txt" "$out/$variant/"
    sha256sum "$build/bin/llama-perplexity" > "$out/$variant/binary-sha256.txt"
    for q in "${QUANTS[@]}"; do
      "$build/bin/llama-perplexity" -m "$MODELS/Qwen3.5-0.8B-$q.gguf" -f "$out/corpus.txt" "${args[@]}" > "$out/$variant/$q.log" 2>&1 || { tail -n 40 "$out/$variant/$q.log" >&2; exit 1; }
      echo "Completed $variant / $q" >&2
    done
  )
done
diff -q "$out/stock-cuda12/cuda-version.txt" "$out/pascal-mmq/cuda-version.txt"
python3 "$ROOT/scripts/quality_compare.py" "$out" | tee "$out/comparison.md"
printf "\nQuality results: %s\n" "$out"
