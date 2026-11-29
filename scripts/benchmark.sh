#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
variant=${1:-stock}
case "$variant" in stock|mmq|cublas|stock-cuda12|mmq-cuda12|pascal-auto|pascal-mmq) ;; *) echo 'Invalid variant' >&2; exit 2;; esac
label=${2:-$variant-$(date -u +%Y%m%dT%H%M%SZ)}
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
build="$WORK/build-$variant"
bench="$build/bin/llama-bench"
[[ -x "$bench" ]] || { echo "Run bash scripts/build.sh $variant first" >&2; exit 1; }
# Record the build compiler rather than an unrelated nvcc on PATH.
compiler=$(sed -n 's/^CMAKE_CUDA_COMPILER:[^=]*=//p' "$build/CMakeCache.txt")
[[ -n "$compiler" && -x "$compiler" ]] || { echo 'Build compiler unavailable; rebuild first' >&2; exit 1; }
case "$variant" in
  stock-cuda12|mmq-cuda12|pascal-auto|pascal-mmq) export CUDA12_CUDACXX="$compiler";;
  *) export CUDACXX="$compiler";;
esac
resolve_variant_cuda "$variant"
if [[ -f "$build/cuda-version.txt" ]] && ! diff -q "$build/cuda-version.txt" <("$CUDACXX" --version) >/dev/null; then
  echo 'CUDA compiler changed since build; rebuild before benchmarking' >&2; exit 1
fi
[[ $(cat "$build/source-revision") == $(cat "$WORK/llama-revision") ]] || exit 1
(cd "$MODELS" && sha256sum -c SHA256SUMS)
out="$ROOT/results/$label"
mkdir "$out"
# Record physical GPU identity and environmental conditions. No clock changes.
nvidia-smi -q > "$out/gpu-before.txt"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader > "$out/gpu-identity.txt"
lscpu > "$out/cpu.txt"
uname -a > "$out/kernel.txt"
"$CUDACXX" --version > "$out/cuda.txt"
cp "$build/source-revision" "$out/source-revision"
cp "$MODELS/SHA256SUMS" "$MODELS/revision" "$build/CMakeCache.txt" "$out/"
printf '%s\n' "$variant" > "$out/variant"
sha256sum "$bench" > "$out/binary-sha256.txt"
args=(-ngl 99 -t "${THREADS:-8}" -b 512 -ub 512 -fa auto -p "${PROMPTS:-128,512,2048}" -n "${GEN:-128,256}" -r "${REPS:-5}" -o json)
printf '%s\n' "${args[@]}" > "$out/args.txt"
nvidia-smi --query-gpu=timestamp,index,temperature.gpu,utilization.gpu,utilization.memory,memory.used,clocks.sm,clocks.mem,power.draw --format=csv -lms 500 > "$out/telemetry.csv" 2> "$out/telemetry.stderr" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
for q in "${QUANTS[@]}"; do
 echo "Benchmarking $variant / $q" >&2
 "$bench" -m "$MODELS/Qwen3.5-0.8B-$q.gguf" "${args[@]}" > "$out/$q.json.tmp" 2> "$out/$q.stderr"
 python3 -c 'import json,sys; a=json.load(open(sys.argv[1])); assert isinstance(a,list) and a and all(float(x["avg_ts"])>0 for x in a)' "$out/$q.json.tmp"
 mv "$out/$q.json.tmp" "$out/$q.json"
done
nvidia-smi -q > "$out/gpu-after.txt"
touch "$out/COMPLETE"
printf 'Results: %s\n' "$out"
