#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
q=${1:-Q4_0}
case "$q" in Q4_0|Q8_0|BF16) ;; *) echo "Usage: profile.sh [Q4_0|Q8_0|BF16] [existing-results-directory]" >&2; exit 2;; esac
nsys_bin=${NSYS:-$(command -v nsys || true)}
if [[ -z "$nsys_bin" ]]; then
  for candidate in /usr/local/cuda-12.9/bin/nsys /opt/nvidia/nsight-systems/*/target-linux-x64/nsys; do
    if [[ -x "$candidate" ]]; then nsys_bin="$candidate"; break; fi
  done
fi
[[ -n "$nsys_bin" && -x "$nsys_bin" ]] || { echo "Nsight Systems not found; set NSYS to its executable path" >&2; exit 1; }
nsys_bin=$(realpath "$nsys_bin")
(cd "$MODELS" && sha256sum -c SHA256SUMS)
if [[ $# -gt 2 ]]; then echo "Too many arguments" >&2; exit 2; fi
if [[ $# == 2 ]]; then
  out=$(realpath -e -- "$2")
  [[ "$out" == "$ROOT/results/"* && "$(basename "$out")" == *"-profile-$q" && -d "$out" ]] || { echo "Invalid resume directory" >&2; exit 2; }
  [[ ! -e "$out/COMPLETE" ]] || { echo "Profile already complete: $out/summary.txt"; exit 0; }
  diff -q "$out/nsys-version.txt" <("$nsys_bin" --version)
  for f in SHA256SUMS revision; do diff -q "$MODELS/$f" "$out/$f"; done
  diff -q "$WORK/llama-revision" "$out/llama-revision"
else
  out="$ROOT/results/$(date -u +%Y%m%dT%H%M%SZ)-profile-$q"
  mkdir "$out"
  "$nsys_bin" --version > "$out/nsys-version.txt"
  cp "$MODELS/SHA256SUMS" "$MODELS/revision" "$WORK/llama-revision" "$out/"
  nvidia-smi -q > "$out/gpu-before.txt"
fi
for variant in stock-cuda12 pascal-mmq; do
  (
    build="$WORK/build-$variant"
    bench="$build/bin/llama-bench"
    [[ -x "$bench" ]] || { echo "Run scripts/build.sh $variant first" >&2; exit 1; }
    [[ $(cat "$build/source-revision") == $(cat "$WORK/llama-revision") ]] || exit 1
    compiler=$(sed -n 's/^CMAKE_CUDA_COMPILER:[^=]*=//p' "$build/CMakeCache.txt")
    export CUDA12_CUDACXX="$compiler"
    resolve_variant_cuda "$variant"
    diff -q "$build/cuda-version.txt" <("$CUDACXX" --version)
    if [[ -d "$out/$variant" ]]; then
      for f in CMakeCache.txt cuda-version.txt; do diff -q "$build/$f" "$out/$variant/$f"; done
      diff -q "$out/$variant/binary-sha256.txt" <(sha256sum "$bench")
    else
      mkdir "$out/$variant"
      cp "$build/CMakeCache.txt" "$build/cuda-version.txt" "$out/$variant/"
      sha256sum "$bench" > "$out/$variant/binary-sha256.txt"
    fi
    for phase in pp tg; do
      dir="$out/$variant/$phase"
      mkdir -p "$dir"
      case "$phase" in pp) sizes=(-p 512 -n 0);; tg) sizes=(-p 0 -n 256);; esac
      args=(-m "$MODELS/Qwen3.5-0.8B-$q.gguf" -ngl 99 -t "${THREADS:-8}" -b 512 -ub 512 -fa auto "${sizes[@]}" -r "${PROFILE_REPS:-3}" -o json)
      if [[ -e "$dir/args.txt" ]]; then
        diff -q "$dir/args.txt" <(printf "%s\n" "${args[@]}")
      else
        printf "%s\n" "${args[@]}" > "$dir/args.txt"
      fi
      if [[ -s "$dir/trace.nsys-rep" ]]; then
        echo "Reusing $variant / $q / $phase trace" >&2
      else
        echo "Profiling $variant / $q / $phase" >&2
        "$nsys_bin" profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none --stats=false -o "$dir/trace" "$bench" "${args[@]}" > "$dir/profile.log" 2>&1 || { tail -n 40 "$dir/profile.log" >&2; exit 1; }
      fi
      [[ -s "$dir/trace.nsys-rep" ]] || { echo "Missing Nsight trace: $dir" >&2; exit 1; }
      for report in cuda_gpu_kern_sum cuda_gpu_mem_time_sum cuda_api_sum; do
        "$nsys_bin" stats --force-export=true --report "$report" --format column --output - "$dir/trace.nsys-rep" > "$dir/$report.txt" 2>&1 || { cat "$dir/$report.txt" >&2; exit 1; }
      done
    done
  )
done
diff -q "$out/stock-cuda12/cuda-version.txt" "$out/pascal-mmq/cuda-version.txt"
nvidia-smi -q > "$out/gpu-after.txt"
{
  for variant in stock-cuda12 pascal-mmq; do
    for phase in pp tg; do
      for report in cuda_gpu_kern_sum cuda_gpu_mem_time_sum cuda_api_sum; do
        printf "\n## %s / %s / %s\n\n" "$variant" "$phase" "$report"
        head -n 35 "$out/$variant/$phase/$report.txt"
      done
    done
  done
} > "$out/summary.txt"
touch "$out/COMPLETE"
printf "\nProfile summaries: %s/summary.txt\n" "$out"
