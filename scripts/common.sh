#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
WORK="$ROOT/work"
SRC="$WORK/llama.cpp"
MODELS="$ROOT/models"
mkdir -p "$WORK" "$MODELS" "$ROOT/results"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export LC_ALL=C
QUANTS=(Q4_0 Q8_0 BF16)
REPO=ggml-org/Qwen3.5-0.8B-GGUF

# Resolve the same compiler for setup, standalone builds and benchmarks.
# Explicit overrides win; otherwise prefer PATH, the CUDA symlink, then newest installed toolkit.
resolve_cuda() {
  local candidate='' root dir
  local -a versioned=()
  if [[ -n ${CUDACXX:-} ]]; then
    candidate=$(command -v -- "$CUDACXX") || {
      echo "Invalid CUDACXX=$CUDACXX (expected an executable path or command)" >&2; return 1;
    }
  elif [[ -n ${CUDA_HOME:-} || -n ${CUDA_PATH:-} ]]; then
    root=${CUDA_HOME:-$CUDA_PATH}
    candidate="$root/bin/nvcc"
  else
    candidate=$(command -v nvcc || true)
    if [[ -z $candidate && -x /usr/local/cuda/bin/nvcc ]]; then
      candidate=/usr/local/cuda/bin/nvcc
    fi
    if [[ -z $candidate ]]; then
      for dir in /usr/local/cuda-[0-9]*; do
        [[ -x "$dir/bin/nvcc" ]] && versioned+=("$dir")
      done
      if ((${#versioned[@]})); then
        root=$(printf '%s\n' "${versioned[@]}" | sort -V | tail -n 1)
        candidate="$root/bin/nvcc"
      fi
    fi
  fi
  if [[ ! -f $candidate || ! -x $candidate ]]; then
    echo 'Missing or invalid nvcc; install a CUDA toolkit or set CUDACXX=/path/to/bin/nvcc' >&2
    return 1
  fi
  dir=$(cd -- "$(dirname -- "$candidate")" && pwd)
  export CUDACXX="$dir/$(basename -- "$candidate")"
  export PATH="$dir:$PATH"
  printf 'CUDA compiler: %s\n' "$CUDACXX" >&2
}

# Explicitly isolate CUDA 12 experiments from the default toolkit.
resolve_variant_cuda() {
  case "$1" in
    stock-cuda12|mmq-cuda12|pascal-auto|pascal-mmq)
      export CUDACXX="${CUDA12_CUDACXX:-/usr/local/cuda-12.9/bin/nvcc}"
      if [[ ! -x "$CUDACXX" ]]; then
        echo 'CUDA 12.9 required; install cuda-toolkit-12-9 or set CUDA12_CUDACXX=/absolute/path/to/nvcc' >&2
        return 1
      fi
      resolve_cuda
      export CUDACXX="$(readlink -f "$CUDACXX")"
      "$CUDACXX" --version | grep -q 'release 12\.' || { echo 'Expected CUDA 12.x' >&2; return 1; }
      local toolkit
      toolkit=$(dirname "$(dirname "$CUDACXX")")
      export LD_LIBRARY_PATH="$toolkit/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      ;;
    *) resolve_cuda ;;
  esac
}
