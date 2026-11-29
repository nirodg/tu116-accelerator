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
