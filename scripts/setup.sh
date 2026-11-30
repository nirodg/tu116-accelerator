#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
variant=${1:-stock}
case "$variant" in
  stock|mmq|cublas|stock-cuda12|mmq-cuda12|pascal-auto|pascal-mmq) ;;
  *) echo 'Usage: setup.sh [stock|mmq|cublas|stock-cuda12|mmq-cuda12|pascal-auto|pascal-mmq]' >&2; exit 2;;
esac
case "$variant" in
  stock-cuda12|mmq-cuda12|pascal-auto|pascal-mmq)
    if [[ -n ${CUDA12_CUDACXX:-} ]]; then export CUDACXX="$CUDA12_CUDACXX"; fi
    ;;
esac
resolve_cuda
for cmd in git cmake ninja curl python3 nvidia-smi nvcc sha256sum; do
  command -v "$cmd" >/dev/null || { echo "Missing $cmd; see README prerequisites" >&2; exit 1; }
done
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
nvcc --version
if [[ ! -d "$SRC/.git" ]]; then git clone https://github.com/ggml-org/llama.cpp.git "$SRC"; fi
if [[ ! -f "$WORK/llama-revision" ]]; then
  git -C "$SRC" checkout --detach "${LLAMA_REF:-918fe468dbaae80bcdaf975c1b368023f2578ead}"
  git -C "$SRC" rev-parse HEAD > "$WORK/llama-revision"
fi
[[ $(git -C "$SRC" rev-parse HEAD) == $(cat "$WORK/llama-revision") ]] || { echo 'Source revision differs from lock' >&2; exit 1; }
if [[ ! -f "$MODELS/revision" ]]; then
  curl -fsSL --retry 3 "https://huggingface.co/api/models/$REPO" | python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])' > "$MODELS/revision.tmp"
  mv "$MODELS/revision.tmp" "$MODELS/revision"
fi
revision=$(cat "$MODELS/revision")
for q in "${QUANTS[@]}"; do
  name="Qwen3.5-0.8B-$q.gguf"
  if [[ ! -f "$MODELS/$name" ]]; then
    curl -fL --retry 3 --continue-at - "https://huggingface.co/$REPO/resolve/$revision/$name" -o "$MODELS/$name.part"
    mv "$MODELS/$name.part" "$MODELS/$name"
  fi
  [[ $(head -c 4 "$MODELS/$name") == GGUF ]] || { echo "Invalid GGUF: $name" >&2; exit 1; }
done
(cd "$MODELS" && if [[ -f SHA256SUMS ]]; then sha256sum -c SHA256SUMS; else sha256sum Qwen3.5-0.8B-*.gguf > SHA256SUMS; fi)
bash "$ROOT/scripts/build.sh" "$variant"
build="$WORK/build-$variant"
cmake --build "$build" --target llama-cli llama-server --parallel "${JOBS:-8}"
printf '\nSetup complete. Start an OpenAI-compatible local server with:\n'
printf '  %s/bin/llama-server -m %s/Qwen3.5-0.8B-Q4_0.gguf -ngl 99 -c 4096 --jinja --host 127.0.0.1 --port 8080\n' "$build" "$MODELS"
printf '\nBenchmark with: bash scripts/benchmark.sh %s\n' "$variant"
