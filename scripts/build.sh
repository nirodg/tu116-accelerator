#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
variant=${1:-stock}
arch=75
case "$variant" in
 stock) mmq=OFF; cublas=OFF;;
 mmq) mmq=ON; cublas=OFF;;
 cublas) mmq=OFF; cublas=ON;;
 stock-cuda12) mmq=OFF; cublas=OFF;;
 mmq-cuda12) mmq=ON; cublas=OFF;;
 pascal-auto) mmq=OFF; cublas=OFF; arch='61-virtual;80-virtual';;
 pascal-mmq) mmq=ON; cublas=OFF; arch='61-virtual;80-virtual';;
 *) echo 'Usage: build.sh stock|mmq|cublas|stock-cuda12|mmq-cuda12|pascal-auto|pascal-mmq' >&2; exit 2;;
esac
resolve_variant_cuda "$variant"
[[ -f "$WORK/llama-revision" ]] || { echo 'Run setup first' >&2; exit 1; }
[[ $(git -C "$SRC" rev-parse HEAD) == $(cat "$WORK/llama-revision") && -z $(git -C "$SRC" status --porcelain) ]] || { echo 'Source changed; use clean pinned source for these configuration experiments' >&2; exit 1; }
for flag in GGML_CUDA_FORCE_MMQ GGML_CUDA_FORCE_CUBLAS; do
 grep -q "option($flag " "$SRC/ggml/CMakeLists.txt" || { echo "Unsupported CMake flag $flag at locked revision" >&2; exit 1; }
done
build="$WORK/build-$variant"
cmake -S "$SRC" -B "$build" -G Ninja \
 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$arch" -DCMAKE_CUDA_COMPILER="$CUDACXX" \
 -DGGML_CUDA=ON -DGGML_CUDA_FORCE_MMQ="$mmq" -DGGML_CUDA_FORCE_CUBLAS="$cublas" \
 -DLLAMA_BUILD_TOOLS=ON
cmake --build "$build" --target llama-bench --parallel "${JOBS:-8}"
cp "$WORK/llama-revision" "$build/source-revision"
"$CUDACXX" --version > "$build/cuda-version.txt"
