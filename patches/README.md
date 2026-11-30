# TU116 llama.cpp experiment patch

`llama.cpp-918fe468d-tu116-experiments.patch` applies to the pinned upstream
revision `918fe468dbaae80bcdaf975c1b368023f2578ead`. It contains the isolated
CUDA changes used in the GTX 1660 experiments, including opt-in Q4_0 warp and
row-layout variants, the Q5_0 output-shadow conversion path, and rejected
probes. No upstream checkout or model weights are vendored here.

The measured candidate for Qwen3.5-0.8B Q4_0 uses
`GGML_CUDA_TU116_Q4_2WARPS=ON` and
`GGML_CUDA_TU116_Q5_1WARP_OUTPUT=ON` at build time, and
`GGML_CUDA_TU116_Q5_SHADOW=1` at runtime. On the documented GTX 1660 setup it
reached 205.82 TG256 tokens/s (+3.37% over the A brackets), with PP512 +0.26%,
PP2048 -0.32%, and 32-chunk PPL +0.217% versus original Q8_0 output. The full
A/B/A data, quality checks, limitations, and failed variants are in
[`docs/research.md`](../docs/research.md).

## Apply and build

Use a disposable clone at the exact parent revision. The project keeps the
original pinned checkout clean.

```sh
git clone https://github.com/ggml-org/llama.cpp.git llama-tu116
cd llama-tu116
git checkout 918fe468dbaae80bcdaf975c1b368023f2578ead
git apply --unidiff-zero /path/to/tu116-accelerator/patches/llama.cpp-918fe468d-tu116-experiments.patch
cmake -S . -B build-tu116 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES='61-virtual;80-virtual' \
  -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_FORCE_MMQ=ON \
  -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_NCCL=OFF \
  -DGGML_CUDA_TU116_Q4_2WARPS=ON \
  -DGGML_CUDA_TU116_Q5_1WARP_OUTPUT=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=ON -DLLAMA_BUILD_UI=OFF
cmake --build build-tu116 --target llama-bench llama-perplexity -j 12
```

Run the decode benchmark with the local Q4_0 GGUF:

```sh
GGML_CUDA_TU116_Q5_SHADOW=1 build-tu116/bin/llama-bench \
  -m /path/to/Qwen3.5-0.8B-Q4_0.gguf -ngl 99 -t 8 -b 512 -ub 512 \
  -fa auto -p 0 -n 256 -r 5 -o json
```

The Q5 shadow changes only the output projection; input token lookup keeps the
original Q8_0 weights. This is a hardware-specific experiment, not a portable
default. The patch checksum is recorded in the adjacent `.sha256` file.

## Q4 paired K-block probe

`llama.cpp-918fe468d-tu116-q4-pair-ilp-probe.patch` is a full, applyable
superset patch against the same pinned revision. It adds the optional
`GGML_CUDA_TU116_Q4_PAIR_ILP=ON` build flag for the Q4_0 normal-K fused MMVQ
path. Two alternating sweeps measured a repeatable but small decode effect
(combined TG256 +0.785%); PP512 was -0.584%, PP2048 +0.662%, and baseline and
candidate PPL matched at 18.7591 +/- 0.63368. Aligned baseline/candidate
first-32 Nsight captures show the paired branch executes on 16 even-numbered
candidate launches. Across those matched launches, dynamic dot work is equal;
the candidate averages +23.7% eligible warps/scheduler, +28.7% issued
warps/scheduler, -10.9% long-scoreboard cycles/instruction, and -10.6% warp
cycles/issued instruction, with no spills. These are profiling samples, not
timing runs. Full-model decode averaged +0.785%, below 1%; keep it opt-in, not
a release default. Raw reports are local under
`results/20261130T-q4-pair-ilp/`.

The pair-ILP patch was regenerated from the tested pinned-source worktree and
verified by applying it to a fresh checkout of the pinned revision. Its
adjacent `.sha256` file records the current patch checksum.

To reproduce the pair-ILP build, apply the probe patch instead of the base
patch above, then add:

```sh
-DGGML_CUDA_TU116_Q4_PAIR_ILP=ON
```

to the CMake configure command. The patch checksum is in its adjacent `.sha256`
file. See `docs/research.md` for full measurements and the reproducible NCU
command.
