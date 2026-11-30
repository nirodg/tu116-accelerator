# TU116-Accelerator

A reproducible, text-only inference optimization lab for GTX 1660 6 GB (SM 7.5), Threadripper 1920X and 128 GB RAM. Target: [ggml-org/Qwen3.5-0.8B-GGUF](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF). Multi-agent orchestration is explicitly parked. No driver, firmware, VBIOS, clock or boot modifications.

## Prerequisites (Ubuntu/Linux)

Use a working NVIDIA driver and CUDA development toolkit supporting SM 7.5 (`nvidia-smi`, `nvcc`); CUDA 12.x is a sensible starting point. Install build dependencies if missing:

```bash
sudo apt update
sudo apt install git cmake ninja-build build-essential curl python3 pciutils libcurl4-openssl-dev
```

Install CUDA toolkit from NVIDIA's distribution-specific instructions if `nvcc` is absent; avoid blindly replacing a working driver. CMake/compiler versions must meet the chosen llama.cpp revision. CUDA discovery works in setup, builds and benchmarks: `CUDACXX` (executable path or command), then `CUDA_HOME` / `CUDA_PATH`, then `nvcc` on PATH, then `/usr/local/cuda`, then the newest `/usr/local/cuda-*` toolkit. Explicit selection is recommended if multiple toolkits are installed. For example, `CUDA_HOME=/usr/local/cuda-13.5 bash scripts/setup.sh` or `export PATH="/usr/local/cuda-13.5/bin:$PATH"`. PATH entries must be directories, not the `nvcc` executable. Discovery does not install or change drivers, and successful discovery is not a guarantee of toolkit/host compiler compatibility. Stop other inference workloads and keep the same GPU, power settings and cooling for each run. Allow several GB for models and builds.

## Quick start

```bash
bash scripts/setup.sh
bash scripts/benchmark.sh stock before
bash scripts/build.sh mmq
bash scripts/benchmark.sh mmq after
python3 scripts/compare.py results/before results/after
```

Recommended controlled A/B/A trial (stock → forced MMQ → stock):

```bash
bash scripts/ab.sh mmq
bash scripts/ab.sh cublas
```

MMQ and cuBLAS are alternative existing llama.cpp kernel-selection policies, NOT new custom kernels. Their benefits are unknown; they may be slower or identical. BF16 is a control, not a native TU116 acceleration path. A separate FP16 variant and custom kernels come after profiling.

Setup pins llama.cpp HEAD and Hugging Face model revision on first use; set `LLAMA_REF` before the first setup to use a specific revision. Model files are downloaded once and verified by local SHA256 on subsequent runs. To share exact reproduction, share the revision and checksum files, not the weights. The local SHA256 is not an upstream authenticity check. Both variants use the exact same source, SM75, prompt sizes, generation lengths, thread count and quantization. `JOBS`, `THREADS`, `PROMPTS`, `GEN`, `REPS`, `CUDA_VISIBLE_DEVICES` are configurable; keep benchmark settings constant. Results include JSON, GPU telemetry, driver/toolkit, build flags, model hashes and provenance. Data is ignored by git by default.

Bench tests use synthetic tokens, not real user prompts. pp = prompt processing; tg = token generation. Compare like-for-like only. Do not equate pp with tg. A/B/A helps identify thermal drift. Verify stderr confirms GPU offload and no CPU fallback, and check telemetry. The comparison rejects common mismatches but is not a comprehensive correctness or significance test.

## Pascal kernel experiment (GTX 16 series)

The pinned llama.cpp revision recommends compiling with CUDA 12 and `61-virtual;80-virtual` plus forced MMQ for Turing devices lacking tensor cores. CUDA 13 cannot compile compute_61. Install the toolkit-only package `cuda-toolkit-12-9` from NVIDIA after checking the package transaction for driver changes. Do not install the driver-containing CUDA metapackage. Keep CUDA 13 and the current driver. For a non-default CUDA 12 installation, set CUDA12_CUDACXX to the absolute path of its nvcc.

```bash
./scripts/ab.sh pascal-mmq
```

This builds stock-cuda12 (SM75) and pascal-mmq (61-virtual;80-virtual, forced MMQ) in separate directories and runs A/B/A using the same CUDA 12 compiler, models and parameters. The comparison continues rejecting different CUDA versions. This measures the combined architecture/forced-MMQ change, not architecture alone. Compare with CUDA 13 results descriptively; cross-toolkit differences are not isolated kernel improvements. On the target GTX 1660, a first A/B/A trial measured Q4_0 PP512 at 1608.23 vs 4975.07 t/s (+209.35%); TG256 was 173.79 vs 169.32 t/s (-2.57%). See the research log. The factorial experiment subsequently reproduced the speedup, and an eight-chunk WikiText-2 perplexity screen passed for all three quantizations. Full task/logit validation remains pending.

## Factorial experiment and quality screening

```bash
JOBS=12 ./scripts/matrix.sh
```

Builds all four CUDA 12 variants (SM75 automatic, SM75 forced MMQ, Pascal PTX automatic, Pascal PTX forced MMQ). Benchmarks in forward/reverse order to bracket drift. Reports each candidate vs stock and isolates the architecture and force-MMQ effects by comparing matched pairs. No source patches, no model downloads, no clock changes. Existing results are untouched.

To compare perplexity on a fixed local plain-text corpus (at least 4096 tokens recommended, preferably WikiText-2 test data):

```bash
JOBS=12 ./scripts/quality.sh /absolute/path/to/wiki.test.raw
```

Uses the same model/checksums and CUDA 12 compiler, builds llama-perplexity as needed, and records the corpus hash, flags and raw logs. Default: 512 context, 8 chunks, all three quantizations, stock-cuda12 vs pascal-mmq. Set QUALITY_CHUNKS or QUALITY_CTX to adjust. The preliminary screen flags absolute relative PPL changes above 1% (configurable with PPL_TOLERANCE_PCT); this is an engineering threshold, not a significance test or proof of identical logits. For deployment, also compare real task accuracy, logits and long-context behavior. Review logs for full offload and errors.

## CUDA profiling

```bash
./scripts/profile.sh Q4_0
# Optional: ./scripts/profile.sh Q8_0
```

Collects separate PP512 and TG256 Nsight Systems traces for stock-cuda12 and pascal-mmq. The existing binaries and model files are reused; no driver, clock, or source changes. NSYS can override the profiler executable; PROFILE_REPS defaults to 3. Upload or inspect the generated summary.txt first; full .nsys-rep, raw reports and logs remain local. See https://docs.nvidia.com/nsight-systems/UserGuide/ for trace interpretation.

If report extraction fails, resume with `./scripts/profile.sh Q4_0 results/<timestamp>-profile-Q4_0`. Existing traces are reused after checking model, source, binary, compiler, profiler and arguments. Statistics are regenerated with `--force-export=true` to avoid stale SQLite exports. Missing traces are collected; existing trace files are not overwritten. If a trace is corrupt, use a new run directory. Resume may span different GPU conditions, so treat timings as diagnostic.

Node-level graph tracing captures individual GPU kernels but adds overhead. Captures include startup, model load, warmup and timed repetitions; phase-specific summaries are diagnostic, not steady-state throughput measurements. API durations and GPU durations can overlap and must not be added as wall time. Use the timeline to isolate steady-state decode; use Nsight Compute only after identifying hot kernels. Missing GPU traces or unsupported reports are blockers, not zero-duration results.

## Publish privately

With GitHub CLI installed and authenticated (`gh auth login`), run from this directory:

```bash
bash scripts/publish-private.sh
```

This creates a **private** repository under the authenticated account and pushes only project source, docs and tests. It refuses to use an existing origin. Review staged files if publishing from an existing git working tree; prefer a fresh extracted copy. Models, outputs and toolchains remain local.

## Research

See the [research log](docs/research.md) for measurements taken on the actual
GTX 1660, including failed probes, correctness screens, profiling evidence,
and reproduction details.

The current GTX 1660 experimental result is documented in the latest
[research log](docs/research.md). A patch against the pinned llama.cpp source,
with build and benchmark instructions, is in [patches](patches/README.md).
The patch includes rejected probes as opt-in experiments; use only the
measured Q4 two-warp and Q5 output-shadow configuration for the reported
205.82 tok/s result.
