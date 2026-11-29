# TU116-Accelerator — local Codex handoff

Date: 2026-11-29. Continue the existing project; do not restart the research.
This is a user-reported experimental record and engineering plan, not an independently verified performance claim.

## Mission and constraints

Optimize local text inference on the actual NVIDIA GeForce GTX 1660 6 GiB (TU116, SM75, no Tensor Cores), AMD Threadripper 1920X (12c/24t), 128 GB RAM, Ubuntu 24.04. Only this GPU is in scope. Prioritize a reproducible improvement in single-request decode throughput, with an experimental target above 200 t/s on the same Qwen3.5-0.8B Q4_0 weights. Preserve the existing ~3x prefill improvement. Future multi-agent orchestration is parked, not part of this phase.

No driver/firmware/VBIOS, boot, clock, power, security-policy or system package changes without explicit user approval. No sudo by default. No destructive git operations; never modify/delete existing baseline builds, models or results. Keep model weights, profiling traces, local corpora and secrets out of Git. Do not push without explicit authorization. Work locally in small independently reversible changes; do not treat a target as a guaranteed outcome.

## Environment and existing harness

- Repository: nirodg/tu116-accelerator (private); local root previously /media/dorin/more_data1/work/tu116-accelerator. Resolve paths from checkout, do not hardcode the username.
- CUDA 12.9.86 and 13.5.37 are installed side by side. Driver reported 620.70.06. Keep both; CUDA 12 is required for compute_61 PTX.
- Pinned llama.cpp in work/llama.cpp; prior short revision 918fe468d. Read work/llama-revision for exact SHA. Do not update upstream during comparative experiments.
- Models in models/, pinned Hugging Face revision and SHA256SUMS. Reference ggml-org/Qwen3.5-0.8B-GGUF (Q4_0, Q8_0, BF16).
- Read README.md, docs/research.md, scripts/common.sh, build.sh, benchmark.sh, compare.py, ab.sh, matrix.sh, quality.sh, quality_compare.py, profile.sh and existing tests.
- Builds: stock, mmq, cublas (original CUDA 13 experiments), stock-cuda12, mmq-cuda12, pascal-auto, pascal-mmq. The latter uses CUDA 12.9 with CMAKE_CUDA_ARCHITECTURES="61-virtual;80-virtual" and GGML_CUDA_FORCE_MMQ=ON. This is the upstream recommendation for GTX 16 series, not custom CUDA work. Retain stock-cuda12 as historical control and pascal-mmq as optimized reference for new patches.
- All existing benchmark outputs are local, not necessarily available remotely. Inspect results/ and record actual paths. Nsight Systems resume fix is already committed (58ec05f).

## Measured baseline and accepted evidence

The CUDA 13 initial MMQ improvement was within drift when repeated with A/B/A; forced cuBLAS reduced quantized PP by about 65–67%. Switching to CUDA 12 with Pascal PTX AND forced MMQ produced large gains. Matrix run 20261129T053359Z, mean of two forward/reverse sweeps:

| CUDA 12 variant | Q4_0 PP512 t/s | Q8_0 PP512 t/s | Q4_0 TG256 t/s |
|---|---:|---:|---:|
| stock-cuda12 | 1606.03 | 1559.29 | 176.34 |
| mmq-cuda12 | 1600.33 | 1593.28 | 178.68 |
| pascal-auto | 506.26 | 524.52 | 179.71 |
| pascal-mmq | 4846.21 | 4325.15 | 175.86 |

Q4_0 PP512 peak 5042.24 (+213.96%); first A/B/A 4975.07 vs 1608.23. This is a strong prefill gain, not a decode gain. Neither factor independently reproduces it. Exact SASS-level mechanism remains unproven.

Initial WikiText-2 perplexity screen (8 chunks, same quant weights, stock-cuda12 vs pascal-mmq):

| Quant | Stock PPL | Pascal PPL | Relative change |
|---|---:|---:|---:|
| Q4_0 | 21.8837 | 21.8731 | -0.048% |
| Q8_0 | 18.3528 | 18.3679 | +0.082% |
| BF16 | 18.3624 | 18.3626 | +0.001% |

All within +/-1% screening threshold. Not proof of equivalence or task accuracy. Local corpus likely work/datasets/wikitext-2-raw/wiki.test.raw; verify. Do not compare different quants as if same-weight correctness.

## Nsight Systems evidence

Local run: results/20261129T060215Z-profile-Q4_0/summary.txt and four phase-specific trace.nsys-rep/trace.sqlite files. Check paths. Captures include startup, warmup and timed repetitions; percentages are accumulated kernel duration, not wall-clock latency. Nsight tracing adds overhead. Use timeline intervals for steady-state analysis.

Pascal MMQ TG256 (Q4_0 model):
- mul_mat_vec_q<ggml_type=8,...> (Q8_0) 769 calls; 1250.16 ms cumulative, 1.591486 ms median, 31.4% kernel time.
- Three principal Q4_0 mul_mat_vec_q variants: 671.87, 644.69, 515.49 ms; 16.9%, 16.2%, 13.0%. Additional small Q4 variant 7.37 ms, 0.2%. Together Q4/Q8 MMVQ approximately 78% of accumulated kernel duration.
- quantize_q8_1<float>: 234.48 ms, 125347 calls, 5.9%.
- gated_delta_net_cuda: 144.01 ms, 3.6%.
- flash_attn_tile: 35.74 ms; separate combine_results 9.70 ms. Stock flash_attn_ext_f16 104.21 ms plus stream_k fixup 8.21 ms.
- D2H copies 162.05 ms across 769 calls, ~210.1 us median. Likely logits but verify bytes/call from trace. GPU-side sampling is a separate real-generation experiment, not equivalent to llama-bench synthetic decode.
- cudaStreamSynchronize dominates host API duration, which can include waiting for GPU work; do not attribute all of it to avoidable CPU overhead.

PP512 principal Q4 MMQ kernel (588 calls both): stock tile template 128 average 1823.09 us vs Pascal tile template 64 average 347.95 us, ~5.24x kernel speedup. Other changes include attention implementation and stream-K fixup. Do not claim tile size alone causes speedup.

## Confirmed model structure and current hypothesis

User dumped the Q4_0 GGUF:
token_embd.weight: 254279680 elements, dimensions 1024 x 248320, type Q8_0. Only Q8_0 tensor reported; no separate output.weight reported. Attention output weights listed are Q4_0 (not vocabulary output). src/models/qwen35.cpp at pinned revision creates a duplicate reference to token embedding when output.weight is absent and uses model.output in final build_lora_mm; tied output weights confirmed by loader logic. Confirm tensor association and launch geometry locally rather than relying solely on type-based profiler names.

Q8_0 blocks have 32 values + FP16 scale (34 bytes); matrix payload 270172160 bytes (~257.66 MiB). If the output projection reads the whole weight matrix once, dividing by 1.591486 ms gives ~170 GB/s effective weight-read rate, not a measured DRAM counter. Likely bandwidth-sensitive; verify. Dedicated DP4A Q8_0 kernel tuning is the first same-weight research target, not blind conversion to FP16. HFMA2 is a separate opportunity for appropriate FP16 workloads. Do not assume the hardware can expose Tensor Cores via software.

## Execute next — profiling and first bounded optimization

1. Inspect git status, pinned source, local results, environment and profiler availability. Preserve existing dirty work and discover any repository-local AGENTS.md instructions. If interrupted earlier, use existing artifacts rather than repeating everything. Maintain docs/research.md or a separate experiment log as work proceeds.
2. Check for an existing results/ncu/q8-decode.ncu-rep or text report. If absent, run Nsight Compute against the pascal-mmq binary. Verify the installed ncu supports SM75 and the options/sections (ncu --version, --help, --list-sections), confirm kernel name matching and select a few steady-state launches. An example, to adapt locally:

    mkdir -p results/ncu
    LD_LIBRARY_PATH="/usr/local/cuda-12.9/lib64:${LD_LIBRARY_PATH:-}" ncu \
      --kernel-name-base demangled \
      --kernel-name 'regex:mul_mat_vec_q<[^,]*8,' \
      --launch-skip 8 --launch-count 3 \
      --clock-control none --cache-control none \
      --section SpeedOfLight --section MemoryWorkloadAnalysis \
      --section LaunchStats --section Occupancy \
      -o results/ncu/q8-decode \
      work/build-pascal-mmq/bin/llama-bench \
      -m models/Qwen3.5-0.8B-Q4_0.gguf -ngl 99 -t 8 -p 0 -n 32 -r 1

    ncu --import results/ncu/q8-decode.ncu-rep --page details > results/ncu/q8-decode.txt

   Use fresh filenames if they exist. Skip/count applies to matched kernels; verify actual capture. No chmod, modprobe, driver security change or sudo if ERR_NVGPUCTRPERM, unsupported-device or other blocker appears. Document the error and use Nsight Systems timeline, a standalone microbenchmark and safe static analysis instead. Counter replay can perturb cache behavior; report that limitation.
3. Inspect ggml/src/ggml-cuda/mmvq.cu, vecdotq.cuh and relevant architecture/quantization headers in the pinned source. Confirm block geometry, warp count, row tiling, small-K behavior, Q8_0/Q8_1 dot product (DP4A), coalescing, bytes, occupancy and output shapes. Inspect actual SASS if available, without asserting JIT code is identical to PTX.
4. Choose ONE measurable first hypothesis based on evidence (e.g. Q8_0 output projection warp/block/row layout, vectorized loads or reducing redundant loads). Create a separate git worktree for pinned upstream source and separate build directory, record parent revision and patch SHA256. Extend scripts without weakening baseline cleanliness/control checks; do not edit the pinned baseline worktree. Prefer a narrow standalone microbenchmark comparing real shapes, with seeded inputs, reference output and CUDA-event timings, warmups and repeated measurements; record effective GB/s and relative/absolute error. No changes to weights for this track.
5. If evidence supports integration, implement a narrowly scoped TU116-specific candidate with fallback for other shapes/types/hardware. Preserve all existing semantics, fusion, strides, edge cases and FP32 accumulation as applicable. Run targeted correctness tests, same-weight deterministic logit comparisons including NaN/Inf checks, repeat PPL on fixed corpus, and realistic task checks. A preliminary PPL threshold is not enough for release. No claim of improvement if results are within drift, regress quality or GPU offload changes.
6. Run candidate vs pascal-mmq A/B/A (same pinned parent, CUDA12, architecture policy, model SHA, args, device, graph/attention policy, thread count; patch is the intentional difference). Keep PP and TG separate; retain baseline prefill. Record repeats, variance, A/A drift, telemetry and environment. Investigate long-context and combined PP/TG later. Aim for >200 t/s only if reproducible; do not force a result.
7. Optional separate future track: output-only smaller quantization (Q6_K/Q4_0) with independent model provenance and tied-weight handling; quality tradeoff must be explicit, not called lossless or mixed into same-weight performance results. Do not pursue it until the current same-weight investigation is understood.

## Agent execution contract

Proceed autonomously on safe repository-local read/build/test/profile tasks. Prefer direct implementation and measurements over more speculative plans. If a necessary tool is missing, first check installed paths and report blockers rather than changing system packages/security settings. Make one hypothesis at a time; save failed experiments too. Keep work recoverable: record exact commands, paths, revision, patch, results and next step. Do not ask for routine approvals for safe local changes, but respect sandbox constraints and obtain user approval for system changes, destructive actions or pushing. At the end of each work unit provide actual findings, files changed, tests run, unresolved risks and the next runnable command. Do not switch to multi-agent architecture or new GPU research without user direction.
