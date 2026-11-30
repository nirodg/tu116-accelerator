# TU116-Accelerator — local Codex handoff

Date: 2026-11-29. Continue the existing project; do not restart the research.
This is a user-reported experimental record and engineering plan, not an independently verified performance claim.

## Mission and constraints

Optimize local text inference on the actual NVIDIA GeForce GTX 1660 6 GiB (TU116, SM75, no Tensor Cores), AMD Threadripper 1920X (12c/24t), 128 GB RAM, Ubuntu 24.04. Only this GPU is in scope. Prioritize a reproducible improvement in single-request decode throughput, with an experimental target above 200 t/s on the same Qwen3.5-0.8B Q4_0 weights. Preserve the existing ~3x prefill improvement. Future multi-agent orchestration is parked, not part of this phase.

No driver/firmware/VBIOS, boot, clock, power, security-policy or system package changes without explicit user approval. No sudo by default. No destructive git operations; never modify/delete existing baseline builds, models or results. Keep model weights, profiling traces, local corpora and secrets out of Git. Do not push without explicit authorization. Work locally in small independently reversible changes; do not treat a target as a guaranteed outcome.

## Environment and existing harness

- Repository: nirodg/tu116-accelerator. Resolve paths from the checkout; do not hardcode a machine-specific path.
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

## Current measurement status

The NCU investigations in `docs/research.md` are complete. The Q4 fused
normal-K matvec is L1TEX-latency limited (5.50 long-scoreboard stalls per
issue-active cycle, 0.93 eligible warps/scheduler, 68.02% peak bandwidth,
no spills). Q5_0 output-shadow matvec reaches 90.37% peak DRAM bandwidth and
shows barrier stalls at 6.88 per issue-active cycle.

The accepted experimental comparison is default Q4_0 plus Q5 output shadow
(A), Q4_0 two-warp small-K plus the same Q5 path (B), then default Q4_0 (A2).
TG256 was 198.989 / 205.819 / 199.222 tokens/s (+3.37%); PP512 was 4978.70 /
4926.12 / 4848.12 t/s (+0.26%); PP2048 was 4483.60 / 4483.17 / 4511.45 t/s
(-0.32%). The >200 benchmark objective is reached with the prefill result
retained. The 32-chunk, `-ub 1` PPL comparison was 18.7591 for Q5 output
shadow versus 18.7185 for original Q8 output (+0.217%). One fixed 64-token
prompt matched byte-for-byte between default Q4 and Q4 two-warp builds after
filtering the CLI timing line. Wider task validation remains open.

A source patch against `918fe468dbaae80bcdaf975c1b368023f2578ead` is tracked at
`patches/llama.cpp-918fe468d-tu116-experiments.patch`. It passed
`git apply --unidiff-zero --check` against the clean pinned checkout. Its build guide is
`patches/README.md`. The user has authorized a public release. Keep models,
results, build outputs, and local datasets out of the published repository.

The earlier Q4 one-warp A/B/A was mismatched: the A build actually had
`GGML_CUDA_TU116_Q4_TWO_ROWS`, not `GGML_CUDA_TU116_Q4_2WARPS`. Preserve its
raw data, but do not use it to attribute warp-count effects. The corrected
comparison and the failed Q4 one-warp decision are in `docs/research.md`.

## Current custom Q4_0 matvec probe

The first isolated custom Q4_0 experiment is implemented in
`work/llama-tu116-q4-pair-ilp`, with a fresh build in
`work/build-tu116-exp-q4-pair-ilp`. Compile-time option
`GGML_CUDA_TU116_Q4_PAIR_ILP` pairs independent K-block dot products in the
normal-K fused Q4_0 MMVQ path while retaining VDR2, the upstream quantized
dot helper and the single-block tail path. The compile macro evidence is in
`results/20261130T-q4-pair-ilp/B-compile-macros.txt`; baseline A is the
preserved `work/build-tu116-exp-q4-2warp-q5-1warp-correct` build.

Two five-sample alternating sweeps (A/B/A and B/A/B) produced TG256 means of
211.145 t/s baseline and 212.802 t/s pair-ILP (+0.785%). PP512 changed -0.584%
and PP2048 +0.662%, within measurement variation. Baseline and candidate
32-chunk WikiText PPL were both 18.7591 +/- 0.63368, with all chunk scores
matching at printed precision. Full raw data/provenance are in
`results/20261130T-q4-pair-ilp/`. Treat this as a promising sub-1% probe, not
an accepted release default. The user ran NCU with sudo and supplied the
report at `results/20261130T-q4-pair-ilp/ncu/q4-fused-pair-ilp.ncu-repz`.
Although its first launch took the fallback path, the follow-up first-32
report `results/20261130T-q4-pair-ilp/ncu/q4-fused-pair-ilp-first32.ncu-repz`
shows the pair path active at matching launch 2. That launch has 12 dynamic
`IDP.4A` instructions, including the second dot; launch 1 has only four. The
matched baseline first-32 report is now available at
`results/20261130T-q4-pair-ilp/ncu/q4-fused-baseline-first32.ncu-repz`.
Across 16 matched pair-active launches (candidate launches 2, 4, ..., 32),
the candidate preserves dynamic IDP.4A work and averages +23.7% eligible
warps/scheduler, +28.7% issued warps/scheduler, -10.9% long-scoreboard
cycles/instruction, and -10.6% warp cycles/issued instruction, with no local
spills. These are profiling samples, not independent timing data; end-to-end
decode gain remains under 1% (+0.785%). Retain pair-ILP as opt-in, not default.
Full table and capture commands are in `docs/research.md`.

The performance/PPL measurements still justify retaining this as an opt-in
experiment: TG averaged +0.785%, PP512 -0.584%, PP2048 +0.662%, and the 32-chunk
PPL values matched exactly. They do not make it a release default. The >200
t/s project goal is already reached by Q4 two-warp small-K plus Q5 output
shadow. A follow-up split-accumulator schedule was built in
`work/llama-tu116-q4-split-accum`; six interleaved five-sample TG256 runs
averaged 203.211 t/s versus 205.097 t/s for pair-ILP (-0.920%). Its 32-chunk
PPL was 18.7532 +/- 0.63345 versus 18.7591 +/- 0.63368. Reject split-accum;
the raw results and provenance are in `results/20261130T-q4-split-accum/`.
No prefill sweep was run because decode regressed.

The downloadable pair-ILP probe patch was regenerated from the tested worktree
diff after discovering its previous zero-context form did not apply to clean
pinned upstream. The replacement was applied and checked in a fresh pinned
worktree; its `.sha256` sidecar is current.

An explicit interleaving experiment in
`work/llama-tu116-q4-pair-interleave` alternated the paired dot products'
`dp4a` chains. Six interleaved TG256 runs averaged 208.612 t/s versus 208.987
t/s for pair-ILP (-0.180%), within run variation. Fixed 32-chunk PPL matched
pair-ILP at 18.7591 +/- 0.63368. Reject the change; details and generated PTX
are in `results/20261130T-q4-pair-interleave/`.

The unprivileged Nsight Compute attempt failed with `ERR_NVGPUCTRPERM`; no
system or driver changes were made. The authorized sudo captures and matched
first-32 baseline/candidate analysis are now complete. Avoid another schedule
variant without a new bottleneck hypothesis. Do not update the installed/current
kernel or reboot; neither is needed for this work.

## Agent execution contract

Proceed autonomously on safe repository-local read/build/test/profile tasks. Prefer direct implementation and measurements over more speculative plans. If a necessary tool is missing, first check installed paths and report blockers rather than changing system packages/security settings. Make one hypothesis at a time; save failed experiments too. Keep work recoverable: record exact commands, paths, revision, patch, results and next step. Do not ask for routine approvals for safe local changes, but respect sandbox constraints and obtain user approval for system changes, destructive actions or pushing. At the end of each work unit provide actual findings, files changed, tests run, unresolved risks and the next runnable command. Do not switch to multi-agent architecture or new GPU research without user direction.

## Continuation update — 2026-11-30

The latest baseline NCU capture is
`results/20261130T-q4-pair-ilp/ncu/q4-fused-baseline-first32.ncu-repz` (capture
at 15:12 UTC); its matched summary was written later. The kernel investigation
is complete for the current Q4 pair-ILP question. Retain pair-ILP as opt-in;
do not change the installed/current kernel or reboot.

At the user's request, benchmarked
`Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-GGUF:Q4_K_M` as a
possible model for a downstream MoE agent. The pinned HF revision is
`cd70250b528abda79bc0390af5031c40e0a73edc`; model SHA256 is
`e1a4a9886699fecb153747ae97aeb413a7e6bd69da80037aa66cef9a3c656d85`. The
weights live under ignored `models/benchmarks/` and remain out of Git.

Three alternating captures compared the unchanged CUDA 12.9 stock-SM75 build
to the unchanged Pascal-PTX/forced-MMQ build on the pinned upstream revision.
Means were PP512 255.525 → 895.994 t/s (+250.65%), PP2048 250.708 → 866.410
t/s (+245.58%), and TG256 50.800 → 48.141 t/s (-5.23%). This is an upstream
build-policy comparison, not a custom Q4_0 kernel result. A Jinja chat smoke
completed a small C code-review task at 46.7 generated t/s; broad correctness,
structured output, and tool-use evaluation are still pending. Exact conditions
and the capture-mean ranges are in the final Qwen3.5 4B section of
`docs/research.md`; raw logs are in `results/20261130T-qwen35-4b-q4km/`.

`README.md` is now a public-facing project overview with benchmark rows for
both Qwen3.5 models. The original Qwen3.5-0.8B Q4_0 target above
200 generated t/s remains reached and is still the project's validated
milestone.

Next: run a small fixed agent task/tool-call evaluation for the 4B model,
including structured-output success and context/memory fit. Keep that result
separate from synthetic llama-bench throughput. Preserve all existing builds,
weights, benchmark data, and the pinned upstream checkout.

The user requested a more polished, daily-use README. `README.md` now starts
with a short local-server quickstart, exact dependency/model setup, a pinned
4B download with checksum verification, and benchmark results for both models.
`scripts/setup.sh [variant]` now supports the existing build variants and
builds `llama-cli` plus `llama-server` after the benchmark binary. A fresh
checkout defaults to the validated llama.cpp revision unless `LLAMA_REF` is
explicitly set. Recommended GTX 16 setup is `bash scripts/setup.sh pascal-mmq`;
this requires CUDA 12.x and does not install or change the driver. The server
quickstart binds to `127.0.0.1`.

The setup script requires `nvcc`; it does not install CUDA. The README now
provides the manual Ubuntu 24.04 x86_64 CUDA 12.9 repository/package commands,
selecting `cuda-toolkit-12-9` rather than a package that also installs the
driver. NVIDIA's Ubuntu install flow includes a reboot step. Do not install or
reboot on the current machine without the user's explicit approval.

## Public release verification — 2026-11-30

Before the requested `ready-to-use` tag, a detached worktree at release commit
`0427a58` ran `JOBS=8 CUDA12_CUDACXX=/usr/local/cuda-12.9/bin/nvcc bash
scripts/setup.sh pascal-mmq` from a clean checkout. It cloned the pinned
llama.cpp SHA, downloaded and hash-checked the starter GGUFs, and built
`llama-bench`, `llama-cli`, and `llama-server`. A loopback server API smoke
returned `2 + 2 = 4`. Both downloadable patches passed `git apply --check`
against that clean pinned source. The validation used no package installation,
driver change, reboot, or existing build/model directory.

The public tree now has an MIT `LICENSE` and third-party notices. Auditing
tracked history found no GGUFs, benchmark traces, or secret-like tokens. An
older handoff commit contains a machine-specific absolute path; the current
tree is scrubbed, and history was preserved rather than rewritten under the
no-destructive-git-operations constraint.

## Continuation update — Qwen3.8 35B-A3B benchmark — 2026-11-30

At the user's request, benchmarked
`empero-ai/Qwen3.8-35B-A3B-Distill-GGUF:Q4_K_M` on the actual GTX 1660. HF
revision `b1f9d1dcc3de8aa867669b0ab919384aeeb9b8d5`; GGUF SHA256
`196103269085bc54c9b8f49ed21e9f53e1b56b465e8b796c6d8e31e06f63cfa5`.
Publisher checksum passed. The file stays in ignored `models/benchmarks/`.
Pinned llama.cpp already supports `qwen35moe`; no source update or package
installation was needed.

On CUDA 12.9 Pascal MMQ, `-ngl 99 -ncmoe 40 -t 12 -b 512 -ub 512 -fa auto
-ctk q8_0 -ctv q8_0`, three-repeat means were PP512 244.38 t/s (241.72–247.48),
PP2048 231.19 t/s (228.96–233.44), and TG256 27.72 t/s (27.30–28.11). A
`-ncmoe 39` decode-only check averaged 28.56 t/s (27.14–29.33), overlapping
the 40-layer result; do not claim a placement improvement. The requested
`-ncmoe 26` setting fails trying to allocate 7,878.90 MiB on the 5,753 MiB
card. Keeping all 40 expert layers on CPU makes the model runnable.

Q8 KV, 262,144 context did not initialize with the working placement: batch
512 failed a 1,010 MiB CUDA compute-buffer allocation, and batch 128 still
failed at 794 MiB. This is a placement/context initialization failure, not a
measured KV-only limit. At context 4096, the loopback Jinja/reasoning API
answered 17×19 correctly with a complete reply after increasing the generation
allowance from 128 to 256 tokens. Broad model and agent quality remain open.
This is not comparable to the X post's 50/550 t/s 3060 result. Full commands,
output paths and interpretation are in the Qwen3.8 section of
`docs/research.md`; headline result and caveat are now in `README.md`.

The previously running Qwen3.5-4B local server on port 18080 was stopped to
free VRAM for this requested benchmark, then restored after the Qwen3.8 chat
smoke using the existing `work/build-pascal-mmq/bin/llama-server` and pinned
4B model. It is healthy at `http://127.0.0.1:18080`; PID is in the ignored
`results/local-qwen35-4b-server.pid`. Do not leave both model servers running
on this 6 GiB card. No package install, driver change, reboot, clock change, or
installed-kernel change occurred.

Next: if the user wants to continue with this 35B model, run a fixed
agent/coding/tool-use quality set only at a context that fits; do not call the
X post's 262K setup reproduced. The previously reached >200 t/s Qwen3.5-0.8B
goal remains reached.
