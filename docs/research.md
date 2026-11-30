# Research plan

- P0: run stock Q4_0/Q8_0/BF16; record PP and TG separately. Verify all model layers are offloaded. Inspect actual clock, utilization, VRAM and power logs.
- P1: run A/B/A for forced MMQ and forced cuBLAS. Keep graph and attention settings constant. Accept a change only if gains exceed ordinary variance and remain reproducible across reruns. Aim for at least 60 generated tokens/s (unmeasured goal, not a promise).
- P2: inspect [gtx16-fp16](https://github.com/alexsorokoletov/gtx16-fp16). Reproduce its upstream matrix benchmarks in an isolated environment, pin its commit, review its license before reusing code. Compare FP16 packed HFMA2 to cuBLAS with matched accumulation precision. Do not treat microbenchmark gains as LLM gains.
- P3: profile hot kernels with Nsight Systems/Compute if supported by the installed toolkit. Inspect ggml CUDA paths for SM75 and verify actual SASS; avoid assuming HMMA is being used/emulated. Measure GPU launch overhead, dequantization, matmul, recurrent/attention paths and memory bandwidth. Investigate FP16 conversion separately (TU116 lacks native BF16).
- P4: implement a narrow kernel patch only after identifying a bottleneck. Use an isolated source worktree and separate build; extend the harness to record patch hash and parent revision. Preserve stock artifacts. No code patch has been applied in this initial kit.
- P5: compare candidate with same quantization and baseline revision. Run deterministic prompts and compare logits within agreed tolerance; evaluate perplexity and task accuracy on fixed text corpus; check NaN/Inf, crashes, GPU errors and sustained throughput. Do not ship a speed-only result. A/B/A should be repeated and quality gate must pass.
- P6: add real server latency and concurrent-worker tests after single-request performance is understood. Router and multi-agent orchestration are postponed until GPU study is complete.

References: [llama.cpp build options](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md), [llama-bench](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench), [original GPU unlock research](https://github.com/Zagitta/gpu-unlock) (not applicable to TU116 Tensor Core throughput).

## 2026-11-29 — measured on GTX 1660

User-reported controlled A/B/A, CUDA 12.9.86, llama.cpp 918fe468d (short revision), Qwen3.5-0.8B-GGUF. Stock SM75 vs 61-virtual;80-virtual with forced MMQ.

| Quant | Test | Stock A mean t/s | Pascal MMQ t/s | Change | A/A drift |
|---|---|---:|---:|---:|---:|
| Q4_0 | PP512 | 1608.23 | 4975.07 | +209.35% | -1.9% |
| Q4_0 | PP2048 | 1482.01 | 4448.10 | +200.14% | +1.6% |
| Q4_0 | TG256 | 173.79 | 169.32 | -2.57% | +4.9% |
| Q8_0 | PP512 | 1573.89 | 3996.41 | +153.92% | +1.7% |
| Q8_0 | TG256 | 143.70 | 147.81 | +2.86% | +4.9% |
| BF16 | PP512 | 2016.12 | 2135.40 | +5.92% | +4.7% |
| BF16 | TG256 | 76.86 | 77.50 | +0.83% | -0.4% |

Strong prefill improvement; no convincing Q4/Q8 decode gain. CUDA 13 forced MMQ alone showed no reproducible Q4 gain. Forced cuBLAS on CUDA 13 reduced quantized PP by about 65–67% in initial A/B. The Pascal result uses upstream-recommended flags, not a novel kernel patch. Raw run files remain local; numbers above are transcribed from the user report, not independently verified. Next: factorial matrix, PPL screen, then profile decode and validate actual agent workloads.

## Factorial follow-up and initial quality screen

User-reported matrix run 20261129T053359Z: mean of two sweeps, CUDA 12.9 throughout.

| Build | Q4_0 PP512 | Q8_0 PP512 | Q4_0 TG256 |
|---|---:|---:|---:|
| stock-cuda12 | 1606.03 | 1559.29 | 176.34 |
| mmq-cuda12 | 1600.33 | 1593.28 | 178.68 |
| pascal-auto | 506.26 | 524.52 | 179.71 |
| pascal-mmq | 4846.21 | 4325.15 | 175.86 |

Peak Q4_0 PP512 5042.24 t/s (+213.96%); mean about 3.02x stock. Neither factor independently reproduces the acceleration. Decode does not show a convincing gain. Exact instruction-level cause not established.

| Quant | Stock PPL | Pascal PPL | Relative change |
|---|---:|---:|---:|
| Q4_0 | 21.8837 | 21.8731 | -0.048% |
| Q8_0 | 18.3528 | 18.3679 | +0.082% |
| BF16 | 18.3624 | 18.3626 | +0.001% |

All pass the initial 1% PPL screen (8 chunks); this is not numerical equivalence or full task validation. The separate PP/TG Nsight Systems traces are now captured below; the next step is Nsight Compute counter analysis before choosing a kernel change.

## Nsight Systems decode profile and Nsight Compute access block

Profile artifacts: `results/20261129T060215Z-profile-Q4_0/` (the earlier
`20261129T060147Z-profile-Q4_0/` is an incomplete first capture). The completed
run used the pinned CUDA 12.9 builds, Qwen3.5-0.8B Q4_0, `-p 0 -n 256 -r 3`,
and captured separate prefill and decode traces for `stock-cuda12` and
`pascal-mmq`. The traces include startup, warmup, and repeated benchmark work;
use the kernel totals to rank work, not as standalone throughput results.

In decode, the three dominant Q4_0 `mul_mat_vec_q` specializations together
account for about 46% of measured GPU kernel time (pascal-mmq: 16.9%, 16.2%,
and 13.0%). A `mul_mat_vec_q` Q8_0 specialization accounts for 31.4%, Q8_1
activation quantization for 5.9%, gated-delta recurrence for 3.6%, and the
flash-attention tile for under 1%. The same four leading matvec groups also
dominate the stock trace at similar shares. This establishes matrix-vector
work as the main decode kernel-time target, but Nsight Systems cannot establish
whether those kernels are limited by memory traffic, instruction issue,
occupancy, or latency.

The retained SQLite trace also gives stable candidate launch configurations
for targeted counter capture. Q8_0 uses grid `(248320, 1, 1)`, block `(32, 4,
1)`, 64 registers/thread, and 384 bytes static shared memory in all 769
instances. The top fused Q4_0 variant uses grid `(896, 1, 1)`, block `(32, 4,
1)`, 72 registers/thread, and 3072 bytes shared memory in 18,456 instances.
The Q4_0 `small_k` specialization without fusion uses grid `(1536, 1, 1)`
with 62 registers/thread and 1536 bytes shared memory (69,210 instances); the
fused non-`small_k` specialization uses grid `(1024, 1, 1)` with 40
registers/thread and 768 bytes shared memory (36,143 instances). These launch
resources helped target NCU; they are not occupancy or bandwidth measurements.

The GGUF metadata confirms that `token_embd.weight` is Q8_0, shape 1024 ×
248,320, and 270,172,160 bytes. The Q8_0 decode matvec has grid x=248,320 and
a median launch duration of about 1.591 ms, which implies about 169.8 GB/s if
each weight byte is streamed once per token. NVIDIA specifies the standard GTX
1660 as 6 GB GDDR5 with a 192-bit interface and 8 Gbps memory, or 192 GB/s
peak ([NVIDIA GeForce specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/compare/)).
Thus this one launch is at roughly 88% of theoretical peak bandwidth. This is
a strong roofline diagnosis from observed tensor size and kernel time; NCU
counters are still needed to measure DRAM traffic directly and check cache
effects.

The pending Nsight Compute capture was attempted on the actual GTX 1660 using
CUDA 12.9's Nsight Compute 2026.4.0 against the existing `pascal-mmq`
`llama-bench` binary, targeting the Q8_0 `mul_mat_vec_q` specialization with
one launch and the basic section set. The driver rejected access with
`ERR_NVGPUCTRPERM`; the capture produced no `.ncu-rep`. `sudo -n true` reports
that a password is required. No driver setting was changed. This is an access
policy blocker, not a kernel or build error.

After the output-shadow experiment, NCU was retried on 2026-11-30 with the
separate clean CUDA 12.9 baseline build, graphs disabled, one filtered
`mul_mat_vec_q` launch, and `--set basic`. NCU connected to the real benchmark
process but again returned `ERR_NVGPUCTRPERM` and produced no report. The exact
command, stdout/stderr, status, and before/after `nvidia-smi` snapshots are in
`results/ncu/20261130T-user-retry-q8/`. No profiling, driver, or clock setting
was changed.

At this point the counter investigation remained blocked pending authorized
administrator access. Subsequent output-only shadow experiments are recorded
in the section below; they did not modify the existing matvec kernels and do
not supersede the need for NCU counters before custom matvec development.


## Runtime output-embedding shadow experiments (2026-11-30)

The Q8_0 tied token embedding is both the input embedding and output
projection. Requantizing the GGUF changes both uses; a runtime shadow lets
input token lookup retain Q8_0 while testing a smaller output matrix only.
The hypothesis is that reducing Q8_0 output traffic helps because the observed
270,172,160-byte output matvec takes a median 1.591 ms (about 170 GB/s, or
roughly 88% of the GTX 1660's specified 192 GB/s peak). This is a roofline
estimate from the tensor size and Nsight Systems duration, not a direct NCU
counter measurement.

Implementation is confined to `work/llama-tu116-exp`, branch
`experiment/tu116-q4-mmvq`, based on the pinned upstream revision. The new
opt-in paths in `ggml/src/ggml-cuda/mmvq.cu` convert only the exact
`token_embd.weight` tensor with shape `[1024, 248320]`, store a persistent
shadow allocation with the owning CUDA buffer, and dispatch single-token
output matvecs to upstream Q5_0 or Q4_0 MMVQ. Input lookups still use the
original Q8_0 storage. Enable Q5 with `GGML_CUDA_TU116_Q5_SHADOW=1`; enable Q4
with `GGML_CUDA_TU116_Q4_SHADOW=1`. The optional
`GGML_CUDA_TU116_Q5_SHADOW_DUMP` or `GGML_CUDA_TU116_Q4_SHADOW_DUMP` path is
for byte-validation only and synchronizes/copies the shadow to disk.

Both experimental conversions were checked against the corresponding offline
requantized GGUF tensor. Q5_0 matched all 174,817,280 bytes exactly
(SHA-256 `70a8dfc451683131965fbf7d16337e554e143cdffb2e5e9afe2f1671f4b2eacf`);
Q4_0 matched all 143,032,320 bytes exactly (SHA-256
`9387823f3401b6bf3db95deade65063c9f1747b9cd0299058e6e417e2b0f36e7`). This
also confirms that the CUDA block conversion agrees with the existing
quantizer, rather than merely producing numerically plausible values.

The CUDA 12.9 experimental build is
`work/build-tu116-exp-q5shadow` (forced MMQ, CUDA graphs enabled, CUDA
architectures `61-virtual;80-virtual`, runtime GTX 1660 SM75). The tested
`llama-bench` SHA-256 is
`93c103bf060d7b98e311ec43b166e98ec218ac1326e075db56597868123a5183`;
`llama-perplexity` is
`983bb3a4a98387adb2d875e419dc5295d9b834e357a5900acff54e2801ef2225`, and
`llama-cli` is
`f0e704d0c530696b66cc9d344c8e39682aad20fe978ac523fa2063180d2762e0`. The
worktree diff SHA-256 at this handoff is
`0e459fff268bce2b56e6ccabaa4e76a972f3fe827fff1b0af99df3900998b3c1`. Full
raw logs, JSON, telemetry, and tensor dumps are under
`results/20261130T-q5-shadow/` (ignored by git). The original model hash remains
`57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf`.

### Measurements and decisions

- Q5_0 output-only shadow, TG256 A/B/A on one binary: 160.890879 / 179.040233
  / 160.917121 tok/s. Candidate is +11.27% versus the A mean and A/A drift is
  +0.02%; still below the >200 target. The desktop GPU had unrelated activity
  during these tests, so this is diagnostic, not acceptance data.
- Q5_0 PP512 A/B/A: 4560.62 / 4509.39 / 4276.99 t/s; A/A drift is -6.22%, so
  PP512 preservation is inconclusive in this run. Q5_0 PP2048 A/B/A was
  4062.95 / 4006.21 / 4006.15 t/s (-0.70% candidate versus the A mean; A/A
  drift -1.40%). The shadow guard is single-token-only, so these prompt runs
  use the unmodified Q8_0 path.
- Q5_0 single-token microbatch eight-chunk PPL (`-ub 1`): 21.8392 with shadow
  disabled and 21.8760 enabled (+0.17%). This passes the preliminary 1%
  screen. A deterministic 64-token CLI comparison generated identical text
  for the runtime shadow and the offline Q5_0 output-weight model. Both differ
  from the unmodified Q8_0 output in this short sample; this is not broad task
  validation.
- Q4_0 output-only shadow, TG256 A/B/A: 158.614989 / 177.785710 / 160.984408
  tok/s (+11.26%; A/A +1.49%) under the same unrelated desktop GPU activity.
  It did not outperform Q5_0 and did not reach 200 tok/s. Single-token PPL
  changed from 21.8392 to 22.1877 (+1.60%), outside the preliminary screen.
  Reject Q4_0 output shadow.
- An earlier derived GGUF where Q4_0 also changed the input embedding had
  PPL +1.535% and was rejected. A derived Q5_0 GGUF changing both input and
  output had PPL +0.609% and diagnostic TG +13.51%, but did not reach 200.
  Runtime Q5_0 is preferable because it leaves the input embedding unchanged.

The target remains unmet. These tests measure dispatch to existing Q5_0/Q4_0
MMVQ kernels; they do not implement a new custom matvec. A fresh authorized
Nsight Compute capture is now available and its basic counters are summarized
below. Do not change installed drivers, profiling permissions, clocks, or boot
settings. The next step is one controlled Q4_0 warp-count tuning experiment in
the isolated worktree, based on the measured register and occupancy limits;
collect scheduler and warp-stall counters before broadening the change.

### Nsight Systems fallback comparison

Since NCU remained unavailable, a short `nsys profile` comparison was captured
with graphs disabled, one 32-token decode, and the same experimental binary
with the Q5 shadow off/on. Reports are in
`results/20261130T-q5-shadow/nsys-decode/`. The Q8_0 output matvec median was
1.830 ms (33 instances); the Q5_0 output matvec median was 1.012 ms (33
instances), while the one-time Q8_0-to-Q5_0 converter took 9.96 ms. On these
profiled durations, the converter amortizes after roughly 13 generated tokens.
The output matvec's reduced per-token time is consistent with the measured
TG256 improvement, but the short nsys run had unrelated GPU activity and its
end-to-end 134.65 versus 168.22 tok/s results are not comparable acceptance
data. The profile does not measure physical DRAM transactions or counters.

With the Q5 output matvec reduced, the three dominant Q4_0 MMVQ groups
account for about 50% of decode kernel time in this short trace. NCU has now
confirmed a mixed picture: one group is near DRAM bandwidth, while two groups
have lower bandwidth and achieved occupancy. This motivates a narrow warp
count experiment, with scheduler/warp-state metrics to follow.

### Authorized Nsight Compute counters (2026-11-30)

The machine owner ran the four filtered captures with CUDA graphs disabled,
the clean CUDA 12.9 baseline build, `--set basic`, and one matching launch per
report. NCU collected nine passes for each launch on the real GTX 1660. Raw
reports (`.ncu-repz`), CSV exports, and launch logs are under
`results/ncu/20261130T075008Z-authorized/`. Nsight Compute 2026.4 emits the
compressed `.ncu-repz` suffix; an initial export glob expected `.ncu-rep`, so
the reports were imported directly and exported successfully to CSV.

| Kernel specialization | Grid / block | DRAM throughput | SM compute | Duration | Regs/thread | Static shared | Theoretical / achieved occupancy |
|---|---|---:|---:|---:|---:|---:|---:|
| Q8_0 output, `(8,1,0,0,0)` | 248,320 / 128 | 89.28% | 47.26% | 1.61 ms | 64 | 384 B | 100% / 81.79% |
| Q4_0 fused `small_k`, `(2,1,1,1,0)` | 896 / 128 | 64.69% | 24.59% | 40.29 µs | 72 | 3,072 B | 87.50% / 73.61% |
| Q4_0 `small_k`, `(2,1,0,1,0)` | 1,536 / 128 | 81.75% | 31.98% | 27.07 µs | 62 | 1,536 B | 100% / 86.48% |
| Q4_0 fused, `(2,1,1,0,0)` | 1,024 / 128 | 59.63% | 34.45% | 10.53 µs | 40 | 768 B | 100% / 65.21% |

The Q8_0 output matvec is confirmed DRAM-bandwidth-bound: 89.28% DRAM
throughput, low relative SM compute utilization, and measured 1.61 ms for the
270 MB matrix. The Q4_0 `small_k` non-fused kernel is also substantially
memory-bound at 81.75%. The fused `small_k` group is capped by registers at
seven resident blocks per SM (theoretical occupancy 87.5%), yet achieves only
73.61% occupancy and 64.69% DRAM throughput. The fused non-`small_k` group
achieves 65.21% occupancy despite a 100% theoretical limit and only 59.63%
DRAM throughput. Basic counters do not reveal eligible-warps-per-scheduler or
stall reasons, so do not infer the latter group's cause yet.

The first isolated kernel-configuration experiment is complete; see the next
section. A detailed NCU capture of the fused normal-K path and subsequent
layout probes are documented below. The stall counters now identify latency
as the limiter, while several warp/row-width probes failed to improve decode.

### TU116 Q4_0 two-warp MMVQ experiment (2026-11-30)

In the isolated `work/llama-tu116-exp` worktree, a compile-time guarded
experiment changed `calc_nwarps()` from four to two for generic-table Q4_0
single-destination small-K MMVQ. The existing four-warp executable in
`work/build-tu116-exp-q5shadow` served as A; candidate B was built separately
in `work/build-tu116-exp-q4-2warp` with
`GGML_CUDA_TU116_Q4_2WARPS`. Both use the same pinned upstream revision,
CUDA 12.9, forced MMQ, CUDA graphs, and model. The guard changes the launch
configuration only; it does not change quantized weights or arithmetic.

Raw logs and benchmark JSON are under `results/20261130T-q4-2warp/` (ignored
by git). The candidate `llama-bench` SHA-256 is
`fa2af1074e10b48ab8f94de158bd216af6eb4436c1cc230334686a24fe9870f4` and the
candidate `llama-perplexity` SHA-256 is
`dfc2b44147224807f09c0f033732d49c912a4cf85a7e6c7ffc2e491b7ee09977`.
Benchmark settings were `-ngl 99 -t 8 -b 512 -ub 512 -fa auto`; TG used 256
tokens, PP used 512 or 2048 tokens. Initial passes used three repetitions,
follow-up TG and PP512 checks used five.

| Workload | Four-warp A | Two-warp B | Difference |
|---|---:|---:|---:|
| TG256 (mean of two runs) | 175.38 tok/s | 180.34 tok/s | +2.83% |
| PP512 (mean of three runs) | 4,862.21 tok/s | 4,767.98 tok/s | -1.94% |
| PP2048 (A/B) | 4,494.50 tok/s | 4,492.89 tok/s | -0.04% |

TG candidate runs were 179.76 tok/s at three repetitions and 180.91 tok/s at
five; A runs were 174.90 and 175.85 tok/s. The gain repeats, but is too small
to approach the 200 tok/s objective. PP512's initial B run was low (4,658.88
tok/s); a five-repetition repeat reached 4,790.22, and a matched five-repeat
A/B check measured 4,858.72 versus 4,854.84 tok/s. This suggests no material
PP512 effect from the single-destination guard; including the noisy initial
B run gives the conservative aggregate above. PP2048 was neutral.

On the fixed eight-chunk corpus with `-ub 1`, both four-warp A and candidate B
reported PPL 21.8392, with identical per-chunk values. This is a focused
single-token-path quality check, not broad task validation. The compile-time
guard and candidate build remain experimental; do not promote this tuning as
the project result. Retain it as a measured positive variant for future
benchmarking. The >200 tok/s goal remains unmet.

The NCU basic set does not explain why the fused non-small-K Q4_0 launch has
65.21% achieved occupancy while its theoretical limit is 100%. The next
profiling step is to repeat that single matching launch with scheduler, warp
stall, instruction, and memory-workload sections. This is needed before
choosing the first new custom matvec design.

The first detailed-section attempt on 2026-11-30 ran the benchmark but matched
no kernels: the filter omitted NCU's demangled template type annotations. The
available-kernel list did confirm the target signature as
`mul_mat_vec_q<(ggml_type)2, (int)1, (bool)1, (bool)0, (bool)0>`. The corrected
escaped-literal filter and reproducible command are in `docs/CODEX_HANDOFF.md`;
no detailed counters were collected in this attempt.

The corrected detailed capture is
`results/ncu/20261130T-q4-detail/q4-fused.ncu-repz`; its fully expanded CSV is
`q4-fused-all.csv` (use `--print-details all` when importing). It profiled the
fused normal-K Q4_0 launch `(2,1,1,0,0)`, grid 1,024, block 128, on SM 7.5.
The important measurements are:

- Scheduler: 5.51 active warps per scheduler out of a theoretical 8, but only
  0.93 eligible; at least one warp was eligible 41.04% of cycles, and no warp
  was eligible 58.96% of cycles. Issue rate was 0.41 warps/scheduler/cycle.
- Warp stalls: long scoreboard is the largest reason (5.50 stall instructions
  per issue-active cycle; 119 sampled not-issued warp samples), followed by
  wait (1.49) and barrier (0.88). There were zero register or shared-memory
  spills.
- Memory: 130.37 GB/s, 68.02% of maximum bandwidth, 23.26% memory busy,
  26.34% memory-pipe busy; L1/TEX hit rate 93.20%, L2 hit 10.04%.

This is a memory-latency-limited kernel, not a saturated-bandwidth kernel:
L1TEX dependencies leave the schedulers without eligible warps despite
moderate bandwidth use. NVIDIA defines long-scoreboard stalls as waiting on
L1TEX operations and recommends locating their producers and hiding latency
with locality, ILP, unrolling, or pipelining ([Nsight Compute Profiling
Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#warp-stall-reasons)).
The counters do not identify an individual source line; preserve the report
and use its SASS/source view if a later variant needs instruction-level
attribution.

### Follow-up launch and layout probes (2026-11-30)

Several isolated variants tested ways to expose more concurrent Q4_0 work.
Each uses a dedicated candidate build, the original Q4_0 model, and A/B/A
TG256, PP512, and PP2048 measurements. None reached the decode target.

| Variant | TG256 result | PP512 | PP2048 | Decision |
|---|---:|---:|---:|---|
| Eight warps for normal-K Q4_0, four-warp A mean 178.06 | 176.63 (-0.80%) | +1.38% | +1.08% | Reject: no decode gain |
| Two rows per CTA, four-warp A mean 159.28 | 158.81 (-0.29%) | +0.13% | -0.31% | Reject: neutral |
| Four rows per CTA, four-warp A mean 159.27 | 159.11 (-0.10%) | +0.49% | -0.02% | Reject: neutral |
| Q4_0 VDR4 (four chunks/thread), four-warp A mean 164.99 | 159.33 (-3.43%) | -0.82% | +0.05% | Reject: decode regression |

These trials do not falsify the NCU result; simply increasing CTA warps,
independent rows, or per-thread chunk width did not hide enough latency in the
full-model decode path. Their raw files are under `results/20261130T-q4-fused-8warp/`,
`results/20261130T-q4-2rows/`, `results/20261130T-q4-4rows/`, and
`results/20261130T-q4-vdr4/` (ignored by git).

An earlier combined trial was labeled as Q4 two-warp plus Q5 output shadow
and reported 193.52 tok/s across its candidate runs. Later inspection found
that its A build directory was configured with `GGML_CUDA_TU116_Q4_TWO_ROWS`,
which changes normal-K rows per CTA rather than the small-K warp count. Keep
its raw data in `results/20261130T-q5-plus-q4-2warp/`, but do not attribute it
to the Q4 two-warp small-K layout. The correctly paired experiment is recorded
at the end of this log.

This profile motivated a detailed Q5_0 output-shadow capture before selecting
the final combined layout. The corrected NCU report and its interpretation
follow below.

### Q5_0 output NCU and one-warp layouts (2026-11-30)

The corrected Q5_0 output-shadow profile is
`results/ncu/20261130T-q5-output/q5-output.ncu-repz`; expanded counters are in
`q5-output-all.csv`. The filtered kernel was `mul_mat_vec_q<6,1,0,1,0>`,
grid 62,080, block 128 (four warps and four output rows). It measured 173.81
GB/s (90.37% of peak), 30.02% memory busy, 40.41% memory-pipe busy, 88.83%
L1/TEX hit rate, and 2% L2 hit rate. The scheduler averaged 5.13 active but
only 0.45 eligible warps per scheduler; no warp was eligible for 66.29% of
cycles. Barrier stalls were largest at 6.88 per issue-active cycle, followed
by long scoreboard at 4.62; there were no spills. This Q5 output matvec is
close to the DRAM roofline and also pays a substantial inter-warp barrier.

With `GGML_CUDA_TU116_Q5_1WARP_OUTPUT`, the Q5 output path uses one warp per
row and skips the inter-warp barrier. With Q5 shadow enabled, isolated A/B/A
TG256 measured 196.50 / 198.52 / 198.20 tok/s; the 0.59% difference was within
run variation. Combined with the Q4 two-warp small-K layout, the first
five-repeat A/B/A measured 198.260 / 199.882 / 199.318 tok/s; a confirmation
measured 198.608 / 199.206 / 199.809. Across both candidate runs B averaged
199.54 tok/s versus 198.55 for bracket A means (+0.50%). PP512 was +0.04%
and PP2048 +1.06% in the first set; PPL was 21.8760 for both. This layout
alone did not robustly exceed 200.

The `GGML_CUDA_TU116_Q5_2WARPS_OUTPUT` comparison, combined with Q4 two-warp,
measured 198.218 / 198.789 / 198.318 tok/s in A/B/A (+0.26%). PP512 was
-1.18%, PP2048 +0.40%. It did not improve decode enough to justify the extra
layout.

### Corrected combined Q4_0/Q5_0 A/B/A (2026-11-30)

The first Q4 one-warp comparison used an incorrectly configured A build: the
build path named `q4-2warp-q5-1warp` had `GGML_CUDA_TU116_Q4_TWO_ROWS` in its
CMake cache, not `GGML_CUDA_TU116_Q4_2WARPS`. Its A/B/A and Nsight traces are
preserved under `results/20261130T-q4-1warp-q5-1warp/`,
`results/20261130T-q4-1warp-q5-1warp-confirm/`, and
`results/20261130T-q4-1warp-q5-1warp-prefill-profile/`, but they are not a
valid isolation of Q4 warp count. This was found by inspecting the actual
NVCC compile definitions; no raw data was overwritten.

Added a source-file-scoped CMake option for `GGML_CUDA_TU116_Q4_2WARPS` and
built a correctly isolated comparison. A uses the default four-warp Q4_0
small-K path plus the one-warp Q5_0 output shadow. B changes only Q4_0 small-K
to two warps. Both use the Q5 output shadow (`GGML_CUDA_TU116_Q5_SHADOW=1`),
CUDA 12.9, the pinned source revision, forced MMQ, CUDA graphs, and the same
GTX 1660/model/bench parameters. Build caches, exact macro lines, binary hashes,
telemetry, and all raw JSON/stderr are in
`results/20261130T-q4-2warp-q5-1warp-final-aba/`.

| Workload | A1 / B / A2 | B vs mean of A brackets |
|---|---:|---:|
| TG256 (tok/s) | 198.989 / 205.819 / 199.222 | +3.37% |
| PP512 (tok/s) | 4978.70 / 4926.12 / 4848.12 | +0.26% |
| PP2048 (tok/s) | 4483.60 / 4483.17 / 4511.45 | -0.32% |

This is the accepted experimental performance result: Q4 two-warp + Q5 output
shadow averaged 205.82 tok/s in its candidate B run, above 200, while its A
brackets averaged 199.11 tok/s. PP512 and PP2048 remain within the measured
A/A variation and the candidate does not trade away the established prompt
processing result. This is the first correctly isolated combined A/B/A to
meet the decode target.

Quality evidence on the same fixed corpus is stronger than the earlier
eight-chunk screen. With `-ub 1`, `--chunks 32`, `n_ctx=512`, original Q8_0
output scored PPL 18.7185 +/- 0.63296; Q5_0 output shadow plus Q4 two-warp
scored 18.7591 +/- 0.63368 (+0.217%). The eight-chunk Q5 comparison was
21.8760 for the accepted A and 21.8894 for the rejected Q4 one-warp layout.
For the fixed 64-token prompt, default Q4 plus Q5 shadow and Q4 two-warp plus
Q5 shadow produced byte-identical generated content with seed 123 and
temperature 0, after removing only the CLI timing line. Both saved content
hashes are `6d1083c0261a0851177341d9028407a539b499c42ecf895f8fa6a3527d92f9d2`.

The Q4 one-warp layout is rejected: it was slower than the correctly matched
two-warp candidate (203.65 vs 205.82 tok/s) and its PP512 result was lower.
Do not use the misconfigured earlier pair for causal conclusions. The user
goal of more than 200 generated tok/s on the GTX 1660 is reached for this
experimental configuration with prefill retained and no measured quality
regression beyond the +0.217% PPL shift. Broader application-specific task
validation is still advisable before treating this experiment as a release
default. This is launch-layout tuning of existing upstream MMVQ, not a new
custom dot-product kernel.

The shareable source diff is
`patches/llama.cpp-918fe468d-tu116-experiments.patch`, parented on the exact
revision above. Its SHA-256 is
`e1ebcb35231f1c9f6c57929f2282ae1c8a10234058850e2f3e586ed4cb10a043`; it
passed `git apply --unidiff-zero --check` against the clean pinned checkout. Reproduction
instructions and compile/runtime flags are in `patches/README.md`.

### Q4_0 paired K-block ILP probe (2026-11-30)

Hypothesis: the Q4_0 normal-K/fused MMVQ path has exposed L1TEX dependency
latency (see the NCU evidence above), so each thread may benefit from issuing
loads for two independent K blocks before accumulating either result. The
probe keeps the upstream VDR2 decode and Q4_0/Q8_1 dot helper, pairs each
thread's K block with the block one `blocks_per_iter` stride later, and
retains the single-block tail path. It is compile-time gated to Q4_0,
`ncols_dst == 1`, normal-K; the known-good two-warp small-K Q4 and one-warp
Q5 output choices remain enabled. This avoids repeating the rejected VDR4
experiment, which widened each thread's vector width and regressed throughput.

The implementation is in the isolated pinned-source worktree
`work/llama-tu116-q4-pair-ilp` (`GGML_CUDA_TU116_Q4_PAIR_ILP=ON`), with a
separate build at `work/build-tu116-exp-q4-pair-ilp`. `mmvq.cu` compiled with
`GGML_CUDA_TU116_Q4_2WARPS;GGML_CUDA_TU116_Q4_PAIR_ILP;GGML_CUDA_TU116_Q5_1WARP_OUTPUT`;
`git diff --check` passed. The baseline binary/build was not modified.

Two alternating benchmark sweeps (A/B/A followed by B/A/B), five samples per
point, used the Q4_0 model, Q5 output shadow, CUDA 12.9, forced MMQ, graphs,
and identical GTX 1660 settings. Means combine all three baseline points and
all three pair-ILP points:

| Workload | Baseline A mean | Pair-ILP B mean | Change |
|---|---:|---:|---:|
| TG256 | 211.145 t/s | 212.802 t/s | +0.785% |
| PP512 | 5143.893 t/s | 5113.836 t/s | -0.584% |
| PP2048 | 4648.679 t/s | 4679.460 t/s | +0.662% |

The two decode orders agree on a small positive effect: A/B/A was 210.93 vs
213.05 t/s (+1.00%); reverse B/A/B was 211.57 vs 212.68 t/s (+0.52%). Prefill
changes remain within observed bracket variation.

Correctness evidence: on the fixed 32-chunk corpus, baseline and pair-ILP
both score PPL 18.7591 +/- 0.63368 (`-ub 1`, context 512). All 32 printed
per-chunk PPL values match at the reported precision. Raw logs, all benchmark
JSON files, stderr, telemetry, copied CMake caches, compile macro evidence,
and executable hashes are under
`results/20261130T-q4-pair-ilp/`.

The candidate Nsight Compute report is
`results/20261130T-q4-pair-ilp/ncu/q4-fused-pair-ilp.ncu-repz`; its imported
details and the baseline's imported details are saved alongside the reports.
Both selected the same fused normal-K Q4_0 specialization and launch shape:
`mul_mat_vec_q<2, 1, 1, 0, 0>`, grid `(1024, 1, 1)`, block `(32, 4, 1)`.
First-launch comparison (fallback-only; diagnostic, not evidence for pair-ILP):

| NCU metric | Baseline | Pair-ILP | Change |
|---|---:|---:|---:|
| Stall Long Scoreboard (cycles per issued instruction) | 5.50 | 5.06 | -8.0% |
| Eligible warps per scheduler | 0.93 | 1.00 | +7.5% |
| Issued warps per scheduler | 0.41 | 0.43 | +4.9% |
| Long-scoreboard not-issued samples | 119 | 102 | -14.3% |
| Max Bandwidth | 68.02% | 67.99% | -0.03 pp |
| Memory Throughput | 130.37 GB/s | 119.82 GB/s | -8.1% |
| Instructions Executed | 717,824 | 765,952 | +6.7% |
| Local memory spills | 0 | 0 | none |

SASS inspection changed the interpretation: although this is the same kernel
specialization and launch geometry, the pair-specific second dot path did
not execute in this captured launch. The candidate report shows four dynamic
`IDP.4A` instructions in the active dot path, exactly like baseline, while the
additional pair-path `IDP.4A` instructions have zero dynamic execution count.
The `kbx1 < blocks_per_row_x` test therefore selected the single-block
fallback in this launch. The counter deltas above cannot be attributed to
paired ILP and are not evidence that the custom path reduced stalls.

The full-model A/B/A and B/A/B timings remain evidence of a small end-to-end
effect, and PPL remains unchanged, but the causal counter check is incomplete.
Keep the change as an opt-in experiment only. A follow-up report,
`results/20261130T-q4-pair-ilp/ncu/q4-fused-pair-ilp-first32.ncu-repz`, contains
32 matching launches. SASS shows the pair path first executes at matching
launch 2: it has 12 dynamic `IDP.4A` instructions (including the eight from
the second dot) versus four in launch 1. The detailed metrics for that launch
are 876,544 instructions, 0.85 eligible warps/scheduler, 12.60 long-scoreboard
stall cycles per issued instruction, and 75.67% max bandwidth. Matched baseline
launch 2 is in
`results/20261130T-q4-pair-ilp/ncu/q4-fused-baseline-launch2.ncu-repz`:

| NCU metric | Baseline | Pair-ILP | Change |
|---|---:|---:|---:|
| Active SASS IDP.4A opcode locations | 4 | 12 | paired path active |
| Dynamic IDP.4A executions | 28,672 | 28,672 | same dot work |
| Instructions Executed | 880,640 | 876,544 | -0.46% |
| Eligible warps per scheduler | 0.62 | 0.85 | +37.1% |
| Issued warps per scheduler | 0.31 | 0.42 | +35.5% |
| Long-scoreboard not-issued samples | 234 | 193 | -17.5% |
| Stall Long Scoreboard (cycles/instruction) | 9.94 | 12.60 | +26.8% |
| Warp Cycles Per Issued Instruction | 19.01 | 21.02 | +10.6% |
| Max Bandwidth | 75.27% | 75.67% | +0.40 pp |
| Memory Throughput | 132.52 GB/s | 146.68 GB/s | +10.7% |
| Local memory spills | 0 | 0 | none |

The pair path executes and conserves total dynamic dot work. This single
matched launch has mixed scheduler metrics, so it is not sufficient to decide
whether ILP helps across layers. The first-32 candidate capture command was:

```bash
mkdir -p results/20261130T-q4-pair-ilp/ncu
sudo env GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_TU116_Q5_SHADOW=1 \
  /usr/local/cuda-12.9/bin/ncu \
  --section SchedulerStats --section WarpStateStats \
  --section InstructionStats --section MemoryWorkloadAnalysis \
  --kernel-name-base demangled \
  --kernel-name 'regex:.*mul_mat_vec_q<\(ggml_type\)2, \(int\)1, \(bool\)1, \(bool\)0, \(bool\)0>.*' \
  --launch-count 32 \
  --export results/20261130T-q4-pair-ilp/ncu/q4-fused-pair-ilp-first32 \
  --force-overwrite \
  work/build-tu116-exp-q4-pair-ilp/bin/llama-bench \
  -m models/Qwen3.5-0.8B-Q4_0.gguf -ngl 99 -t 8 -b 512 -ub 512 \
  -fa auto -p 0 -n 1 -r 1 -o json
```

### TU116 Q4 pair-ILP split-accumulator follow-up (2026-11-30)

Hypothesis: the paired helper computes two independent dot results, but both
were added serially to one running accumulator. A separate accumulator for
the second result could break that dependency chain. This change was tested in
the isolated `work/llama-tu116-q4-split-accum` worktree, based on pinned
revision `918fe468dbaae80bcdaf975c1b368023f2578ead`, with a fresh build at
`work/build-tu116-exp-q4-split-accum`. It retained the same two-warp Q4,
pair-ILP, and one-warp Q5 output-shadow build settings. The existing pair-ILP
binary was A; split-accum was B.

Six interleaved TG256 runs (A/B/A then B/A/B, five samples per run) produced:

| Run | A: pair-ILP | B: split-accum |
|---|---:|---:|
| 1 | 208.419 t/s | 195.740 t/s |
| 2 | 197.774 t/s | 204.806 t/s |
| 3 | 209.098 t/s | 209.088 t/s |
| Combined 15-sample mean | 205.097 t/s | 203.211 t/s |

Split-accum averaged -0.920%; block-to-block shifts were large and the
candidate did not show a consistent advantage. Reject this variant. No
prefill sweep was run because the candidate failed its primary decode screen.
The fixed 32-chunk corpus check measured candidate PPL 18.7532 +/- 0.63345,
close to pair-ILP's 18.7591 +/- 0.63368; this small difference is consistent
with floating-point sum reassociation and does not indicate a material quality
regression. Raw JSON, stderr, PPL output, exact commands, build settings, and
binary/source hashes are in `results/20261130T-q4-split-accum/`.

While preparing this experiment, applying the checked-in pair-ILP patch to a
clean pinned checkout failed because its zero-context hunks were malformed.
The patch was regenerated from the validated pair-ILP worktree diff and
verified with `git apply --check`, application, and `git diff --check` in a
fresh pinned worktree. Its checksum sidecar was updated. The working source
and builds were not modified by this packaging fix.

The accepted pair-ILP capture's active path has four IDP.4A instructions in
serial chains. This led to the next experiment below. Keep pair-ILP opt-in,
keep split-accum rejected, and preserve the existing >200 t/s configuration.
No installed kernel update or reboot is needed.

### TU116 Q4 pair-ILP explicit dp4a interleaving (2026-11-30)

The active-path Nsight SASS showed the paired Q4 helper issuing its integer
dot-product instructions in serial chains. To test whether scheduling the two
independent K-block chains between each other's dependent IDP.4A operations
would improve latency hiding, a new helper explicitly alternates the two
`ggml_cuda_dp4a` accumulators. This candidate is in the isolated
`work/llama-tu116-q4-pair-interleave` worktree and build
`work/build-tu116-exp-q4-pair-interleave`; it retains the measured pair-ILP,
Q4 two-warp, and Q5 one-warp output settings.

The generated PTX for the active fused Q4 specialization confirms that the two
`dp4a` chains alternate (see instructions around lines 1815620-1815647 in
`results/20261130T-q4-pair-interleave/q4-pair-interleave-ptx.txt`). This
provides compiler-level evidence that the intended schedule was generated.
Six interleaved TG256 runs (A/B/A then B/A/B, five samples each) found no
decode gain:

| Run | Pair-ILP A | Interleaved B |
|---|---:|---:|
| 1 | 209.123 t/s | 208.459 t/s |
| 2 | 209.307 t/s | 209.605 t/s |
| 3 | 208.532 t/s | 207.772 t/s |
| Combined 15-sample mean | 208.987 t/s | 208.612 t/s |

The candidate averaged -0.180%, within run variation; reject it and do not
run prefill sweeps. Fixed 32-chunk PPL was 18.7591 +/- 0.63368, matching the
recorded pair-ILP PPL at reported precision. This run did not separately diff
per-chunk outputs. The first compile failed because half-to-float promotion
made the new scale expression ambiguous; explicit float temporaries fixed
the compile, after which the CUDA backend and both benchmark/perplexity
executables built successfully. Logs, JSON, PPL, source patch, arguments, and
hashes are in `results/20261130T-q4-pair-interleave/`.

An unprivileged Nsight Compute attempt on this binary failed with
`ERR_NVGPUCTRPERM`; no system or driver settings were changed. The remaining
next step is to profile one active pair launch with sudo, checking whether
actual SM75 SASS preserves PTX-level alternation and whether scoreboard
counters move. Do not pursue another schedule variant without that evidence.
Pair-ILP remains opt-in; the >200 t/s project target remains met by the
separate validated Q4 two-warp/Q5-shadow configuration.

Run the following command from the repository root to capture the candidate's
second matching fused Q4 launch (the first launch takes the fallback path):

```bash
sudo env GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_TU116_Q5_SHADOW=1 \
  /usr/local/cuda-12.9/bin/ncu \
  --section SchedulerStats --section WarpStateStats \
  --section InstructionStats --section MemoryWorkloadAnalysis \
  --kernel-name-base demangled \
  --kernel-name 'regex:.*mul_mat_vec_q<\(ggml_type\)2, \(int\)1, \(bool\)1, \(bool\)0, \(bool\)0>.*' \
  --launch-skip 1 --launch-count 1 \
  --export results/20261130T-q4-pair-interleave/ncu-interleaved-launch2 \
  --force-overwrite \
  work/build-tu116-exp-q4-pair-interleave/bin/llama-bench \
  -m models/Qwen3.5-0.8B-Q4_0.gguf -ngl 99 -t 8 -b 512 -ub 512 \
  -fa auto -p 0 -n 1 -r 1 -o json
```

### Qwen3.5 4B Q4_K_M benchmark (2026-11-30)

The user requested a benchmark of
[`Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-GGUF`](https://huggingface.co/Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-GGUF)
as a possible model for a downstream MoE agent. The repository revision used
was `cd70250b528abda79bc0390af5031c40e0a73edc`; the downloaded file was
`Qwen3.5-4B.Q4_K_M.gguf`, SHA256
`e1a4a9886699fecb153747ae97aeb413a7e6bd69da80037aa66cef9a3c656d85`.
Weights remain under the ignored `models/benchmarks/` tree and are not tracked.
The loader identifies the model as `qwen35 4B Q4_K - Medium`, with
4,205,751,296 parameters and 2,696,546,304 model bytes.

Compared the unchanged `stock-cuda12` build (CUDA 12.9, SM75, forced MMQ off)
against the unchanged `pascal-mmq` build (same source and CUDA compiler,
`61-virtual;80-virtual`, forced MMQ on). Both use pinned llama.cpp revision
`918fe468dbaae80bcdaf975c1b368023f2578ead`, full GPU offload (`-ngl 99`),
8 CPU threads, batch and ubatch 512, and Flash Attention auto. Each capture
used `-p 512,2048 -n 256 -r 3`, yielding PP512, PP2048, and TG256 rows. Run
order was A1/B1/A2/B2/A3/B3, where A is stock-cuda12 and B is pascal-mmq.
The table uses the mean of the three per-capture `avg_ts` values for each
metric; ranges show those three capture means.

| Metric | Stock CUDA 12 | Pascal PTX + forced MMQ | Change | Capture-mean range (A / B) |
|---|---:|---:|---:|---:|
| PP512 | 255.525 t/s | 895.994 t/s | +250.65% | 255.160–256.214 / 880.797–909.184 |
| PP2048 | 250.708 t/s | 866.410 t/s | +245.58% | 249.972–251.787 / 852.309–874.853 |
| TG256 | 50.800 t/s | 48.141 t/s | -5.23% | 50.494–50.998 / 47.830–48.491 |

The large prefill difference reproduces the project's Pascal-PTX/forced-MMQ
advantage on this model. Decode is modestly slower with that policy. This is a
comparison of two upstream build policies, not evidence for the custom Q4_0
or Q5_0 kernels: Q4_K_M uses different quantized matrix paths. Do not claim a
custom-kernel speedup from these measurements.

The desktop was left running. Before the run, GPU utilization fluctuated around
16–19%, with Artcraft using about 200 MiB; benchmark telemetry records 258
samples and the expected near-100% utilization while llama-bench was active.
This activity is a measurement caveat, though the three-capture ranges are
well separated for PP and TG. No user process was stopped and no system,
driver, clock, or installed kernel was changed. Raw JSON, stderr, build caches,
source revisions, executable hashes, GPU snapshots, and telemetry are in
`results/20261130T-qwen35-4b-q4km/paired-matrix/`.

A Jinja chat-template smoke using the existing project-best CLI build completed
a concise C assignment-vs-comparison explanation and corrected code at
46.7 generated tok/s. The initial 128-token smoke had cut off its response;
the follow-up used a 512-token allowance and completed. This is a loader,
template, and single-task sanity check, not a broad quality or tool-use
evaluation. Its transcript is in
`results/20261130T-qwen35-4b-q4km/chat-smoke-complete.log`.

Next work for the 4B agent-model candidate is a small fixed task set that
checks answer correctness, structured output, and tool-call behavior, plus a
context-length and memory-fit check. Keep those results separate from the
synthetic throughput table. The project-wide >200 t/s Qwen3.5-0.8B Q4_0 goal
remains reached; this new model has not changed or replaced that result.

The baseline first-32 capture used this command to align launches with the
candidate report:

```bash
sudo env GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_TU116_Q5_SHADOW=1 \
  /usr/local/cuda-12.9/bin/ncu \
  --section SchedulerStats --section WarpStateStats \
  --section InstructionStats --section MemoryWorkloadAnalysis \
  --kernel-name-base demangled \
  --kernel-name 'regex:.*mul_mat_vec_q<\(ggml_type\)2, \(int\)1, \(bool\)1, \(bool\)0, \(bool\)0>.*' \
  --launch-count 32 \
  --export results/20261130T-q4-pair-ilp/ncu/q4-fused-baseline-first32 \
  --force-overwrite \
  work/build-tu116-exp-q4-2warp-q5-1warp-correct/bin/llama-bench \
  -m models/Qwen3.5-0.8B-Q4_0.gguf -ngl 99 -t 8 -b 512 -ub 512 \
  -fa auto -p 0 -n 1 -r 1 -o json
```

The baseline first-32 report is now available at
`results/20261130T-q4-pair-ilp/ncu/q4-fused-baseline-first32.ncu-repz`.
Matching candidate and baseline launches by order gives 16 pair-active
candidate launches (2, 4, ..., 32); these all execute the paired path, while
the odd launches take the fallback. The table reports means across those 16
matched pair-active launches:

| NCU metric | Baseline | Pair-ILP | Change |
|---|---:|---:|---:|
| Dynamic IDP.4A executions | 28,672 | 28,672 | same dot work |
| Instructions Executed | 880,640 | 876,544 | -0.465% |
| Eligible warps per scheduler | 0.643 | 0.796 | +23.7% |
| Issued warps per scheduler | 0.309 | 0.398 | +28.7% |
| Stall Long Scoreboard (cycles/instruction) | 13.841 | 12.326 | -10.9% |
| Long-scoreboard not-issued samples | 225.69 | 214.56 | -4.9% |
| Warp Cycles Per Issued Instruction | 23.311 | 20.831 | -10.6% |
| Max Bandwidth | 82.378% | 87.504% | +5.13 pp |
| Memory Throughput | 136.57 GB/s | 145.60 GB/s | +6.61% |
| Mem Busy | 26.222% | 28.321% | +2.10 pp |
| Local memory spills | 0 | 0 | none |

The aligned multi-launch averages support the latency-hiding hypothesis:
eligible/issued warps rise, and scoreboard and warp-cycles-per-issued-
instruction metrics fall. Dynamic dot work is unchanged and there are no
local-memory spills. These are Nsight profiling samples, not independent
timing runs; the full-model decode improvement remains small (+0.785%). Keep
pair-ILP opt-in and do not make it the default. The already reached >200 t/s
project goal comes from the accepted Q4 two-warp/Q5-shadow configuration,
independent of this probe.

Next: use this evidence to choose one instruction-scheduling variant for a
separate isolated worktree, then compare it with the preserved baseline using
the established decode, prefill, and PPL checks. No installed kernel update or
reboot is needed.

### Empero Qwen3.8-35B-A3B-Distill Q4_K_M on TU116 (2026-11-30)

The user requested a local GTX 1660 benchmark of
[`empero-ai/Qwen3.8-35B-A3B-Distill-GGUF`](https://huggingface.co/empero-ai/Qwen3.8-35B-A3B-Distill-GGUF),
following an X post reporting an RTX 3060 result at 262K context. The GGUF
repo revision was `b1f9d1dcc3de8aa867669b0ab919384aeeb9b8d5`. Downloaded
`Qwen3.8-35B-A3B-Q4_K_M.gguf` (21,702,472,192 bytes; 35,505,251,456
parameters), SHA256
`196103269085bc54c9b8f49ed21e9f53e1b56b465e8b796c6d8e31e06f63cfa5`.
The publisher's `SHA256SUMS` verified successfully. The model remains in the
ignored `models/benchmarks/empero-ai-Qwen3.8-35B-A3B-Distill-GGUF/` directory.

The pinned llama.cpp revision `918fe468dbaae80bcdaf975c1b368023f2578ead`
supports `qwen35moe` and loads this GGUF without an upstream update. The
RTX-3060-like requested placement `-ngl 99 -ncmoe 26` fails on the GTX 1660:
CUDA allocation requests 7,878.90 MiB on a device with 5,753 MiB total. Keeping
all 40 MoE expert layers on CPU (`-ncmoe 40`) while leaving non-expert layers
GPU-offloaded works. The baseline available memory includes the desktop GPU
workload; no processes other than the previously started local 4B server were
stopped for these measurements.

With CUDA 12.9 Pascal PTX + forced MMQ, 12 CPU threads, batch/ubatch 512,
Flash Attention auto, Q8_0 K/V caches, `-ngl 99 -ncmoe 40`, and three repeats:

| Workload | Mean | Sample spread |
|---|---:|---:|
| PP512 | 244.38 t/s | 241.72–247.48 |
| PP2048 | 231.19 t/s | 228.96–233.44 |
| TG256 | 27.72 t/s | 27.30–28.11 |

Raw JSON, stderr, system/GPU state, exact args, and 500 ms telemetry are in
`results/20261130T-qwen38-35b-q4km/`. A three-repeat decode-only placement
check with `-ncmoe 39` averaged 28.56 t/s (27.14–29.33), overlapping the
`-ncmoe 40` samples; this is inconclusive, not an accepted placement speedup.
The earlier `-ncmoe 40` 128-token smoke measured PP128 96.03 t/s and TG128
26.40 t/s; use the longer repeated sweep above for headline figures.

The posted 262,144-token context could not be initialized on this GPU with the
tested placement and Q8_0 KV. With batch/ubatch 512, CUDA compute-buffer
allocation failed requesting 1,010 MiB; reducing both to 128 still failed on
794 MiB. These failures occurred before the complete KV cache was allocated,
so this establishes that the exact tested GPU placement does not fit, not a
measured KV-cache capacity ceiling. No `--no-kv-offload` or all-CPU 262K
fallback was benchmarked. A loopback Jinja/reasoning API smoke at 4096 context
answered `17 * 19 = 323` correctly with a complete response; first 128-token
allowance truncated the explanation, and the 256-token retry finished.
This is a sanity check, not broad quality, coding, or tool-use validation.

The result is far below the X post's 50/550 t/s figures and uses more CPU
expert offload than its 26-layer setting. Hardware, context length, and weight
placement differ, so treat this as a local feasibility benchmark rather than
an apples-to-apples comparison. Next: if the user wants a 35B local agent
evaluation, run a small fixed coding/tool-use task set at a context that fits;
do not claim 262K support on TU116 from this work. The original Qwen3.5-0.8B
project goal above 200 generated t/s remains reached and unchanged.
