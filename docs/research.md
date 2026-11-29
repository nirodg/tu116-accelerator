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

All pass the initial 1% PPL screen (8 chunks); this is not numerical equivalence or full task validation. Next: separate PP/TG Nsight Systems traces, quantify steady-state hot kernels and GPU idle gaps, then investigate targeted changes in a separate source worktree.
