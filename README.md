# TU116-Accelerator

**Faster local LLM inference on the GTX 1660. Measured on real TU116 hardware.**

This project profiles and tunes [llama.cpp](https://github.com/ggml-org/llama.cpp) for NVIDIA's 6 GB GTX 1660 (Turing, SM 7.5). It focuses on repeatable prompt-processing and token-generation results, with custom CUDA experiments kept isolated from pinned upstream source.

## Results so far

The table reports synthetic `llama-bench` throughput. `PP` is prompt processing; `TG` is token generation. Results are tokens per second. The two model comparisons use different baselines, shown explicitly.

| Model | Build policy | PP512 | PP2048 | TG256 |
|---|---|---:|---:|---:|
| [Qwen3.5-0.8B Q4_0](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF) | Default Q4 + Q5 output shadow (reference) | 4,913 | 4,498 | 199.1 |
| Qwen3.5-0.8B Q4_0 | **Q4 two-warp + Q5 output shadow** (experimental) | **4,926** | **4,483** | **205.8** |
| [Qwen3.5-4B Q4_K_M](https://huggingface.co/Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-GGUF) | Stock CUDA 12 (reference) | 255.5 | 250.7 | 50.8 |
| Qwen3.5-4B Q4_K_M | **Pascal PTX + forced MMQ** | **896.0** | **866.4** | **48.1** |

For the 0.8B model, the Q4 two-warp variant raises TG256 by **3.4%** while PP512 and PP2048 remain within about 0.3% of the reference. This reaches the project's 200 tok/s decode target on this model and quantization.

The combined Q4 two-warp/Q5-shadow configuration scored 18.7591 on a 32-chunk WikiText-2 perplexity screen, +0.217% versus the original Q8_0 output path (18.7185). Separately, Q4 two-warp and default Q4 builds matched byte-for-byte on one fixed prompt when both used the same Q5 output shadow. Broader task-quality validation remains open.

For the 4B model, Pascal PTX plus forced MMQ improves prompt processing by **about 3.5×**, while TG256 is **5.2% lower** than the stock CUDA 12 build. The 4B result is an upstream build-policy comparison; the custom Q4_0 kernel does not target this model's Q4_K_M weights. A Jinja chat-template smoke completed a small code-review task at 46.7 generated tok/s. That single task is not a broad quality evaluation.

These are measurements from one GTX 1660, not promises for other cards or workloads. See the [research log](docs/research.md) for run design, ranges, checksums, quality screens, rejected experiments, and exact commands. The project keeps model weights and raw profiling output out of Git.

## Hardware and software

- NVIDIA GeForce GTX 1660, 6 GB, TU116 / SM 7.5; no Tensor Cores
- AMD Ryzen Threadripper 1920X, 128 GB system RAM
- Pinned llama.cpp revision `918fe468dbaae80bcdaf975c1b368023f2578ead`
- CUDA 12.9 for the measured Pascal-MMQ builds

## Reproduce

The standard harness downloads and verifies the project's 0.8B reference models, builds isolated variants, and stores local JSON, environment details, and GPU telemetry under `results/`:

```bash
bash scripts/setup.sh
bash scripts/ab.sh pascal-mmq
```

The experimental Q4 two-warp and Q5 output-shadow options are opt-in and documented with build instructions in [patches/README.md](patches/README.md). The 4B model is hosted separately; its pinned model revision, SHA256, benchmark command, and A/B results are recorded in the [research log](docs/research.md#qwen35-4b-q4_k_m-benchmark).

Keep the GPU, driver, power settings, model file, and benchmark arguments fixed when comparing builds. The benchmark harness uses synthetic tokens; validate real prompts and task quality separately before choosing a model for an application.

## Project status

- **Reached:** over 200 generated tok/s for Qwen3.5-0.8B Q4_0, with the existing prompt-processing performance retained.
- **Experimental:** custom CUDA paths remain opt-in. Pair-ILP measured under 1% decode gain and is not the release default.
- **In progress:** characterize Qwen3.5-4B Q4_K_M for use as a model in a downstream MoE agent; broader task and tool-use evaluation is still needed.

No driver, firmware, clock, power, or system configuration changes are part of this project. The repository does not include model weights.
