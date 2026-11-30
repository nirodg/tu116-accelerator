<div align="center">

# Make your GTX 1660 work for local LLMs.

**Measured CUDA tuning for everyday local inference on NVIDIA TU116.**

6 GB VRAM · llama.cpp · local models · OpenAI-compatible API

</div>

This project profiles and tunes [llama.cpp](https://github.com/ggml-org/llama.cpp) for the GTX 1660. The goal is practical: clone the repo, build once, start a local model server, and connect your chat UI, editor, or agent to `localhost`.

> **On the tested GTX 1660:** Qwen3.5-0.8B Q4_0 reached **205.8 generated tokens/s**. Qwen3.5-4B Q4_K_M reached **48.1 generated tokens/s** and fits this 6 GB card with full GPU layer offload.

## Get running

### 1. Check prerequisites

You need Linux, an NVIDIA GPU with a working driver, CUDA Toolkit 12.x, and the usual build tools. For the measured GTX 16 configuration, CUDA 12.9 is the tested toolkit. `scripts/setup.sh` checks for CUDA; it does not install CUDA or change your driver.

On Ubuntu, install build tools if they are missing:

```bash
sudo apt install git cmake ninja-build build-essential curl python3 libcurl4-openssl-dev
```

If you are on Ubuntu 24.04 x86_64 and CUDA 12.9 is missing, install the toolkit from NVIDIA's repository, then verify `nvcc`. These are manual system package commands; review the apt transaction before accepting it:

```bash
curl -fLO https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install cuda-toolkit-12-9
/usr/local/cuda-12.9/bin/nvcc --version
```

Use the versioned `cuda-toolkit-12-9` package: NVIDIA documents it as the toolkit-only install. Avoid `cuda` and `cuda-12-9` here; those packages include driver packages. NVIDIA's Ubuntu procedure includes a reboot step, so plan the installation for a time when a reboot is acceptable. See the [CUDA 12.9 Ubuntu installation guide](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-installation-guide-linux/index.html) and its [package descriptions](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-installation-guide-linux/index.html).

### 2. Clone and build

```bash
git clone https://github.com/nirodg/tu116-accelerator.git
cd tu116-accelerator
bash scripts/setup.sh pascal-mmq
```

Setup pins llama.cpp, downloads the project's Qwen3.5-0.8B Q4_0/Q8_0/BF16 models, and builds `llama-cli`, `llama-server`, and the benchmark tool. This first run needs a few GB of disk space and time to compile. `pascal-mmq` uses the tested CUDA 12 Pascal PTX and forced-MMQ settings. If CUDA 12.9 is installed somewhere else, set its compiler path:

```bash
CUDA12_CUDACXX=/your/cuda-12.9/bin/nvcc bash scripts/setup.sh pascal-mmq
```

### 3. Start a local chat server

```bash
work/build-pascal-mmq/bin/llama-server \
  -m models/Qwen3.5-0.8B-Q4_0.gguf \
  -ngl 99 -t 8 -c 4096 -b 512 -ub 512 -fa auto --jinja \
  --host 127.0.0.1 --port 8080
```

Open **http://127.0.0.1:8080** for the local chat page. The server also exposes an OpenAI-compatible API at `http://127.0.0.1:8080/v1`, which you can use from local development tools and agents.

Quick API check from another terminal:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Explain this bug: if (count = limit)"}],"max_tokens":160}'
```

The server listens on loopback only. Stop it with `Ctrl-C`. For an interactive terminal chat instead, run `work/build-pascal-mmq/bin/llama-cli` with the same `-m`, `-ngl`, `-c`, and `--jinja` options.

## For stronger daily chat: the 4B model

The 0.8B model is the quick-start option. For a stronger everyday assistant, try Qwen3.5-4B Q4_K_M, the larger model benchmarked for this project. Its GGUF is about 2.7 GB and is hosted by [Jackrong on Hugging Face](https://huggingface.co/Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-GGUF). Download the pinned file and verify it:

```bash
mkdir -p models/benchmarks
curl -fL --retry 3 \
  'https://huggingface.co/Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-GGUF/resolve/cd70250b528abda79bc0390af5031c40e0a73edc/Qwen3.5-4B.Q4_K_M.gguf' \
  -o models/benchmarks/Qwen3.5-4B.Q4_K_M.gguf
echo 'e1a4a9886699fecb153747ae97aeb413a7e6bd69da80037aa66cef9a3c656d85  models/benchmarks/Qwen3.5-4B.Q4_K_M.gguf' | sha256sum -c -
```

Start it with the same local server, changing only the model path:

```bash
work/build-pascal-mmq/bin/llama-server \
  -m models/benchmarks/Qwen3.5-4B.Q4_K_M.gguf \
  -ngl 99 -t 8 -c 4096 -b 512 -ub 512 -fa auto --jinja \
  --host 127.0.0.1 --port 8080
```

On the tested GTX 1660 this model generated about **48 tokens/s**. One chat-template smoke completed a code-review prompt; broader quality and tool-use evaluation is still in progress. Model weights are downloaded locally and are never included in this repository.

## Benchmarks

Throughput below is synthetic `llama-bench` output in tokens per second. `PP` is prompt processing; `TG` is token generation. Results are from one GTX 1660 and are not guarantees for other GPUs or prompts.

| Model | Build policy | PP512 | PP2048 | TG256 |
|---|---|---:|---:|---:|
| Qwen3.5-0.8B Q4_0 | Default Q4 + Q5 output shadow (reference) | 4,913 | 4,498 | 199.1 |
| Qwen3.5-0.8B Q4_0 | **Q4 two-warp + Q5 output shadow** (experimental) | **4,926** | **4,483** | **205.8** |
| Qwen3.5-4B Q4_K_M | Stock CUDA 12 (reference) | 255.5 | 250.7 | 50.8 |
| Qwen3.5-4B Q4_K_M | **Pascal PTX + forced MMQ** | **896.0** | **866.4** | **48.1** |
| Qwen3.8-35B-A3B Q4_K_M | Pascal MMQ, 40 MoE layers CPU-offloaded | 244.4 | 231.2 | 27.7 |

The 0.8B experimental configuration is **3.4% faster at TG256**, with PP512 and PP2048 within about 0.3% of the reference. Its 32-chunk WikiText-2 perplexity changed by +0.217% versus the original Q8_0 output path, and one fixed prompt matched byte-for-byte. Wider task-quality validation remains open.

For the 4B model, Pascal PTX plus forced MMQ improved prompt processing by about **3.5×** and reduced TG256 by **5.2%** against stock CUDA 12. This is a build-policy comparison; the custom Q4_0 kernel does not target the 4B model's Q4_K_M weight path.

The exploratory 35B MoE result uses the 21.7 GB GGUF with every expert layer on the Threadripper host (`--n-cpu-moe 40`); the RTX 3060 post's `--n-cpu-moe 26` allocation does not fit on this 6 GB card. The 262K Q8-KV server context also fails GPU compute-buffer allocation here, even at batch 128. This is a short-context performance result, not a 262K-context claim; broad quality and agent-tool evaluation remain open. See [`docs/research.md`](docs/research.md) for exact conditions and raw artifacts.

## Developer workflow

Run the controlled stock → Pascal-MMQ comparison:

```bash
bash scripts/ab.sh pascal-mmq
```

Results, model checksums, build settings, and GPU telemetry are saved under the ignored `results/` directory. Use the [research log](docs/research.md) for exact runs, variance, quality checks, rejected experiments, NCU findings, and pending work.

The Q4 two-warp and Q5 output-shadow paths are opt-in experiments, not automatic defaults. Their pinned-source patch and build guide are in [patches/README.md](patches/README.md). Keep model files and profiler traces local; do not compare different quantizations as if they were identical weights.

## Hardware used for the published measurements

- NVIDIA GeForce GTX 1660, 6 GB, TU116 / SM 7.5 (no Tensor Cores)
- AMD Ryzen Threadripper 1920X, 128 GB RAM
- CUDA 12.9; pinned llama.cpp revision `918fe468dbaae80bcdaf975c1b368023f2578ead`

**Project milestone reached:** over 200 generated tokens/s for Qwen3.5-0.8B Q4_0 while retaining prompt-processing performance. Custom kernel work remains experimental and opt-in. The repository stays focused on local inference; no driver, firmware, clock, power, or system-configuration changes are part of the project.

Project-authored code and documentation are released under the [MIT License](LICENSE). The llama.cpp patch and model weights have their own upstream notices and licenses; see [third-party notices](THIRD_PARTY_NOTICES.md) and each model card.
