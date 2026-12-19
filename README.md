<h1 align="center">Muse Glimmer 1.5 30B NVFP4 for DGX Spark (vLLM + DFlash-2)</h1>

<p align="center">
  <sub><b>Recipe v1.0</b> · 2026-12-19</sub>
  <br><br>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/DGX_Spark-GB10_(sm__121,_arm64)-76B900.svg" alt="DGX Spark GB10" />
  <img src="https://img.shields.io/badge/Speed-~3x_with_DFlash--2-orange.svg" alt="~3x with DFlash-2" />
</p>

One container image that serves **[`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)** on an **NVIDIA DGX Spark** with vLLM, with Meta's official **DFlash-2 drafter** in front of it. The drafter is the compute multiplier: the model is dense, so plain decoding is limited by memory bandwidth, and the drafter turns each expensive forward pass into several accepted tokens. **~3× faster single-stream decoding (14.7 → ~45 tok/s)**, with an OpenAI-compatible API, reasoning and tool-call parsing.

Use weights you already downloaded, or let the container download them into your own Hugging Face cache on first start. The image contains no weights.

---

## Performance

Measured on 1× DGX Spark (GB10, 128 GB unified memory), one request at a time, 4 prompts (code and prose), `reasoning_effort=low`, Meta's recommended sampling (`temperature=1.0, top_p=0.95, top_k=64`), up to 1,024 output tokens each, using [`scripts/bench.py`](scripts/bench.py).

| Setup | Decode speed | vs. no drafter |
|---|---:|---:|
| No drafter (`SPECULATIVE=0`) | 14.7 tok/s | 1.0× |
| DFlash-2, 8 draft tokens | 35.7 tok/s | 2.4× |
| **DFlash-2, 15 draft tokens (default)** | **44.7–45.4 tok/s** | **~3.1×** |

- Per prompt, the drafter run ranged from **34 tok/s** (open-ended prose) to **77 tok/s** (code). On average it gets 2–4 tokens accepted per target forward pass.
- 14.7 tok/s is the bandwidth limit: each token reads ~17 GB of NVFP4 weights, and the GB10 has ~273 GB/s.
- With the defaults (131K context, 55% of memory for vLLM), the KV cache holds **~1.98M tokens**, enough for 15 concurrent full-length 131K sessions.
- First start compiles and captures CUDA graphs for about 5 minutes. Restarts reuse `./.cache`.

---

## Quick start

### Prerequisites

- NVIDIA DGX Spark (or another GB10 / arm64 Blackwell box) with Docker and the NVIDIA Container Toolkit (`docker run --gpus all` works).
- ~20 GB of disk for the weights (model 17.4 GB + drafter 1.9 GB) and ~66 GB of free memory.
- Stop other model servers first. Memory on the Spark is shared between CPU and GPU.

### 1. Get the recipe

```bash
git clone https://github.com/abhishek085/Muse-Glimmer-1.5-30B-DGX-Spark.git
cd Muse-Glimmer-1.5-30B-DGX-Spark
```

### 2. Start the server

**Weights not downloaded yet:** just start it. The container downloads both repos into `~/.cache/huggingface` (as your user) and serves them.

```bash
./start.sh
```

**Weights already in your Hugging Face cache** (`hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4` and `...-NVFP4-assistant`): `./start.sh` finds and uses them, nothing is downloaded.

**Weights in `~/models/hf/<repo name>/`** (the layout other DGX Spark recipes use, e.g. `~/models/hf/Muse-Glimmer-1.5-30B-NVFP4`): found automatically too.

**Weights in other plain folders** (e.g. `hf download ... --local-dir`):

```bash
MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
DRAFT_DIR=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
./start.sh
```

`./start.sh` pulls the prebuilt image `ghcr.io/abhishek085/muse-glimmer-1.5-30b-dgx-spark:latest`. To build it yourself instead (takes seconds, it is a thin layer over the public vLLM image):

```bash
./scripts/build.sh muse-glimmer-1.5-30b-dgx-spark:local
IMAGE=muse-glimmer-1.5-30b-dgx-spark:local ./start.sh
```

### 3. Use it

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "messages": [{"role": "user", "content": "Write a Python function that merges overlapping intervals."}],
    "max_tokens": 1024,
    "temperature": 1.0, "top_p": 0.95, "top_k": 64,
    "chat_template_kwargs": {"reasoning_effort": "high"}
  }'
```

The model's thinking comes back in `message.reasoning`, the answer in `message.content`. `reasoning_effort` is `low`, `medium`, `high` or `xhigh` (the model's default is `xhigh`).

### Manage it

```bash
./start.sh restart                 # restart with current settings
SPECULATIVE=0 ./start.sh restart   # without the drafter, for comparison
DRY_RUN=1 ./start.sh               # print the docker command
./stop.sh                          # stop and remove the container
python3 scripts/bench.py --label mybox   # measure your box; results in results/
```

### Run the image without the scripts

```bash
docker run -d --name muse-glimmer-1.5-30b --gpus all --ipc host --network host \
  --user "$(id -u):$(id -g)" \
  -v ~/.cache/huggingface:/huggingface -v "$PWD/.cache:/cache" \
  ghcr.io/abhishek085/muse-glimmer-1.5-30b-dgx-spark:latest
```

Mount existing folders at `/model` and `/draft` (read-only) to skip the download. Extra arguments after the image name go straight to `vllm serve`.

---

## Configuration

Set in the environment or in `./.env` (copy [`.env.example`](.env.example)). The environment wins over `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `PORT` / `HOST` | `8000` / `0.0.0.0` | Where the API listens |
| `MAX_MODEL_LEN` | `131072` | Context per request (the model supports 1M+) |
| `GPU_MEMORY_UTILIZATION` | `0.55` | Share of the unified memory vLLM may use |
| `MAX_NUM_SEQS` | `8` | Concurrent requests |
| `SPECULATIVE` | `1` | `1` = DFlash-2 drafter on, `0` = off |
| `NUM_SPEC_TOKENS` | `15` | Draft block size (15 measured faster than 8) |
| `KV_CACHE_DTYPE` | `auto` | BF16 KV. Meta's 4-bit `nvfp4_swa_fp8` is not verified on this image |
| `HF_CACHE` | `~/.cache/huggingface` | Where weights are found or downloaded |
| `MODEL_DIR` / `DRAFT_DIR` | empty | Use plain folders instead of the HF cache |
| `MODELS_ROOT` | `~/models/hf` | Also looked in: `$MODELS_ROOT/<repo name>/` |
| `DEFAULT_REASONING_EFFORT` | empty (model default `xhigh`) | Server-side default `low` / `medium` / `high` / `xhigh`; requests can still override |
| `QWEN_THINKING_COMPAT` | `1` | Treat `chat_template_kwargs.enable_thinking: false` (sent by clients written for Qwen) as `reasoning_effort: low` |
| `SERVED_MODEL_ALIASES` | empty | Extra model names to accept, e.g. the name an existing client already sends |
| `RESTART` | `unless-stopped` | Docker restart policy, so the server comes back after a reboot |
| `HF_TOKEN` | unset | Passed through if set (the repos are public, so it only raises rate limits) |
| `IMAGE` | `ghcr.io/abhishek085/muse-glimmer-1.5-30b-dgx-spark:latest` | Image to run |

### Context size

Meta's model card lists **1M+ tokens** of context (`max_position_embeddings` = 1,048,576), and its getting-started commands leave `--max-model-len` unset, which in vLLM means the full 1M. It gives no other serving recommendation. What limits you on a Spark is KV-cache memory, and that is small for this model: only the 13 global-attention layers grow with context (the 39 sliding-window layers stop at 2,048 tokens), so the KV cache costs **~13 KiB per token** in BF16.

| `MAX_MODEL_LEN` | KV for one full-length session | Full-length sessions at once (default memory, 2.0–2.4M-token pool) |
|---:|---:|---:|
| 131,072 (recipe default) | ~1.6 GiB | 15 (measured) |
| 262,144 | ~3.3 GiB | ~8–9 |
| 524,288 | ~6.5 GiB | 4.7 (measured) |
| 1,048,576 (Meta's max) | ~13 GiB | ~2.3 |

Shorter requests share the same pool, so these are worst-case numbers. Use 131K for chat and many parallel users, and 512K–1M for long-running agents and large codebases. Raising `MAX_MODEL_LEN` does not need more memory, only fewer simultaneous long sessions.

### Drop-in for an existing Qwen client

An agent or app that already talks to a Qwen server can switch without changes:

```bash
PORT=8888 SERVED_MODEL_ALIASES=Qwen4-35B-FP8 DEFAULT_REASONING_EFFORT=medium MAX_MODEL_LEN=524288 ./start.sh
```

Requests naming `Qwen4-35B-FP8` are then served by Muse Glimmer, and `enable_thinking: false` gives the shortest reasoning.

---

## What is in the image

- Base: the public **`vllm/vllm-openai:qwen4`** image (vLLM commit `f247de72`, arm64), pinned by digest in the [`Dockerfile`](Dockerfile).
- **`patches/muse_glimmer.py`**: upstream vLLM does not support Muse Glimmer 1.5 yet. This is the model file from [vLLM PR #75696](https://github.com/vllm-project/vllm/pull/75696), which Meta's guide points to. The base image is slightly older than that PR, so the file also carries a small backport of two upstream helper methods (marked `Local backport`). The image build checks that it imports.
- **`docker/entrypoint.sh`**: resolves or downloads the weights, then runs `vllm serve` with the DFlash-2 speculative config, the `muse_glimmer` reasoning and tool-call parsers, and prefix caching.

Nothing else: no weights, no tokens, no machine-specific settings.

## Known limits

- Built on a pull request that has not been merged into vLLM. Once vLLM ships native Muse Glimmer 1.5 support, a stock vLLM image will replace this patch.
- Images and video go through the PR's vision path. Speed figures above are text-only.
- Throughput was measured single-stream. Speculative decoding gains shrink as concurrency grows.

---

## Credits

Built entirely on other people's work. See [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE) for details.

- **Meta Superintelligence Labs**: [Muse Glimmer 1.5](https://huggingface.co/collections/meta-models/muse-glimmer-15), its NVFP4 checkpoint and DFlash-2 drafter (Apache 2.0 + [Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md)).
- **[vLLM](https://github.com/vllm-project/vllm)** and contributors (Apache 2.0), and [ruanslv](https://github.com/ruanslv) for [PR #75696](https://github.com/vllm-project/vllm/pull/75696) adding Muse Glimmer 1.5.
- **[DFlash-2](https://inco.ai/blog/dflash2/)** by inco.ai, the drafting method.
- **[MiaAI-Lab](https://github.com/MiaAI-Lab)** ([x.com/MiaAI_lab](https://x.com/MiaAI_lab)): the recipe format, adapted from their [Qwen4-35B-FP8-DGX-Spark](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark) and [Qwen3.8-27B-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Qwen3.8-27B-DGX-Spark-TensorFold) recipes (Apache 2.0).
- **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash ([ashhart](https://github.com/ashhart)) and contributors (Apache 2.0): the engine behind those recipes and the model for single-image, drafter-first serving on DGX Spark. No TensorFold code is used here.

## License

[Apache 2.0](LICENSE). Model weights are licensed separately by Meta.
