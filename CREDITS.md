# Credits

This repository is a thin layer of scripts, settings and one patched file. Almost everything that makes it work was built by others.

## Model and drafter

- **[Muse Glimmer 1.5](https://huggingface.co/collections/meta-models/muse-glimmer-15)** by Meta Superintelligence Labs: the model, its quantization-aware-trained NVFP4 checkpoint [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), and the DFlash-2 drafter [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant). Apache 2.0, plus the [Muse Glimmer 1.5 Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md), which governs use of the weights. The serving flags follow Meta's [Getting Started guide](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md). Weights are not part of this repository or image.
- **[DFlash-2](https://inco.ai/blog/dflash2/)** by inco.ai: the block-diffusion speculative drafting method the drafter uses.
- **Perception Encoder** ([arXiv:2504.13181](https://arxiv.org/abs/2504.13181)): the model's vision encoder.
- **[NVIDIA TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer)**: the ModelOpt NVFP4 checkpoint format.

## Inference engine

- **[vLLM](https://github.com/vllm-project/vllm)** and its contributors (Apache 2.0): does all the serving, including the DFlash-2 speculative decoding, the `muse_glimmer` reasoning and tool-call parsers and the OpenAI-compatible server. The image is built from the public [`vllm/vllm-openai`](https://hub.docker.com/r/vllm/vllm-openai) image, pinned by digest, which bundles vLLM's own dependencies (PyTorch, FlashInfer, CUDA and others) under their own licenses.
- **[vLLM PR #75696](https://github.com/vllm-project/vllm/pull/75696)** by [ruanslv](https://github.com/ruanslv): Muse Glimmer 1.5 support (image `ij` position encoding, ModelOpt-quantized vision encoder and 4-bit embeddings, 1.5 video encoding). `patches/muse_glimmer.py` is that PR's file plus a small backport from upstream vLLM so it runs on the pinned image; see `NOTICE`.
- **[huggingface_hub](https://github.com/huggingface/huggingface_hub)** (Apache 2.0): downloads the weights at first start.

## The recipe format

- **[MiaAI-Lab](https://github.com/MiaAI-Lab)** ([x.com/MiaAI_lab](https://x.com/MiaAI_lab)): the DGX Spark recipes [Qwen4-35B-FP8-DGX-Spark](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark) and [Qwen3.8-27B-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Qwen3.8-27B-DGX-Spark-TensorFold) (Apache 2.0). The structure of `start.sh`, `stop.sh` and `scripts/config.sh`, the "use your HF cache, else download" flow and the README layout are adapted from them.
- **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash ([ashhart](https://github.com/ashhart)) and the TensorFold contributors (Apache 2.0): the engine behind those recipes and the reference for drafter-first, single-image serving on DGX Spark. This repository uses vLLM rather than TensorFold and contains no TensorFold code.
