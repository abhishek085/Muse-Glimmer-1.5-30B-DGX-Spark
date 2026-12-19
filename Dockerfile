# Muse Glimmer 1.5 30B NVFP4 + DFlash-2 drafter on vLLM, for NVIDIA DGX Spark (GB10, arm64).
# Thin layer over the public vLLM image: one patched model file + an entrypoint with tuned defaults.
# No model weights are included; they are mounted from the host or downloaded at first start.

# vllm/vllm-openai:qwen4 (vLLM commit f247de72), pinned by digest so a moved tag cannot change the build.
ARG BASE_IMAGE=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
FROM ${BASE_IMAGE}

ARG VLLM_PKG=/usr/local/lib/python3.14/dist-packages/vllm

# Muse Glimmer 1.5 support from vLLM PR #75696 (not yet merged upstream) + a small backport, see NOTICE.
COPY patches/muse_glimmer.py ${VLLM_PKG}/model_executor/models/muse_glimmer.py
RUN python3 -c "import vllm.model_executor.models.muse_glimmer as m; assert hasattr(m.MuseGlimmerProcessingInfo, '_get_effective_mm_processor_kwargs')" \
 && find ${VLLM_PKG}/model_executor/models -name 'muse_glimmer*.pyc' -delete

COPY docker/entrypoint.sh /usr/local/bin/muse-glimmer-serve
RUN chmod 0755 /usr/local/bin/muse-glimmer-serve && mkdir -p /cache /huggingface && chmod 0777 /cache /huggingface

ENV HF_HOME=/huggingface \
    HF_HUB_ENABLE_HF_TRANSFER=0

LABEL org.opencontainers.image.title="Muse Glimmer 1.5 30B NVFP4 for DGX Spark (vLLM + DFlash-2)" \
      org.opencontainers.image.source="https://github.com/abhishek085/Muse-Glimmer-1.5-30B-DGX-Spark" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.base.name="docker.io/vllm/vllm-openai:qwen4"

EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/muse-glimmer-serve"]
