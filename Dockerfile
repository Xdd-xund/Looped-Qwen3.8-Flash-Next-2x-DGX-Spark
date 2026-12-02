# syntax=docker/dockerfile:1
# ==============================================================================
# Reproducible ARM64 GB10 (SM121) Runtime Image for `Looped-Qwen3.8-Flash-Next`
# (`Qwen/Qwen3.8-Flash-Next-FP8` + `alesha-pro/Looped-Qwen3.8-Flash-Next`, T=2, MTP=3)
# Target Hardware: 2x NVIDIA DGX Spark (Grace-Blackwell GB10, 128 GiB Unified RAM,
#                  Dual ConnectX-7 200GbE RoCEv2, Tensor Parallelism TP=2)
#
# Build from official upstream vLLM image:
#   DOCKER_BUILDKIT=0 docker build -t looped-qwen38-dual-spark:v0.2.0 .
# ==============================================================================

ARG BASE_IMAGE=vllm/vllm-openai:v0.30.0
FROM ${BASE_IMAGE}

ARG HTTP_PROXY=""
ARG HTTPS_PROXY=""
ARG NO_PROXY=""
ARG PIP_INDEX_URL=""

USER root
WORKDIR /vllm-workspace

# 1. Copy idempotent GB10 (SM121) Qwen4Exp patches and `vllm_looped_qwen38` plugin
COPY patches /opt/qwen-looped/patches
COPY vllm_looped_qwen38 /opt/vllm_looped_qwen38

# 2. Ensure `b12x==1.3.0` is present (no-op when building offline on a cached layer),
#    install `vllm_looped_qwen38` in editable mode, and apply + byte-compile verify all patches.
RUN export http_proxy="${HTTP_PROXY}" https_proxy="${HTTPS_PROXY}" no_proxy="${NO_PROXY}" \
           HTTP_PROXY="${HTTP_PROXY}" HTTPS_PROXY="${HTTPS_PROXY}" NO_PROXY="${NO_PROXY}" \
    && if ! python3 -c "import b12x" >/dev/null 2>&1; then \
         pip install --no-cache-dir --no-deps \
           ${PIP_INDEX_URL:+--index-url "${PIP_INDEX_URL}"} \
           "b12x==1.3.0"; \
       fi \
    && pip install --no-cache-dir --no-deps --no-build-isolation -e /opt/vllm_looped_qwen38 \
    && python3 /opt/qwen-looped/patches/apply_gb10_qwen38_patches.py \
    && python3 -c "import importlib.metadata as md, vllm, b12x, qwen_input_compat, vllm_looped_qwen38; eps = [e.name for e in md.entry_points(group='vllm.general_plugins')]; assert 'looped_qwen38' in eps, eps; print('Verified vLLM', vllm.__version__, 'plugins:', eps)"

LABEL org.opencontainers.image.title="looped-qwen38-dual-spark" \
      org.opencontainers.image.version="0.2.0" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.qwen.dual_spark.version="0.2.0" \
      ai.qwen.vllm_version="0.30.0" \
      ai.qwen.vllm_base_commit="ced6857afa0ea7b2e3f0846a62e1394e90f15607" \
      ai.qwen.arch="arm64-gb10-sm121" \
      ai.qwen.optimizations="lora-bf16-prefold batched-cross-pass-mixer sm121-tp2-skinny-gemm gb10-fp8-moe-64x64 qsa-fused-draft-v2 qsa-bounded-prefill rocev2-ll-simple"

ENV VLLM_IMAGE_TAG=looped-qwen38-dual-spark:v0.2.0 \
    MBX_LOAD_DROP_CACHE=1

ENTRYPOINT ["vllm", "serve"]
