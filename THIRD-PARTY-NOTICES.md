# Third-Party Notices

This repository (`Looped-Qwen3.8-Flash-Next-2x-DGX-Spark`) provides build recipes, `GB10 (SM121)` kernel optimizations, recurrent-depth `vLLM` plugin enhancements, cluster orchestration scripts, and benchmark suites under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

It does **not** redistribute model weights, adapter checkpoints, or proprietary binaries. When building the container image via [`Dockerfile`](Dockerfile) or downloading weights via [`scripts/prepare_weights.sh`](scripts/prepare_weights.sh), the following third-party open-source and vendor components are fetched from their official upstream sources and remain subject to their respective licenses:

---

## 1. Alibaba Qwen (`Qwen/Qwen3.8-Flash-Next-FP8`)
- **Model Repository**: https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8 (`bcd9f01ddc9cff2316eb84281bebcd5b058bddce`)
- **License**: Apache License 2.0 (see upstream model card)
- **Notice**: `patches/qwen/chat_template.jinja` and `patches/qwen/qwen_input_compat.py` normalize OpenAI `reasoning_effort` transport fields (`high`/`max` $\rightarrow$ `xhigh`, `none`/`off` $\rightarrow$ `enable_thinking: false`) while keeping model outputs and `qwen3_xml` tool parsing untouched.

## 2. `Looped-Qwen3.8-Flash-Next` & `Strata` (`vllm-looped-qwen38`)
- **Adapter Checkpoint**: https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next (`ckpt_final.safetensors`)
- **Upstream Plugin Origin**: https://github.com/alesha-pro/Strata (`vllm_looped_qwen38`)
- **License**: Apache License 2.0
- **Notice**: `vllm_looped_qwen38/` extends the `vllm.general_plugins` recurrent-depth runtime with `TP=2` LoRA slice sharding across fused `QKVZ`/`BA`/`QKV`/`GateUp`/`RowParallel` projections, 100% load-time BF16 LoRA weight pre-folding (`prefold_linear_lora_`), `BatchedCrossPassMixerBank` single-pass TensorCore cross-pass mixing, CUDA-graph stream-capture guards, and GB10 (`SM121`) + `TP=2` CuTeDSL `SkinnyGemmConfig` plans (`sm121_tp2_opt.py`).

## 3. vLLM (`vllm/vllm-openai:v0.30.0`)
- **Repository**: https://github.com/vllm-project/vllm (`ced6857afa0ea7b2e3f0846a62e1394e90f15607`)
- **Container Image**: `docker.io/vllm/vllm-openai:v0.30.0`
- **License**: Apache License 2.0
- **Notice**: `patches/apply_gb10_qwen38_patches.py` applies idempotent build-time adaptations to `vllm/models/qwen4_exp/` and `vllm/model_executor/model_loader/weight_utils.py` (`03-qsa-pre-indexer-rope-clamp.py`, `05-qsa-fused-draft-v2.py` + `qsa_cache.py`, `11-lm-head-quant-config.py`, `13-loader-drop-page-cache-v029.py`, `16-mtp-draft-scale.py`, `17-hc-quant-config.py`, `18-ple-nvfp4-v030.py`, bounded-workspace `qsa_indexer.py`, and autotuned `NVIDIA_GB10` Triton FP8 `[64, 64]` MoE tile schedules).

## 4. `b12x`, FlashInfer, Triton, and NVIDIA CUDA / NCCL / CUTLASS DSL
- **`b12x` (`b12x==1.3.0`)**: https://pypi.org/project/b12x/ — Apache License 2.0
- **FlashInfer**: https://github.com/flashinfer-ai/flashinfer — Apache License 2.0
- **Triton**: https://github.com/triton-lang/triton — MIT License
- **CUDA Runtime & Toolkit** (inside `vllm/vllm-openai:v0.30.0`): Subject to the [NVIDIA Deep Learning Container License](https://developer.nvidia.com/ngc/nvidia-deep-learning-container-license) and NVIDIA CUDA EULA.
- **NCCL** (`nvidia-nccl-cu13`): https://github.com/NVIDIA/nccl — BSD-3-Clause License
- **NVIDIA CUTLASS DSL** (`nvidia-cutlass-dsl==4.7.1`): https://pypi.org/project/nvidia-cutlass-dsl/ — Subject to NVIDIA CUTLASS / CuTe DSL license terms.
