# `vllm-looped-qwen38` — Dual-Spark (`GB10 SM121`, `TP=2`) Enhanced `vLLM` Plugin

Standalone `vllm.general_plugins` package for **Looped Qwen3.8-Flash-Next** (`LoopedQwen4ExpForCausalLM` / `LoopedQwen4ExpForConditionalGeneration`) and **Looped Qwen3.8-27B** (`LoopedQwen3_5ForCausalLM` / `LoopedQwen3_5ForConditionalGeneration`), enhanced for **2× NVIDIA DGX Spark (`Grace-Blackwell GB10`, `SM121`, `TP=2`)** on `vLLM 0.30.0+`.

## Key Features
- **Exact `TP=2` Fused Projection LoRA Sharding:** Shards LoRA slices cleanly across `in_proj_qkvz`, `in_proj_ba`, `out_proj`, `qkv_proj`, `o_proj`, `mlp.gate`, and `shared_expert.{gate_up_proj,down_proj}` (`reduce_results=False` respected).
- **100% Load-Time BF16 LoRA Weight Pre-Folding (`VLLM_LOOPED_PREFOLD_BF16=1`):** Clones Pass-1 BF16 linear projections (`~0.92 GiB/rank`, keeping Pass-0 weights bit-identical) and folds Coda LoRAs in-place (`0` extra bytes), eliminating all `210` `SlicedLoRALinear` wrappers and preserving `_fse_fuse_gate=True`.
- **Batched Cross-Pass Mixer Bank:** Collapses `17` per-pass FP32 grouped RMSNorms + `32` tiny GEMMs into `1` shared FP32 unit norm + `1` BF16 TensorCore batched projection + `16` fused `torch.addcmul` steps.
- **GB10 (`SM121`) + `TP=2` CuTeDSL `SkinnyGemmConfig` Plans (`sm121_tp2_opt.py`) & Autotuned FP8 `[64, 64]` Triton MoE Schedule.**
- **Full + Breakable CUDA Graphs (`FULL_AND_PIECEWISE`) & MTP=3 Speculative Decoding.**

## Install

```bash
pip install --no-deps --no-build-isolation -e ./vllm_looped_qwen38
```

## Runtime Environment Variables

| Variable | Default | Description |
|---|---|---|
| `VLLM_LOOPED_CKPT` | `v3.1` *(or `/models/adapter/ckpt_final.safetensors`)* | Local `.safetensors` path, `"org/repo:path.safetensors"`, or `"none"` (zero-init `T=1` identity) |
| `VLLM_LOOPED_NUM_PASSES` | `3` *(set `2` for Dual-Spark `T=2`)* | Recurrent core passes `T` (`1..8`) |
| `VLLM_LOOPED_PREFOLD_BF16` | `1` | Fold LoRA weights into BF16 linear modules at load time (`0` keeps `SlicedLoRALinear` wrappers for hot-reload) |
| `VLLM_LOOPED_FP32_MIXERS` | `0` | Set `1` to force FP32 GEMMs instead of BF16 TensorCores in `WorkspaceEntry` / `BatchedCrossPassMixerBank` |
| `VLLM_LOOPED_SM121_SKINNY_GEMM` | `1` | Enable GB10 (`SM 12.x`) + `TP=2` CuTeDSL `SkinnyGemmConfig` plans (`0` disables) |
| `VLLM_LOOPED_CD_OMEGA` | `0.15` *(when `T>=3`; `0.0` for `T=2`)* | `LoopCD-Hidden` extrapolation weight (`0.0` activates zero-cost CUDA-graph bypass unless `VLLM_LOOPED_DYNAMIC_CD_OMEGA=1`) |
| `VLLM_LOOPED_DYNAMIC_CD_OMEGA` | `0` | Set `1` to capture `LoopCD-Hidden` kernels inside CUDA graphs even when starting at `VLLM_LOOPED_CD_OMEGA=0.0` |
| `VLLM_LOOPED_CD_REF` | `prev` | `"prev"` (`m_{T-2}`) or `"first"` (`m_0`) |
| `VLLM_LOOPED_CD_RMS_MATCH` | `1` | Per-token RMS matching to `m_{T-1}` (`1` or `0`) |
| `VLLM_LOOPED_THINKING` | `1` | Engine-wide global batch toggle (`1` or `0`) for `LoopCD-Hidden` |
| `VLLM_LOOPED_THINK_START_ID` / `END_ID` | *(unset)* | Optional `<think>` / `</think>` token IDs restricting `LoopCD-Hidden` to visible `<think>...</think>` spans |
| `VLLM_LOOPED_CD_OUTLIER_THRESH` | `0.0` *(OFF)* | Opt-in FP32 massive-outlier channel preservation threshold |
| `VLLM_LOOPED_RICCATI_RHO_GUARD` | `0.0` *(OFF)* | Opt-in Riccati step contraction bound (`< 0.618034`) for passes `p >= 3` |
| `VLLM_LOOPED_CLAMP_PASS_IDX` | *(unset)* | Optional integer cap on pass-conditioning slot index |
