# Changelog

All notable engineering milestones, kernel optimizations, and verified benchmark progressions for running **`Looped-Qwen3.8-Flash-Next`** (`Qwen/Qwen3.8-Flash-Next-FP8` `125B-A6B` + `alesha-pro/Looped-Qwen3.8-Flash-Next`, `T=2` recurrent depth = `64` effective layers + `MTP=3` speculative decoding, `262K` context) on **2× NVIDIA DGX Spark (`GB10 SM121`)**.

---

## [v0.2.0] — Load-Time LoRA Pre-Folding, Batched Cross-Pass Mixers & GB10 CuTeDSL Release

### Highlights (vs. `v0.1.0` Initial `TP=2` Eager Port)
- **Single-Stream Decode (`C=1`)**:
  - Chinese Ops / Chat (`cn_ops_c1`): `33.79` $\rightarrow$ **`43.00 tok/s` (`+27.3%`)**
  - Deterministic Code (`code_c1`): `35.42` $\rightarrow$ **`41.56 tok/s` (`+17.3%`)**
  - Reasoning (`thinking_c1`, `xhigh`): `35.46` $\rightarrow$ **`39.45 tok/s` (`+11.3%`)**
- **61K Long-Context Prefill & Prefix-Cached Decode**:
  - Cold `61.4K` prefill TTFT: `43.07 s` $\rightarrow$ **`37.32 s` (`+15.4%` faster)**, post-prefill decode `30.60` $\rightarrow$ **`37.79 tok/s` (`+23.5%`)**, `4/4` needle recall
  - Warm `61.4K` prefix-cache TTFT: `1,166.2 ms` $\rightarrow$ **`898.8 ms` (`+29.8%` faster)**, decode `37.05` $\rightarrow$ **`45.61 tok/s` (`+23.1%`)**
- **Concurrent Aggregate Throughput**:
  - `C=2` throughput: `50.47` $\rightarrow$ **`57.81 tok/s` (`+14.5%`)**
  - `C=4` throughput: `78.78` $\rightarrow$ **`87.84 tok/s` (`+11.5%`)**
- **MTP=3 Speculative Efficiency**: **`70.72%` acceptance (`3.12 tokens/step`)** *(measured via Prometheus `/metrics` `vllm:spec_decode_*` counters)*
- **Capability & Agentic Suite**: **`100.0 / 100.0`** across Python bugfix (`8/8`), KV math (`4/4`), strict JSON (`6/6`), `qwen3_xml` tool calling & restraint (`20/20`), and live multi-turn web-search agent (`20/20`).
- **Unified-Memory Headroom Tuning (`10.5 GB` $\rightarrow$ `6.5 GB` KV)**: After `v020_optimized_ab.json` observed a `0.71 GiB` minimum `MemAvailable` watermark at `10.5 GB` KV, default `KV_CACHE_MEMORY` was tuned to `6500000000` (`6.05 GiB/rank` = `309,675` tokens, `1.18×` of `262,144` max context), reclaiming `+4.0 GiB/rank` of OS RAM headroom (`~7.5–8.2 GiB` at ready, `~3.0–5.0 GiB` under `61K–153K` + `C=8` stress).

### Added & Optimized
- **100% Load-Time BF16 LoRA Weight Pre-Folding (`prefold_linear_lora_`)**:
  - Because `Qwen/Qwen3.8-Flash-Next-FP8` keeps all attention (`linear_attn.*`, `self_attn.*`), router `mlp.gate`, and `mlp.shared_expert.*` projections in unquantized BF16 (`modules_to_not_convert`), all `210` LoRA slices (`139` Pass-1 core + `71` Coda) are folded directly into BF16 weights in FP32 at load time (`Pass-1` shallow-cloned so `Pass-0` weights stay bit-identical; `Coda` folded in-place with `0` extra bytes).
  - Eliminates all `210` `SlicedLoRALinear` Python/PyTorch wrappers and preserves `_fse_fuse_gate=True` on all `32` Pass-1 + Coda MoE blocks (`max_abs_diff <= 1.84e-5`).
- **`BatchedCrossPassMixerBank` + Single-Pass FP32 Grouped Unit RMSNorm**:
  - Collapses `17` separate FP32 grouped RMSNorms (`1` `WorkspaceEntry` + `16` `CrossPassMixers`) and `32` tiny FP32 GEMMs per recurrent pass into `1` shared FP32 unit norm, `1` BF16 TensorCore batched projection (`w_a_cat_bf16` + `torch.bmm`), and `16` fused `torch.addcmul` updates (`cosine_sim >= 0.999999`).
- **GB10 (`SM121`) + `TP=2` CuTeDSL `SkinnyGemmConfig` Plans (`sm121_tp2_opt.py`)**:
  - Unlocks custom `shape_dynamic_skinny_gemm` schedules on `cap.major == 12` for `TP=2` shapes across all `64` effective backbone layers, MTP drafter, and `ParallelLMHead` (`(124160, 2560)`: `3.48 ms` $\rightarrow$ `2.42 ms` @ `96%` GB10 LPDDR5X bandwidth).
- **Autotuned `NVIDIA_GB10` Triton FP8 `[64, 64]` MoE Tile Schedule**:
  - Ships GB10-autotuned `E=512,N=320,device_name=NVIDIA_GB10,dtype=fp8_w8a8,block_shape=[64,64].json` (`M=64`: `6,634 us` $\rightarrow$ `4,195 us`).
- **Full + Breakable CUDA Graphs (`FULL_AND_PIECEWISE`) + Stream-Capture Guards**:
  - Registers `LoopedQwen4Exp*` in `DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES`, adds `torch.cuda.is_current_stream_capturing()` guards in `loop_guards.py`, aligns `--block-size 1632` for QSA, and enables `--gdn-prefill-backend triton` + `--async-scheduling`.
- **RoCEv2 Low-Latency Collective Stack & Unified-Memory Headroom Tuning**:
  - Configures `NCCL_PROTO=LL,Simple`, `NCCL_IB_SUBNET_AWARE_ROUTING=1`, `NCCL_IB_MERGE_NICS=0`, `NCCL_CROSS_NIC=0`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and `--kv-cache-memory 6500000000` (`309,675` tokens across `17` QSA+MTP layers, preserving `~5+ GiB` steady-state OS RAM headroom on both `128 GiB` nodes).

---

## [v0.1.0] — Initial `TP=2` Looped Qwen3.8-Flash-Next Port on Dual DGX Spark
- Implemented exact `TP=2` LoRA slice sharding across fused `in_proj_qkvz`, `in_proj_ba`, `out_proj`, `qkv_proj`, `o_proj`, `mlp.gate`, and `shared_expert.{gate_up_proj,down_proj}` in `vllm_looped_qwen38`.
- Enabled `T=2` (`48` $\rightarrow$ `64` effective layers) + `MTP=3` speculative decoding on `vLLM 0.30.0` across 2× DGX Spark (`33.8–35.5 tok/s` single-stream, `78.8 tok/s` at `C=4`, `100/100` capability score).
