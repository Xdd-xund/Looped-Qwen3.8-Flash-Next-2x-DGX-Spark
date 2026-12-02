# Architecture, Recurrent-Depth Optimizations, and GB10 (`SM121`) Patches

This document details how **`Looped-Qwen3.8-Flash-Next`** (`T=2` recurrent core depth + `MTP=3` speculative decoding) executes across **2× NVIDIA DGX Spark (`Grace-Blackwell GB10`, `SM121`, `2 × 128 GiB` unified LPDDR5X)** and explains every mathematical and systems optimization in [`vllm_looped_qwen38/`](../vllm_looped_qwen38/) and [`patches/apply_gb10_qwen38_patches.py`](../patches/apply_gb10_qwen38_patches.py).

---

## 1. Model & Recurrent-Depth Execution Topology

### Base Backbone: `Qwen/Qwen3.8-Flash-Next-FP8` (`125B` Total / `~6B` Active)
- **`48` Physical Decoder Layers** (`3:1` hybrid `GatedDeltaNet` linear attention + `QSA` sparse full attention; `512` routed FP8 experts + `1` BF16 shared expert per layer; `4`-stream `GatedResidual` Hyper-Connections `hc_hidden = 4 × 2560 = 10,240`; `PLE` n-gram embeddings).
- **Selective Mixed Precision (`modules_to_not_convert`)**: Only the `512` routed MoE expert MLPs (`mlp.experts`) are quantized to `FP8` (`[128, 128]` block scale, refined to `[64, 64]` at `TP=2` where `N_local = 320`). **Every** `linear_attn.*`, `self_attn.*`, `mlp.gate`, `mlp.shared_expert.*`, hyper-connection, and `lm_head` weight remains unquantized **`bfloat16`**.

### Looped Recurrent Depth (`alesha-pro/Looped-Qwen3.8-Flash-Next`, `T = 2`)
- **Prelude (`Layers 0..15`)**: Executed once (`16` layers). Captures anchor hyper-state $m_{\text{anchor}} \in \mathbb{R}^{B \times 10240}$.
- **Pass 0 Core (`Layers 16..31`)**: Executed with untouched base weights (`16` layers: `12` GDN + `4` QSA), producing $m_0$.
- **Pass 1 Core (`loop_pass_b.layers.16..31`)**:
  1. **`HCPreFoldedWorkspaceEntry`** initializes Pass-1 state from $(m_{\text{anchor}}, m_0)$.
  2. Each of the `16` core steps applies **`HCPreFoldedCrossPassMixer`** with $m_0$ and runs Pass-1 `Layers 16..31` with dedicated KV/GDN cache states (`139` per-pass LoRA projections), producing $m_1$.
- **Coda (`Layers 32..47`)**: Executed once (`16` layers, first `8` layers adapted with `71` Coda LoRA projections).
- **Total Effective Depth**: `16 (Prelude) + 16 (Pass 0) + 16 (Pass 1) + 16 (Coda) = 64 effective layers` + `1` `MTP` speculative draft layer (`K = 3` draft tokens/step, `70.72%` acceptance = `3.12 tokens/step`).

---

## 2. Core `v0.2.0` Runtime & Kernel Optimizations (`vllm_looped_qwen38/`)

### Optimization 1 — Exact `TP = 2` LoRA Sharding (`modeling_looped_qwen4_exp.py`)
Fused parallel linear layers in `Qwen4Exp` interleave logical sub-tensors per rank on `TP = 2`:
- `linear_attn.in_proj_qkvz`: per-rank layout `[Q_r (1024), K_r (1024), V_r (3072), Z_r (3072)]` (`8,192` cols/rank). `in_proj_qkv` LoRA `B` is split into `(Q, K, V)` shards and re-concatenated per rank before attaching `[0:5120]`, with `in_proj_z` attached to `[5120:8192]`.
- `linear_attn.in_proj_ba`: per-rank `[B_r (24), A_r (24)]`.
- `self_attn.qkv_proj`: per-rank `[Q_gate_r (6144), K_r (256), V_r (256)]` (`num_key_value_heads = 2` $\rightarrow$ `1` KV head/rank).
- `mlp.shared_expert.gate_up_proj`: per-rank `[Gate_r (320), Up_r (320)]`.
- `RowParallelLinear` (`out_proj`, `o_proj`, `shared_expert.down_proj`): shards `lora_a` along input rows `[rank * in_local : (rank + 1) * in_local]` and respects `reduce_results=False` on `shared_expert.down_proj` so `FusedMoE`'s outer `AllReduce` never double-counts the LoRA delta.

### Optimization 2 — 100% Load-Time BF16 LoRA Weight Pre-Folding (`layers.py:prefold_linear_lora_`)
Because all `210` LoRA targets in `Qwen3.8-Flash-Next-FP8` reside on unquantized `bfloat16` linear layers:
- **Pass-1 (`139` LoRAs, `clone_module=True`)**: Shallow-clones each Pass-1 linear module (`copy.copy` with isolated `_parameters`/`_buffers`/`_modules` dicts) and folds $W_{\text{folded}} = \text{bf16}(W_{\text{fp32}} + \sum_s B_{\text{eff},s} A_s)$. Pass-0 weights remain **0-bit untouched**, while Pass-1 clones cost only `~0.92 GiB/rank`.
- **Coda (`71` LoRAs, `clone_module=False`)**: Folds in-place into `Layers 32..39` (`0` extra bytes).
- **Impact**: Eliminates **all `210` `SlicedLoRALinear` wrappers**, restores `_fse_fuse_gate=True` across all `32` Pass-1 + Coda MoE blocks, and allows `enable_qwen4_exp_low_latency_gemm()` to bind directly to Pass-1 cloned projections (`max_abs_diff <= 1.84e-5` vs reference in [`tests/test_tp2_equivalence.py`](../tests/test_tp2_equivalence.py)).

### Optimization 3 — `BatchedCrossPassMixerBank` + Shared FP32 Unit RMSNorm (`layers.py`)
Within Pass 1, $m_0$ is invariant across `WorkspaceEntry` and all `16` `CrossPassMixers`. Instead of normalizing $m_0$ `17` times in FP32 and launching `32` tiny `[M, 10240] @ [10240, 128]` / `[M, 128] @ [128, 10240]` FP32 GEMMs:
1. Computes `unit_grouped_rms_norm_fp32(m_0)` **once** in FP32 (`4` groups of `2,560`).
2. Projects `u_2d.bfloat16() @ w_a_cat_bf16` (`[M, 10240] @ [10240, 2048]`) + `torch.bmm(proj, w_b_stack_bf16)` (`[16, M, 128] @ [16, 128, 10240]`) in **one** TensorCore batch before the `16`-layer loop.
3. Reduces each per-layer mixer inside the loop to a single fused `torch.addcmul(g_deltas[i], hidden_states, kappas[i])` (`cosine_sim >= 0.999999`).

### Optimization 4 — GB10 (`SM121`) + `TP = 2` CuTeDSL `SkinnyGemm` & Triton FP8 MoE (`sm121_tp2_opt.py`)
- Registers GB10-autotuned `SkinnyGemmConfig` plans on `cap.major == 12` for every `TP=2` projection shape across all `64` target layers, the `MTP` drafter, and `ParallelLMHead`:
  - `ParallelLMHead (124160, 2560)` at `M = 4`: `3.48 ms` $\rightarrow$ **`2.42 ms`** (`~255 GB/s`, **`96%` of GB10 LPDDR5X peak bandwidth**)
  - `GDN in_proj_qkvz (8192, 2560)` at `M = 4`: `193.0 us` $\rightarrow$ **`113.9 us`**
  - `QSA qkv_proj (6656, 2560)` at `M = 4`: `124.6 us` $\rightarrow$ **`74.0 us`**
  - `GDN/QSA out_proj (2560, 3072)` at `M = 4`: `24.6 us` $\rightarrow$ **`12.2 us`**
  - `HC merged down (336, 10240)` at `M = 4`: `21.9 us` $\rightarrow$ **`8.7 us`**
- Installs GB10-autotuned Triton `fp8_w8a8` `[64, 64]` MoE tile schedule (`E=512, N=320`), cutting `M = 64` prefill/batch MoE latency from `6,634 us` to **`4,195 us`**.

---

## 3. Build-Time `vLLM 0.30.0` Patches (`patches/apply_gb10_qwen38_patches.py`)

| # | Component | Purpose on Dual DGX Spark (`GB10 SM121`) |
| :---: | :--- | :--- |
| 1 | `03-qsa-pre-indexer-rope-clamp.py` | Clamps dummy capture positions into `[0, MAX_POS]` inside `_qsa_pre_indexer_kernel` to prevent CUDA-graph warmup IMA on `SM121`. |
| 2 | `05-qsa-fused-draft-v2.py` (`qsa_cache.py`) | Refreshes `visible_blocks` & QSA metadata in-place across multi-step `MTP=3` draft decode (`SHA-256` verified). |
| 3 | `11-lm-head-quant-config.py` | Passes `vllm_config.quant_config` to target & MTP `ParallelLMHead` constructors. |
| 4 | `13-loader-drop-page-cache-v029.py` | Calls `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` after each `.safetensors` shard (`MBX_LOAD_DROP_CACHE=1`) so `173 GiB` shard reads never exhaust `128 GiB` unified RAM. |
| 5 | `16-mtp-draft-scale.py` | Optional `MBX_MTP_DRAFT_SCALE` drafter logit sharpening hook (default `1.0`). |
| 6 | `17-hc-quant-config.py` | Threads `quant_config` into `GatedResidual` hyper-connections. |
| 7 | `18-ple-nvfp4-v030.py` | Adds optional GPU-resident NVFP4 PLE embedding support (`_MbxPLENvfp4EmbeddingMethod`). |
| 8 | `qsa_indexer.py` | Bounds temporary QSA prefill top-k logits workspace to `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` (`SHA-256` verified). |
| 9 | `qwen_input_compat.py` | Normalizes OpenAI `reasoning_effort` (`high`/`max` $\rightarrow$ `xhigh`, `none`/`off` $\rightarrow$ `enable_thinking: false`). |
| 10 | `chat_template.jinja` | Canonical Qwen3.8 thinking + `qwen3_xml` tool-call template. |
| 11 | `E=512,N=320,device_name=NVIDIA_GB10...json` | Autotuned GB10 FP8 `[64, 64]` Triton MoE config. |

---

## 4. KV Cache Math & Unified-Memory Sizing (`6.5 GB` = `309,675` Tokens)

In `Looped-Qwen3.8-Flash-Next` (`T = 2` + `MTP = 3`), `48` of the `65` total layers use constant-memory `GatedDeltaNet` recurrent state. Only **`17` layers** (`12` base QSA + `4` Pass-1 QSA + `1` MTP QSA) allocate paged KV cache, and with `num_key_value_heads = 2` across `TP = 2`, each node stores **just `1` KV head (`head_dim = 256`) per QSA layer**:

- Setting `KV_CACHE_MEMORY=6500000000` (`6.05 GiB` per node, tuned down from `10.5 GB` in `v020_optimized_ab.json` where Rank 0 `MemAvailable` dipped to `0.71 GiB`) still allocates **`309,675` tokens** (`1.18×` of the full `262,144` max context window!), while reclaiming `+4.0 GiB/rank` of unified memory (`~7.5–8.2 GiB` `MemAvailable` at ready and `~3.0–5.0 GiB` steady-state OS RAM headroom under heavy `61K–153K` prefill + `C=8` concurrency).
- **Hardware Rule**: Always keep `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` enabled on `GB10` (enforced in [`scripts/launch_cluster.py`](../scripts/launch_cluster.py) and tested in [`tests/test_repo_integrity.py`](../tests/test_repo_integrity.py)).
