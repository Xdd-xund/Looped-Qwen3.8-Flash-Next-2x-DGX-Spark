# Looped-Qwen3.8-Flash-Next (`T=2` + `MTP=3`) on 2× NVIDIA DGX Spark (`GB10 SM121`)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base_Model-Qwen3.8--Flash--Next--FP8_(125B_A6B)-green)](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8)
[![Looped Adapter](https://img.shields.io/badge/Looped_Depth-T%3D2_(48%E2%86%9264_Layers)_%2B_MTP%3D3-purple)](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)
[![Hardware](https://img.shields.io/badge/Hardware-2%C3%97_NVIDIA_DGX_Spark_(GB10_SM121)-76b900)](docs/ARCHITECTURE_AND_PATCHES.md)

**[English](README.md) | [简体中文 (Chinese Guide)](README_CN.md) | [Architecture & Patches](docs/ARCHITECTURE_AND_PATCHES.md) | [Troubleshooting](docs/TROUBLESHOOTING.md) | [Changelog](CHANGELOG.md)**

Turnkey, **100% reproducible** Docker build, `GB10 (SM121)` CuTeDSL/Triton kernel optimization suite, load-time BF16 LoRA pre-folding runtime, RoCEv2 `TP=2` launcher, and benchmark harness for running **[`Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)** (`125B` total / `~6B` active per pass, `T=2` recurrent core passes expanding `48` physical layers to **`64` effective layers** + `MTP=3` speculative decoding + **`262,144` (256K)** context) across **two NVIDIA DGX Spark (`Grace-Blackwell GB10`, `2 × 128 GiB` unified LPDDR5X)** nodes over **200GbE ConnectX-7 RoCEv2**.

---

## Why This Repository Exists

Upstream `vLLM 0.30.0` and the stock `vllm-looped-qwen38` (`Strata`) plugin target single-GPU data-center Hopper/Blackwell (`SM90`/`SM100`) setups. Running `Looped-Qwen3.8-Flash-Next` (`T=2` + `MTP=3`) across **2× NVIDIA DGX Spark (`SM121`, `TP=2`, `128 GiB` unified CPU/GPU RAM)** hits six major correctness and performance barriers:

1. **`TP=2` LoRA sharding mismatches on fused `Qwen4Exp` projections**: `in_proj_qkvz`, `in_proj_ba`, `qkv_proj`, and `shared_expert.gate_up_proj` interleave logical slices across ranks, while `shared_expert.down_proj` sets `reduce_results=False` (double-reducing if `all_reduce` is invoked blindly).
2. **`210` dynamic `SlicedLoRALinear` wrappers breaking fusion & CUDA graphs**: Evaluating `210` Python/PyTorch LoRA hooks per step adds hundreds of tiny kernel launches and disables `_fse_fuse_gate=True` on all `32` Pass-1 + Coda MoE layers.
3. **`49` fragmented FP32 Cross-Pass Mixer & Workspace ops per pass**: `1` `WorkspaceEntry` + `16` `CrossPassMixers` run `17` separate FP32 grouped RMSNorms and `32` tiny FP32 GEMMs per recurrent pass.
4. **`SM121` (`GB10`) excluded from `Qwen4Exp` `SkinnyGemm` & Triton MoE schedules**: Upstream `low_latency_gemm.py` only enables CuTeDSL `shape_dynamic_skinny_gemm` on `SM100` (`B200`) at `TP=1`, falling back to generic `cuBLAS` (`3.48 ms` `lm_head` vs `2.42 ms` @ `96%` DRAM BW) and untuned Triton FP8 `[64, 64]` MoE tiles on `GB10`.
5. **QSA RoPE warmup crash, multi-step MTP metadata drift, & unbounded prefill workspace**: `SM121` CUDA-graph capture hits out-of-bounds RoPE indices in `_qsa_pre_indexer_kernel`, stock `qsa_cache.py` drops `visible_blocks` refresh across multi-step MTP drafts, and unchunked QSA prefill logits spike memory at `64K+` context.
6. **128 GiB Unified-Memory Page-Cache & NVRM IOVA pitfalls**: Streaming `131` safetensors shards (`~173 GiB` on disk) balloons Linux page cache unless dropped per shard (`POSIX_FADV_DONTNEED`), and disabling `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` exhausts NVRM IOVA mapping metadata during `61K` prefill.

This repository solves **all six** cleanly via [`vllm_looped_qwen38/`](vllm_looped_qwen38/), [`patches/apply_gb10_qwen38_patches.py`](patches/apply_gb10_qwen38_patches.py), and [`scripts/launch_cluster.py`](scripts/launch_cluster.py) — verified against real weights (`max_abs_diff <= 1.84e-5`) and achieving **`100.0 / 100.0`** on the full capability & agentic benchmark suite.

---

## Verified Benchmark Results (`2× DGX Spark`, `TP=2` RoCEv2, `T=2` 64 Layers + `MTP=3`, `262K` Context)

Raw JSON benchmark artifacts are archived in [`benchmarks/results/`](benchmarks/results/):

| Workload / Metric | `v0.1.0` (Initial `TP=2` Eager Port) | `v0.2.0` (Pre-Folded + CuTeDSL + CUDA Graphs) | Gain |
| :--- | :---: | :---: | :---: |
| **Chinese Ops / Chat (`cn_ops_c1`, `C=1`)** | `33.79 tok/s` | **`43.00 tok/s`** | **`+27.3%`** |
| **Deterministic Code (`code_c1`, `C=1`, `T=0.0`)** | `35.42 tok/s` (`565.5 ms` TTFT) | **`41.56 tok/s`** (`458.4 ms` TTFT) | **`+17.3%`** |
| **Deep Reasoning (`thinking_c1`, `xhigh`)** | `35.46 tok/s` | **`39.45 tok/s`** | **`+11.3%`** |
| **Cold `61.4K` Long-Context Prefill TTFT** | `43.07 s` (`4/4` needle) | **`37.32 s`** (`4/4` needle) | **`+15.4%` faster** |
| **Post-`61.4K` Cold Decode (`C=1`)** | `30.60 tok/s` | **`37.79 tok/s`** | **`+23.5%`** |
| **Warm `61.4K` Prefix-Cache Hit TTFT** | `1,166.2 ms` (`59.9K` cached) | **`898.8 ms`** (`60.4K` cached) | **`+29.8%` faster** |
| **Warm `61.4K` Prefix-Cached Decode (`C=1`)** | `37.05 tok/s` | **`45.61 tok/s`** | **`+23.1%`** |
| **Concurrent Aggregate Throughput (`C=2`)** | `50.47 tok/s` | **`57.81 tok/s`** | **`+14.5%`** |
| **Concurrent Aggregate Throughput (`C=4`)** | `78.78 tok/s` | **`87.84 tok/s`** | **`+11.5%`** |
| **MTP=3 Speculative Acceptance** | `69.4%` (`3.08 tok/step`) | **`70.72%` (`3.12 tok/step`)** | Zero draft degradation |
| **Capability & Agentic Suite (`5` tasks)** | `100.0 / 100.0` | **`100.0 / 100.0`** | Zero accuracy loss |

<sub>*Benchmark & memory provenance: `v010_eager_baseline.json` and `v020_optimized_ab.json` archive the full 5-task A/B + live web-search Agent evaluation (`61.4K` 4/4 needle, `code_c1`, `cn_ops_c1`, `thinking_c1`, `C=2/4`, `100.0/100.0` score), with MTP=3 acceptance (`vllm:spec_decode_num_accepted_tokens_total / vllm:spec_decode_num_draft_tokens_total`) sampled directly from `/metrics`. Those initial A/B runs used a `10.5 GB` KV allocation (`0.71 GiB` min `MemAvailable` on Rank 0); the shipping `v0.2.0` configuration (`KV_CACHE_MEMORY=6500000000`, `6.5 GB/rank` = `309,675` tokens, `1.18×` of `262,144` max context) is independently archived in [`benchmarks/results/v020_65gb_kv_verify.json`](benchmarks/results/v020_65gb_kv_verify.json) (`48.05 tok/s` `C=1` code, `129.17 tok/s` `C=8` greedy / `125.23 tok/s` `C=8` sampled, `2,131.6 tok/s` `61.6K` cold prefill with `4/4` needle recall, `906.6 ms` warm `61.6K` TTFT, `4/4` quality gate passed, `~7.5–8.2 GiB` `MemAvailable` at ready and `3.20 / 5.17 GiB` after sustained stress). Reproduce via [`benchmarks/run_benchmark.py`](benchmarks/run_benchmark.py).*</sub>

---

## Architecture Overview

```mermaid
flowchart LR
  Client["OpenAI / Agent Client<br/>(:8888 /v1, qwen3.8-flash-next)"] --> N0

  subgraph Spark0["Node 0 — DGX Spark (Rank 0)"]
    N0["vLLM 0.30.0 + vllm-looped-qwen38 (Image v0.2.0)<br/>GB10 SM121 | 128 GiB Unified RAM<br/>T=2 (64 Effective Layers) + MTP=3<br/>Pre-Folded BF16 LoRA + 6.5 GB KV (309K tok)"]
  end

  subgraph Spark1["Node 1 — DGX Spark (Rank 1, --headless)"]
    N1["vLLM 0.30.0 + vllm-looped-qwen38 (Image v0.2.0)<br/>GB10 SM121 | 128 GiB Unified RAM<br/>T=2 (64 Effective Layers) + MTP=3<br/>Pre-Folded BF16 LoRA + 6.5 GB KV (309K tok)"]
  end

  N0 <-->|"ConnectX-7 200GbE RoCEv2<br/>NCCL_PROTO=LL,Simple | MERGE_NICS=0"| N1
```

---

## Hardware & Software Prerequisites

- **2× NVIDIA DGX Spark** (`Grace-Blackwell GB10`, `ARM64` / `aarch64`, `128 GiB` unified LPDDR5X per node, `compute_cap = 12.1`)
- **200GbE ConnectX-7 RoCEv2 link** between Node 0 and Node 1 (direct QSFP/OSFP DAC cable or 200GbE switch)
- **OS & Drivers**: NVIDIA DGX OS / Ubuntu 24.04 (`aarch64`) with CUDA 13.0+ driver (`>= 580.x`), Docker + `nvidia-container-toolkit`, and `rdma-core`
- **Disk Space**: `~174 GiB` free on each node for `Qwen/Qwen3.8-Flash-Next-FP8` (`131` shards, `~173 GiB`) + `alesha-pro/Looped-Qwen3.8-Flash-Next` (`~268 MiB`) + `~35 GiB` for Docker image & SM121 JIT cache (`~210 GiB` total recommended)
- **SSH**: Passwordless SSH (`ssh-copy-id`) from Node 0 to Node 1

---

## 4-Step Quickstart (Clone-and-Run on Node 0)

### Step 1 — Clone & Configure `.env`

```bash
git clone https://github.com/Xdd-xund/Looped-Qwen3.8-Flash-Next-2x-DGX-Spark.git
cd Looped-Qwen3.8-Flash-Next-2x-DGX-Spark
cp .env.example .env
```

Edit `.env` to match your two nodes' 200GbE fabric IPs, SSH user, ConnectX-7 port, and weight directories:

```ini
NODE0_IP=10.42.0.1
NODE1_IP=10.42.0.2
NODE1_SSH=ubuntu@10.42.0.2

# Cable in Port 0 -> enp1s0f0np0 / rocep1s0f0,roceP2p1s0f0
# Cable in Port 1 -> enp1s0f1np1 / rocep1s0f1,roceP2p1s0f1
FABRIC_IFNAME=enp1s0f0np0
RDMA_HCAS=rocep1s0f0,roceP2p1s0f0
NCCL_IB_GID_INDEX=3

MODEL_DIR=/data/models/Qwen3.8-Flash-Next-FP8
ADAPTER_DIR=/data/models/Looped-Qwen3.8-Flash-Next
```

Verify hardware, RoCEv2 GIDs, unified memory headroom, and SSH:

```bash
./scripts/check_cluster_prereqs.sh --skip-weights
```

### Step 2 — Download & Sync Base Model + Looped Adapter (`~173.1 GiB`)

Downloads pinned `Qwen/Qwen3.8-Flash-Next-FP8` (`bcd9f01ddc9cff2316eb84281bebcd5b058bddce`, `131` shards) + `alesha-pro/Looped-Qwen3.8-Flash-Next` (`ckpt_final.safetensors` + `ckpt_final.json`) onto Node 0 and syncs both across the 200GbE link to Node 1:

```bash
# From HuggingFace Hub (supports HF_ENDPOINT mirror in .env):
./scripts/prepare_weights.sh

# Or download base model from ModelScope + adapter from HF:
./scripts/prepare_weights.sh --modelscope
```

### Step 3 — Build the `v0.2.0` Container Image & Stream to Node 1

Builds `looped-qwen38-dual-spark:v0.2.0` directly from official `vllm/vllm-openai:v0.30.0`, applies and byte-compile verifies all 11 `GB10`/`Qwen4Exp` patches + `vllm_looped_qwen38`, and streams the image over 200GbE SSH to Node 1:

```bash
./scripts/build_image.sh
```

### Step 4 — Launch the `TP=2` Cluster

```bash
# Preview the exact Rank 0 & Rank 1 `docker run` commands (optional):
python3 scripts/launch_cluster.py print-cmd

# Launch Rank 1 (Node 1) + Rank 0 (Node 0) and wait for /health readiness:
python3 scripts/launch_cluster.py start --wait
```

> **Note on Startup Time & Persistent JIT Cache**: Loading `173 GiB` (`131` shards) with on-the-fly FP8 `[128,128]→[64,64]` scale refinement takes `~15 minutes` on `GB10`. With a warm host `CACHE_DIR`, post-load engine init + CUDA Graph capture completes in **`~33 seconds`** (`~15–16 min` total to `READY`). The first cold boot adds `~5–9 minutes` of one-time `SM121` CuTeDSL/Triton/Inductor JIT compilation (`launch_cluster.py --wait` defaults to `--wait-timeout 1800`).

Lifecycle commands:
```bash
python3 scripts/launch_cluster.py status          # Container status + MemAvailable + /health
python3 scripts/launch_cluster.py logs -f         # Follow Rank 0 logs (--rank 1 for Node 1)
python3 scripts/launch_cluster.py stop            # Stop containers on both nodes
```

---

## API Usage & Benchmark Reproduction

### 1. Chat & Reasoning (`reasoning_effort` normalized automatically)

```bash
curl http://127.0.0.1:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-flash-next",
    "messages": [
      {"role": "user", "content": "Find the remainder when 7^2026 + 11^2026 is divided by 100."}
    ],
    "temperature": 0.6,
    "max_tokens": 1024,
    "reasoning_effort": "high"
  }'
```

### 2. Fast Deterministic Coding (`reasoning_effort: "none"`)

```bash
curl http://127.0.0.1:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-flash-next",
    "messages": [
      {"role": "user", "content": "Write an async token-bucket rate limiter in Python."}
    ],
    "temperature": 0.0,
    "max_tokens": 1024,
    "reasoning_effort": "none"
  }'
```

### 3. Run Streaming Benchmark & `4/4` Quality Gate

```bash
python3 benchmarks/run_benchmark.py \
  --base-url http://127.0.0.1:8888 \
  --model qwen3.8-flash-next \
  --label my_dual_spark \
  --out benchmarks/results/local_my_dual_spark.json \
  --verify-quality
```

---

## Repository Structure

```text
Looped-Qwen3.8-Flash-Next-2x-DGX-Spark/
├── Dockerfile                         # Reproducible image build from vllm/vllm-openai:v0.30.0
├── .env.example                       # Parameterized Dual-Spark cluster & RoCEv2 configuration
├── vllm_looped_qwen38/                # TP=2 Looped Qwen3.8 plugin (BF16 pre-fold, BatchedMixer, SM121 CuTeDSL)
├── patches/
│   ├── apply_gb10_qwen38_patches.py   # Idempotent SHA-256 & AST/bytecode verified patch installer
│   ├── mbx/                           # QSA RoPE clamp, fused MTP draft v2, page-cache fadvise, NVFP4 PLE
│   └── qwen/                          # Bounded-workspace QSA indexer, reasoning middleware, chat template
├── scripts/
│   ├── check_cluster_prereqs.sh       # 6-stage hardware, RAM, RoCEv2 GID, Docker & weight preflight check
│   ├── prepare_weights.sh             # HF / ModelScope weight + Looped adapter download & 200GbE rsync
│   ├── build_image.sh                 # Node 0 Docker build + zstd/gzip SSH stream to Node 1
│   ├── launch_cluster.py              # Turnkey TP=2 cluster controller (start/stop/status/logs/health/print-cmd)
│   └── verify_release_hygiene.py      # Zero-secret/PII, syntax, and Markdown link verifier
├── benchmarks/
│   ├── run_benchmark.py               # Async SSE latency/throughput + MTP acceptance + 4-test quality gate
│   └── results/                       # Verified v0.1.0 baseline & v0.2.0 optimized JSON reports
├── tests/
│   ├── test_repo_integrity.py         # Hygiene, Dockerfile, .env parser, and GB10 safety unit tests
│   └── test_tp2_equivalence.py        # Real-checkpoint TP=1 vs TP=2, Pre-Fold & BatchedMixer equivalence tests
└── docs/
    ├── ARCHITECTURE_AND_PATCHES.md    # Deep dive into recurrent depth, pre-folding, CuTeDSL, and KV math
    └── TROUBLESHOOTING.md             # GB10 expandable_segments rule, BuildKit, RoCEv2 ports, and OOM fixes
```

---

## License & Notices

- Scripts, plugin optimizations, and build recipes in this repository are released under the **[Apache License 2.0](LICENSE)**.
- Upstream licenses and attributions for Qwen, `Looped-Qwen3.8-Flash-Next` / `Strata`, vLLM, `b12x`, and NVIDIA libraries are detailed in **[`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md)**.
