# Troubleshooting Guide (2× NVIDIA DGX Spark — `GB10 SM121`)

Common hardware, unified-memory, Docker, and RoCEv2 networking issues when deploying `Looped-Qwen3.8-Flash-Next` across two NVIDIA DGX Spark nodes.

---

## 1. CRITICAL GB10 Rule: Never Remove `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

On NVIDIA Grace-Blackwell `GB10` (`128 GiB` unified LPDDR5X), replacing `expandable_segments:True` with traditional split-allocator flags (such as `max_split_size_mb:128`) causes repeated raw `cudaMalloc` segment allocations during `32K–64K` prefill chunks that can exhaust NVRM IOVA mapping metadata in the Linux kernel driver:

```text
NVRM: _iovaspaceCreateMappingDataFromMemDesc: failed to allocate 0x40028 bytes
NVRM: Assertion failed: status == NV_OK @ mem_desc.c:4479
```

[`scripts/launch_cluster.py`](../scripts/launch_cluster.py) hardcodes `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` automatically. **Do not override or disable it.** If a node ever wedges in an NVRM driver lock after manual allocator experiments, power-cycle that node cleanly before restarting the cluster.

---

## 2. Docker BuildKit `overlay2` Mount Error During Image Build

On Ubuntu 24.04 / DGX OS (`aarch64`), Docker BuildKit can occasionally fail mounting intermediate layers with `failed to mount ... overlay: invalid argument`.

[`scripts/build_image.sh`](../scripts/build_image.sh) sets `DOCKER_BUILDKIT=0` by default, which uses the classic builder and completes reliably in seconds. If running `docker build` manually, prefix with `DOCKER_BUILDKIT=0`:

```bash
DOCKER_BUILDKIT=0 docker build -t looped-qwen38-dual-spark:v0.2.0 .
```

---

## 3. ConnectX-7 Port 0 vs. Port 1 Interface & RDMA Naming

Each NVIDIA DGX Spark exposes **two** physical 200GbE ports on its ConnectX-7 adapter, and each physical port appears as **two** PCIe root-complex RDMA devices (`rocep1s0f*` and `roceP2p1s0f*`):

| Physical Cable Port | `FABRIC_IFNAME` | `RDMA_HCAS` |
| :--- | :--- | :--- |
| **Port 0** (default in `.env.example`) | `enp1s0f0np0` | `rocep1s0f0,roceP2p1s0f0` |
| **Port 1** | `enp1s0f1np1` | `rocep1s0f1,roceP2p1s0f1` |

Note that [`scripts/launch_cluster.py`](../scripts/launch_cluster.py) sets `NCCL_IB_SUBNET_AWARE_ROUTING=1`, `NCCL_IB_MERGE_NICS=0`, and `NCCL_CROSS_NIC=0` so NCCL cleanly pairs the active dual root-complex HCAs without cross-rail timeouts. Verify active links on both nodes with:

```bash
rdma link
ip -4 -br addr
./scripts/check_cluster_prereqs.sh
```

---

## 4. Stale SSH `ControlMaster` Socket (`Broken pipe` After Node 1 Reboot)

If your `~/.ssh/config` enables `ControlMaster auto` for Node 1 and Node 1 is rebooted, stale multiplex sockets can emit `mux_client_request_session: read from master failed: Broken pipe`.

All scripts in this repository pass `-o ControlPath=none` automatically so cluster lifecycle commands (`start`, `stop`, `status`, `check_cluster_prereqs.sh`) are immune to stale SSH multiplex sockets. For interactive shells, clear any stale socket with `ssh -O exit <node1>` or `rm -f ~/.ssh/cm-* ~/.ssh/master-*`.

---

## 5. Unified Memory Headroom & Competing Containers (`128 GiB` LPDDR5X)

`Looped-Qwen3.8-Flash-Next` (`TP=2`, `T=2`, `MTP=3`) uses **`89.53 GiB`** of loaded model parameters per rank (FP8 experts + BF16 attention/shared experts + GPU-resident FP8 PLE table + `~0.92 GiB` cloned Pass-1 BF16 weights + MTP) + `6.05 GiB` (`6.5 GB`) KV cache + `1.42 GiB` CUDA Graphs + Mamba SSM / runtime workspaces per node, leaving **`~7.5–8.2 GiB`** `MemAvailable` at ready and **`~3.0–5.0 GiB`** even under heavy `61K–153K` prefill + `C=8` concurrency (reclaiming `+4.0 GiB/rank` over the `10.5 GB` KV configuration in `v020_optimized_ab.json`).

If startup fails with `OutOfMemoryError` or host OOM:
1. Ensure no other LLM containers (e.g. `ernie55-dual-spark` or a stale `vllm` worker) are running on **either** Node 0 or Node 1 (`docker ps -a`).
2. Pass `--drop-page-cache` when starting if clean OS file cache is holding memory:
   ```bash
   python3 scripts/launch_cluster.py start --drop-page-cache --wait
   ```
3. If running additional resident services (`> 5 GiB`) on Node 0, reduce `KV_CACHE_MEMORY` in `.env` from `6500000000` (`309K` tokens) to `5500000000` (`~262K` tokens).
