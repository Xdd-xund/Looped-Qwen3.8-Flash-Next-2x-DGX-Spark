# 双机 NVIDIA DGX Spark (`GB10 SM121`) 部署与深度加速 `Looped-Qwen3.8-Flash-Next` (`T=2` + `MTP=3`) 完整指南

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base_Model-Qwen3.8--Flash--Next--FP8_(125B_A6B)-green)](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8)
[![Looped Adapter](https://img.shields.io/badge/Looped_Depth-T%3D2_(48%E2%86%9264_Layers)_%2B_MTP%3D3-purple)](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)
[![Hardware](https://img.shields.io/badge/Hardware-2%C3%97_NVIDIA_DGX_Spark_(GB10_SM121)-76b900)](docs/ARCHITECTURE_AND_PATCHES.md)

**[English](README.md) | [简体中文](README_CN.md) | [架构与底层优化详解](docs/ARCHITECTURE_AND_PATCHES.md) | [常见问题排查](docs/TROUBLESHOOTING.md) | [版本记录](CHANGELOG.md)**

本仓库提供一套**开箱即用、100% 可复刻**的容器构建、GB10 (`SM121`) CuTeDSL/Triton 算子调优、加载期 BF16 LoRA 无损预折叠、200GbE ConnectX-7 RoCEv2 双机 `TP=2` 编排及基准评测方案，用于在 **2 台 NVIDIA DGX Spark (`Grace-Blackwell GB10`，单机 `128 GiB` LPDDR5X 统一内存)** 上满血运行 **[`Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)**（基于 `Qwen/Qwen3.8-Flash-Next-FP8` `125B-A6B`，通过 `T=2` 循环深度适配器将 `48` 层物理网络扩展为 **`64` 层等效推理深度**，配合 `MTP=3` 多词元投机解码与 **`262,144` (256K)** 原生超长上下文）。

---

## 为什么需要本仓库？（双机 DGX Spark 上的 6 大核心瓶颈与适配项）

官方 `vLLM 0.30.0` 与上游 `vllm-looped-qwen38` 默认仅面向单卡数据中心 GPU（`SM90`/`SM100`），直接在双机 DGX Spark（`SM121`、`TP=2`、`128 GiB` CPU/GPU 共享统一内存）上部署会遇到 6 处关键问题：

1. **`TP=2` 融合投影层的 LoRA 切分错位与重复规约**：`in_proj_qkvz`、`in_proj_ba`、`qkv_proj`、`shared_expert.gate_up_proj` 在 `TP=2` 下按逻辑子块交错切分，且 `shared_expert.down_proj` 为 `reduce_results=False`（由外层 `FusedMoE` 统一 `AllReduce`），直接包裹会导致数学错位或双倍求和。
2. **`210` 个动态 `SlicedLoRALinear` 包装器打断算子融合与 CUDA Graph**：每步额外触发数百次小矩阵启动，并导致 Pass-1 与 Coda 共 `32` 层 MoE 的 `_fse_fuse_gate=True` 门控融合失效。
3. **跨遍混洗器（Cross-Pass Mixers）多达 `49` 次碎化 FP32 算子调用**：每轮循环包含 `1` 个 `WorkspaceEntry` 与 `16` 个 `CrossPassMixer`（共 `17` 次独立 FP32 RMSNorm + `32` 次微型 FP32 GEMM）。
4. **`GB10 (SM121)` 未解锁 `CuTeDSL SkinnyGemm` 与 `Triton FP8 MoE` 最优分块**：上游 `low_latency_gemm.py` 仅对 `SM100` (`TP=1`) 开放低延迟矩阵乘，导致 `GB10` 回退至慢速通用 `cuBLAS`（例如 `ParallelLMHead` 耗时 `3.48 ms`，调优后仅 `2.42 ms`，达 `96%` 物理内存带宽极限）。
5. **QSA 稀疏注意力图捕获越界、MTP 多步元数据缺失及长文本显存尖峰**：`SM121` CUDA Graph 预热时 `_qsa_pre_indexer_kernel` 触发 RoPE 越界访问，原生 `qsa_cache.py` 在多步 MTP 草稿阶段未刷新 `visible_blocks`，且超长预填充缺少分块工作区上限。
6. **128 GiB 统一内存 Page Cache 膨胀与 NVRM IOVA 映射耗尽陷阱**：流式读取 `131` 个 safetensors 分片（磁盘体积 `~173 GiB`）会挤占统一内存页缓存；同时在 `GB10` 上**绝不能移除 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`**，否则 `61K` 长文本预填充会触发内核驱动 `_iovaspaceCreateMappingDataFromMemDesc` 锁死。

本仓库通过 [`vllm_looped_qwen38/`](vllm_looped_qwen38/)、幂等构建补丁 [`patches/apply_gb10_qwen38_patches.py`](patches/apply_gb10_qwen38_patches.py) 与集群控制器 [`scripts/launch_cluster.py`](scripts/launch_cluster.py) **一次性无损解决全部问题**（真实权重等价性校验 `max_abs_diff <= 1.84e-5`，综合能力与 Agent 实测满分 **`100.0 / 100.0`**）。

---

## 实测性能对比（双机 DGX Spark `TP=2`，`T=2` 等效 64 层 + `MTP=3`，`262K` 上下文）

原始评测 JSON 报告保存在 [`benchmarks/results/`](benchmarks/results/)：

| 评测场景 / 指标 | `v0.1.0`（初始 `TP=2` Eager 基线） | `v0.2.0`（预折叠 + CuTeDSL + CUDA Graph） | 提升幅度 |
| :--- | :---: | :---: | :---: |
| **中文运维/问答单路解码 (`cn_ops_c1`, `C=1`)** | `33.79 tok/s` | **`43.00 tok/s`** | **`+27.3%`** |
| **确定性代码生成 (`code_c1`, `C=1`, `T=0.0`)** | `35.42 tok/s` (`565.5 ms` TTFT) | **`41.56 tok/s`** (`458.4 ms` TTFT) | **`+17.3%`** |
| **深度思考推理 (`thinking_c1`, `xhigh`)** | `35.46 tok/s` | **`39.45 tok/s`** | **`+11.3%`** |
| **Cold `61.4K` 超长文本预填充首字延迟** | `43.07 s`（大海捞针 `4/4`） | **`37.32 s`**（大海捞针 `4/4`） | **提速 `+15.4%`** |
| **`61.4K` 冷预填充后单路解码速度** | `30.60 tok/s` | **`37.79 tok/s`** | **`+23.5%`** |
| **Warm `61.4K` 前缀缓存命中 TTFT** | `1,166.2 ms`（命中 `59.9K`） | **`898.8 ms`**（命中 `60.4K`） | **提速 `+29.8%`** |
| **Warm `61.4K` 前缀缓存命中后解码速度** | `37.05 tok/s` | **`45.61 tok/s`** | **`+23.1%`** |
| **双并发总吞吐 (`C=2`)** | `50.47 tok/s` | **`57.81 tok/s`** | **`+14.5%`** |
| **四并发总吞吐 (`C=4`)** | `78.78 tok/s` | **`87.84 tok/s`** | **`+11.5%`** |
| **MTP=3 投机解码接受率** | `69.4%` (`3.08 tok/step`) | **`70.72%` (`3.12 tok/step`)** | 零投机退化 |
| **5 维综合能力与真机 Agent 评测** | `100.0 / 100.0` | **`100.0 / 100.0`** | **零精度损失** |

<sub>*评测与内存水位说明：`v010_eager_baseline.json` 与 `v020_optimized_ab.json` 归档了完整 5 维能力与联网 Agent 实测（含 `61.4K` 4/4 大海捞针、代码修复、资源计算、严格 JSON、工具调用克制性及真机多轮搜索 Agent，总分 `100.0/100.0`），MTP=3 接受率直接采自 vLLM `/metrics` (`spec_decode_num_accepted_tokens_total / spec_decode_num_draft_tokens_total`)。首轮 A/B 实测采用 `10.5 GB` KV 配额（主节点最低 `MemAvailable` 为 `0.71 GiB`）；正式版默认 `6.5 GB/rank`（`KV_CACHE_MEMORY=6500000000` = `309,675` tokens，达 `262K` 最大上下文的 `1.18×`）的完整终验报告已归档于 [`benchmarks/results/v020_65gb_kv_verify.json`](benchmarks/results/v020_65gb_kv_verify.json)（`C=1` 代码 `48.05 tok/s`、`C=8` 并发峰值 `129.17 tok/s`、`61.6K` 冷预填充 `2,131.6 tok/s` 且 `4/4` 大海捞针全中、热前缀 `906.6 ms`、`4/4` 无损质量门禁全过，就绪余量 `~7.5–8.2 GiB`、重压后稳态 `3.20 / 5.17 GiB`）。独立复现脚本详见 [`benchmarks/run_benchmark.py`](benchmarks/run_benchmark.py)。*</sub>

---

## 4 步完整复刻流程（在主节点 Node 0 上执行）

### 第 1 步：克隆仓库并配置 `.env`

```bash
git clone https://github.com/Xdd-xund/Looped-Qwen3.8-Flash-Next-2x-DGX-Spark.git
cd Looped-Qwen3.8-Flash-Next-2x-DGX-Spark
cp .env.example .env
```

按实际双机环境修改 `.env`（确认双机 200GbE 网口 IP、免密 SSH 用户名、ConnectX-7 插线端口及模型存放路径），随后运行预检：

```bash
./scripts/check_cluster_prereqs.sh --skip-weights
```

### 第 2 步：下载并同步基座模型与 Looped 适配器（`~173.1 GiB`）

```bash
# 使用 HuggingFace CLI 下载（支持在 .env 中设置 HF_ENDPOINT=https://hf-mirror.com）：
./scripts/prepare_weights.sh

# 或使用 ModelScope 下载基座权重 + HF 下载轻量适配器（268 MiB），并自动通过 200GbE 同步至 Node 1：
./scripts/prepare_weights.sh --modelscope
```

> 若主节点本地已有权重，只需在 `.env` 中将 `MODEL_DIR` 与 `ADAPTER_DIR` 指向对应目录；若需同步给从节点，执行 `./scripts/prepare_weights.sh --sync-only`，再用 `./scripts/check_cluster_prereqs.sh` 复核 `131/131` 分片与适配器完整性。

### 第 3 步：构建 `v0.2.0` 容器镜像并流式分发至 Node 1

基于官方公开镜像 `vllm/vllm-openai:v0.30.0` 一键构建（默认启用 `DOCKER_BUILDKIT=0` 规避 DGX OS overlay2 挂载兼容性问题），完成全部 11 项补丁校验与字节码编译后自动通过 200GbE 同步至 Node 1：

```bash
./scripts/build_image.sh
```

### 第 4 步：一键启动双机 `TP=2` 服务

```bash
# （可选）预览 Rank 0 与 Rank 1 完整 docker run 命令：
python3 scripts/launch_cluster.py print-cmd

# 启动双机容器并等待 /health 就绪：
python3 scripts/launch_cluster.py start --wait
```

> **启动耗时与缓存说明**：`131` 个分片（`173 GiB`）加载与 FP8 `[128,128]→[64,64]` scale 重排在 `GB10` 上约需 **15 分钟**；宿主机 `CACHE_DIR` 命中后，引擎初始化与 CUDA Graph 捕获仅需 **~33 秒**（总计 **~15–16 分钟** 就绪；首次空缓存冷启动额外增加 5–9 分钟 SM121 JIT 编译，`launch_cluster.py --wait` 默认超时为 `1800s`）。默认配置 `--kv-cache-memory 6500000000`（`6.5 GB/rank`）在 17 层 QSA+MTP 稀疏缓存架构下即可提供 **`309,675` tokens** 容量（超过 `262K` 最大上下文），同时在双机 `128 GiB` 统一内存上就绪态保留 **`~7.5–8.2 GiB`**（`61K–153K` + `C=8` 重压后仍余 **`~3.0–5.0 GiB`**）系统可用内存。

常用运维命令：
```bash
python3 scripts/launch_cluster.py status          # 查看双机容器、剩余可用内存与 API 健康状态
python3 scripts/launch_cluster.py logs -f         # 跟踪主节点日志（加 --rank 1 查看从节点）
python3 scripts/launch_cluster.py stop            # 停止并移除双机容器
```

---

## 接口调用与基准测试复现

服务默认监听 `http://<NODE0_IP>:8888/v1`，内置 `qwen_input_compat.ReasoningInput` 中间件（自动兼容 `reasoning_effort: "high"|"max"|"none"|"off"`）与 `qwen3_xml` 原生工具调用解析器：

```bash
python3 benchmarks/run_benchmark.py \
  --base-url http://127.0.0.1:8888 \
  --model qwen3.8-flash-next \
  --label reproduce_v020 \
  --out benchmarks/results/local_reproduce_v020.json \
  --verify-quality
```

---

## 开源许可与致谢

- 本仓库编排脚本、插件优化与构建方案采用 **[Apache License 2.0](LICENSE)** 协议开源。
- 上游模型与第三方开源组件声明详见 **[`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md)**。
