#!/usr/bin/env python3
"""
Turnkey Dual NVIDIA DGX Spark (`2x GB10 SM121`, `2x 128 GiB`, Dual 200GbE RoCEv2)
Cluster Controller for `Looped-Qwen3.8-Flash-Next` (`T=2` + `MTP=3`, `looped-qwen38-dual-spark:v0.2.0`).

Supported actions:
  - `print-cmd` : Print exact Rank 0 & Rank 1 `docker run` commands (dry-run).
  - `start`     : Launch Rank 1 (headless worker via SSH) + Rank 0 (OpenAI server),
                  with optional `--wait` readiness polling and `--drop-page-cache`.
  - `stop`      : Stop and remove containers on both nodes.
  - `status`    : Show container status, host unified memory headroom, and `/health` state.
  - `logs`      : Show or follow container logs (`--rank 0` or `--rank 1`, `-f`).
  - `health`    : Query `/health` and `/v1/models` on Rank 0.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _strip_inline_comment(val: str) -> str:
    in_quote: str | None = None
    for idx, ch in enumerate(val):
        if ch in ("'", '"') and (idx == 0 or val[idx - 1] != "\\"):
            in_quote = None if in_quote == ch else (in_quote or ch)
        elif ch == "#" and in_quote is None and (idx == 0 or val[idx - 1].isspace()):
            return val[:idx].strip()
    return val.strip()


def load_dotenv(env_path: Path) -> dict[str, str]:
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = _strip_inline_comment(val.strip())
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        loaded[key] = val
    return loaded


def cfg_str(env_map: dict[str, str], key: str, default: str) -> str:
    env_val = os.environ.get(key)
    if env_val is not None and env_val != "":
        return env_val
    file_val = env_map.get(key)
    if file_val is not None and file_val != "":
        return file_val
    return default


def cfg_opt_str(env_map: dict[str, str], key: str, default: str) -> str:
    env_val = os.environ.get(key)
    if env_val is not None:
        return env_val
    file_val = env_map.get(key)
    if file_val is not None:
        return file_val
    return default


def cfg_int(env_map: dict[str, str], key: str, default: int) -> int:
    return int(cfg_str(env_map, key, str(default)))


def cfg_float(env_map: dict[str, str], key: str, default: float) -> float:
    return float(cfg_str(env_map, key, str(default)))


def cfg_bool(env_map: dict[str, str], key: str, default: bool) -> bool:
    raw = cfg_str(env_map, key, "1" if default else "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def run_local(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, text=True, capture_output=True, check=check)


def run_node1(node1_ssh: str, remote_cmd: str, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "ssh",
            "-n",
            "-o",
            "BatchMode=yes",
            "-o",
            "ControlPath=none",
            "-o",
            "ConnectTimeout=8",
            node1_ssh,
            remote_cmd,
        ],
        text=True,
        capture_output=True,
        check=check,
    )


def require_ok(res: subprocess.CompletedProcess, label: str) -> subprocess.CompletedProcess:
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        sys.exit(f"ERROR: {label} failed (exit {res.returncode}):\n{detail}")
    return res


def build_docker_cmd(
    *,
    rank: int,
    host_ip: str,
    master_ip: str,
    master_port: int,
    fabric_ifname: str,
    fabric_prefix_len: int,
    rdma_hcas: str,
    ib_gid_index: int,
    container_name: str,
    model_dir: str,
    adapter_dir: str,
    cache_dir: str,
    image: str,
    served_model_name: str,
    bind_host: str,
    port: int,
    cpuset_cpus: str,
    max_model_len: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    gpu_mem_util: float,
    kv_cache_memory: int,
    num_passes: int,
    prefold_bf16: bool,
    loop_cd_omega: float,
    num_spec_tokens: int,
    eager: bool,
) -> list[str]:
    # IMPORTANT (NVIDIA GB10 Unified Memory):
    # `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` MUST remain set on GB10
    # so PyTorch's caching allocator reuses virtual-address segments instead of
    # exhausting NVRM IOVA mapping metadata (`_iovaspaceCreateMappingDataFromMemDesc`)
    # during long-context (32K-64K+) prefill chunks.
    env_vars = {
        "VLLM_HOST_IP": host_ip,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
        "MBX_LOAD_DROP_CACHE": "1",
        "MBX_PLE_REPLICATE": "0",
        "MBX_FUSED_DRAFT": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "GLOO_SOCKET_IFNAME": fabric_ifname,
        "TP_SOCKET_IFNAME": fabric_ifname,
        "NCCL_SOCKET_IFNAME": fabric_ifname,
        "NCCL_IB_DISABLE": "0",
        "NCCL_IB_HCA": rdma_hcas,
        "NCCL_IB_GID_INDEX": str(ib_gid_index),
        "NCCL_IB_ROCE_VERSION_NUM": "2",
        "NCCL_IB_ADDR_FAMILY": "AF_INET",
        "NCCL_IB_SUBNET_AWARE_ROUTING": "1",
        "NCCL_IB_SUBNET_PREFIX_LEN": str(fabric_prefix_len),
        "NCCL_IB_MERGE_NICS": "0",
        "NCCL_CROSS_NIC": "0",
        "NCCL_IB_AUTO_DETECT": "0",
        "NCCL_CUMEM_ENABLE": "0",
        "NCCL_NVLS_ENABLE": "0",
        "NCCL_PROTO": "LL,Simple",
        "NCCL_MAX_NCHANNELS": "4",
        "NCCL_MIN_NCHANNELS": "1",
        "NCCL_IB_QPS_PER_CONNECTION": "1",
        "NCCL_IGNORE_CPU_AFFINITY": "1",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC": "180",
        "NCCL_DEBUG": "WARN",
        "VLLM_LOOPED_CKPT": "/models/adapter/ckpt_final.safetensors",
        "VLLM_LOOPED_NUM_PASSES": str(num_passes),
        "VLLM_LOOPED_CD_OMEGA": str(loop_cd_omega),
        "VLLM_LOOPED_PREFOLD_BF16": "1" if prefold_bf16 else "0",
        "HF_HOME": "/root/.cache/huggingface",
        "VLLM_CACHE_ROOT": "/root/.cache/vllm",
        "XDG_CACHE_HOME": "/root/.cache/vllm/xdg",
        "FLASHINFER_WORKSPACE_BASE": "/root/.cache/vllm/flashinfer",
        "DG_JIT_CACHE_DIR": "/root/.cache/vllm/deep_gemm",
        "TRITON_CACHE_DIR": "/root/.cache/vllm/triton",
        "TORCHINDUCTOR_CACHE_DIR": "/root/.cache/vllm/inductor",
        "CUDA_CACHE_PATH": "/root/.cache/vllm/cuda",
    }

    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        container_name,
        "--network",
        "host",
        "--ipc",
        "host",
        "--shm-size",
        "32g",
        "--gpus",
        "all",
        "--device",
        "/dev/infiniband:/dev/infiniband:rwm",
        "--cap-add",
        "CAP_IPC_LOCK",
        "--cap-add",
        "CAP_SYS_NICE",
        "--ulimit",
        "memlock=-1:-1",
        "--ulimit",
        "stack=67108864:67108864",
    ]
    if cpuset_cpus.strip():
        cmd += ["--cpuset-cpus", cpuset_cpus.strip()]

    cmd += [
        "-v",
        f"{model_dir}:/models/Qwen3.8-Flash-Next-FP8:ro",
        "-v",
        f"{adapter_dir}:/models/adapter:ro",
        "-v",
        f"{cache_dir}/vllm:/root/.cache/vllm",
        "-v",
        f"{cache_dir}/hf:/root/.cache/huggingface",
    ]
    for k, v in env_vars.items():
        cmd += ["-e", f"{k}={v}"]

    hf_overrides = {
        "architectures": ["LoopedQwen4ExpForConditionalGeneration"],
        "text_config": {"ple_embedding_dtype": "float8_e4m3fn"},
    }
    vllm_args = [
        "--entrypoint",
        "vllm",
        image,
        "serve",
        "/models/Qwen3.8-Flash-Next-FP8",
        "--served-model-name",
        served_model_name,
        "--tensor-parallel-size",
        "2",
        "--pipeline-parallel-size",
        "1",
        "--distributed-executor-backend",
        "mp",
        "--nnodes",
        "2",
        "--master-addr",
        master_ip,
        "--master-port",
        str(master_port),
        "--language-model-only",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--max-num-batched-tokens",
        str(max_num_batched_tokens),
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--kv-cache-memory",
        str(kv_cache_memory),
        "--kv-cache-dtype",
        "auto",
        "--block-size",
        "1632",
        "--mamba-ssm-cache-dtype",
        "bfloat16",
        "--gdn-prefill-backend",
        "triton",
        "--engram-config",
        '{"cpu_offload":false}',
        "--hf-overrides",
        json.dumps(hf_overrides, separators=(",", ":")),
        "--load-format",
        "safetensors",
        "--safetensors-load-strategy",
        "lazy",
        "--enable-prefix-caching",
        "--no-enable-flashinfer-autotune",
        "--disable-custom-all-reduce",
        "--async-scheduling",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_xml",
        "--reasoning-parser",
        "qwen3",
        "--enable-prompt-tokens-details",
        "--chat-template",
        "/opt/qwen/chat_template.jinja",
        "--middleware",
        "qwen_input_compat.ReasoningInput",
    ]
    if eager:
        vllm_args.append("--enforce-eager")
    else:
        comp_cfg = {
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": [1, 2, 4, 6, 8, 12, 16, 24, 32],
            "compile_ranges_endpoints": [32],
        }
        vllm_args += ["--compilation-config", json.dumps(comp_cfg, separators=(",", ":"))]

    if num_spec_tokens > 0:
        spec_cfg = {
            "method": "mtp",
            "num_speculative_tokens": num_spec_tokens,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
            "moe_backend": "auto",
            "disable_eagle_block_drop": True,
        }
        vllm_args += ["--speculative-config", json.dumps(spec_cfg, separators=(",", ":"))]

    if rank == 0:
        vllm_args += ["--node-rank", "0", "--host", bind_host, "--port", str(port)]
    else:
        vllm_args += ["--node-rank", "1", "--headless"]

    return cmd + vllm_args


def check_health(port: int, timeout: float = 3.0) -> tuple[bool, str]:
    url = f"http://127.0.0.1:{port}/health"
    try:
        with _DIRECT_OPENER.open(url, timeout=timeout) as resp:
            return resp.status == 200, f"HTTP {resp.status}"
    except Exception as exc:
        return False, str(exc)


def container_state(container_name: str, node1_ssh: str | None = None) -> str:
    q = shlex.quote(f"name=^{container_name}$")
    fmt = shlex.quote("{{.Status}}")
    if node1_ssh is None:
        res = run_local(["docker", "ps", "-a", "--filter", f"name=^{container_name}$", "--format", "{{.Status}}"])
    else:
        res = run_node1(node1_ssh, f"docker ps -a --filter {q} --format {fmt}")
    if res.returncode != 0:
        return f"unreachable ({(res.stderr or '').strip()})"
    return res.stdout.strip() or "not running"


def query_mem_avail_gib(node1_ssh: str | None = None) -> str:
    awk_prog = 'awk \'/MemAvailable/ {printf "%.2f GiB\\n", $2/1048576}\' /proc/meminfo'
    if node1_ssh is None:
        res = run_local(["bash", "-c", awk_prog])
    else:
        res = run_node1(node1_ssh, awk_prog)
    return res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else "n/a"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--env-file", default=str(REPO_ROOT / ".env"))
    known, _ = pre.parse_known_args(argv)
    env_map = load_dotenv(Path(known.env_file))

    fabric_if = cfg_str(env_map, "FABRIC_IFNAME", "enp1s0f0np0")
    rdma_hcas = cfg_str(env_map, "RDMA_HCAS", "rocep1s0f0,roceP2p1s0f0")
    model_dir = cfg_str(env_map, "MODEL_DIR", "/data/models/Qwen3.8-Flash-Next-FP8")
    adapter_dir = cfg_str(env_map, "ADAPTER_DIR", "/data/models/Looped-Qwen3.8-Flash-Next")
    cache_dir = cfg_str(env_map, "CACHE_DIR", "/var/tmp/vllm-qwen38-looped-sm121")

    ap = argparse.ArgumentParser(
        description="Turnkey Dual DGX Spark TP=2 Launcher for Looped-Qwen3.8-Flash-Next"
    )
    ap.add_argument("action", choices=["print-cmd", "start", "stop", "status", "logs", "health"])
    ap.add_argument("--env-file", default=known.env_file, help="Path to .env configuration file")
    ap.add_argument("--image", default=cfg_str(env_map, "IMAGE", "looped-qwen38-dual-spark:v0.2.0"))
    ap.add_argument("--container-name", default=cfg_str(env_map, "CONTAINER_NAME", "vllm-fn"))
    ap.add_argument("--node0-ip", default=cfg_str(env_map, "NODE0_IP", "10.42.0.1"))
    ap.add_argument("--node1-ip", default=cfg_str(env_map, "NODE1_IP", "10.42.0.2"))
    ap.add_argument("--node1-ssh", default=cfg_str(env_map, "NODE1_SSH", "ubuntu@10.42.0.2"))
    ap.add_argument("--fabric-ifname", default=fabric_if)
    ap.add_argument("--node1-fabric-ifname", default=cfg_str(env_map, "NODE1_FABRIC_IFNAME", fabric_if))
    ap.add_argument("--fabric-prefix-len", type=int, default=cfg_int(env_map, "FABRIC_PREFIX_LEN", 24))
    ap.add_argument("--rdma-hcas", default=rdma_hcas)
    ap.add_argument("--node1-rdma-hcas", default=cfg_str(env_map, "NODE1_RDMA_HCAS", rdma_hcas))
    ap.add_argument("--ib-gid-index", type=int, default=cfg_int(env_map, "NCCL_IB_GID_INDEX", 3))
    ap.add_argument("--model-dir", default=model_dir)
    ap.add_argument("--node1-model-dir", default=cfg_str(env_map, "NODE1_MODEL_DIR", model_dir))
    ap.add_argument("--adapter-dir", default=adapter_dir)
    ap.add_argument("--node1-adapter-dir", default=cfg_str(env_map, "NODE1_ADAPTER_DIR", adapter_dir))
    ap.add_argument("--cache-dir", default=cache_dir)
    ap.add_argument("--node1-cache-dir", default=cfg_str(env_map, "NODE1_CACHE_DIR", cache_dir))
    ap.add_argument("--host", default=cfg_str(env_map, "HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=cfg_int(env_map, "PORT", 8888))
    ap.add_argument("--master-port", type=int, default=cfg_int(env_map, "MASTER_PORT", 50000))
    ap.add_argument("--served-model-name", default=cfg_str(env_map, "SERVED_MODEL_NAME", "qwen3.8-flash-next"))
    ap.add_argument("--cpuset-cpus", default=cfg_opt_str(env_map, "CPUSET_CPUS", "5-9,15-19"))
    ap.add_argument("--max-model-len", type=int, default=cfg_int(env_map, "MAX_MODEL_LEN", 262144))
    ap.add_argument("--max-num-seqs", type=int, default=cfg_int(env_map, "MAX_NUM_SEQS", 8))
    ap.add_argument("--max-num-batched-tokens", type=int, default=cfg_int(env_map, "MAX_NUM_BATCHED_TOKENS", 8192))
    ap.add_argument("--gpu-memory-utilization", type=float, default=cfg_float(env_map, "GPU_MEMORY_UTILIZATION", 0.80))
    ap.add_argument("--kv-cache-memory", type=int, default=cfg_int(env_map, "KV_CACHE_MEMORY", 6500000000))
    ap.add_argument("--num-passes", type=int, default=cfg_int(env_map, "NUM_PASSES", 2))
    ap.add_argument("--loop-cd-omega", type=float, default=cfg_float(env_map, "LOOP_CD_OMEGA", 0.0))
    ap.add_argument("--num-spec-tokens", type=int, default=cfg_int(env_map, "NUM_SPEC_TOKENS", 3))
    ap.add_argument("--no-prefold-bf16", action="store_true", help="Disable load-time BF16 LoRA pre-folding")
    ap.add_argument("--eager", action="store_true", help="Disable CUDA graphs and run in eager mode")
    ap.add_argument("--wait", action="store_true", help="Wait until /health returns HTTP 200")
    ap.add_argument("--wait-timeout", type=int, default=1800, help="Readiness timeout in seconds (default: 1800)")
    ap.add_argument("--drop-page-cache", action="store_true", help="Attempt non-interactive sudo drop_caches on both nodes before start")
    ap.add_argument("--rank", type=int, choices=[0, 1], default=0, help="Target rank for 'logs'")
    ap.add_argument("--tail", type=int, default=80, help="Number of log lines for 'logs'")
    ap.add_argument("-f", "--follow", action="store_true", help="Follow log output")
    args = ap.parse_args(argv)
    args.prefold_bf16 = cfg_bool(env_map, "PREFOLD_BF16", True) and not args.no_prefold_bf16
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    cmd0 = build_docker_cmd(
        rank=0,
        host_ip=args.node0_ip,
        master_ip=args.node0_ip,
        master_port=args.master_port,
        fabric_ifname=args.fabric_ifname,
        fabric_prefix_len=args.fabric_prefix_len,
        rdma_hcas=args.rdma_hcas,
        ib_gid_index=args.ib_gid_index,
        container_name=args.container_name,
        model_dir=args.model_dir,
        adapter_dir=args.adapter_dir,
        cache_dir=args.cache_dir,
        image=args.image,
        served_model_name=args.served_model_name,
        bind_host=args.host,
        port=args.port,
        cpuset_cpus=args.cpuset_cpus,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_mem_util=args.gpu_memory_utilization,
        kv_cache_memory=args.kv_cache_memory,
        num_passes=args.num_passes,
        prefold_bf16=args.prefold_bf16,
        loop_cd_omega=args.loop_cd_omega,
        num_spec_tokens=args.num_spec_tokens,
        eager=args.eager,
    )
    cmd1 = build_docker_cmd(
        rank=1,
        host_ip=args.node1_ip,
        master_ip=args.node0_ip,
        master_port=args.master_port,
        fabric_ifname=args.node1_fabric_ifname,
        fabric_prefix_len=args.fabric_prefix_len,
        rdma_hcas=args.node1_rdma_hcas,
        ib_gid_index=args.ib_gid_index,
        container_name=args.container_name,
        model_dir=args.node1_model_dir,
        adapter_dir=args.node1_adapter_dir,
        cache_dir=args.node1_cache_dir,
        image=args.image,
        served_model_name=args.served_model_name,
        bind_host=args.host,
        port=args.port,
        cpuset_cpus=args.cpuset_cpus,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_mem_util=args.gpu_memory_utilization,
        kv_cache_memory=args.kv_cache_memory,
        num_passes=args.num_passes,
        prefold_bf16=args.prefold_bf16,
        loop_cd_omega=args.loop_cd_omega,
        num_spec_tokens=args.num_spec_tokens,
        eager=args.eager,
    )

    if args.action == "print-cmd":
        print("# === Rank 1 (Node 1 — Headless Worker) ===")
        print(f"ssh {shlex.quote(args.node1_ssh)} {shlex.quote(shlex.join(cmd1))}\n")
        print("# === Rank 0 (Node 0 — Head & OpenAI API Server) ===")
        print(shlex.join(cmd0))
        return 0

    if args.action == "stop":
        q_name = shlex.quote(args.container_name)
        run_local(["docker", "rm", "-f", args.container_name])
        r1 = run_node1(args.node1_ssh, f"docker rm -f {q_name} >/dev/null 2>&1 || true")
        if r1.returncode != 0:
            print(f"[WARN] Could not reach {args.node1_ssh} during stop: {(r1.stderr or '').strip()}", file=sys.stderr)
        print(f"Stopped '{args.container_name}' on Node 0 and Node 1 ({args.node1_ssh}).")
        return 0

    if args.action == "status":
        s0 = container_state(args.container_name, None)
        s1 = container_state(args.container_name, args.node1_ssh)
        m0 = query_mem_avail_gib(None)
        m1 = query_mem_avail_gib(args.node1_ssh)
        ok, detail = check_health(args.port)
        print(f"Rank 0 (local {args.node0_ip})       : {s0} | MemAvailable={m0}")
        print(f"Rank 1 ({args.node1_ssh}) : {s1} | MemAvailable={m1}")
        print(f"API Health (127.0.0.1:{args.port}) : {'READY' if ok else f'NOT READY ({detail})'}")
        return 0 if ok else 1

    if args.action == "health":
        ok, detail = check_health(args.port)
        if not ok:
            print(f"UNHEALTHY: {detail}", file=sys.stderr)
            return 1
        try:
            with _DIRECT_OPENER.open(f"http://127.0.0.1:{args.port}/v1/models", timeout=5) as resp:
                models = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            print(f"UNHEALTHY (/v1/models failed): {exc}", file=sys.stderr)
            return 1
        print(f"HEALTHY (:{args.port}) -> models={[m.get('id') for m in models.get('data', [])]}")
        return 0

    if args.action == "logs":
        log_cmd = ["docker", "logs", "--tail", str(args.tail)]
        if args.follow:
            log_cmd.append("-f")
        log_cmd.append(args.container_name)
        if args.rank == 0:
            return subprocess.call(log_cmd)
        return subprocess.call(["ssh", "-o", "ControlPath=none", args.node1_ssh, shlex.join(log_cmd)])

    # action == "start"
    for p in (Path(args.cache_dir) / "vllm", Path(args.cache_dir) / "hf"):
        p.mkdir(parents=True, exist_ok=True)
    q_n1_vllm = shlex.quote(f"{args.node1_cache_dir}/vllm")
    q_n1_hf = shlex.quote(f"{args.node1_cache_dir}/hf")
    require_ok(
        run_node1(args.node1_ssh, f"mkdir -p -- {q_n1_vllm} {q_n1_hf}"),
        f"SSH / cache mkdir on {args.node1_ssh}",
    )

    q_name = shlex.quote(args.container_name)
    run_local(["docker", "rm", "-f", args.container_name])
    run_node1(args.node1_ssh, f"docker rm -f {q_name} >/dev/null 2>&1 || true")

    if args.drop_page_cache:
        print("Dropping clean OS page cache on Node 0 & Node 1 (non-interactive sudo -n)...")
        run_local(["bash", "-c", "sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true"])
        run_node1(args.node1_ssh, "sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true")

    print(f"[1/2] Starting Rank 1 headless worker on {args.node1_ssh} ({args.node1_ip})...")
    r1 = require_ok(run_node1(args.node1_ssh, shlex.join(cmd1)), f"Rank 1 docker run on {args.node1_ssh}")
    print(f"      Rank 1 container ID: {r1.stdout.strip()[:12]}")
    time.sleep(2.0)

    print(f"[2/2] Starting Rank 0 API server on Node 0 ({args.node0_ip}:{args.port})...")
    r0 = run_local(cmd0)
    if r0.returncode != 0:
        detail = (r0.stderr or r0.stdout or "").strip()
        print(f"ERROR: Rank 0 docker run on Node 0 failed (exit {r0.returncode}); cleaning up Rank 1...", file=sys.stderr)
        run_node1(args.node1_ssh, f"docker rm -f {q_name} >/dev/null 2>&1 || true")
        sys.exit(f"{detail}")
    print(f"      Rank 0 container ID: {r0.stdout.strip()[:12]}")

    if not args.wait:
        print(f"\nCluster containers started. Follow startup with:\n  python3 scripts/launch_cluster.py logs -f")
        return 0

    print(f"Waiting up to {args.wait_timeout}s for http://127.0.0.1:{args.port}/health ...")
    t0 = time.monotonic()
    while time.monotonic() - t0 < args.wait_timeout:
        ok, _ = check_health(args.port)
        if ok:
            elapsed = time.monotonic() - t0
            print(f"[READY] {args.served_model_name} is live at http://127.0.0.1:{args.port}/v1 ({elapsed:.1f}s)")
            return 0
        s0 = container_state(args.container_name, None)
        s1 = container_state(args.container_name, args.node1_ssh)
        if s0.startswith("Exited") or s1.startswith("Exited"):
            print(f"ERROR: Container exited prematurely (Rank0='{s0}', Rank1='{s1}').", file=sys.stderr)
            if s0.startswith("Exited"):
                print("--- Recent Rank 0 logs ---", file=sys.stderr)
                tail0 = run_local(["docker", "logs", "--tail", "40", args.container_name])
                sys.stderr.write((tail0.stdout or "") + (tail0.stderr or ""))
            if s1.startswith("Exited"):
                print(f"--- Recent Rank 1 ({args.node1_ssh}) logs ---", file=sys.stderr)
                tail1 = run_node1(args.node1_ssh, f"docker logs --tail 40 {q_name}")
                sys.stderr.write((tail1.stdout or "") + (tail1.stderr or ""))
            run_local(["docker", "rm", "-f", args.container_name])
            run_node1(args.node1_ssh, f"docker rm -f {q_name} >/dev/null 2>&1 || true")
            return 1
        time.sleep(4.0)

    print(f"ERROR: Timed out after {args.wait_timeout}s waiting for /health.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
