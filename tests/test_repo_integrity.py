#!/usr/bin/env python3
"""Unit and integrity tests for the open-source Looped-Qwen3.8-Flash-Next Dual DGX Spark repository."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class RepoIntegrityTest(unittest.TestCase):
    def test_release_hygiene_passes(self) -> None:
        hygiene = load_module("verify_release_hygiene", "scripts/verify_release_hygiene.py")
        errors = hygiene.verify_repo(REPO_ROOT)
        self.assertEqual(errors, [], f"Hygiene check errors: {errors}")

    def test_required_files_exist(self) -> None:
        required = [
            "README.md",
            "README_CN.md",
            "LICENSE",
            "THIRD-PARTY-NOTICES.md",
            "CHANGELOG.md",
            ".gitignore",
            ".dockerignore",
            ".env.example",
            "Dockerfile",
            "patches/apply_gb10_qwen38_patches.py",
            "patches/mbx/overlays-v030/qsa_cache.py",
            "patches/mbx/patches/03-qsa-pre-indexer-rope-clamp.py",
            "patches/mbx/patches/05-qsa-fused-draft-v2.py",
            "patches/mbx/patches/11-lm-head-quant-config.py",
            "patches/mbx/patches/13-loader-drop-page-cache-v029.py",
            "patches/mbx/patches/16-mtp-draft-scale.py",
            "patches/mbx/patches/17-hc-quant-config.py",
            "patches/mbx/patches/18-ple-nvfp4-v030.py",
            "patches/qwen/qsa_indexer.py",
            "patches/qwen/qwen_input_compat.py",
            "patches/qwen/chat_template.jinja",
            "vllm_looped_qwen38/pyproject.toml",
            "vllm_looped_qwen38/README.md",
            "vllm_looped_qwen38/vllm_looped_qwen38/__init__.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/form_a_u1_quant.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/layers.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/loop_guards.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/sm121_tp2_opt.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/worker_ext.py",
            "vllm_looped_qwen38/vllm_looped_qwen38/configs/E=512,N=320,device_name=NVIDIA_GB10,dtype=fp8_w8a8,block_shape=[64,64].json",
            "scripts/check_cluster_prereqs.sh",
            "scripts/prepare_weights.sh",
            "scripts/build_image.sh",
            "scripts/launch_cluster.py",
            "scripts/verify_release_hygiene.py",
            "benchmarks/run_benchmark.py",
            "benchmarks/results/v010_eager_baseline.json",
            "benchmarks/results/v020_optimized_ab.json",
            "benchmarks/results/v020_65gb_kv_verify.json",
            "docs/ARCHITECTURE_AND_PATCHES.md",
            "docs/TROUBLESHOOTING.md",
        ]
        for rel in required:
            self.assertTrue((REPO_ROOT / rel).is_file(), f"Missing required file: {rel}")

    def test_dockerfile_uses_public_base_image_and_idempotent_patcher(self) -> None:
        df = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("ARG BASE_IMAGE=vllm/vllm-openai:v0.30.0", df)
        self.assertIn("FROM ${BASE_IMAGE}", df)
        self.assertIn("ced6857afa0ea7b2e3f0846a62e1394e90f15607", df)
        self.assertIn("python3 /opt/qwen-looped/patches/apply_gb10_qwen38_patches.py", df)
        self.assertNotIn("FROM local/", df)
        lic = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Copyright 2026 Contributors to Looped-Qwen3.8-Flash-Next-2x-DGX-Spark", lic)

    def test_benchmark_runner_dotenv_and_spec_delta(self) -> None:
        bench = load_module("run_benchmark", "benchmarks/run_benchmark.py")
        sd = bench.spec_delta(
            {"vllm:spec_decode_num_accepted_tokens_total": 100.0, "vllm:spec_decode_num_draft_tokens_total": 150.0, "vllm:spec_decode_num_drafts_total": 50.0},
            {"vllm:spec_decode_num_accepted_tokens_total": 312.16, "vllm:spec_decode_num_draft_tokens_total": 450.0, "vllm:spec_decode_num_drafts_total": 150.0},
        )
        self.assertAlmostEqual(sd["mtp_accept_pct"], 70.72, places=2)
        self.assertAlmostEqual(sd["mtp_tokens_per_step"], 3.12, places=2)

    def test_qwen_input_compat_middleware_normalization(self) -> None:
        compat = load_module("qwen_input_compat", "patches/qwen/qwen_input_compat.py")
        b_high, ch_high = compat.normalize({"reasoning_effort": "high"})
        self.assertTrue(ch_high)
        self.assertEqual(b_high["reasoning_effort"], "xhigh")
        self.assertEqual(b_high["chat_template_kwargs"]["reasoning_effort"], "xhigh")

        b_none, ch_none = compat.normalize({"reasoning_effort": "none"})
        self.assertTrue(ch_none)
        self.assertNotIn("reasoning_effort", b_none)
        self.assertFalse(b_none["chat_template_kwargs"]["enable_thinking"])

    def test_launch_cluster_dotenv_gb10_allocator_and_caches(self) -> None:
        launcher = load_module("launch_cluster", "scripts/launch_cluster.py")
        with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False) as tf:
            tf.write(
                "NODE0_IP=192.168.100.1 # head node\n"
                "NODE1_IP=192.168.100.2\n"
                "NODE1_SSH=dgx@192.168.100.2\n"
                "FABRIC_IFNAME=enp1s0f1np1 # port 1\n"
                "RDMA_HCAS=rocep1s0f1,roceP2p1s0f1\n"
                "NODE1_FABRIC_IFNAME=\n"
                "MODEL_DIR=/srv/models/qwen38\n"
                "NODE1_MODEL_DIR=\n"
                "ADAPTER_DIR=/srv/models/looped\n"
                "NODE1_ADAPTER_DIR=\n"
                "PORT=8888 # api port\n"
            )
            env_path = tf.name
        try:
            args = launcher.parse_args(["print-cmd", "--env-file", env_path])
            self.assertEqual(args.node0_ip, "192.168.100.1")
            self.assertEqual(args.node1_ip, "192.168.100.2")
            self.assertEqual(args.fabric_ifname, "enp1s0f1np1")
            self.assertEqual(args.node1_fabric_ifname, "enp1s0f1np1")
            self.assertEqual(args.node1_model_dir, "/srv/models/qwen38")
            self.assertEqual(args.node1_adapter_dir, "/srv/models/looped")
            self.assertEqual(args.kv_cache_memory, 6500000000)
            self.assertEqual(args.wait_timeout, 1800)
            self.assertTrue(args.prefold_bf16)

            cmd0 = launcher.build_docker_cmd(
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
            cmd1 = launcher.build_docker_cmd(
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
            joined0 = " ".join(cmd0)
            # CRITICAL GB10 Unified-Memory invariant: expandable_segments:True MUST stay enabled
            self.assertIn("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", joined0)
            self.assertIn("NCCL_PROTO=LL,Simple", joined0)
            self.assertIn("NCCL_IB_MERGE_NICS=0", joined0)
            self.assertIn("VLLM_LOOPED_PREFOLD_BF16=1", joined0)
            self.assertIn("FLASHINFER_WORKSPACE_BASE=/root/.cache/vllm/flashinfer", joined0)
            self.assertIn("FULL_AND_PIECEWISE", joined0)
            self.assertNotIn("--headless", cmd0)
            self.assertIn("--headless", cmd1)
        finally:
            Path(env_path).unlink(missing_ok=True)

    def test_prereq_script_mem_awk_and_weight_count(self) -> None:
        script_txt = (REPO_ROOT / "scripts/check_cluster_prereqs.sh").read_text(encoding="utf-8")
        self.assertIn(r'printf \"%.1f %.1f\n\"', script_txt)
        self.assertIn("nvidia\\.com/gpu", script_txt)
        self.assertIn("model-*-of-00131.safetensors", script_txt)
        self.assertIn("ckpt_final.safetensors", script_txt)

    def test_benchmark_reports_show_v020_speedup_and_100_capability(self) -> None:
        r0 = json.loads((REPO_ROOT / "benchmarks/results/v010_eager_baseline.json").read_text(encoding="utf-8"))
        r1 = json.loads((REPO_ROOT / "benchmarks/results/v020_optimized_ab.json").read_text(encoding="utf-8"))
        self.assertEqual(r0["capability"]["total_score_100"], 100.0)
        self.assertEqual(r1["capability"]["total_score_100"], 100.0)
        self.assertGreater(r1["speed"]["code_c1"]["median_decode_tps"], 41.0)
        self.assertGreater(r1["speed"]["cn_ops_c1"]["median_decode_tps"], 42.5)
        self.assertGreater(r1["speed"]["long_32k_warm"]["decode_tps"], 45.0)
        self.assertGreater(r1["speed"]["concurrency_c4"]["aggregate_tps"], 87.0)
        r2 = json.loads((REPO_ROOT / "benchmarks/results/v020_65gb_kv_verify.json").read_text(encoding="utf-8"))
        self.assertTrue(r2["quality_gate"]["all_passed"])
        self.assertEqual(r2["quality_gate"]["passed"], 4)
        self.assertGreater(r2["concurrency_scaling_greedy"][-1]["aggregate_tok_s"], 120.0)


if __name__ == "__main__":
    unittest.main()
