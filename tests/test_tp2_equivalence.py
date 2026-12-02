#!/usr/bin/env python3
"""
Mathematical Equivalence Suite (`TP=1` vs `TP=2`, Load-Time BF16 LoRA Pre-Folding,
and `BatchedCrossPassMixerBank`) against the real `ckpt_final.safetensors` adapter.

Usage inside container:
  python3 tests/test_tp2_equivalence.py /models/adapter/ckpt_final.safetensors

Or via `unittest` (automatically skips if `torch`/`vllm` or `LOOPED_CKPT_PATH` is absent):
  LOOPED_CKPT_PATH=/path/to/ckpt_final.safetensors python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_ROOT = REPO_ROOT / "vllm_looped_qwen38"
if PLUGIN_ROOT.is_dir():
    sys.path.insert(0, str(PLUGIN_ROOT))
elif Path("/opt/vllm_looped_qwen38").is_dir():
    sys.path.insert(0, "/opt/vllm_looped_qwen38")


def run_equivalence_checks(ckpt_path: str) -> None:
    import safetensors.torch as st_torch
    import torch
    from torch import nn
    import vllm.distributed as vdist

    from vllm_looped_qwen38.layers import (
        BatchedCrossPassMixerBank,
        HCPreFoldedCrossPassMixer,
        HCPreFoldedWorkspaceEntry,
        SlicedLoRALinear,
        unit_grouped_rms_norm_fp32,
    )
    from vllm_looped_qwen38.modeling_looped_qwen4_exp import (
        _attach_qwen4_layer_loras,
        _share_qwen4_layer_base_modules,
    )

    class FakeConfig:
        hidden_size = 2560
        linear_num_key_heads = 16
        linear_key_head_dim = 128
        linear_num_value_heads = 48
        linear_value_head_dim = 128
        num_attention_heads = 24
        num_key_value_heads = 2
        head_dim = 256
        num_experts = 512
        shared_expert_intermediate_size = 640

    class MockColumnParallel(nn.Module):
        def __init__(self, weight_full: torch.Tensor, output_sizes: list[int], tp_size: int, tp_rank: int):
            super().__init__()
            self.tp_size = tp_size
            self.tp_rank = tp_rank
            self.input_size = weight_full.shape[1]
            self.output_sizes = output_sizes
            parts = []
            off = 0
            for sz in output_sizes:
                local = sz // tp_size
                parts.append(weight_full[off + tp_rank * local : off + (tp_rank + 1) * local])
                off += sz
            self.weight = nn.Parameter(torch.cat(parts, dim=0).contiguous())
            self.output_size_per_partition = self.weight.shape[0]
            self.num_kv_head_replicas = 1

        def forward(self, x):
            return x @ self.weight.t(), None

    class MockRowParallel(nn.Module):
        def __init__(self, weight_full: torch.Tensor, tp_size: int, tp_rank: int, reduce_results: bool):
            super().__init__()
            self.tp_size = tp_size
            self.tp_rank = tp_rank
            self.input_is_parallel = True
            self.reduce_results = reduce_results
            self.skip_bias_add = False
            self.return_bias = True
            self.bias = None
            in_local = weight_full.shape[1] // tp_size
            self.input_size = weight_full.shape[1]
            self.input_size_per_partition = in_local
            self.output_size = weight_full.shape[0]
            self.weight = nn.Parameter(
                weight_full[:, tp_rank * in_local : (tp_rank + 1) * in_local].contiguous()
            )

            class _QM:
                def apply(self_, layer, x_local, bias):
                    return x_local @ layer.weight.t()

            self.quant_method = _QM()

        def forward(self, x):
            return self.quant_method.apply(self, x, None), None

    class MockReplicated(nn.Module):
        def __init__(self, weight_full: torch.Tensor):
            super().__init__()
            self.tp_size = 1
            self.tp_rank = 0
            self.input_size = weight_full.shape[1]
            self.output_size = weight_full.shape[0]
            self.weight = nn.Parameter(weight_full.clone())

        def forward(self, x):
            return x @ self.weight.t(), None

    def build_mock_layer(layer_type: str, weights: dict[str, torch.Tensor], tp_size: int, tp_rank: int):
        layer = nn.Module()
        layer.layer_type = layer_type
        if layer_type == "linear_attention":
            la = nn.Module()
            la.gqa_interleaved_layout = False
            la.in_proj_qkvz = MockColumnParallel(weights["qkvz"], [2048, 2048, 6144, 6144], tp_size, tp_rank)
            la.in_proj_ba = MockColumnParallel(weights["ba"], [48, 48], tp_size, tp_rank)
            la.out_proj = MockRowParallel(weights["out"], tp_size, tp_rank, reduce_results=True)
            layer.linear_attn = la
        else:
            sa = nn.Module()
            sa.qkv_proj = MockColumnParallel(weights["qkv"], [12288, 512, 512], tp_size, tp_rank)
            sa.o_proj = MockRowParallel(weights["o"], tp_size, tp_rank, reduce_results=True)
            layer.self_attn = sa
        mlp = nn.Module()
        mlp.gate = MockReplicated(weights["gate"])
        se = nn.Module()
        se.gate_up_proj = MockColumnParallel(weights["se_gu"], [640, 640], tp_size, tp_rank)
        se.down_proj = MockRowParallel(weights["se_down"], tp_size, tp_rank, reduce_results=False)
        mlp.shared_expert = se
        layer.mlp = mlp
        return layer

    tensors = st_torch.load_file(ckpt_path, device="cpu")
    cfg = FakeConfig()
    torch.manual_seed(42)
    dtype = torch.float32

    orig_all_reduce = vdist.tensor_model_parallel_all_reduce
    all_reduce_captures: list[torch.Tensor] = []

    def fake_all_reduce(t):
        all_reduce_captures.append(t.clone())
        return t

    vdist.tensor_model_parallel_all_reduce = fake_all_reduce
    try:
        gdn_w = {
            "qkvz": torch.randn(16384, 2560, dtype=dtype) * 0.02,
            "ba": torch.randn(96, 2560, dtype=dtype) * 0.02,
            "out": torch.randn(2560, 6144, dtype=dtype) * 0.02,
            "gate": torch.randn(512, 2560, dtype=dtype) * 0.02,
            "se_gu": torch.randn(1280, 2560, dtype=dtype) * 0.02,
            "se_down": torch.randn(2560, 640, dtype=dtype) * 0.02,
        }
        l_tp1 = build_mock_layer("linear_attention", gdn_w, 1, 0)
        l_r0 = build_mock_layer("linear_attention", gdn_w, 2, 0)
        l_r1 = build_mock_layer("linear_attention", gdn_w, 2, 1)

        for lyr in (l_tp1, l_r0, l_r1):
            n = _attach_qwen4_layer_loras(
                lyr,
                tensors,
                key_prefix="core_steps.0.layer",
                lora_alpha=32.0,
                p_idx=0,
                rem_idx=0,
                per_pass=True,
                fp32_eval=True,
                dtype=dtype,
                device=torch.device("cpu"),
                config=cfg,
            )
            assert n == 9, f"Expected 9 LoRAs on GDN layer, got {n}"

        x = torch.randn(4, 2560, dtype=dtype)
        y1, _ = l_tp1.linear_attn.in_proj_qkvz(x)
        y_r0, _ = l_r0.linear_attn.in_proj_qkvz(x)
        y_r1, _ = l_r1.linear_attn.in_proj_qkvz(x)
        q0, k0, v0, z0 = y_r0.split([1024, 1024, 3072, 3072], dim=-1)
        q1, k1, v1, z1 = y_r1.split([1024, 1024, 3072, 3072], dim=-1)
        diff = (y1 - torch.cat([q0, q1, k0, k1, v0, v1, z0, z1], dim=-1)).abs().max().item()
        print(f"GDN in_proj_qkvz max_abs_diff: {diff:.2e}")
        assert diff < 5e-5

        ba1, _ = l_tp1.linear_attn.in_proj_ba(x)
        ba_r0, _ = l_r0.linear_attn.in_proj_ba(x)
        ba_r1, _ = l_r1.linear_attn.in_proj_ba(x)
        b0, a0 = ba_r0.split([24, 24], dim=-1)
        b1, a1 = ba_r1.split([24, 24], dim=-1)
        diff_ba = (ba1 - torch.cat([b0, b1, a0, a1], dim=-1)).abs().max().item()
        print(f"GDN in_proj_ba   max_abs_diff: {diff_ba:.2e}")
        assert diff_ba < 5e-5

        xv = torch.randn(4, 6144, dtype=dtype)
        o1, _ = l_tp1.linear_attn.out_proj(xv)
        all_reduce_captures.clear()
        l_r0.linear_attn.out_proj(xv[:, :3072])
        l_r1.linear_attn.out_proj(xv[:, 3072:])
        assert len(all_reduce_captures) == 2
        diff = (o1 - (all_reduce_captures[0] + all_reduce_captures[1])).abs().max().item()
        print(f"GDN out_proj     max_abs_diff: {diff:.2e}")
        assert diff < 5e-5

        g1, _ = l_tp1.mlp.gate(x)
        g0, _ = l_r0.mlp.gate(x)
        assert (g1 - g0).abs().max().item() < 1e-6

        gu1, _ = l_tp1.mlp.shared_expert.gate_up_proj(x)
        gu_r0, _ = l_r0.mlp.shared_expert.gate_up_proj(x)
        gu_r1, _ = l_r1.mlp.shared_expert.gate_up_proj(x)
        gt0, up0 = gu_r0.split([320, 320], dim=-1)
        gt1, up1 = gu_r1.split([320, 320], dim=-1)
        diff_gu = (gu1 - torch.cat([gt0, gt1, up0, up1], dim=-1)).abs().max().item()
        print(f"SE gate_up_proj  max_abs_diff: {diff_gu:.2e}")
        assert diff_gu < 5e-5

        xse = torch.randn(4, 640, dtype=dtype)
        d1, _ = l_tp1.mlp.shared_expert.down_proj(xse)
        all_reduce_captures.clear()
        d_r0, _ = l_r0.mlp.shared_expert.down_proj(xse[:, :320])
        d_r1, _ = l_r1.mlp.shared_expert.down_proj(xse[:, 320:])
        assert len(all_reduce_captures) == 0, "down_proj (reduce_results=False) must NOT call all_reduce!"
        diff_dn = (d1 - (d_r0 + d_r1)).abs().max().item()
        print(f"SE down_proj     max_abs_diff: {diff_dn:.2e}")
        assert diff_dn < 5e-5

        qsa_w = {
            "qkv": torch.randn(13312, 2560, dtype=dtype) * 0.02,
            "o": torch.randn(2560, 6144, dtype=dtype) * 0.02,
            "gate": torch.randn(512, 2560, dtype=dtype) * 0.02,
            "se_gu": torch.randn(1280, 2560, dtype=dtype) * 0.02,
            "se_down": torch.randn(2560, 640, dtype=dtype) * 0.02,
        }
        q_tp1 = build_mock_layer("full_attention", qsa_w, 1, 0)
        q_r0 = build_mock_layer("full_attention", qsa_w, 2, 0)
        q_r1 = build_mock_layer("full_attention", qsa_w, 2, 1)
        for lyr in (q_tp1, q_r0, q_r1):
            n = _attach_qwen4_layer_loras(
                lyr,
                tensors,
                key_prefix="core_steps.3.layer",
                lora_alpha=32.0,
                p_idx=0,
                rem_idx=0,
                per_pass=True,
                fp32_eval=True,
                dtype=dtype,
                device=torch.device("cpu"),
                config=cfg,
            )
            assert n == 8, f"Expected 8 LoRAs on QSA layer, got {n}"

        qv1, _ = q_tp1.self_attn.qkv_proj(x)
        qv_r0, _ = q_r0.self_attn.qkv_proj(x)
        qv_r1, _ = q_r1.self_attn.qkv_proj(x)
        q0, k0, v0 = qv_r0.split([6144, 256, 256], dim=-1)
        q1, k1, v1 = qv_r1.split([6144, 256, 256], dim=-1)
        diff = (qv1 - torch.cat([q0, q1, k0, k1, v0, v1], dim=-1)).abs().max().item()
        print(f"QSA qkv_proj     max_abs_diff: {diff:.2e}")
        assert diff < 5e-5

        xo = torch.randn(4, 6144, dtype=dtype)
        oo1, _ = q_tp1.self_attn.o_proj(xo)
        all_reduce_captures.clear()
        q_r0.self_attn.o_proj(xo[:, :3072])
        q_r1.self_attn.o_proj(xo[:, 3072:])
        assert len(all_reduce_captures) == 2
        diff_qo = (oo1 - (all_reduce_captures[0] + all_reduce_captures[1])).abs().max().item()
        print(f"QSA o_proj       max_abs_diff: {diff_qo:.2e}")
        assert diff_qo < 5e-5

        # Test Pre-Folded BF16/FP32 LoRA (Pass-1 clone_on_prefold=True & Pass-0 untouched!)
        p0_r0 = build_mock_layer("linear_attention", gdn_w, 2, 0)
        p0_r1 = build_mock_layer("linear_attention", gdn_w, 2, 1)
        p1_r0, p1_r1 = nn.Module(), nn.Module()
        for dst, src in ((p1_r0, p0_r0), (p1_r1, p0_r1)):
            dst.layer_type = "linear_attention"
            dst.linear_attn = nn.Module()
            dst.linear_attn.gqa_interleaved_layout = False
            for attr in ("in_proj_qkvz", "in_proj_ba", "out_proj"):
                setattr(dst.linear_attn, attr, getattr(src.linear_attn, attr))
            dst.mlp = nn.Module()
            dst.mlp.gate = src.mlp.gate
            dst.mlp.shared_expert = nn.Module()
            dst.mlp.shared_expert.gate_up_proj = src.mlp.shared_expert.gate_up_proj
            dst.mlp.shared_expert.down_proj = src.mlp.shared_expert.down_proj

        p0_qkvz_before = p0_r0.linear_attn.in_proj_qkvz.weight.detach().clone()
        p0_gate_before = p0_r0.mlp.gate.weight.detach().clone()

        for lyr in (p1_r0, p1_r1):
            n = _attach_qwen4_layer_loras(
                lyr,
                tensors,
                key_prefix="core_steps.0.layer",
                lora_alpha=32.0,
                p_idx=0,
                rem_idx=0,
                per_pass=True,
                fp32_eval=True,
                dtype=dtype,
                device=torch.device("cpu"),
                config=cfg,
                prefold_bf16=True,
                clone_on_prefold=True,
            )
            assert n == 9
            for sub in lyr.modules():
                assert not isinstance(sub, SlicedLoRALinear)

        assert torch.equal(p0_r0.linear_attn.in_proj_qkvz.weight, p0_qkvz_before)
        assert torch.equal(p0_r0.mlp.gate.weight, p0_gate_before)

        pf_r0, _ = p1_r0.linear_attn.in_proj_qkvz(x)
        pf_r1, _ = p1_r1.linear_attn.in_proj_qkvz(x)
        q0, k0, v0, z0 = pf_r0.split([1024, 1024, 3072, 3072], dim=-1)
        q1, k1, v1, z1 = pf_r1.split([1024, 1024, 3072, 3072], dim=-1)
        diff_pf = (y1 - torch.cat([q0, q1, k0, k1, v0, v1, z0, z1], dim=-1)).abs().max().item()
        print(f"PreFold in_proj_qkvz max_abs_diff: {diff_pf:.2e}")
        assert diff_pf < 5e-5

        pf_out_r0, _ = p1_r0.linear_attn.out_proj(xv[:, :3072])
        pf_out_r1, _ = p1_r1.linear_attn.out_proj(xv[:, 3072:])
        diff_pfo = (o1 - (pf_out_r0 + pf_out_r1)).abs().max().item()
        print(f"PreFold out_proj     max_abs_diff: {diff_pfo:.2e}")
        assert diff_pfo < 5e-5

        pf_dn_r0, _ = p1_r0.mlp.shared_expert.down_proj(xse[:, :320])
        pf_dn_r1, _ = p1_r1.mlp.shared_expert.down_proj(xse[:, 320:])
        assert (d1 - (pf_dn_r0 + pf_dn_r1)).abs().max().item() < 5e-5

        # Verify fallback shared-experts aliasing never mutates Pass-0's experts.gate
        src_fb = build_mock_layer("linear_attention", gdn_w, 2, 0)
        src_fb.attn_hyper_connection = nn.Module()
        src_fb.mlp_hyper_connection = nn.Module()
        src_fb.mlp.experts = nn.Module()
        src_fb.mlp.experts.gate = src_fb.mlp.gate
        dst_fb = build_mock_layer("linear_attention", gdn_w, 2, 0)
        dst_fb.mlp.experts = nn.Module()
        _share_qwen4_layer_base_modules(dst_fb, src_fb)
        assert getattr(dst_fb.mlp, "_experts_shared_with_pass0", False) is True
        _attach_qwen4_layer_loras(
            dst_fb,
            tensors,
            key_prefix="core_steps.0.layer",
            lora_alpha=32.0,
            p_idx=0,
            rem_idx=0,
            per_pass=True,
            fp32_eval=True,
            dtype=dtype,
            device=torch.device("cpu"),
            config=cfg,
            prefold_bf16=True,
            clone_on_prefold=True,
        )
        assert src_fb.mlp.experts.gate is src_fb.mlp.gate, "Pass-0 experts.gate was mutated!"

        mixers = [HCPreFoldedCrossPassMixer(2560, 4, 128, eps=1e-6) for _ in range(16)]
        for i, mx in enumerate(mixers):
            mx.commit_staged(mx.stage_from_ckpt(tensors, step_idx=i, p_idx=0, rem_idx=0, per_pass=True), dev=torch.device("cpu"))
        bank = BatchedCrossPassMixerBank(16, 10240, 128)
        bank.sync_from_mixers(mixers, dev=torch.device("cpu"))

        we = HCPreFoldedWorkspaceEntry(2560, 4, 128, eps=1e-6)
        we.commit_staged(we.stage_from_ckpt(tensors, p_idx=0, rem_idx=0, per_pass=True), dev=torch.device("cpu"))

        anchor_fp32 = torch.randn(4, 10240, dtype=torch.float32)
        m_prev_fp32 = torch.randn(4, 10240, dtype=torch.float32)
        m_unit, _ = unit_grouped_rms_norm_fp32(m_prev_fp32, 4, eps=1e-6)
        we_ref = we(anchor_fp32, m_prev_fp32)
        we_fast = we.forward_with_unit_prev(anchor_fp32, m_unit, use_bf16_gemm=False)
        assert (we_ref - we_fast).abs().max().item() < 1e-5

        g_deltas, kappas = bank.precompute_deltas(m_unit, out_dtype=torch.float32, use_bf16_gemm=False)
        x_step, x_fast = we_ref.clone(), we_fast.clone()
        for i in range(16):
            x_step = mixers[i](x_step, m_prev_fp32)
            x_fast = g_deltas[i] + x_fast * kappas[i]
        diff_mx = (x_step - x_fast).abs().max().item()
        print(f"BatchedMixerBank 16-step FP32 max_abs_diff: {diff_mx:.2e}")
        assert diff_mx < 2e-5

        anchor_bf16 = anchor_fp32.bfloat16()
        m_prev_bf16 = m_prev_fp32.bfloat16()
        m_unit_bf, _ = unit_grouped_rms_norm_fp32(m_prev_bf16, 4, eps=1e-6)
        we_ref_bf = we(anchor_bf16, m_prev_bf16)
        we_fast_bf = we.forward_with_unit_prev(anchor_bf16, m_unit_bf, use_bf16_gemm=True)
        cos_we = torch.nn.functional.cosine_similarity(we_ref_bf.float(), we_fast_bf.float(), dim=-1).min().item()
        g_d_bf, kap_bf = bank.precompute_deltas(m_unit_bf, out_dtype=torch.bfloat16, use_bf16_gemm=True)
        mx0_ref_bf = mixers[0](we_ref_bf, m_prev_bf16)
        mx0_fast_bf = torch.addcmul(g_d_bf[0], we_ref_bf, kap_bf[0])
        cos_mx0 = torch.nn.functional.cosine_similarity(mx0_ref_bf.float(), mx0_fast_bf.float(), dim=-1).min().item()
        print(f"BF16 TensorCore min cosine_sim: WorkspaceEntry={cos_we:.6f}, Mixer0={cos_mx0:.6f}")
        assert cos_we > 0.99999 and cos_mx0 > 0.99999
        print("ALL TP=1 vs TP=2, PRE-FOLD, AND BATCHED MIXER EQUIVALENCE CHECKS PASSED!")
    finally:
        vdist.tensor_model_parallel_all_reduce = orig_all_reduce


class TP2EquivalenceTest(unittest.TestCase):
    def test_tp2_equivalence_when_runtime_present(self) -> None:
        ckpt = os.environ.get("LOOPED_CKPT_PATH", "/models/adapter/ckpt_final.safetensors")
        try:
            import safetensors.torch  # noqa: F401
            import torch  # noqa: F401
            import vllm  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"vLLM/PyTorch runtime not installed on host ({exc}); run inside container.")
        if not Path(ckpt).is_file():
            self.skipTest(f"Adapter checkpoint not mounted at {ckpt}; set LOOPED_CKPT_PATH to run.")
        run_equivalence_checks(ckpt)


if __name__ == "__main__":
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_file():
        run_equivalence_checks(sys.argv[1])
    else:
        unittest.main()
