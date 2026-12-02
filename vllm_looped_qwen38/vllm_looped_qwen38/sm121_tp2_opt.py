"""GB10 (SM121) Dual-Spark TP=2 CuTeDSL SkinnyGemm low-latency decode plans for Qwen4Exp."""
from __future__ import annotations

import os


def install_sm121_low_latency_gemm_patch() -> bool:
    """Register GB10 (SM 12.x) + TP=2 shapes in `vllm.models.qwen4_exp.nvidia.low_latency_gemm`.

    Safe to call from `register()` before CUDA initialization: inspects device
    capability lazily when `_gemm_plans()` is first called by worker processes.
    """
    if os.environ.get("VLLM_LOOPED_SM121_SKINNY_GEMM", "1") == "0":
        return False
    try:
        from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import SkinnyGemmConfig
        from vllm.models.qwen4_exp.nvidia import low_latency_gemm as llg
        from vllm.platforms import current_platform
    except Exception:
        return False

    if getattr(llg, "_looped_sm121_tp2_patched", False):
        return True

    sm121_plans: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = dict(
        getattr(llg, "QWEN4_EXP_GEMM_PLANS", {})
    )
    sm121_plans.update(
        {
            # GDN fused QKVZ projection, TP=2 (8192, 2560): 193us -> 113.9us at M=4
            (8192, 2560): {
                1: SkinnyGemmConfig(1, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                2: SkinnyGemmConfig(2, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                3: SkinnyGemmConfig(3, 64, 4, k_unroll=4, vector_width=8, static_k=2560),
                4: SkinnyGemmConfig(4, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                6: SkinnyGemmConfig(6, 64, 4, k_unroll=4, vector_width=8, static_k=2560),
                8: SkinnyGemmConfig(8, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                12: SkinnyGemmConfig(12, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                16: SkinnyGemmConfig(16, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
            },
            # GDN and QSA output projections, TP=2 (2560, 3072): 24.6us -> 12.2us at M=4
            (2560, 3072): {
                1: SkinnyGemmConfig(1, 128, 4, k_unroll=2, vector_width=8, static_k=3072),
                2: SkinnyGemmConfig(2, 128, 2, k_unroll=1, vector_width=8, static_k=3072),
                3: SkinnyGemmConfig(3, 128, 4, k_unroll=2, vector_width=8, static_k=3072),
                4: SkinnyGemmConfig(4, 128, 2, k_unroll=1, vector_width=8, static_k=3072),
                6: SkinnyGemmConfig(6, 128, 2, k_unroll=1, vector_width=8, static_k=3072),
                8: SkinnyGemmConfig(8, 64, 4, k_unroll=4, vector_width=8, static_k=3072),
                12: SkinnyGemmConfig(12, 64, 4, k_unroll=4, vector_width=8, static_k=3072),
            },
            # QSA fused QKV/gate projection, TP=2 (6656, 2560): 124.6us -> 74.0us at M=4
            (6656, 2560): {
                1: SkinnyGemmConfig(1, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                2: SkinnyGemmConfig(2, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                3: SkinnyGemmConfig(3, 64, 4, k_unroll=4, vector_width=8, static_k=2560),
                4: SkinnyGemmConfig(4, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                6: SkinnyGemmConfig(6, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                8: SkinnyGemmConfig(8, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                12: SkinnyGemmConfig(12, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                16: SkinnyGemmConfig(16, 64, 4, k_unroll=4, vector_width=8, static_k=2560),
            },
            # GDN fused B/A projection, TP=2 (48, 2560): M>=2 faster than cuBLAS
            (48, 2560): {
                2: SkinnyGemmConfig(2, 64, 4, k_unroll=2, vector_width=8),
                3: SkinnyGemmConfig(3, 64, 4, k_unroll=2, vector_width=8),
                4: SkinnyGemmConfig(4, 64, 4, k_unroll=2, vector_width=8),
                6: SkinnyGemmConfig(6, 64, 4, k_unroll=2, vector_width=8),
                8: SkinnyGemmConfig(8, 64, 4, k_unroll=2, vector_width=8),
                12: SkinnyGemmConfig(12, 64, 4, k_unroll=2, vector_width=8),
                16: SkinnyGemmConfig(16, 64, 4, k_unroll=2, vector_width=8),
            },
            # MoE router gate (when unfused), replicated (512, 2560): M>=2 faster than cuBLAS
            (512, 2560): {
                2: SkinnyGemmConfig(2, 64, 4, k_unroll=2, vector_width=8),
                3: SkinnyGemmConfig(3, 64, 4, k_unroll=2, vector_width=8),
                4: SkinnyGemmConfig(4, 64, 4, k_unroll=2, vector_width=8),
                6: SkinnyGemmConfig(6, 64, 4, k_unroll=2, vector_width=8),
                8: SkinnyGemmConfig(8, 64, 4, k_unroll=2, vector_width=8),
                12: SkinnyGemmConfig(12, 64, 4, k_unroll=2, vector_width=8),
                16: SkinnyGemmConfig(16, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
            },
            # QSA indexer Q/K projection (640, 2560) & Shared-expert gate_up_proj TP=2 (640, 2560)
            (640, 2560): {
                1: SkinnyGemmConfig(1, 64, 4, k_unroll=2, vector_width=8),
                2: SkinnyGemmConfig(2, 64, 4, k_unroll=2, vector_width=8),
                3: SkinnyGemmConfig(3, 64, 4, k_unroll=2, vector_width=8),
                4: SkinnyGemmConfig(4, 64, 4, k_unroll=2, vector_width=8),
                6: SkinnyGemmConfig(6, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                8: SkinnyGemmConfig(8, 64, 4, k_unroll=2, vector_width=8),
                12: SkinnyGemmConfig(12, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                16: SkinnyGemmConfig(16, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
            },
            # Replicated shared-expert gate_up_proj (1280, 2560)
            (1280, 2560): {
                1: SkinnyGemmConfig(1, 64, 4, k_unroll=2, vector_width=8),
                2: SkinnyGemmConfig(2, 64, 4, k_unroll=2, vector_width=8),
                3: SkinnyGemmConfig(3, 64, 4, k_unroll=2, vector_width=8),
                4: SkinnyGemmConfig(4, 64, 4, k_unroll=2, vector_width=8),
                6: SkinnyGemmConfig(6, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                8: SkinnyGemmConfig(8, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                12: SkinnyGemmConfig(12, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
            },
            # Replicated shared-expert down_proj (2560, 640)
            (2560, 640): {
                1: SkinnyGemmConfig(1, 32, 2, k_unroll=2, vector_width=4),
                2: SkinnyGemmConfig(2, 32, 2, k_unroll=2, vector_width=4),
                3: SkinnyGemmConfig(3, 32, 2, k_unroll=2, vector_width=4),
                6: SkinnyGemmConfig(6, 32, 2, k_unroll=2, vector_width=4),
                8: SkinnyGemmConfig(8, 32, 2, k_unroll=2, vector_width=4),
            },
            # HC merged down/injection projection (336, 10240): 21.9us -> 8.7us at M=4
            (336, 10240): {
                1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=8),
                2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=8),
                3: SkinnyGemmConfig(3, 256, 2, k_unroll=2, vector_width=8, static_k=10240),
                4: SkinnyGemmConfig(4, 128, 2, k_unroll=2, vector_width=8),
                6: SkinnyGemmConfig(6, 128, 2, k_unroll=2, vector_width=8),
                8: SkinnyGemmConfig(8, 128, 2, k_unroll=2, vector_width=8),
            },
            # Final HC down projection (320, 10240): 17.6us -> 8.7us at M=4
            (320, 10240): {
                1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=8),
                2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=8),
                3: SkinnyGemmConfig(3, 128, 2, k_unroll=2, vector_width=8),
                4: SkinnyGemmConfig(4, 128, 2, k_unroll=2, vector_width=8),
                6: SkinnyGemmConfig(6, 128, 2, k_unroll=2, vector_width=8),
                8: SkinnyGemmConfig(8, 128, 2, k_unroll=2, vector_width=8),
                12: SkinnyGemmConfig(12, 128, 4, k_unroll=2, vector_width=8, static_k=10240),
                16: SkinnyGemmConfig(16, 128, 4, k_unroll=2, vector_width=8, static_k=10240),
            },
            # ParallelLMHead, TP=2 (124160, 2560): 3.48ms -> 2.42ms (96% of GB10 DRAM BW!)
            (124160, 2560): {
                1: SkinnyGemmConfig(1, 64, 4, k_unroll=2, vector_width=8),
                2: SkinnyGemmConfig(2, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                3: SkinnyGemmConfig(3, 64, 4, k_unroll=2, vector_width=8),
                4: SkinnyGemmConfig(4, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                6: SkinnyGemmConfig(6, 64, 4, k_unroll=2, vector_width=8),
                8: SkinnyGemmConfig(8, 64, 4, k_unroll=2, vector_width=8, static_k=2560),
                12: SkinnyGemmConfig(12, 64, 4, k_unroll=2, vector_width=8),
                16: SkinnyGemmConfig(16, 64, 4, k_unroll=2, vector_width=8),
            },
        }
    )

    orig_gemm_plans = llg._gemm_plans

    def _patched_gemm_plans() -> dict[tuple[int, int], dict[int, SkinnyGemmConfig]]:
        try:
            cap = current_platform.get_device_capability()
            if cap is not None and int(cap[0]) == 12:
                return sm121_plans
        except Exception:
            pass
        return orig_gemm_plans()

    llg.QWEN4_EXP_SM121_TP2_GEMM_PLANS = sm121_plans
    llg._gemm_plans = _patched_gemm_plans
    llg._looped_sm121_tp2_patched = True
    return True
