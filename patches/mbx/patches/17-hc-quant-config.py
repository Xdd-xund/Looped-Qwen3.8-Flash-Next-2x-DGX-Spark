#!/usr/bin/env python3
"""MBX: let the Qwen4Exp hyper-connection mixers be quantized (vLLM 0.29, models/qwen4_exp/nvidia). Patch 11's twin.

Stock 0.29 builds every `GatedResidual` (the per-layer attn/mlp hyper-connections, the model's final mixer, the MTP drafter's
mixer) with `quant_config=None` hard-coded on its linears, so ModelOpt's `quantized_layers[...input_mix_weight_up]` can never
apply: a checkpoint whose mixers are packed NVFP4 (builds/qwen38-flash-next/quantize-hc-tier.py) dies at load with a shape
mismatch, exactly like the head did before patch 11. This threads a `quant_config` argument through `GatedResidual.__init__`
and hands it to `input_mix_weight_up` (the ReplicatedLinear [10240, 320] — 109 launches and 0.6 GiB of bf16 per rank per decode
step, all replicated on both boxes). The merged down+block_inject linear and the `use_combine=False` down keep `quant_config=None`
for now (a fused shard set needs one shared global scale; second step, if the up-probe passes quality).

Behaviour is unchanged for checkpoints that do not quantize the mixers: ModelOpt returns UnquantizedLinearMethod for an `ignore`d
or unlisted module (hibrid48 lists every mixer in `ignore`). Anchor-asserted; `--check` = anchors only.

Why: bench/gemm_skinny.py (2026-09-15) — every bf16 GEMM of the step already runs at DRAM bandwidth, so only bytes can move the
step; the mixers are the largest bf16 item (1.2 GiB/rank/step, up = half of it). NVFP4 W4A16 on the up matrices = −0.45 GiB/step
≈ −2 ms of a 45 ms step if quality holds (the fidelity probe + gauntlet decide; HIBRID4's 2026-08-30 fail quantized these
together with QSA and never isolated them).
"""
import pathlib, sys
import vllm

CHECK = "--check" in sys.argv
ROOT = pathlib.Path(vllm.__file__).parent / "models" / "qwen4_exp" / "nvidia"
TAG = "MBX hc quant"
FILES = {
    ROOT / "hyperconnection.py": [
        (
            '    def __init__(\n'
            '        self,\n'
            '        config: HyperConnectionConfig,\n'
            '        use_combine: bool = True,\n'
            '        prefix: str = "",\n'
            '    ) -> None:\n',
            '    def __init__(\n'
            '        self,\n'
            '        config: HyperConnectionConfig,\n'
            '        use_combine: bool = True,\n'
            '        prefix: str = "",\n'
            '        quant_config=None,  # MBX hc quant: ModelOpt picks per module (quantized_layers / ignore); None = bf16 as before\n'
            '    ) -> None:\n',
        ),
        (
            '        self.input_mix_weight_up = ReplicatedLinear(\n'
            '            self.lora_rank,\n'
            '            self.hyper_hidden_size,\n'
            '            bias=False,\n'
            '            params_dtype=config.params_dtype,\n'
            '            quant_config=None,\n'
            '            prefix=maybe_prefix(prefix, "input_mix_weight_up"),\n',
            '        self.input_mix_weight_up = ReplicatedLinear(\n'
            '            self.lora_rank,\n'
            '            self.hyper_hidden_size,\n'
            '            bias=False,\n'
            '            params_dtype=config.params_dtype,\n'
            '            quant_config=quant_config,  # MBX hc quant\n'
            '            prefix=maybe_prefix(prefix, "input_mix_weight_up"),\n',
        ),
    ],
    ROOT / "model.py": [
        (
            '        self.attn_hyper_connection = GatedResidual(\n'
            '            hc_config,\n'
            '            prefix=maybe_prefix(prefix, "attn_hyper_connection"),\n'
            '        )\n'
            '        self.mlp_hyper_connection = GatedResidual(\n'
            '            hc_config,\n'
            '            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),\n'
            '        )\n',
            '        self.attn_hyper_connection = GatedResidual(\n'
            '            hc_config,\n'
            '            prefix=maybe_prefix(prefix, "attn_hyper_connection"),\n'
            '            quant_config=quant_config,  # MBX hc quant\n'
            '        )\n'
            '        self.mlp_hyper_connection = GatedResidual(\n'
            '            hc_config,\n'
            '            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),\n'
            '            quant_config=quant_config,  # MBX hc quant\n'
            '        )\n',
        ),
        (
            '            self.hyper_connection_mixer = GatedResidual(\n'
            '                hc_config,\n'
            '                use_combine=False,\n'
            '                prefix=maybe_prefix(prefix, "hyper_connection_mixer"),\n'
            '            )\n',
            '            self.hyper_connection_mixer = GatedResidual(\n'
            '                hc_config,\n'
            '                use_combine=False,\n'
            '                prefix=maybe_prefix(prefix, "hyper_connection_mixer"),\n'
            '                quant_config=vllm_config.quant_config,  # MBX hc quant\n'
            '            )\n',
        ),
    ],
    ROOT / "mtp.py": [
        (
            '        self.hyper_connection_mixer = GatedResidual(\n'
            '            hc_config,\n'
            '            use_combine=False,\n'
            '            prefix=maybe_prefix(prefix, "hyper_connection_mixer"),\n'
            '        )\n',
            '        self.hyper_connection_mixer = GatedResidual(\n'
            '            hc_config,\n'
            '            use_combine=False,\n'
            '            prefix=maybe_prefix(prefix, "hyper_connection_mixer"),\n'
            '            quant_config=draft_vllm_config.quant_config,  # MBX hc quant\n'
            '        )\n',
        ),
    ],
}
SCOPE = {ROOT / "model.py": ("quant_config = vllm_config.quant_config", "vllm_config"),
         ROOT / "mtp.py": ("draft_vllm_config = ",), ROOT / "hyperconnection.py": ("ReplicatedLinear",)}
for path, pairs in FILES.items():
    s = path.read_text()
    assert TAG not in s, f"{path}: already patched"
    for old, _new in pairs:
        assert s.count(old) == 1, f"{path}: anchor not found exactly once ({s.count(old)}):\n{old}"
    for needle in SCOPE[path]:
        assert needle in s, f"{path}: expected {needle!r} in scope — upstream changed"
    if not CHECK:
        for old, new in pairs:
            s = s.replace(old, new)
        path.write_text(s)
print("hc quant_config:", "anchors OK" if CHECK else f"applied to {', '.join(p.name for p in FILES)} (input_mix_weight_up quantizable)")
