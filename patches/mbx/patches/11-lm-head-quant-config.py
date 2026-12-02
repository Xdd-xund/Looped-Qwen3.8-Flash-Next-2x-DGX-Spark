#!/usr/bin/env python3
"""MBX: let the Qwen4Exp output heads be quantized (vLLM 0.29, models/qwen4_exp/nvidia).

Stock 0.29 builds both `ParallelLMHead`s (the target's in model.py, the MTP drafter's in mtp.py) WITHOUT `quant_config`,
so ModelOpt's `quantized_layers["lm_head"]` can never apply: a checkpoint whose head is packed NVFP4 (quantize-lm-head.py)
dies at load with "size of tensor a (2560) must match ... (1280)". This adds `quant_config=vllm_config.quant_config` to both
constructors — the same argument every other quantizable layer of the model already receives. Behaviour is unchanged for
checkpoints that do not quantize the head: ModelOpt returns UnquantizedLinearMethod for an `ignore`d or unlisted lm_head
(hibrid47 lists it in `ignore`). Anchor-asserted; `--check` = anchors only.

Why the head matters: the 2026-09-12 per-step profile (bench/profile_step.py, 2× Spark TP=2, K=4) = 27 % of every decode
step is the bf16 lm_head (one verify GEMM + four drafter GEMVs over the 636 MB per-rank vocab slice).
"""
import pathlib, sys
import vllm

CHECK = "--check" in sys.argv
ROOT = pathlib.Path(vllm.__file__).parent / "models" / "qwen4_exp" / "nvidia"
FILES = {
    ROOT / "model.py": (
        '        self.lm_head = ParallelLMHead(\n'
        '            config.vocab_size,\n'
        '            config.hidden_size,\n'
        '            prefix=maybe_prefix(prefix, "lm_head"),\n'
        '        )\n',
        '        self.lm_head = ParallelLMHead(\n'
        '            config.vocab_size,\n'
        '            config.hidden_size,\n'
        '            quant_config=vllm_config.quant_config,  # MBX lm_head quant\n'
        '            prefix=maybe_prefix(prefix, "lm_head"),\n'
        '        )\n',
    ),
    ROOT / "mtp.py": (
        '                self.lm_head = ParallelLMHead(\n'
        '                    config.vocab_size,\n'
        '                    config.hidden_size,\n'
        '                    prefix=maybe_prefix(prefix, "lm_head"),\n'
        '                )\n',
        '                self.lm_head = ParallelLMHead(\n'
        '                    config.vocab_size,\n'
        '                    config.hidden_size,\n'
        '                    quant_config=vllm_config.quant_config,  # MBX lm_head quant\n'
        '                    prefix=maybe_prefix(prefix, "lm_head"),\n'
        '                )\n',
    ),
}
for path, (old, new) in FILES.items():
    s = path.read_text()
    assert "MBX lm_head quant" not in s, f"{path}: already patched"
    assert s.count(old) == 1, f"{path}: anchor not found exactly once ({s.count(old)})"
    assert "vllm_config" in s, f"{path}: no vllm_config in scope?"
    if not CHECK:
        path.write_text(s.replace(old, new))
print("lm_head quant_config:", "anchors OK" if CHECK else f"applied to {', '.join(p.name for p in FILES)}")
