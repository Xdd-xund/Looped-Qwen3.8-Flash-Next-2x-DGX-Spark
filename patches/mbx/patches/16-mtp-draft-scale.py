#!/usr/bin/env python3
"""MBX: draft-logit scale for the MTP drafter (vLLM 0.29, models/qwen4_exp/nvidia/mtp.py) — MBX_MTP_DRAFT_SCALE.

The drafter's logits are multiplied by MBX_MTP_DRAFT_SCALE (default 1.0 = unchanged) before its draft tokens are sampled
and before the acceptance test. Exact by construction: the verifier still uses the TARGET model's own distribution, so the
text does not change — only the share of drafted tokens that survive (a sharper draft commits to its best guess instead
of hedging). Idea and measurement from azampatti/Qwen3.8-Flash-Next-Int4-FAST (tools/draft_scale.py): scale 2 = +2.5 pp
acceptance, ~+4 % tok/s at temperature 0.5 on their A5B checkpoint; here it is the same one-line change on our engine,
made a build-time patch instead of a mounted module. Scale 2 at a serving temperature of 0.6 behaves like a draft
temperature of 0.3. Only acts when the draft is sampled (temperature > 0); at greedy nothing changes.
0.29's LogitsProcessor already takes `scale` (logits *= self.scale). MBX_VLLM_ROOT overrides the vllm root (dry-runs).
`--check` = assert the anchor only.
"""
import os, pathlib, sys

CHECK = "--check" in sys.argv


def _root() -> pathlib.Path:
    r = os.environ.get("MBX_VLLM_ROOT")
    if r:
        return pathlib.Path(r)
    import vllm
    return pathlib.Path(vllm.__file__).parent


P = _root() / "models" / "qwen4_exp" / "nvidia" / "mtp.py"
OLD = "        self.logits_processor = LogitsProcessor(config.vocab_size)\n"
NEW = (
    "        # MBX draft scale: sharpen the drafter's logits (exact — the verifier keeps the target's distribution)\n"
    "        import os as _os\n"
    '        _mbx_draft_scale = float(_os.environ.get("MBX_MTP_DRAFT_SCALE", "1.0"))\n'
    "        if _mbx_draft_scale != 1.0:\n"
    '            print(f"MBX MTP: draft logits scale = {_mbx_draft_scale} (MBX_MTP_DRAFT_SCALE)", flush=True)\n'
    "        self.logits_processor = LogitsProcessor(config.vocab_size, scale=_mbx_draft_scale)\n"
)
s = P.read_text()
assert "MBX draft scale" not in s, f"{P}: already patched"
assert s.count(OLD) == 1, f"{P}: anchor found {s.count(OLD)} times, expected 1"
if not CHECK:
    P.write_text(s.replace(OLD, NEW))
print("mtp draft-scale patch:", "anchor OK" if CHECK else f"applied to {P} (MBX_MTP_DRAFT_SCALE, default 1.0)")
