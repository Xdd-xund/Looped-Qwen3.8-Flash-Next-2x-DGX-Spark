#!/usr/bin/env python3
"""MBX: GPU-resident NVFP4 PLE table on vLLM 0.30 (qwen4_exp). The 0.30 rewrite of patch 01.

WHY A REWRITE AND NOT A RE-ANCHOR. 0.30 refactored the PLE table out of `nvidia/ple_layer.py` (1256 -> 436
lines) into `nvidia/ngram_embedding.py`, behind a proper quant-method plugin:

    Qwen4ExpPLEEmbeddingMethod.from_quant_config(quant_config, prefix, embedding_dtype)
      -> Qwen4ExpPLEFp8EmbeddingMethod | Qwen4ExpPLEUnquantizedEmbeddingMethod

There is no NVFP4 branch, so our checkpoint dies at MODEL CONSTRUCTION (boot 2026-09-22 17:59 / 18:11):

    File ".../qwen4_exp/nvidia/ngram_embedding.py", line 187, in from_quant_config
        raise NotImplementedError(
    NotImplementedError: Qwen4Exp PLE embedding does not support quantization config CompressedTensorsConfig

(hibrid48's quantization_config is quant_method "compressed-tensors" / format "mixed-precision" — NOT ModelOpt,
so it misses every earlier branch and lands on the final raise.)

WHAT THIS DOES. Three surgical changes to `nvidia/ngram_embedding.py`, in the grain of the new architecture —
this is a SUBCLASS + ONE DISPATCH BRANCH, not the 0.29 monkeypatch:
  1. `from_quant_config`: one branch, placed immediately BEFORE the final raise, selecting our method when the
     checkpoint declares a top-level `ple_quantization` block with format "nvfp4".
  2. `Qwen4ExpNGramEmbedding.load_weights`: route `ngram_embedding.nvfp4_shard_<k>.{packed,scales}` and
     `ngram_embedding.nvfp4_global` to our loader (upstream only knows `ngram_embedding.shard_<k>.weight`).
  3. append `_MbxPLENvfp4EmbeddingMethod(Qwen4ExpPLEEmbeddingMethod)`.

TABLE FORMAT (hibrid47/48, written by builds/qwen38-flash-next/): per-row NVFP4 — uint8 packed e2m1 PAIRS
[rows, dim//2], fp8_e4m3 per-16-block scales [rows, dim//16], one fp32 global. config.json carries
`ple_quantization: {format: nvfp4, block: 16, rows: 320001536, dim: 160, shards: 8, shard_rows: 40000192}`.

THE ONE DESIGN POINT. 0.30 splits the lookup in two: `embedding(layer, ids)` gathers rows in STORAGE dtype, and
`dequantize(layer, rows, out_dtype)` converts them later (ple_layer.py `_dequantize_embeddings`). That split
works for upstream's FP8 because its scale is ONE GLOBAL SCALAR. Ours are PER-ROW block scales, which would have
to be gathered with the same ids — impossible once `embedding()` has returned only the packed rows. So we do what
the 0.29 patch did and dequantize INSIDE `embedding()` (gathering packed and scales together), and make
`dequantize()` the identity cast. Same semantics as the shipping 0.29 lane, and it keeps the returned tensor a
plain bf16 row block, which is what every downstream consumer (and any ETP all-reduce) expects.

SCOPE. Device-resident table only (`Qwen4ExpPLEDeviceEmbedding`), which is what this lane serves with
MBX_PLE_REPLICATE=1. 0.30's new `Qwen4ExpPLEPinnedHostEmbedding` (the UVA offload from #54371 — upstream's
version of our demand-paged table) is NOT wired to NVFP4 here; that is the obvious follow-up and would need the
packed+scales gather pushed into `_lookup_ple_embedding_from_pinned_kernel`.

`--check` = assert anchors only (no write).
"""
import pathlib
import sys

import vllm

CHECK = "--check" in sys.argv
P = pathlib.Path(vllm.__file__).parent / "models/qwen4_exp/nvidia/ngram_embedding.py"
s = P.read_text()
assert "_MbxPLENvfp4EmbeddingMethod" not in s, "already patched"

edits = []

# 1. the dispatch branch — FIRST in from_quant_config. If the checkpoint declares an NVFP4 PLE table
#    (`ple_quantization.format == "nvfp4"` in config.json), the table is ours whatever the quant-config class.
#    (v1 of this patch put the branch just before the final raise; that only catches configs every upstream branch
#    refused. hibrid48 is a ModelOpt MIXED_PRECISION checkpoint, so upstream's ModelOpt branch claimed it first and
#    returned the UNQUANTIZED method — then our loader got the nvfp4 tensors: "Qwen4ExpPLEDeviceEmbedding has no
#    attribute nvfp4_global" (kit boot, 2026-09-24). Its uncensored twin is compressed-tensors, which is why every
#    test-lane boot on the twin worked.)
edits.append((
    "from_quant_config branch",
    """        \"\"\"Select the concrete PLE embedding format for a layer.\"\"\"
        if embedding_dtype == "float8_e4m3fn":""",
    """        \"\"\"Select the concrete PLE embedding format for a layer.\"\"\"
        if _mbx_ple_nvfp4_cfg():  # MBX NVFP4 PLE — before every upstream branch
            return _MbxPLENvfp4EmbeddingMethod()
        if embedding_dtype == "float8_e4m3fn":"""))

# 2. the loader branch — our tensors never match upstream's "ngram_embedding.shard_<k>.weight" shape, and
#    would otherwise fall through to regular_weights and blow up in AutoWeightsLoader as unexpected names.
edits.append((
    "load_weights branch",
    """                loaded.add("ngram_embedding.weight")
                continue
            regular_weights.append((name, loaded_weight))""",
    """                loaded.add("ngram_embedding.weight")
                continue
            if ".nvfp4_" in name:  # MBX NVFP4 PLE
                loaded |= _mbx_nvfp4_load_tensor(self, name, loaded_weight)
                continue
            regular_weights.append((name, loaded_weight))"""))

# 3. restore REPLICATION. 0.29's patch passed `disable_tp=_mbx_nvfp4_gpu() and _mbx_ple_replicate()` and the
#    lane has shipped that way because it MEASURED FASTER: the full table on every box costs ~14 GiB/rank of
#    memory but removes the masked lookup + all-reduce from every PLE gather, on every layer, every step.
#    0.30 still honours disable_tp (VocabParallelEmbedding: `if disable_tp: tp_rank, self.tp_size = 0, 1`, and
#    forward() then returns quant_method.embedding() directly — no mask, no collective). Without this edit
#    MBX_PLE_REPLICATE=1 in the recipe is silently inert and the table is ETP-sharded (boot 5 was).
edits.append((
    "replicate knob",
    """            quant_method=embedding_method,
            parallel_group=get_etp_group(),
        )""",
    """            quant_method=embedding_method,
            parallel_group=get_etp_group(),
            disable_tp=_mbx_ple_replicate(),  # MBX NVFP4 PLE
        )"""))

# 4. the ETP/TP divisibility check. With disable_tp (edit 3) the embedding's tp_size is 1 while TP is 2, and
#    Qwen4ExpPLEEmbedding.__init__ raises "ETP size must be divisible by TP size, but got ETP=1 and TP=2"
#    (replicated boot, 2026-09-23 07:56 — AFTER the full 320,001,536-row partition was created, so edit 3 works).
#    A replicated table has no ETP data-parallel split: etp_data_parallel_size = 1 makes every device-path use
#    (_get_dp_gather_slot / _gather_dp_ids / _select_embeddings, lines ~110/131/147) short-circuit to identity.
#    The only other users (~422, ~483-517) are the pinned-host path, which the recipe turns off.
edits.append((
    "replicate: skip ETP%TP check",
    """        tp_size = get_tp_group().world_size
        if self.tp_size % tp_size:
            raise ValueError(
                "ETP size must be divisible by TP size, but got "
                f"ETP={self.tp_size} and TP={tp_size}"
            )
        self.etp_data_parallel_size = self.tp_size // tp_size""",
    """        tp_size = get_tp_group().world_size
        if getattr(self, "disable_tp", False):  # MBX NVFP4 PLE: replicated, no ETP split
            self.etp_data_parallel_size = 1
        else:
            if self.tp_size % tp_size:
                raise ValueError(
                    "ETP size must be divisible by TP size, but got "
                    f"ETP={self.tp_size} and TP={tp_size}"
                )
            self.etp_data_parallel_size = self.tp_size // tp_size"""))

for label, a, b in edits:
    assert s.count(a) == 1, f"anchor '{label}' not found/unique — upstream changed"
    s = s.replace(a, b, 1)

s += r'''

# ---- MBX: GPU-resident NVFP4 PLE table (vLLM 0.30, qwen4_exp) -------------------------------------------
import os as _mbx_os
import re as _mbx_re


def _mbx_ple_nvfp4_cfg() -> dict:
    """The checkpoint's top-level `ple_quantization` block, iff it declares format "nvfp4"."""
    try:
        from vllm.config import get_current_vllm_config
        mc = get_current_vllm_config().model_config
        for obj in (getattr(mc, "hf_config", None), getattr(mc, "hf_text_config", None)):
            if obj is None:
                continue
            c = getattr(obj, "ple_quantization", None)
            if c is None and hasattr(obj, "to_dict"):
                c = obj.to_dict().get("ple_quantization")
            if isinstance(c, dict) and str(c.get("format", "")).lower() == "nvfp4":
                return c
        import json as _json
        mp = getattr(mc, "model", None)
        if mp:
            p = _mbx_os.path.join(str(mp), "config.json")
            if _mbx_os.path.isfile(p):
                c = _json.load(open(p)).get("ple_quantization")
                if isinstance(c, dict) and str(c.get("format", "")).lower() == "nvfp4":
                    return c
    except Exception:
        pass
    return {}


def _mbx_ple_replicate() -> bool:
    """MBX_PLE_REPLICATE=1 AND an NVFP4 table => full table per rank, no ETP shard, no all-reduce.

    Gated on the NVFP4 config so this can never change behaviour for a stock checkpoint.
    """
    return _mbx_os.environ.get("MBX_PLE_REPLICATE", "0") == "1" and bool(_mbx_ple_nvfp4_cfg())


class _MbxPLENvfp4EmbeddingMethod(Qwen4ExpPLEEmbeddingMethod):
    """PLE rows stored as NVFP4: uint8 packed e2m1 pairs + fp8 per-block scales + one fp32 global.

    Dequantises inside `embedding()` (see the module docstring): the per-row block scales must be gathered
    with the same ids as the packed rows, which 0.30's embedding/dequantize split cannot express.
    """

    BLOCK = 16
    _LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                       input_size, output_size, params_dtype, **extra_weight_attrs):
        del input_size, output_size, extra_weight_attrs
        n = int(sum(output_partition_sizes))
        D = int(input_size_per_partition)
        assert D % self.BLOCK == 0 and D % 2 == 0, f"PLE dim {D} is not NVFP4-blockable"
        packed = nn.Parameter(torch.empty((n, D // 2), dtype=torch.uint8), requires_grad=False)
        layer.register_parameter("nvfp4_packed", packed)
        # `weight` is an ALIAS for the same Parameter object (zero copy, one storage). 0.30's
        # Qwen4ExpNGramEmbedding.__init__ logs `self.ngram_embedding.weight.{dtype,device,is_pinned()}` at
        # ngram_embedding.py:719 and would otherwise AttributeError (boot 4, 18:30). Audited every other
        # `.weight` on this path: :219 is the base embedding() we override, :418-460 are pinned-host only,
        # :896-928 is upstream's shard_<k>.weight loader branch that our names divert before, and
        # VocabParallelEmbedding's use_fused_embedding needs an UnquantizedEmbeddingMethod, so it stays False.
        layer.register_parameter("weight", packed)
        layer.register_parameter("nvfp4_scales", nn.Parameter(
            torch.empty((n, D // self.BLOCK), dtype=torch.float8_e4m3fn), requires_grad=False))
        layer.register_parameter("nvfp4_global", nn.Parameter(
            torch.ones((), dtype=torch.float32), requires_grad=False))
        layer.register_buffer("nvfp4_lut", torch.tensor(self._LUT, dtype=torch.float32), persistent=False)
        layer._mbx_out_dtype = params_dtype
        layer._mbx_rows_loaded = 0
        print(f"MBX NVFP4 PLE: partition {n} rows x {D} (block {self.BLOCK})", flush=True)

    def process_weights_after_loading(self, layer) -> None:
        exp = int(layer.nvfp4_packed.shape[0])
        got = int(getattr(layer, "_mbx_rows_loaded", 0))
        if got != exp:
            raise RuntimeError(f"MBX NVFP4 PLE: partition has {exp} rows but {got} were loaded")
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        # Report the REAL topology, not MBX_PLE_REPLICATE: that env var drove the 0.29 patch's own disable_tp
        # replication, which this patch does not implement — 0.30's ETP owns the sharding now. Boot 5 printed
        # "REPLICATED" off the stale env var while actually holding half the table; don't let that recur.
        etp = int(getattr(layer, "tp_size", 1) or 1)
        if getattr(layer, "disable_tp", False):
            mode = "REPLICATED (full table this rank, no mask, no all-reduce) [MBX_PLE_REPLICATE=1]"
        elif etp == 1:
            mode = "full table on this rank (ETP=1, no all-reduce)"
        else:
            mode = f"row-sharded over ETP={etp} (masked lookup + all-reduce)"
        print(f"PLE: NVFP4 table resident on GPU ({exp} rows this rank, {mode}, "
              f"global scale {float(layer.nvfp4_global):.4e})", flush=True)

    def embedding(self, layer, input_: torch.Tensor) -> torch.Tensor:
        shape = input_.shape
        ids = input_.reshape(-1)
        pk = layer.nvfp4_packed.index_select(0, ids)
        n = pk.shape[0]
        codes = torch.stack(((pk & 0x0F), (pk >> 4)), dim=-1).view(n, -1).long()
        x = layer.nvfp4_lut[codes]
        sc = layer.nvfp4_scales.index_select(0, ids).to(torch.float32) * layer.nvfp4_global
        x = x.view(n, -1, self.BLOCK) * sc.unsqueeze(-1)
        out_dtype = getattr(layer, "_mbx_out_dtype", None) or torch.bfloat16
        return x.view(*shape, -1).to(out_dtype)

    def dequantize(self, layer, embeddings: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
        """Identity — `embedding()` already returned activation-dtype rows."""
        del layer
        return embeddings.to(output_dtype)


def _mbx_nvfp4_load_tensor(self, name: str, loaded_weight: torch.Tensor) -> set:
    """Route ngram_embedding.nvfp4_{global,shard_<k>.{packed,scales}} into the resident partition."""
    emb = self.ngram_embedding
    if name.endswith("nvfp4_global"):
        emb.nvfp4_global.data.copy_(loaded_weight.to(torch.float32).reshape(()))
        emb.nvfp4_lut.data = emb.nvfp4_lut.data.to(emb.nvfp4_global.device)
        return {"ngram_embedding.nvfp4_global"}
    m = _mbx_re.match(r"ngram_embedding\.nvfp4_shard_(\d+)\.(packed|scales)$", name)
    if not m:
        raise ValueError(f"unexpected NVFP4 PLE tensor {name}")
    k, kind = int(m.group(1)), m.group(2)
    cfg = _mbx_ple_nvfp4_cfg()
    S = int(cfg["shard_rows"])
    start = k * S
    n_rows = int(loaded_weight.shape[0])
    p0 = int(emb.shard_indices.padded_org_vocab_start_index)
    p1 = int(emb.shard_indices.padded_org_vocab_end_index)
    lo, hi = max(start, p0), min(start + n_rows, p1)
    param = emb.nvfp4_packed if kind == "packed" else emb.nvfp4_scales
    if hi > lo:
        param.data[lo - p0:hi - p0].copy_(loaded_weight[lo - start:hi - start])
        if kind == "packed":
            emb._mbx_rows_loaded = getattr(emb, "_mbx_rows_loaded", 0) + (hi - lo)
    return {f"ngram_embedding.nvfp4_{kind}"}
'''

if not CHECK:
    P.write_text(s)
print("v0.30 NVFP4 PLE patch:", "anchors OK" if CHECK else f"applied to {P}")
