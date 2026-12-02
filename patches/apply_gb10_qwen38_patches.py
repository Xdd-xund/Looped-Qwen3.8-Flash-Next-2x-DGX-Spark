#!/usr/bin/env python3
"""
Idempotent GB10 (SM121) & Qwen3.8-Flash-Next Build-Time Patch Installer.

Applies and byte-compile verifies all 11 adaptation & performance components on
`vllm/vllm-openai:v0.30.0` (commit `ced6857afa0ea7b2e3f0846a62e1394e90f15607`),
while remaining 100% idempotent (`[SKIP]`) if run on an already-patched base image:

  1. `03-qsa-pre-indexer-rope-clamp.py`   : Bounds-clamp QSA RoPE positions during SM121 CUDA-graph warmup.
  2. `05-qsa-fused-draft-v2.py`           : Fused multi-step MTP draft QSA metadata (`qsa_cache.py` SHA-256 verified).
  3. `11-lm-head-quant-config.py`         : Thread `quant_config` into target & MTP `ParallelLMHead`.
  4. `13-loader-drop-page-cache-v029.py`  : Per-shard `POSIX_FADV_DONTNEED` (`MBX_LOAD_DROP_CACHE=1`) for 128 GiB unified RAM.
  5. `16-mtp-draft-scale.py`              : Exact `MBX_MTP_DRAFT_SCALE` drafter logit temperature scaling hook.
  6. `17-hc-quant-config.py`              : Thread `quant_config` into `GatedResidual` hyper-connections.
  7. `18-ple-nvfp4-v030.py`               : Optional GPU-resident NVFP4 PLE embedding method support.
  8. `qsa_indexer.py`                     : Bounded-workspace chunked QSA prefill top-k selection (`SHA-256` verified).
  9. `qwen_input_compat.py`               : ASGI middleware normalizing `reasoning_effort` (`high`/`max`->`xhigh`, `none`/`off`->`enable_thinking:false`).
 10. `/opt/qwen/chat_template.jinja`      : Canonical Qwen3.8 thinking + `qwen3_xml` tool-call template.
 11. `E=512,N=320,device_name=NVIDIA_GB10...json` : Autotuned GB10 FP8 [64, 64] Triton MoE tile schedule.
"""
from __future__ import annotations

import hashlib
import json
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path

import vllm

PATCH_DIR = Path(__file__).resolve().parent
MBX_PATCH_DIR = PATCH_DIR / "mbx" / "patches"
QWEN_PATCH_DIR = PATCH_DIR / "qwen"

VLLM_ROOT = Path(vllm.__file__).resolve().parent
SITE_PACKAGES = VLLM_ROOT.parent

QSA_CACHE_BASE_SHA256 = "c6651a0cf27e2ffb23b90eafe21e044df5609ce976f52ebffa7a4fbea688fc04"
QSA_CACHE_OVERLAY_SHA256 = "b0eb2fb7def9c8d63b1d063e9854d517ecd911c37c95ad51a6db1348c3bb45fc"

QSA_INDEXER_BASE_SHA256 = "2c34883a6396bac0238f6308196854b653eadab8bbebbe7dd2d558e30d065cbb"
QSA_INDEXER_PATCHED_SHA256 = "b141ad396c92e9ac3166d516daae46435e260a303ed8ca092a7ae003785a27a2"

MOE_CFG_FILENAME = "E=512,N=320,device_name=NVIDIA_GB10,dtype=fp8_w8a8,block_shape=[64,64].json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_mbx_patch(script_name: str, targets: list[Path], sentinel: str) -> None:
    present = [sentinel in t.read_text(encoding="utf-8") for t in targets]
    if all(present):
        print(f"  [SKIP] {script_name} (already applied)")
        return
    if any(present):
        raise RuntimeError(
            f"Partial patch state detected for {script_name}: sentinel {sentinel!r} present in some targets only: "
            f"{list(zip([str(t) for t in targets], present))}"
        )
    script_path = MBX_PATCH_DIR / script_name
    res = subprocess.run([sys.executable, str(script_path)], text=True, capture_output=True)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"{script_name} failed (exit {res.returncode}):\n{detail}")
    for t in targets:
        if sentinel not in t.read_text(encoding="utf-8"):
            raise RuntimeError(f"{script_name} completed but sentinel {sentinel!r} missing from {t}")
    print(f"  [APPLY] {script_name} -> {res.stdout.strip()}")


def install_sha_verified_overlay(
    label: str,
    src: Path,
    dst: Path,
    expected_src_sha: str,
    allowed_base_shas: set[str],
) -> None:
    src_sha = sha256_file(src)
    if src_sha != expected_src_sha:
        raise RuntimeError(f"{label}: source SHA-256 mismatch ({src_sha} != {expected_src_sha})")
    dst_sha = sha256_file(dst)
    if dst_sha == expected_src_sha:
        print(f"  [SKIP] {label} (overlay already installed at {dst})")
        return
    if dst_sha not in allowed_base_shas:
        raise RuntimeError(
            f"{label}: unexpected target SHA-256 at {dst}: {dst_sha} (expected one of {sorted(allowed_base_shas)})"
        )
    shutil.copyfile(src, dst)
    if sha256_file(dst) != expected_src_sha:
        raise RuntimeError(f"{label}: post-copy SHA-256 verification failed for {dst}")
    print(f"  [APPLY] {label} -> {dst}")


def install_idempotent_copy(label: str, src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"{label}: missing source file {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_sha = sha256_file(src)
    if dst.is_file() and sha256_file(dst) == src_sha:
        print(f"  [SKIP] {label} (already up to date at {dst})")
        return
    shutil.copyfile(src, dst)
    print(f"  [APPLY] {label} -> {dst}")


def locate_plugin_root() -> Path:
    candidates = [
        Path("/opt/vllm_looped_qwen38"),
        PATCH_DIR.parent / "vllm_looped_qwen38",
    ]
    for cand in candidates:
        if (cand / "vllm_looped_qwen38" / "__init__.py").is_file():
            return cand
    raise FileNotFoundError(f"Could not locate vllm_looped_qwen38 in {[str(c) for c in candidates]}")


def main() -> None:
    print(f"[patch-gb10-qwen38] Target vLLM root: {VLLM_ROOT} (version={vllm.__version__})")
    qwen4_nv = VLLM_ROOT / "models" / "qwen4_exp" / "nvidia"
    qwen4_common = VLLM_ROOT / "models" / "qwen4_exp" / "common"
    weight_utils = VLLM_ROOT / "model_executor" / "model_loader" / "weight_utils.py"

    # 1-7: Upstream v0.30.0 GB10 / Qwen4Exp surgical patches
    run_mbx_patch(
        "03-qsa-pre-indexer-rope-clamp.py",
        [qwen4_nv / "ops" / "qsa_pre_indexer.py"],
        "MBX SM121 rope clamp",
    )
    install_sha_verified_overlay(
        "05-qsa-fused-draft-v2 (qsa_cache.py)",
        PATCH_DIR / "mbx" / "overlays-v030" / "qsa_cache.py",
        qwen4_common / "qsa_cache.py",
        QSA_CACHE_OVERLAY_SHA256,
        {QSA_CACHE_BASE_SHA256},
    )
    run_mbx_patch(
        "11-lm-head-quant-config.py",
        [qwen4_nv / "model.py", qwen4_nv / "mtp.py"],
        "MBX lm_head quant",
    )
    run_mbx_patch(
        "13-loader-drop-page-cache-v029.py",
        [weight_utils],
        "_mbx_fadvise_dontneed",
    )
    run_mbx_patch(
        "16-mtp-draft-scale.py",
        [qwen4_nv / "mtp.py"],
        "MBX draft scale",
    )
    run_mbx_patch(
        "17-hc-quant-config.py",
        [qwen4_nv / "hyperconnection.py", qwen4_nv / "model.py", qwen4_nv / "mtp.py"],
        "MBX hc quant",
    )
    run_mbx_patch(
        "18-ple-nvfp4-v030.py",
        [qwen4_nv / "ngram_embedding.py"],
        "_MbxPLENvfp4EmbeddingMethod",
    )

    # 8: Bounded-prefill-workspace QSA indexer
    install_sha_verified_overlay(
        "qsa_indexer.py (bounded prefill workspace)",
        QWEN_PATCH_DIR / "qsa_indexer.py",
        qwen4_nv / "ops" / "qsa_indexer.py",
        QSA_INDEXER_PATCHED_SHA256,
        {QSA_INDEXER_BASE_SHA256},
    )

    # 9-10: Reasoning effort ASGI middleware & canonical chat template
    compat_dst = SITE_PACKAGES / "qwen_input_compat.py"
    install_idempotent_copy("qwen_input_compat.py", QWEN_PATCH_DIR / "qwen_input_compat.py", compat_dst)
    install_idempotent_copy(
        "chat_template.jinja",
        QWEN_PATCH_DIR / "chat_template.jinja",
        Path("/opt/qwen/chat_template.jinja"),
    )

    # 11: Autotuned GB10 FP8 [64, 64] Triton MoE schedule (E=512, N=320 on TP=2)
    plugin_root = locate_plugin_root()
    moe_src = plugin_root / "vllm_looped_qwen38" / "configs" / MOE_CFG_FILENAME
    json.loads(moe_src.read_text(encoding="utf-8"))
    moe_dst = VLLM_ROOT / "model_executor" / "layers" / "fused_moe" / "configs" / MOE_CFG_FILENAME
    install_idempotent_copy(f"GB10 MoE tile config ({MOE_CFG_FILENAME})", moe_src, moe_dst)

    # 12: Byte-compile verification across all touched vLLM files & plugin modules
    compile_targets = [
        qwen4_nv / "ops" / "qsa_pre_indexer.py",
        qwen4_nv / "ops" / "qsa_indexer.py",
        qwen4_common / "qsa_cache.py",
        qwen4_nv / "model.py",
        qwen4_nv / "mtp.py",
        qwen4_nv / "hyperconnection.py",
        qwen4_nv / "ngram_embedding.py",
        weight_utils,
        compat_dst,
        *sorted(MBX_PATCH_DIR.glob("*.py")),
        *sorted((plugin_root / "vllm_looped_qwen38").glob("*.py")),
    ]
    for py_file in compile_targets:
        py_compile.compile(str(py_file), doraise=True)

    print(f"[patch-gb10-qwen38] SUCCESS: verified and byte-compiled {len(compile_targets)} Python modules.")


if __name__ == "__main__":
    main()
