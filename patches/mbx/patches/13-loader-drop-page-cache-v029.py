#!/usr/bin/env python3
"""MBX: drop each checkpoint shard from the page cache as soon as the loader has consumed it (vLLM 0.29 port).

Why (unified memory): the GPU driver and the page cache share one pool on a DGX Spark, and the driver wants pages that are
FREE, not merely reclaimable. vLLM's safetensors loader reads the whole checkpoint (98 GiB here) while it copies ~65 GiB of
parameters into GPU memory; the cache balloons, MemFree falls to ~2 GB and one host→GPU copy can stall forever (100 % CPU,
no progress). Seen 2026-09-13 12:15 on the worker box of the fast lane: rank 1 sat 13 min on its first shard with
"avail 43 G, free 2 G" until the runner's rank-stall watchdog killed the boot (.mbx/rank-stall.json). Root would
`echo 3 > drop_caches`; a shipped kit never asks for root, so the loader itself tells the kernel POSIX_FADV_DONTNEED for
every shard right after its tensors were yielded — the cache stays ~one shard deep for the whole load.

Same change as the vendor-pin lanes' patch 02, re-anchored on 0.29's `safetensors_weights_iterator` (eager / torchao /
default branches; the multi-thread and fastsafetensors iterators are not used here). Gate: env MBX_LOAD_DROP_CACHE=0
disables. Anchor-asserted; `--check` = assert only.
"""
import pathlib, sys
import vllm

CHECK = "--check" in sys.argv
P = pathlib.Path(vllm.__file__).parent / "model_executor/model_loader/weight_utils.py"
s = P.read_text()
assert "_mbx_fadvise_dontneed" not in s, "already patched"
assert "\nimport os\n" in s, "weight_utils.py must import os"

HELPER = '''def _mbx_fadvise_dontneed(path: str) -> None:
    """MBX: page-cache hygiene on unified memory — drop this shard's pages now that its tensors are consumed."""
    if os.environ.get("MBX_LOAD_DROP_CACHE", "1") != "1":
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def safetensors_weights_iterator(
'''
edits = [
    ("helper before the iterator", "def safetensors_weights_iterator(\n", HELPER),
    ("eager branch",
     '''            for name, param in state_dict.items():
                if not should_skip_weight(name, local_expert_ids):
                    yield name, param
        elif safetensors_load_strategy == "torchao":
''',
     '''            for name, param in state_dict.items():
                if not should_skip_weight(name, local_expert_ids):
                    yield name, param
            _mbx_fadvise_dontneed(st_file)
        elif safetensors_load_strategy == "torchao":
'''),
    ("torchao branch",
     '''            yield from unflattened_state_dict.items()
        else:
            with safe_open(st_file, framework="pt") as f:
''',
     '''            yield from unflattened_state_dict.items()
            _mbx_fadvise_dontneed(st_file)
        else:
            with safe_open(st_file, framework="pt") as f:
'''),
    ("default branch",
     '''                    param = f.get_tensor(name)
                    yield name, param


def multi_thread_safetensors_weights_iterator(
''',
     '''                    param = f.get_tensor(name)
                    yield name, param
            _mbx_fadvise_dontneed(st_file)


def multi_thread_safetensors_weights_iterator(
'''),
]
for label, a, b in edits:
    assert s.count(a) == 1, f"anchor '{label}' not found exactly once ({s.count(a)}) — upstream changed"
    s = s.replace(a, b, 1)
if not CHECK:
    P.write_text(s)
print("loader page-cache hygiene (0.29):", "anchors OK" if CHECK else "applied — MBX_LOAD_DROP_CACHE=1 default, 0 disables")
