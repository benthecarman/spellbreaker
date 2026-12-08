# SPDX-License-Identifier: MIT
"""--protect-edited: which of a checkpoint's weights differ from its base, so each quant
format can keep them at high precision (GGUF Q8_0, EXL3 8 bits, NVFP4 unquantized)
instead of letting quantization noise wash the edit out.

Compares the checkpoint with its base, tensor by tensor. Routers are left out: every
format already keeps them at full precision.
"""

import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_COMPARE_CHUNK_BYTES = 32 * 1024 * 1024  # 32 MiB dim-0 slices for large tensors
_DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}


def is_router(key: str) -> bool:
    return re.search(r"\.(gate|router)(\.weight)?$", key) is not None


class _StaleIndexError(Exception):
    """Raised when a safetensors shard's actual keys disagree with model.safetensors.index.json."""


def from_base(source: Path, base: Path, key_filter=None) -> list[str]:
    """The weight matrices of `source` that differ from the same-named ones of `base`, in
    `source`'s dtype (a BF16 export of an FP32 tensor is not an edit). When `key_filter`
    is given, only keys with `key_filter(key)` truthy are compared."""
    import torch
    from safetensors import safe_open

    def load_map(folder: Path, use_index: bool) -> tuple[dict[str, Path], dict[Path, set[str]], bool]:
        idx = folder / "model.safetensors.index.json"
        if use_index and idx.exists():
            weight_map = json.loads(idx.read_text())["weight_map"]
            key_to_shard = {k: folder / shard for k, shard in weight_map.items()}
            by_shard: dict[Path, set[str]] = {}
            for k, p in key_to_shard.items():
                by_shard.setdefault(p, set()).add(k)
            return key_to_shard, by_shard, True
        found: dict[str, Path] = {}
        by_shard = {}
        for shard in sorted(folder.glob("*.safetensors")):
            with safe_open(shard, "pt") as f:
                keys = list(f.keys())
                found.update(dict.fromkeys(keys, shard))
                by_shard[shard] = set(keys)
        return found, by_shard, False

    def compare_all(use_index: bool) -> list[str]:
        mine, src_expected, src_indexed = load_map(source, use_index)
        theirs, base_expected, base_indexed = load_map(base, use_index)
        by_pair: dict[tuple[Path, Path], list[str]] = {}
        for key, src_shard in mine.items():
            if key_filter is not None and not key_filter(key):
                continue
            base_shard = theirs.get(key)
            if base_shard is not None:
                by_pair.setdefault((src_shard, base_shard), []).append(key)

        def compare_pair(item: tuple[tuple[Path, Path], list[str]]) -> list[str]:
            (src_shard, base_shard), keys = item
            src_st, base_st = os.stat(src_shard), os.stat(base_shard)
            if (src_st.st_dev, src_st.st_ino) == (base_st.st_dev, base_st.st_ino):
                return []
            diff = []
            with safe_open(src_shard, "pt") as a, safe_open(base_shard, "pt") as b:
                if src_indexed and set(a.keys()) != src_expected[src_shard]:
                    raise _StaleIndexError(f"{src_shard} keys do not match index")
                if base_indexed and set(b.keys()) != base_expected[base_shard]:
                    raise _StaleIndexError(f"{base_shard} keys do not match index")
                for key in keys:
                    sa = a.get_slice(key)
                    shape = sa.get_shape()
                    if len(shape) < 2:
                        continue
                    sb = b.get_slice(key)
                    if shape != sb.get_shape():
                        diff.append(key)
                        continue
                    if 0 in shape:
                        continue
                    elem_bytes = max(_DTYPE_BYTES.get(sa.get_dtype(), 4), _DTYPE_BYTES.get(sb.get_dtype(), 4))
                    row_bytes = max(1, math.prod(shape[1:]) * elem_bytes)
                    step = max(1, _COMPARE_CHUNK_BYTES // row_bytes)
                    if step >= shape[0]:
                        va = a.get_tensor(key)
                        vb = b.get_tensor(key)
                        if vb.dtype != va.dtype:
                            vb = vb.to(va.dtype)
                        if not torch.equal(va, vb):
                            diff.append(key)
                    else:
                        for start in range(0, shape[0], step):
                            end = min(start + step, shape[0])
                            va = sa[start:end]
                            vb = sb[start:end]
                            if vb.dtype != va.dtype:
                                vb = vb.to(va.dtype)
                            if not torch.equal(va, vb):
                                diff.append(key)
                                break
            return diff

        work = list(by_pair.items())
        changed: list[str] = []
        if len(work) <= 1:
            for pair in work:
                changed.extend(compare_pair(pair))
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(work))) as pool:
                for diff in pool.map(compare_pair, work):
                    changed.extend(diff)
        return sorted(changed)

    try:
        return compare_all(use_index=True)
    except _StaleIndexError:
        return compare_all(use_index=False)


def edited(source: Path, base: str | None = None) -> list[str]:
    """The quantizable weights changed in `source` relative to `base`, by `source`'s own names."""
    if base is None:
        raise SystemExit(f"--protect-edited: give --base, the model {source} was edited from, "
                         "to find the edited weights by comparison")
    from huggingface_hub import snapshot_download

    base_path = Path(base) if Path(base).exists() else Path(snapshot_download(base))
    keys = from_base(source, base_path, key_filter=lambda k: k.endswith(".weight") and not is_router(k))
    protected = [k for k in keys if k.endswith(".weight") and not is_router(k)]
    print(f"--protect-edited: {len(protected)} edited weights kept at high precision", flush=True)
    return protected


def layer_tail(key: str) -> str:
    """`key` from its layer on, without ".weight" (model.language_model.layers.5.mlp.down_proj.weight ->
    layers.5.mlp.down_proj), for matching names that differ in their prefix."""
    found = re.search(r"(?:^|\.)(layers\.\d+\..*)", key[: -len(".weight")] if key.endswith(".weight") else key)
    return found[1] if found else key
