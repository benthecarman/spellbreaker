# SPDX-License-Identifier: MIT
"""General MLX (`mlx-vlm`) quantization, hygiene cleanup, MTP extraction, and verification.

Works across all `mlx-vlm` architectures (HF `config.json` and Mistral consolidated
`params.json`), delegating model mapping and quantization to `mlx-vlm` while adding:
  - `--protect-edited` support via a general `protect.layer_tail()` predicate
    (keeping edited weights in BF16, including fused `qkv` projections when any
    of `q`/`k`/`v` was edited).
  - Automatic release hygiene (purging leaked `evals/`, `eval_cards/`, `lora/`,
    `MANIFEST.json`, `.partial` files; preserving custom tokenizer sidecars like
    `tiktoken.model`, `tekken.json`, `params.json`).
  - Generic BF16-safe streaming MTP drafter extraction wrapping `mlx-vlm`'s
    `detect_mtp_splitter()` (avoids `safe_open(..., framework="mlx")` failing on
    `bfloat16` or missing `consolidated.safetensors.index.json`).
  - Mandatory `verify()` check via `mlx_vlm.load(out, lazy=True)` asserting 100%
    parameter-tree key/shape equality and clean processor loading.

Runs directly when `mlx_vlm` is importable, or automatically invokes
`uv run --with "mlx[cpu]" --with mlx-vlm` in a subprocess when invoked from an
environment without MLX installed.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

from .protect import layer_tail

# Directories and files that `mlx_vlm.convert` copies from release folders but
# should never ship inside an MLX quant repo.
_PURGE_DIRS = ("evals", "eval_cards", "lora", ".cache")
_PURGE_FILES = ("MANIFEST.json", "trial.json", "verify.json", "download.log", ".exported")
_EXTRA_SIDECARS = ("tiktoken.model", "tekken.json", "params.json", "LICENSE", "LICENSE.md", "benchmarks.png")

# Map common Q/K/V projection leaf names to fused QKV module names.
_QKV_LEAVES = frozenset({"q_proj", "k_proj", "v_proj", "wq", "wk", "wv"})
_FUSED_QKV_LEAVES = frozenset({"qkv", "qkv_proj", "wqkv"})


def _read_header(path: Path) -> tuple[int, dict[str, dict[str, Any]]]:
    """Torch-free safetensors header reader (safe inside pure `mlx[cpu]` envs)."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    return 8 + header_len, header


def parse_spec(spec: str) -> tuple[int | None, str]:
    """Parse an MLX quant spec like `'4bit'`, `'6bit'`, `'8bit'`, `'bf16'`, `'mxfp4'`.

    Returns `(bits_or_None, mode)`. `bits=None` means unquantized BF16 (preserving
    any native pre-quantized experts as-is).
    """
    s = spec.strip().lower()
    if s in ("bf16", "fp16", "none", "lossless", "mxfp4"):
        return None, s
    m = re.fullmatch(r"(\d+)(?:bit|b)?", s)
    if m and int(m.group(1)) in (2, 3, 4, 6, 8):
        return int(m.group(1)), "affine"
    raise ValueError(
        f"Unsupported MLX spec {spec!r}; expected one of: 4bit, 6bit, 8bit, bf16, mxfp4"
    )


def _normalize_proj_tail(tail: str) -> str:
    """Normalize common attention naming aliases (`self_attn` vs `attention`, `o_proj` vs `wo`)."""
    t = tail
    t = re.sub(r"\.(?:self_attn|linear_attn|attn|attention)\.", ".attn.", t)
    t = re.sub(r"\.(?:o_proj|wo)$", ".o_proj", t)
    t = re.sub(r"\.(?:q_proj|wq)$", ".q_proj", t)
    t = re.sub(r"\.(?:k_proj|wk)$", ".k_proj", t)
    t = re.sub(r"\.(?:v_proj|wv)$", ".v_proj", t)
    return t


def build_protect_matcher(protected_keys: list[str]):
    """Return a predicate `is_protected(mlx_module_path) -> bool` matching edited weights."""
    exact_tails: set[str] = set()
    norm_tails: set[str] = set()
    qkv_parents: set[str] = set()

    for key in protected_keys:
        tail = layer_tail(key)
        exact_tails.add(tail)
        nt = _normalize_proj_tail(tail)
        norm_tails.add(nt)
        parent, _, leaf = tail.rpartition(".")
        if leaf in _QKV_LEAVES and parent:
            qkv_parents.add(_normalize_proj_tail(parent + ".x").rpartition(".")[0])

    def is_protected(path: str) -> bool:
        if not exact_tails:
            return False
        tail = layer_tail(path)
        if tail in exact_tails:
            return True
        nt = _normalize_proj_tail(tail)
        if nt in norm_tails:
            return True
        parent, _, leaf = tail.rpartition(".")
        if leaf in _FUSED_QKV_LEAVES and parent:
            np_parent = _normalize_proj_tail(parent + ".x").rpartition(".")[0]
            if np_parent in qkv_parents:
                return True
        return False

    return is_protected


def clean_output_dir(out_dir: Path, source: Path) -> None:
    """Apply `release-and-quants.md` MLX hygiene: purge leaked subdirs/files, copy sidecars."""
    for dname in _PURGE_DIRS:
        p = out_dir / dname
        if p.is_dir():
            shutil.rmtree(p)
    for fname in _PURGE_FILES:
        (out_dir / fname).unlink(missing_ok=True)
    for stale in list(out_dir.glob("*.partial")) + list(out_dir.glob(".partial-*.safetensors")):
        stale.unlink(missing_ok=True)
    for sidecar in _EXTRA_SIDECARS:
        src_f = source / sidecar
        dst_f = out_dir / sidecar
        if src_f.is_file() and not dst_f.exists():
            shutil.copy2(src_f, dst_f)


def extract_mtp(
    source: Path,
    mtp_out: Path,
    *,
    q_bits: int | None = None,
    q_group_size: int = 64,
) -> dict | None:
    """Extract a standalone MTP drafter via `mlx-vlm` with BF16-safe streaming shard reads."""
    import mlx.core as mx
    import numpy as np
    from mlx_vlm.speculative.drafters.mtp_split import detect_mtp_splitter

    splitter = detect_mtp_splitter(source)
    if splitter is None:
        return None

    safe_to_np: dict[str, tuple[np.dtype, Any]] = {
        "BF16": (np.dtype(np.uint16), mx.bfloat16),
        "F16": (np.dtype(np.float16), None),
        "F32": (np.dtype(np.float32), None),
        "U8": (np.dtype(np.uint8), None),
        "I8": (np.dtype(np.int8), None),
        "U16": (np.dtype(np.uint16), None),
        "I16": (np.dtype(np.int16), None),
        "U32": (np.dtype(np.uint32), None),
        "I32": (np.dtype(np.int32), None),
    }

    # Discover weight_map from either `model.safetensors.index.json` or `consolidated.safetensors.index.json`.
    weight_map: dict[str, str] = {}
    for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        idx_p = source / idx_name
        if idx_p.is_file():
            weight_map = json.loads(idx_p.read_text()).get("weight_map", {})
            break

    orig_iter = splitter.iter_selected

    def _streaming_iter(src_path: Path, text_config: dict):
        if weight_map:
            by_file: dict[str, list[str]] = {}
            for k, sh in weight_map.items():
                if splitter.select_keys(k, text_config):
                    by_file.setdefault(sh, []).append(k)
            if by_file:
                for sh, ks in sorted(by_file.items()):
                    yield src_path / sh, ks
                return
        yield from orig_iter(src_path, text_config)

    def _bf16_safe_load_shard(file: Path, keys: list[str]) -> dict[str, mx.array]:
        data_start, header = _read_header(file)
        out_t: dict[str, mx.array] = {}
        with open(file, "rb") as fp:
            ordered = sorted(keys, key=lambda k: header[k]["data_offsets"][0])
            for k in ordered:
                meta = header[k]
                start, end = meta["data_offsets"]
                np_dt, view_mx = safe_to_np[meta["dtype"]]
                fp.seek(data_start + start)
                arr = mx.array(np.frombuffer(fp.read(end - start), dtype=np_dt).reshape(tuple(meta["shape"])))
                if view_mx is not None:
                    arr = arr.view(view_mx)
                mx.eval(arr)
                out_t[k] = arr
        return out_t

    splitter.iter_selected = _streaming_iter  # type: ignore[method-assign]
    splitter.load_shard = _bf16_safe_load_shard  # type: ignore[method-assign]
    splitter.split(str(source), str(mtp_out), q_bits=q_bits, q_group_size=q_group_size)
    for lic in ("LICENSE", "LICENSE.md"):
        if (source / lic).is_file() and not (mtp_out / lic).exists():
            shutil.copy2(source / lic, mtp_out / lic)
    return {
        "path": str(mtp_out),
        "bytes": sum(p.stat().st_size for p in mtp_out.rglob("*") if p.is_file()),
    }


def verify(mlx_dir: Path) -> dict:
    """Verify an MLX repo via `mlx_vlm.load(..., lazy=True)` exact parameter-tree parity."""
    from mlx.utils import tree_flatten
    from mlx_vlm import load

    mlx_dir = Path(mlx_dir)
    idx_path = mlx_dir / "model.safetensors.index.json"
    shard_expected: dict[str, set[str]] = {}
    if idx_path.is_file():
        wm = json.loads(idx_path.read_text())["weight_map"]
        for k, sh in wm.items():
            shard_expected.setdefault(sh, set()).add(k)
    else:
        for sf in sorted(mlx_dir.glob("*.safetensors")):
            _, hdr = _read_header(sf)
            shard_expected[sf.name] = set(hdr.keys())

    if not shard_expected:
        raise RuntimeError(f"No .safetensors shards found in {mlx_dir}")

    disk_shapes: dict[str, tuple[tuple[int, ...], str]] = {}
    for sh, expected_keys in sorted(shard_expected.items()):
        _, hdr = _read_header(mlx_dir / sh)
        actual = set(hdr.keys())
        if actual != expected_keys:
            raise RuntimeError(
                f"shard {sh} key mismatch: missing={sorted(expected_keys - actual)[:3]}, "
                f"extra={sorted(actual - expected_keys)[:3]}"
            )
        for k, meta in hdr.items():
            disk_shapes[k] = (tuple(meta["shape"]), str(meta["dtype"]))

    model, processor = load(str(mlx_dir), lazy=True)
    param_tree = dict(tree_flatten(model.parameters()))
    model_keys, disk_keys = set(param_tree.keys()), set(disk_shapes.keys())
    if model_keys != disk_keys:
        raise RuntimeError(
            f"MLX parameter-tree mismatch: missing={sorted(model_keys - disk_keys)[:5]}, "
            f"extra={sorted(disk_keys - model_keys)[:5]}"
        )
    bad_shapes = [
        (k, tuple(arr.shape), disk_shapes[k][0])
        for k, arr in param_tree.items()
        if tuple(arr.shape) != disk_shapes[k][0]
    ]
    if bad_shapes:
        raise RuntimeError(f"MLX shape mismatch: {bad_shapes[:5]}")

    total_disk_bytes = sum(p.stat().st_size for p in mlx_dir.iterdir() if p.is_file())
    weight_bytes = sum((mlx_dir / sh).stat().st_size for sh in shard_expected)
    res = {
        "path": str(mlx_dir),
        "verified": True,
        "parameter_keys": len(model_keys),
        "shards": len(shard_expected),
        "weight_bytes": weight_bytes,
        "total_disk_bytes": total_disk_bytes,
        "processor": type(processor).__name__,
    }
    print(f"[mlx.verify] PASS: {json.dumps(res, indent=2)}", flush=True)
    return res


def _convert_in_process(
    source: Path,
    out: Path,
    spec: str,
    *,
    group_size: int = 64,
    protect: list[str] | None = None,
    mtp: bool = False,
) -> dict:
    from mlx_vlm.convert import convert
    from mlx_vlm.utils import skip_multimodal_module

    bits, mode = parse_spec(spec)
    is_protected = build_protect_matcher(protect or [])

    quant_predicate = None
    if bits is not None:
        def _pred(path: str, module: Any, **kwargs: Any) -> bool:
            if skip_multimodal_module(path):
                return False
            if is_protected(path):
                return False
            return True

        quant_predicate = _pred

    if out.exists():
        shutil.rmtree(out)

    convert(
        hf_path=str(source),
        mlx_path=str(out),
        quantize=bits is not None,
        q_bits=bits or 4,
        q_group_size=group_size,
        q_mode=mode if bits is not None else "affine",
        dtype="bfloat16",
        quant_predicate=quant_predicate,
        mtp=False,  # extracted via BF16-safe streaming `extract_mtp` below
    )
    clean_output_dir(out, source)
    mtp_info = (
        extract_mtp(source, out.with_name(out.name + "-mtp"), q_bits=bits, q_group_size=group_size)
        if mtp
        else None
    )
    verified = verify(out)
    return {
        "source": str(source),
        "out": str(out),
        "spec": spec,
        "bits": bits,
        "group_size": group_size if bits is not None else None,
        "protected_count": len(protect or []),
        "mtp": mtp_info,
        "verify": verified,
    }


def build(
    checkpoint: Path,
    out: Path,
    spec: str = "4bit",
    *,
    group_size: int = 64,
    protect: list[str] | None = None,
    mtp: bool = False,
    log: Path | None = None,
) -> Path:
    """Build and verify an MLX quant of `checkpoint` in `out`.

    Uses `mlx_vlm` in-process if installed, otherwise launches `uv run --with "mlx[cpu]"
    --with mlx-vlm` so CPU MLX builds work cleanly from any Linux host.
    """
    parse_spec(spec)  # validate early
    checkpoint, out = Path(checkpoint), Path(out)
    if importlib.util.find_spec("mlx_vlm") is not None:
        _convert_in_process(checkpoint, out, spec, group_size=group_size, protect=protect, mtp=mtp)
        return out

    uv_bin = shutil.which("uv")
    if uv_bin is None:
        raise SystemExit("--mlx needs either mlx-vlm installed or `uv` on PATH")

    cmd = [
        uv_bin, "run", "--with", "mlx[cpu]", "--with", "mlx-vlm",
        "python", "-m", "spellbreaker.quant.mlx",
        str(checkpoint), str(out), "--spec", spec, "--group-size", str(group_size),
    ]
    if mtp:
        cmd.append("--mtp")
    if protect:
        cmd.extend(["--protect-json", json.dumps(protect)])

    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        if rc:
            raise SystemExit(f"MLX conversion ({spec}) failed; see {log}")
    else:
        if subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode:
            raise SystemExit(f"MLX conversion ({spec}) failed")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build and verify an MLX checkpoint via mlx-vlm.")
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--spec", default="4bit")
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--protect-json", default="[]")
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ns = ap.parse_args()
    if ns.verify_only:
        verify(ns.out)
    else:
        _convert_in_process(
            ns.src,
            ns.out,
            ns.spec,
            group_size=ns.group_size,
            protect=json.loads(ns.protect_json),
            mtp=ns.mtp,
        )
