# SPDX-License-Identifier: MIT
"""Thin ctypes bindings to llama.cpp's `libggml-base` quantization/dequantization C API
and GGUF importance-matrix loading."""

from __future__ import annotations

import ctypes
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from . import llamacpp

# Quant types that ggml_quantize_chunk cannot produce directly from unscaled float weights.
SCALED_QUANT_TYPES = frozenset({"NVFP4", "F8_E4M3"})
UNSUPPORTED_QUANT_TYPES = SCALED_QUANT_TYPES | frozenset({"Q8_1", "Q8_K", "I8", "I16", "I32", "I64", "F64"})

# Matches src/llama-quant.cpp tensor_requires_imatrix() (token_embd / output exempt ONLY for soft-required types;
# hard-required types where ggml_quantize_requires_imatrix() is true are never exempt).
SOFT_IMATRIX_TYPES = frozenset({"IQ1_M", "IQ2_S", "IQ3_XXS"})
HARD_IMATRIX_TYPES = frozenset({"IQ1_S", "IQ2_XXS", "IQ2_XS"})
IMATRIX_REQUIRED_TYPES = HARD_IMATRIX_TYPES | SOFT_IMATRIX_TYPES

_TO_FLOAT_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)


# Keep in sync with `struct ggml_type_traits` in ggml/include/ggml.h at llamacpp.TAG.
class _GgmlTypeTraits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", ctypes.c_void_p),
        ("from_float_ref", ctypes.c_void_p),
    ]


class GgmlLib:
    """Thread-safe ctypes wrapper around llama.cpp's built `libggml-base` shared library."""

    def __init__(self, lib_path: Path):
        self.path = lib_path
        lib = ctypes.CDLL(str(lib_path))
        self._lib = lib

        lib.ggml_quantize_init.argtypes = [ctypes.c_int]
        lib.ggml_quantize_init.restype = None

        lib.ggml_quantize_requires_imatrix.argtypes = [ctypes.c_int]
        lib.ggml_quantize_requires_imatrix.restype = ctypes.c_bool

        lib.ggml_quantize_chunk.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.ggml_quantize_chunk.restype = ctypes.c_size_t

        lib.ggml_validate_row_data.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        lib.ggml_validate_row_data.restype = ctypes.c_bool

        lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
        lib.ggml_row_size.restype = ctypes.c_size_t

        lib.ggml_blck_size.argtypes = [ctypes.c_int]
        lib.ggml_blck_size.restype = ctypes.c_int64

        lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
        lib.ggml_get_type_traits.restype = ctypes.POINTER(_GgmlTypeTraits)

        lib.ggml_fp16_to_fp32_row.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
        lib.ggml_fp16_to_fp32_row.restype = None

        lib.ggml_bf16_to_fp32_row.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
        lib.ggml_bf16_to_fp32_row.restype = None

        self._verify_traits_abi()

    def _verify_traits_abi(self) -> None:
        """Fail loudly if an upstream `ggml_type_traits` struct change breaks our ctypes layout."""
        q8_id = 8  # GGML_TYPE_Q8_0 (enum id 8 after removed Q4_2/Q4_3 gaps)
        ptr = self._lib.ggml_get_type_traits(q8_id)
        if not ptr:
            raise SystemExit(f"gguf_splice: libggml_get_type_traits(Q8_0) returned NULL from {self.path}")
        tr = ptr.contents
        if (
            tr.type_name != b"q8_0"
            or tr.blck_size != 32
            or tr.type_size != 34
            or not tr.to_float
            or not tr.from_float_ref
        ):
            raise SystemExit(
                f"gguf_splice: _GgmlTypeTraits ABI mismatch against {self.path} "
                f"(got name={tr.type_name!r}, blck={tr.blck_size}, size={tr.type_size}); "
                f"update _GgmlTypeTraits for llama.cpp {llamacpp.TAG}"
            )
        # Behavioral check: dequantize a known 1-block Q8_0 buffer (d=fp16(1.0), qs=0..31) via to_float
        # so any field inserted before `to_float` (e.g. `needs_scale`) is caught immediately.
        block = np.float16(1.0).tobytes() + np.arange(32, dtype=np.int8).tobytes()
        out = np.empty(32, dtype=np.float32)
        buf = np.frombuffer(block, dtype=np.uint8)
        _TO_FLOAT_CB(tr.to_float)(
            ctypes.c_void_p(int(buf.ctypes.data)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64(32),
        )
        if not np.allclose(out, np.arange(32, dtype=np.float32), atol=1e-4):
            raise SystemExit(
                f"gguf_splice: _GgmlTypeTraits.to_float behavioral check failed against {self.path}; "
                f"update _GgmlTypeTraits for llama.cpp {llamacpp.TAG}"
            )

    def blck_size(self, qtype_id: int) -> int:
        return int(self._lib.ggml_blck_size(int(qtype_id)))

    def row_size(self, qtype_id: int, n_per_row: int) -> int:
        return int(self._lib.ggml_row_size(int(qtype_id), int(n_per_row)))

    def requires_imatrix_hard(self, qtype_id: int) -> bool:
        return bool(self._lib.ggml_quantize_requires_imatrix(int(qtype_id)))

    def quantize(
        self,
        arr: np.ndarray,
        qtype: Any,
        *,
        imatrix: np.ndarray | None = None,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Quantize a contiguous float32 tensor (row-major, `ne[0] == arr.shape[-1]`) to uint8 bytes."""
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.isfinite(f32).all():
            raise SystemExit("gguf_splice: refusing to quantize tensor containing NaN or Inf values")

        qtype_id = int(qtype)
        qname = qtype.name.upper()
        if qname in UNSUPPORTED_QUANT_TYPES:
            raise SystemExit(
                f"gguf_splice: cannot quantize tensor to unsupported type {qname} via libggml"
            )
        if self.requires_imatrix_hard(qtype_id) and imatrix is None:
            raise SystemExit(
                f"gguf_splice: {qname} strictly requires an importance matrix in libggml"
            )

        n_per_row = int(f32.shape[-1])
        nrows_total = int(f32.size // n_per_row)
        blck = self.blck_size(qtype_id)
        if blck > 1 and (n_per_row % blck != 0):
            raise SystemExit(
                f"gguf_splice: tensor ncols={n_per_row} is not divisible by block size {blck} for {qname}"
            )

        row_bytes = self.row_size(qtype_id, n_per_row)
        out = np.empty(nrows_total * row_bytes, dtype=np.uint8)
        self._lib.ggml_quantize_init(qtype_id)

        # Match llama-quant.cpp: for 3D/4D tensors [..., ne1, ne0], each outer slice has its own imatrix row.
        ne2 = int(math.prod(f32.shape[:-2])) if f32.ndim >= 3 else 1
        nrows_per_slice = nrows_total // ne2
        im_f32: np.ndarray | None = None
        if imatrix is not None:
            im_f32 = np.ascontiguousarray(imatrix, dtype=np.float32).reshape(-1)
            if im_f32.size not in (n_per_row, ne2 * n_per_row):
                raise SystemExit(
                    f"gguf_splice: imatrix size {im_f32.size} does not match tensor n_per_row={n_per_row} "
                    f"(slices={ne2})"
                )

        def _im_ptr_for_slice(slice_idx: int):
            if im_f32 is None:
                return None
            off = (slice_idx * n_per_row) if im_f32.size == ne2 * n_per_row else 0
            return im_f32[off:].ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        flat_src = f32.reshape(-1)
        src_ptr = flat_src.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        dst_base = int(out.ctypes.data)

        def _quant_range(slice_idx: int, start_row: int, count: int) -> None:
            im_ptr = _im_ptr_for_slice(slice_idx)
            written = self._lib.ggml_quantize_chunk(
                qtype_id,
                src_ptr,
                ctypes.c_void_p(dst_base),
                ctypes.c_int64(start_row * n_per_row),
                ctypes.c_int64(count),
                ctypes.c_int64(n_per_row),
                im_ptr,
            )
            expected = count * row_bytes
            if int(written) != expected:
                raise SystemExit(
                    f"gguf_splice: ggml_quantize_chunk({qname}) returned {int(written)} bytes, expected {expected}"
                )
            chunk_ptr = ctypes.c_void_p(dst_base + start_row * row_bytes)
            if not self._lib.ggml_validate_row_data(qtype_id, chunk_ptr, ctypes.c_size_t(expected)):
                raise SystemExit(f"gguf_splice: ggml_validate_row_data failed for {qname}")

        workers = n_threads if n_threads is not None else min(os.cpu_count() or 4, 16)
        tasks: list[tuple[int, int, int]] = []
        min_chunk_rows = max(1, (32 * 512 + n_per_row - 1) // n_per_row)
        for s in range(ne2):
            s_base = s * nrows_per_slice
            if workers <= 1 or nrows_per_slice <= min_chunk_rows:
                tasks.append((s, s_base, nrows_per_slice))
            else:
                step = max(min_chunk_rows, math.ceil(nrows_per_slice / workers))
                for off in range(0, nrows_per_slice, step):
                    tasks.append((s, s_base + off, min(step, nrows_per_slice - off)))

        if len(tasks) <= 1:
            for s, start_row, count in tasks:
                _quant_range(s, start_row, count)
        else:
            with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                futs = [pool.submit(_quant_range, s, sr, cnt) for s, sr, cnt in tasks]
                for fut in futs:
                    fut.result()

        return out

    def dequantize_prefix(self, raw: bytes, qtype: Any, n_elements: int) -> np.ndarray:
        """Dequantize the first `n_elements` (multiple of block size) of a ggml buffer into float32."""
        qtype_id = int(qtype)
        qname = qtype.name.upper()
        if qname == "F32":
            return np.frombuffer(raw[: n_elements * 4], dtype=np.float32).copy()
        out = np.empty(n_elements, dtype=np.float32)
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        buf = np.frombuffer(raw, dtype=np.uint8)
        raw_ptr = ctypes.c_void_p(int(buf.ctypes.data))
        if qname == "F16":
            self._lib.ggml_fp16_to_fp32_row(raw_ptr, out_ptr, ctypes.c_int64(n_elements))
            return out
        if qname == "BF16":
            self._lib.ggml_bf16_to_fp32_row(raw_ptr, out_ptr, ctypes.c_int64(n_elements))
            return out
        traits_ptr = self._lib.ggml_get_type_traits(qtype_id)
        if not traits_ptr or not traits_ptr.contents.to_float:
            raise SystemExit(f"gguf_splice: libggml has no dequantizer for {qname}")
        to_float = _TO_FLOAT_CB(traits_ptr.contents.to_float)
        to_float(raw_ptr, out_ptr, ctypes.c_int64(n_elements))
        return out


_GGML_LIB_LOCK = threading.Lock()
_GGML_LIB_CACHE: GgmlLib | None = None


def ggml_lib() -> GgmlLib:
    """Return the cached `GgmlLib` instance built from `llamacpp.ensure()`."""
    global _GGML_LIB_CACHE
    with _GGML_LIB_LOCK:
        if _GGML_LIB_CACHE is not None:
            return _GGML_LIB_CACHE
        root = llamacpp.ensure()
        candidates = (
            root / "build" / "bin" / "libggml-base.so",
            root / "build" / "bin" / "libggml-base.dylib",
            root / "build" / "ggml" / "src" / "libggml-base.so",
            root / "build" / "ggml" / "src" / "libggml-base.dylib",
        )
        for cand in candidates:
            if cand.is_file():
                _GGML_LIB_CACHE = GgmlLib(cand)
                return _GGML_LIB_CACHE
        raise SystemExit(f"gguf_splice: could not find libggml-base shared library under {root / 'build'}")


def load_imatrix(path: Path) -> dict[str, np.ndarray]:
    """Load per-tensor importance vectors (`in_sum2 / counts`) from a modern GGUF imatrix file."""
    if not path.is_file():
        raise SystemExit(f"--gguf-imatrix: file does not exist: {path}")
    reader = llamacpp._gguf_py().GGUFReader(str(path))
    sums_by_name: dict[str, np.ndarray] = {}
    counts_by_name: dict[str, np.ndarray] = {}
    for tensor in reader.tensors:
        if tensor.name.endswith(".in_sum2"):
            base = tensor.name[: -len(".in_sum2")]
            arr = np.asarray(tensor.data, dtype=np.float32).reshape(-1)
            if not np.isfinite(arr).all():
                raise SystemExit(f"--gguf-imatrix: non-finite values in {tensor.name}")
            sums_by_name[base] = arr
        elif tensor.name.endswith(".counts"):
            base = tensor.name[: -len(".counts")]
            counts_by_name[base] = np.asarray(tensor.data, dtype=np.float32).reshape(-1)

    if not sums_by_name:
        raise SystemExit(f"--gguf-imatrix: {path} contains no .in_sum2 tensors")

    values: dict[str, np.ndarray] = {}
    for name, sums in sums_by_name.items():
        counts = counts_by_name.get(name)
        if counts is None or counts.size == 0:
            continue
        ncounts = int(counts.size)
        if sums.size % ncounts != 0:
            raise SystemExit(
                f"--gguf-imatrix: incompatible sums ({sums.size}) and counts ({ncounts}) for {name}"
            )
        ne0 = sums.size // ncounts
        out = np.empty(sums.size, dtype=np.float32)
        for j in range(ncounts):
            c = float(counts[j])
            s0 = j * ne0
            # Modern GGUF imatrix format (quantize.cpp:259): zero count falls back to 1.0.
            out[s0 : s0 + ne0] = (sums[s0 : s0 + ne0] / c) if c > 0.0 else 1.0
        values[name] = out
    return values
