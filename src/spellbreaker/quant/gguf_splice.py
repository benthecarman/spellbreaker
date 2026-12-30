# SPDX-License-Identifier: MIT
"""Splice edited weights from a checkpoint directly into an existing donor GGUF.

Because uncensoring edits only a small subset of weights (typically attention
projections), every untouched tensor in a donor GGUF (routed MoE experts, dense
FFN, embeddings, norms, routers) can be stream-copied verbatim. Only the edited
tensors are converted through llama.cpp's own architecture converter and quantized
via libggml to match the donor's exact per-tensor types (or kept at >= Q8_0 when
`protect_edited=True`).

Supports both single-file and multi-shard (`-00001-of-0000N.gguf`) donor GGUFs.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import llamacpp, protect as protect_mod
from ._ggml import (
    IMATRIX_REQUIRED_TYPES,
    SCALED_QUANT_TYPES,
    UNSUPPORTED_QUANT_TYPES,
    GgmlLib,
    ggml_lib as _ggml_lib,
    load_imatrix,
)

__all__ = [
    "DonorGGUF",
    "DonorShard",
    "donor_label",
    "load_imatrix",
    "open_donor",
    "resolve_donor_shards",
    "resolve_target_types",
    "splice",
]

_SPLIT_SHARD_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_QUANT_LABEL_RE = re.compile(
    r"(?:^|[-_])((?:UD[-_])?(?:I?Q[1-8]_[A-Z0-9_]+|MXFP4(?:_MOE)?|TQ[12]_0|PTQ1_0|BF16|F16|F32))$",
    re.IGNORECASE,
)
_LAYER_IDX_RE = re.compile(r"^blk\.(\d+)\.")
_STREAM_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB streaming copy buffer
_GGUF_MAGIC = 0x46554747
_GGUF_STRING_TYPE = 8
_HEADER_SYNTHETIC_FIELDS = frozenset({"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"})
_HIGH_PRECISION_OR_Q6 = llamacpp.HIGH_PRECISION | {"Q6_K"}
_MIN_EDITED_SANITY_COSINE = 0.30
_TERNARY_OR_1BIT_TYPES = frozenset({"TQ1_0", "TQ2_0", "PTQ1_0", "Q1_0"})
_MAX_SPOTCHECK_FULL_ELEMS = 64_000_000  # avoid materializing multi-GB global tables when layer weights exist
_SPLICE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class DonorShard:
    path: Path
    version: int
    alignment: int
    reader: Any  # gguf.GGUFReader
    tensors: list[Any]  # list[gguf.ReaderTensor]


@dataclass(frozen=True)
class DonorGGUF:
    arch: str
    shards: list[DonorShard]
    tensor_index: dict[str, tuple[int, Any]]  # name -> (shard_idx, ReaderTensor)
    label: str

    def fingerprint(self) -> str:
        """Stable short hash of shard paths, sizes, and mtimes."""
        h = hashlib.sha256()
        for sh in self.shards:
            st = sh.path.stat()
            h.update(f"{sh.path.resolve()}:{st.st_size}:{st.st_mtime_ns}".encode())
        return h.hexdigest()[:16]


def _is_auxiliary_gguf(path: Path) -> bool:
    low = path.name.lower()
    return (
        low.startswith(("mmproj", "mtp-"))
        or "imatrix" in low
        or "-lora-" in low
        or low.endswith(".partial.gguf")
    )


def resolve_donor_shards(donor: Path) -> list[Path]:
    """Resolve a donor GGUF path (single file, any split shard, or directory) into ordered shard paths."""
    p = Path(donor)
    if not p.exists():
        raise SystemExit(f"--gguf-onto: donor path does not exist: {p}")

    if p.is_dir():
        candidates = sorted(f for f in p.glob("*.gguf") if f.is_file() and not _is_auxiliary_gguf(f))
        if not candidates:
            raise SystemExit(f"--gguf-onto: no model .gguf files found in directory {p}")
        split_groups: dict[str, list[Path]] = {}
        singles: list[Path] = []
        for f in candidates:
            m = _SPLIT_SHARD_RE.match(f.name)
            if m:
                split_groups.setdefault(m.group("prefix"), []).append(f)
            else:
                singles.append(f)
        if len(split_groups) == 1 and not singles:
            p = next(iter(split_groups.values()))[0]
        elif len(singles) == 1 and not split_groups:
            return singles
        else:
            names = [f.name for f in candidates[:6]]
            raise SystemExit(
                f"--gguf-onto: directory {p} contains multiple GGUF models ({names}); "
                "pass a specific .gguf file (or shard 00001 of a split set)"
            )

    if not p.is_file():
        raise SystemExit(f"--gguf-onto: donor path is not a file or directory: {p}")

    m = _SPLIT_SHARD_RE.match(p.name)
    if m:
        prefix = m.group("prefix")
        total = int(m.group("total"))
        if total < 1:
            raise SystemExit(f"--gguf-onto: invalid split count in filename {p.name}")
        shards = [p.with_name(f"{prefix}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]
        missing = [s.name for s in shards if not s.is_file()]
        if missing:
            raise SystemExit(
                f"--gguf-onto: split donor GGUF {p.name} is missing {len(missing)} shard(s): {missing[:4]}"
            )
        return shards

    gguf_py = llamacpp._gguf_py()
    reader = gguf_py.GGUFReader(str(p))
    split_count_f = reader.fields.get("split.count")
    if split_count_f is not None:
        sc = int(split_count_f.contents())
        if sc > 1:
            raise SystemExit(
                f"--gguf-onto: {p.name} declares split.count={sc} but does not match the "
                "standard '*-00001-of-0000N.gguf' shard naming convention"
            )
    return [p]


def donor_label(shards: list[Path]) -> str:
    """Derive a clean quant tag (e.g. 'UD-IQ4_XS', 'Q4_K_M') from donor shard filenames."""
    first = shards[0].name
    m = _SPLIT_SHARD_RE.match(first)
    base_stem = m.group("prefix") if m else shards[0].stem
    qm = _QUANT_LABEL_RE.search(base_stem)
    if qm:
        return re.sub(r"[^A-Za-z0-9_.-]", "_", qm.group(1))
    return re.sub(r"[^A-Za-z0-9_.-]", "_", base_stem)


def open_donor(donor: Path) -> DonorGGUF:
    """Inspect all shards of a donor GGUF and build a unified tensor index."""
    gguf_py = llamacpp._gguf_py()
    shard_paths = resolve_donor_shards(donor)
    shards: list[DonorShard] = []
    tensor_index: dict[str, tuple[int, Any]] = {}
    arch: str | None = None

    for idx, sp in enumerate(shard_paths):
        reader = gguf_py.GGUFReader(str(sp))
        if reader.byte_order == "S" or reader.endianess != gguf_py.GGUFEndian.LITTLE:
            raise SystemExit(f"--gguf-onto: big-endian donor GGUF {sp.name} is not supported")
        ver_field = reader.fields.get("GGUF.version")
        version = int(ver_field.contents()) if ver_field is not None else 3
        if idx == 0:
            arch_f = reader.fields.get("general.architecture")
            if arch_f is None:
                raise SystemExit(f"--gguf-onto: donor GGUF {sp.name} is missing general.architecture")
            arch_val = arch_f.contents()
            arch = arch_val if isinstance(arch_val, str) else bytes(arch_val).decode("utf-8")
        if len(shard_paths) > 1:
            sc_f = reader.fields.get("split.count")
            sn_f = reader.fields.get("split.no")
            if sc_f is not None and int(sc_f.contents()) != len(shard_paths):
                raise SystemExit(
                    f"--gguf-onto: shard {sp.name} reports split.count={int(sc_f.contents())}, "
                    f"expected {len(shard_paths)}"
                )
            if sn_f is not None and int(sn_f.contents()) != idx:
                raise SystemExit(
                    f"--gguf-onto: shard {sp.name} reports split.no={int(sn_f.contents())}, expected {idx}"
                )

        shards.append(DonorShard(
            path=sp,
            version=version,
            alignment=int(reader.alignment),
            reader=reader,
            tensors=list(reader.tensors),
        ))
        for rt in reader.tensors:
            if rt.name in tensor_index:
                raise SystemExit(f"--gguf-onto: duplicate tensor {rt.name!r} across donor shards")
            tensor_index[rt.name] = (idx, rt)

    if not arch or not tensor_index:
        raise SystemExit(f"--gguf-onto: donor GGUF {donor} contains no tensors")
    return DonorGGUF(
        arch=arch,
        shards=shards,
        tensor_index=tensor_index,
        label=donor_label(shard_paths),
    )


def _companion_scale_tensor(donor: DonorGGUF, tensor_name: str) -> str | None:
    """Return any external `.scale` or `.input_scale` companion tensor in `donor` for `tensor_name`."""
    stems = [tensor_name]
    if tensor_name.endswith(".weight"):
        stems.append(tensor_name[: -len(".weight")])
    for stem in stems:
        for suffix in (".scale", ".input_scale"):
            cand = stem + suffix
            if cand in donor.tensor_index:
                return cand
    return None


def _requires_imatrix(tensor_name: str, qtype: Any, ggml: GgmlLib) -> bool:
    if ggml.requires_imatrix_hard(int(qtype)):
        return True
    if tensor_name in ("token_embd.weight", "per_layer_token_embd.weight", "output.weight"):
        return False
    return qtype.name.upper() in IMATRIX_REQUIRED_TYPES


def _min_spotcheck_cosine(qtype_name: str) -> float:
    """Type-calibrated minimum cosine similarity for verifying donor base-model identity."""
    q = qtype_name.upper()
    if q in llamacpp.HIGH_PRECISION:
        return 0.9995
    if q == "Q6_K":
        return 0.998
    if q.startswith("Q5_"):
        return 0.995
    if q.startswith(("Q4_", "IQ4_")) or q == "MXFP4":
        return 0.985
    if q.startswith(("Q3_", "IQ3_")):
        return 0.93
    if q in _TERNARY_OR_1BIT_TYPES:
        return 0.55
    return 0.70


def _precision_rank(qtype_name: str) -> int:
    q = qtype_name.upper()
    if q in _HIGH_PRECISION_OR_Q6:
        return 0
    if q.startswith(("Q5_", "Q4_", "IQ4_")) or q == "MXFP4":
        return 1
    if q.startswith(("Q3_", "IQ3_")):
        return 2
    return 3


def _layer_sort_key(tensor_name: str) -> tuple[int, str]:
    m = _LAYER_IDX_RE.match(tensor_name)
    return (int(m.group(1)) if m else -1, tensor_name)


# ---------------------------------------------------------------------------
# Lazy conversion of ONLY edited tensors via llama.cpp's converter
# ---------------------------------------------------------------------------

def _collect_lazy_tags(obj: Any, seen: set[int], out: set[str], chunked_cls: type | None = None) -> None:
    """Walk a gguf LazyBase / LazyChunkedTensor graph to collect source-key tags without materializing."""
    oid = id(obj)
    if oid in seen:
        return
    seen.add(oid)
    tags = getattr(obj, "_sb_source_keys", None)
    if tags is not None:
        out.update(tags)
    args = getattr(obj, "_args", None)
    if args is not None:
        for item in args:
            _collect_lazy_tags(item, seen, out, chunked_cls)
    kwargs = getattr(obj, "_kwargs", None)
    if isinstance(kwargs, dict):
        for item in kwargs.values():
            _collect_lazy_tags(item, seen, out, chunked_cls)
    if chunked_cls is not None and isinstance(obj, chunked_cls):
        for fn in getattr(obj, "_chunks", ()):
            for cell in getattr(fn, "__closure__", None) or ():
                try:
                    val = cell.cell_contents
                except ValueError:
                    continue
                _collect_lazy_tags(val, seen, out, chunked_cls)
            for arg in getattr(fn, "args", ()) or ():
                _collect_lazy_tags(arg, seen, out, chunked_cls)
            kw = getattr(fn, "keywords", None)
            if isinstance(kw, dict):
                for val in kw.values():
                    _collect_lazy_tags(val, seen, out, chunked_cls)
    elif args is None and isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_lazy_tags(item, seen, out, chunked_cls)


def _select_converter_class(checkpoint: Path, donor: DonorGGUF) -> tuple[type, bool, bool]:
    """Build a scoped llama.cpp `ModelBase` subclass matching `checkpoint` and `donor`."""
    llama_root = llamacpp.ensure()
    if str(llama_root) not in sys.path:
        sys.path.append(str(llama_root))
    llamacpp._gguf_py()  # ensure gguf-py is on sys.path

    import conversion

    is_mistral = llamacpp._is_mistral_consolidated(checkpoint)
    if is_mistral:
        llamacpp._require_mistral_common(checkpoint)
    hparams = conversion.ModelBase.load_hparams(checkpoint, is_mistral)
    if not is_mistral:
        arch = conversion.get_model_architecture(hparams, conversion.ModelType.TEXT)
        model_class = conversion.get_model_class(arch, mmproj=False)
    elif hparams.get("gdp") is not None and hparams.get("hybrid_layer_pattern"):
        from conversion.nemochonk import NemoChonkModel

        model_class = NemoChonkModel
    elif hparams.get("moe") is not None and hparams.get("dsa") is not None:
        from conversion.mistral4 import MistralLarge4Model

        model_class = MistralLarge4Model
    elif hparams.get("moe") is not None:
        from conversion.mistral import MistralMoeModel

        model_class = MistralMoeModel
    else:
        from conversion.mistral import MistralModel

        model_class = MistralModel

    donor_has_mtp = any(
        n.startswith(("mtp.", "nextn.")) or ".nextn." in n for n in donor.tensor_index
    )
    # Always subclass (with model_arch in __dict__ for TextModel.__init_subclass__) so we:
    # 1) never mutate llama.cpp's global class attributes for MTP flags, and
    # 2) disable architecture-specific tensor_force_quant() overrides (e.g. DeepSeek-V4 Q8_0/BF16)
    #    so ALL_F32 always yields true floating-point tensors for splicing.
    sub_attrs: dict[str, Any] = {
        "model_arch": model_class.model_arch,
        "tensor_force_quant": lambda self, *args, **kwargs: False,
    }
    if getattr(model_class, "supports_mtp_export", False):
        sub_attrs["no_mtp"] = not donor_has_mtp
        sub_attrs["mtp_only"] = False
    scoped_class = type(f"_Scoped_{model_class.__name__}", (model_class,), sub_attrs)

    fuse_qkv = any(".attn_qkv." in n for n in donor.tensor_index) and not any(
        ".attn_q." in n for n in donor.tensor_index
    )
    fuse_gate_up_exps = any(".ffn_gate_up_exps." in n for n in donor.tensor_index) and not any(
        ".ffn_gate_exps." in n for n in donor.tensor_index
    )
    return scoped_class, fuse_qkv, fuse_gate_up_exps


def _is_streamed_tensor(tensor_obj: Any, gguf_py: Any) -> bool:
    """True for converter outputs (e.g. Engram `_StreamedBytes`) that only implement `tofile()`."""
    chunked_cls = getattr(gguf_py, "LazyChunkedTensor", None)
    allowed: tuple[type, ...] = (np.ndarray, gguf_py.LazyNumpyTensor) + (
        (chunked_cls,) if chunked_cls is not None else ()
    )
    return hasattr(tensor_obj, "tofile") and not isinstance(tensor_obj, allowed)


def _materialize_lazy_f32(
    gname: str,
    tinfo: Any,
    donor_shape: tuple[int, ...],
    ggml: GgmlLib,
) -> np.ndarray:
    """Materialize a converter `TensorInfo` into contiguous float32 matching `donor_shape`."""
    gguf_py = llamacpp._gguf_py()
    tensor_obj = tinfo.tensor
    t_dtype = tinfo.dtype
    t_dtype_name = t_dtype.name.upper()

    if isinstance(tensor_obj, gguf_py.LazyNumpyTensor):
        arr = gguf_py.LazyNumpyTensor.to_eager(tensor_obj)
    elif isinstance(tensor_obj, gguf_py.LazyChunkedTensor):
        arr = np.concatenate([chunk() for chunk in tensor_obj._chunks], axis=0)
    elif _is_streamed_tensor(tensor_obj, gguf_py):
        raise SystemExit(
            f"--gguf-onto: tensor {gname!r} uses streamed converter output ({type(tensor_obj).__name__}) "
            "which cannot be materialized into float32"
        )
    else:
        arr = np.asarray(tensor_obj)

    expected_py_shape = tuple(reversed(donor_shape))
    expected_elems = int(math.prod(expected_py_shape))

    if t_dtype_name in ("F32", "F16"):
        if arr.dtype == np.uint8:
            raise SystemExit(
                f"--gguf-onto: converter returned packed uint8 bytes for {gname!r} despite dtype {t_dtype_name}"
            )
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
    elif t_dtype_name in UNSUPPORTED_QUANT_TYPES:
        raise SystemExit(
            f"--gguf-onto: converter produced unsupported dtype {t_dtype_name} for {gname!r}"
        )
    else:
        # Fallback if a custom converter explicitly bypassed tensor_force_quant() (e.g. BF16/Q8_0).
        raw = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
        f32 = ggml.dequantize_prefix(raw, t_dtype, expected_elems).reshape(expected_py_shape)

    if llamacpp._norm_shape(reversed(f32.shape)) != llamacpp._norm_shape(donor_shape) or f32.size != expected_elems:
        raise SystemExit(
            f"--gguf-onto: materialized shape mismatch for {gname!r}: got {tuple(f32.shape)}, "
            f"expected {expected_py_shape} (donor ggml shape={donor_shape})"
        )
    if tuple(f32.shape) != expected_py_shape:
        f32 = f32.reshape(expected_py_shape)
    return np.ascontiguousarray(f32, dtype=np.float32)


def _prepare_lazy_graph(
    checkpoint: Path,
    donor: DonorGGUF,
    edited_keys: list[str],
    *,
    spot_check_count: int = 2,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Run llama.cpp's lazy converter to trace edited GGUF tensors and select spot-check tensors.

    Returns `(writer_tensors, edited_gguf_names, spot_names)` without materializing tensor data.
    Untouched routed-expert shards are never read from disk.
    """
    gguf_py = llamacpp._gguf_py()
    model_class, fuse_qkv, fuse_gate_up_exps = _select_converter_class(checkpoint, donor)

    model_instance = model_class(
        checkpoint,
        gguf_py.LlamaFileType.ALL_F32,
        Path(os.devnull),
        eager=False,
        dry_run=True,
        fuse_qkv=fuse_qkv,
        fuse_gate_up_exps=fuse_gate_up_exps,
    )

    conv_arch = str(model_instance.gguf_writer.arch)
    if conv_arch != donor.arch:
        raise SystemExit(
            f"--gguf-onto: architecture mismatch: checkpoint converts as {conv_arch!r}, "
            f"but donor GGUF is {donor.arch!r}"
        )

    # Tag every lazy source tensor with all matching original checkpoint keys so provenance
    # survives QKV fusion, MLA splitting, RoPE permutations, and key-collapsing filters.
    filtered_to_orig: dict[str, set[str]] = {}
    for orig_name, filt_name in getattr(model_instance, "_source_tensor_names", {}).items():
        if filt_name is not None:
            filtered_to_orig.setdefault(filt_name, set()).add(orig_name)

    edited_set = set(edited_keys)
    for filt_name, orig_gen in list(model_instance.model_tensors.items()):
        orig_names = filtered_to_orig.get(filt_name, {filt_name})
        hits = tuple(sorted(orig_names & edited_set))
        if not hits:
            continue

        def _tagged(gen=orig_gen, keys=hits):
            t = gen()
            t._sb_source_keys = keys
            return t

        model_instance.model_tensors[filt_name] = _tagged

    model_instance.prepare_tensors()

    writer_tensors = model_instance.gguf_writer.tensors[0]
    chunked_cls = getattr(gguf_py, "LazyChunkedTensor", None)
    edited_gguf_names: list[str] = []
    matched_source_keys: set[str] = set()
    for gname, tinfo in writer_tensors.items():
        tags: set[str] = set()
        _collect_lazy_tags(tinfo.tensor, set(), tags, chunked_cls)
        if tags:
            edited_gguf_names.append(gname)
            matched_source_keys.update(tags)

    # Verify every text-model edited key mapped to at least one GGUF tensor.
    src_map = getattr(model_instance, "_source_tensor_names", {})
    skipped_non_text = [k for k in edited_keys if k not in matched_source_keys and src_map.get(k, k) is None]
    if skipped_non_text:
        print(
            f"--gguf-onto note: skipped {len(skipped_non_text)} edited non-text/MTP weight(s) "
            f"absent from this text GGUF (e.g. {skipped_non_text[:2]})",
            flush=True,
        )
    unmapped_text = [
        k for k in edited_keys
        if k not in matched_source_keys and src_map.get(k, k) is not None
    ]
    if unmapped_text:
        hint = (
            " (NVFP4-packed source checkpoints cannot be lazily traced; pass a BF16/FP16 checkpoint)"
            if getattr(model_instance, "_is_nvfp4", False)
            else ""
        )
        raise SystemExit(
            f"--gguf-onto: {len(unmapped_text)} edited checkpoint weight(s) did not map to any "
            f"GGUF tensor (e.g. {unmapped_text[:3]}){hint}"
        )
    if not edited_gguf_names:
        raise SystemExit("--gguf-onto: no edited text-model GGUF tensors were found to splice")

    # Validate every edited GGUF tensor exists in the donor with matching shape.
    missing_in_donor = [n for n in edited_gguf_names if n not in donor.tensor_index]
    if missing_in_donor:
        raise SystemExit(
            f"--gguf-onto: {len(missing_in_donor)} edited GGUF tensor(s) are missing from donor "
            f"GGUF (e.g. {missing_in_donor[:3]})"
        )
    for gname in edited_gguf_names:
        tinfo = writer_tensors[gname]
        _, donor_rt = donor.tensor_index[gname]
        conv_ggml_shape = llamacpp._norm_shape(reversed(tinfo.shape))
        donor_shape = llamacpp._norm_shape(donor_rt.shape)
        if conv_ggml_shape != donor_shape:
            raise SystemExit(
                f"--gguf-onto: shape mismatch for {gname}: checkpoint={conv_ggml_shape} "
                f"vs donor={donor_shape}"
            )

    # Select untouched tensors spanning early and late layers to verify donor base-model identity.
    # Skip non-materializable streamed tensors (e.g. Engram PLE) and prefer regular blk.N layer
    # matrices over giant global/chunked tables (e.g. token_embd / Qwen4 PLE) so spot-checking stays O(MB).
    edited_name_set = set(edited_gguf_names)
    spot_2d: list[tuple[int, int, int, int, int, tuple[int, str], str]] = []
    spot_1d: list[tuple[int, tuple[int, str], str]] = []
    for gname, tinfo in writer_tensors.items():
        if gname in edited_name_set or gname not in donor.tensor_index:
            continue
        if _is_streamed_tensor(tinfo.tensor, gguf_py):
            continue
        _, donor_rt = donor.tensor_index[gname]
        d_tname = donor_rt.tensor_type.name.upper()
        if d_tname in UNSUPPORTED_QUANT_TYPES or _companion_scale_tensor(donor, gname) is not None:
            continue
        if llamacpp._norm_shape(reversed(tinfo.shape)) != llamacpp._norm_shape(donor_rt.shape):
            continue
        elems = int(math.prod(tinfo.shape))
        is_global = 0 if _LAYER_IDX_RE.match(gname) else 1
        if len(tinfo.shape) == 2 and elems >= 256:
            is_chunked = 1 if (chunked_cls is not None and isinstance(tinfo.tensor, chunked_cls)) else 0
            is_huge = 1 if elems > _MAX_SPOTCHECK_FULL_ELEMS else 0
            is_expert = 1 if llamacpp.is_routed_expert_tensor(gname) else 0
            spot_2d.append((
                is_chunked, is_huge, is_global, _precision_rank(d_tname), is_expert, _layer_sort_key(gname), gname
            ))
        elif len(tinfo.shape) == 1 and elems >= 64 and d_tname in llamacpp.HIGH_PRECISION:
            spot_1d.append((is_global, _layer_sort_key(gname), gname))

    spot_names: list[str] = []
    if spot_2d:
        spot_2d.sort()
        best_tier = spot_2d[0][:5]
        same_tier = [row for row in spot_2d if row[:5] == best_tier]
        if len(same_tier) >= 2 and spot_check_count >= 2:
            spot_names.append(same_tier[0][-1])
            spot_names.append(same_tier[-1][-1])
        for row in spot_2d:
            if len(spot_names) >= spot_check_count:
                break
            if row[-1] not in spot_names:
                spot_names.append(row[-1])
    elif spot_1d:
        spot_1d.sort()
        spot_names.append(spot_1d[0][-1])
        if len(spot_1d) >= 2 and spot_check_count >= 2:
            spot_names.append(spot_1d[-1][-1])

    return writer_tensors, edited_gguf_names, spot_names


def _sample_donor_cosine(
    donor: DonorGGUF,
    name: str,
    ref_arr: np.ndarray,
    ggml: GgmlLib,
    *,
    max_elems: int = 1_048_576,
) -> tuple[float, str] | None:
    """Compute cosine similarity between a prefix of `ref_arr` and the donor tensor."""
    shard_idx, rt = donor.tensor_index[name]
    shard = donor.shards[shard_idx]
    qtype = rt.tensor_type
    blck = max(1, ggml.blck_size(int(qtype)))
    n_per_row = int(ref_arr.shape[-1])
    nrows_total = int(ref_arr.size // n_per_row)
    sample_rows = max(1, min(nrows_total, max_elems // n_per_row))
    n_elems = sample_rows * n_per_row
    if n_elems % blck != 0:
        return None
    row_bytes = ggml.row_size(int(qtype), n_per_row)
    need_bytes = sample_rows * row_bytes
    with open(shard.path, "rb") as f:
        f.seek(int(rt.data_offset))
        raw = f.read(need_bytes)
    if len(raw) != need_bytes:
        raise SystemExit(f"--gguf-onto: truncated read on donor tensor {name} in {shard.path.name}")
    donor_f32 = ggml.dequantize_prefix(raw, qtype, n_elems)
    ref_flat = ref_arr.reshape(-1)[:n_elems].astype(np.float64, copy=False)
    don_flat = donor_f32.astype(np.float64, copy=False)
    ref_norm = float(np.linalg.norm(ref_flat))
    don_norm = float(np.linalg.norm(don_flat))
    denom = ref_norm * don_norm
    if denom == 0.0:
        cos = 1.0 if float(np.linalg.norm(ref_flat - don_flat)) == 0.0 else 0.0
    else:
        cos = float(np.dot(ref_flat, don_flat) / denom)
    return cos, qtype.name.upper()


def _verify_donor_base_identity(
    donor: DonorGGUF,
    writer_tensors: dict[str, Any],
    spot_names: list[str],
    ggml: GgmlLib,
) -> dict[str, float]:
    """Verify unmodified donor tensors match the checkpoint's unmodified tensors via cosine similarity."""
    cosines: dict[str, float] = {}
    for name in spot_names:
        _, rt = donor.tensor_index[name]
        tinfo = writer_tensors[name]
        ref_arr = _materialize_lazy_f32(name, tinfo, tuple(int(d) for d in rt.shape), ggml)
        # Drop lazy node reference immediately because LazyBase.to_eager() caches `_data` on the node.
        tinfo.tensor = None
        res = _sample_donor_cosine(donor, name, ref_arr, ggml)
        del ref_arr
        if res is None:
            continue
        cos, qname = res
        cosines[name] = cos
        req_cos = _min_spotcheck_cosine(qname)
        if not math.isfinite(cos) or cos < req_cos:
            raise SystemExit(
                f"--gguf-onto: base-model verification failed on untouched tensor {name!r} "
                f"(cosine={cos:.5f} < {req_cos:.4f}, type={qname}); donor GGUF appears to be "
                "from a different base model or checkpoint revision"
            )
    if not cosines:
        raise SystemExit(
            "--gguf-onto: base-model verification could not check any untouched donor tensor "
            "(no eligible unscaled untouched tensors found)"
        )
    return cosines


# ---------------------------------------------------------------------------
# Target type resolution & streaming GGUF shard rewriter
# ---------------------------------------------------------------------------

def resolve_target_types(
    donor: DonorGGUF,
    edited_shapes: dict[str, tuple[int, ...]],
    *,
    ggml: GgmlLib | None = None,
    protect_edited: bool = False,
    allow_protect_experts: bool = False,
    imatrix_map: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, Any], dict[str, tuple[str, str]]]:
    """Decide target `GGMLQuantizationType` for each edited tensor.

    `edited_shapes` maps GGUF tensor name -> numpy row-major shape (`shape[-1] == ne[0]`).
    Returns `(target_types, promoted)` where `promoted` maps tensor_name -> (donor_type, target_type)
    for tensors upgraded by `protect_edited`.
    """
    gguf_py = llamacpp._gguf_py()
    lib = ggml if ggml is not None else _ggml_lib()
    if protect_edited and not allow_protect_experts:
        expert_hits = [n for n in edited_shapes if llamacpp.is_routed_expert_tensor(n)]
        if expert_hits:
            raise SystemExit(
                f"--gguf-onto + --protect-edited matched {len(expert_hits)} MoE routed-expert "
                f"tensors (e.g. {expert_hits[:3]}), which would promote entire expert layers to Q8_0; "
                "pass --allow-protect-experts to opt in"
            )

    target_types: dict[str, Any] = {}
    promoted: dict[str, tuple[str, str]] = {}
    missing_im: list[str] = []
    sub_q6_matched: list[str] = []

    for name, shape in edited_shapes.items():
        _, donor_rt = donor.tensor_index[name]
        donor_qtype = donor_rt.tensor_type
        donor_name = donor_qtype.name.upper()
        companion_scale = _companion_scale_tensor(donor, name)

        if donor_name in SCALED_QUANT_TYPES or companion_scale is not None:
            detail = f"type={donor_name}"
            if companion_scale is not None:
                detail += f", companion={companion_scale!r}"
            raise SystemExit(
                f"--gguf-onto: edited tensor {name!r} uses externally scaled donor storage ({detail}); "
                "replacing it would leave companion scale tensors that mis-scale weights in llama.cpp. "
                "Use a donor GGUF whose edited tensors are not NVFP4/FP8-scaled"
            )

        if protect_edited:
            if donor_name in llamacpp.HIGH_PRECISION:
                # Never downgrade BF16/F16/F32 (or already-Q8_0) tensors.
                target_qtype = donor_qtype
            else:
                n_per_row = int(shape[-1])
                target_qtype = (
                    gguf_py.GGMLQuantizationType.Q8_0
                    if (n_per_row % 32 == 0)
                    else gguf_py.GGMLQuantizationType.BF16
                )
                promoted[name] = (donor_name, target_qtype.name.upper())
        else:
            target_qtype = donor_qtype
            if donor_name not in _HIGH_PRECISION_OR_Q6:
                sub_q6_matched.append(f"{name}={donor_name}")

        tname = target_qtype.name.upper()
        if tname in UNSUPPORTED_QUANT_TYPES:
            raise SystemExit(
                f"--gguf-onto: edited tensor {name!r} has donor type {tname}, which cannot be "
                "quantized directly from float weights via libggml"
            )
        if _requires_imatrix(name, target_qtype, lib) and (imatrix_map is None or name not in imatrix_map):
            missing_im.append(f"{name}({tname})")
        target_types[name] = target_qtype

    if missing_im:
        raise SystemExit(
            f"--gguf-onto: {len(missing_im)} edited tensor(s) require an importance matrix "
            f"(e.g. {missing_im[:3]}); pass --gguf-imatrix <imatrix.gguf> or pass --protect-edited "
            "to keep edited tensors at Q8_0"
        )

    if promoted:
        summary = Counter(f"{src}->{dst}" for src, dst in promoted.values())
        summary_str = ", ".join(f"{k} x{v}" for k, v in sorted(summary.items()))
        print(
            f"--gguf-onto + --protect-edited warning: promoted {len(promoted)} edited tensors above "
            f"donor types ({summary_str}); this diverges from the donor GGUF and may break strict "
            "loaders like Gufo",
            flush=True,
        )
    elif sub_q6_matched:
        print(
            f"--gguf-onto note: {len(sub_q6_matched)} edited tensors quantized below Q6_K to match "
            f"donor (e.g. {sub_q6_matched[:3]}); verify refusal rate or pass --protect-edited to "
            "keep them at Q8_0",
            flush=True,
        )

    return target_types, promoted


def _pack_gguf_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv_string(key: str, value: str) -> bytes:
    return _pack_gguf_string(key) + struct.pack("<I", _GGUF_STRING_TYPE) + _pack_gguf_string(value)


def _pad_to(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _write_zeros(fp, count: int) -> None:
    if count <= 0:
        return
    zero_buf = b"\x00" * min(count, 8192)
    rem = count
    while rem > 0:
        n = min(rem, len(zero_buf))
        fp.write(zero_buf[:n])
        rem -= n


def _copy_range(src_fp, dst_fp, offset: int, nbytes: int) -> None:
    src_fp.seek(offset)
    rem = nbytes
    while rem > 0:
        chunk = src_fp.read(min(rem, _STREAM_CHUNK_BYTES))
        if not chunk:
            raise SystemExit(f"gguf_splice: unexpected EOF while copying donor shard at offset {offset}")
        dst_fp.write(chunk)
        rem -= len(chunk)


def _write_partial_shard(
    shard: DonorShard,
    partial_path: Path,
    replacements: dict[str, tuple[Any, np.ndarray]],
    *,
    kv_string_overrides: dict[str, str] | None = None,
    add_missing_kv: bool = True,
    verify: bool = True,
) -> dict[str, str]:
    """Stream-rewrite one donor GGUF shard to `partial_path` and optionally verify it.

    Returns `expected_types` mapping tensor name -> upper-case type name for this shard.
    """
    overrides = dict(kv_string_overrides or {})
    alignment = shard.alignment

    # Preserve raw bytes for untouched KV entries so every GGUF type/array stays exact.
    kv_blobs: list[bytes] = []
    seen_keys: set[str] = set()
    data_mm = shard.reader.data
    for key, field in shard.reader.fields.items():
        if key in _HEADER_SYNTHETIC_FIELDS:
            continue
        seen_keys.add(key)
        if key in overrides:
            kv_blobs.append(_pack_kv_string(key, overrides[key]))
        else:
            size = sum(int(part.nbytes) for part in field.parts)
            kv_blobs.append(bytes(data_mm[field.offset : field.offset + size]))
    if add_missing_kv:
        for key, val in overrides.items():
            if key not in seen_keys:
                kv_blobs.append(_pack_kv_string(key, val))

    # Build tensor info table in exact donor order.
    ti_buf = bytearray()
    rel_offset = 0
    expected_types: dict[str, str] = {}
    for rt in shard.tensors:
        if rt.name in replacements:
            qtype, payload = replacements[rt.name]
            nbytes = int(payload.nbytes)
        else:
            qtype = rt.tensor_type
            nbytes = int(rt.n_bytes)
        expected_types[rt.name] = qtype.name.upper()
        ti_buf += _pack_gguf_string(rt.name)
        dims = [int(d) for d in rt.shape]
        ti_buf += struct.pack("<I", len(dims))
        for d in dims:
            ti_buf += struct.pack("<Q", d)
        ti_buf += struct.pack("<I", int(qtype))
        ti_buf += struct.pack("<Q", rel_offset)
        rel_offset += _pad_to(nbytes, alignment)

    partial_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path.unlink(missing_ok=True)
    with open(shard.path, "rb") as src_fp, open(partial_path, "wb") as dst_fp:
        dst_fp.write(struct.pack("<IIQQ", _GGUF_MAGIC, shard.version, len(shard.tensors), len(kv_blobs)))
        for blob in kv_blobs:
            dst_fp.write(blob)
        dst_fp.write(ti_buf)
        pos = dst_fp.tell()
        _write_zeros(dst_fp, _pad_to(pos, alignment) - pos)

        for rt in shard.tensors:
            if rt.name in replacements:
                _, payload = replacements[rt.name]
                dst_fp.write(memoryview(payload))
                nbytes = int(payload.nbytes)
            else:
                nbytes = int(rt.n_bytes)
                _copy_range(src_fp, dst_fp, int(rt.data_offset), nbytes)
            _write_zeros(dst_fp, _pad_to(nbytes, alignment) - nbytes)

    if verify:
        llamacpp.verify_gguf(partial_path, ref_gguf=shard.path, expected_types=expected_types)
    return expected_types


def _output_shard_paths(out_dir: Path, stem: str, label: str, n_shards: int) -> list[Path]:
    if n_shards == 1:
        return [out_dir / f"{stem}-{label}.gguf"]
    return [
        out_dir / f"{stem}-{label}-{i:05d}-of-{n_shards:05d}.gguf"
        for i in range(1, n_shards + 1)
    ]


def _build_result(
    out_shards: list[Path],
    label: str,
    spliced_tensors: list[str],
    promoted_tensors: dict[str, Any],
    spot_check_cosines: dict[str, float],
    *,
    cached: bool,
) -> dict[str, Any]:
    return {
        "first_shard": out_shards[0],
        "shards": out_shards,
        "label": label,
        "spliced_tensors": spliced_tensors,
        "promoted_tensors": promoted_tensors,
        "spot_check_cosines": spot_check_cosines,
        "cached": cached,
    }


def splice(
    checkpoint: Path,
    donor: Path | DonorGGUF,
    out_dir: Path,
    stem: str,
    *,
    base: str | None = None,
    edited: list[str] | None = None,
    protect_edited: bool = False,
    allow_protect_experts: bool = False,
    imatrix_path: Path | None = None,
    verify: bool = True,
    verify_smoke: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Splice edited weights of `checkpoint` directly into `donor` GGUF shard(s) under `out_dir`.

    Returns a summary dict with `first_shard` (Path to pass to `llama-server`), `shards`,
    `label`, `spliced_tensors`, `promoted_tensors`, `spot_check_cosines`, and `cached`.
    """
    donor_gguf = donor if isinstance(donor, DonorGGUF) else open_donor(donor)
    label = donor_gguf.label
    out_shards = _output_shard_paths(out_dir, stem, label, len(donor_gguf.shards))

    # Refuse overwriting donor shards in place.
    overlap = {s.path.resolve() for s in donor_gguf.shards} & {p.resolve() for p in out_shards}
    if overlap:
        raise SystemExit(
            f"--gguf-onto: output path overlaps donor shard(s): {sorted(str(p) for p in overlap)}"
        )

    # Validate imatrix existence before checking cache so a missing file never silently hits cache.
    if imatrix_path is not None and not imatrix_path.is_file():
        raise SystemExit(f"--gguf-imatrix: file does not exist: {imatrix_path}")

    edited_keys = (
        list(edited)
        if edited is not None
        else protect_mod.edited(checkpoint, base, include_all_tensors=True, log_prefix="--gguf-onto")
    )
    if not edited_keys:
        raise SystemExit("--gguf-onto: no edited weights found between checkpoint and base")

    manifest_path = out_dir / f"{stem}-{label}-splice-manifest.json"
    manifest: dict[str, Any] = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    im_fp = (
        f"{imatrix_path.resolve()}:{imatrix_path.stat().st_size}:{imatrix_path.stat().st_mtime_ns}"
        if imatrix_path is not None
        else None
    )
    sig = llamacpp._manifest_sig({
        "splice_schema": _SPLICE_SCHEMA_VERSION,
        "tag": llamacpp.TAG,
        "checkpoint": llamacpp._checkpoint_fingerprint(checkpoint),
        "donor": donor_gguf.fingerprint(),
        "edited": sorted(edited_keys),
        "protect_edited": protect_edited,
        "allow_protect_experts": allow_protect_experts,
        "imatrix": im_fp,
    })

    shard_sizes = manifest.get("shard_sizes")
    cached_ok = (
        not overwrite
        and manifest.get("complete") is True
        and manifest.get("sig") == sig
        and all(p.is_file() for p in out_shards)
        and isinstance(shard_sizes, list)
        and len(shard_sizes) == len(out_shards)
        and all(p.stat().st_size == sz for p, sz in zip(out_shards, shard_sizes))
    )
    if cached_ok:
        manifest_dirty = False
        if verify and not manifest.get("verify"):
            stored_expected = manifest.get("expected_types")
            for idx, (shard, out_path) in enumerate(zip(donor_gguf.shards, out_shards)):
                exp = (
                    stored_expected[idx]
                    if isinstance(stored_expected, list) and idx < len(stored_expected)
                    else None
                )
                llamacpp.verify_gguf(out_path, ref_gguf=shard.path, expected_types=exp)
            manifest["verify"] = True
            manifest_dirty = True
        if verify_smoke and not manifest.get("verify_smoke"):
            llamacpp.smoke_check(out_shards[0], out_dir / "llama.cpp.log", checkpoint=checkpoint)
            manifest["verify_smoke"] = True
            manifest_dirty = True
        if manifest_dirty:
            llamacpp._write_manifest(manifest_path, manifest)
        return _build_result(
            out_shards,
            label,
            manifest.get("spliced_tensors", []),
            manifest.get("promoted_tensors", {}),
            manifest.get("spot_check_cosines", {}),
            cached=True,
        )

    imatrix_map = load_imatrix(imatrix_path) if imatrix_path is not None else None
    ggml = _ggml_lib()

    import torch

    with torch.inference_mode():
        writer_tensors, edited_gguf_names, spot_names = _prepare_lazy_graph(
            checkpoint, donor_gguf, edited_keys
        )
        edited_shapes = {
            gname: tuple(int(d) for d in writer_tensors[gname].shape)
            for gname in edited_gguf_names
        }
        target_types, promoted = resolve_target_types(
            donor_gguf,
            edited_shapes,
            ggml=ggml,
            protect_edited=protect_edited,
            allow_protect_experts=allow_protect_experts,
            imatrix_map=imatrix_map,
        )
        spot_cosines = _verify_donor_base_identity(donor_gguf, writer_tensors, spot_names, ggml)

        print(
            f"--gguf-onto: splicing {len(edited_gguf_names)} edited tensors into "
            f"{len(donor_gguf.shards)} donor shard(s) ({label}; base spot-check "
            f"min cosine={min(spot_cosines.values()):.5f})",
            flush=True,
        )

        # Stream-materialize and quantize one edited tensor at a time so only one FP32 weight
        # resides in RAM at once, checking loose edited-vs-donor cosine to catch layout drift.
        by_shard: list[dict[str, tuple[Any, np.ndarray]]] = [{} for _ in donor_gguf.shards]
        for gname in edited_gguf_names:
            shard_idx, donor_rt = donor_gguf.tensor_index[gname]
            donor_shape = tuple(int(d) for d in donor_rt.shape)
            tinfo = writer_tensors[gname]
            arr = _materialize_lazy_f32(gname, tinfo, donor_shape, ggml)
            # Clear the lazy graph node immediately because LazyBase.to_eager() caches `_data`.
            tinfo.tensor = None
            if arr.ndim >= 2 and arr.size >= 256:
                sanity = _sample_donor_cosine(donor_gguf, gname, arr, ggml)
                if sanity is not None:
                    cos, d_qname = sanity
                    if not math.isfinite(cos) or cos < _MIN_EDITED_SANITY_COSINE:
                        raise SystemExit(
                            f"--gguf-onto: edited tensor {gname!r} has unexpectedly low cosine "
                            f"against donor ({cos:.4f} < {_MIN_EDITED_SANITY_COSINE:.2f}, donor={d_qname}); "
                            "converter layout or RoPE permutation may not match the donor GGUF"
                        )
            qtype = target_types[gname]
            im_vec = imatrix_map.get(gname) if imatrix_map is not None else None
            payload = ggml.quantize(arr, qtype, imatrix=im_vec)
            del arr
            by_shard[shard_idx][gname] = (qtype, payload)
        del writer_tensors

    # Phase 1: stream-write and verify ALL partial shards before touching existing outputs or manifest.
    kv_overrides = {"general.name": stem, "general.quantized_by": "spellbreaker"}
    partials = [llamacpp._partial_gguf(p) for p in out_shards]
    shard_expected_types: list[dict[str, str]] = []
    try:
        for idx, (shard, partial, repls) in enumerate(zip(donor_gguf.shards, partials, by_shard)):
            exp = _write_partial_shard(
                shard,
                partial,
                repls,
                kv_string_overrides=kv_overrides,
                add_missing_kv=(idx == 0),
                verify=verify,
            )
            shard_expected_types.append(exp)

        # Single-shard smoke check runs before publishing so a failure keeps prior outputs intact.
        if verify_smoke and len(partials) == 1:
            llamacpp.smoke_check(partials[0], out_dir / "llama.cpp.log", checkpoint=checkpoint)
    except BaseException:
        for partial in partials:
            partial.unlink(missing_ok=True)
        raise

    # Phase 2: invalidate any old manifest BEFORE replacing shards, then publish atomically.
    manifest_path.unlink(missing_ok=True)
    for partial, out_path in zip(partials, out_shards):
        partial.replace(out_path)

    # Multi-shard smoke check requires final -00001-of-0000N.gguf paths for sibling discovery.
    # Because the old manifest was already unlinked, any failure leaves no stale cache entry.
    if verify_smoke and len(out_shards) > 1:
        llamacpp.smoke_check(out_shards[0], out_dir / "llama.cpp.log", checkpoint=checkpoint)

    for lic in ("LICENSE", "LICENSE.md", "LICENSE.txt"):
        src_lic = checkpoint / lic
        dst_lic = out_dir / lic
        if src_lic.is_file() and not dst_lic.exists():
            shutil.copy2(src_lic, dst_lic)

    spliced_sorted = sorted(edited_gguf_names)
    new_manifest = {
        "complete": True,
        "sig": sig,
        "label": label,
        "donor_shards": [s.path.name for s in donor_gguf.shards],
        "output_shards": [p.name for p in out_shards],
        "shard_sizes": [p.stat().st_size for p in out_shards],
        "expected_types": shard_expected_types,
        "spliced_tensors": spliced_sorted,
        "promoted_tensors": promoted,
        "spot_check_cosines": spot_cosines,
        "verify": bool(verify),
        "verify_smoke": bool(verify_smoke),
    }
    llamacpp._write_manifest(manifest_path, new_manifest)
    return _build_result(
        out_shards,
        label,
        spliced_sorted,
        promoted,
        spot_cosines,
        cached=False,
    )
