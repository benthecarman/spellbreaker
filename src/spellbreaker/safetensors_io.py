# SPDX-License-Identifier: MIT
"""Streaming safetensors header reader and sequential writer.

Used by lossless fp64 release merges (`distill/targets.py`), quantized release
loaders (`distill/ergo_quant.py`), and ModelOpt assembly (`quant/modelopt.py`)
so large shards stream tensor-by-tensor (and via `sendfile` for untouched
tensors) without holding an entire shard in RAM.
"""

import errno
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    import torch
except ImportError:  # pragma: no cover - slim CPU helper images (Modal prepare) omit torch
    torch = None  # type: ignore[assignment]

SAFE_DTYPE_BYTES: dict[str, int] = {
    "BF16": 2,
    "F32": 4,
    "F16": 2,
    "F64": 8,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "I32": 4,
    "I64": 8,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "BOOL": 1,
}
DTYPES: dict = {}
if torch is not None:
    DTYPES.update({
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.float16: "F16",
        torch.float64: "F64",
        torch.uint8: "U8",
        torch.int8: "I8",
        torch.int16: "I16",
        torch.int32: "I32",
        torch.int64: "I64",
        torch.float8_e4m3fn: "F8_E4M3",
        torch.float8_e5m2: "F8_E5M2",
        torch.bool: "BOOL",
    })
    if hasattr(torch, "float8_e8m0fnu"):
        DTYPES[torch.float8_e8m0fnu] = "F8_E8M0"
SAFE_TO_TORCH = {v: k for k, v in DTYPES.items()}
_SENDFILE_MAX = 0x7FFFF000  # Linux sendfile(2) max bytes per call
_SENDFILE_FALLBACK_ERRNOS = frozenset({
    errno.EINVAL,
    errno.ENOSYS,
    errno.EOPNOTSUPP,
    errno.ESPIPE,
    errno.EXDEV,
})


INDEX_FILENAMES: tuple[str, ...] = (
    "model.safetensors.index.json",
    "consolidated.safetensors.index.json",
)


def find_index_file(release: Path | str) -> Path | None:
    """Return the safetensors index file in `release` (`model.safetensors.index.json` or
    Mistral's `consolidated.safetensors.index.json`), or None if absent."""
    root = Path(release)
    for name in INDEX_FILENAMES:
        cand = root / name
        if cand.is_file():
            return cand
    return None


def read_safetensors_header(path: Path) -> tuple[int, dict[str, dict]]:
    """Return `(data_start_offset, tensor_header_dict)` for a safetensors file."""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size < 8:
            raise ValueError(f"Truncated safetensors file ({size} bytes): {path}")
        header_len = int.from_bytes(f.read(8), "little")
        if header_len <= 0 or header_len > size - 8:
            raise ValueError(f"Invalid safetensors header length {header_len} for {size}-byte file: {path}")
        header = json.loads(f.read(header_len))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header object: {path}")
    header.pop("__metadata__", None)
    return 8 + header_len, header


def stored_order(path: Path) -> list[str]:
    """Return tensor names in the byte order they are stored inside `path`."""
    _, header = read_safetensors_header(path)
    return sorted(header, key=lambda n: header[n]["data_offsets"][0])


class StreamingWriter:
    """A safetensors file written tensor by tensor, in the order its header gives."""

    def __init__(self, path: Path, entries: list[tuple[str, object, list[int]]], metadata: dict | None = None):
        header, offset = {}, 0
        for name, dtype, shape in entries:
            if isinstance(dtype, str):
                dt_str = dtype
                itemsize = SAFE_DTYPE_BYTES[dt_str]
            else:
                dt_str = DTYPES[dtype]
                itemsize = dtype.itemsize
            size = int(math.prod(shape)) * itemsize
            header[name] = {"dtype": dt_str, "shape": shape, "data_offsets": [offset, offset + size]}
            offset += size
        if metadata:
            header["__metadata__"] = metadata
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)  # tensors start 8-byte aligned
        self.order = [name for name, _, _ in entries]
        self.sizes = {name: header[name]["data_offsets"][1] - header[name]["data_offsets"][0] for name in self.order}
        self.file = open(path, "wb", buffering=4 * 1024 * 1024)
        self._fp = self.file
        self.file.write(struct.pack("<Q", len(raw)) + raw)
        self.next, self.written = 0, 0
        self._copy_buf: bytearray | None = None
        self._pending_copy: list | None = None  # [src_fp, start_offset, total_nbytes, chunk_size, last_name]
        self._copy_range_ok: bool = hasattr(os, "copy_file_range")
        self._sendfile_ok: bool = hasattr(os, "sendfile")

    def _advance(self, name: str, nbytes: int) -> None:
        self.written += nbytes
        if self.written == self.sizes[name]:
            self.next, self.written = self.next + 1, 0
        assert self.written < self.sizes.get(name, 0) or self.written == 0, f"{name} overflowed"

    def flush(self) -> None:
        """Flush any coalesced raw file copy before its source file handle is closed."""
        if self._pending_copy is None:
            return
        src_fp, cur_offset, remaining, chunk_size, name = self._pending_copy
        self._pending_copy = None
        if remaining <= 0:
            return
        initial_remaining = remaining
        in_fd = out_fd = None
        if self._copy_range_ok or self._sendfile_ok:
            try:
                in_fd, out_fd = src_fp.fileno(), self._fp.fileno()
            except (AttributeError, io.UnsupportedOperation, OSError):
                in_fd = out_fd = None
        if in_fd is not None and out_fd is not None:
            self._fp.flush()
            for flag, copy_fn in (
                ("_copy_range_ok", lambda off, n: os.copy_file_range(in_fd, out_fd, n, offset_src=off)),
                ("_sendfile_ok", lambda off, n: os.sendfile(out_fd, in_fd, off, n)),
            ):
                if not getattr(self, flag):
                    continue
                while remaining > 0:
                    try:
                        moved = copy_fn(cur_offset, min(remaining, _SENDFILE_MAX))
                    except OSError as exc:
                        if exc.errno not in _SENDFILE_FALLBACK_ERRNOS:
                            raise
                        setattr(self, flag, False)
                        break
                    if moved == 0:
                        if remaining == initial_remaining:
                            setattr(self, flag, False)
                            break
                        raise EOFError(f"unexpected EOF while streaming {name} ({remaining} bytes left)")
                    cur_offset += moved
                    remaining -= moved
        if remaining > 0:
            src_fp.seek(cur_offset)
            need = min(chunk_size, remaining)
            if self._copy_buf is None or len(self._copy_buf) < need:
                self._copy_buf = bytearray(need)
            mv = memoryview(self._copy_buf)
            readinto = getattr(src_fp, "readinto", None)
            while remaining > 0:
                to_read = min(len(self._copy_buf), remaining)
                if readinto is not None:
                    got = readinto(mv[:to_read])
                    if not got:
                        raise EOFError(f"unexpected EOF while streaming {name} ({remaining} bytes left)")
                    self._fp.write(mv[:got])
                    remaining -= got
                else:
                    data = src_fp.read(to_read)
                    if not data:
                        raise EOFError(f"unexpected EOF while streaming {name} ({remaining} bytes left)")
                    self._fp.write(data)
                    remaining -= len(data)

    def write(self, name: str, chunk) -> None:
        """Append `chunk` (the whole tensor, or its next slice along dim 0)."""
        self.flush()
        assert self.order[self.next] == name, f"{name} written out of order"
        nbytes = chunk.numel() * chunk.element_size()
        if nbytes:
            mv = memoryview(chunk.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()).cast("B")
            self.file.write(mv)
        self._advance(name, nbytes)

    def write_raw_from_file(
        self,
        *args,
        name: str | None = None,
        src_fp=None,
        offset: int | None = None,
        nbytes: int | None = None,
        chunk_size: int = 16 * 1024 * 1024,
    ) -> None:
        """Stream `nbytes` starting at `offset` in `src_fp` directly into the output file.

        Consecutive contiguous spans from the same `src_fp` are coalesced into a single
        kernel copy (`copy_file_range` / `sendfile`) on flush. Accepts either
        `(name, src_fp, offset, nbytes[, chunk_size])` or `(src_fp, offset, nbytes[, chunk_size])`.
        """
        pos = list(args)
        if pos and isinstance(pos[0], str):
            name = pos.pop(0)
        if pos:
            src_fp = pos.pop(0)
        if pos:
            offset = pos.pop(0)
        if pos:
            nbytes = pos.pop(0)
        if pos:
            chunk_size = pos.pop(0)
        if pos or src_fp is None or offset is None or nbytes is None:
            raise TypeError("write_raw_from_file expects ([name,] src_fp, offset, nbytes[, chunk_size])")
        assert self.next < len(self.order), "all tensors already written"
        if name is None:
            name = self.order[self.next]
        else:
            assert self.order[self.next] == name, f"{name} written out of order"
        remaining = int(nbytes)
        cur_offset = int(offset)
        if remaining > 0:
            pend = self._pending_copy
            if pend is not None and pend[0] is src_fp and cur_offset == pend[1] + pend[2]:
                pend[2] += remaining
                pend[3] = max(pend[3], chunk_size)
                pend[4] = name
            else:
                self.flush()
                self._pending_copy = [src_fp, cur_offset, remaining, chunk_size, name]
        self._advance(name, remaining)
        if self.next == len(self.order):
            self.flush()

    def close(self) -> None:
        self.flush()
        assert self.next == len(self.order), f"only {self.next} of {len(self.order)} tensors written"
        self._copy_buf = None
        self.file.close()


ATTN_LEAF_NAMES = frozenset({
    "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "c_attn", "c_proj",
    "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "gate_proj", "g_proj",
    "out_proj", "in_proj", "wq", "wk", "wv", "wo",
})
ATTN_BLOCK_RE = re.compile(
    r"(?:^|\.)layers\.\d+\.(?:(?:self_attn|linear_attn|attn|attention)\.|mixer\.(?:q_proj|k_proj|v_proj|o_proj|qkv_proj)(?:\.|$))"
)
EXCLUDED_SEGMENTS = frozenset({
    "vision", "visual", "vision_tower", "vision_model", "vision_encoder", "vision_embedder",
    "embed_vision", "audio", "audio_tower", "audio_model", "embed_audio",
    "mm_projector", "multi_modal_projector",
    "mlp", "experts", "shared_experts", "shared_expert", "moe", "feed_forward", "ffn",
    "router", "embed_tokens", "lm_head", "mtp", "draft",
    "compressor", "indexer",
})


def _atomic_tmp(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.partial")


def write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a unique sibling `.partial` + rename (pure stdlib)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = _atomic_tmp(path)
    try:
        partial.write_text(text, encoding="utf-8")
        partial.replace(path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def write_json(path: Path, data, *, indent: int | None = 1) -> None:
    write_text(Path(path), json.dumps(data, indent=indent))


def _hash_file_content(path: Path, h, *, full_limit: int = 256 * 1024 * 1024) -> int:
    st = path.stat()
    h.update(f"{st.st_size}:".encode("utf-8"))
    with path.open("rb") as fh:
        if st.st_size <= full_limit:
            while chunk := fh.read(1 << 20):
                h.update(chunk)
        else:
            h.update(fh.read(65536))
            fh.seek(st.st_size // 2)
            h.update(fh.read(65536))
            fh.seek(max(0, st.st_size - 65536))
            h.update(fh.read(65536))
    return st.st_size


def path_fingerprint(path: str | Path) -> str:
    """Portable content-only fingerprint for a file or checkpoint directory (pure stdlib).

    Intentionally excludes absolute paths and filesystem mtimes so identical checkpoints
    restored on a replacement machine produce the exact same fingerprint.
    """
    p = Path(path)
    if not p.exists():
        return f"ref:{path}"
    if p.is_file():
        h = hashlib.sha256()
        h.update(b"file:")
        size = _hash_file_content(p, h)
        return f"file:{size}:{h.hexdigest()[:24]}"
    if p.is_dir():
        h = hashlib.sha256()
        h.update(b"dir:")
        for fname in (
            "config.json",
            "params.json",
            "generation_config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "tokenizer.model",
            "chat_template.jinja",
            "adapter_config.json",
            "model.safetensors.index.json",
            "consolidated.safetensors.index.json",
            ".native_bake_sig.json",
            "MANIFEST.json",
        ):
            fp = p / fname
            if fp.is_file():
                try:
                    data = fp.read_bytes()
                    h.update(f"|m:{fname}:{len(data)}:".encode("utf-8"))
                    h.update(data)
                except OSError:
                    continue
        bin_adapter = p / "adapter_model.bin"
        if bin_adapter.is_file():
            try:
                h.update(b"|bin:adapter_model.bin:")
                _hash_file_content(bin_adapter, h)
            except OSError:
                pass
        for sf in sorted(p.glob("*.safetensors")):
            try:
                st = sf.stat()
                h.update(f"|sf:{sf.name}:{st.st_size}:".encode("utf-8"))
                with sf.open("rb") as fh:
                    if st.st_size <= (1 << 20) or (
                        sf.name == "adapter_model.safetensors" and st.st_size <= 256 * 1024 * 1024
                    ):
                        while chunk := fh.read(1 << 20):
                            h.update(chunk)
                    else:
                        hdr_len_bytes = fh.read(8)
                        h.update(hdr_len_bytes)
                        data_start = 8
                        hdr_dict = None
                        if len(hdr_len_bytes) == 8:
                            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
                            if hdr_len <= max(0, st.st_size - 8):
                                hdr_bytes = fh.read(min(hdr_len, 4 * 1024 * 1024))
                                h.update(hdr_bytes)
                                data_start = 8 + hdr_len
                                if hdr_len <= 4 * 1024 * 1024:
                                    try:
                                        hdr_dict = json.loads(hdr_bytes.decode("utf-8"))
                                    except (UnicodeDecodeError, json.JSONDecodeError):
                                        hdr_dict = None
                        if isinstance(hdr_dict, dict):
                            for k, meta in sorted(hdr_dict.items()):
                                if (
                                    k != "__metadata__"
                                    and isinstance(meta, dict)
                                    and isinstance(meta.get("data_offsets"), list)
                                    and len(meta["data_offsets"]) == 2
                                    and any(
                                        tok in k
                                        for tok in ("attn", "q_proj", "k_proj", "v_proj", "o_proj", "down_proj", "w2")
                                    )
                                ):
                                    abs_off = data_start + int(meta["data_offsets"][0])
                                    if abs_off < st.st_size:
                                        fh.seek(abs_off)
                                        h.update(fh.read(64))
                        for off in (data_start, st.st_size // 2, max(0, st.st_size - 4096)):
                            if off < st.st_size:
                                fh.seek(off)
                                h.update(fh.read(4096))
            except OSError:
                continue
        return f"dir:{h.hexdigest()[:24]}"
    return f"ref:{path}"


def is_complete_checkpoint_dir(ckpt_dir: Path) -> bool:
    """True when `ckpt_dir` has its config, zero `.partial` files, and valid safetensors shards (pure stdlib)."""
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        return False
    if not ((ckpt_dir / "config.json").is_file() or (ckpt_dir / "params.json").is_file()):
        return False
    if any(ckpt_dir.glob("*.partial")):
        return False

    def _valid_shard(sf: Path) -> bool:
        if not sf.is_file():
            return False
        try:
            db, hdr = read_safetensors_header(sf)
            expected_end = db
            for meta in hdr.values():
                offs = meta.get("data_offsets")
                if not offs or len(offs) != 2:
                    return False
                expected_end = max(expected_end, db + int(offs[1]))
            return sf.stat().st_size == expected_end
        except (OSError, KeyError, ValueError, TypeError, json.JSONDecodeError):
            return False

    idx = find_index_file(ckpt_dir)
    if idx is not None:
        try:
            wmap = json.loads(idx.read_text(encoding="utf-8")).get("weight_map") or {}
        except (OSError, json.JSONDecodeError):
            return False
        shards = sorted(set(wmap.values()))
        return bool(shards) and all(_valid_shard(ckpt_dir / s) for s in shards)
    single = sorted(ckpt_dir.glob("*.safetensors"))
    return bool(single) and all(_valid_shard(sf) for sf in single)


def _hardlink_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _find_scale_key(weight_key: str, keys: set[str] | dict, suffixes: tuple[str, ...]) -> str | None:
    base = weight_key.removesuffix(".weight")
    for sfx in suffixes:
        cand = f"{base}.{sfx}"
        if cand in keys:
            return cand
    return None


def decouple_attention_shards(
    src_release: Path,
    dst_release: Path,
    *,
    attn_shard_name: str = "model-attn.safetensors",
    workers: int = 8,
    symlink_untouched: bool = True,
) -> dict:
    """Pure-stdlib streaming shard decoupling (zero PyTorch/CUDA required).

    Losslessly splits editable decoder attention tensors (and paired FP8/MXFP8 scales) out
    of mixed expert shards into one dedicated `model-attn.safetensors` shard so later
    `fast_merge_context` merges only rewrite that small shard instead of 100–300 GB of
    expert shards. Safe to run in slim CPU-only Modal `prepare` Sandboxes.
    """
    from . import models as _models, timing as _timing

    t0 = time.time()
    src_release = Path(src_release)
    dst_release = Path(dst_release)
    idx_path = find_index_file(src_release)
    if idx_path is None:
        raise SystemExit(
            f"distill: decouple_attention_shards requires a sharded checkpoint (safetensors index missing in {src_release})"
        )
    if idx_path.name == "consolidated.safetensors.index.json" and attn_shard_name == "model-attn.safetensors":
        attn_shard_name = "consolidated-attn.safetensors"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = dict(idx_data.get("weight_map") or {})
    wmap_spec = _models.weight_map_for_path(src_release)
    leaf_names = (ATTN_LEAF_NAMES | frozenset(wmap_spec.attn_leaf_names)) - {"wo_a"}
    excl_segs = EXCLUDED_SEGMENTS | frozenset(wmap_spec.excluded_segments)

    attn_keys: set[str] = set()
    for k in weight_map:
        if not k.endswith(".weight"):
            continue
        mod = k[:-7]
        parts = mod.split(".")
        if not ATTN_BLOCK_RE.search(mod) or any(p in excl_segs for p in parts):
            continue
        if parts[-1] in leaf_names:
            attn_keys.add(k)
            sk = _find_scale_key(k, weight_map, ("scale", "weight_scale_inv"))
            if sk is not None:
                attn_keys.add(sk)
            qsk = _find_scale_key(k, weight_map, ("qscale_weight",))
            if qsk is not None:
                attn_keys.add(qsk)

    if not attn_keys:
        raise SystemExit(f"distill: no decoder attention keys found in {src_release}")

    touched_shards = sorted({weight_map[k] for k in attn_keys})
    all_shards = sorted(set(weight_map.values()))
    dst_release.mkdir(parents=True, exist_ok=True)

    src_fp = path_fingerprint(src_release)
    src_sig_file = dst_release / ".decouple_source.json"
    can_reuse_shards = False
    if src_sig_file.is_file():
        try:
            can_reuse_shards = json.loads(src_sig_file.read_text(encoding="utf-8")).get("src_fp") == src_fp
        except (OSError, json.JSONDecodeError, TypeError):
            can_reuse_shards = False
    if not can_reuse_shards:
        for existing in list(dst_release.iterdir()):
            if existing.name == src_sig_file.name:
                continue
            if existing.is_file() or existing.is_symlink():
                existing.unlink()
            elif existing.is_dir():
                shutil.rmtree(existing)
    write_json(src_sig_file, {"src_fp": src_fp})

    for shard in all_shards:
        if shard not in touched_shards:
            src_sh = src_release / shard
            dst_sh = dst_release / shard
            if not dst_sh.exists() and not dst_sh.is_symlink():
                if symlink_untouched:
                    os.symlink(src_sh.resolve(), dst_sh)
                else:
                    _hardlink_or_copy(src_sh, dst_sh)

    attn_entries: list[tuple[str, str, list[int]]] = []
    attn_sources: list[tuple[str, Path, int, int]] = []
    for shard in touched_shards:
        src_sh = src_release / shard
        data_base, hdr = read_safetensors_header(src_sh)
        for n in sorted(hdr, key=lambda x: hdr[x]["data_offsets"][0]):
            if n in attn_keys:
                meta = hdr[n]
                attn_entries.append((n, str(meta["dtype"]), list(meta["shape"])))
                s_off, e_off = meta["data_offsets"]
                attn_sources.append((n, src_sh, data_base + s_off, e_off - s_off))

    def _shard_matches_entries(sh_path: Path, expected_entries: list[tuple[str, str, list[int]]]) -> bool:
        if not can_reuse_shards or not sh_path.is_file() or sh_path.is_symlink():
            return False
        if (dst_release / (sh_path.name + ".partial")).exists():
            return False
        try:
            db, hdr = read_safetensors_header(sh_path)
            if len(hdr) != len(expected_entries):
                return False
            expected_end = db
            for name, dt_str, shape in expected_entries:
                meta = hdr.get(name)
                if meta is None or str(meta.get("dtype")) != dt_str or list(meta.get("shape", ())) != shape:
                    return False
                offs = meta.get("data_offsets")
                if not offs or len(offs) != 2:
                    return False
                expected_end = max(expected_end, db + int(offs[1]))
            return sh_path.stat().st_size == expected_end
        except Exception:
            return False

    attn_dst = dst_release / attn_shard_name
    if not _shard_matches_entries(attn_dst, attn_entries):
        attn_partial = dst_release / (attn_shard_name + ".partial")
        writer = StreamingWriter(attn_partial, attn_entries, metadata={"format": "pt"})
        try:
            cur_path: Path | None = None
            cur_fp = None
            try:
                for n, src_sh, off, nbytes in attn_sources:
                    if src_sh != cur_path:
                        if cur_fp is not None:
                            writer.flush()
                            cur_fp.close()
                        cur_fp = open(src_sh, "rb")
                        cur_path = src_sh
                    writer.write_raw_from_file(n, cur_fp, off, nbytes)
            finally:
                if cur_fp is not None:
                    writer.flush()
                    cur_fp.close()
            writer.close()
        except BaseException:
            try:
                writer.file.close()
            except Exception:
                pass
            attn_partial.unlink(missing_ok=True)
            raise
        attn_partial.rename(attn_dst)

    def _strip_one(shard: str) -> tuple[str, int]:
        src_sh = src_release / shard
        dst_sh = dst_release / shard
        data_base, hdr = read_safetensors_header(src_sh)
        kept = [n for n in sorted(hdr, key=lambda x: hdr[x]["data_offsets"][0]) if n not in attn_keys]
        if not kept:
            return shard, 0
        entries = [(n, str(hdr[n]["dtype"]), list(hdr[n]["shape"])) for n in kept]
        if _shard_matches_entries(dst_sh, entries):
            return shard, len(kept)
        partial = dst_release / (shard + ".partial")
        w = StreamingWriter(partial, entries, metadata={"format": "pt"})
        try:
            with open(src_sh, "rb") as src_fp:
                for n in kept:
                    s_off, e_off = hdr[n]["data_offsets"]
                    w.write_raw_from_file(n, src_fp, data_base + s_off, e_off - s_off)
            w.close()
        except BaseException:
            try:
                w.file.close()
            except Exception:
                pass
            partial.unlink(missing_ok=True)
            raise
        partial.rename(dst_sh)
        return shard, len(kept)

    n_touched = len(touched_shards)
    t_strip = time.monotonic()
    max_w = max(1, min(int(workers), 16, n_touched))
    if max_w > 1:
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            futs = [pool.submit(_strip_one, s) for s in touched_shards]
            for done_i, fut in enumerate(as_completed(futs), 1):
                fut.result()
                el = max(1e-6, time.monotonic() - t_strip)
                rem = (n_touched - done_i) * (el / done_i) if done_i < n_touched else 0.0
                _timing.emit_paseo_progress(
                    detail=f"decouple shard {done_i}/{n_touched}",
                    progress=round(100.0 * done_i / max(1, n_touched), 1),
                    eta_seconds=rem,
                )
    else:
        for done_i, s in enumerate(touched_shards, 1):
            _strip_one(s)
            el = max(1e-6, time.monotonic() - t_strip)
            rem = (n_touched - done_i) * (el / done_i) if done_i < n_touched else 0.0
            _timing.emit_paseo_progress(
                detail=f"decouple shard {done_i}/{n_touched}",
                progress=round(100.0 * done_i / max(1, n_touched), 1),
                eta_seconds=rem,
            )

    for item in src_release.iterdir():
        if (item.name in all_shards or item.name == idx_path.name
                or item.name.startswith(".") or item.name == "download.log" or item.name.endswith(".partial")):
            continue
        dst = dst_release / item.name
        if dst.exists() or dst.is_symlink():
            continue
        if symlink_untouched:
            os.symlink(item.resolve(), dst)
        elif item.is_file():
            if item.name.lower() == "readme.md":
                shutil.copy2(item, dst)
            else:
                _hardlink_or_copy(item, dst)
        elif item.is_dir():
            shutil.copytree(item, dst)

    new_wmap = {k: (attn_shard_name if k in attn_keys else v) for k, v in weight_map.items()}
    new_idx = dict(idx_data)
    new_idx["weight_map"] = new_wmap
    write_text(dst_release / idx_path.name, json.dumps(new_idx, indent=2) + "\n")

    return {
        "src_release": str(src_release),
        "dst_release": str(dst_release),
        "attn_shard": attn_shard_name,
        "attn_keys": len(attn_keys),
        "touched_shards": len(touched_shards),
        "untouched_shards": len(all_shards) - len(touched_shards),
        "elapsed_s": round(time.time() - t0, 2),
    }
