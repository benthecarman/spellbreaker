# SPDX-License-Identifier: MIT
"""Streaming safetensors header reader and sequential writer.

Used by lossless fp64 release merges (`distill/targets.py`), quantized release
loaders (`distill/ergo_quant.py`), and ModelOpt assembly (`quant/modelopt.py`)
so large shards stream tensor-by-tensor (and via `sendfile` for untouched
tensors) without holding an entire shard in RAM.
"""

import errno
import io
import json
import os
import struct
from pathlib import Path

import torch

DTYPES = {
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
}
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
        header_len = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    return 8 + header_len, header


def stored_order(path: Path) -> list[str]:
    """Return tensor names in the byte order they are stored inside `path`."""
    _, header = read_safetensors_header(path)
    return sorted(header, key=lambda n: header[n]["data_offsets"][0])


class StreamingWriter:
    """A safetensors file written tensor by tensor, in the order its header gives."""

    def __init__(self, path: Path, entries: list[tuple[str, torch.dtype, list[int]]], metadata: dict | None = None):
        header, offset = {}, 0
        for name, dtype, shape in entries:
            size = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
            header[name] = {"dtype": DTYPES[dtype], "shape": shape, "data_offsets": [offset, offset + size]}
            offset += size
        if metadata:
            header["__metadata__"] = metadata
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)  # tensors start 8-byte aligned
        self.order = [name for name, _, _ in entries]
        self.sizes = {name: header[name]["data_offsets"][1] - header[name]["data_offsets"][0] for name in self.order}
        self.file = open(path, "wb")
        self._fp = self.file
        self.file.write(struct.pack("<Q", len(raw)) + raw)
        self.next, self.written = 0, 0
        self._copy_buf: bytearray | None = None

    def _advance(self, name: str, nbytes: int) -> None:
        self.written += nbytes
        if self.written == self.sizes[name]:
            self.next, self.written = self.next + 1, 0
        assert self.written < self.sizes.get(name, 0) or self.written == 0, f"{name} overflowed"

    def write(self, name: str, chunk: torch.Tensor) -> None:
        """Append `chunk` (the whole tensor, or its next slice along dim 0)."""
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

        Accepts either `(name, src_fp, offset, nbytes[, chunk_size])` or
        `(src_fp, offset, nbytes[, chunk_size])` (and matching keyword arguments).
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
            if hasattr(os, "sendfile"):
                try:
                    in_fd = src_fp.fileno()
                    out_fd = self._fp.fileno()
                except (AttributeError, io.UnsupportedOperation, OSError):
                    in_fd = out_fd = None
                if in_fd is not None and out_fd is not None:
                    self._fp.flush()
                    while remaining > 0:
                        try:
                            sent = os.sendfile(out_fd, in_fd, cur_offset, min(remaining, _SENDFILE_MAX))
                        except OSError as exc:
                            if exc.errno not in _SENDFILE_FALLBACK_ERRNOS:
                                raise
                            break
                        if sent == 0:
                            raise EOFError(f"unexpected EOF while streaming {name} ({remaining} bytes left)")
                        cur_offset += sent
                        remaining -= sent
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
        self._advance(name, int(nbytes))

    def close(self) -> None:
        assert self.next == len(self.order), f"only {self.next} of {len(self.order)} tensors written"
        self._copy_buf = None
        self.file.close()
