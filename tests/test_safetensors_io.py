# SPDX-License-Identifier: MIT
"""Tests for `spellbreaker.safetensors_io` (`StreamingWriter`, `read_safetensors_header`, `stored_order`)."""

import errno
import io
import os

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from spellbreaker.safetensors_io import StreamingWriter, read_safetensors_header, stored_order


def test_streaming_writer(tmp_path):
    a, b = torch.arange(12, dtype=torch.float32).view(3, 4), torch.ones(5, 2, dtype=torch.bfloat16)
    out = tmp_path / "x.safetensors"
    w = StreamingWriter(out, [("a", a.dtype, [3, 4]), ("b", b.dtype, [5, 2])])
    w.write("a", a[:2])
    w.write("a", a[2:])
    w.write("b", b)
    w.close()
    assert stored_order(out) == ["a", "b"]
    with safe_open(out, "pt") as f:
        assert torch.equal(f.get_tensor("a"), a) and torch.equal(f.get_tensor("b"), b)


def test_streaming_writer_write_raw_from_file_sendfile_and_fallback(tmp_path, monkeypatch):
    src = tmp_path / "src.safetensors"
    t1 = torch.arange(24, dtype=torch.float32).view(6, 4)
    t2 = torch.randn(5, 3, dtype=torch.bfloat16)
    save_file({"t1": t1, "t2": t2}, str(src))
    data_start, header = read_safetensors_header(src)

    # Normal path (sendfile on Linux)
    dst1 = tmp_path / "dst1.safetensors"
    with open(src, "rb") as raw_fp:
        w = StreamingWriter(dst1, [("t1", t1.dtype, [6, 4]), ("t2", t2.dtype, [5, 3])])
        for name in ("t1", "t2"):
            s0, s1 = header[name]["data_offsets"]
            w.write_raw_from_file(name, raw_fp, data_start + s0, s1 - s0)
        w.close()
    with safe_open(dst1, "pt") as f:
        assert torch.equal(f.get_tensor("t1"), t1) and torch.equal(f.get_tensor("t2"), t2)

    # Fallback path (non-fileno BytesIO)
    dst2 = tmp_path / "dst2.safetensors"
    buf = io.BytesIO(src.read_bytes())
    w = StreamingWriter(dst2, [("t1", t1.dtype, [6, 4]), ("t2", t2.dtype, [5, 3])])
    for name in ("t1", "t2"):
        s0, s1 = header[name]["data_offsets"]
        w.write_raw_from_file(name, buf, data_start + s0, s1 - s0, chunk_size=13)
    w.close()
    with safe_open(dst2, "pt") as f:
        assert torch.equal(f.get_tensor("t1"), t1) and torch.equal(f.get_tensor("t2"), t2)

    # Fallback when copy_file_range and sendfile both fail with OSError(EINVAL)
    dst3 = tmp_path / "dst3.safetensors"
    if hasattr(os, "copy_file_range"):
        monkeypatch.setattr(
            os, "copy_file_range", lambda *a, **k: (_ for _ in ()).throw(OSError(errno.EINVAL, "EINVAL"))
        )
    if hasattr(os, "sendfile"):
        monkeypatch.setattr(
            os, "sendfile", lambda *a, **k: (_ for _ in ()).throw(OSError(errno.EINVAL, "EINVAL"))
        )
    with open(src, "rb") as raw_fp:
        w = StreamingWriter(dst3, [("t1", t1.dtype, [6, 4]), ("t2", t2.dtype, [5, 3])])
        for name in ("t1", "t2"):
            s0, s1 = header[name]["data_offsets"]
            w.write_raw_from_file(raw_fp, data_start + s0, s1 - s0, 17)
        w.close()
    assert not w._copy_range_ok and not w._sendfile_ok
    with safe_open(dst3, "pt") as f:
        assert torch.equal(f.get_tensor("t1"), t1) and torch.equal(f.get_tensor("t2"), t2)
