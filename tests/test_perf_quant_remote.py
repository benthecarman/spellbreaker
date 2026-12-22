# SPDX-License-Identifier: MIT
"""Zero-quality-loss parity tests for quant and remote optimizations."""

import json
import os
import subprocess
import types
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from spellbreaker.quant import modelopt, protect
from spellbreaker.remote import vast
from spellbreaker.safetensors_io import StreamingWriter, stored_order


# ---------------------------------------------------------------------------
# 1. quant/modelopt.py
# ---------------------------------------------------------------------------


def test_modelopt_zero_copy_assembly_multi_shard_parity(tmp_path, monkeypatch):
    import safetensors.torch as st_torch

    src, export, out = tmp_path / "src", tmp_path / "export", tmp_path / "out"
    src.mkdir()
    export.mkdir()
    (src / "config.json").write_text(
        json.dumps({"architectures": ["Glm5NextForConditionalGeneration"], "text_config": {"num_hidden_layers": 2}})
    )
    (src / "README.md").write_text("# Model Card\n")

    g = torch.Generator().manual_seed(21)
    e0 = "model.language_model.layers.0.mlp.experts.0.down_proj."
    e1 = "model.language_model.layers.1.mlp.experts.0.down_proj."

    # Write shards in explicit non-alphabetical order via StreamingWriter
    s1_t = [
        ("z_norm.weight", torch.randn(16, dtype=torch.float32, generator=g)),
        (e0 + "weight", torch.randn(32, 32, dtype=torch.bfloat16, generator=g)),
        ("a_attn.weight", torch.randn(16, 16, dtype=torch.bfloat16, generator=g)),
    ]
    w1 = StreamingWriter(
        src / "shard-1.safetensors", [(k, v.dtype, list(v.shape)) for k, v in s1_t], metadata={"format": "pt"}
    )
    for k, v in s1_t:
        w1.write(k, v)
    w1.close()

    s2_t = [
        ("m_bias", torch.randn(8, dtype=torch.float32, generator=g)),
        (e1 + "weight", torch.randn(32, 32, dtype=torch.bfloat16, generator=g)),
    ]
    w2 = StreamingWriter(
        src / "shard-2.safetensors", [(k, v.dtype, list(v.shape)) for k, v in s2_t], metadata={"format": "pt"}
    )
    for k, v in s2_t:
        w2.write(k, v)
    w2.close()

    mtp_t = {"model.language_model.layers.2.eh_proj.weight": torch.randn(16, 16, dtype=torch.bfloat16, generator=g)}
    save_file(mtp_t, str(src / "shard-mtp.safetensors"))

    src_wm = {
        **{k: "shard-1.safetensors" for k, _ in s1_t},
        **{k: "shard-2.safetensors" for k, _ in s2_t},
        **dict.fromkeys(mtp_t, "shard-mtp.safetensors"),
    }
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": src_wm}))

    exp_s1 = {
        e0 + "weight": torch.randint(0, 255, (32, 16), dtype=torch.uint8, generator=g),
        e0 + "weight_scale": torch.ones(32, 2).to(torch.float8_e4m3fn),
        e0 + "weight_scale_2": torch.tensor(0.5),
        e0 + "input_scale": torch.tensor(0.25),
    }
    exp_s2 = {
        e1 + "weight": torch.randint(0, 255, (32, 16), dtype=torch.uint8, generator=g),
        e1 + "weight_scale": (torch.ones(32, 2) * 2.0).to(torch.float8_e4m3fn),
        e1 + "weight_scale_2": torch.tensor(0.75),
        e1 + "input_scale": torch.tensor(0.125),
    }
    save_file(exp_s1, str(export / "exp-1.safetensors"))
    save_file(exp_s2, str(export / "exp-2.safetensors"))
    exp_wm = {**dict.fromkeys(exp_s1, "exp-1.safetensors"), **dict.fromkeys(exp_s2, "exp-2.safetensors")}
    (export / "model.safetensors.index.json").write_text(json.dumps({"weight_map": exp_wm}))
    (export / "config.json").write_text(json.dumps({"quantization_config": {"quant_algo": "NVFP4", "ignore": []}}))
    (export / "hf_quant_config.json").write_text(
        json.dumps({"quantization": {"quant_algo": "NVFP4", "exclude_modules": []}})
    )

    # Ensure save_file is NOT used (streaming zero-copy path only)
    monkeypatch.setattr(st_torch, "save_file", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no save_file")))

    swapped = modelopt._assemble(src, export, out, "Glm5NextForConditionalGeneration")
    assert swapped == 2
    assert not list(out.glob("*.partial"))

    # Preserves stored order on touched shards (z_norm -> e0 weight+scales -> a_attn)
    assert stored_order(out / "shard-1.safetensors") == [
        "z_norm.weight",
        e0 + "weight",
        e0 + "weight_scale",
        e0 + "weight_scale_2",
        e0 + "input_scale",
        "a_attn.weight",
    ]
    assert stored_order(out / "shard-2.safetensors") == [
        "m_bias",
        e1 + "weight",
        e1 + "weight_scale",
        e1 + "weight_scale_2",
        e1 + "input_scale",
    ]

    # Exact bit-for-bit tensor parity
    loaded1 = load_file(out / "shard-1.safetensors")
    loaded2 = load_file(out / "shard-2.safetensors")
    assert torch.equal(loaded1["z_norm.weight"], s1_t[0][1])
    assert torch.equal(loaded1["a_attn.weight"], s1_t[2][1])
    assert torch.equal(loaded2["m_bias"], s2_t[0][1])
    for k, v in exp_s1.items():
        assert torch.equal(loaded1[k].reshape(-1).view(torch.uint8), v.reshape(-1).view(torch.uint8))
    for k, v in exp_s2.items():
        assert torch.equal(loaded2[k].reshape(-1).view(torch.uint8), v.reshape(-1).view(torch.uint8))

    # Untouched shard hardlinked; README copied
    assert os.stat(src / "shard-mtp.safetensors").st_ino == os.stat(out / "shard-mtp.safetensors").st_ino
    assert os.stat(src / "README.md").st_ino != os.stat(out / "README.md").st_ino


# ---------------------------------------------------------------------------
# 2. quant/protect.py
# ---------------------------------------------------------------------------


def test_protect_key_filter_shape_check_and_chunked_short_circuit(tmp_path, monkeypatch):
    import safetensors

    base, source = tmp_path / "base", tmp_path / "source"
    base.mkdir()
    source.mkdir()

    g = torch.Generator().manual_seed(31)
    same_fp32 = torch.randn(16, 16, generator=g)
    early_diff = torch.randn(16, 16, generator=g)
    late_diff = torch.randn(16, 16, generator=g)
    nan_w = torch.randn(16, 16, generator=g)
    nan_w[15, 0] = float("nan")
    shape_w = torch.randn(8, 16, generator=g)
    router_w = torch.randn(4, 16, generator=g)

    base_tensors = {
        "model.layers.0.same.weight": same_fp32,
        "model.layers.0.early.weight": early_diff,
        "model.layers.0.late.weight": late_diff,
        "model.layers.0.nan.weight": nan_w,
        "model.layers.0.shape.weight": shape_w,
        "model.layers.0.mlp.gate.weight": router_w,
        "model.layers.0.other.scale": torch.randn(8, 8, generator=g),
    }
    src_tensors = {
        "model.layers.0.same.weight": same_fp32.to(torch.bfloat16),
        "model.layers.0.early.weight": early_diff.to(torch.bfloat16),
        "model.layers.0.late.weight": late_diff.to(torch.bfloat16),
        "model.layers.0.nan.weight": nan_w.clone(),
        "model.layers.0.shape.weight": torch.randn(10, 16, generator=g),
        "model.layers.0.mlp.gate.weight": router_w * 0.5,
        "model.layers.0.other.scale": torch.randn(8, 8, generator=g),
    }
    src_tensors["model.layers.0.early.weight"][0, 0] += 1.0
    src_tensors["model.layers.0.late.weight"][15, 15] += 1.0

    save_file(base_tensors, str(base / "model.safetensors"))
    save_file(src_tensors, str(source / "model.safetensors"))

    # Force 4-row chunks (4 * 16 * 4 bytes = 256 bytes)
    monkeypatch.setattr(protect, "_COMPARE_CHUNK_BYTES", 256)

    slice_reads: dict[str, int] = {}
    real_open = safetensors.safe_open

    class CountingSlice:
        def __init__(self, key, inner):
            self._key = key
            self._inner = inner

        def get_shape(self):
            return self._inner.get_shape()

        def get_dtype(self):
            return self._inner.get_dtype()

        def __getitem__(self, sl):
            slice_reads[self._key] = slice_reads.get(self._key, 0) + 1
            return self._inner[sl]

    class CountingHandle:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *a):
            return self._inner.__exit__(*a)

        def keys(self):
            return self._inner.keys()

        def get_slice(self, key):
            return CountingSlice(key, self._inner.get_slice(key))

        def get_tensor(self, key):
            slice_reads[key] = slice_reads.get(key, 0) + 100
            return self._inner.get_tensor(key)

    monkeypatch.setattr(safetensors, "safe_open", lambda p, *a, **kw: CountingHandle(real_open(p, *a, **kw)))

    got = protect.edited(source, str(base))
    assert got == [
        "model.layers.0.early.weight",
        "model.layers.0.late.weight",
        "model.layers.0.nan.weight",
        "model.layers.0.shape.weight",
    ]
    assert "model.layers.0.mlp.gate.weight" not in slice_reads
    assert "model.layers.0.other.scale" not in slice_reads
    assert "model.layers.0.shape.weight" not in slice_reads
    assert slice_reads["model.layers.0.early.weight"] == 2
    assert slice_reads["model.layers.0.late.weight"] == 8
    assert slice_reads["model.layers.0.same.weight"] == 8


# ---------------------------------------------------------------------------
# 3. remote/vast.py
# ---------------------------------------------------------------------------


def test_vast_rsync_exports_dedups_inodes_and_parallel_threshold_2(tmp_path, monkeypatch):
    driver = vast.Driver(["distill", "model"], "test", tmp_path / "runs", "GPU", None, 2.5, 10)
    driver.host, driver.port = "host", 22

    listing = "\n".join([
        "100\t10\t500000000\twinner1/shard-0.safetensors",
        "100\t10\t500000000\twinner2/shard-0.safetensors",
        "100\t11\t400000000\twinner1/shard-1.safetensors",
        "100\t11\t400000000\twinner2/shard-1.safetensors",
        "100\t12\t300000000\twinner1/shard-2.safetensors",
        "100\t13\t200000000\twinner2/shard-2.safetensors",
    ])

    find_cmds = []

    def fake_ssh(command, timeout=600):
        if command.startswith("find "):
            find_cmds.append(command)
            return subprocess.CompletedProcess([], 0, stdout=listing, stderr="")
        return subprocess.CompletedProcess([], 0, stdout="exports\n", stderr="")

    monkeypatch.setattr(driver, "ssh", fake_ssh)

    stale_dup = driver.exports_to / "winner2" / "shard-0.safetensors"
    stale_dup.parent.mkdir(parents=True, exist_ok=True)
    stale_dup.write_bytes(b"stale")

    rsync_calls = []

    def fake_rsync(source, target, *extra, timeout=3600):
        rsync_calls.append((source, target, extra))
        if not source.endswith("/"):
            p = Path(target)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(f"data:{source}".encode())
        return True

    monkeypatch.setattr(driver, "rsync", fake_rsync)
    driver.download_exports()

    assert find_cmds and "%D\\t%i\\t%s\\t%P\\n" in find_cmds[0]
    parallel_sources = [src for src, _, _ in rsync_calls[:-1]]
    assert len(parallel_sources) == 4
    assert "root@host:/workspace/runs/test/exports/winner2/shard-0.safetensors" not in parallel_sources
    assert "root@host:/workspace/runs/test/exports/winner2/shard-1.safetensors" not in parallel_sources
    final_src, final_dst, final_extra = rsync_calls[-1]
    assert final_src == "root@host:/workspace/runs/test/exports/"
    assert "-H" not in final_extra and "--hard-links" not in final_extra

    for shard_name in ("shard-0.safetensors", "shard-1.safetensors"):
        c_path = driver.exports_to / "winner1" / shard_name
        d_path = driver.exports_to / "winner2" / shard_name
        assert d_path.exists()
        assert os.stat(c_path).st_ino == os.stat(d_path).st_ino
        assert d_path.read_bytes() == c_path.read_bytes()

    driver2 = vast.Driver(["distill", "model"], "test2", tmp_path / "runs", "GPU", None, 2.5, 10)
    driver2.host, driver2.port = "host", 22
    listing2 = "100\t20\t200000000\ta.safetensors\n100\t21\t100000000\tb.safetensors\n"
    monkeypatch.setattr(
        driver2,
        "ssh",
        lambda cmd, timeout=600: subprocess.CompletedProcess([], 0, stdout=listing2 if cmd.startswith("find ") else "exports\n"),
    )
    calls2 = []
    monkeypatch.setattr(driver2, "rsync", lambda src, dst, *extra, timeout=3600: calls2.append(src) or True)
    driver2.download_exports()
    assert len(calls2) == 3


def test_vast_install_prefers_uv_with_pip_fallback(tmp_path):
    driver = vast.Driver(["distill", "m", "--gguf", "Q8_0"], "run", tmp_path, "GPU", 0, 1, 1)
    commands = []
    driver.ssh = lambda cmd, timeout=0: (commands.append(cmd), types.SimpleNamespace(returncode=0))[1]
    assert driver.install()
    cmd = commands[0]
    assert "command -v uv >/dev/null && uv pip install --system" in cmd
    assert "|| python3 -m pip install" in cmd
    assert "uv pip install --system -q cmake" in cmd
    assert "python3 -m pip install -q cmake" in cmd
