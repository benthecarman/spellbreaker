# SPDX-License-Identifier: MIT
"""GGUF building: the default per-tensor recipe and which steps a rerun repeats."""

from pathlib import Path

import pytest

from spellbreaker.evals.run import qualify
from spellbreaker.quant import llamacpp


def test_moe_keeps_all_but_routed_experts_at_q8(monkeypatch):
    monkeypatch.setattr(llamacpp, "has_routed_experts", lambda gguf: True)
    recipe = llamacpp.default_recipe(Path("m.gguf"), "Q4_K_M")
    assert recipe[:2] == ["--tensor-type", r"^(?!.*_exps\.)=q8_0"]
    assert llamacpp.default_recipe(Path("m.gguf"), "Q8_0") == []  # 8 bits: llama.cpp's own choices


def test_dense_model_gets_llama_cpp_mixture(monkeypatch):
    monkeypatch.setattr(llamacpp, "has_routed_experts", lambda gguf: False)
    assert llamacpp.default_recipe(Path("m.gguf"), "Q4_K_M") == []


def fake_tools(monkeypatch):
    calls = []

    def make(name):
        def step(*args, **kwargs):
            out = args[1]
            calls.append((name, out.name))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(name)
            return out
        return step

    monkeypatch.setattr(llamacpp, "convert", make("convert"))
    monkeypatch.setattr(llamacpp, "imatrix", make("imatrix"))
    monkeypatch.setattr(llamacpp, "quantize", make("quantize"))
    return calls


def test_build_converts_once_and_drops_the_full_gguf(tmp_path, monkeypatch):
    calls = fake_tools(monkeypatch)
    files = llamacpp.build(tmp_path / "ckpt", tmp_path / "out", "trial001", ["q4_k_m", "Q8_0"])
    assert sorted(files) == ["Q4_K_M", "Q8_0"] and all(f.exists() for f in files.values())
    assert [c[0] for c in calls] == ["convert", "imatrix", "quantize", "quantize"]
    assert not (tmp_path / "out" / "trial001-full.gguf").exists()
    calls.clear()
    llamacpp.build(tmp_path / "ckpt", tmp_path / "out", "trial001", ["Q4_K_M", "Q8_0"])
    assert calls == []  # every quant cached: nothing converted


def test_build_skips_imatrix_at_8_bits(tmp_path, monkeypatch):
    calls = fake_tools(monkeypatch)
    llamacpp.build(tmp_path / "ckpt", tmp_path / "out", "t", ["Q8_0"])
    assert [c[0] for c in calls] == ["convert", "quantize"]


def test_gguf_row_needs_a_tokenizer(tmp_path):
    with pytest.raises(SystemExit, match="tokenizer"):
        qualify("m.gguf", tmp_path / "row", backend="llamacpp", kl=False)


def test_imatrix_and_serve_omit_flash_attn_and_quantize_has_no_threads(tmp_path, monkeypatch):
    import inspect

    assert "threads" not in inspect.signature(llamacpp.quantize).parameters

    commands = []
    monkeypatch.setattr(llamacpp, "_tool", lambda name: name)
    monkeypatch.setattr(llamacpp, "calibration_text", lambda path: path)
    monkeypatch.setattr(llamacpp, "_run", lambda command, log: commands.append(command))
    llamacpp.imatrix(tmp_path / "m.gguf", tmp_path / "imatrix.gguf", tmp_path / "log")
    assert "-fa" not in commands[0]

    popen_cmds = []

    class FakeProc:
        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            pass

    class FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(llamacpp.subprocess, "Popen", lambda cmd, **kw: popen_cmds.append(cmd) or FakeProc())
    monkeypatch.setattr(llamacpp.urllib.request, "urlopen", lambda url, timeout=5: FakeResp())
    with llamacpp.serve(str(tmp_path / "m.gguf"), tmp_path / "srv.log"):
        pass
    assert "-fa" not in popen_cmds[0]


def test_quantize_and_build_parse_gguf_reader_once(tmp_path, monkeypatch):
    import types

    reader_calls = []

    class FakeField:
        def __init__(self, val):
            self._val = val

        def contents(self):
            return self._val

    class FakeReader:
        def __init__(self, path):
            reader_calls.append(path)
            self.tensors = [
                types.SimpleNamespace(name="blk.0.ffn_down_exps.weight"),
                types.SimpleNamespace(name="blk.0.attn_output.weight"),
            ]
            self.fields = {
                "general.architecture": FakeField("llama"),
                "llama.block_count": FakeField(1),
            }

    class FakeNameMap:
        def get_name(self, candidate, try_suffixes=()):
            if "o_proj" in candidate:
                return "blk.0.attn_output.weight"
            return None

    fake_gguf = types.SimpleNamespace(
        GGUFReader=FakeReader,
        MODEL_ARCH_NAMES={"LLAMA": "llama"},
        get_tensor_name_map=lambda arch, n: FakeNameMap(),
    )
    monkeypatch.setattr(llamacpp, "_gguf_py", lambda: fake_gguf)
    monkeypatch.setattr(llamacpp, "_tool", lambda name: name)
    def touch_out(_a, out, _log):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("")
        return out

    monkeypatch.setattr(llamacpp, "_run", lambda command, log: (Path(command[-2]).parent.mkdir(
        parents=True, exist_ok=True), Path(command[-2]).write_text("")))
    monkeypatch.setattr(llamacpp, "convert", touch_out)
    monkeypatch.setattr(llamacpp, "imatrix", touch_out)

    llamacpp.quantize(tmp_path / "full.gguf", tmp_path / "q4.gguf", "Q4_K_M", tmp_path / "log",
                      protect=["model.layers.0.self_attn.o_proj.weight"])
    assert len(reader_calls) == 1

    reader_calls.clear()
    llamacpp.build(tmp_path / "ckpt", tmp_path / "out", "m", ["Q4_K_M", "Q5_K_M"],
                   protect=["model.layers.0.self_attn.o_proj.weight"])
    assert len(reader_calls) == 1
