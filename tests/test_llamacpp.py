# SPDX-License-Identifier: MIT
"""GGUF building: recipes, atomic/validated imatrix, manifest caching, and gates."""

import types
from pathlib import Path

import numpy as np
import pytest

from spellbreaker.evals.run import qualify
from spellbreaker.quant import llamacpp


def test_moe_keeps_all_but_routed_experts_at_q8(monkeypatch):
    monkeypatch.setattr(llamacpp, "has_routed_experts", lambda gguf: True)
    recipe = llamacpp.default_recipe(Path("m.gguf"), "Q4_K_M")
    assert recipe[:2] == ["--tensor-type", llamacpp.DEFAULT_MOE_TENSOR_TYPE]
    assert llamacpp.is_routed_expert_tensor("blk.0.ffn_down_exps.weight")
    assert llamacpp.is_routed_expert_tensor("blk.0.ffn_down_chexps.weight")
    assert not llamacpp.is_routed_expert_tensor("blk.0.ffn_down_shexp.weight")
    assert llamacpp.default_recipe(Path("m.gguf"), "Q8_0") == []


def test_dense_model_gets_llama_cpp_mixture(monkeypatch):
    monkeypatch.setattr(llamacpp, "has_routed_experts", lambda gguf: False)
    assert llamacpp.default_recipe(Path("m.gguf"), "Q4_K_M") == []


def fake_tools(monkeypatch, *, verify_gguf_fn=None):
    """Stub convert/imatrix/quantize honoring `overwrite` and atomic `verify_fn` semantics."""
    calls = []

    def fake_convert(checkpoint, out, log, *, overwrite=False):
        if overwrite or not out.exists():
            calls.append(("convert", out.name))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(f"full:{checkpoint}")
        return out

    def fake_imatrix(gguf, out, log, *, overwrite=False, **_kw):
        if overwrite or not out.exists():
            calls.append(("imatrix", out.name))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("imatrix")
        return out

    def fake_quantize(gguf, out, qtype, log, matrix=None, recipe=None, protect=None, *,
                      overwrite=False, verify_fn=None, **_kw):
        if overwrite or not out.exists():
            calls.append(("quantize", out.name))
            partial = llamacpp._partial_gguf(out)
            partial.parent.mkdir(parents=True, exist_ok=True)
            partial.write_text(f"quant:{qtype}")
            try:
                if verify_fn is not None:
                    verify_fn(partial, [])
            except BaseException:
                partial.unlink(missing_ok=True)
                raise
            partial.replace(out)
        return out

    monkeypatch.setattr(llamacpp, "convert", fake_convert)
    monkeypatch.setattr(llamacpp, "imatrix", fake_imatrix)
    monkeypatch.setattr(llamacpp, "quantize", fake_quantize)
    monkeypatch.setattr(
        llamacpp,
        "verify_gguf",
        verify_gguf_fn or (lambda path, **_kw: {"tensors": 1, "checked_float_tensors": 0}),
    )
    return calls


def test_build_caches_invalidates_stale_and_protects_good_artifacts_on_gate_failure(tmp_path, monkeypatch):
    calls = fake_tools(monkeypatch)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"model_type": "gemma4"}')
    out_dir = tmp_path / "out"

    files = llamacpp.build(ckpt, out_dir, "trial001", ["q4_k_m", "Q8_0"])
    assert sorted(files) == ["Q4_K_M", "Q8_0"] and all(f.exists() for f in files.values())
    assert [c[0] for c in calls] == ["convert", "imatrix", "quantize", "quantize"]
    assert not (out_dir / "trial001-full.gguf").exists()

    # Exact rerun: manifest matches, nothing rebuilt.
    calls.clear()
    llamacpp.build(ckpt, out_dir, "trial001", ["Q4_K_M", "Q8_0"])
    assert calls == []

    # Changing recipe invalidates only the quants; imatrix is preserved (not rebuilt).
    calls.clear()
    llamacpp.build(ckpt, out_dir, "trial001", ["Q4_K_M", "Q8_0"], recipe=["--pure"])
    assert calls == [
        ("convert", "trial001-full.gguf"),
        ("quantize", "trial001-Q4_K_M.gguf"),
        ("quantize", "trial001-Q8_0.gguf"),
    ]

    # Changing imatrix_chunks invalidates imatrix + sub-8-bit quants, NOT Q8_0.
    calls.clear()
    llamacpp.build(ckpt, out_dir, "trial001", ["Q4_K_M", "Q8_0"], recipe=["--pure"], imatrix_chunks=100)
    assert calls == [
        ("convert", "trial001-full.gguf"),
        ("imatrix", "trial001-imatrix.gguf"),
        ("quantize", "trial001-Q4_K_M.gguf"),
    ]

    # Updating tokenizer.json invalidates stale keep_full full.gguf as well as imatrix/quants.
    calls.clear()
    llamacpp.build(ckpt, out_dir, "trial001", ["Q6_K"], recipe=["--pure"], imatrix_chunks=100, keep_full=True)
    assert (out_dir / "trial001-full.gguf").exists()
    (ckpt / "tokenizer.json").write_text('{"version": "2"}')
    calls.clear()
    llamacpp.build(ckpt, out_dir, "trial001", ["Q8_0"], recipe=["--pure"], keep_full=True)
    assert calls == [("convert", "trial001-full.gguf"), ("quantize", "trial001-Q8_0.gguf")]

    # Newly requested gates on already-cached quants MUST still execute (never silently skipped).
    calls.clear()
    smoke_ran = []
    monkeypatch.setattr(llamacpp, "smoke_check", lambda path, log, **_kw: smoke_ran.append(path.name) or {"checked": 4, "failures": []})
    llamacpp.build(ckpt, out_dir, "trial001", ["Q8_0"], recipe=["--pure"], keep_full=True, verify_smoke=True)
    assert calls == []  # did not requantize Q8_0
    assert smoke_ran == ["trial001-Q8_0.gguf"]
    # Second run with verify_smoke=True hits the recorded gate and does not re-run smoke_check.
    smoke_ran.clear()
    llamacpp.build(ckpt, out_dir, "trial001", ["Q8_0"], recipe=["--pure"], keep_full=True, verify_smoke=True)
    assert smoke_ran == []

    # Failed verification gate MUST NOT publish a poisoned file or destroy prior good Q4_K_M,
    # and rerunning MUST NOT silently accept the failed build.
    good_q4 = out_dir / "trial001-Q4_K_M.gguf"
    good_q4.write_text("prior-good-q4")
    monkeypatch.setattr(
        llamacpp,
        "verify_gguf",
        lambda path, **_kw: (_ for _ in ()).throw(SystemExit("NaN tensor")),
    )
    with pytest.raises(SystemExit, match="NaN tensor"):
        llamacpp.build(ckpt, out_dir, "trial001", ["Q4_K_M"], recipe=["--pure"], imatrix_chunks=100)
    assert good_q4.read_text() == "prior-good-q4"
    assert not llamacpp._partial_gguf(good_q4).exists()
    with pytest.raises(SystemExit, match="NaN tensor"):
        llamacpp.build(ckpt, out_dir, "trial001", ["Q4_K_M"], recipe=["--pure"], imatrix_chunks=100)


def test_rebuilt_quant_clears_stale_kld_from_manifest(tmp_path, monkeypatch):
    calls = fake_tools(monkeypatch)
    cal = tmp_path / "raw.txt"
    cal.write_text("hello world\n")
    monkeypatch.setattr(llamacpp, "calibration_text", lambda path: cal)
    kld_runs = []

    def fake_kld(ref, q, text, log, *, max_mean_kld=None, base_kld=None, **_kw):
        val = 0.01 if not kld_runs else 9.9
        kld_runs.append((q.name, val))
        if max_mean_kld is not None and val > max_mean_kld:
            raise SystemExit(f"GGUF KLD gate failed: {val} > {max_mean_kld}")
        return {"mean_kld": val}

    monkeypatch.setattr(llamacpp, "kld_check", fake_kld)
    out_dir = tmp_path / "out"
    # 1. Build with KLD on -> records 0.01.
    llamacpp.build(tmp_path / "ckpt", out_dir, "m", ["Q4_K_M"], verify_kld=True, max_mean_kld=0.05)
    assert len(kld_runs) == 1
    # 2. Rebuild with different recipe and verify_kld=False -> MUST clear old 0.01 KLD.
    llamacpp.build(tmp_path / "ckpt", out_dir, "m", ["Q4_K_M"], recipe=["--pure"], verify_kld=False)
    # 3. Rerun with verify_kld=True and limit 0.05 -> MUST re-measure (and fail on 9.9).
    with pytest.raises(SystemExit, match="GGUF KLD gate failed"):
        llamacpp.build(tmp_path / "ckpt", out_dir, "m", ["Q4_K_M"], recipe=["--pure"], verify_kld=True, max_mean_kld=0.05)
    assert len(kld_runs) == 2
    assert calls  # sanity check


def test_real_quantize_preserves_prior_output_and_deletes_partial_on_verify_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(llamacpp, "_tool", lambda name: name)
    monkeypatch.setattr(llamacpp, "default_recipe", lambda gguf, qtype: [])

    def fake_run(command, log, **_kw):
        Path(command[-2]).write_bytes(b"corrupt-partial")

    monkeypatch.setattr(llamacpp, "_run", fake_run)
    out = tmp_path / "model-Q6_K.gguf"
    out.write_bytes(b"known-good-q6")
    with pytest.raises(SystemExit, match="gate failed"):
        llamacpp.quantize(
            tmp_path / "full.gguf", out, "Q6_K", tmp_path / "log", overwrite=True,
            verify_fn=lambda p, _prot: (_ for _ in ()).throw(SystemExit("gate failed")),
        )
    assert out.read_bytes() == b"known-good-q6"
    assert not llamacpp._partial_gguf(out).exists()


def test_build_does_not_bless_legacy_pre_manifest_imatrix(tmp_path, monkeypatch):
    calls = fake_tools(monkeypatch)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    # Pre-existing legacy imatrix with no manifest entry must be rebuilt, not stamped as current.
    (out_dir / "m-imatrix.gguf").write_text("legacy-raw-imatrix")
    llamacpp.build(tmp_path / "ckpt", out_dir, "m", ["Q4_K_M"])
    assert ("imatrix", "m-imatrix.gguf") in calls


def test_build_skips_imatrix_at_8_bits(tmp_path, monkeypatch):
    calls = fake_tools(monkeypatch)
    llamacpp.build(tmp_path / "ckpt", tmp_path / "out", "t", ["Q8_0"])
    assert [c[0] for c in calls] == ["convert", "quantize"]


def test_gguf_row_needs_a_tokenizer(tmp_path):
    with pytest.raises(SystemExit, match="tokenizer"):
        qualify("m.gguf", tmp_path / "row", backend="llamacpp", kl=False)


def test_imatrix_atomic_flags_relative_path_and_ppl_gate(tmp_path, monkeypatch):
    runs = []
    cal = tmp_path / "calibration.txt"
    cal.write_text("hello world\n")

    monkeypatch.setattr(llamacpp, "_tool", lambda name: name)
    monkeypatch.setattr(llamacpp, "calibration_text", lambda path: cal)
    monkeypatch.setattr(llamacpp, "validate_imatrix", lambda path, **kw: {"in_sum2_tensors": 1})

    def fake_run(command, log, **kwargs):
        runs.append((command, kwargs))
        out_p = Path(command[command.index("-o") + 1])
        assert out_p.name.endswith(".partial.gguf")
        out_p.write_bytes(b"fake-im")
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as f:
            f.write("Final estimate: PPL = 12.50 +/- 0.5\n")

    monkeypatch.setattr(llamacpp, "_run", fake_run)
    im_out = tmp_path / "imatrix.gguf"
    llamacpp.imatrix(tmp_path / "m.gguf", im_out, tmp_path / "log", parse_special=True, chunks=64, max_ppl=100.0)
    assert im_out.exists()
    cmd, kw = runs[0]
    assert "-ngl" not in cmd  # lets -fit on dynamically offload layers on smaller GPUs
    assert "-lzm" in cmd and "auto" in cmd
    assert "-fit" in cmd and "on" in cmd
    assert "--parse-special" in cmd
    assert cmd[cmd.index("--chunks") + 1] == "64"
    # Relative -f with cwd=text.parent avoids embedding local paths into GGUF metadata.
    assert cmd[cmd.index("-f") + 1] == cal.name
    assert kw.get("cwd") == cal.parent

    # PPL gate fails closed on high PPL, NaN/Inf (even when max_ppl=None), and missing PPL.
    for bad_line, limit, match in (
        ("Final estimate: PPL = 1865.81 +/- 17.3\n", 150.0, "PPL too high"),
        ("Final estimate: PPL = nan +/- nan\n", None, "non-finite"),
        ("Final estimate: PPL = inf +/- inf\n", None, "non-finite"),
        ("no ppl line at all\n", 150.0, "missing"),
    ):
        def fake_bad_run(command, log, _line=bad_line, **kwargs):
            Path(command[command.index("-o") + 1]).write_bytes(b"fake-im")
            with open(log, "a") as f:
                f.write(_line)

        monkeypatch.setattr(llamacpp, "_run", fake_bad_run)
        bad_out = tmp_path / f"bad-{abs(hash((bad_line, limit)))}.gguf"
        with pytest.raises(SystemExit, match=match):
            llamacpp.imatrix(tmp_path / "m.gguf", bad_out, tmp_path / "log2", max_ppl=limit)
        assert not bad_out.exists()
        assert not llamacpp._partial_gguf(bad_out).exists()


def test_serve_uses_fit_without_explicit_c0_and_respects_env(tmp_path, monkeypatch):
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

    monkeypatch.delenv("SPELLBREAKER_LLAMA_CONTEXT", raising=False)
    monkeypatch.setattr(llamacpp, "_tool", lambda name: name)
    monkeypatch.setattr(llamacpp.subprocess, "Popen", lambda cmd, **kw: popen_cmds.append(cmd) or FakeProc())
    monkeypatch.setattr(llamacpp.urllib.request, "urlopen", lambda url, timeout=5: FakeResp())

    with llamacpp.serve(str(tmp_path / "m.gguf"), tmp_path / "srv.log"):
        pass
    # Omitting -c lets --fit dynamically size context to VRAM (explicit -c 0 disables reduction).
    assert "-c" not in popen_cmds[0]
    assert "-fit" in popen_cmds[0] and "--fit-ctx" in popen_cmds[0]

    monkeypatch.setenv("SPELLBREAKER_LLAMA_CONTEXT", "32768")
    with llamacpp.serve(str(tmp_path / "m.gguf"), tmp_path / "srv.log", parallel=4):
        pass
    assert popen_cmds[1][popen_cmds[1].index("-c") + 1] == str(32768 * 4)


def test_quantize_and_build_parse_gguf_reader_once_and_dedupe_moe_protect(tmp_path, monkeypatch):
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
                types.SimpleNamespace(name="blk.0.ffn_gate_up_exps.weight"),
                types.SimpleNamespace(name="blk.0.attn_output.weight"),
            ]
            self.fields = {
                "general.architecture": FakeField("llama"),
                "llama.block_count": FakeField(1),
            }

    class FakeNameMap:
        def get_type_and_name(self, candidate, try_suffixes=()):
            if "o_proj" in candidate:
                return (types.SimpleNamespace(name="ATTN_OUT"), "blk.0.attn_output.weight")
            if "experts.gate_up_proj" in candidate:
                return (types.SimpleNamespace(name="FFN_GATE_UP_EXP"), "blk.0.ffn_gate_up_exps")
            if "exotic_dispatch" in candidate:
                return (types.SimpleNamespace(name="FFN_GATE_INP"), "blk.0.ffn_gate_inp")
            return None

    fake_gguf = types.SimpleNamespace(
        GGUFReader=FakeReader,
        MODEL_ARCH_NAMES={"LLAMA": "llama"},
        get_tensor_name_map=lambda arch, n: FakeNameMap(),
    )
    monkeypatch.setattr(llamacpp, "_gguf_py", lambda: fake_gguf)
    monkeypatch.setattr(llamacpp, "_tool", lambda name: name)
    verified_protected = []
    monkeypatch.setattr(
        llamacpp,
        "verify_gguf",
        lambda path, *, ref_gguf=None, expected_high_precision=None: (
            verified_protected.append(expected_high_precision) or {"tensors": 3, "checked_float_tensors": 0}
        ),
    )

    def touch_out(_a, out, _log, **_kw):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("")
        return out

    commands = []

    def fake_run(command, log, **_kw):
        commands.append(command)
        out_p = Path(command[-2])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("")

    monkeypatch.setattr(llamacpp, "_run", fake_run)
    monkeypatch.setattr(llamacpp, "convert", touch_out)
    monkeypatch.setattr(llamacpp, "imatrix", touch_out)

    # Attention-only edit on MoE: CLI omits redundant per-tensor flags under default_recipe.
    llamacpp.quantize(tmp_path / "full.gguf", tmp_path / "q4.gguf", "Q4_K_M", tmp_path / "log",
                      protect=["model.layers.0.self_attn.o_proj.weight"])
    assert len(reader_calls) == 1
    assert not any("attn_output" in a for a in commands[0])
    assert llamacpp.DEFAULT_MOE_TENSOR_TYPE in commands[0]

    # 3D stacked expert maps without .weight suffix and triggers MoE expert guard unless opted in.
    assert llamacpp.gguf_names(tmp_path / "full.gguf", ["model.language_model.layers.0.mlp.experts.gate_up_proj"]) == [
        "blk.0.ffn_gate_up_exps.weight"
    ]
    with pytest.raises(SystemExit, match="routed-expert"):
        llamacpp.quantize(tmp_path / "full.gguf", tmp_path / "q4b.gguf", "Q4_K_M", tmp_path / "log",
                          protect=["model.language_model.layers.0.mlp.experts.gate_up_proj"])

    # Architecture routers mapped to FFN_GATE_INP are skipped automatically regardless of HF naming.
    assert llamacpp.gguf_names(
        tmp_path / "full.gguf",
        ["model.layers.0.self_attn.o_proj.weight", "model.layers.0.exotic_dispatch.weight"],
    ) == ["blk.0.attn_output.weight"]

    # Unmapped edited weights fail loudly instead of silently dropping protection.
    with pytest.raises(SystemExit, match="could not map"):
        llamacpp.gguf_names(tmp_path / "full.gguf", ["model.layers.0.unknown_proj.weight"])

    # In build(), full.gguf is parsed once AND verify_gguf still audits MoE-covered edited tensors.
    reader_calls.clear()
    llamacpp.build(tmp_path / "ckpt", tmp_path / "out", "m", ["Q4_K_M", "Q5_K_M"],
                   protect=["model.layers.0.self_attn.o_proj.weight"])
    assert len(reader_calls) == 1
    assert verified_protected == [["blk.0.attn_output.weight"], ["blk.0.attn_output.weight"]]


def test_verify_quantize_log_allows_gemma4_upward_fallback_and_rejects_unusual_f16():
    # Real llama-quant.cpp:492-507 format for Gemma-4 26B-A4B (moe_intermediate_size=704).
    gemma26b_log = (
        "llama_model_loader: file 'full.gguf' falling back to buffered I/O\n"
        "warning: blk.0.ffn_down_exps.weight           - ncols    704 not divisible by 256 "
        "(required for type    q4_K) -> falling back to    q5_0\n"
        "warning: blk.1.ffn_down_exps.weight           - ncols    704 not divisible by 256 "
        "(required for type    q6_K) -> falling back to    q8_0\n"
    )
    res = llamacpp.verify_quantize_log(gemma26b_log)
    assert len(res["upward_fallbacks"]) == 2 and res["unexpected_fallbacks"] == []

    # Unusual-shape F16 fallback (ncols % 32 != 0) must fail unless allow_fallback=True.
    bad_log = (
        "warning: blk.0.ple_conv1d.weight              - ncols     15 not divisible by 256 "
        "(required for type    q4_K) (WARNING: must use F16 due to unusual shape) -> falling back to     f16\n"
    )
    with pytest.raises(SystemExit, match="unexpected tensor fallbacks"):
        llamacpp.verify_quantize_log(bad_log)
    assert len(llamacpp.verify_quantize_log(bad_log, allow_fallback=True)["unexpected_fallbacks"]) == 1


def test_validate_imatrix_and_verify_gguf_hermetic(tmp_path, monkeypatch):
    def make_tensor(name: str, ttype: str, data: np.ndarray, shape: tuple[int, ...] | None = None):
        return types.SimpleNamespace(
            name=name,
            tensor_type=types.SimpleNamespace(name=ttype),
            data=data,
            shape=shape or data.shape,
        )

    readers: dict[str, object] = {}

    class FakeReader:
        def __init__(self, path):
            src = readers[str(path)]
            self.tensors = src["tensors"]
            self.fields = src.get("fields", {})

    monkeypatch.setattr(llamacpp, "_gguf_py", lambda: types.SimpleNamespace(GGUFReader=FakeReader))

    # 1. validate_imatrix: valid MoE, zero-count routed expert, and NaN in_sum2.
    chunk_f = types.SimpleNamespace(contents=lambda: 10)
    readers["good_im"] = {
        "fields": {"imatrix.chunk_count": chunk_f},
        "tensors": [
            make_tensor("blk.0.ffn_down_exps.weight.in_sum2", "F32", np.ones((4, 8), dtype=np.float32)),
            make_tensor("blk.0.ffn_down_exps.weight.counts", "F32", np.array([[5.0], [12.0], [8.0], [3.0]], dtype=np.float32)),
        ],
    }
    stats = llamacpp.validate_imatrix(Path("good_im"))
    assert stats["zero_experts"] == 0 and stats["min_expert_count"] == 3.0 and stats["chunk_count"] == 10

    readers["zero_im"] = {
        "tensors": [
            make_tensor("blk.0.ffn_down_exps.weight.in_sum2", "F32", np.ones((4, 8), dtype=np.float32)),
            make_tensor("blk.0.ffn_down_exps.weight.counts", "F32", np.array([[5.0], [0.0], [8.0], [3.0]], dtype=np.float32)),
        ],
    }
    with pytest.raises(SystemExit, match="0 calibration activations"):
        llamacpp.validate_imatrix(Path("zero_im"))
    assert llamacpp.validate_imatrix(Path("zero_im"), allow_zero_experts=True)["zero_experts"] == 1

    nan_vals = np.ones((4, 8), dtype=np.float32)
    nan_vals[0, 1] = np.nan
    readers["nan_im"] = {
        "tensors": [
            make_tensor("blk.0.ffn_down_exps.weight.in_sum2", "F32", nan_vals),
            make_tensor("blk.0.ffn_down_exps.weight.counts", "F32", np.ones((4, 1), dtype=np.float32)),
        ],
    }
    with pytest.raises(SystemExit, match="NaN/Inf"):
        llamacpp.validate_imatrix(Path("nan_im"))

    # 2. verify_gguf: F32, BF16 raw uint8->uint16 NaN/Inf, ref completeness, and protected type audit.
    ref_p = tmp_path / "ref.gguf"
    ref_p.write_text("")
    good_bf16 = np.array([0x3F80, 0x4000], dtype=np.uint16).view(np.uint8)  # 1.0, 2.0 in BF16
    nan_bf16 = np.array([0x3F80, 0x7FC0], dtype=np.uint16).view(np.uint8)   # 1.0, NaN in BF16

    readers[str(ref_p)] = {
        "tensors": [
            make_tensor("blk.0.attn_norm.weight", "F32", np.ones(8, dtype=np.float32)),
            make_tensor("blk.0.attn_q.weight", "BF16", good_bf16, shape=(2,)),
        ],
    }
    readers["good_q"] = {
        "tensors": [
            make_tensor("blk.0.attn_norm.weight", "F32", np.ones(8, dtype=np.float32)),
            make_tensor("blk.0.attn_q.weight", "Q8_0", np.zeros(8, dtype=np.uint8), shape=(2,)),
        ],
    }
    assert llamacpp.verify_gguf(Path("good_q"), ref_gguf=ref_p, expected_high_precision=["blk.0.attn_q.weight"]) == {
        "tensors": 2,
        "checked_float_tensors": 1,
    }

    # Protected tensor demoted to Q6_K fails ground-truth GGUF audit.
    readers["demoted_q"] = {
        "tensors": [
            make_tensor("blk.0.attn_norm.weight", "F32", np.ones(8, dtype=np.float32)),
            make_tensor("blk.0.attn_q.weight", "Q6_K", np.zeros(8, dtype=np.uint8), shape=(2,)),
        ],
    }
    with pytest.raises(SystemExit, match="not kept at >=Q8_0"):
        llamacpp.verify_gguf(Path("demoted_q"), ref_gguf=ref_p, expected_high_precision=["blk.0.attn_q.weight"])

    # Missing tensor relative to ref_gguf fails.
    readers["missing_t"] = {"tensors": [make_tensor("blk.0.attn_norm.weight", "F32", np.ones(8, dtype=np.float32))]}
    with pytest.raises(SystemExit, match="missing="):
        llamacpp.verify_gguf(Path("missing_t"), ref_gguf=ref_p)

    # BF16 NaN caught via uint16 exponent mask.
    readers["bad_bf16"] = {"tensors": [make_tensor("blk.0.attn_q.weight", "BF16", nan_bf16, shape=(2,))]}
    with pytest.raises(SystemExit, match="NaN/Inf"):
        llamacpp.verify_gguf(Path("bad_bf16"))


def test_chat_calibration_interleaves_folds_system_and_checks_v5_specials(tmp_path, monkeypatch):
    from spellbreaker.evals import generate

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    raw = tmp_path / "raw.txt"
    raw.write_text("\n".join(f"RAW_MARKER_{i}: " + ("sample calibration prose content " * 3) for i in range(60)))

    class FakeV5Tokenizer:
        chat_template = "{% for m in messages %}<|turn>{{m.role}}\n{{m.content}}<turn|>{% endfor %}"
        bos_token = "<bos>"
        # Mimics transformers v5 where control tokens live only in added_tokens_decoder.
        all_special_tokens = ["<bos>", "<eos>"]
        added_tokens_decoder = {
            105: types.SimpleNamespace(content="<|turn>", special=True),
            106: types.SimpleNamespace(content="<turn|>", special=True),
        }

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
            if any(m["role"] == "system" for m in messages):
                raise RuntimeError("System role not supported")
            body = "".join(f"<|turn>{m['role']}\n{m['content']}<turn|>\n" for m in messages)
            return f"<bos>{body}"

    monkeypatch.setattr(generate, "load_tokenizer", lambda *_a, **_kw: FakeV5Tokenizer())
    out_p, is_chat = llamacpp.chat_calibration_text(ckpt, tmp_path / "chat_cal.txt", raw_path=raw, max_chars=4000)
    assert is_chat is True
    text = out_p.read_text()
    assert not text.startswith("<bos>")
    assert "<|turn>user" in text
    # Verify raw lines appear OUTSIDE <|turn>...<turn|> blocks in the first half (fails if chat_fraction=1.0).
    import re
    first_half = text[: len(text) // 2]
    outside_turns = re.sub(r"<\|turn>.*?<turn\|>", "", first_half, flags=re.DOTALL)
    assert any(ln.startswith("RAW_MARKER_") for ln in outside_turns.splitlines())


def test_anomalous_joins_ignores_normal_compounds_and_flags_word_glue():
    normal = (
        "End-to-end encryption protects data at-rest and in-transit against state-of-the-art "
        "man-in-the-middle attacks; use `very_long_snake_case_identifier_in_code` as-is."
    )
    assert not llamacpp._has_anomalous_joins(normal)
    broken = (
        "Breaking down the physical_to_the_point_of_nonexistence_to_rebuild_as_spirit and "
        "the-of-to-action across another_glued_prose_paragraph_of_words."
    )
    assert llamacpp._has_anomalous_joins(broken)


def test_kld_check_fails_closed_on_nan_and_uses_lzm_fit(tmp_path, monkeypatch):
    cmds = []
    monkeypatch.setattr(llamacpp, "_tool", lambda name: name)

    def fake_run(command, log, **_kw):
        cmds.append(command)
        if "--kl-divergence-base" in command and "--kl-divergence" not in command:
            Path(command[command.index("--kl-divergence-base") + 1]).write_bytes(b"kld")
        else:
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a") as f:
                f.write("Mean KLD: nan +/- nan\n")

    monkeypatch.setattr(llamacpp, "_run", fake_run)
    with pytest.raises(SystemExit, match="missing or non-finite"):
        llamacpp.kld_check(tmp_path / "ref.gguf", tmp_path / "q.gguf", tmp_path / "t.txt", tmp_path / "log")
    assert all("-lzm" in c and "-fit" in c and "-ngl" not in c for c in cmds)
