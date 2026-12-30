# SPDX-License-Identifier: MIT
"""Unit and end-to-end tests for GGUF weight splicing (`spellbreaker.quant.gguf_splice`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from spellbreaker.quant import _ggml, gguf_splice, llamacpp


def _has_built_llamacpp() -> bool:
    root = llamacpp.root()
    return (
        (root / "build" / "bin" / "llama-quantize").is_file()
        and (
            (root / "build" / "bin" / "libggml-base.so").is_file()
            or (root / "build" / "bin" / "libggml-base.dylib").is_file()
        )
    )


requires_llamacpp = pytest.mark.skipif(
    not _has_built_llamacpp(),
    reason="requires built llama.cpp checkout in SPELLBREAKER_LLAMA_CPP or ~/.cache/spellbreaker",
)


def _write_tiny_llama_hf(
    folder: Path,
    *,
    seed: int = 0,
    n_layers: int = 2,
    hidden: int = 256,
    intermediate: int = 512,
    vocab: int = 512,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    attn_delta_scale: float = 0.0,
    all_weight_noise_scale: float = 0.0,
    norm0_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Write a minimal valid HF Llama checkpoint that llama.cpp's converter handles natively."""
    folder.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "vocab_size": vocab,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (folder / "config.json").write_text(json.dumps(cfg))
    vocab_dict = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for i in range(3, vocab):
        vocab_dict[f"tok{i}"] = i
    tok = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 0, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 2, "content": "</s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first"},
        "post_processor": None,
        "decoder": {"type": "Sequence", "decoders": []},
        "model": {"type": "BPE", "byte_fallback": True, "vocab": vocab_dict, "merges": []},
    }
    (folder / "tokenizer.json").write_text(json.dumps(tok))
    (folder / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
    }))

    g = torch.Generator().manual_seed(seed)
    head_dim = hidden // n_heads
    kv_dim = n_kv_heads * head_dim

    def _w(shape):
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _w((vocab, hidden)),
        "model.norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "lm_head.weight": _w((vocab, hidden)),
    }
    for i in range(n_layers):
        tensors[f"model.layers.{i}.input_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
        tensors[f"model.layers.{i}.post_attention_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
        tensors[f"model.layers.{i}.self_attn.q_proj.weight"] = _w((hidden, hidden))
        tensors[f"model.layers.{i}.self_attn.k_proj.weight"] = _w((kv_dim, hidden))
        tensors[f"model.layers.{i}.self_attn.v_proj.weight"] = _w((kv_dim, hidden))
        tensors[f"model.layers.{i}.self_attn.o_proj.weight"] = _w((hidden, hidden))
        tensors[f"model.layers.{i}.mlp.gate_proj.weight"] = _w((intermediate, hidden))
        tensors[f"model.layers.{i}.mlp.up_proj.weight"] = _w((intermediate, hidden))
        tensors[f"model.layers.{i}.mlp.down_proj.weight"] = _w((hidden, intermediate))

    if attn_delta_scale != 0.0:
        dg = torch.Generator().manual_seed(seed + 999)
        for k in list(tensors):
            if ".self_attn." in k:
                delta = (torch.randn(tensors[k].shape, generator=dg, dtype=torch.float32) * attn_delta_scale).to(
                    torch.bfloat16
                )
                tensors[k] = tensors[k] + delta

    if all_weight_noise_scale != 0.0:
        ng = torch.Generator().manual_seed(seed + 1234)
        for k in list(tensors):
            if tensors[k].ndim >= 2:
                noise = (torch.randn(tensors[k].shape, generator=ng, dtype=torch.float32) * all_weight_noise_scale).to(
                    torch.bfloat16
                )
                tensors[k] = tensors[k] + noise

    if norm0_scale != 1.0:
        tensors["model.layers.0.input_layernorm.weight"] = (
            tensors["model.layers.0.input_layernorm.weight"].float() * norm0_scale
        ).to(torch.bfloat16)

    save_file(tensors, str(folder / "model.safetensors"))
    return tensors


def _convert_and_quantize_donor(
    base_hf: Path,
    work_dir: Path,
    out_gguf: Path,
    rules: list[str],
    ftype: str = "IQ4_XS",
    *,
    split_max_tensors: int = 0,
) -> Path:
    root = llamacpp.root()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    full = work_dir / "base-full.gguf"
    conv_cmd = [
        sys.executable,
        str(root / "convert_hf_to_gguf.py"),
        str(base_hf),
        "--outfile",
        str(full),
        "--outtype",
        "bf16",
    ]
    if split_max_tensors > 0:
        conv_cmd += ["--split-max-tensors", str(split_max_tensors)]
    subprocess.run(conv_cmd, check=True, capture_output=True, text=True)

    rules_file = work_dir / "donor_rules.txt"
    rules_file.write_text("\n".join(rules) + "\n")
    inp_for_q = (
        full.with_name(f"{full.stem}-00001-of-{len(list(work_dir.glob('base-full-*-of-*.gguf'))):05d}.gguf")
        if split_max_tensors > 0
        else full
    )
    q_cmd = [
        str(root / "build" / "bin" / "llama-quantize"),
        "--allow-requantize",
        "--pure",
        "--tensor-type-file",
        str(rules_file),
    ]
    if split_max_tensors > 0:
        q_cmd.append("--keep-split")
    q_cmd += [str(inp_for_q), str(out_gguf), ftype]
    subprocess.run(q_cmd, check=True, capture_output=True, text=True)
    if split_max_tensors > 0:
        shards = sorted(out_gguf.parent.glob(f"{out_gguf.stem}-*-of-*.gguf"))
        assert len(shards) >= 2
        return shards[0]
    return out_gguf


def _read_raw_tensor_bytes(gguf_path: Path) -> tuple[dict[str, tuple[str, bytes]], dict[str, object]]:
    reader = llamacpp._gguf_py().GGUFReader(str(gguf_path))
    tensors: dict[str, tuple[str, bytes]] = {}
    with open(gguf_path, "rb") as f:
        for t in reader.tensors:
            f.seek(int(t.data_offset))
            tensors[t.name] = (t.tensor_type.name.upper(), f.read(int(t.n_bytes)))
    kvs = {
        k: fld.contents()
        for k, fld in reader.fields.items()
        if k not in ("GGUF.version", "GGUF.tensor_count", "GGUF.kv_count")
    }
    return tensors, kvs


def _write_fake_imatrix(path: Path, tensor_cols: dict[str, int]) -> Path:
    gguf_py = llamacpp._gguf_py()
    w = gguf_py.GGUFWriter(str(path), arch="imatrix")
    w.add_array("imatrix.datasets", ["cal.txt"])
    w.add_uint32("imatrix.chunk_count", 16)
    w.add_uint32("imatrix.chunk_size", 512)
    for name, ncols in tensor_cols.items():
        w.add_tensor(f"{name}.in_sum2", np.full((ncols,), 16.0, dtype=np.float32))
        w.add_tensor(f"{name}.counts", np.array([16.0], dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_donor_label_extraction():
    assert gguf_splice.donor_label([Path("Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf")]) == "UD-IQ4_XS"
    assert gguf_splice.donor_label([Path("Model-Q4_K_M.gguf")]) == "Q4_K_M"
    assert gguf_splice.donor_label([Path("Model-UD_Q5_K_XL.gguf")]) == "UD_Q5_K_XL"
    assert gguf_splice.donor_label([Path("custom-mix.gguf")]) == "custom-mix"


@requires_llamacpp
def test_scoped_converter_supports_mtp_architectures_and_disables_force_quant(tmp_path: Path):
    """MTP-capable converters (Qwen3.5/DeepSeek-V4/etc.) must subclass cleanly with model_arch
    and disable tensor_force_quant() so ALL_F32 yields true float weights."""
    fake_donor = gguf_splice.DonorGGUF(arch="test", shards=[], tensor_index={}, label="Q4_K_M")
    for arch in ("Qwen3_5MoeForConditionalGeneration", "DeepseekV4ForCausalLM"):
        cfg_dir = tmp_path / arch
        cfg_dir.mkdir()
        (cfg_dir / "config.json").write_text(json.dumps({"architectures": [arch]}))
        scoped_cls, _, _ = gguf_splice._select_converter_class(cfg_dir, fake_donor)
        assert "model_arch" in scoped_cls.__dict__
        assert scoped_cls.no_mtp is True
        assert scoped_cls.mtp_only is False
        assert scoped_cls.tensor_force_quant(None, "k", "blk.0.attn_q.weight", 0, 2) is False


@requires_llamacpp
def test_verify_gguf_allows_zero_tensor_metadata_shard(tmp_path: Path):
    """`--no-tensor-first-split` produces a valid 0-tensor metadata-only shard 0."""
    gguf_py = llamacpp._gguf_py()
    meta_only = tmp_path / "meta-00001-of-00002.gguf"
    w = gguf_py.GGUFWriter(str(meta_only), arch="llama")
    w.add_name("meta-shard")
    w.add_uint16("split.no", 0)
    w.add_uint16("split.count", 2)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    # Accepted when matching a 0-tensor reference shard; still rejected standalone without ref_gguf.
    llamacpp.verify_gguf(meta_only, ref_gguf=meta_only, expected_types={})
    with pytest.raises(SystemExit, match="has 0 tensors"):
        llamacpp.verify_gguf(meta_only)


@requires_llamacpp
def test_splice_end_to_end_exact_protect_1d_and_cache(tmp_path: Path, monkeypatch):
    base_hf = tmp_path / "base_hf"
    edited_hf = tmp_path / "edited_hf"
    _write_tiny_llama_hf(base_hf, seed=10, attn_delta_scale=0.0, norm0_scale=1.0)
    # Include both 2D attention edits AND a 1D layernorm edit to verify 1D weights are never dropped.
    _write_tiny_llama_hf(edited_hf, seed=10, attn_delta_scale=0.04, norm0_scale=1.5)

    # Heterogeneous donor GGUF (Unsloth Dynamic style mix across attention & FFN).
    donor_path = _convert_and_quantize_donor(
        base_hf,
        tmp_path / "donor_work",
        tmp_path / "Model-UD-IQ4_XS.gguf",
        rules=[
            "^token_embd\\.weight$=iq4_xs",
            "^output\\.weight$=q6_k",
            "^blk\\.0\\.attn_q\\.weight$=bf16",
            "^blk\\.0\\.attn_k\\.weight$=q8_0",
            "^blk\\.0\\.attn_v\\.weight$=q6_k",
            "^blk\\.0\\.attn_output\\.weight$=q4_k",
            "^blk\\.1\\.attn_q\\.weight$=f16",
            "^blk\\.1\\.attn_k\\.weight$=q5_0",
            "^blk\\.1\\.attn_v\\.weight$=iq4_xs",
            "^blk\\.1\\.attn_output\\.weight$=iq4_nl",
            "^blk\\.0\\.ffn_down\\.weight$=q2_0",
            "^blk\\.1\\.ffn_down\\.weight$=mxfp4",
        ],
        ftype="IQ4_XS",
    )

    # Also build a fresh F32 GGUF of edited_hf to verify exact RoPE-permuted attention & 1D norm weights.
    edited_full = tmp_path / "edited-full.gguf"
    subprocess.run(
        [
            sys.executable,
            str(llamacpp.root() / "convert_hf_to_gguf.py"),
            str(edited_hf),
            "--outfile",
            str(edited_full),
            "--outtype",
            "f32",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    # 1. Strict drop-in splice (protect_edited=False).
    out_strict = tmp_path / "out_strict"
    res = gguf_splice.splice(
        edited_hf,
        donor_path,
        out_strict,
        "EditedModel",
        base=str(base_hf),
        protect_edited=False,
    )
    assert res["cached"] is False
    assert res["label"] == "UD-IQ4_XS"
    assert len(res["shards"]) == 1
    assert res["promoted_tensors"] == {}
    assert len(res["spliced_tensors"]) == 9  # 8 attn + 1 edited 1D input_layernorm
    assert "blk.0.attn_norm.weight" in res["spliced_tensors"]
    assert all(c > 0.99 for c in res["spot_check_cosines"].values())
    # Spot-check must prefer blk.N layer tensors over global token_embd/output tables.
    assert all(name.startswith("blk.") for name in res["spot_check_cosines"])

    donor_tensors, donor_kvs = _read_raw_tensor_bytes(donor_path)
    spliced_tensors, spliced_kvs = _read_raw_tensor_bytes(res["first_shard"])

    # Exact per-tensor type parity on EVERY tensor.
    assert {k: t for k, (t, _) in spliced_tensors.items()} == {k: t for k, (t, _) in donor_tensors.items()}
    # Untouched tensors are byte-for-byte identical to donor; edited tensors (including 1D norm) changed.
    edited_set = set(res["spliced_tensors"])
    for name, (_, d_bytes) in donor_tensors.items():
        _, s_bytes = spliced_tensors[name]
        if name in edited_set:
            assert s_bytes != d_bytes, f"edited tensor {name} was not updated"
        else:
            assert s_bytes == d_bytes, f"untouched tensor {name} diverged from donor"

    # Verify edited 1D norm values are actually 1.5, not donor's 1.0.
    norm_vals = np.frombuffer(spliced_tensors["blk.0.attn_norm.weight"][1], dtype=np.float32)
    assert np.allclose(norm_vals, 1.5, atol=1e-3)

    # Verify edited attention tensors (including RoPE-permuted attn_q and attn_k!) match edited_full.
    ggml_lib = _ggml.ggml_lib()
    gguf_py = llamacpp._gguf_py()
    ref_reader = gguf_py.GGUFReader(str(edited_full))
    ref_by_name = {t.name: np.asarray(t.data, dtype=np.float32).reshape(-1) for t in ref_reader.tensors}
    for name in edited_set:
        tname, raw = spliced_tensors[name]
        qtype = gguf_py.GGMLQuantizationType[tname]
        ref_vec = ref_by_name[name]
        got_vec = ggml_lib.dequantize_prefix(raw, qtype, ref_vec.size)
        cos = float(np.dot(ref_vec, got_vec) / (np.linalg.norm(ref_vec) * np.linalg.norm(got_vec)))
        assert cos > 0.99, f"spliced {name} ({tname}) cosine={cos:.4f} too low vs converted edited weights"

    # Metadata updated cleanly while preserving file_type & architecture.
    assert spliced_kvs["general.name"] == "EditedModel"
    assert spliced_kvs["general.quantized_by"] == "spellbreaker"
    assert spliced_kvs["general.file_type"] == donor_kvs["general.file_type"]
    assert spliced_kvs["general.architecture"] == donor_kvs["general.architecture"]

    # Verify llama.cpp's native C++ loader accepts the spliced single-file GGUF cleanly.
    dry = subprocess.run(
        [str(llamacpp.root() / "build" / "bin" / "llama-quantize"), "--dry-run", str(res["first_shard"]), "Q8_0"],
        capture_output=True,
        text=True,
    )
    assert dry.returncode == 0, f"llama.cpp failed to load spliced GGUF:\n{dry.stderr}"

    # Repeat call hits cache.
    res_cached = gguf_splice.splice(
        edited_hf,
        donor_path,
        out_strict,
        "EditedModel",
        base=str(base_hf),
        protect_edited=False,
    )
    assert res_cached["cached"] is True

    # Failed single-shard smoke check on overwrite must NOT poison existing output or manifest.
    orig_bytes = res["first_shard"].read_bytes()
    monkeypatch.setattr(llamacpp, "smoke_check", lambda *_a, **_kw: (_ for _ in ()).throw(SystemExit("boom")))
    with pytest.raises(SystemExit, match="boom"):
        gguf_splice.splice(
            edited_hf,
            donor_path,
            out_strict,
            "EditedModel",
            base=str(base_hf),
            protect_edited=True,
            verify_smoke=True,
            overwrite=True,
        )
    assert res["first_shard"].read_bytes() == orig_bytes
    res_still_cached = gguf_splice.splice(
        edited_hf,
        donor_path,
        out_strict,
        "EditedModel",
        base=str(base_hf),
        protect_edited=False,
    )
    assert res_still_cached["cached"] is True

    # 2. Protected mode (protect_edited=True): upgrades < Q8_0, never downgrades BF16/F16/F32/Q8_0.
    out_prot = tmp_path / "out_prot"
    res_prot = gguf_splice.splice(
        edited_hf,
        donor_path,
        out_prot,
        "EditedModel",
        base=str(base_hf),
        protect_edited=True,
    )
    prot_tensors, _ = _read_raw_tensor_bytes(res_prot["first_shard"])
    assert prot_tensors["blk.0.attn_norm.weight"][0] == "F32"  # NOT downgraded
    assert prot_tensors["blk.0.attn_q.weight"][0] == "BF16"  # NOT downgraded
    assert prot_tensors["blk.1.attn_q.weight"][0] == "F16"   # NOT downgraded
    assert prot_tensors["blk.0.attn_k.weight"][0] == "Q8_0"  # kept at Q8_0
    assert prot_tensors["blk.0.attn_v.weight"][0] == "Q8_0"  # promoted Q6_K -> Q8_0
    assert prot_tensors["blk.0.attn_output.weight"][0] == "Q8_0"  # promoted Q4_K -> Q8_0
    assert prot_tensors["blk.1.attn_v.weight"][0] == "Q8_0"  # promoted IQ4_XS -> Q8_0
    assert prot_tensors["blk.1.attn_output.weight"][0] == "Q8_0"  # promoted IQ4_NL -> Q8_0
    assert set(res_prot["promoted_tensors"].keys()) == {
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.1.attn_k.weight",
        "blk.1.attn_v.weight",
        "blk.1.attn_output.weight",
    }
    for name, (d_type, d_bytes) in donor_tensors.items():
        if name not in edited_set:
            assert prot_tensors[name] == (d_type, d_bytes)


@requires_llamacpp
def test_splice_split_donor_shards_and_discovery(tmp_path: Path, monkeypatch):
    base_hf = tmp_path / "base_hf"
    edited_hf = tmp_path / "edited_hf"
    _write_tiny_llama_hf(base_hf, seed=21, n_layers=2, attn_delta_scale=0.0)
    _write_tiny_llama_hf(edited_hf, seed=21, n_layers=2, attn_delta_scale=0.03)

    split_dir = tmp_path / "split_donor"
    split_dir.mkdir()
    shard0 = _convert_and_quantize_donor(
        base_hf,
        tmp_path / "split_work",
        split_dir / "Tiny-UD-IQ4_XS.gguf",
        rules=["^blk\\.0\\.attn_q\\.weight$=q6_k", "^blk\\.1\\.attn_output\\.weight$=q5_0"],
        ftype="IQ4_XS",
        split_max_tensors=12,
    )
    all_donor_shards = gguf_splice.resolve_donor_shards(shard0)
    assert len(all_donor_shards) >= 2
    assert gguf_splice.resolve_donor_shards(all_donor_shards[1]) == all_donor_shards
    assert gguf_splice.resolve_donor_shards(split_dir) == all_donor_shards

    out_dir = tmp_path / "spliced_split"
    res = gguf_splice.splice(edited_hf, split_dir, out_dir, "TinyEdited", base=str(base_hf))
    assert len(res["shards"]) == len(all_donor_shards)
    edited_set = set(res["spliced_tensors"])
    for idx, (d_shard, o_shard) in enumerate(zip(all_donor_shards, res["shards"])):
        dt, dk = _read_raw_tensor_bytes(d_shard)
        ot, ok = _read_raw_tensor_bytes(o_shard)
        assert ok["split.no"] == dk["split.no"]
        assert ok["split.count"] == dk["split.count"]
        # Shard 0 always sets metadata; later shards update existing keys without injecting extras.
        if idx == 0 or "general.name" in dk:
            assert ok["general.name"] == "TinyEdited"
        else:
            assert "general.name" not in ok
        if idx == 0 or "general.quantized_by" in dk:
            assert ok["general.quantized_by"] == "spellbreaker"
        else:
            assert "general.quantized_by" not in ok
        assert {k: t for k, (t, _) in ot.items()} == {k: t for k, (t, _) in dt.items()}
        for name, (_, db) in dt.items():
            if name in edited_set:
                assert ot[name][1] != db
            else:
                assert ot[name][1] == db

    dry_split = subprocess.run(
        [str(llamacpp.root() / "build" / "bin" / "llama-quantize"), "--dry-run", str(res["first_shard"]), "Q8_0"],
        capture_output=True,
        text=True,
    )
    assert dry_split.returncode == 0, f"llama.cpp failed to load split spliced GGUF:\n{dry_split.stderr}"

    # Multi-shard failed smoke check must invalidate the manifest so retry never falsely hits cache.
    monkeypatch.setattr(llamacpp, "smoke_check", lambda *_a, **_kw: (_ for _ in ()).throw(SystemExit("split-boom")))
    with pytest.raises(SystemExit, match="split-boom"):
        gguf_splice.splice(
            edited_hf, split_dir, out_dir, "TinyEdited", base=str(base_hf), verify_smoke=True, overwrite=True
        )
    res_after = gguf_splice.splice(edited_hf, split_dir, out_dir, "TinyEdited", base=str(base_hf))
    assert res_after["cached"] is False

    # Removing one shard must fail loudly.
    all_donor_shards[-1].unlink()
    with pytest.raises(SystemExit, match="missing 1 shard"):
        gguf_splice.resolve_donor_shards(all_donor_shards[0])


@requires_llamacpp
def test_splice_safety_gates(tmp_path: Path):
    base_hf = tmp_path / "base_hf"
    noisy_hf = tmp_path / "noisy_hf"
    edited_hf = tmp_path / "edited_hf"
    _write_tiny_llama_hf(base_hf, seed=1, attn_delta_scale=0.0)
    _write_tiny_llama_hf(edited_hf, seed=1, attn_delta_scale=0.03)
    # 30%-noise sibling (cosine ~0.957): must be rejected by tightened per-type cosine thresholds.
    _write_tiny_llama_hf(noisy_hf, seed=1, all_weight_noise_scale=0.015)

    noisy_donor = _convert_and_quantize_donor(
        noisy_hf, tmp_path / "noisy_work", tmp_path / "noisy-Q4_K_M.gguf", rules=[], ftype="Q4_K_M"
    )
    with pytest.raises(SystemExit, match="base-model verification failed"):
        gguf_splice.splice(edited_hf, noisy_donor, tmp_path / "noisy_out", "X", base=str(base_hf))

    # Scaled donor tensor (.scale companion) must be refused EVEN with protect_edited=True.
    base_donor = _convert_and_quantize_donor(
        base_hf, tmp_path / "scale_work", tmp_path / "Base-Q6_K.gguf", rules=[], ftype="Q6_K"
    )
    donor_obj = gguf_splice.open_donor(base_donor)
    fake_tensor_index = dict(donor_obj.tensor_index)
    fake_tensor_index["blk.0.attn_q.scale"] = donor_obj.tensor_index["blk.0.attn_q.weight"]
    scaled_donor = gguf_splice.DonorGGUF(
        arch=donor_obj.arch,
        shards=donor_obj.shards,
        tensor_index=fake_tensor_index,
        label=donor_obj.label,
    )
    with pytest.raises(SystemExit, match="externally scaled donor storage"):
        gguf_splice.resolve_target_types(
            scaled_donor, {"blk.0.attn_q.weight": (256, 256)}, protect_edited=True
        )

    # Self-overwrite guard and missing imatrix guard.
    with pytest.raises(SystemExit, match="output path overlaps donor"):
        gguf_splice.splice(edited_hf, base_donor, base_donor.parent, "Base", base=str(base_hf))
    with pytest.raises(SystemExit, match="file does not exist"):
        gguf_splice.splice(
            edited_hf, base_donor, tmp_path / "miss_im", "X", base=str(base_hf), imatrix_path=tmp_path / "nope.gguf"
        )


@requires_llamacpp
def test_splice_imatrix_gates(tmp_path: Path):
    base_hf = tmp_path / "base_hf"
    edited_hf = tmp_path / "edited_hf"
    _write_tiny_llama_hf(base_hf, seed=2, attn_delta_scale=0.0)
    _write_tiny_llama_hf(edited_hf, seed=2, attn_delta_scale=0.03)

    # Hard imatrix types (e.g. IQ2_XXS) must never bypass imatrix check even on token_embd/output.
    gguf_py = llamacpp._gguf_py()
    lib = _ggml.ggml_lib()
    assert gguf_splice._requires_imatrix("token_embd.weight", gguf_py.GGMLQuantizationType.IQ2_XXS, lib)
    assert not gguf_splice._requires_imatrix("token_embd.weight", gguf_py.GGMLQuantizationType.IQ3_XXS, lib)
    with pytest.raises(SystemExit, match="strictly requires an importance matrix"):
        lib.quantize(np.zeros((256, 256), dtype=np.float32), gguf_py.GGMLQuantizationType.IQ2_XXS, imatrix=None)

    # IQ3_XXS on edited attention requires --gguf-imatrix, succeeds when provided.
    im_path = _write_fake_imatrix(
        tmp_path / "donor-imatrix.gguf",
        {
            "blk.0.attn_q.weight": 256,
            "blk.0.attn_k.weight": 256,
            "blk.0.attn_v.weight": 256,
            "blk.0.attn_output.weight": 256,
            "blk.1.attn_q.weight": 256,
            "blk.1.attn_k.weight": 256,
            "blk.1.attn_v.weight": 256,
            "blk.1.attn_output.weight": 256,
            "blk.0.ffn_gate.weight": 256,
            "blk.0.ffn_up.weight": 256,
            "blk.0.ffn_down.weight": 512,
            "blk.1.ffn_gate.weight": 256,
            "blk.1.ffn_up.weight": 256,
            "blk.1.ffn_down.weight": 512,
        },
    )
    root = llamacpp.root()
    full_base = tmp_path / "iq_full.gguf"
    subprocess.run(
        [
            sys.executable,
            str(root / "convert_hf_to_gguf.py"),
            str(base_hf),
            "--outfile",
            str(full_base),
            "--outtype",
            "bf16",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    iq_donor = tmp_path / "Base-UD-IQ3_XXS.gguf"
    subprocess.run(
        [
            str(root / "build" / "bin" / "llama-quantize"),
            "--allow-requantize",
            "--pure",
            "--imatrix",
            str(im_path),
            "--tensor-type",
            "^blk\\.0\\.attn_q\\.weight$=iq3_xxs",
            str(full_base),
            str(iq_donor),
            "Q4_K_M",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    with pytest.raises(SystemExit, match="require an importance matrix"):
        gguf_splice.splice(edited_hf, iq_donor, tmp_path / "iq_fail", "E", base=str(base_hf))

    res_im = gguf_splice.splice(
        edited_hf, iq_donor, tmp_path / "iq_ok", "E", base=str(base_hf), imatrix_path=im_path
    )
    iq_tensors, _ = _read_raw_tensor_bytes(res_im["first_shard"])
    assert iq_tensors["blk.0.attn_q.weight"][0] == "IQ3_XXS"


@requires_llamacpp
def test_cli_quantize_gguf_onto_disambiguation_and_flags(tmp_path: Path, monkeypatch):
    from spellbreaker import cli

    base_hf = tmp_path / "base_hf"
    edited_hf = tmp_path / "edited_hf"
    _write_tiny_llama_hf(base_hf, seed=31, attn_delta_scale=0.0)
    _write_tiny_llama_hf(edited_hf, seed=31, attn_delta_scale=0.03)
    donor_a = _convert_and_quantize_donor(
        base_hf, tmp_path / "cli_work_a", tmp_path / "VendorA-Q6_K.gguf", rules=[], ftype="Q6_K"
    )
    donor_b = _convert_and_quantize_donor(
        base_hf,
        tmp_path / "cli_work_b",
        tmp_path / "VendorB-Q6_K.gguf",
        rules=["^blk\\.0\\.attn_q\\.weight$=q8_0"],
        ftype="Q6_K",
    )

    # Incompatible flag combinations fail fast.
    monkeypatch.setattr(
        sys, "argv", ["spellbreaker", "quantize", str(edited_hf), "--gguf", "Q6_K", "--gguf-imatrix", "im.gguf"]
    )
    with pytest.raises(SystemExit, match="--gguf-imatrix only applies to --gguf-onto"):
        cli.main()

    monkeypatch.setattr(
        sys,
        "argv",
        ["spellbreaker", "quantize", str(edited_hf), "--gguf-onto", str(donor_a), "--gguf-recipe", ""],
    )
    with pytest.raises(SystemExit, match="--gguf-recipe only apply to --gguf"):
        cli.main()

    # Two separate runs with the same --name and different *-Q6_K.gguf donors must not collide.
    runs_dir = tmp_path / "runs"
    out_paths: list[Path] = []
    keys: list[str] = []
    for donor in (donor_a, donor_b):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "spellbreaker",
                "quantize",
                str(edited_hf),
                "--base",
                str(base_hf),
                "--gguf-onto",
                str(donor),
                "--no-eval",
                "--runs",
                str(runs_dir),
                "--name",
                "cli-splice",
            ],
        )
        cli.main()
        summary = json.loads((runs_dir / "cli-splice" / "summary.json").read_text())
        onto = summary["gguf_onto"]
        assert len(onto) == 1
        key, shards = next(iter(onto.items()))
        assert key.startswith("onto-Q6_K-")
        keys.append(key)
        out_paths.append(Path(shards[0]))
    assert len(set(keys)) == 2
    assert len({p.resolve() for p in out_paths}) == 2
    assert all(p.is_file() for p in out_paths)
