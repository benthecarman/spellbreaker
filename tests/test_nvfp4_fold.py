# SPDX-License-Identifier: MIT
"""Unit tests for scale-preserving QAT NVFP4 attention LoRA folding and atomic shard upload."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from spellbreaker.distill import release as release_mod
from spellbreaker.distill import run as distill_run
from spellbreaker.quant.nvfp4_fold import (
    E2M1_MIDS,
    IDX_TO_NIBBLE,
    NVFP4_BLOCK,
    build_folded_nvfp4_checkpoint,
    check_nvfp4_fold_compatibility,
    dequant_nvfp4,
    fold_lora_into_qat_nvfp4,
    pack_nvfp4_nibbles,
    unpack_nvfp4_nibbles,
)


def _make_synthetic_qat_layer(M: int = 64, K: int = 512, r: int = 8, rel_delta: float = 0.015, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    w_bf16 = torch.randn(M, K, generator=g) * 0.02
    s2 = torch.tensor([float(w_bf16.abs().max().item()) / 2688.0], dtype=torch.float32)
    blk_amax = w_bf16.reshape(M, K // NVFP4_BLOCK, NVFP4_BLOCK).abs().amax(dim=-1)
    w_scale = (blk_amax / (6.0 * s2)).clamp(min=2.0**-9, max=448.0).to(torch.float8_e4m3fn)
    sigma = (w_scale.float() * s2).repeat_interleave(NVFP4_BLOCK, dim=1)
    packed = pack_nvfp4_nibbles(IDX_TO_NIBBLE[torch.bucketize(w_bf16 / sigma.clamp(min=1e-30), E2M1_MIDS)])

    A = torch.randn(r, K, generator=g)
    B = torch.randn(M, r, generator=g)
    scale = rel_delta * float(w_bf16.norm().item()) / float((B @ A).norm().item())
    return w_bf16.to(torch.bfloat16), packed, w_scale, s2, A, B, scale


def _make_mini_sharded_release(tmp_path: Path):
    mod = "model.language_model.layers.0.self_attn.q_proj"
    gate_mod = "model.language_model.layers.0.self_attn.gate_proj"
    w_bf16, packed, w_scale, s2, A, B, scale = _make_synthetic_qat_layer(M=32, K=256, r=4, rel_delta=0.015, seed=5)
    other = torch.randn(32, 32, dtype=torch.bfloat16)
    qat_spec = {"quant_algo": "W4A16_NVFP4", "group_size": 16}

    bf16_dir, qat_dir, hybrid_dir = tmp_path / "bf16_base", tmp_path / "qat_base", tmp_path / "hybrid_tpl"
    for d in (bf16_dir, qat_dir, hybrid_dir):
        d.mkdir()

    save_file({f"{mod}.weight": w_bf16, "other.weight": other}, str(bf16_dir / "model-00001-of-00001.safetensors"))
    (bf16_dir / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {f"{mod}.weight": "model-00001-of-00001.safetensors", "other.weight": "model-00001-of-00001.safetensors"},
    }))
    (bf16_dir / "config.json").write_text(json.dumps({"model_type": "tiny"}))

    save_file({"other.weight": other, f"{gate_mod}.weight_scale_2": s2.clone()}, str(qat_dir / "model-00001-of-00002.safetensors"))
    save_file({f"{mod}.weight": packed, f"{mod}.weight_scale": w_scale, f"{mod}.weight_scale_2": s2}, str(qat_dir / "model-00002-of-00002.safetensors"))
    (qat_dir / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {
            "other.weight": "model-00001-of-00002.safetensors",
            f"{gate_mod}.weight_scale_2": "model-00001-of-00002.safetensors",
            f"{mod}.weight": "model-00002-of-00002.safetensors",
            f"{mod}.weight_scale": "model-00002-of-00002.safetensors",
            f"{mod}.weight_scale_2": "model-00002-of-00002.safetensors",
        },
    }))
    qat_cfg = {
        "model_type": "tiny",
        "quantization_config": {
            "quant_algo": "MIXED_PRECISION",
            "exclude_modules": ["other"],
            "quantized_layers": {mod: qat_spec, gate_mod: qat_spec},
        },
    }
    (qat_dir / "config.json").write_text(json.dumps(qat_cfg))
    (qat_dir / "qat_quantization_spec.json").write_text('{"qat": true}')

    save_file({"other.weight": other, f"{gate_mod}.weight_scale_2": s2.clone()}, str(hybrid_dir / "model-00001-of-00002.safetensors"))
    save_file({f"{mod}.weight": w_bf16}, str(hybrid_dir / "model-00002-of-00002.safetensors"))
    save_file({"mtp.weight": other}, str(hybrid_dir / "mtp.safetensors"))
    (hybrid_dir / "assets").mkdir()
    (hybrid_dir / "assets" / "logo.txt").write_text("ok\n")
    (hybrid_dir / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {
            "other.weight": "model-00001-of-00002.safetensors",
            f"{gate_mod}.weight_scale_2": "model-00001-of-00002.safetensors",
            f"{mod}.weight": "model-00002-of-00002.safetensors",
        },
    }))
    hyb_cfg = {
        "model_type": "tiny",
        "quantization_config": {
            "quant_algo": "MIXED_PRECISION",
            "exclude_modules": ["other", "*.q_proj"],
            "quantized_layers": {gate_mod: qat_spec},
        },
    }
    (hybrid_dir / "config.json").write_text(json.dumps(hyb_cfg))
    (hybrid_dir / "hf_quant_config.json").write_text(json.dumps({"quantization": hyb_cfg["quantization_config"]}))
    (hybrid_dir / "README.md").write_text("original readme\n")

    # Store adapter under short `model.layers...` prefix to test release key mapping.
    adapter_pt = tmp_path / "adapter.pt"
    torch.save(
        {"model.layers.0.self_attn.q_proj": {"A": A, "B": B, "scale": scale, "r": 4, "alpha": 4.0 * scale}},
        adapter_pt,
    )
    return bf16_dir, qat_dir, hybrid_dir, adapter_pt, mod, packed, w_scale, s2


def test_fold_zero_delta_preserves_negative_zero_and_recovers_subspace():
    w_bf16, packed, w_scale, s2, A, B, scale = _make_synthetic_qat_layer(M=64, K=1024, r=8, rel_delta=0.015)

    # Zero-delta bit-exact identity including -0.0 nibbles (0x8).
    nib = unpack_nvfp4_nibbles(packed)
    zero_mask = nib == 0
    assert zero_mask.any()
    nib[zero_mask] = 8
    packed = pack_nvfp4_nibbles(nib)
    unchanged, m0 = fold_lora_into_qat_nvfp4(w_bf16, packed, w_scale, s2, A, torch.zeros_like(B), 1.0, device="cpu")
    assert torch.equal(unchanged, packed)
    assert m0["final_flip_frac"] == 0.0

    # Nonzero LoRA recovers subspace from >85% naive RTN error to <2% with <8% flips.
    new_packed, m = fold_lora_into_qat_nvfp4(w_bf16, packed, w_scale, s2, A, B, scale, device="cpu")
    assert m["naive_sub_err"] > 0.85
    assert m["step2_sub_err"] < 0.50
    assert m["final_sub_err"] < 0.02
    assert m["final_flip_frac"] < 0.08

    w_qat = dequant_nvfp4(packed, w_scale, s2)
    w_new = dequant_nvfp4(new_packed, w_scale, s2)
    dw = scale * (B @ A)
    Q, _ = torch.linalg.qr(A.double().T)
    check_err = float(((w_new - w_qat) @ Q.float() - dw @ Q.float()).norm().item() / (dw @ Q.float()).norm().item())
    assert abs(check_err - m["final_sub_err"]) < 1e-4

    # Rank-deficient A is handled cleanly via SVD.
    A_def = A.clone()
    A_def[4:] = A_def[:4]
    _, m_def = fold_lora_into_qat_nvfp4(w_bf16, packed, w_scale, s2, A_def, B, scale, device="cpu")
    assert m_def["rank"] == 4
    assert m_def["final_sub_err"] < 0.03


def test_nvfp4_fold_guardrails(tmp_path: Path):
    bf16_dir, qat_dir, hybrid_dir, adapter_pt, mod, _, _, _ = _make_mini_sharded_release(tmp_path)

    # Valid QAT W4A16 passes; empty list & unquantized attention fail.
    compat = check_nvfp4_fold_compatibility(qat_dir, [mod])
    assert compat["attention_format"] == "W4A16_NVFP4" and compat["has_qat_metadata"] is True
    with pytest.raises(ValueError, match="empty"):
        check_nvfp4_fold_compatibility(qat_dir, [])
    with pytest.raises(ValueError, match="no NVFP4 scales"):
        check_nvfp4_fold_compatibility(hybrid_dir, [mod])

    # W4A4 refused via quant_algo="NVFP4" (without .input_scale) AND via .input_scale.
    w4a4_dir = tmp_path / "w4a4_base"
    w4a4_dir.mkdir()
    with safe_open(qat_dir / "model-00002-of-00002.safetensors", framework="pt") as f:
        t_base = {k: f.get_tensor(k) for k in f.keys()}
    save_file(t_base, str(w4a4_dir / "model.safetensors"))
    (w4a4_dir / "config.json").write_text(json.dumps({
        "model_type": "tiny",
        "quantization_config": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {mod: {"quant_algo": "NVFP4", "group_size": 16}},
        },
    }))
    with pytest.raises(ValueError, match="W4A4"):
        check_nvfp4_fold_compatibility(w4a4_dir, [mod])

    # MLP-only W4A4 config_group does not falsely block W4A16 attention, unless .input_scale is present.
    (w4a4_dir / "config.json").write_text(json.dumps({
        "model_type": "tiny",
        "quantization_config": {
            "config_groups": {"mlp_w4a4": {"targets": ["*mlp*"], "input_activations": {"num_bits": 4}}},
        },
    }))
    assert check_nvfp4_fold_compatibility(w4a4_dir, [mod])["attention_format"] == "W4A16_NVFP4"
    save_file({**t_base, f"{mod}.input_scale": torch.tensor([0.25])}, str(w4a4_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="W4A4"):
        check_nvfp4_fold_compatibility(w4a4_dir, [mod])

    # In-place aliasing and subspace-error gate are refused.
    with pytest.raises(ValueError, match="in-place"):
        build_folded_nvfp4_checkpoint(
            bf16_base=bf16_dir, qat_nvfp4_base=qat_dir, hybrid_nvfp4_template=hybrid_dir,
            adapter_path=adapter_pt, out_dir=hybrid_dir,
        )
    with pytest.raises(RuntimeError, match="converge"):
        build_folded_nvfp4_checkpoint(
            bf16_base=bf16_dir, qat_nvfp4_base=qat_dir, hybrid_nvfp4_template=hybrid_dir,
            adapter_path=adapter_pt, out_dir=tmp_path / "poor_conv", max_iters=1, max_allowed_sub_err=0.05,
        )

    # CLI rejects invalid flag combos (`--fold-nvfp4-qat-base` alone, `--strict-schema`, `--keep-fp8`).
    parser = argparse.ArgumentParser()
    distill_run.add_agent_parsers(parser.add_subparsers(dest="command", required=True))
    for bad_args, pat in (
        (["--fold-nvfp4-qat-base", str(qat_dir)], "--fold-nvfp4-bf16-base"),
        (["--fold-nvfp4-bf16-base", str(bf16_dir), "--strict-schema"], "--strict-schema"),
        (["--fold-nvfp4-bf16-base", str(bf16_dir), "--keep-fp8"], "--keep-fp8"),
    ):
        with pytest.raises(SystemExit, match=pat):
            distill_run.cmd_ship(
                parser.parse_args(["ship", "--adapter", str(adapter_pt), "--onto", str(hybrid_dir), "--out", str(tmp_path / "bad"), *bad_args]),
                nvfp4_folder=build_folded_nvfp4_checkpoint,
            )


def test_ship_cli_fold_profiles_and_hardlink_safety(tmp_path: Path):
    bf16_dir, qat_dir, hybrid_dir, adapter_pt, mod, packed, w_scale, s2 = _make_mini_sharded_release(tmp_path)
    parser = argparse.ArgumentParser()
    distill_run.add_agent_parsers(parser.add_subparsers(dest="command", required=True))

    # `--mult` scale profiles (`q_proj=0.0` -> zero delta, bit-exact QAT codes).
    zero_out = tmp_path / "ship_zero_profile"
    distill_run.cmd_ship(
        parser.parse_args([
            "ship", "--adapter", str(adapter_pt), "--onto", str(hybrid_dir), "--out", str(zero_out),
            "--fold-nvfp4-bf16-base", str(bf16_dir), "--fold-nvfp4-qat-base", str(qat_dir),
            "--mult", "q_proj=0.0", "--no-peft",
        ]),
        nvfp4_folder=build_folded_nvfp4_checkpoint,
    )
    z_idx = json.loads((zero_out / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(zero_out / z_idx[f"{mod}.weight"], framework="pt") as f:
        assert torch.equal(f.get_tensor(f"{mod}.weight"), packed)

    # Pre-populate `ship_out` with hardlinks from `hybrid_dir` (simulating a prior standard `ship`)
    # and verify folding into the same dir never mutates `hybrid_dir` or leaves `.partial` files.
    ship_out = tmp_path / "shipped_out"
    ship_out.mkdir()
    orig_cfg = (hybrid_dir / "config.json").read_text()
    orig_hfq = (hybrid_dir / "hf_quant_config.json").read_text()
    orig_idx = (hybrid_dir / "model.safetensors.index.json").read_text()
    for fname in ("config.json", "hf_quant_config.json", "model.safetensors.index.json", "README.md", "model-00001-of-00002.safetensors"):
        os.link(hybrid_dir / fname, ship_out / fname)

    ship_args = parser.parse_args([
        "ship", "--adapter", str(adapter_pt), "--onto", str(hybrid_dir), "--out", str(ship_out),
        "--fold-nvfp4-bf16-base", str(bf16_dir), "--fold-nvfp4-qat-base", str(qat_dir), "--no-peft",
    ])
    distill_run.cmd_ship(ship_args, nvfp4_folder=build_folded_nvfp4_checkpoint)
    # Re-fold directly (without cmd_ship's hygiene sweep) to prove same-inode hardlinks leave zero `.partial` files.
    build_folded_nvfp4_checkpoint(
        bf16_base=bf16_dir, qat_nvfp4_base=qat_dir, hybrid_nvfp4_template=hybrid_dir,
        adapter_path=adapter_pt, out_dir=ship_out,
    )

    assert (hybrid_dir / "config.json").read_text() == orig_cfg
    assert (hybrid_dir / "hf_quant_config.json").read_text() == orig_hfq
    assert (hybrid_dir / "model.safetensors.index.json").read_text() == orig_idx
    assert list(ship_out.rglob("*.partial")) == []

    # Standard merge into an existing folded release dir is refused cleanly.
    with pytest.raises(SystemExit, match="fresh --out"):
        distill_run.cmd_ship(
            parser.parse_args(["ship", "--adapter", str(adapter_pt), "--onto", str(hybrid_dir), "--out", str(ship_out), "--no-peft"]),
        )

    manifest = json.loads((ship_out / "MANIFEST.json").read_text())
    out_cfg = json.loads((ship_out / "config.json").read_text())
    assert "*.q_proj" not in out_cfg["quantization_config"]["exclude_modules"]
    assert mod in out_cfg["quantization_config"]["quantized_layers"]
    idx_obj = json.loads((ship_out / "model.safetensors.index.json").read_text())
    assert idx_obj["metadata"]["total_size"] > 0
    assert manifest["edited_tensors"] + manifest["unchanged_tensors"] == len(idx_obj["weight_map"])
    assert (ship_out / "mtp.safetensors").is_file()
    assert (ship_out / "assets" / "logo.txt").read_text() == "ok\n"
    with safe_open(ship_out / idx_obj["weight_map"][f"{mod}.weight_scale"], framework="pt") as f:
        assert torch.equal(f.get_tensor(f"{mod}.weight_scale"), w_scale)
        assert torch.equal(f.get_tensor(f"{mod}.weight_scale_2"), s2)
    assert (ship_out / "README.md").stat().st_ino != (hybrid_dir / "README.md").stat().st_ino


def test_upload_release_verified_atomic_single_commit_deletes_stale_shards_and_index(tmp_path: Path):
    rel = tmp_path / "rel"
    (rel / "lora").mkdir(parents=True)
    (rel / "config.json").write_text('{"a": 1}\n')
    (rel / ".gitattributes").write_text("*.safetensors filter=lfs\n")
    (rel / "lora" / "adapter_model.safetensors").write_bytes(b"peft-lora-bytes")
    (rel / "model.safetensors").write_bytes(b"new-single-shard")
    new_sha = hashlib.sha256(b"new-single-shard").hexdigest()
    lora_sha = hashlib.sha256(b"peft-lora-bytes").hexdigest()

    class _FakeApi:
        def __init__(self):
            self.remote = {
                "model-00001-of-00002.safetensors": "oldsha1",
                "model-00002-of-00002.safetensors": "oldsha2",
                "lora/adapter_model.safetensors": "oldlorasha",
            }
            self.non_lfs = {"model.safetensors.index.json"}
            self.commits: list[tuple[list[str], list[str]]] = []

        def create_repo(self, **_kw):
            pass

        def update_repo_settings(self, **_kw):
            pass

        def repo_info(self, **_kw):
            return SimpleNamespace(private=False)

        def list_repo_tree(self, **_kw):
            entries = [SimpleNamespace(path=p, lfs={"sha256": s}) for p, s in self.remote.items()]
            entries.extend(SimpleNamespace(path=p, lfs=None) for p in self.non_lfs)
            return entries

        def upload_folder(self, **_kw):
            raise AssertionError("atomic delete_stale_safetensors path must use a single create_commit")

        def create_commit(self, operations, **_kw):
            adds = sorted(op.path_in_repo for op in operations if hasattr(op, "path_or_fileobj"))
            dels = sorted(op.path_in_repo for op in operations if not hasattr(op, "path_or_fileobj"))
            self.commits.append((adds, dels))
            for op in operations:
                if hasattr(op, "path_or_fileobj"):
                    if op.path_in_repo.endswith(".safetensors"):
                        self.remote[op.path_in_repo] = hashlib.sha256(Path(op.path_or_fileobj).read_bytes()).hexdigest()
                    else:
                        self.non_lfs.add(op.path_in_repo)
                else:
                    self.remote.pop(op.path_in_repo, None)
                    self.non_lfs.discard(op.path_in_repo)

    api = _FakeApi()
    res = release_mod.upload_release_verified(
        rel, "org/model-nvfp4", private=False, delete_stale_safetensors=True, api=api,
    )
    assert res["uploaded_safetensors"] == 1
    assert res["deleted_safetensors"] == 2
    assert len(api.commits) == 1
    adds, dels = api.commits[0]
    assert set(adds) == {".gitattributes", "config.json", "lora/adapter_model.safetensors", "model.safetensors"}
    assert set(dels) == {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
    }
    assert api.remote == {"model.safetensors": new_sha, "lora/adapter_model.safetensors": lora_sha}
    assert "model.safetensors.index.json" not in api.non_lfs
