# SPDX-License-Identifier: MIT
"""Unit tests for general MXFP4->NVFP4 repacking and MLX quantization helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from spellbreaker.quant import mlx as mlx_quant
from spellbreaker.quant import modelopt
from spellbreaker.quant.mxfp4_to_nvfp4 import (
    build as repack_mxfp4_to_nvfp4,
    dequantize_mxfp4,
    dequantize_nvfp4,
    has_packed_mxfp4_weights,
    mxfp4_to_nvfp4,
)


def test_mxfp4_to_nvfp4_exact_2d_and_3d():
    torch.manual_seed(0)
    # 2D matrix within 18-octave exponent span repacks 100% bit-exact.
    w2 = torch.randint(0, 256, (64, 64), dtype=torch.uint8)
    s2 = torch.randint(103, 121, (64, 4), dtype=torch.uint8)
    wp, ws, gs, metrics = mxfp4_to_nvfp4(w2, s2, verify=True)
    assert wp.shape == (64, 64) and wp.dtype == torch.uint8
    assert ws.shape == (64, 8) and ws.dtype == torch.float8_e4m3fn
    assert gs.shape == (1,) and gs.dtype == torch.float32
    assert len(metrics) == 1 and metrics[0]["exact_matrix"] is True
    assert torch.equal(dequantize_mxfp4(w2, s2), dequantize_nvfp4(wp, ws, gs))

    # 3D stacked MoE tensor [E, N, K//2] repacks each expert slice independently.
    w3 = torch.randint(0, 256, (4, 32, 64), dtype=torch.uint8)
    s3 = torch.randint(104, 120, (4, 32, 4), dtype=torch.uint8)
    wp3, ws3, gs3, metrics3 = mxfp4_to_nvfp4(w3, s3, verify=True)
    assert wp3.shape == (4, 32, 64)
    assert ws3.shape == (4, 32, 8)
    assert gs3.shape == (4,)
    assert len(metrics3) == 4 and all(m["exact_matrix"] for m in metrics3)
    assert torch.equal(dequantize_mxfp4(w3, s3), dequantize_nvfp4(wp3, ws3, gs3))


def test_mxfp4_to_nvfp4_underflow_bounded_error():
    torch.manual_seed(1)
    w_u8 = torch.randint(0, 256, (32, 64), dtype=torch.uint8)
    s_u8 = torch.full((32, 4), 120, dtype=torch.uint8)
    s_u8[:, 0] = 85  # 35 octaves below max
    s_u8[:, 1] = 102  # 18 octaves below max

    wp, ws, gs, metrics = mxfp4_to_nvfp4(w_u8, s_u8, verify=True)
    assert len(metrics) == 1
    assert metrics[0]["rel_l2"] < 1e-5
    assert metrics[0]["abs_rel_amax"] < 1e-5
    ref = dequantize_mxfp4(w_u8, s_u8)
    got = dequantize_nvfp4(wp, ws, gs)
    assert torch.isfinite(got).all()
    assert (ref - got).norm() / ref.norm() < 1e-5


def test_mxfp4_to_nvfp4_build_hf_config_and_protect_edited(tmp_path: Path):
    # Synthetic HF-format checkpoint with 3D MXFP4 experts + BF16 attention + protected layer.
    src = tmp_path / "hf_mxfp4"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({
        "model_type": "qwen3_moe",
        "quantization_config": {"quant_method": "mxfp4"},
    }))
    (src / "tokenizer.json").write_text("{}")

    torch.manual_seed(2)
    tensors = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn((32, 64), dtype=torch.bfloat16),
        "model.layers.0.mlp.experts.gate_up_proj.weight": torch.randint(0, 256, (2, 32, 64), dtype=torch.uint8),
        "model.layers.0.mlp.experts.gate_up_proj.weight_scale": torch.randint(105, 120, (2, 32, 4), dtype=torch.uint8),
        "model.layers.1.mlp.experts.gate_up_proj.weight": torch.randint(0, 256, (2, 32, 64), dtype=torch.uint8),
        "model.layers.1.mlp.experts.gate_up_proj.weight_scale": torch.randint(105, 120, (2, 32, 4), dtype=torch.uint8),
    }
    save_file(tensors, str(src / "model.safetensors"))

    assert has_packed_mxfp4_weights(src) is True

    out = tmp_path / "hf_nvfp4"
    summary = repack_mxfp4_to_nvfp4(
        src,
        out,
        protect=["model.layers.1.mlp.experts.gate_up_proj.weight"],
        verify=True,
    )
    assert summary["conversion_stats"]["matrices"] == 2  # only layer 0 (2 experts); layer 1 protected
    assert summary["conversion_stats"]["exact_blocks_pct"] == 100.0

    out_cfg = json.loads((out / "config.json").read_text())
    qc = out_cfg["quantization_config"]
    assert qc["quant_method"] == "compressed-tensors"
    assert qc["format"] == "nvfp4-pack-quantized"
    assert qc["config_groups"]["group_0"]["weights"]["group_size"] == 16
    assert qc["config_groups"]["group_0"]["input_activations"] is None
    assert "model.layers.0.self_attn.q_proj" in qc["ignore"]
    assert "model.layers.1.mlp.experts.gate_up_proj" in qc["ignore"]
    assert (out / "tokenizer.json").is_file()
    assert has_packed_mxfp4_weights(out) is False


def test_mxfp4_to_nvfp4_build_mistral_consolidated_and_modelopt_dispatch(tmp_path: Path):
    src = tmp_path / "mistral_mxfp4"
    src.mkdir()
    (src / "params.json").write_text(json.dumps({
        "dim": 64,
        "converted": {"PackMxfp4RoutedExperts": True},
        "quantization": {"qformat_weight": "fp8_e4m3"},
    }))
    (src / "tekken.json").write_text("{}")

    torch.manual_seed(3)
    tensors = {
        "layers.0.attention.wq.weight": torch.randn((32, 64), dtype=torch.bfloat16),
        "layers.0.attention.wq.qscale_weight": torch.ones((32, 2), dtype=torch.float32),
        "layers.0.experts.0.w1.weight": torch.randint(0, 256, (32, 64), dtype=torch.uint8),
        "layers.0.experts.0.w1.weight_scale": torch.randint(105, 120, (32, 4), dtype=torch.uint8),
    }
    shard = "consolidated-00001-of-00001.safetensors"
    save_file(tensors, str(src / shard))
    (src / "consolidated.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {k: shard for k in tensors},
    }))

    assert has_packed_mxfp4_weights(src) is True

    out = tmp_path / "mistral_nvfp4"
    # Verify modelopt.build dispatches automatically without importing modelopt!
    returned = modelopt.build(src, out, tmp_path / "nvfp4.log")
    assert returned == out
    assert (out / ".exported").is_file()
    out_params = json.loads((out / "params.json").read_text())
    assert "converted" not in out_params
    assert out_params["quantization"]["quant_method"] == "compressed-tensors"
    assert out_params["quantization"]["format"] == "nvfp4-pack-quantized"
    idx = json.loads((out / "consolidated.safetensors.index.json").read_text())["weight_map"]
    assert "layers.0.experts.0.w1.weight_packed" in idx
    assert "layers.0.experts.0.w1.weight_global_scale" in idx
    assert "layers.0.experts.0.w1.input_global_scale" in idx
    assert "layers.0.attention.wq.qscale_weight" not in idx
    assert (out / "tekken.json").is_file()


def test_mlx_parse_spec_and_protect_matcher():
    assert mlx_quant.parse_spec("4bit") == (4, "affine")
    assert mlx_quant.parse_spec("8") == (8, "affine")
    assert mlx_quant.parse_spec("bf16") == (None, "bf16")
    assert mlx_quant.parse_spec("mxfp4") == (None, "mxfp4")
    with pytest.raises(ValueError):
        mlx_quant.parse_spec("5bit")

    matcher = mlx_quant.build_protect_matcher([
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "layers.7.attention.wo.weight",
    ])
    assert matcher("language_model.model.layers.3.self_attn.q_proj") is True
    assert matcher("language_model.model.layers.3.attention.qkv") is True  # fused QKV protected
    assert matcher("language_model.model.layers.7.self_attn.o_proj") is True  # wo <-> o_proj alias
    assert matcher("language_model.model.layers.7.attention.wo") is True
    assert matcher("language_model.model.layers.7.mlp.down_proj") is False
    assert matcher("language_model.model.layers.4.self_attn.q_proj") is False


def test_mlx_clean_output_dir(tmp_path: Path):
    src = tmp_path / "src"
    out = tmp_path / "out"
    src.mkdir()
    out.mkdir()
    (src / "tiktoken.model").write_text("tok")
    (src / "LICENSE.md").write_text("lic")
    (out / "evals").mkdir()
    (out / "evals" / "a.json").write_text("{}")
    (out / "lora").mkdir()
    (out / "MANIFEST.json").write_text("{}")
    (out / ".partial-shard-00001.safetensors").write_text("tmp")

    mlx_quant.clean_output_dir(out, src)
    assert not (out / "evals").exists()
    assert not (out / "lora").exists()
    assert not (out / "MANIFEST.json").exists()
    assert not (out / ".partial-shard-00001.safetensors").exists()
    assert (out / "tiktoken.model").read_text() == "tok"
    assert (out / "LICENSE.md").read_text() == "lic"


def test_cli_quantize_mlx_args():
    import argparse

    from spellbreaker.cli import add_quant_options

    p = argparse.ArgumentParser()
    add_quant_options(p)
    args = p.parse_args(["--mlx", "4bit", "--mlx", "8bit", "--mlx-mtp", "--protect-edited"])
    assert args.mlx == ["4bit", "8bit"]
    assert args.mlx_group_size == 64
    assert args.mlx_mtp is True
    assert args.protect_edited is True
