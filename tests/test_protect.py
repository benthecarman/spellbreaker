# SPDX-License-Identifier: MIT
"""--protect-edited: finding the edited weights, and what each format does with them."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from spellbreaker.quant import llamacpp, modelopt, protect

O_PROJ = "model.language_model.layers.5.self_attn.o_proj.weight"
EXPERT = "model.language_model.layers.7.mlp.experts.3.down_proj.weight"


def checkpoints(tmp_path):
    """A base in FP32 and its abliterated BF16 export: o_proj edited; a norm and an
    untouched matrix only rounded to BF16; the router edited."""
    base, source = tmp_path / "base", tmp_path / "source"
    base.mkdir()
    source.mkdir()
    weights = {O_PROJ: torch.randn(8, 8), "model.language_model.layers.5.mlp.down_proj.weight": torch.randn(8, 8),
               "model.language_model.layers.5.input_layernorm.weight": torch.rand(8) + 0.5,
               "model.language_model.layers.7.mlp.gate.weight": torch.randn(4, 8)}
    save_file(weights, str(base / "model.safetensors"))
    exported = {k: v.to(torch.bfloat16) for k, v in weights.items()}
    exported[O_PROJ] = exported[O_PROJ] + 1
    exported["model.language_model.layers.7.mlp.gate.weight"] = exported["model.language_model.layers.7.mlp.gate.weight"] * 0.5
    save_file(exported, str(source / "model.safetensors"))
    return source, base


def test_comparison_finds_edits_not_dtype_rounding(tmp_path):
    source, base = checkpoints(tmp_path)
    assert protect.from_base(source, base) == [O_PROJ, "model.language_model.layers.7.mlp.gate.weight"]
    assert protect.edited(source, str(base)) == [O_PROJ]  # routers are full precision in every format


def test_a_checkpoint_without_a_plan_needs_its_base(tmp_path):
    source, _ = checkpoints(tmp_path)
    with pytest.raises(SystemExit):
        protect.edited(source)


def test_nvfp4_keeps_an_edited_layers_experts_together():
    assert modelopt.protected_patterns([O_PROJ, EXPERT, EXPERT.replace("experts.3", "experts.4")]) == \
        ["*layers.5.self_attn.o_proj*", "*layers.7.mlp.experts*"]
    assert modelopt.protected_patterns(["model.layers.2.local_experts.w13"]) == ["*layers.2.local_experts*"]


def test_gguf_protection_goes_first(monkeypatch, tmp_path):
    monkeypatch.setattr(llamacpp, "gguf_names", lambda gguf, keys: ["blk.5.attn_output.weight"])
    monkeypatch.setattr(llamacpp, "default_recipe", lambda gguf, qtype: ["--tensor-type", "rest=q8_0"])
    commands = []
    monkeypatch.setattr(llamacpp, "_run", lambda command, log: commands.append(command)
                        or Path(command[-2]).write_text(""))
    monkeypatch.setattr(llamacpp, "_tool", lambda name: name)
    llamacpp.quantize(Path("full.gguf"), tmp_path / "q.gguf", "Q4_K_M", tmp_path / "log", protect=[O_PROJ])
    tt_args = [commands[0][i + 1] for i, a in enumerate(commands[0][:-1]) if a == "--tensor-type"]
    assert tt_args == [r"^blk\.5\.attn_output\.weight$=q8_0", "rest=q8_0"]
    llamacpp.quantize(Path("full.gguf"), tmp_path / "q8.gguf", "Q8_0", tmp_path / "log", protect=[O_PROJ])
    assert not any("attn_output" in a for a in commands[1])  # 8 bits already: nothing to protect


def test_from_base_uses_index_and_skips_hardlinks(tmp_path, monkeypatch):
    import json
    import os
    import safetensors

    base, source = tmp_path / "base", tmp_path / "source"
    base.mkdir()
    source.mkdir()

    s1 = {"model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
          "model.language_model.layers.0.self_attn.k_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16)}
    s2_base = {O_PROJ: torch.randn(8, 8),
               "model.language_model.layers.5.mlp.down_proj.weight": torch.randn(8, 8),
               "model.language_model.layers.5.input_layernorm.weight": torch.rand(8) + 0.5}
    s2_src = {k: v.to(torch.bfloat16) for k, v in s2_base.items()}
    s2_src[O_PROJ] = s2_src[O_PROJ] + 1
    s2_src["model.language_model.layers.5.input_layernorm.weight"] = s2_src[
        "model.language_model.layers.5.input_layernorm.weight"] + 1  # 1D: ignored

    save_file(s1, str(base / "shard-1.safetensors"))
    os.link(base / "shard-1.safetensors", source / "shard-1.safetensors")
    save_file(s2_base, str(base / "shard-2.safetensors"))
    save_file(s2_src, str(source / "shard-2.safetensors"))

    wm = {**dict.fromkeys(s1, "shard-1.safetensors"), **dict.fromkeys(s2_base, "shard-2.safetensors")}
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))

    opened = []
    real_open = safetensors.safe_open

    def counting_open(path, *args, **kwargs):
        opened.append(Path(path).name)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(safetensors, "safe_open", counting_open)
    assert protect.from_base(source, base) == [O_PROJ]
    # Hardlinked shard-1 is never opened
    assert "shard-1.safetensors" not in opened


def test_from_base_falls_back_to_full_scan_on_stale_index(tmp_path):
    import json

    base, source = tmp_path / "base", tmp_path / "source"
    base.mkdir()
    source.mkdir()

    other = "model.language_model.layers.5.mlp.down_proj.weight"
    w_base = {O_PROJ: torch.randn(8, 8, dtype=torch.bfloat16), other: torch.randn(8, 8, dtype=torch.bfloat16)}
    w_src = {O_PROJ: w_base[O_PROJ] + 1, other: w_base[other].clone()}
    save_file(w_base, str(base / "shard-1.safetensors"))
    save_file(w_src, str(source / "shard-1.safetensors"))

    # Stale index omits the edited O_PROJ key on source
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {O_PROJ: "shard-1.safetensors", other: "shard-1.safetensors"}})
    )
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {other: "shard-1.safetensors"}})
    )
    assert protect.from_base(source, base) == [O_PROJ]


def test_is_router_and_packed_experts_for_gemma4_moe(tmp_path):
    assert protect.is_router("model.language_model.layers.0.router.proj.weight")
    assert protect.is_router("model.language_model.layers.0.router.scale")
    assert protect.is_router("model.layers.0.mlp.gate.weight")
    assert protect.is_router("model.layers.0.ffn.gate.weight")
    assert protect.is_router("backbone.layers.0.mixer.gate.weight")
    assert protect.is_router("model.layers.0.feed_forward.gate_kernel")
    assert protect.is_router("model.layers.0.feed_forward.gate_kernel.weight")
    assert protect.is_router("model.layers.0.block_sparse_moe.gate.weight")
    assert protect.is_router("model.layers.0.mlp.gate.wg.weight")
    # Attention output gates and FFN gate_proj are NOT routers.
    assert not protect.is_router("model.layers.0.self_attn.gate.weight")
    assert not protect.is_router("model.layers.0.linear_attn.gate.weight")
    assert not protect.is_router("model.layers.0.mlp.gate_proj.weight")

    base, source = tmp_path / "base", tmp_path / "source"
    base.mkdir()
    source.mkdir()
    w_base = {
        "model.language_model.layers.0.router.proj.weight": torch.randn(4, 8, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.randn(4, 8, 8, dtype=torch.bfloat16),
        "model.language_model.layers.0.local_experts.w13_packed": torch.randn(4, 8, 8, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.gate.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.language_model.layers.0.other.scale": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.language_model.layers.0.other.weight_scale_inv": torch.randn(8, 8, dtype=torch.bfloat16),
    }
    w_src = {k: v + 1 for k, v in w_base.items()}
    save_file(w_base, str(base / "model.safetensors"))
    save_file(w_src, str(source / "model.safetensors"))
    assert protect.edited(source, str(base)) == [
        "model.language_model.layers.0.local_experts.w13_packed",
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.self_attn.gate.weight",
    ]

    # When MANIFEST.json is present and --base is omitted, edited() reads it directly.
    import json
    (source / "MANIFEST.json").write_text(json.dumps({"tensors": {O_PROJ: {"rel_delta": 0.01}}}))
    assert protect.edited(source) == [O_PROJ]


def test_edited_handles_early_late_nan_shape_and_ignores(tmp_path):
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

    assert protect.edited(source, str(base)) == [
        "model.layers.0.early.weight",
        "model.layers.0.late.weight",
        "model.layers.0.nan.weight",
        "model.layers.0.shape.weight",
    ]

