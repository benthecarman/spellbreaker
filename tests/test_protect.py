# SPDX-License-Identifier: MIT
"""--protect-edited: finding the edited weights, and what each format does with them."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from spellbreaker.quant import exl3, llamacpp, modelopt, protect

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


def test_layer_tail_drops_the_prefix():
    assert protect.layer_tail(O_PROJ) == "layers.5.self_attn.o_proj"


def test_nvfp4_keeps_an_edited_layers_experts_together():
    assert modelopt.protected_patterns([O_PROJ, EXPERT, EXPERT.replace("experts.3", "experts.4")]) == \
        ["*layers.5.self_attn.o_proj*", "*layers.7.mlp.experts*"]


def test_exl3_recipe_keeps_edits_at_8_bits():
    recipe = exl3.protect_recipe(4.25, [O_PROJ])
    assert recipe["tensors"] == {"*": 4, O_PROJ.removesuffix(".weight"): 8}  # later entries win
    assert exl3.base_rate(3.7) == 3.5 and exl3.base_rate(2) == 2


def test_gguf_protection_goes_first(monkeypatch, tmp_path):
    monkeypatch.setattr(llamacpp, "gguf_names", lambda gguf, keys: ["blk.5.attn_output.weight"])
    monkeypatch.setattr(llamacpp, "default_recipe", lambda gguf, qtype: ["--tensor-type", "rest=q8_0"])
    commands = []
    monkeypatch.setattr(llamacpp, "_run", lambda command, log: commands.append(command)
                        or Path(command[-2]).write_text(""))
    monkeypatch.setattr(llamacpp, "_tool", lambda name: name)
    llamacpp.quantize(Path("full.gguf"), tmp_path / "q.gguf", "Q4_K_M", tmp_path / "log", protect=[O_PROJ])
    options = commands[0][2:6]
    assert options == ["--tensor-type", r"^blk\.5\.attn_output\.weight$=q8_0", "--tensor-type", "rest=q8_0"]
    llamacpp.quantize(Path("full.gguf"), tmp_path / "q8.gguf", "Q8_0", tmp_path / "log", protect=[O_PROJ])
    assert not any("attn_output" in a for a in commands[1])  # 8 bits already: nothing to protect


def test_from_base_uses_index_skips_hardlinks_and_opens_shards_once(tmp_path, monkeypatch):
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
    # Hardlinked shard-1 is never opened; shard-2 is opened once per side (source + base)
    assert "shard-1.safetensors" not in opened
    assert opened.count("shard-2.safetensors") == 2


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
