# SPDX-License-Identifier: MIT
"""CPU tests for Ling-3.3-flash (`bailing_moe_v3_vl` / `bailing_hybrid`) registration."""

from __future__ import annotations

import json
import types

import torch.nn as nn

from spellbreaker import models
from spellbreaker.distill import targets
from spellbreaker.evals import bfcl, kl, thinking
from spellbreaker.evals.generate import templating

_LING_TEMPLATE = (
    "{%- if enable_thinking is not defined %}{%- set enable_thinking = true %}{%- endif %}"
    "{%- if tools %}<tool_call>fn\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>{%- endif %}"
    "{%- if add_generation_prompt %}<role>ASSISTANT</role>"
    "{%- if enable_thinking %}\n<think>{%- else %}\n<think></think>{%- endif %}{%- endif %}"
)


def _make_fake_ling_model(model_type: str) -> nn.Module:
    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(model_type=model_type)
            self.model = nn.Module()

            # Layer 0: KDA linear-attention block (q/k/v/o + b/f/g gate/decay projections).
            kda_layer = nn.Module()
            kda_attn = nn.Module()
            kda_attn.q_proj = nn.Linear(4, 4)
            kda_attn.k_proj = nn.Linear(4, 4)
            kda_attn.v_proj = nn.Linear(4, 4)
            kda_attn.o_proj = nn.Linear(4, 4)
            kda_attn.b_proj = nn.Linear(4, 4)
            kda_attn.f_proj = nn.Linear(4, 4)
            kda_attn.g_proj = nn.Linear(4, 4)
            kda_layer.attention = kda_attn

            # Layer 1 (index 1 standing in for CSA/MLA layer): q_a/q_b/kv_a + dense + g_proj + indexer.
            mla_layer = nn.Module()
            mla_attn = nn.Module()
            mla_attn.q_a_proj = nn.Linear(4, 4)
            mla_attn.q_b_proj = nn.Linear(4, 4)
            mla_attn.kv_a_proj_with_mqa = nn.Linear(4, 4)
            mla_attn.dense = nn.Linear(4, 4)
            mla_attn.g_proj = nn.Linear(4, 4)
            mla_attn.indexer = nn.Module()
            mla_attn.indexer.wq_b = nn.Linear(4, 4)
            mla_layer.attention = mla_attn

            self.model.layers = nn.ModuleList([kda_layer, mla_layer])

            # Vision encoder and projector must stay excluded.
            self.model.visual = nn.Module()
            vblk = nn.Module()
            vblk.attn = nn.Module()
            vblk.attn.qkv = nn.Linear(4, 4)
            self.model.visual.blocks = nn.ModuleList([vblk])
            self.linear_proj = nn.Sequential(nn.Linear(4, 4))

    return _FakeModel()


def test_ling_family_registered_for_both_model_types(tmp_path):
    for model_type in ("bailing_moe_v3_vl", "bailing_hybrid"):
        fam = models.family_for_model_type(model_type)
        assert fam is not None and fam.name == "ling"
        assert fam.trust_remote_code is True
        assert fam.serving.enable_expert_parallel is True
        assert fam.serving.language_model_only is True
        assert fam.serving.trust_remote_code is True
        assert fam.serving.unbatched_kl is True
        assert fam.serving.tool_call_parser == "ling3"
        assert fam.serving.reasoning_parser == "ling3"
        assert dict(fam.serving.default_sampling) == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
        assert fam.thinking.open_tag == "<think>"
        assert fam.thinking.close_tags == ("</think>",)
        assert fam.thinking.default_effort == "on"

    # VLM checkpoint uses language_model_only for text evals, limit_mm_per_prompt for image evals,
    # and unbatched KL for stateful KDA conv1d layers.
    vlm_dir = tmp_path / "Ling-3.3-flash"
    vlm_dir.mkdir()
    (vlm_dir / "config.json").write_text(json.dumps({
        "model_type": "bailing_moe_v3_vl",
        "vision_config": {"model_type": "qwen3_moe_vit"},
        "text_config": {"model_type": "bailing_hybrid"},
    }))
    text_args = templating.vllm_engine_args(str(vlm_dir), images=0, gpus=8)
    assert text_args["language_model_only"] is True
    assert text_args["enable_expert_parallel"] is True
    assert text_args["trust_remote_code"] is True
    assert "limit_mm_per_prompt" not in text_args

    img_args = templating.vllm_engine_args(str(vlm_dir), images=1, gpus=8)
    assert "language_model_only" not in img_args
    assert img_args["limit_mm_per_prompt"] == {"image": 1, "video": 0}
    assert kl.unbatched_kl(str(vlm_dir)) is True


def test_ling_dspark_speculative_config(tmp_path, monkeypatch):
    monkeypatch.delenv("SPELLBREAKER_LING_DRAFT_MODEL", raising=False)
    monkeypatch.delenv("SPELLBREAKER_NO_SPECULATIVE", raising=False)
    monkeypatch.delenv("SPELLBREAKER_ERGO_DRAFT_MODEL", raising=False)

    model_dir = tmp_path / "Ling-3.3-flash"
    draft_dir = tmp_path / "Ling-3.3-flash-dspark"
    model_dir.mkdir()
    draft_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "bailing_moe_v3_vl"}))

    spec = models.serving_profile("bailing_moe_v3_vl").speculative
    assert spec.build(model_dir, None) is None

    (draft_dir / "config.json").write_text("{}")
    (draft_dir / "model.safetensors").write_bytes(b"")
    built = spec.build(model_dir, None)
    assert built == {
        "method": "dspark",
        "model": str(draft_dir),
        "num_speculative_tokens": 5,
        "attention_backend": "TRITON_MLA",
        "draft_sample_method": "probabilistic",
        "rejection_sample_method": "block",
        "moe_backend": "triton",
    }

    monkeypatch.setenv("SPELLBREAKER_LING_DRAFT_MODEL", "off")
    assert spec.build(model_dir, None) is None

    # Ergo's SiblingDSparkSpec leaves moe_backend unset so its config stays unchanged.
    ergo_draft = tmp_path / "Ergo-dspark"
    ergo_draft.mkdir()
    (ergo_draft / "config.json").write_text("{}")
    (ergo_draft / "model.safetensors").write_bytes(b"")
    ergo_dir = tmp_path / "Ergo"
    ergo_dir.mkdir()
    ergo_built = models.serving_profile("ergo").speculative.build(ergo_dir, None)
    assert ergo_built is not None and "moe_backend" not in ergo_built


def test_ling_tokenizer_disambiguation_and_thinking():
    class _LingTok:
        chat_template = _LING_TEMPLATE
        all_special_tokens = ["<|startoftext|>", "<|endoftext|>", "<|role_end|>", "<role>", "</role>"]
        added_tokens_decoder = {
            156895: types.SimpleNamespace(content="<|role_end|>", special=True),
            156896: types.SimpleNamespace(content="<tool_call>", special=False),
            156897: types.SimpleNamespace(content="</tool_call>", special=False),
            156903: types.SimpleNamespace(content="<think>", special=False),
            156904: types.SimpleNamespace(content="</think>", special=False),
            156905: types.SimpleNamespace(content="<arg_key>", special=False),
            156906: types.SimpleNamespace(content="</arg_key>", special=False),
            156907: types.SimpleNamespace(content="<arg_value>", special=False),
            156908: types.SimpleNamespace(content="</arg_value>", special=False),
        }

    tok = _LingTok()
    # Without a local config.json, <arg_key> uniquely disambiguates Ling from Qwen.
    fam = models.family_for_tokenizer(tok)
    assert fam is not None and fam.name == "ling"
    spec = models.thinking_spec_for_tokenizer(tok)
    assert spec is fam.thinking
    assert isinstance(models.tool_spec_for_tokenizer(tok), models.LingToolSpec)

    assert thinking.detect_efforts(_LING_TEMPLATE) == ("off", "on")
    assert thinking.default_effort(("off", "on"), template=_LING_TEMPLATE) == "on"

    prompt_on = "<role>USER</role>hi<|role_end|><role>ASSISTANT</role>\n<think>"
    prompt_off = "<role>USER</role>hi<|role_end|><role>ASSISTANT</role>\n<think></think>"
    assert thinking.opened(prompt_on, spec=spec) == "<think>"
    assert thinking.opened(prompt_off, spec=spec) is None

    comp_on = spec.format_completion("step 1", "final", thinking_on=True, prompt_opened=True)
    assert comp_on == "step 1</think>final"
    assert thinking.split(comp_on, frozenset(), prompt_opened="<think>", spec=spec) == (
        "step 1",
        "final",
        True,
    )


def test_ling_tool_call_parsing_and_json_safety():
    tools = models.family_for_model_type("bailing_moe_v3_vl").tools
    funcs = [
        {
            "name": "get_weather",
            "parameters": {"properties": {"city": {"type": "string"}, "days": {"type": "integer"}}},
        },
    ]
    answer = (
        "<tool_call>get_weather\n"
        "<arg_key>city</arg_key>\n<arg_value>Johnson City</arg_value>\n"
        "<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n"
        "</tool_call>\n"
        "<tool_call>ping\n</tool_call>"
    )
    expected = [{"get_weather": {"city": "Johnson City", "days": 3}}, {"ping": {}}]
    assert tools.parse_calls(answer, functions=funcs) == expected
    assert bfcl.calls(answer, functions=funcs) == expected
    assert tools.called(answer, "get_weather")
    assert tools.called("<tool_call>\nget_weather\n</tool_call>", "get_weather")

    # JSON inside <tool_call>{...}</tool_call> must still fall through cleanly to the JSON parser.
    json_payload = '<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>'
    assert tools.parse_calls(json_payload) == [{"f": {"x": 1}}]
    assert bfcl.calls(json_payload) == [{"f": {"x": 1}}]
    assert tools.parse_calls("<tool_call>not a valid call</tool_call>") == []


def test_ling_attention_discovery_freezes_gates_and_excludes_vision_and_indexer():
    for mtype in ("bailing_moe_v3_vl", "bailing_hybrid"):
        fake = _make_fake_ling_model(mtype)
        kept = targets.discover_attention_linears(fake, exclude_gate=True)
        all_attn = targets.discover_attention_linears(fake, exclude_gate=False)

        assert set(kept) == {
            "model.layers.0.attention.q_proj",
            "model.layers.0.attention.k_proj",
            "model.layers.0.attention.v_proj",
            "model.layers.0.attention.o_proj",
            "model.layers.1.attention.q_a_proj",
            "model.layers.1.attention.q_b_proj",
            "model.layers.1.attention.kv_a_proj_with_mqa",
            "model.layers.1.attention.dense",
        }
        assert set(all_attn) - set(kept) == {
            "model.layers.0.attention.b_proj",
            "model.layers.0.attention.f_proj",
            "model.layers.0.attention.g_proj",
            "model.layers.1.attention.g_proj",
        }
        for bad in (
            "model.layers.1.attention.indexer.wq_b",
            "model.visual.blocks.0.attn.qkv",
            "linear_proj.0",
        ):
            assert bad not in all_attn

        wmap = models.weight_map_for_model_type(mtype)
        assert targets.resolve_tensor_mult(
            "model.layers.7.attention.dense.weight",
            {"o_proj": 0.5, "default": 1.0},
            weight_map=wmap,
        ) == 0.5
        for gate_key in (
            "model.layers.0.attention.b_proj.weight",
            "model.layers.0.attention.f_proj.weight",
            "model.layers.0.attention.g_proj.weight",
        ):
            assert targets.resolve_tensor_mult(
                gate_key,
                {"gate_proj": 0.25, "default": 1.0},
                weight_map=wmap,
            ) == 0.25
