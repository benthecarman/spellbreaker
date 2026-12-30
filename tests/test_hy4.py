# SPDX-License-Identifier: MIT
"""CPU tests for Tencent Hunyuan 4 (`hy_v4`, `hy_v4_vl`, `hy_v4_flash`, `hy_v4_flash_vl`) registration."""

from __future__ import annotations

import json
import types

import torch.nn as nn

from spellbreaker import models
from spellbreaker.distill import targets
from spellbreaker.evals import bfcl, thinking
from spellbreaker.evals.generate import templating

_HY4_TEMPLATE = (
    "{%- set HYTK = ':opensource' -%}"
    "{%- set think_begin_token = '<think{}>'.format(HYTK) -%}"
    "{%- set think_end_token = '</think{}>'.format(HYTK) -%}"
    "{%- if not reasoning_effort is defined -%}{%- set reasoning_effort = 'high' -%}{%- endif -%}"
    "{%- if reasoning_effort == 'no_think' -%}"
    "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>{{ think_begin_token ~ think_end_token }}"
    "{%- else -%}"
    "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>{{ think_begin_token }}"
    "{%- endif -%}"
)


def _make_fake_hy4_model(model_type: str) -> nn.Module:
    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(model_type=model_type)
            self.model = nn.Module()
            layer = nn.Module()
            attn = nn.Module()
            attn.q_a_proj = nn.Linear(4, 4)
            attn.q_b_proj = nn.Linear(4, 4)
            attn.kv_a_proj_with_mqa = nn.Linear(4, 4)
            attn.kv_b_proj = nn.Linear(4, 4)
            attn.o_proj = nn.Linear(4, 4)
            attn.linear_gate = nn.Linear(4, 4)
            indexer = nn.Module()
            indexer.wq_b = nn.Linear(4, 4)
            attn.indexer = indexer
            comp_idx = nn.Module()
            comp_idx.query_projection = nn.Linear(4, 4)
            attn.compressed_indexer = comp_idx
            layer.self_attn = attn
            self.model.layers = nn.ModuleList([layer])

            dfly_layer = nn.Module()
            dfly_attn = nn.Module()
            dfly_attn.o_proj = nn.Linear(4, 4)
            dfly_layer.self_attn = dfly_attn
            self.model.dfly_layers = nn.ModuleList([dfly_layer])

            mtp_layer = nn.Module()
            mtp_attn = nn.Module()
            mtp_attn.o_proj = nn.Linear(4, 4)
            mtp_layer.self_attn = mtp_attn
            self.model.mtp_layers = nn.ModuleList([mtp_layer])

            self.vit = nn.Module()
            vit_layer = nn.Module()
            vit_attn = nn.Module()
            vit_attn.q_proj = nn.Linear(4, 4)
            vit_attn.k_proj = nn.Linear(4, 4)
            vit_attn.v_proj = nn.Linear(4, 4)
            vit_attn.o_proj = nn.Linear(4, 4)
            vit_layer.self_attn = vit_attn
            self.vit.layers = nn.ModuleList([vit_layer])

    return _FakeModel()


def test_hy4_family_and_serving_profiles(tmp_path):
    for model_type in ("hy_v4", "hy_v4_vl", "hy_v4_flash", "hy_v4_flash_vl"):
        fam = models.family_for_model_type(model_type)
        assert fam is not None and fam.name == "hy4"
        prof = models.serving_profile(model_type)
        assert prof is not None
        assert prof.tool_call_parser == "hy_v4"
        assert prof.reasoning_parser == "hy_v4"
        assert prof.attention_config == {"backend": "FLASHMLA_SPARSE"}
        assert prof.default_sampling == {"temperature": 0.9, "top_p": 1.0}

    assert models.serving_profile("hy_v4_vl").language_model_only is True
    assert models.serving_profile("hy_v4_flash").language_model_only is True
    assert models.serving_profile("hy_v4_flash_vl").language_model_only is True
    assert models.serving_profile("hy_v4").language_model_only is False

    # DFly2 activates only when dfly_num_hidden_layers > 0 and dfly_layers weights exist.
    hy4_dir = tmp_path / "hy4"
    hy4_dir.mkdir()
    (hy4_dir / "config.json").write_text(json.dumps({
        "model_type": "hy_v4_vl",
        "vision_config": {"hidden_size": 1024},
        "dfly_num_hidden_layers": 5,
    }))
    (hy4_dir / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"model.dfly_layers.0.self_attn.o_proj.weight": "model-00001.safetensors"},
    }))
    assert templating.model_card_speculative_config(str(hy4_dir)) == {
        "method": "dfly",
        "num_speculative_tokens": 5,
    }
    assert templating.vllm_engine_args(str(hy4_dir)) == {
        "language_model_only": True,
        "attention_config": {"backend": "FLASHMLA_SPARSE"},
    }

    # Base model without DFly layers gets no speculative config.
    base_dir = tmp_path / "hy4-base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(json.dumps({"model_type": "hy_v4_vl"}))
    assert templating.model_card_speculative_config(str(base_dir)) is None

    # Hy4-preview (`hy_v4`) with MTP layers gets MTP-3.
    preview_dir = tmp_path / "hy4-preview"
    preview_dir.mkdir()
    (preview_dir / "config.json").write_text(json.dumps({
        "model_type": "hy_v4",
        "num_hidden_layers": 78,
        "num_nextn_predict_layers": 1,
    }))
    (preview_dir / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"model.mtp_layers.0.self_attn.o_proj.weight": "model-00001.safetensors"},
    }))
    assert templating.model_card_speculative_config(str(preview_dir)) == {
        "method": "mtp",
        "num_speculative_tokens": 3,
    }


def test_hy4_thinking_dynamic_template_and_no_think_efforts(tmp_path):
    hy4_dir = tmp_path / "hy4-flash"
    hy4_dir.mkdir()
    (hy4_dir / "config.json").write_text(json.dumps({"model_type": "hy_v4_flash"}))

    tok = types.SimpleNamespace(
        name_or_path=str(hy4_dir),
        chat_template=_HY4_TEMPLATE,
        all_special_tokens=["<｜hy_start:opensource｜>", "<｜hy_end:opensource｜>"],
        added_tokens_decoder={},
    )
    spec = models.thinking_spec_for_tokenizer(tok)
    assert spec is not None
    assert spec.open_tag == "<think:opensource>"
    assert spec.off_effort_value == "no_think"
    assert models.thinking_spec_for_template(_HY4_TEMPLATE) is spec

    assert thinking.detect_efforts(_HY4_TEMPLATE, tokenizer_path=hy4_dir) == ("off", "high")
    assert thinking.detect_efforts(_HY4_TEMPLATE) == ("off", "high")
    assert thinking.default_effort(("off", "high"), tokenizer_path=hy4_dir) == "high"
    assert thinking.minimal_effort(("off", "high")) == "off"

    off_kw = thinking.template_kwargs("off", template=_HY4_TEMPLATE)
    assert off_kw == {"enable_thinking": False, "thinking": False, "reasoning_effort": "no_think"}
    high_kw = thinking.template_kwargs("high", template=_HY4_TEMPLATE)
    assert high_kw == {"enable_thinking": True, "thinking": True, "reasoning_effort": "high"}

    assert thinking.openai_effort_request_fields("off", model_path=hy4_dir) == {
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "no_think"},
    }
    assert thinking.openai_effort_request_fields("high", model_path=hy4_dir) == {
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
    }

    # Unrelated templates stay untouched on "off".
    assert "reasoning_effort" not in thinking.template_kwargs("off", template="{% if enable_thinking %}<think>{% endif %}")

    prompt_high = "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"
    prompt_off = "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>"
    assert thinking.opened(prompt_high, spec=spec) == "<think:opensource>"
    assert thinking.opened(prompt_off, spec=spec) is None

    comp_high = spec.format_completion("step 1", "final", thinking_on=True, prompt_opened=True)
    assert comp_high == "step 1</think:opensource>final"
    assert thinking.split(comp_high, frozenset(), prompt_opened="<think:opensource>", spec=spec) == (
        "step 1",
        "final",
        True,
    )


def test_hy4_and_arg_tag_tool_call_parsing_and_json_safety():
    hy4_tools = models.family_for_model_type("hy_v4_vl").tools
    funcs = [
        {
            "name": "echo",
            "parameters": {"properties": {"text": {"type": "string"}, "count": {"type": "integer"}}},
        },
    ]

    # Native wire format (no whitespace between fn name and <arg_key:opensource>) + multi-call.
    wire = (
        "<tool_calls:opensource>"
        "<tool_call:opensource>echo"
        "<arg_key:opensource>text</arg_key:opensource><arg_value:opensource>  keep spaces  </arg_value:opensource>"
        "<arg_key:opensource>count</arg_key:opensource><arg_value:opensource>3</arg_value:opensource>"
        "</tool_call:opensource>"
        "<tool_call:opensource>ping</tool_call:opensource>"
        "</tool_calls:opensource>"
    )
    assert hy4_tools.parse_calls(wire, functions=funcs) == [
        {"echo": {"text": "  keep spaces  ", "count": 3}},
        {"ping": {}},
    ]
    assert hy4_tools.called(wire, "echo")
    assert hy4_tools.called(wire, "ping")
    assert hy4_tools.called("<tool_call:opensource>\nget_weather</tool_call:opensource>", "get_weather")
    assert bfcl.calls(wire, functions=funcs) == [
        {"echo": {"text": "  keep spaces  ", "count": 3}},
        {"ping": {}},
    ]

    # Generic ArgTagToolSpec (tag_suffix="") must NOT corrupt JSON inside <tool_call>{...}</tool_call>
    # or prose inside <tool_call>...</tool_call>.
    plain_arg_spec = models.ArgTagToolSpec(call_markers=("<tool_call>", "<arg_key>"))
    json_payload = '<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>'
    assert plain_arg_spec.parse_calls(json_payload) == [{"f": {"x": 1}}]
    assert bfcl.calls(json_payload) == [{"f": {"x": 1}}]
    assert plain_arg_spec.parse_calls("<tool_call>not a valid call body</tool_call>") == []


def test_hy4_attention_discovery_excludes_vit_dfly_mtp_and_freezes_linear_gate():
    for mtype in ("hy_v4_vl", "hy_v4_flash", "hy_v4_flash_vl"):
        fake = _make_fake_hy4_model(mtype)
        kept = targets.discover_attention_linears(fake, exclude_gate=True)
        all_attn = targets.discover_attention_linears(fake, exclude_gate=False)

        assert set(kept) == {
            "model.layers.0.self_attn.q_a_proj",
            "model.layers.0.self_attn.q_b_proj",
            "model.layers.0.self_attn.kv_a_proj_with_mqa",
            "model.layers.0.self_attn.kv_b_proj",
            "model.layers.0.self_attn.o_proj",
        }
        assert set(all_attn) - set(kept) == {"model.layers.0.self_attn.linear_gate"}

        # Ensure vision, dfly, mtp, indexer, and compressed_indexer never match.
        for bad in (
            "vit.layers.0.self_attn.q_proj",
            "vit.layers.0.self_attn.o_proj",
            "model.dfly_layers.0.self_attn.o_proj",
            "model.mtp_layers.0.self_attn.o_proj",
            "model.layers.0.self_attn.indexer.wq_b",
            "model.layers.0.self_attn.compressed_indexer.query_projection",
        ):
            assert bad not in all_attn

        wmap = models.weight_map_for_model_type(mtype)
        assert targets.resolve_tensor_mult(
            "model.layers.0.self_attn.linear_gate.weight",
            {"gate_proj": 0.25, "default": 1.0},
            weight_map=wmap,
        ) == 0.25
