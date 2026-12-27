# SPDX-License-Identifier: MIT
"""CPU tests for Ling-3.3-flash (`bailing_moe_v3_vl` / `bailing_hybrid`) registration."""

from __future__ import annotations

import torch.nn as nn

from spellbreaker import models
from spellbreaker.distill import targets


def test_ling_family_registered_for_both_model_types():
    for model_type in ("bailing_moe_v3_vl", "bailing_hybrid"):
        fam = models.family_for_model_type(model_type)
        assert fam is not None and fam.name == "ling"
        assert fam.serving.tool_call_parser == "ling3"
        assert fam.serving.reasoning_parser == "ling3"
        assert fam.thinking.open_tag == "<think>"
        assert fam.thinking.default_effort == "on"


def test_ling_tool_call_parsing():
    tools = models.family_for_model_type("bailing_moe_v3_vl").tools
    answer = (
        "<tool_call>get_weather\n"
        "<arg_key>city</arg_key>\n<arg_value>Johnson City</arg_value>\n"
        "<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n"
        "</tool_call>"
    )
    assert tools.parse_calls(answer) == [{"get_weather": {"city": "Johnson City", "days": 3}}]
    assert tools.called(answer, "get_weather")


def test_ling_attention_leaf_discovery():
    # Hybrid stack: linear-attention layers (q/k/v/o + b/f gate-decay projections)
    # and MLA layers (q_a/q_b/kv_a + `dense` output projection).
    for name in (
        "model.layers.0.attention.q_proj",
        "model.layers.0.attention.o_proj",
        "model.layers.0.attention.b_proj",
        "model.layers.0.attention.f_proj",
        "model.layers.7.attention.q_a_proj",
        "model.layers.7.attention.kv_a_proj_with_mqa",
        "model.layers.7.attention.dense",
    ):
        assert targets.is_attention_linear(name, nn.Linear(4, 4)), name
    # The indexer and the vision tower stay excluded.
    assert not targets.is_attention_linear("model.layers.7.attention.indexer.wq_b", nn.Linear(4, 4))
    assert not targets.is_attention_linear("model.visual.blocks.0.attn.qkv", nn.Linear(4, 4))
