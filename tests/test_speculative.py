# SPDX-License-Identifier: MIT
"""Speculative decoding option for evals."""

import json

import pytest

from spellbreaker.evals import generate, run, suite as eval_suite


def test_speculative_config_needs_vllm(tmp_path):
    with pytest.raises(SystemExit, match="--backend vllm"):
        run.qualify("some/model", tmp_path, backend="hf", speculative_config={"method": "dspark"})


def test_auto_speculative_resolves_from_model_card_and_respects_explicit_none(tmp_path):
    ckpt = tmp_path / "qwen4_ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({
        "model_type": "qwen4_moe",
        "mtp_num_hidden_layers": 1,
        "num_hidden_layers": 4,
    }))
    expected = {"method": "mtp", "num_speculative_tokens": 3, "index_share_for_mtp_iteration": True}
    assert generate.resolve_speculative_config(generate.AUTO_SPECULATIVE, str(ckpt)) == expected
    assert generate.resolve_speculative_config(None, str(ckpt)) is None
    assert generate.resolve_speculative_config({"method": "custom"}, str(ckpt)) == {"method": "custom"}
    # Non-existent mock paths return None without network calls.
    assert generate.resolve_speculative_config(generate.AUTO_SPECULATIVE, "nonexistent/mock-model") is None


def test_vllm_session_and_distinct_judge_auto_resolve_speculative(tmp_path):
    ckpt = tmp_path / "mistral5_ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({
        "model_type": "mistral_large5",
        "mtp": {"depth": 3},
    }))
    expected = {"method": "mtp", "num_speculative_tokens": 3}

    with generate.vllm_session(str(ckpt)) as sess:
        assert sess.speculative_config == expected
        # Nested session with default AUTO_SPECULATIVE reuses the same session.
        with generate.vllm_session(str(ckpt)) as inner:
            assert inner is sess

    # Explicit speculative_config=None forces off.
    with generate.vllm_session(str(ckpt), speculative_config=None) as sess_off:
        assert sess_off.speculative_config is None

    # Distinct local judge checkpoint resolves its own model-card speculative config.
    assert eval_suite._judge_spec_cfg(str(ckpt), "/models/other_base", None) == expected
    assert eval_suite._judge_spec_cfg("/models/other_base", "/models/other_base", {"method": "dspark"}) == {
        "method": "dspark"
    }
