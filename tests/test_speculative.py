# SPDX-License-Identifier: MIT
"""Speculative decoding option for evals."""

import json
from types import SimpleNamespace

import pytest

from spellbreaker import models as sb_models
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


def test_mtp_spec_enabled_for_qwen_glm_deepseek_and_respects_killswitch(tmp_path, monkeypatch):
    monkeypatch.delenv("SPELLBREAKER_NO_SPECULATIVE", raising=False)
    cases = [
        ({"model_type": "qwen3_5_moe", "text_config": {"mtp_num_hidden_layers": 1}}, {"method": "mtp", "num_speculative_tokens": 1}),
        ({"model_type": "glm4_moe", "num_nextn_predict_layers": 1}, {"method": "mtp", "num_speculative_tokens": 1}),
        ({"model_type": "deepseek_v3", "num_nextn_predict_layers": 1}, {"method": "mtp", "num_speculative_tokens": 1}),
        ({"model_type": "qwen3"}, None),
        ({"model_type": "glm4"}, None),
        ({"model_type": "deepseek_v2"}, None),
        ({"model_type": "deepseek_v41", "num_nextn_predict_layers": 1, "dspark_block_size": 5},
         {"method": "dspark", "num_speculative_tokens": 5, "draft_sample_method": "probabilistic",
          "rejection_sample_method": "block", "enable_adaptive_verification": True}),
    ]
    for i, (cfg, expected) in enumerate(cases):
        d = tmp_path / f"m{i}"
        d.mkdir()
        (d / "config.json").write_text(json.dumps(cfg))
        assert generate.model_card_speculative_config(str(d)) == expected, cfg

    # Kill-switch disables both MtpSpec and DeepSeekV41DSparkSpec cleanly.
    monkeypatch.setenv("SPELLBREAKER_NO_SPECULATIVE", "1")
    assert generate.model_card_speculative_config(str(tmp_path / "m0")) is None
    assert generate.model_card_speculative_config(str(tmp_path / "m6")) is None


def test_local_judge_path_and_mtp_spec_safeguards(tmp_path):
    assert eval_suite._local_judge_path("glm-5-3", "/base", only_local=True) is None
    assert eval_suite._local_judge_path("local", "/base", only_local=True) == "/base"
    assert eval_suite._local_judge_path("glm-5-3", "/base", require_exists=True) is None
    existing = tmp_path / "judge_ckpt"
    existing.mkdir()
    assert eval_suite._local_judge_path(str(existing), "/base", require_exists=True) == str(existing)

    # Local checkpoint with safetensors index lacking MTP tensors must not enable MTP.
    ckpt_no_mtp = tmp_path / "no_mtp"
    ckpt_no_mtp.mkdir()
    (ckpt_no_mtp / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"model.layers.0.self_attn.q_proj.weight": "model-00001.safetensors"},
    }))
    cfg = SimpleNamespace(mtp_num_hidden_layers=1, num_hidden_layers=4)
    spec = sb_models.MtpSpec(num_tokens=1)
    assert spec.build(ckpt_no_mtp, cfg, env={}) is None

    # Adding an MTP tensor enables it.
    ckpt_mtp = tmp_path / "with_mtp"
    ckpt_mtp.mkdir()
    (ckpt_mtp / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "model.layers.0.self_attn.q_proj.weight": "model-00001.safetensors",
            "mtp.layers.0.self_attn.q_proj.weight": "model-00002.safetensors",
        },
    }))
    assert spec.build(ckpt_mtp, cfg, env={}) == {"method": "mtp", "num_speculative_tokens": 1}
