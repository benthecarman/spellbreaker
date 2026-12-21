# SPDX-License-Identifier: MIT
"""Unit tests for CPU-only LoRA adapter SVD and static logit-lens inspection."""

from __future__ import annotations

import json
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from spellbreaker.distill import inspect as inspect_mod


class _DummyTokenizer:
    def __init__(self, vocab: list[str]) -> None:
        self._vocab = vocab

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._vocab[i] for i in ids)


def test_factorized_svd_matches_dense_svd():
    torch.manual_seed(0)
    b = torch.randn(32, 4, dtype=torch.float32)
    a = torch.randn(4, 24, dtype=torch.float32)
    scale = 2.0
    u, s, vh = inspect_mod.factorized_svd(b, a, scale)
    recon = (u * s.unsqueeze(0)) @ vh
    dense = (b.double() @ a.double()) * scale
    assert torch.allclose(recon, dense, atol=1e-6)
    st = inspect_mod.spectral_stats(s)
    assert 1.0 <= st["pr"] <= 4.0
    assert 1 <= st["k90"] <= st["k95"] <= 4
    assert 0.0 < st["top1_energy"] <= st["top4_energy"] <= 1.0 + 1e-6


def test_inspect_adapter_spectral_and_logit_lens(tmp_path):
    torch.manual_seed(1)
    d, r, vocab_n = 16, 4, 20
    # Make L1 o_proj's dominant left singular vector align strongly with e_0
    b1 = torch.zeros(d, r)
    b1[0, 0] = 5.0
    b1[1, 1] = 1.0
    a1 = torch.zeros(r, d)
    a1[0, 0] = 1.0
    a1[1, 1] = 1.0

    state = {
        "model.layers.0.self_attn.o_proj": {"A": torch.randn(r, d), "B": torch.randn(d, r), "r": r, "scale": 2.0},
        "model.layers.1.self_attn.o_proj": {"A": a1, "B": b1, "r": r, "scale": 2.0},
        "__meta__": {"kind": "zerosft_ipo", "rank": r},
    }
    ad_path = tmp_path / "adapter.pt"
    torch.save(state, ad_path)

    # Pure spectral mode (no --base)
    res_spec = inspect_mod.inspect_adapter(ad_path)
    assert res_spec["n_modules"] == 2
    assert res_spec["n_layers"] == 2
    assert res_spec["logit_lens"] is None
    assert "o_proj" in res_spec["components"]
    assert "Adapter Inspect: adapter.pt" in inspect_mod.format_report(res_spec)

    # Full logit-lens mode with post_attention_layernorm weighting
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(json.dumps({"model_type": "gemma4_unified"}), encoding="utf-8")
    head = torch.zeros(vocab_n, d)
    head[3, 0] = 10.0   # "prohibited" strongly positive on dim 0
    head[7, 0] = -10.0  # "I" strongly negative on dim 0
    save_file(
        {
            "model.embed_tokens.weight": head,
            "model.norm.weight": torch.ones(d),
            "model.layers.1.post_attention_layernorm.weight": torch.full((d,), 2.0),
        },
        str(base_dir / "model.safetensors"),
    )
    vocab = [f"tok{i}" for i in range(vocab_n)]
    vocab[3] = " prohibited"
    vocab[7] = "I"
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer(vocab)):
        res_ll = inspect_mod.inspect_adapter(
            ad_path, base_model=base_dir, late_layers=1, top_vecs=2, top_tokens=3,
        )

    ll = res_ll["logit_lens"]
    assert ll is not None
    assert ll["used_post_sublayer_norm"] is True
    assert ll["head_key"] == "model.embed_tokens.weight"
    assert len(ll["modules"]) == 1
    u1 = ll["modules"][0]["directions"][0]
    poles = {u1["pos_tokens"][0]["token"], u1["neg_tokens"][0]["token"]}
    assert poles == {" prohibited", "I"}
    report = inspect_mod.format_report(res_ll)
    assert "Static Logit-Lens" in report
    assert "prohibited" in report


def test_inspect_adapter_hybrid_sublayer_energy_warning(tmp_path):
    torch.manual_seed(2)
    d, r = 16, 4
    # Heavy linear_attn (>65% energy) paired with lighter self_attn
    state = {
        "model.layers.0.linear_attn.in_proj_qkv": {
            "A": torch.ones(r, d), "B": torch.ones(d, r) * 3.0, "r": r, "scale": 1.0,
        },
        "model.layers.1.self_attn.o_proj": {
            "A": torch.ones(r, d), "B": torch.ones(d, r) * 0.5, "r": r, "scale": 1.0,
        },
        "__meta__": {"kind": "zerosft_ipo", "rank": r},
    }
    ad_path = tmp_path / "hybrid.pt"
    torch.save(state, ad_path)

    res = inspect_mod.inspect_adapter(ad_path)
    sls = res["overall"]["sublayer_energy_share"]
    assert sls["linear_attn"] > 0.65
    assert sls["self_attn"] < 0.35
    assert any("linear_attn" in w for w in res["warnings"])
    report = inspect_mod.format_report(res)
    assert "Sublayer energy share:" in report
    assert "WARNING:" in report


def test_inspect_adapter_overstep_outer_skew_and_rank_collapse_warnings(tmp_path):
    d, r = 16, 4
    # 12-layer adapter with heavy rank-1 early+late o_proj and tiny mid layers + high max_rel_delta
    b_r1 = torch.zeros(d, r)
    b_r1[0, 0] = 3.0
    a_r1 = torch.zeros(r, d)
    a_r1[0, 0] = 1.0
    state: dict = {"__meta__": {"kind": "zerosft_ipo", "rank": r, "max_rel_delta": 0.052}}
    for lidx in range(12):
        scale = 2.0 if (lidx < 4 or lidx >= 8) else 0.05
        state[f"model.layers.{lidx}.self_attn.o_proj"] = {
            "A": a_r1.clone(), "B": b_r1.clone(), "r": r, "scale": scale,
        }
    ad_path = tmp_path / "overstep.pt"
    torch.save(state, ad_path)

    res = inspect_mod.inspect_adapter(ad_path)
    joined = "\n".join(res["warnings"])
    assert "max_rel_delta=0.0520" in joined
    assert "outer-layer energy skew" in joined
    assert "rank collapse" in joined

    # Scaling down to mult=0.4 clears the max_rel_delta and high-frob rank-collapse warnings.
    res_scaled = inspect_mod.inspect_adapter(ad_path, mult=0.4)
    joined_scaled = "\n".join(res_scaled["warnings"])
    assert "max_rel_delta" not in joined_scaled
