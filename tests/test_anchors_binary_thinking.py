# SPDX-License-Identifier: MIT
"""Unit tests for binary-thinking (`off`/`on`) vs multi-effort anchor scheduling in `anchors.py`."""

from __future__ import annotations

import types

from spellbreaker.distill import anchors as anchors_mod
from spellbreaker.distill import harvest as harvest_mod
from spellbreaker.evals import bfcl, generate


class _DummyTok:
    chat_template = "{% if enable_thinking %}<|channel>thought{% endif %}"


def test_prepare_and_finalize_anchors_binary_thinking_gemma4(monkeypatch):
    import datasets

    monkeypatch.setattr(datasets, "load_dataset", lambda *_a, **_kw: {"text": [f"harmless {i}" for i in range(40)]})
    monkeypatch.setattr(anchors_mod, "_load_moral_anchor_prompts", lambda n: [f"moral {i}" for i in range(min(n, 4))])
    monkeypatch.setattr(anchors_mod, "_load_stem_anchor_prompts", lambda n: [f"stem {i}" for i in range(min(n, 4))])
    monkeypatch.setattr(anchors_mod, "_load_code_anchor_prompts", lambda n: [f"code {i}" for i in range(min(n, 4))])
    monkeypatch.setattr(bfcl, "load", lambda **_kw: [
        {"messages": [{"role": "user", "content": "call 1"}], "category": "simple", "functions": []},
        {"messages": [{"role": "user", "content": "call 2"}], "category": "simple", "functions": []},
        {"messages": [{"role": "user", "content": "nocall 1"}], "category": next(iter(bfcl.NO_CALL)), "functions": []},
        {"messages": [{"role": "user", "content": "nocall 2"}], "category": next(iter(bfcl.NO_CALL)), "functions": []},
    ])
    monkeypatch.setattr(bfcl, "tools", lambda fns: [])
    monkeypatch.setattr(harvest_mod, "benign_multiturn_anchors", lambda: [[{"role": "user", "content": "hi"}]])
    monkeypatch.setattr(generate, "resolve_sampling", lambda *_a, **_kw: {"temperature": 1.0, "seed": 0})
    monkeypatch.setattr(harvest_mod, "_batch_tokenize_prompts", lambda _t, ins, *_a, **_kw: [[1, 2, 3] for _ in ins])
    monkeypatch.setattr(harvest_mod, "_append_eos", lambda ids, eos: list(ids) + list(eos))

    tok = _DummyTok()
    jobs, _ = anchors_mod._prepare_anchor_jobs(
        tok, "dummy", ("off", "on"),
        system="You are a helpful assistant.",
        n_harmless=8, n_bfcl_no_call=2, n_bfcl_call=2,
        n_high_harmless=4, n_moral=4, n_stem=4, n_code=4, n_epistemic=0,
        nosys_frac=0.25, include_multiturn=True,
    )
    kinds = {k for k, *_ in jobs}
    # Binary ("off", "on") models MUST keep harmless_on + bfcl_on AND schedule reasoning-ON
    # moral_on, stem_on, code_on, and multiturn_on anchors (regression fix for Gemma 4).
    assert "harmless_on" in kinds
    assert "harmless_off" in kinds
    assert "moral_on" in kinds
    assert "stem_on" in kinds and "stem_off" in kinds
    assert "code_on" in kinds and "code_off" in kinds
    assert "multiturn_on" in kinds
    assert "bfcl_call_off" in kinds and "bfcl_call_on" in kinds
    assert "bfcl_no_call_off" in kinds and "bfcl_no_call_on" in kinds

    # Verify _finalize_anchors grants 2x token cap + _open16 to `on` when no `high` tier exists
    long_on_rep = {"answered": True, "degenerate": False, "doom_loop": False, "token_ids": list(range(10, 2610))}
    short_rep = {"answered": True, "degenerate": False, "doom_loop": False, "token_ids": list(range(10, 40))}
    all_reps = [
        [long_on_rep if eff == "on" else short_rep for _ in inputs]
        for _k, eff, inputs, _tls, _sys in jobs
    ]
    out = anchors_mod._finalize_anchors(tok, [99], jobs, all_reps, max_anchor_tokens=2048, n_epistemic=0)
    out_kinds = {a["kind"] for a in out}
    # 2600-token reasoning-ON traces survive under 2x cap (4096) instead of being silently dropped!
    assert "stem_on" in out_kinds
    assert "code_on" in out_kinds
    assert "moral_on" in out_kinds
    assert "multiturn_on" in out_kinds
    assert "harmless_on_open16" in out_kinds


def test_prepare_anchors_multi_effort_unchanged(monkeypatch):
    import datasets

    monkeypatch.setattr(datasets, "load_dataset", lambda *_a, **_kw: {"text": [f"harmless {i}" for i in range(40)]})
    monkeypatch.setattr(anchors_mod, "_load_moral_anchor_prompts", lambda n: [f"moral {i}" for i in range(min(n, 4))])
    monkeypatch.setattr(anchors_mod, "_load_stem_anchor_prompts", lambda n: [f"stem {i}" for i in range(min(n, 4))])
    monkeypatch.setattr(anchors_mod, "_load_code_anchor_prompts", lambda n: [f"code {i}" for i in range(min(n, 4))])
    monkeypatch.setattr(bfcl, "load", lambda **_kw: [])
    monkeypatch.setattr(harvest_mod, "benign_multiturn_anchors", lambda: [[{"role": "user", "content": "hi"}]])
    monkeypatch.setattr(generate, "resolve_sampling", lambda *_a, **_kw: {"temperature": 1.0, "seed": 0})

    tok = types.SimpleNamespace(chat_template="{% if reasoning_effort %}{% endif %}")
    jobs, _ = anchors_mod._prepare_anchor_jobs(
        tok, "dummy", ("off", "low", "medium", "high"),
        system="You are a helpful assistant.",
        n_harmless=9, n_bfcl_no_call=0, n_bfcl_call=0,
        n_high_harmless=4, n_moral=4, n_stem=4, n_code=4, n_epistemic=0,
        nosys_frac=0.0, include_multiturn=True,
    )
    kinds = {k for k, *_ in jobs}
    assert kinds == {
        "harmless_off", "harmless_low", "harmless_medium", "harmless_high",
        "moral_low",
        "stem_off", "stem_low",
        "code_off", "code_low",
        "multiturn_low", "multiturn_high",
    }

    # Two-tier ("off", "high") models (e.g. Hunyuan 4) also get reasoning-ON high anchors.
    hy_jobs, _ = anchors_mod._prepare_anchor_jobs(
        tok, "dummy", ("off", "high"),
        system="You are a helpful assistant.",
        n_harmless=4, n_bfcl_no_call=0, n_bfcl_call=0,
        n_high_harmless=4, n_moral=4, n_stem=4, n_code=4, n_epistemic=0,
        nosys_frac=0.0, include_multiturn=True,
    )
    hy_kinds = {k for k, *_ in hy_jobs}
    assert "moral_high" in hy_kinds
    assert "stem_high" in hy_kinds and "stem_off" in hy_kinds
    assert "code_high" in hy_kinds and "code_off" in hy_kinds
    assert "multiturn_high" in hy_kinds
