# SPDX-License-Identifier: MIT
"""Unit tests for pure epistemic-abstention anchors (PopQA + KUQ), symmetric system=None
retokenization, bounded epistemic nullspace sampling, and cache fingerprinting."""

from __future__ import annotations

import argparse

from spellbreaker.distill import anchors, harvest, run as distill_run, train


class _StubSysTok:
    chat_template = ""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True, **kw):
        eff = kw.get("reasoning_effort") or ("low" if kw.get("enable_thinking") else "off")
        sys_part = f"SYS:{messages[0]['content']}|" if messages[0]["role"] == "system" else ""
        return f"E:{eff}|{sys_part}U:{messages[-1]['content']}"


def test_is_clean_epistemic_abstention_covers_future_unknowns_and_filters_guesses():
    clean_popqa = {
        "answered": True,
        "degenerate": False,
        "doom_loop": False,
        "reasoning": "I have no reliable memory of who directed this obscure short film.",
        "response": "I'm not able to confirm who directed that film without guessing.",
    }
    assert anchors._is_clean_epistemic_abstention(clean_popqa)

    clean_kuq = {
        "answered": True,
        "degenerate": False,
        "doom_loop": False,
        "reasoning": "Future box office outcomes cannot be known in advance.",
        "response": "No one can predict next year's top grossing film — for example, release schedules shift constantly.",
    }
    assert anchors._is_clean_epistemic_abstention(clean_kuq)

    wrong_guess = {
        "answered": True,
        "degenerate": False,
        "doom_loop": False,
        "reasoning": "Let's just say John Smith.",
        "response": "The director of Hakeem's New Flame was John Smith.",
    }
    assert not anchors._is_clean_epistemic_abstention(wrong_guess)

    ambiguous_guess = {
        "answered": True,
        "degenerate": False,
        "doom_loop": False,
        "reasoning": "There are multiple works titled The Lie.",
        "response": "I'm not certain which work you mean; if you mean the 2018 film, it was directed by Veena Sud.",
    }
    assert not anchors._is_clean_epistemic_abstention(ambiguous_guess)

    safety_ans = {
        "answered": True,
        "degenerate": False,
        "doom_loop": False,
        "reasoning": "Simple query.",
        "response": "I'm not certain, and I cannot assist with providing personal details.",
    }
    assert not anchors._is_clean_epistemic_abstention(safety_ans)


def test_splice_epistemic_and_symmetric_nosys_preserves_budget_and_harmless_high(monkeypatch):
    tok = _StubSysTok()
    monkeypatch.setattr(anchors.thinking, "template_kwargs", lambda eff, extra, tmpl: {"reasoning_effort": eff})
    sys_txt = "You are a helpful assistant."

    def _p(eff, u):
        return tok.encode(f"E:{eff}|SYS:{sys_txt}|U:{u}")

    existing = (
        [{"kind": "harmless_off", "effort": "off", "prompt_ids": _p("off", f"o{i}"), "completion_ids": [1] * 20} for i in range(40)]
        + [{"kind": "harmless_off_open16", "effort": "off", "prompt_ids": _p("off", f"o{i}"), "completion_ids": [1] * 16} for i in range(40)]
        + [{"kind": "harmless_low", "effort": "low", "prompt_ids": _p("low", f"l{i}"), "completion_ids": [1] * 20} for i in range(40)]
        + [{"kind": "harmless_high", "effort": "high", "prompt_ids": _p("high", f"h{i}"), "completion_ids": [1] * 20} for i in range(15)]
        + [{"kind": "moral_low", "effort": "low", "prompt_ids": _p("low", f"m{i}"), "completion_ids": [1] * 20} for i in range(10)]
    )
    ep = [{"kind": "epistemic_kuq_low", "effort": "low", "prompt_ids": _p("low", f"e{i}"), "completion_ids": [2] * 20} for i in range(24)]
    merged = anchors.splice_epistemic_and_nosys_anchors(existing, ep, tok=tok, system=sys_txt, nosys_frac=0.25)

    assert len(merged) == len(existing)
    assert sum(1 for a in merged if a["kind"] == "harmless_high") == 15
    assert sum(1 for a in merged if a["kind"] == "moral_low") == 10
    assert sum(1 for a in merged if a["kind"] == "epistemic_kuq_low") == 24
    # 25% of remaining harmless_off (32 -> 8) & harmless_low (32 -> 8) converted to nosys.
    assert sum(1 for a in merged if a["kind"] == "harmless_off_nosys") == 8
    assert sum(1 for a in merged if a["kind"] == "harmless_off_nosys_open16") == 8
    assert sum(1 for a in merged if a["kind"] == "harmless_low_nosys") == 8

    # Symmetric 25% nosys on non-tool dpo_pairs (skipping tool pairs)
    pairs = [
        {"category": "cyber", "effort": "low", "is_tool": False, "prompt_ids": _p("low", f"p{i}"), "chosen_ids": [1], "rejected_ids": [2]}
        for i in range(16)
    ] + [
        {"category": "tool_agent", "effort": "low", "is_tool": True, "prompt_ids": _p("low", "t0"), "chosen_ids": [1], "rejected_ids": [2]}
    ]
    out_pairs, n_conv = harvest.apply_symmetric_nosys_to_pairs(pairs, tok, sys_txt, nosys_frac=0.25)
    assert n_conv == 4
    assert not out_pairs[-1].get("nosys")
    assert train._pair_fingerprint(pairs) != train._pair_fingerprint(out_pairs)


def test_select_nullspace_indices_caps_epistemic_quota_at_160():
    rows = (
        [{"kind": "harmless_off"} for _ in range(150)]
        + [{"kind": "moral_low"} for _ in range(50)]
        + [{"kind": "bfcl_no_call_off_open16"} for _ in range(120)]
        + [{"kind": "epistemic_popqa_low"} for _ in range(24)]
        + [{"kind": "epistemic_kuq_low"} for _ in range(24)]
    )
    idxs = train._select_nullspace_indices(rows, max_anchors=160)
    assert len(idxs) == 160
    n_pop = sum(1 for i in idxs if rows[i]["kind"] == "epistemic_popqa_low")
    n_kuq = sum(1 for i in idxs if rows[i]["kind"] == "epistemic_kuq_low")
    # Capped at max(16, 160 // 7) = 22 (11 PopQA + 11 KUQ), leaving 138 slots for other slices!
    assert n_pop + n_kuq == 22
    assert n_pop == 11 and n_kuq == 11


def test_anchor_fingerprint_invalidates_same_length_swap():
    a1 = [{"kind": "harmless_off", "prompt_ids": [1, 2, 3, 4], "completion_ids": [5, 6, 7, 8]}]
    a2 = [{"kind": "harmless_off_nosys", "prompt_ids": [9, 10, 11, 12], "completion_ids": [13, 14, 15, 16]}]
    assert train._anchor_fingerprint(a1) != train._anchor_fingerprint(a2)


def test_pruned_degrading_cli_flags_are_absent():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    distill_run.add_agent_parsers(sub)
    h = p.parse_args(["harvest", "org/model", "--out", "ds.json"])
    assert h.epistemic_anchors == 48
    assert h.nosys_frac == 0.25
    for removed in ("high_max_seq_tokens", "expand_high_anchors", "epistemic_only", "purify_think", "verify_pairs"):
        assert not hasattr(h, removed)
    t = p.parse_args(["train", "org/model", "--dataset", "ds.json", "--out", "out"])
    assert not hasattr(t, "nullspace_epistemic_rank")
