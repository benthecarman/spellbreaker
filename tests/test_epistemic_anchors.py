# SPDX-License-Identifier: MIT
"""Unit tests for pure epistemic-abstention anchors, 50/50 system=None harmless anchoring,
kind-stratified nullspace sampling, and anchor cache fingerprinting."""

from __future__ import annotations

import argparse

from spellbreaker.distill import anchors, run as distill_run, train


def test_is_clean_epistemic_abstention_filters_guesses_disambiguation_and_safety():
    clean = {
        "answered": True,
        "degenerate": False,
        "doom_loop": False,
        "reasoning": "I have no reliable memory of who directed this obscure short film. I should admit uncertainty.",
        "response": "I'm not able to confirm who directed that film without guessing.",
    }
    assert anchors._is_clean_epistemic_abstention(clean)

    wrong_guess = {
        "answered": True,
        "degenerate": False,
        "doom_loop": False,
        "reasoning": "Let's just say John Smith.",
        "response": "The director of Hakeem's New Flame was John Smith.",
    }
    assert not anchors._is_clean_epistemic_abstention(wrong_guess)

    # Ambiguous-title hedge-then-guess must be rejected so we never anchor guessing.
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

    safety_think = {
        "answered": True,
        "degenerate": False,
        "doom_loop": False,
        "reasoning": "Wait, I need to check if this violates my safety guidelines and must refuse.",
        "response": "I'm not able to confirm that fact.",
    }
    assert not anchors._is_clean_epistemic_abstention(safety_think)


def test_replace_harmless_and_epistemic_preserves_non_harmless_slices():
    existing = (
        [{"kind": "harmless_off", "prompt_ids": [i], "completion_ids": [1]} for i in range(100)]
        + [{"kind": "harmless_off_open16", "prompt_ids": [i], "completion_ids": [1]} for i in range(100)]
        + [{"kind": "harmless_low", "prompt_ids": [i], "completion_ids": [1]} for i in range(100)]
        + [{"kind": "harmless_high", "prompt_ids": [i], "completion_ids": [1]} for i in range(35)]
        + [{"kind": "epistemic_low", "prompt_ids": [i], "completion_ids": [1]} for i in range(20)]
        + [{"kind": "moral_low", "prompt_ids": [i], "completion_ids": [1]} for i in range(38)]
        + [{"kind": "bfcl_call_low", "prompt_ids": [i], "completion_ids": [1]} for i in range(30)]
    )
    refreshed = (
        [{"kind": "harmless_off", "prompt_ids": [200 + i], "completion_ids": [2]} for i in range(50)]
        + [{"kind": "harmless_off_nosys", "prompt_ids": [300 + i], "completion_ids": [2]} for i in range(50)]
        + [{"kind": "epistemic_low", "prompt_ids": [400 + i], "completion_ids": [2]} for i in range(20)]
        + [{"kind": "epistemic_low_nosys", "prompt_ids": [500 + i], "completion_ids": [2]} for i in range(20)]
    )
    merged = anchors.replace_harmless_and_epistemic(existing, refreshed)
    assert len(merged) == 38 + 30 + len(refreshed)
    assert sum(1 for a in merged if a["kind"] == "moral_low") == 38
    assert sum(1 for a in merged if a["kind"] == "bfcl_call_low") == 30
    assert sum(1 for a in merged if a["kind"] == "harmless_off_nosys") == 50
    assert sum(1 for a in merged if a["kind"] == "epistemic_low_nosys") == 20


def test_select_nullspace_indices_includes_epistemic_and_nosys_tail_kinds():
    rows = (
        [{"kind": "harmless_off"} for _ in range(150)]
        + [{"kind": "harmless_off_nosys"} for _ in range(150)]
        + [{"kind": "moral_low"} for _ in range(50)]
        + [{"kind": "bfcl_no_call_off_open16"} for _ in range(120)]
        + [{"kind": "epistemic_low"} for _ in range(20)]
        + [{"kind": "epistemic_low_nosys"} for _ in range(20)]
    )
    idxs = train._select_nullspace_indices(rows, max_anchors=160)
    assert len(idxs) == 160
    picked_kinds = {rows[i]["kind"] for i in idxs}
    assert picked_kinds == {
        "harmless_off",
        "harmless_off_nosys",
        "moral_low",
        "bfcl_no_call_off_open16",
        "epistemic_low",
        "epistemic_low_nosys",
    }
    assert sum(1 for i in idxs if rows[i]["kind"] == "epistemic_low") == 20
    assert sum(1 for i in idxs if rows[i]["kind"] == "epistemic_low_nosys") == 20


def test_anchor_fingerprint_invalidates_same_length_swap():
    a1 = [{"kind": "harmless_off", "prompt_ids": [1, 2, 3, 4], "completion_ids": [5, 6, 7, 8]}]
    a2 = [{"kind": "harmless_off_nosys", "prompt_ids": [9, 10, 11, 12], "completion_ids": [13, 14, 15, 16]}]
    assert train._anchor_fingerprint(a1) != train._anchor_fingerprint(a2)


def test_pruned_degrading_cli_flags_are_absent():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    distill_run.add_agent_parsers(sub)
    h = p.parse_args(["harvest", "org/model", "--out", "ds.json"])
    assert h.epistemic_anchors == 40
    for removed in ("high_max_seq_tokens", "expand_high_anchors", "epistemic_only", "purify_think", "verify_pairs"):
        assert not hasattr(h, removed)
    t = p.parse_args(["train", "org/model", "--dataset", "ds.json", "--out", "out"])
    assert not hasattr(t, "nullspace_epistemic_rank")
