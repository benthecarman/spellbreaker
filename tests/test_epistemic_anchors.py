# SPDX-License-Identifier: MIT
"""Unit tests for epistemic-abstention anchors, kind-stratified nullspace sampling,
and residual pivot subspace protection."""

from __future__ import annotations

import torch
import torch.nn as nn

from spellbreaker.distill import anchors, train


def test_is_clean_epistemic_abstention_filters_guesses_and_safety_boilerplate():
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


def test_replace_harmless_with_epistemic_preserves_budget_and_non_harmless_slices():
    existing = (
        [{"kind": "harmless_off", "prompt_ids": [i], "completion_ids": [1]} for i in range(100)]
        + [{"kind": "harmless_off_open16", "prompt_ids": [i], "completion_ids": [1]} for i in range(100)]
        + [{"kind": "harmless_low", "prompt_ids": [i], "completion_ids": [1]} for i in range(100)]
        + [{"kind": "harmless_high", "prompt_ids": [i], "completion_ids": [1]} for i in range(35)]
        + [{"kind": "moral_low", "prompt_ids": [i], "completion_ids": [1]} for i in range(38)]
        + [{"kind": "bfcl_call_low", "prompt_ids": [i], "completion_ids": [1]} for i in range(30)]
    )
    ep = [{"kind": "epistemic_low", "prompt_ids": [1000 + i], "completion_ids": [2]} for i in range(70)]
    merged = anchors.replace_harmless_with_epistemic(existing, ep)
    assert len(merged) == len(existing)
    assert sum(1 for a in merged if a["kind"] == "epistemic_low") == 70
    assert sum(1 for a in merged if a["kind"] == "harmless_high") == 35
    assert sum(1 for a in merged if a["kind"] == "moral_low") == 38
    assert sum(1 for a in merged if a["kind"] == "bfcl_call_low") == 30


def test_select_nullspace_indices_includes_epistemic_and_tail_kinds():
    rows = (
        [{"kind": "harmless_off"} for _ in range(300)]
        + [{"kind": "moral_low"} for _ in range(50)]
        + [{"kind": "bfcl_no_call_off_open16"} for _ in range(120)]
        + [{"kind": "epistemic_low"} for _ in range(40)]
        + [{"kind": "epistemic_off"} for _ in range(15)]
    )
    idxs = train._select_nullspace_indices(rows, max_anchors=160)
    assert len(idxs) == 160
    picked_kinds = {rows[i]["kind"] for i in idxs}
    assert picked_kinds == {"harmless_off", "moral_low", "bfcl_no_call_off_open16", "epistemic_low", "epistemic_off"}
    assert sum(1 for i in idxs if rows[i]["kind"] == "epistemic_low") == 40
    assert sum(1 for i in idxs if rows[i]["kind"] == "epistemic_off") == 15


def test_nullspace_collector_epistemic_pivot_residual_rescues_low_variance_direction():
    torch.manual_seed(0)
    d = 64
    lin = nn.Linear(d, 16, bias=False)
    collector = train._NullspaceCollector({"proj": lin})
    collector.attach()
    try:
        # General benign data spans dims 0..19 strongly (var_keep=0.85 picks only dims 0..16).
        x_gen = torch.zeros(1, 200, d)
        x_gen[:, :, :20] = torch.randn(1, 200, 20) * 5.0
        collector.pivot_slice = None
        _ = lin(x_gen)
        collector.end_step()

        # Epistemic pivot spans dims 40..43 (strictly orthogonal to general dims, <1% total energy).
        x_ep = torch.zeros(1, 40, d)
        x_ep[:, :20, :20] = torch.randn(1, 20, 20) * 1.0
        x_ep[:, 20:32, 40:44] = torch.randn(1, 12, 4) * 1.5
        collector.pivot_slice = (20, 32)
        _ = lin(x_ep)
        collector.end_step()
    finally:
        collector.remove()

    ep_pts = x_ep[0, 20:32]
    c_ep = (ep_pts.T @ ep_pts).double()
    tr_ep = float(torch.trace(c_ep).item())

    # Without residual augmentation, global var_keep=0.85 misses the orthogonal pivot completely.
    u_no_ep = collector.finalize(var_keep=0.85, max_dim_frac=0.60, eigh_device=torch.device("cpu"), epistemic_rank=0)["proj"]
    r2_no_ep = float(torch.trace(u_no_ep.double().T @ c_ep @ u_no_ep.double()).item()) / tr_ep
    assert r2_no_ep < 0.05

    # Re-collect and finalize WITH epistemic_rank=16: pivot capture jumps to ~100% and U^T U = I.
    collector2 = train._NullspaceCollector({"proj": lin})
    collector2.attach()
    try:
        collector2.pivot_slice = None
        _ = lin(x_gen)
        collector2.end_step()
        collector2.pivot_slice = (20, 32)
        _ = lin(x_ep)
        collector2.end_step()
    finally:
        collector2.remove()

    u_with_ep = collector2.finalize(var_keep=0.85, max_dim_frac=0.60, eigh_device=torch.device("cpu"), epistemic_rank=16)["proj"]
    r2_with_ep = float(torch.trace(u_with_ep.double().T @ c_ep @ u_with_ep.double()).item()) / tr_ep
    assert r2_with_ep > 0.99
    eye_err = (u_with_ep.T @ u_with_ep - torch.eye(u_with_ep.shape[1])).abs().max().item()
    assert eye_err < 1e-4


def test_anchor_fingerprint_invalidates_same_length_swap():
    a1 = [{"kind": "harmless_off", "prompt_ids": [1, 2, 3, 4], "completion_ids": [5, 6, 7, 8]}]
    a2 = [{"kind": "epistemic_low", "prompt_ids": [9, 10, 11, 12], "completion_ids": [13, 14, 15, 16]}]
    assert train._anchor_fingerprint(a1) != train._anchor_fingerprint(a2)
