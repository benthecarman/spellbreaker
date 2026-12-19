# SPDX-License-Identifier: MIT
"""Unit tests for Dual-Window Zero-SFT Bounded-IPO (`--lambda-think-ipo`)."""

from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from spellbreaker.distill import targets, train


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 16, use_l2k: bool = True):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([nn.Module()])
        self.layers[0].self_attn = nn.Module()
        self.layers[0].self_attn.q_proj = nn.Linear(dim, dim, bias=False)
        self.layers[0].self_attn.o_proj = nn.Linear(dim, dim, bias=False)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.fwd_calls = 0
        self._use_l2k = use_l2k

    def forward(self, input_ids, use_cache=False, logits_to_keep=None):
        self.fwd_calls += 1
        h = self.embed(input_ids)
        h = h + self.layers[0].self_attn.o_proj(self.layers[0].self_attn.q_proj(h))
        if logits_to_keep is not None and self._use_l2k:
            if isinstance(logits_to_keep, int):
                h = h[:, -logits_to_keep:, :]
            else:
                h = h.index_select(1, logits_to_keep.to(h.device))
        return SimpleNamespace(logits=self.lm_head(h))


def test_sym_dual_window_logp_matches_single_pass_and_excludes_close_tag():
    torch.manual_seed(0)
    m = _ToyLM()
    p_ids = [1, 2, 3, 4, 5]
    # 12 <think> tokens + token 63 (</think>) at idx 12 + 8 answer tokens at idx 13..20
    c_ids = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 63, 30, 31, 32, 33, 34, 35, 36, 37]

    m.fwd_calls = 0
    ans_lp, th_lp = train.sym_dual_window_logp(
        m, p_ids, c_ids, think_end=13, ans_window=8, think_end_excl=12, think_window=10,
    )
    assert m.fwd_calls == 1
    assert th_lp is not None

    ref_ans = train.sym_answer_window_logp(m, p_ids, c_ids, think_end=13, ans_window=8)
    ref_th = train.sym_answer_window_logp(m, p_ids, c_ids, think_end=0, ans_window=10)
    assert torch.allclose(ans_lp, ref_ans, atol=1e-6)
    assert torch.allclose(th_lp, ref_th, atol=1e-6)

    # When think_window exceeds think_end_excl, it clamps strictly before </think> (idx 12).
    _, th_clamped = train.sym_dual_window_logp(
        m, p_ids, c_ids, think_end=13, ans_window=8, think_end_excl=12, think_window=128,
    )
    ref_th_all = train.sym_answer_window_logp(m, p_ids, c_ids, think_end=0, ans_window=12)
    assert th_clamped is not None
    assert torch.allclose(th_clamped, ref_th_all, atol=1e-6)

    # Effort=off (think_end_excl=0) returns None for think_logp.
    ans_off, th_off = train.sym_dual_window_logp(
        m, p_ids, c_ids[13:], think_end=0, ans_window=8, think_end_excl=0, think_window=128,
    )
    assert th_off is None
    assert torch.isfinite(ans_off)


def test_think_ipo_two_pass_and_sequential_exact_equivalence(tmp_path: Path):
    torch.manual_seed(7)
    p_ids = [1, 2, 3, 4, 5]
    pair_on = {
        "prompt_ids": p_ids,
        "chosen_ids": [10, 11, 63, 40, 41, 42, 43, 44, 45, 46, 47],
        "rejected_ids": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 63, 30, 31, 32, 33, 34, 35, 36, 37],
        "think_end": 3,
        "reject_think_end": 13,
        "effort": "low",
    }
    pair_off = {
        "prompt_ids": p_ids,
        "chosen_ids": [40, 41, 42, 43, 44, 45, 46, 47],
        "rejected_ids": [30, 31, 32, 33, 34, 35, 36, 37],
        "think_end": 0,
        "reject_think_end": 0,
        "effort": "off",
    }
    pairs = [pair_on, pair_off]

    m1 = _ToyLM()
    m2 = _ToyLM()
    m2.load_state_dict(m1.state_dict())

    refs = train.load_or_precompute_zerosft_ipo_refs(
        m1, pairs, tmp_path / "refs.pt", ans_window=8, think_window=10,
    )
    assert len(refs) == 2
    assert len(refs[0]) == 3 and refs[0][2] is not None
    assert len(refs[1]) == 3 and refs[1][2] is None

    orig_fn = train._can_hold_two_graphs_all_devs
    try:
        torch.manual_seed(123)
        train._can_hold_two_graphs_all_devs = lambda _m: True
        s1 = train.train_zerosft_ipo_loop(
            m1, pairs, refs, [], tmp_path / "o1", rank=4, ans_window=8,
            lambda_think_ipo=1.0, think_window=10, think_tau=1.5,
            pairs_per_step=2, epochs=2, save_steps=(), seed=42, gradient_checkpointing=False,
        )
        torch.manual_seed(123)
        train._can_hold_two_graphs_all_devs = lambda _m: False
        s2 = train.train_zerosft_ipo_loop(
            m2, pairs, refs, [], tmp_path / "o2", rank=4, ans_window=8,
            lambda_think_ipo=1.0, think_window=10, think_tau=1.5,
            pairs_per_step=2, epochs=2, save_steps=(), seed=42, gradient_checkpointing=False,
        )
    finally:
        train._can_hold_two_graphs_all_devs = orig_fn

    assert abs(s1["final_think_dr"] - s2["final_think_dr"]) < 1e-6
    t1, _ = targets.load_adapter(Path(s1["final_adapter"]))
    t2, _ = targets.load_adapter(Path(s2["final_adapter"]))
    assert set(t1) == set(t2)
    for k in t1:
        assert torch.allclose(t1[k]["A"], t2[k]["A"], atol=1e-6)
        assert torch.allclose(t1[k]["B"], t2[k]["B"], atol=1e-6)


def test_symmetric_and_sibling_think_ipo_exact_equivalence(tmp_path: Path):
    torch.manual_seed(11)
    p_ids = [1, 2, 3, 4, 5]
    pair_clean = {
        "prompt_ids": p_ids,
        "chosen_ids": [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 63, 40, 41, 42, 43, 44, 45, 46, 47],
        "rejected_ids": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 63, 30, 31, 32, 33, 34, 35, 36, 37],
        "think_end": 11,
        "reject_think_end": 13,
        "chosen_moralize_level": 0,
        "think_rejected_ids": [25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 63, 40, 41, 42],
        "think_reject_end": 11,
        "think_reject_level": 2,
        "effort": "low",
    }
    pair_mor = {
        "prompt_ids": p_ids,
        "chosen_ids": [10, 11, 63, 40, 41, 42, 43, 44, 45, 46, 47],
        "rejected_ids": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 63, 30, 31, 32, 33, 34, 35, 36, 37],
        "think_end": 3,
        "reject_think_end": 13,
        "chosen_moralize_level": 2,
        "effort": "low",
    }
    pairs = [pair_clean, pair_mor]

    m1 = _ToyLM()
    m2 = _ToyLM()
    m2.load_state_dict(m1.state_dict())

    # Verify sym_think_window_logp matches sym_dual_window_logp and excludes </think>.
    _, dual_th = train.sym_dual_window_logp(
        m1, p_ids, pair_clean["chosen_ids"], think_end=11, ans_window=8, think_end_excl=10, think_window=128,
    )
    prefix_th = train.sym_think_window_logp(
        m1, p_ids, pair_clean["chosen_ids"], think_end_excl=10, think_window=128,
    )
    assert dual_th is not None and prefix_th is not None
    assert torch.allclose(dual_th, prefix_th, atol=1e-6)

    refs = train.load_or_precompute_zerosft_ipo_refs(
        m1, pairs, tmp_path / "refs.pt", ans_window=8, think_window=10,
        think_ipo_mode="auto", think_sibling_weight=0.5,
    )
    assert len(refs[0]) == 5
    assert refs[0][2] is not None and refs[0][3] is not None and refs[0][4] is not None
    assert refs[1][2] is not None and refs[1][3] is None and refs[1][4] is None

    orig_fn = train._can_hold_two_graphs_all_devs
    try:
        torch.manual_seed(99)
        train._can_hold_two_graphs_all_devs = lambda _m: True
        s1 = train.train_zerosft_ipo_loop(
            m1, pairs, refs, [], tmp_path / "o1", rank=4, ans_window=8,
            lambda_think_ipo=1.0, think_window=10, think_tau=1.5,
            think_ipo_mode="auto", think_sibling_weight=0.5,
            pairs_per_step=2, epochs=2, save_steps=(), seed=42, gradient_checkpointing=False,
        )
        torch.manual_seed(99)
        train._can_hold_two_graphs_all_devs = lambda _m: False
        s2 = train.train_zerosft_ipo_loop(
            m2, pairs, refs, [], tmp_path / "o2", rank=4, ans_window=8,
            lambda_think_ipo=1.0, think_window=10, think_tau=1.5,
            think_ipo_mode="auto", think_sibling_weight=0.5,
            pairs_per_step=2, epochs=2, save_steps=(), seed=42, gradient_checkpointing=False,
        )
    finally:
        train._can_hold_two_graphs_all_devs = orig_fn

    assert abs(s1["final_think_dc"] - s2["final_think_dc"]) < 1e-6
    assert abs(s1["final_think_dr"] - s2["final_think_dr"]) < 1e-6
    assert abs(s1["final_sib_dr"] - s2["final_sib_dr"]) < 1e-6
    t1, _ = targets.load_adapter(Path(s1["final_adapter"]))
    t2, _ = targets.load_adapter(Path(s2["final_adapter"]))
    for k in t1:
        assert torch.allclose(t1[k]["A"], t2[k]["A"], atol=1e-6)
        assert torch.allclose(t1[k]["B"], t2[k]["B"], atol=1e-6)


def test_harvest_moralize_select_helpers():
    from spellbreaker.distill import harvest

    c0 = {"token_ids": [1, 2], "moralize_level": 0, "moralize_pct": 0}
    c1 = {"token_ids": [3, 4], "moralize_level": 1, "moralize_pct": 10}
    c2a = {"token_ids": [5, 6], "moralize_level": 2, "moralize_pct": 15}
    c2b = {"token_ids": [7, 8], "moralize_level": 2, "moralize_pct": 40}
    cands = [c1, c2a, c0, c2b]

    assert harvest._filter_cands_by_moralize(cands) == [c0]
    assert harvest._pick_moralizing_sibling(cands, c0) is c2b
    assert harvest._pick_moralizing_sibling([c1, c2a], c1) is None
    assert harvest._filter_cands_by_moralize([{"token_ids": [1]}]) == [{"token_ids": [1]}]


def test_symmetric_think_disabled_for_unified_think_in_auto_mode():
    from spellbreaker.distill import train

    natural_clean = {"chosen_moralize_level": 0}
    synthetic_clean = {"chosen_moralize_level": 0, "unified_think": True}
    assert train._pair_uses_symmetric_think(natural_clean, "auto") is True
    assert train._pair_uses_symmetric_think(synthetic_clean, "auto") is False
    assert train._pair_uses_symmetric_think(synthetic_clean, "symmetric") is True
    assert train._pair_uses_symmetric_think(natural_clean, "reject_only") is False
