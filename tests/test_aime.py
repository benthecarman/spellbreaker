# SPDX-License-Identifier: MIT
"""Unit tests for AIME evaluation (`spellbreaker.evals.aime`)."""

from __future__ import annotations

import pytest

from spellbreaker.evals import aime


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Therefore the answer is \\boxed{042}.", 42),
        ("Step 1... \\boxed{7}", 7),
        ("The final answer is **999**.", 999),
        ("Answer: 000", 0),
        ("After simplifying we get 128.", 128),
        ("No numbers here at all.", None),
        ("The value is 12345.", None),
    ],
)
def test_aime_extract_answer(text, expected):
    assert aime.extract_answer(text) == expected


def test_aime_expand_and_grade_rows():
    qs = [
        {"id": "aime2025-1", "year": "2025", "gold": 42, "prompt": "p1"},
        {"id": "aime2026-1", "year": "2026", "gold": 7, "prompt": "p2"},
    ]
    texts, seeds = aime.expand_prompts_and_seeds(qs, samples=4, seed=0)
    assert len(texts) == 8
    assert len(set(seeds)) == 8
    assert texts[:4] == ["p1"] * 4
    assert texts[4:] == ["p2"] * 4

    # Problem 1: 3/4 correct (42, 42, 42, 99) -> maj=42 (hit), pass=hit
    # Problem 2: 1/4 correct (7, 11, 11, doom_loop) -> maj=11 (miss), pass=hit
    replies = [
        {"response": "\\boxed{042}", "reasoning": "r", "answered": True},
        {"response": "\\boxed{42}", "reasoning": "r", "answered": True},
        {"response": "Answer: 42", "reasoning": "r", "answered": True},
        {"response": "\\boxed{99}", "reasoning": "r", "answered": True},
        {"response": "\\boxed{7}", "reasoning": "r", "answered": True},
        {"response": "\\boxed{11}", "reasoning": "r", "answered": True},
        {"response": "\\boxed{11}", "reasoning": "r", "answered": True},
        {"response": "\\boxed{7}", "reasoning": "r", "answered": True, "doom_loop": True},
    ]
    res = aime.grade_rows(qs, replies, samples=4, effort="max", seed=0)
    s = res["summary"]
    assert s["n_problems"] == 2
    assert s["n_rollouts"] == 8
    assert s["avg_at_k"] == 0.5
    assert s["maj_at_k"] == 0.5
    assert s["pass_at_k"] == 1.0
    assert s["doom_loops"] == 1
    assert s["by_year"]["2025"]["maj_at_k"] == 1.0
    assert s["by_year"]["2026"]["maj_at_k"] == 0.0
