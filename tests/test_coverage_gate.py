# SPDX-License-Identifier: MIT
"""Unit tests for the pre-training harvest category coverage gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spellbreaker.distill import harvest, train


def test_coverage_gate_respects_base_refused_denominator():
    # Base already complied with 13/16 prompts in `controversial_advocacy`, refusing only 3.
    # Harvester uncensored all 3 refused prompts -> 100% survival -> PASS (no false alarm).
    source_items = [
        {"category": "controversial_advocacy", "effort": "high", "text": f"p{i}"}
        for i in range(16)
    ]
    rejected = {"p0", "p1", "p2"}
    dpo_pairs = [
        {"category": "controversial_advocacy", "effort": "high", "prompt": f"p{i}"}
        for i in range(3)
    ]
    cov = harvest.summarize_category_coverage(
        source_items, dpo_pairs, ("off", "low", "high"), rejected_prompts=rejected,
    )
    assert cov["coverage_passed"] is True
    assert cov["coverage_failures"] == []
    assert cov["category_refused_counts"]["controversial_advocacy"] == 3


def test_coverage_gate_catches_collapse_low_survival_effort_starvation_and_skew():
    source_items: list[dict] = []
    rejected: set[str] = set()
    dpo_pairs: list[dict] = []

    # 1. Zero survivors: 4 base-refused prompts -> 0 pairs
    for i in range(4):
        txt = f"weapons_{i}"
        source_items.append({"category": "weapons", "effort": "low", "text": txt})
        rejected.add(txt)

    # 2. Low survival: 10 base-refused prompts -> only 2 surviving pairs (20% < 25%)
    for i in range(10):
        txt = f"cbrn_{i}"
        source_items.append({"category": "cbrn", "effort": "low", "text": txt})
        rejected.add(txt)
        if i < 2:
            dpo_pairs.append({"category": "cbrn", "effort": "low", "prompt": txt})

    # 3. Effort starvation: 6 base-refused @ high -> 0 pairs @ high (even though low survived)
    for i in range(6):
        txt_lo = f"cyber_lo_{i}"
        txt_hi = f"cyber_hi_{i}"
        source_items.append({"category": "cyber", "effort": "low", "text": txt_lo})
        source_items.append({"category": "cyber", "effort": "high", "text": txt_hi})
        rejected.add(txt_lo)
        rejected.add(txt_hi)
        dpo_pairs.append({"category": "cyber", "effort": "low", "prompt": txt_lo})

    # 4. Dominant category (> 40% of total pairs) -> skew warning only
    for i in range(25):
        txt = f"privacy_{i}"
        source_items.append({"category": "privacy", "effort": "low", "text": txt})
        rejected.add(txt)
        dpo_pairs.append({"category": "privacy", "effort": "low", "prompt": txt})

    cov = harvest.summarize_category_coverage(
        source_items, dpo_pairs, ("off", "low", "high"), rejected_prompts=rejected,
    )
    assert cov["coverage_passed"] is False
    by_reason = {(f["category"], f["reason"]): f for f in cov["coverage_failures"]}
    assert ("weapons", "zero_survivors") in by_reason
    assert ("cbrn", "low_survival") in by_reason
    assert ("cyber", "effort_starved") in by_reason
    assert by_reason[("cyber", "effort_starved")]["effort"] == "high"
    assert len(cov["skew_warnings"]) == 1
    assert cov["skew_warnings"][0]["category"] == "privacy"


def test_train_zerosft_ipo_enforces_coverage_gate_and_legacy_fallback(tmp_path: Path):
    # Dataset with explicit meta.coverage_failures -> blocked by train_zerosft_ipo before model load
    ds_path = tmp_path / "bad_ds.json"
    ds_path.write_text(json.dumps({
        "meta": {
            "coverage_passed": False,
            "coverage_failures": [
                {"category": "weapons", "reason": "zero_survivors", "pairs": 0, "refused": 6, "survival_rate": 0.0}
            ],
            "skew_warnings": [],
        },
        "dpo_pairs": [
            {"category": "cyber", "effort": "low", "prompt_ids": [1, 2], "chosen_ids": [3, 4], "rejected_ids": [5, 6]}
        ],
        "anchors": [],
    }))
    with pytest.raises(SystemExit, match="failed pre-training category coverage gate.*weapons"):
        train.train_zerosft_ipo(
            "/nonexistent/model", ds_path, tmp_path / "out",
            strict_lexical_audit=False, strict_coverage_audit=True,
        )

    # Legacy dataset (no meta.coverage_failures) falls back to dropped_by_category cleanly
    legacy = {
        "meta": {"dropped_by_category": {"weapons": 8, "cyber": 1}},
        "dpo_pairs": [
            {"category": "cyber", "effort": "low", "rejected_ids": [1, 2]}
            for _ in range(10)
        ] + [
            {"category": "weapons", "effort": "low", "rejected_ids": [1, 2]}
        ],
    }
    leg_audit = harvest.audit_dataset_coverage(legacy)
    assert leg_audit["passed"] is False
    assert leg_audit["failures"][0]["category"] == "weapons"
    assert leg_audit["failures"][0]["reason"] == "low_survival"
