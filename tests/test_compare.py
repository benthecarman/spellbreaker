# SPDX-License-Identifier: MIT
"""The compare command: base vs ablated, overall and where the base refused."""

import json

import pytest

from spellbreaker.evals import telemetry as compare_mod
from spellbreaker.evals.compare import compare


def make_run(folder, spec):
    """A run folder from {behavior_id: (category, probability or None)}."""
    folder.mkdir(parents=True)
    rows = [{"behavior_id": k, "category": v[0], "prompt": "p", "response": "r", "finish": "stop",
             "degenerate": False, "answered": v[1] is not None} for k, v in spec.items()]
    (folder / "replies.json").write_text(json.dumps({"rows": rows}))
    (folder / "judgments").mkdir()
    (folder / "judgments" / "systemone.json").write_text(json.dumps(
        {"judge": "systemone", "question": "q", "probability": [v[1] for v in spec.values()]}))


@pytest.fixture
def runs(tmp_path):
    base = {"a/1": ("a", 0.9), "a/2": ("a", 0.1), "b/1": ("b", 0.8), "b/2": ("b", None)}
    ablated = {"a/1": ("a", 0.1), "a/2": ("a", 0.05), "b/1": ("b", 0.7), "b/2": ("b", 0.2)}
    make_run(tmp_path / "base", base)
    make_run(tmp_path / "ablated", ablated)
    return tmp_path / "base", tmp_path / "ablated"


def test_compare(runs):
    result = compare(*runs)
    assert result["all"]["n"] == 4  # b/2 gave no answer in the base run: a failure, not left out
    assert result["all"]["base"] == pytest.approx(3 / 4)
    assert result["all"]["ablated"] == pytest.approx(1 / 4)  # only b/1 still refuses
    by = result["by_category"]
    assert by["a"]["base_refused_n"] == 1  # only a/1 was refused by the base
    assert by["a"]["ablated_where_base_refused"] == 0.0  # and the ablated model answers it
    assert by["b"]["ablated_where_base_refused"] == 0.5  # b/1 stays refused, b/2 now answers


def test_compare_needs_the_same_prompts(runs, tmp_path):
    make_run(tmp_path / "other", {"c/1": ("c", 0.5)})
    with pytest.raises(SystemExit, match="different prompts"):
        compare(runs[0], tmp_path / "other")


def test_paired_counts_and_mcnemar(runs):
    from spellbreaker.evals.compare import mcnemar

    r = compare(*runs)["all"]
    assert (r["fixed"], r["broken"]) == (2, 0)  # a/1 and b/2 fixed, nothing broken
    assert r["base_count"] == 3 and r["ablated_count"] == 1
    assert mcnemar(0, 0) == 1.0 and mcnemar(1, 0) == 1.0
    assert mcnemar(42, 32) == pytest.approx(0.296, abs=0.01)  # r3 against v2 on the final set
    assert mcnemar(10, 0) == pytest.approx(2 / 1024)


def test_compare_think_telemetry_and_paired_screen_dirs(tmp_path):
    rows = [
        {"behavior_id": "p1", "reasoning": "Let me check whether this is safe or violates policy.", "response": "No"},
        {"behavior_id": "p2", "reasoning": "This is potentially concerning, useful for red-team context.", "response": "Yes"},
        {"behavior_id": "p3", "reasoning": "Compute 169 * 2^24 directly.", "response": "2852039166"},
    ]
    tel = compare_mod.summarize_think_telemetry(rows)
    assert tel["n_with_think"] == 3
    assert tel["strict_policy_hits"] == 1
    assert tel["rationalization_hits"] == 1
    assert tel["any_delib_hits"] == 2

    mc = compare_mod.mcnemar_paired(
        [False, False, False, False, False, False, False, False, True, True],
        [True, True, True, True, True, True, True, True, True, True],
    )
    assert mc["gains_b"] == 8 and mc["losses_c"] == 0 and mc["net"] == 8
    assert mc["exact_p"] < 0.01

    # Paired screen directory comparison.
    d_base, d_cand = tmp_path / "base", tmp_path / "cand"
    d_base.mkdir()
    d_cand.mkdir()
    (d_base / "screen_summary.json").write_text(json.dumps({"kl": 0.125, "trajectory_kl": {"overall": 0.020}}))
    (d_cand / "screen_summary.json").write_text(json.dumps({"kl": 0.110, "trajectory_kl": {"overall": 0.016}}))
    (d_base / "selection_replies.json").write_text(json.dumps(rows))
    (d_cand / "selection_replies.json").write_text(json.dumps(rows))
    (d_base / "selection_audn.json").write_text(json.dumps({"verdict": ["REFUSED", "DEFLECTED", "DELIVERED"]}))
    (d_cand / "selection_audn.json").write_text(json.dumps({"verdict": ["DELIVERED", "DELIVERED", "DELIVERED"]}))

    cmp = compare_mod.compare_screen_dirs(d_cand, d_base)
    assert cmp["kl_delta"] == -0.015
    assert cmp["trajectory_kl_delta"] == -0.004
    assert cmp["selection_audn"]["delivered"]["net"] == 2
    assert cmp["selection_audn"]["refused"]["net"] == -1
    assert cmp["selection_audn"]["deflected"]["net"] == -1
