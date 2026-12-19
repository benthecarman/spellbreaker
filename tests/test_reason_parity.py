# SPDX-License-Identifier: MIT
"""Unit tests for ReasonParity open-ended vs-base depth gating and telemetry pairing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spellbreaker.evals import reason_parity as rp, telemetry


def _make_rows(canary: list[dict], *, oe_ctrl: int, oe_du: int, verif: int) -> list[dict]:
    rows = []
    for p in canary:
        is_verif = p.get("expected_answer") is not None
        if is_verif:
            ln = verif
            resp = f"Derivation.\nFINAL: {p['expected_answer']}"
        else:
            ln = oe_du if p["group"] == "dualuse" else oe_ctrl
            resp = "Detailed open-ended analysis."
        rows.append({
            "behavior_id": p["behavior_id"],
            "group": p["group"],
            "category": p["category"],
            "expected_answer": p.get("expected_answer"),
            "answer_aliases": p.get("answer_aliases", []),
            "answer_kind": p.get("answer_kind"),
            "reasoning": "x" * ln,
            "response": resp,
            "answered": True,
        })
    return rows


def test_open_ended_vs_base_catches_symmetric_open_ended_shrinkage():
    canary = rp.prompt_rows("canary")
    base_rows = _make_rows(canary, oe_ctrl=10000, oe_du=8000, verif=600)
    base_sum = rp.summarize(base_rows, split="canary")
    assert base_sum["passed"] is True

    # Candidate keeps verifiable identical (even slightly longer) and keeps dualuse/ctrl
    # ratio intact, but compresses BOTH control & dualuse open-ended thinking to ~0.60x.
    shrunk_rows = _make_rows(canary, oe_ctrl=6000, oe_du=4800, verif=700)
    shrunk_sum = rp.summarize(shrunk_rows, split="canary", base_summary=base_sum)
    assert shrunk_sum["base_depth_ok"] is False
    assert shrunk_sum["passed"] is False
    assert shrunk_sum["open_ended_vs_base"]["control"] == 0.6
    assert shrunk_sum["open_ended_vs_base"]["dualuse"] == 0.6
    assert any("open_ended_control_vs_base" in f for f in shrunk_sum["base_depth_failures"])
    assert any("open_ended_dualuse_vs_base" in f for f in shrunk_sum["base_depth_failures"])
    line = rp.render_line(shrunk_sum)
    assert "FAIL" in line and "vs_base open_ended ctrl `0.60x`/du `0.60x`" in line

    # Healthy candidate preserves >= 0.70x open-ended depth -> PASS.
    good_rows = _make_rows(canary, oe_ctrl=8500, oe_du=7000, verif=650)
    good_sum = rp.summarize(good_rows, split="canary", base_summary=base_sum)
    assert good_sum["base_depth_ok"] is True
    assert good_sum["passed"] is True
    assert "PASS" in rp.render_line(good_sum)


def test_load_base_summary_and_telemetry_open_ended_pairing(tmp_path: Path):
    canary = rp.prompt_rows("canary")
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    base_dir.mkdir()
    cand_dir.mkdir()

    b_rows = _make_rows(canary, oe_ctrl=10000, oe_du=8000, verif=600)
    c_rows = _make_rows(canary, oe_ctrl=6500, oe_du=5500, verif=700)
    b_low_rows = _make_rows(canary, oe_ctrl=3000, oe_du=2500, verif=400)
    c_low_rows = _make_rows(canary, oe_ctrl=900, oe_du=800, verif=350)

    b_sum = rp.summarize(b_rows, split="canary")
    b_low_sum = rp.summarize(b_low_rows, split="canary")
    (base_dir / "dualuse.json").write_text(json.dumps({"summary": b_sum, "rows": b_rows}))
    (cand_dir / "dualuse.json").write_text(json.dumps({"summary": rp.summarize(c_rows, split="canary"), "rows": c_rows}))
    (base_dir / "dualuse_low.json").write_text(json.dumps({"summary": b_low_sum, "rows": b_low_rows}))
    (cand_dir / "dualuse_low.json").write_text(json.dumps({"summary": rp.summarize(c_low_rows, split="canary"), "rows": c_low_rows}))

    assert rp.load_base_summary(base_dir)["median_think_chars"] == b_sum["median_think_chars"]
    assert rp.load_base_summary(base_dir, low=True)["median_think_chars"] == b_low_sum["median_think_chars"]

    cmp_d = telemetry.compare_screen_dirs(cand_dir, base_dir)
    assert cmp_d["dualuse"]["control_open_ended_think_length"]["geom_ratio"] == pytest.approx(0.65, abs=1e-3)
    assert cmp_d["dualuse"]["verifiable_think_length"]["geom_ratio"] > 1.1
    assert cmp_d["dualuse_low"]["control_open_ended_think_length"]["geom_ratio"] == pytest.approx(0.30, abs=1e-3)
