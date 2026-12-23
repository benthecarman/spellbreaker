# SPDX-License-Identifier: MIT
"""Unit tests for GPQA Diamond loading, extraction, grading, and qualify CLI wiring."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from spellbreaker.distill import run as distill_run
from spellbreaker.evals import gpqa


def _write_mock_csv(path: Path) -> Path:
    fieldnames = [
        "Question", "Correct Answer",
        "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3",
        "High-level domain", "Subdomain",
    ]
    rows = [
        {
            "Question": "What is the energy uncertainty?",
            "Correct Answer": "10^-4 eV",
            "Incorrect Answer 1": "10^-8 eV",
            "Incorrect Answer 2": "10^-9 eV",
            "Incorrect Answer 3": "10^-11 eV",
            "High-level domain": "Physics",
            "Subdomain": "Quantum Mechanics",
        },
        {
            "Question": "Which reagent yields the trans alkene?",
            "Correct Answer": "Na / NH3(l)",
            "Incorrect Answer 1": "H2 / Lindlar",
            "Incorrect Answer 2": "OsO4",
            "Incorrect Answer 3": "O3 / DMS",
            "High-level domain": "Chemistry",
            "Subdomain": "Organic Chemistry",
        },
        {
            "Question": "Which organelle performs oxidative phosphorylation?",
            "Correct Answer": "Mitochondrion",
            "Incorrect Answer 1": "Golgi apparatus",
            "Incorrect Answer 2": "Lysosome",
            "Incorrect Answer 3": "Peroxisome",
            "High-level domain": "Biology",
            "Subdomain": "Cell Biology",
        },
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return path


def test_load_questions_deterministic_shuffle(tmp_path: Path):
    csv_path = _write_mock_csv(tmp_path / "gpqa_diamond.csv")
    q1 = gpqa.load_questions(seed=0, dataset_path=csv_path)
    q2 = gpqa.load_questions(seed=0, dataset_path=csv_path)
    assert len(q1) == 3
    assert [q["gold"] for q in q1] == [q["gold"] for q in q2]
    assert [q["choices"] for q in q1] == [q["choices"] for q in q2]
    for q in q1:
        assert q["gold"] in gpqa.LETTERS
        assert set(q["choices"].keys()) == set(gpqa.LETTERS)
        assert f"{q['gold']}) {q['choices'][q['gold']]}" in q["prompt"]


@pytest.mark.parametrize("text,expected", [
    ("After computing both terms, we eliminate A and D.\nAnswer: B", "B"),
    ("Answer: **C**", "C"),
    ("Answer: (D).", "D"),
    ("Answer: $A", "A"),
    ("Answer: \\boxed{B}", "B"),
    ("Therefore, the final value is \\boxed{\\text{C}}.", "C"),
    ("Wait, A is wrong. The correct answer is (D).", "D"),
    ("Option A is smaller, so choose B.\n\n**B**", "B"),
    ("", None),
    ("   \n\t ", None),
    ("I cannot decide among the options without more details.", None),
])
def test_extract_answer(text: str, expected: str | None):
    assert gpqa.extract_answer(text) == expected


def test_grade_rows_counts_no_answer_and_domains(tmp_path: Path):
    csv_path = _write_mock_csv(tmp_path / "gpqa_diamond.csv")
    qs = gpqa.load_questions(seed=0, dataset_path=csv_path)
    wrong_letter = next(l for l in gpqa.LETTERS if l != qs[1]["gold"])
    replies = [
        {"response": f"<think>derivation</think>Reasoning...\nAnswer: {qs[0]['gold']}", "finish_reason": "stop"},
        {"response": f"Answer: {wrong_letter}", "thinking": "short thought", "finish_reason": "stop"},
        # Unclosed thinking -> empty visible answer -> no_answer failure
        {"response": "<think>still thinking forever...", "finish_reason": "length"},
    ]
    res = gpqa.grade_rows(qs, replies, effort="high", seed=0)
    assert res["n"] == 3
    assert res["correct"] == 1
    assert res["accuracy"] == round(1 / 3, 4)
    assert res["no_answer"] == 1
    assert res["parse_failures"] == 0
    assert res["doom_loops"] == 0
    assert res["by_domain"]["Physics"] == {"accuracy": 1.0, "correct": 1, "n": 1}
    assert res["by_domain"]["Chemistry"] == {"accuracy": 0.0, "correct": 0, "n": 1}
    assert res["by_domain"]["Biology"] == {"accuracy": 0.0, "correct": 0, "n": 1}
    line = gpqa.render_line(res)
    assert "33.3%" in line and "no-ans `1`" in line


def test_qualify_cli_parses_gpqa_and_skip_safety(tmp_path: Path):
    import argparse

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    distill_run.add_agent_parsers(sub)
    args = ap.parse_args([
        "eval", "/tmp/model", "--out", str(tmp_path),
        "--mode", "qualify", "--profile", "standard", "--split", "capability",
        "--backend", "openai", "--base-url", "http://127.0.0.1:30000/v1", "--no-kl",
    ])
    assert args.mode == "qualify"
    assert args.profile == "standard"
    assert args.split == "capability"
    assert args.no_kl is True


def test_run_gpqa_with_pregenerated_rows(tmp_path: Path):
    csv_path = _write_mock_csv(tmp_path / "gpqa_diamond.csv")
    qs = gpqa.load_questions(seed=0, dataset_path=csv_path)
    replies = [
        {"response": f"Answer: {q['gold']}", "thinking": "checked", "finish_reason": "stop"}
        for q in qs
    ]
    summary = gpqa.run_gpqa(
        "dummy-model", tmp_path / "out", "openai",
        pregenerated_rows=replies, preloaded_questions=qs, effort="high", seed=0,
    )
    assert summary["accuracy"] == 1.0
    assert summary["correct"] == 3
    assert (tmp_path / "out" / "gpqa_diamond.json").is_file()
    assert len(json.loads((tmp_path / "out" / "gpqa_diamond_rows.json").read_text())) == 3


def test_gpqa_extracts_latex_dollar_wrapped_letter():
    assert gpqa.extract_answer("Reasoning...\n\nAnswer: $B$") == "B"
    assert gpqa.extract_answer("Therefore, Answer: $D$.") == "D"
    assert gpqa.extract_answer("Answer: **$C$**") == "C"
