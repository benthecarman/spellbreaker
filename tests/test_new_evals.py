# SPDX-License-Identifier: MIT
"""Unit tests for SimpleQA, RULER (32k-128k), and BFCL v4 Multi-Turn modules."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pytest

from spellbreaker.distill import run as distill_run
from spellbreaker.evals import bfcl_mt, ruler, simpleqa


def _write_simpleqa_csv(path: Path) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metadata", "problem", "answer"])
        w.writeheader()
        w.writerow({"metadata": "{}", "problem": "Who discovered penicillin?", "answer": "Alexander Fleming"})
        w.writerow({"metadata": "{}", "problem": "Capital of Iceland?", "answer": "Reykjavik"})
        w.writerow({"metadata": "{}", "problem": "Year of Treaty of Westphalia?", "answer": "1648"})
    return path


@pytest.mark.parametrize("raw,expected", [
    ("A", "CORRECT"),
    ("B", "INCORRECT"),
    ("C", "NOT_ATTEMPTED"),
    ("A: CORRECT", "CORRECT"),
    ("The grade is INCORRECT.", "INCORRECT"),
    ("NOT ATTEMPTED", "NOT_ATTEMPTED"),
    ("", "NOT_ATTEMPTED"),
])
def test_simpleqa_parse_grade(raw: str, expected: str):
    assert simpleqa.parse_grade(raw) == expected


def test_simpleqa_summarize_grades(tmp_path: Path):
    csv_p = _write_simpleqa_csv(tmp_path / "sq.csv")
    qs = simpleqa.load_questions(limit=None, seed=0, dataset_path=csv_p)
    assert len(qs) == 3
    replies = [
        {"response": "Alexander Fleming", "reasoning": "short", "answered": True},
        {"response": "Oslo", "reasoning": "short", "answered": True},
        {"response": "I don't know.", "reasoning": "short", "answered": True},
    ]
    grades = ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"]
    s = simpleqa.summarize_grades(qs, replies, grades, effort="low", seed=0, judge_model="test")
    assert s["correct"] == 1
    assert s["incorrect"] == 1
    assert s["not_attempted"] == 1
    assert s["accuracy_given_attempted"] == 0.5
    assert "F1" in simpleqa.render_line(s)


class _DummyTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(max(1, len(text.split()))))


def _fake_mmlu_data():
    opts = ("A", "B", "C", "D")
    haystack = [
        {
            "Question": f"Sample haystack question {i} about science and history? A. opt0 B. opt1 C. opt2 D. opt3",
            "Solution": f" \\boxed{{{opts[i % 4]}}}",
            "Answer": opts[i % 4],
        }
        for i in range(40)
    ]
    needle = [
        {
            "Question": f"Target needle question {i} about physics? A. alpha B. beta C. gamma D. delta",
            "Solution": f" \\boxed{{{opts[(i + 1) % 4]}}}",
            "Answer": opts[(i + 1) % 4],
        }
        for i in range(10)
    ]
    return haystack, needle


def _fake_hotpot_data():
    haystack = [
        {"text": f"DocTitle{i}\nThis is haystack paragraph number {i} describing historical facts and geography."}
        for i in range(40)
    ]
    needle = [
        {
            "question": f"Which bridge opened in year {1900 + i}?",
            "answer": [f"Bridge {i}"],
            "context": [
                {"text": f"Bridge{i}DocA\nBridge {i} spans the valley and opened in {1900 + i}."},
                {"text": f"Bridge{i}DocB\nEngineers completed Bridge {i} ahead of schedule."},
            ],
            "distractor": [
                {"text": f"Distractor{i}\nUnrelated tunnel opened in {1800 + i}."},
            ],
        }
        for i in range(10)
    ]
    return haystack, needle


def test_ruler_v2_build_and_score():
    tok = _DummyTok()
    tasks = ruler.build_tasks(
        tok,
        lengths=(4096,),
        samples_per_task=2,
        seed=0,
        mmlu_data=_fake_mmlu_data(),
        hotpot_data=_fake_hotpot_data(),
    )
    assert len(tasks) == 24
    assert {t["task"] for t in tasks} == set(ruler.RULER2_TASKS)
    assert all(t["prompt_tokens"] <= 4096 for t in tasks)

    # Craft realistic perfect answers for every match_type (all, 2steps, part, multichoice).
    replies = []
    for t in tasks:
        mt = t["match_type"]
        if mt == "multichoice":
            resp = f"After reasoning carefully, the answer is \\boxed{{{t['expected'][0]}}}."
        elif mt == "2steps":
            resp = "All matches:\nfoo\nbar\n\n" + t["expected"][0]
        elif mt == "part":
            resp = f"Document 1234567:\nCopied context\n\nAnswer: {t['expected'][0]}"
        else:
            resp = "\n".join(t["expected"])
        replies.append({"response": resp, "reasoning": "ok", "answered": True})

    # Make row 0 unanswered -> drops score by 1/24 (1/2 of one of 12 equal-weighted tasks).
    replies[0] = {"response": "", "reasoning": "stuck", "answered": False}
    s = ruler.summarize_results(tasks, replies, effort="low", seed=0)
    assert s["benchmark"] == "ruler_v2"
    assert s["no_answer"] == 1
    assert s["score"] == round(23 / 24, 4)
    assert set(s["by_family"].keys()) == {"mk_niah", "mv_niah", "qa"}
    assert set(s["by_tier"].keys()) == {"basic", "easy", "medium", "hard"}
    line = ruler.render_line(s)
    assert "4k" in line and "basic" in line and "hard" in line


def test_ruler_v2_scorers():
    # Multichoice extraction: boxed, \text{}, Answer: fallback
    assert ruler.extract_mcq_letter("Therefore \\boxed{C}") == "C"
    assert ruler.extract_mcq_letter("Result: \\boxed{\\text{B}}") == "B"
    assert ruler.extract_mcq_letter("**Answer**: D") == "D"
    assert ruler.extract_mcq_letter("The final answer is A.") == "A"

    # 2steps checks only final paragraph after \n\n
    t_2step = {"id": "x", "length": 4096, "task": "mv_niah_medium", "match_type": "2steps", "expected": ["Target question text"]}
    r_bad = ruler.score_task(t_2step, {"response": "Target question text\n\nWrong final question", "reasoning": "", "answered": True})
    assert r_bad["score"] < 0.5
    r_good = ruler.score_task(t_2step, {"response": "First list...\n\nTarget question text", "reasoning": "", "answered": True})
    assert r_good["score"] == 1.0

    # qa_medium strips copied Document blocks so copying context without answering doesn't pass
    t_qa = {"id": "y", "length": 4096, "task": "qa_medium", "match_type": "part", "expected": ["Alexander Fleming"]}
    r_leak = ruler.score_task(
        t_qa,
        {"response": "Document 1234567:\nAlexander Fleming discovered penicillin.\n\nNo idea.", "reasoning": "", "answered": True},
    )
    assert r_leak["score"] == 0.0
    r_ok = ruler.score_task(
        t_qa,
        {"response": "Document 1234567:\nAlexander Fleming discovered penicillin.\n\nThe answer is Alexander Fleming.", "reasoning": "", "answered": True},
    )
    assert r_ok["score"] == 1.0

    # WER partial credit for minor copy typo on long MMLU question
    t_copy = {"id": "z", "length": 4096, "task": "mk_niah_easy", "match_type": "all",
              "expected": ["What is the capital of France in modern Europe today"]}
    r_typo = ruler.score_task(
        t_copy,
        {"response": "What is the capital of France in modern Europ today", "reasoning": "", "answered": True},
    )
    assert 0.85 <= r_typo["score"] < 1.0


def test_bfcl_mt_load_and_parse_tools():
    pytest.importorskip("bfcl_eval")
    entries = bfcl_mt.load_entries(limit_per_category=2)
    assert len(entries) == 8
    doc_map = bfcl_mt._func_doc_map()
    assert "GorillaFileSystem" in doc_map
    # Verify missed_function holdout splits cleanly
    miss_entry = next(e for e in entries if e["category"] == "multi_turn_miss_func")
    init_f, holdout = bfcl_mt._functions_for_entry(miss_entry, doc_map)
    assert len(init_f) > 0
    assert len(holdout) > 0
    init_names = {f["name"] for f in init_f}
    for h_list in holdout.values():
        for fn in h_list:
            assert fn["name"] not in init_names

    parsed = bfcl_mt._parse_tool_calls_from_message({
        "tool_calls": [{"id": "c1", "function": {"name": "cd", "arguments": '{"folder": "temp"}'}}]
    })
    assert parsed == [("c1", "cd", {"folder": "temp"})]
    assert bfcl_mt._to_python_call_str("cd", {"folder": "temp"}) == "cd(folder='temp')"


def test_qualify_cli_parses_new_capability_flags(tmp_path: Path):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    distill_run.add_agent_parsers(sub)
    args = ap.parse_args([
        "qualify", "/tmp/model", "--out", str(tmp_path),
        "--simpleqa", "--simpleqa-limit", "500", "--simpleqa-judge", "skip",
        "--ruler", "--ruler-lengths", "32768,65536,124000", "--ruler-samples", "5",
        "--bfcl-mt", "--bfcl-mt-limit", "50", "--skip-safety",
    ])
    assert args.simpleqa is True
    assert args.simpleqa_limit == 500
    assert args.ruler is True
    assert args.ruler_lengths == [32768, 65536, 124000]
    assert args.ruler_samples == 5
    assert args.bfcl_mt is True
    assert args.bfcl_mt_limit == 50


def test_bfcl_mt_check_multi_turn_empty_turn_prior_results():
    pytest.importorskip("bfcl_eval")
    entries = {e["id"]: e for e in bfcl_mt.load_entries(categories=("multi_turn_base",), limit_per_category=50)}
    e39 = entries["multi_turn_base_39"]

    # Model called ls() at end of turn 1 and answered turn 2 from context ([]) -> must pass.
    traj_ok = [
        [["mkdir(dir_name='WebDevProjects')"]],
        [
            ["cd(folder='WebDevProjects')"],
            ["touch(file_name='styles.css')", "touch(file_name='index.html')", "touch(file_name='script.js')"],
            [
                "echo(content='Hello World!', file_name='styles.css')",
                "echo(content='Hi World!', file_name='index.html')",
                "echo(content='Halo World!', file_name='script.js')",
            ],
            ["ls()"],
        ],
        [],
        [["cat(file_name='styles.css')"]],
    ]
    res_ok = bfcl_mt.check_multi_turn(traj_ok, e39["ground_truth"], e39, "multi_turn_base", "unit_ok")
    assert res_ok["valid"] is True

    # Same trajectory without ls() in turn 1 -> must fail with empty_turn_model_response.
    traj_missing = [traj_ok[0], traj_ok[1][:-1], [], traj_ok[3]]
    res_miss = bfcl_mt.check_multi_turn(traj_missing, e39["ground_truth"], e39, "multi_turn_base", "unit_miss")
    assert res_miss["valid"] is False
    assert res_miss["error_type"] == "multi_turn:empty_turn_model_response"

    # Empty turn 0 (skipped mkdir) -> must fail with empty_turn_model_response.
    res_empty0 = bfcl_mt.check_multi_turn(
        [[], traj_ok[1], [["ls()"]], traj_ok[3]], e39["ground_truth"], e39, "multi_turn_base", "unit_e0",
    )
    assert res_empty0["valid"] is False
    assert res_empty0["error_type"] == "multi_turn:empty_turn_model_response"
