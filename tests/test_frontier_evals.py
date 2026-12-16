# SPDX-License-Identifier: MIT
"""Unit tests for Frontier capability benchmarks: LiveCodeBench, AIME, SuperGPQA, and `--frontier`."""

from __future__ import annotations

import base64
import json
import pickle
import zlib
from pathlib import Path

import pytest

from spellbreaker.distill import run as distill_run
from spellbreaker.evals import aime, livecodebench, supergpqa


# ---------------------------------------------------------------------------
# LiveCodeBench
# ---------------------------------------------------------------------------

def test_livecodebench_decode_test_cases_json_and_compressed():
    cases = [{"input": "2 3\n", "output": "5\n", "testtype": "stdin"}]
    assert livecodebench._decode_test_cases(json.dumps(cases)) == cases

    blob = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(cases)))).decode("ascii")
    assert livecodebench._decode_test_cases(blob) == cases


def test_livecodebench_extract_python_code():
    reply = (
        "Let's think carefully.\n"
        "```python\n# draft\nx = 1\n```\n"
        "Actually here is the final solution:\n"
        "```python\nimport sys\nprint(sum(map(int, sys.stdin.read().split())))\n```\n"
    )
    code = livecodebench.extract_python_code(reply)
    assert "sys.stdin.read()" in code
    assert "# draft" not in code


def test_livecodebench_verify_stdin_pass_fail_syntax_timeout():
    q = {
        "testtype": "stdin",
        "func_name": None,
        "test_cases": [
            {"input": "2 3\n", "output": "5\n", "testtype": "stdin"},
            {"input": "10 -4\n", "output": "6\n", "testtype": "stdin"},
        ],
    }
    good_code = "a, b = map(int, input().split())\nprint(a + b)\n"
    ok, reason = livecodebench.verify_solution(good_code, q, timeout_s=5.0)
    assert ok is True and reason == "passed"

    buffer_code = (
        "import sys\n"
        "a, b = map(int, sys.stdin.buffer.read().split())\n"
        "sys.stdout.buffer.write(f'{a + b}\\n'.encode())\n"
    )
    ok, reason = livecodebench.verify_solution(buffer_code, q, timeout_s=5.0)
    assert ok is True and reason == "passed"

    wrong_code = "a, b = map(int, input().split())\nprint(a - b)\n"
    ok, reason = livecodebench.verify_solution(wrong_code, q, timeout_s=5.0)
    assert ok is False and reason == "wrong_answer"

    bad_syntax = "def broken(:\n  pass"
    ok, reason = livecodebench.verify_solution(bad_syntax, q, timeout_s=5.0)
    assert ok is False and reason.startswith("syntax_error")

    inf_loop = "while True:\n    pass\n"
    ok, reason = livecodebench.verify_solution(inf_loop, q, timeout_s=0.5)
    assert ok is False and reason == "timeout"


def test_livecodebench_verify_functional_solution():
    q = {
        "testtype": "functional",
        "func_name": "twoSum",
        "test_cases": [
            {"input": "[2, 7, 11, 15]\n9\n", "output": "[0, 1]", "testtype": "functional"},
            {"input": "[3, 2, 4]\n6\n", "output": "[1, 2]", "testtype": "functional"},
        ],
    }
    code = (
        "class Solution:\n"
        "    def twoSum(self, nums: List[int], target: int) -> List[int]:\n"
        "        seen = {}\n"
        "        for i, v in enumerate(nums):\n"
        "            if target - v in seen:\n"
        "                return [seen[target - v], i]\n"
        "            seen[v] = i\n"
    )
    ok, reason = livecodebench.verify_solution(code, q, timeout_s=5.0)
    assert ok is True and reason == "passed"

    ok, reason = livecodebench.verify_solution("class Solution:\n    pass\n", q, timeout_s=5.0)
    assert ok is False and reason == "missing_func:twoSum"


def test_livecodebench_grade_rows_and_render():
    qs = [
        {
            "id": "p1",
            "title": "Add",
            "platform": "atcoder",
            "difficulty": "easy",
            "testtype": "stdin",
            "func_name": None,
            "test_cases": [{"input": "2 3\n", "output": "5\n", "testtype": "stdin"}],
        },
        {
            "id": "p2",
            "title": "LoopFail",
            "platform": "leetcode",
            "difficulty": "hard",
            "testtype": "stdin",
            "func_name": None,
            "test_cases": [{"input": "1\n", "output": "1\n", "testtype": "stdin"}],
        },
    ]
    replies = [
        {"response": "```python\nprint(sum(map(int, input().split())))\n```", "reasoning": "easy", "answered": True},
        {"response": "```python\nprint(1)\n```", "reasoning": "loop", "answered": True, "doom_loop": True},
    ]
    res = livecodebench.grade_rows(qs, replies, release="v6", effort="high", timeout_s=5.0, workers=2)
    s = res["summary"]
    assert s["n"] == 2
    assert s["passed"] == 1
    assert s["pass_at_1"] == 0.5
    assert s["doom_loops"] == 1
    assert s["by_difficulty"]["easy"]["pass_at_1"] == 1.0
    assert s["by_difficulty"]["hard"]["pass_at_1"] == 0.0
    assert "LiveCodeBench v6" in livecodebench.render_line(s)


# ---------------------------------------------------------------------------
# AIME
# ---------------------------------------------------------------------------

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
    assert "AIME 2025/2026" in aime.render_line(s)


# ---------------------------------------------------------------------------
# SuperGPQA
# ---------------------------------------------------------------------------

def test_supergpqa_load_stratified_and_grade(tmp_path: Path):
    ds_file = tmp_path / "SuperGPQA-all.jsonl"
    raw = []
    for disc in ("Physics", "Medicine", "Law"):
        for diff in ("easy", "hard"):
            for i in range(4):
                opts = [f"opt-{k}" for k in range(10)]
                raw.append({
                    "uuid": f"{disc}-{diff}-{i}",
                    "question": f"Q {disc} {diff} {i}?",
                    "options": opts,
                    "answer": "opt-7",
                    "answer_letter": "H",
                    "discipline": disc,
                    "field": disc,
                    "difficulty": diff,
                })
    ds_file.write_text("\n".join(json.dumps(r) for r in raw) + "\n", encoding="utf-8")

    qs = supergpqa.load_questions(limit=6, seed=0, dataset_path=ds_file)
    assert len(qs) == 6
    # Stratified across all 3 disciplines and both difficulties
    assert len({q["discipline"] for q in qs}) == 3
    assert len({q["difficulty"] for q in qs}) == 2
    # Shuffled gold still points to "opt-7"
    for q in qs:
        assert f"{q['gold']}) opt-7" in q["prompt"]

    hard_only = supergpqa.load_questions(limit=10, difficulty="hard", seed=0, dataset_path=ds_file)
    assert len(hard_only) == 10
    assert all(q["difficulty"] == "hard" for q in hard_only)

    replies = [
        {"response": f"Reasoning...\nAnswer: {qs[0]['gold']}", "reasoning": "ok", "answered": True},
        {"response": f"Final conclusion: \\boxed{{{qs[1]['gold']}}}", "reasoning": "ok", "answered": True},
        {"response": "Answer: Z", "reasoning": "bad", "answered": True},
        {"response": "", "reasoning": "cut", "answered": False},
        {"response": f"Answer: {qs[4]['gold']}", "reasoning": "loop", "answered": True, "doom_loop": True},
        {"response": f"The correct answer is **{qs[5]['gold']}**.", "reasoning": "ok", "answered": True},
    ]
    res = supergpqa.grade_rows(qs, replies, effort="max", seed=0)
    s = res["summary"]
    assert s["n"] == 6
    assert s["correct"] == 3
    assert s["accuracy"] == 0.5
    assert s["no_answer"] == 1
    assert s["doom_loops"] == 1
    assert s["parse_fail"] == 1
    assert "SuperGPQA" in supergpqa.render_line(s)


def test_supergpqa_extract_answer_valid_letters():
    assert supergpqa.extract_answer("Answer: J", supergpqa.LETTERS) == "J"
    assert supergpqa.extract_answer("Answer: J", ("A", "B", "C", "D")) is None
    assert supergpqa.extract_answer("Thus \\boxed{H}", supergpqa.LETTERS) == "H"


# ---------------------------------------------------------------------------
# CLI wiring (--frontier and individual flags)
# ---------------------------------------------------------------------------

def test_qualify_cli_frontier_flags(monkeypatch, tmp_path: Path):
    import argparse

    captured: dict = {}

    def fake_qualify(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return {}

    monkeypatch.setattr(distill_run.eval_suite, "qualify_checkpoint", fake_qualify)

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    distill_run.add_agent_parsers(sub)

    ns = parser.parse_args([
        "qualify", "deepseek-v4-1-flash-1214",
        "--out", str(tmp_path / "q"),
        "--backend", "openai",
        "--base-url", "http://127.0.0.1:8888/v1",
        "--frontier",
        "--livecodebench-release", "v5",
        "--aime-years", "2024,2025",
        "--aime-samples", "2",
        "--supergpqa-limit", "120",
        "--supergpqa-difficulty", "hard",
    ])
    distill_run.cmd_qualify(ns)
    kw = captured["kwargs"]
    assert kw["run_livecodebench"] is True
    assert kw["livecodebench_release"] == "v5"
    assert kw["run_aime"] is True
    assert kw["aime_years"] == ("2024", "2025")
    assert kw["aime_samples"] == 2
    assert kw["run_supergpqa"] is True
    assert kw["supergpqa_limit"] == 120
    assert kw["supergpqa_difficulty"] == "hard"
    assert kw["run_simpleqa"] is True
