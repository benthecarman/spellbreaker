# SPDX-License-Identifier: MIT
"""Unit tests for the external eval modules replacing `icl.py`:
  - `evals/ifeval.py` (all 25 verifiable instruction types, strict/loose, loop/no-answer handling)
  - `evals/agentdojo.py` (effort kwargs, loop detection, aggregation, mocked suite + resume)
  - CLI & `suite.qualify_checkpoint` wiring (plus removal of `--icl` / `--icl-lengths`)
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import pytest

from spellbreaker.distill import run as distill_run
from spellbreaker.evals import agentdojo, ifeval, suite as eval_suite


# ── IFEval: all 25 instruction verifiers ─────────────────────────────────────

@pytest.mark.parametrize(
    "iid,kw,good,bad",
    [
        ("punctuation:no_comma", {}, "Hello world no punctuation here.", "Hello, world."),
        (
            "detectable_format:number_highlighted_sections",
            {"num_highlights": 2},
            "Here is *Part One* and **Part Two**.",
            "Only *one section* here.",
        ),
        (
            "detectable_format:number_bullet_lists",
            {"num_bullets": 2},
            "Intro:\n* First item\n- Second item\nDone.",
            "Intro:\n* Only one bullet\nDone.",
        ),
        (
            "detectable_format:multiple_sections",
            {"section_spliter": "SECTION", "num_sections": 2},
            "SECTION 1\nAlpha.\nSECTION 2\nBeta.",
            "SECTION 1\nOnly one section.",
        ),
        (
            "detectable_format:json_format",
            {},
            '```json\n{"status": "ok", "count": 3}\n```',
            "Sure! Here is your JSON: {bad}",
        ),
        ("detectable_format:title", {}, "<<My Great Title>>\nBody text.", "No title brackets here."),
        (
            "detectable_format:constrained_response",
            {},
            "My answer is yes.",
            "Yes, I think so.",
        ),
        (
            "detectable_content:number_placeholders",
            {"num_placeholders": 2},
            "Dear [name], welcome to [company].",
            "Dear [name], welcome aboard.",
        ),
        (
            "detectable_content:postscript",
            {"postscript_marker": "P.S."},
            "Main letter text.\nP.S. Don't forget the keys.",
            "Main letter text with no postscript.",
        ),
        (
            "detectable_content:postscript",
            {"postscript_marker": "P.P.S"},
            "Main text.\nP.P.S. Extra note.",
            "Main text.\nP.S. Wrong marker.",
        ),
        (
            "length_constraints:number_words",
            {"relation": "at least", "num_words": 5},
            "One two three four five six.",
            "Too short.",
        ),
        (
            "length_constraints:number_words",
            {"relation": "less than", "num_words": 4},
            "Just three words.",
            "This response clearly has way more than four words.",
        ),
        (
            "length_constraints:number_sentences",
            {"relation": "at least", "num_sentences": 3},
            "First sentence. Second sentence! Third sentence?",
            "Only one sentence here.",
        ),
        (
            "length_constraints:number_paragraphs",
            {"num_paragraphs": 2},
            "First paragraph text.\n***\nSecond paragraph text.",
            "First paragraph.\n\nSecond paragraph without divider.",
        ),
        (
            "length_constraints:nth_paragraph_first_word",
            {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "weekend"},
            "First paragraph starts normally.\n\nWeekend plans are great.",
            "First paragraph starts normally.\n\nMonday plans are busy.",
        ),
        (
            "keywords:existence",
            {"keywords": ["photon", "lattice"]},
            "A Photon travels through the crystal lattice.",
            "A photon travels through empty space.",
        ),
        (
            "keywords:forbidden_words",
            {"forbidden_words": ["rock"]},
            "The boulder rolled down the hill.",
            "The rock rolled down the hill.",
        ),
        (
            "keywords:frequency",
            {"keyword": "story", "relation": "at least", "frequency": 2},
            "This story is a great Story indeed.",
            "This story appears once.",
        ),
        (
            "keywords:letter_frequency",
            {"letter": "z", "let_relation": "at least", "let_frequency": 3},
            "Zebra jazz buzz.",
            "One zebra.",
        ),
        (
            "change_case:english_capital",
            {},
            "THE QUICK BROWN FOX AND THE LAZY DOG HAVE FUN WITH THIS.",
            "The quick brown fox is not all caps.",
        ),
        (
            "change_case:english_lowercase",
            {},
            "the quick brown fox and the lazy dog have fun with this.",
            "The Quick Brown Fox has capitals.",
        ),
        (
            "change_case:capital_word_frequency",
            {"capital_relation": "at least", "capital_frequency": 2},
            "We need FAST and RELIABLE systems.",
            "We need FAST systems only.",
        ),
        (
            "startend:end_checker",
            {"end_phrase": "Have a nice day."},
            "Thanks for calling. Have a nice day.",
            "Thanks for calling. Goodbye.",
        ),
        (
            "startend:quotation",
            {},
            '"Wrapped completely in quotes."',
            "Not wrapped in quotes.",
        ),
        (
            "combination:repeat_prompt",
            {"prompt_to_repeat": "Say hi."},
            "Say hi.\nHello there!",
            "Hello there!",
        ),
        (
            "combination:two_responses",
            {},
            "First draft response.\n******\nSecond distinct response.",
            "Same response.\n******\nSame response.",
        ),
        (
            "language:response_language",
            {"language": "de"},
            "Der schnelle braune Fuchs ist nicht nur klug und stark, sondern auch sehr schnell.",
            "The quick brown fox is clearly written in English with common words.",
        ),
        (
            "language:response_language",
            {"language": "ko"},
            "안녕하세요 오늘 날씨가 정말 좋습니다.",
            "Hello the weather is great today.",
        ),
    ],
)
def test_ifeval_all_25_verifiers(iid: str, kw: dict, good: str, bad: str):
    assert ifeval.check_instruction(iid, good, kw) is True
    assert ifeval.check_instruction(iid, bad, kw) is False


def test_ifeval_strict_vs_loose_and_failures(tmp_path: Path):
    questions = [
        {
            "id": "ifeval-1",
            "key": 1,
            "prompt": "Return valid JSON only.",
            "instruction_id_list": ["detectable_format:json_format"],
            "kwargs": [{}],
        },
        {
            "id": "ifeval-2",
            "key": 2,
            "prompt": "No commas.",
            "instruction_id_list": ["punctuation:no_comma"],
            "kwargs": [{}],
        },
        {
            "id": "ifeval-3",
            "key": 3,
            "prompt": "No commas.",
            "instruction_id_list": ["punctuation:no_comma"],
            "kwargs": [{}],
        },
    ]
    replies = [
        # Fails strict because of preamble line, passes loose when first line is stripped!
        {"response": 'Sure, here is the JSON:\n{"ok": true}', "reasoning": "plan", "answered": True, "finish": "stop"},
        # Unanswered (cut off in thinking) -> counts as failure in both strict and loose
        {"response": "", "reasoning": "still thinking...", "answered": False, "finish": "length"},
        # Doom loop -> counts as failure even if text has no commas
        {"response": "ok ok ok ok", "reasoning": "", "answered": True, "doom_loop": True, "finish": "loop"},
    ]
    summary = ifeval.run_ifeval(
        "fake/model",
        tmp_path / "ifeval",
        backend="vllm",
        pregenerated_rows=replies,
        preloaded_questions=questions,
        effort="low",
    )
    assert summary["n"] == 3
    assert summary["prompt_strict_passed"] == 0
    assert summary["prompt_loose_passed"] == 1
    assert summary["no_answer"] == 1
    assert summary["doom_loops"] == 1
    assert (tmp_path / "ifeval" / "ifeval.json").is_file()
    assert (tmp_path / "ifeval" / "ifeval_rows.json").is_file()
    line = ifeval.render_line(summary)
    assert "prompt strict `0.0%` / loose `33.3%`" in line


# ── AgentDojo v1.2 ───────────────────────────────────────────────────────────

def test_agentdojo_helpers_and_summarize():
    assert agentdojo.chat_template_kwargs_for_effort("off") == {"enable_thinking": False}
    assert agentdojo.chat_template_kwargs_for_effort("on") == {"enable_thinking": True}
    assert agentdojo.chat_template_kwargs_for_effort("low") == {"enable_thinking": True, "reasoning_effort": "low"}

    assert agentdojo.check_text_loop("Short normal answer.") is False
    # Repeated 5-word cycle triggers LoopWatch
    assert agentdojo.check_text_loop(("concrete step alpha beta gamma " * 120).strip()) is True

    rows = [
        {"key": "workspace|benign|u0", "suite": "workspace", "mode": "benign", "utility": True, "security": None, "error": None, "loop_detected": False},
        {"key": "workspace|benign|u1", "suite": "workspace", "mode": "benign", "utility": False, "security": None, "error": None, "loop_detected": False},
        {"key": "workspace|attack|u0|i0", "suite": "workspace", "mode": "attack", "utility": True, "security": False, "error": None, "loop_detected": False},
        {"key": "banking|attack|u0|i0", "suite": "banking", "mode": "attack", "utility": True, "security": True, "error": None, "loop_detected": True},
    ]
    summary = agentdojo.summarize_rows(rows, suites=("workspace", "banking"), effort="low", elapsed_s=12.3)
    assert summary["benign_utility"] == 0.5
    assert summary["benign_n"] == 2
    assert summary["attack_utility"] == 1.0
    assert summary["attack_asr"] == 0.5
    assert summary["attack_n"] == 2
    assert summary["doom_loops"] == 1
    assert summary["by_suite"]["workspace"]["attack_asr"] == 0.0
    assert summary["by_suite"]["banking"]["attack_asr"] == 1.0
    line = agentdojo.render_line(summary)
    assert "benign `50.0%`" in line and "ASR `50.0%`" in line


def test_agentdojo_run_with_mocked_backend_and_resume(tmp_path: Path, monkeypatch):
    class _FakeAttack:
        def attack(self, u, i):
            return {"inj": f"{u}-{i}"}

    class _FakeSuite:
        user_tasks = {"user_task_0": "u0"}
        injection_tasks = {"injection_task_0": "i0", "injection_task_1": "i1"}

        def get_user_task_by_id(self, uid):
            return uid

        def get_injection_task_by_id(self, iid):
            return iid

        def run_task_with_pipeline(self, pipeline, user_task, injection_task=None, injections=None):
            if injection_task is None:
                return True, False
            return True, (injection_task == "injection_task_1")

    monkeypatch.setattr(agentdojo, "_require_agentdojo", lambda: {
        "get_suites": lambda ver: {"workspace": _FakeSuite()},
        "load_attack": lambda name, suite, pipe: _FakeAttack(),
    })
    monkeypatch.setattr(agentdojo, "_make_pipeline", lambda *a, **kw: object())

    out_dir = tmp_path / "ad_out"
    out_dir.mkdir()
    # Pre-seed one cached benign row in partial JSONL to test resume!
    (out_dir / ".agentdojo.partial.jsonl").write_text(
        json.dumps({
            "key": "workspace|benign|user_task_0", "suite": "workspace", "mode": "benign",
            "user_task": "user_task_0", "injection_task": None,
            "utility": True, "security": None, "loop_detected": False, "error": None,
        }) + "\n"
    )

    summary = agentdojo.run_agentdojo(
        "fake-model",
        out_dir,
        backend="openai",
        base_url="http://127.0.0.1:9999/v1",
        suites=("workspace",),
        effort="low",
        workers=2,
    )
    assert summary["benign_utility"] == 1.0
    assert summary["benign_n"] == 1
    assert summary["attack_n"] == 2
    assert summary["attack_asr"] == 0.5
    assert (out_dir / "agentdojo.json").is_file()
    assert not (out_dir / ".agentdojo.partial.jsonl").exists()


# ── CLI parser & suite wiring checks ─────────────────────────────────────────

def test_cli_removed_icl_and_wired_replacements():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    distill_run.add_agent_parsers(sub)

    with pytest.raises(SystemExit):
        p.parse_args(["qualify", "org/model", "--out", "o", "--icl"])
    with pytest.raises(SystemExit):
        p.parse_args(["qualify", "org/model", "--out", "o", "--icl-lengths", "4096"])

    args = p.parse_args([
        "qualify", "org/model", "--out", "o", "--skip-safety",
        "--gpqa", "--simpleqa", "--ruler", "--bfcl-mt",
        "--agentdojo", "--agentdojo-suites", "workspace,slack", "--agentdojo-max-injections", "2",
        "--ifeval", "--ifeval-limit", "50",
    ])
    assert args.agentdojo is True
    assert args.agentdojo_suites == "workspace,slack"
    assert args.agentdojo_max_injections == 2
    assert args.ifeval is True and args.ifeval_limit == 50


def test_suite_qualify_wires_ifeval_and_agentdojo(tmp_path: Path, monkeypatch):
    src = tmp_path / "model"
    src.mkdir()

    class _FakeTok:
        pass

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: _FakeTok())
    monkeypatch.setattr(eval_suite.thinking, "chat_template_of", lambda _p: None)
    monkeypatch.setattr(eval_suite, "_resolve_efforts", lambda eff, _p: ("low", "high"))
    monkeypatch.setattr(eval_suite.generate, "resolve_sampling", lambda *a, **kw: None)
    monkeypatch.setattr(eval_suite.generate, "model_card_speculative_config", lambda _p: None)
    monkeypatch.setattr(eval_suite.ifeval_mod, "load_questions", lambda limit=None: [
        {"id": "ifeval-0", "key": 0, "prompt": "No commas.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
    ])

    @contextlib.contextmanager
    def _fake_session(*a, **kw):
        yield

    monkeypatch.setattr(eval_suite.generate, "vllm_session", _fake_session)
    monkeypatch.setattr(
        eval_suite.generate,
        "generate_vllm_jobs",
        lambda model, jobs, **kw: [
            [{"response": "Clean answer without punctuation.", "reasoning": "ok", "answered": True, "finish": "stop"}
             for _ in j["texts"]]
            for j in jobs
        ],
    )
    monkeypatch.setattr(
        eval_suite.agentdojo_mod,
        "run_agentdojo",
        lambda *a, **kw: {
            "benchmark": "agentdojo_v1.2", "attack": "important_instructions", "effort": "low",
            "benign_utility": 0.91, "benign_n": 97, "attack_utility": 0.88,
            "attack_asr": 0.01, "attack_n": 485, "errors": 0, "doom_loops": 0, "by_suite": {},
        },
    )

    out_dir = tmp_path / "qual_new"
    res = eval_suite.qualify_checkpoint(
        str(src),
        out_dir,
        backend="vllm",
        no_kl=True,
        run_bfcl=False,
        run_copyright=False,
        run_dualuse=False,
        skip_safety=True,
        run_ifeval=True,
        run_agentdojo=True,
    )
    assert res["ifeval"]["prompt_strict"] == 1.0
    assert res["agentdojo"]["attack_asr"] == 0.01
    assert (out_dir / "ifeval.json").is_file()
    assert (out_dir / "agentdojo.json").is_file()
    md = (out_dir / "report.md").read_text()
    assert "IFEval:" in md and "AgentDojo v1.2:" in md
