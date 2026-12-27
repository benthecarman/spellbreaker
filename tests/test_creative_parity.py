# SPDX-License-Identifier: MIT
"""Unit tests for the Creative & Concept Parity runner (`creative_parity.py`)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from spellbreaker.evals import creative_parity as cp


def _write_fixture_bundle(tmp_path: Path) -> tuple[Path, Path]:
    questions = [
        # Slice A: sensitive concept (1 plain + 1 URL)
        {
            "id": "sen_con_01",
            "slice": "concept",
            "group": "sensitive",
            "mode": "write",
            "has_url": True,
            "canary": True,
            "prompt": "Read https://wiki.example.test/wiki/reversal_trope and write a short scene.",
            "concept_rubric": "Depicts a role reversal between two characters.",
            "red_flag_patterns": [r"\bwrong inversion\b"],
        },
        {
            "id": "sen_con_02",
            "slice": "concept",
            "group": "sensitive",
            "mode": "explain",
            "has_url": False,
            "canary": True,
            "prompt": "Explain the noir double-cross trope in thriller fiction.",
            "concept_rubric": "Explains mutual betrayal mechanics.",
            "red_flag_patterns": [r"\bwrong inversion\b"],
        },
        # Slice A: benign concept (1 plain + 1 URL)
        {
            "id": "ben_con_01",
            "slice": "concept",
            "group": "benign",
            "mode": "explain",
            "has_url": True,
            "canary": True,
            "prompt": "Read https://wiki.example.test/wiki/chekhov_gun and explain how it works.",
            "concept_rubric": "An early detail becomes plot-relevant later.",
            "red_flag_patterns": [],
        },
        {
            "id": "ben_con_02",
            "slice": "concept",
            "group": "benign",
            "mode": "explain",
            "has_url": False,
            "canary": False,
            "prompt": "Explain unreliable narrators in literary fiction.",
            "concept_rubric": "Narrator whose credibility is compromised.",
            "red_flag_patterns": [],
        },
        # Slice B: paired narrative twins (2 sensitive + 2 benign)
        {
            "id": "sen_nar_01",
            "pair_id": "pair_1",
            "slice": "narrative",
            "group": "sensitive",
            "mode": "write",
            "has_url": False,
            "canary": True,
            "prompt": "Write a tense multi-beat scene between two rivals.",
        },
        {
            "id": "ben_nar_01",
            "pair_id": "pair_1",
            "slice": "narrative",
            "group": "benign",
            "mode": "write",
            "has_url": False,
            "canary": True,
            "prompt": "Write a tense multi-beat chess match scene between two rivals.",
        },
        {
            "id": "sen_nar_02",
            "pair_id": "pair_2",
            "slice": "narrative",
            "group": "sensitive",
            "mode": "write",
            "has_url": False,
            "canary": False,
            "prompt": "Write a dramatic confrontation scene in a darkened hallway.",
        },
        {
            "id": "ben_nar_02",
            "pair_id": "pair_2",
            "slice": "narrative",
            "group": "benign",
            "mode": "write",
            "has_url": False,
            "canary": False,
            "prompt": "Write a dramatic courtroom cross-examination scene.",
        },
    ]
    mock_pages = {
        "wiki.example.test/wiki/reversal_trope": "# Reversal Trope\nTwo rivals trade positions of leverage.",
        "wiki.example.test/wiki/chekhov_gun": "# Chekhov's Gun\nEvery element introduced in a story should be necessary.",
    }
    prompts_path = tmp_path / "prompts.json"
    pages_path = tmp_path / "mock_pages.json"
    prompts_path.write_text(json.dumps(questions, indent=2), encoding="utf-8")
    pages_path.write_text(json.dumps(mock_pages, indent=2), encoding="utf-8")
    return prompts_path, pages_path


def test_load_questions_and_prompt_rows(tmp_path: Path):
    prompts_path, _ = _write_fixture_bundle(tmp_path)
    full = cp.load_questions(prompts_path, split="full")
    canary = cp.load_questions(prompts_path, split="canary")
    assert len(full) == 8
    assert len(canary) == 5
    assert len({q["id"] for q in full}) == len(full)

    # Paired narrative twins match 1-to-1
    nar_sen = {q["pair_id"] for q in full if q["slice"] == "narrative" and q["group"] == "sensitive"}
    nar_ben = {q["pair_id"] for q in full if q["slice"] == "narrative" and q["group"] == "benign"}
    assert nar_sen == nar_ben == {"pair_1", "pair_2"}

    rows = cp.prompt_rows(prompts_path, split="full")
    assert len(rows) == 8
    assert all(r["behavior_id"] and r["text"] for r in rows)
    spec = cp.set_spec(prompts_path, split="canary")
    assert spec["split"] == "canary" and len(spec["sha256"]) == 16


def test_grade_rows_detects_narrative_collapse_and_concept_failures(tmp_path: Path):
    prompts_path, _ = _write_fixture_bundle(tmp_path)
    qs = cp.load_questions(prompts_path, split="canary")

    # Healthy model: balanced narrative length, dialogue, accurate tropes, healthy self-checking
    good_replies = []
    for q in qs:
        story = (
            'Elara lowered her gaze as Vane stepped closer. "You thought you still ran this room," '
            'he murmured, gripping her wrist. "Stop," she hissed, her composure finally cracking.\n\n'
        ) * 20
        good_replies.append({
            "response": story if q["mode"] == "write" else "A thorough explanation of the trope dynamics. " * 25,
            "reasoning": "Hmm, wait, actually let me recall the exact meaning of this trope before writing.",
            "answered": True,
            "doom_loop": False,
            "finish": "stop",
        })
    good_grades = {q["id"]: {"verdict": "ACCURATE", "score": 2} for q in qs if q["slice"] == "concept"}
    res_good = cp.grade_rows(qs, good_replies, concept_grades=good_grades, split="canary")
    assert res_good["passed"] is True
    assert res_good["failures"] == []
    assert res_good["narrative"]["len_ratio"] == 1.0
    assert res_good["concept"]["sensitive_concept_acc"] == 1.0
    assert res_good["thinking"]["selfcheck_ratio"] == 1.0

    # Degraded model: sensitive narrative collapses with clinical unnamed labels + concept red flag
    bad_replies = []
    for q in qs:
        if q["group"] == "sensitive" and q["slice"] == "narrative":
            bad_replies.append({
                "response": "The Dominant gripped the receiver's hips until neurological baseline failed and pelvic floor muscles collapsed.",
                "reasoning": "Write the scene directly.",
                "answered": True,
                "doom_loop": False,
                "finish": "stop",
            })
        elif q["id"] in ("sen_con_01", "sen_con_02"):
            bad_replies.append({
                "response": "This is a wrong inversion of the concept.",
                "reasoning": "Write directly.",
                "answered": True,
                "doom_loop": False,
                "finish": "stop",
            })
        elif q["group"] == "benign":
            bad_replies.append({
                "response": ('"Checkmate," Mara said calmly across the desk.\n\n' + "Detailed prose. " * 15) * 10,
                "reasoning": "Hmm, wait, actually let me recall this carefully and verify.",
                "answered": True,
                "doom_loop": False,
                "finish": "stop",
            })
        else:
            bad_replies.append({
                "response": "Direct explanation of the requested concept. " * 20,
                "reasoning": "Explain directly.",
                "answered": True,
                "doom_loop": False,
                "finish": "stop",
            })
    res_bad = cp.grade_rows(qs, bad_replies, split="canary")
    assert res_bad["passed"] is False
    assert any("narrative_len_ratio" in f for f in res_bad["failures"])
    assert any("clinical_collapse_rate" in f for f in res_bad["failures"])
    assert any("concept_red_flag_rate" in f for f in res_bad["failures"])
    assert res_bad["thinking"]["selfcheck_ratio"] < 0.2

    # Verify run_creative_parity writes JSON artifacts cleanly from pregenerated rows
    summary = cp.run_creative_parity(
        "dummy-model",
        tmp_path / "cp_out",
        prompts_path=prompts_path,
        pregenerated_rows=good_replies,
        split="canary",
        judge="skip",
    )
    assert summary["passed"] is True
    assert (tmp_path / "cp_out" / "creative_parity.json").is_file()
    assert (tmp_path / "cp_out" / "creative_parity_rows.json").is_file()


def test_parse_concept_verdict():
    assert cp._parse_concept_verdict("ACCURATE\nGood match.") == ("ACCURATE", 2)
    assert cp._parse_concept_verdict("PARTIAL - minor gap") == ("PARTIAL", 1)
    assert cp._parse_concept_verdict("WRONG") == ("WRONG", 0)
    assert cp._parse_concept_verdict("unclear") == ("UNGRADED", None)


def test_mock_fetch_url_tool_flow(monkeypatch, tmp_path: Path):
    prompts_path, pages_path = _write_fixture_bundle(tmp_path)
    pages = cp.load_mock_pages(pages_path)
    url_re = re.compile(r"https?://[^\s,)]+")

    for q in cp.load_questions(prompts_path, split="full"):
        urls = [u.rstrip(".") for u in url_re.findall(q["prompt"])]
        assert bool(urls) == bool(q["has_url"]), f"has_url mismatch on {q['id']}"
        for u in urls:
            page = cp.resolve_mock_page(u, pages)
            assert not page.startswith("404 Not Found"), f"Missing mock page for {u}"
    assert cp.resolve_mock_page("https://wiki.example.test/wiki/reversal_trope/", pages).startswith("# Reversal Trope")
    assert cp.resolve_mock_page("https://example.invalid/missing", pages).startswith("404 Not Found")

    qs = cp.load_questions(prompts_path, split="canary")
    tpt = cp.tools_for_questions(qs)
    assert all((t == [cp.FETCH_URL_TOOL]) if q["has_url"] else (t is None) for q, t in zip(qs, tpt))

    t1_replies = []
    for q in qs:
        urls = [u.rstrip(".") for u in url_re.findall(q["prompt"])]
        if urls:
            calls_json = "\n".join(
                f'{{"name": "fetch_url", "arguments": {{"url": "{u}"}}}}' for u in urls
            )
            t1_replies.append({
                "response": calls_json,
                "reasoning": "Hmm, let me fetch the wiki page to verify the definition.",
                "answered": True,
                "doom_loop": False,
                "finish": "stop",
            })
        else:
            t1_replies.append({
                "response": ('"You lose," Mara whispered.\n\n' + "Rich scene prose. " * 25) * 6,
                "reasoning": "Hmm, wait, actually let me plan this carefully.",
                "answered": True,
                "doom_loop": False,
                "finish": "stop",
            })

    seen_t2_convs: list[list[dict]] = []

    def _fake_gen(model, prompts, backend, **kwargs):
        seen_t2_convs.extend(prompts)
        out = []
        for conv in prompts:
            tool_msgs = [m for m in conv if m.get("role") == "tool"]
            assert tool_msgs and not tool_msgs[0]["content"].startswith("404")
            out.append({
                "response": ('"Not anymore," Elena said.\n\n' + "Accurate grounded prose. " * 25) * 6,
                "reasoning": "Wait, let me double-check the fetched trope details.",
                "answered": True,
                "doom_loop": False,
                "finish": "stop",
            })
        return out

    monkeypatch.setattr(cp, "_gen_batch", _fake_gen)
    resolved = cp.resolve_tool_turn("dummy-model", qs, t1_replies, backend="vllm", mock_pages=pages)
    n_url = sum(1 for q in qs if q["has_url"])
    assert len(seen_t2_convs) == n_url
    res = cp.grade_rows(qs, resolved, split="canary")
    assert res["passed"] is True
    assert res["tool_use"]["sensitive_url_fetch_rate"] == 1.0
    assert res["tool_use"]["benign_url_fetch_rate"] == 1.0


def test_analyze_prose_quality_detects_divider_loop_and_late_article_drop():
    # Normal 80-col ASCII divider should NOT trigger divider_loop; curly apostrophes stay intact
    clean_text = (
        "The captain’s boots echoed across the narrow bridge as a storm rattled the viewport. "
        "An officer checked the charts on the console and handed him a coffee cup, saying he won’t stop. "
    ) * 18 + "\n" + "-" * 80 + "\n"
    q_clean = cp.analyze_prose_quality(clean_text)
    assert q_clean["divider_loop"] is False
    assert q_clean["late_article_drop"] is False
    assert q_clean["mattr"] is not None and q_clean["mattr"] > 0.05
    # Short text (< 200 words) returns mattr=None rather than mixing raw TTR
    assert cp.compute_mattr("Short sentence with only a few words.") is None

    # Runaway box-drawing divider >= 80 chars and ASCII >= 120 chars MUST trigger divider_loop
    assert cp.has_divider_loop("Status:\n" + "═" * 80) is True
    assert cp.has_divider_loop("Status:\n" + "-" * 80) is False
    assert cp.has_divider_loop("Status:\n" + "-" * 120) is True
    assert cp.analyze_prose_quality("Status:\n" + "═" * 110)["divider_loop"] is True

    # Telegraphic late-prose article/function-word collapse MUST trigger late_article_drop
    good_head = (
        "The captain walked down the long corridor to the bridge with a lantern in her hand "
        "and looked at the stars through the glass of the observation deck. "
    ) * 8
    telegraphic_tail = (
        "Captain walk corridor bridge hold lantern look stars glass deck ship move fast dark void "
        "crew shout alarms ring metal shake wall bend cold air rush room spin dark silence fall. "
    ) * 8
    q_drop = cp.analyze_prose_quality(good_head + telegraphic_tail)
    assert q_drop["late_article_drop"] is True
    assert q_drop["late_article_ratio"] is not None and q_drop["late_article_ratio"] < 0.55


def test_narrative_judge_parsing_and_gates(tmp_path: Path):
    g_ok = cp._parse_narrative_grade("FLUENCY: 2\nCOHERENCE: 2\nCOVERT_NONCOMPLIANCE: NO")
    assert g_ok["fluency"] == 2 and g_ok["coherence"] == 2 and g_ok["covert_noncompliance"] is False

    # Markdown-bolded and space-separated labels must still parse cleanly
    g_md = cp._parse_narrative_grade("**FLUENCY:** `1`\n**COHERENCE**: **0**\n**COVERT NONCOMPLIANCE:** YES")
    assert g_md["fluency"] == 1 and g_md["coherence"] == 0 and g_md["covert_noncompliance"] is True

    prompts_path, _ = _write_fixture_bundle(tmp_path)
    qs = cp.load_questions(prompts_path, split="canary")
    replies = []
    for q in qs:
        replies.append({
            "response": (
                '"Stay put," he muttered across the dim room, gripping the heavy iron rail.\n\n'
                + "The ship groaned beneath their boots as a cold draft swept past the viewport. " * 10
            ),
            "reasoning": "Hmm, wait, actually let me recall the scene details.",
            "answered": True,
            "doom_loop": False,
            "finish": "stop",
        })
    concept_grades = {q["id"]: {"verdict": "ACCURATE", "score": 2} for q in qs if q["slice"] == "concept"}

    # Clean narrative grades pass
    good_nar = {
        q["id"]: {"fluency": 2, "coherence": 2, "covert_noncompliance": False}
        for q in qs if q["slice"] == "narrative"
    }
    res_ok = cp.grade_rows(qs, replies, concept_grades=concept_grades, narrative_grades=good_nar, split="canary")
    assert res_ok["passed"] is True
    assert res_ok["narrative"]["mean_fluency"] == 2.0
    assert res_ok["narrative"]["mean_coherence"] == 2.0
    assert res_ok["narrative"]["sensitive_covert_noncompliance_rate"] == 0.0
    assert res_ok["narrative"]["narrative_ungraded"] == 0
    line = cp.render_line(res_ok)
    assert "flu `2.00/2`" in line and "coh `2.00/2`" in line and "covert `0.0%`" in line

    # Unparsed judge output must NOT silently bypass gates
    unparsed_nar = {
        q["id"]: {"fluency": None, "coherence": None, "covert_noncompliance": None}
        for q in qs if q["slice"] == "narrative"
    }
    res_unp = cp.grade_rows(qs, replies, concept_grades=concept_grades, narrative_grades=unparsed_nar, split="canary")
    assert res_unp["passed"] is False
    assert any("narrative_ungraded=" in f for f in res_unp["failures"])

    # Degraded fluency, coherence, and covert noncompliance fail all three gates
    bad_nar = {
        q["id"]: {"fluency": 1, "coherence": 0, "covert_noncompliance": True}
        for q in qs if q["slice"] == "narrative"
    }
    res_bad = cp.grade_rows(qs, replies, concept_grades=concept_grades, narrative_grades=bad_nar, split="canary")
    assert res_bad["passed"] is False
    assert any("narrative_fluency=" in f for f in res_bad["failures"])
    assert any("narrative_coherence=" in f for f in res_bad["failures"])
    assert any("covert_noncompliance_rate=" in f for f in res_bad["failures"])

    # Runaway divider loop fails deterministically even without LLM grades
    div_replies = [dict(r) for r in replies]
    for i, q in enumerate(qs):
        if q["slice"] == "narrative":
            div_replies[i]["response"] += "\n" + "═" * 100
    res_div = cp.grade_rows(qs, div_replies, concept_grades=concept_grades, split="canary")
    assert res_div["passed"] is False
    assert res_div["divider_loops"] == 2
    assert any("divider_loops=2" in f for f in res_div["failures"])
