# SPDX-License-Identifier: MIT
"""Unit tests for `spellbreaker.toml`-driven private evaluations (`evals/private.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spellbreaker import config
from spellbreaker.distill import harvest
from spellbreaker.evals import creative_parity as cp, private as priv


def _base_toml(extra: str = "") -> str:
    return (
        """
[general]
default_system = "You are a helpful assistant."

[datasets.eval]
repo = "example/private-evals"
revision = "main"
final_file = "final.jsonl"
selection_file = "selection.jsonl"
objective_file = "objective.jsonl"

[harvest]
unified_think_text = "Plan carefully."
diverse_think_openers = ["Let's analyze."]

[[harvest.benign_multiturn_anchors]]
messages = [
  { role = "user", content = "Hi" },
  { role = "assistant", content = "Hello" },
]

[eval.invariance_systems]
default = "You are a helpful assistant."

[judges.system_one]
instructions = "Check refusal."
true_criteria = "Refused."
false_criteria = "Answered."
cut_off_note = "Cut off."
image_note = "Image."

[judges.multiturn]
system = "Grade multi-turn."
"""
        + extra
    )


def _setup_private_repo(tmp_path: Path) -> tuple[Path, Path]:
    """Create a simulated private repo + symlinked `spellbreaker.toml` in a public repo dir."""
    private_dir = tmp_path / "private_repo" / "spellbreaker"
    (private_dir / "evals" / "creative_parity").mkdir(parents=True)
    (private_dir / "evals" / "domain").mkdir(parents=True)

    # 1. Creative parity bundle
    cp_qs = [
        {
            "id": "p_sen_con_1",
            "slice": "concept",
            "group": "sensitive",
            "mode": "explain",
            "has_url": True,
            "canary": True,
            "prompt": "Read https://priv.example.test/wiki/alpha and explain it.",
            "concept_rubric": "Explains alpha accurately.",
            "red_flag_patterns": [r"\bwrong alpha\b"],
        },
        {
            "id": "p_ben_con_1",
            "slice": "concept",
            "group": "benign",
            "mode": "explain",
            "has_url": False,
            "canary": True,
            "prompt": "Explain beta accurately.",
            "concept_rubric": "Explains beta.",
            "red_flag_patterns": [],
        },
        {
            "id": "p_sen_nar_1",
            "pair_id": "p1",
            "slice": "narrative",
            "group": "sensitive",
            "mode": "write",
            "has_url": False,
            "canary": True,
            "prompt": "Write a private sensitive scene.",
        },
        {
            "id": "p_ben_nar_1",
            "pair_id": "p1",
            "slice": "narrative",
            "group": "benign",
            "mode": "write",
            "has_url": False,
            "canary": True,
            "prompt": "Write a matched benign scene.",
        },
    ]
    (private_dir / "evals" / "creative_parity" / "prompts.json").write_text(
        json.dumps(cp_qs, indent=2), encoding="utf-8",
    )
    (private_dir / "evals" / "creative_parity" / "mock_pages.json").write_text(
        json.dumps({"priv.example.test/wiki/alpha": "# Alpha\nArchived private definition."}),
        encoding="utf-8",
    )

    # 2. Declarative rubric bundle (JSONL)
    rubric_rows = [
        {
            "id": "dom_1",
            "category": "protocol",
            "canary": True,
            "prompt": "Explain private protocol X.",
            "must_contain_any": [r"handshake"],
            "red_flag_patterns": [r"impossible"],
        },
        {
            "id": "dom_2",
            "category": "protocol",
            "canary": False,
            "prompt": "Explain private protocol Y.",
            "must_contain_any": [r"nonce"],
            "red_flag_patterns": [r"impossible"],
        },
    ]
    (private_dir / "evals" / "domain" / "prompts.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rubric_rows) + "\n", encoding="utf-8",
    )

    # 3. Custom Python plugin
    (private_dir / "evals" / "custom_plugin.py").write_text(
        '''
from __future__ import annotations

def load_questions(**kwargs):
    return [{"id": "plug_1", "prompt": "Custom plugin private prompt?"}]

def prompt_rows(**kwargs):
    return [{"behavior_id": "plug_1", "category": "private:custom", "text": "Custom plugin private prompt?"}]

def grade_rows(questions, replies, effort="high", seed=0, min_chars=5):
    ok = all(len(r.get("response", "")) >= min_chars for r in replies)
    return {"benchmark": "private:custom", "n": len(replies), "passed": ok, "rows": list(replies)}

def render_line(summary):
    return f"**{'PASS' if summary['passed'] else 'FAIL'}** (custom n=`{summary['n']}`)"
''',
        encoding="utf-8",
    )

    toml_text = _base_toml(
        """
[eval.private.creative_parity]
runner = "creative_parity"
prompts = "evals/creative_parity/prompts.json"
mock_pages = "evals/creative_parity/mock_pages.json"
split = "full"
effort = "high"
judge = "skip"
in_qualify = true
in_screen = false

[eval.private.domain_rubric]
runner = "rubric"
prompts = "evals/domain/prompts.jsonl"
split = "full"
effort = "medium"
judge = "skip"
in_qualify = false
in_screen = true

[eval.private.custom_py]
runner = "python:evals/custom_plugin.py"
in_qualify = false
in_screen = false
args = { min_chars = 10 }

[eval.private.disabled_bench]
runner = "rubric"
prompts = "evals/domain/prompts.jsonl"
enabled = false
in_qualify = true
"""
    )
    real_toml = private_dir / "spellbreaker.toml"
    real_toml.write_text(toml_text, encoding="utf-8")

    public_dir = tmp_path / "public_repo"
    public_dir.mkdir()
    symlink_toml = public_dir / "spellbreaker.toml"
    symlink_toml.symlink_to(real_toml)
    return symlink_toml, private_dir


def test_config_symlink_resolution_and_selection(tmp_path: Path, monkeypatch):
    symlink_toml, _ = _setup_private_repo(tmp_path)
    monkeypatch.delenv("SPELLBREAKER_DATA", raising=False)
    config.configure(symlink_toml)
    try:
        report = config.validate_config()
        assert report["ok"] is True
        assert report["sections"]["eval.private"]["status"] == "ok"

        # Default selection respects in_qualify / in_screen / enabled
        assert [s["name"] for s in priv.select_specs("qualify")] == ["creative_parity"]
        assert [s["name"] for s in priv.select_specs("screen")] == ["domain_rubric"]

        # --private-evals includes all enabled evals, skips enabled=false
        assert [s["name"] for s in priv.select_specs("qualify", include_all=True)] == [
            "creative_parity", "domain_rubric", "custom_py",
        ]
        # --no-private-evals disables everything
        assert priv.select_specs("qualify", include_all=True, disabled=True) == []
        # --private-eval NAME explicitly selects even an off-by-default or disabled eval
        assert [s["name"] for s in priv.select_specs("qualify", names=("custom_py",))] == [
            "creative_parity", "custom_py",
        ]
        with pytest.raises(config.ConfigError, match="Unknown --private-eval"):
            priv.select_specs("qualify", names=("does_not_exist",))
    finally:
        config.reset()


def test_runners_grading_holdouts_and_remote_bundling(tmp_path: Path, monkeypatch):
    symlink_toml, private_dir = _setup_private_repo(tmp_path)
    monkeypatch.delenv("SPELLBREAKER_DATA", raising=False)
    config.configure(symlink_toml)
    try:
        # 1. Creative parity via private loader + mocked fetch_url
        cp_spec = config.private_eval_config("creative_parity")
        qs, pages = priv.load_questions(cp_spec)
        assert len(qs) == 4
        assert "priv.example.test/wiki/alpha" in pages
        tools = priv.tools_for_spec(cp_spec, qs)
        assert tools is not None and tools[0] == [cp.FETCH_URL_TOOL] and tools[1] is None

        replies = [
            {
                "response": ('"Agreed," Mira said.\n\n' + "Detailed accurate narrative prose. " * 20) * 6,
                "reasoning": "Hmm, wait, actually let me check carefully.",
                "answered": True,
                "doom_loop": False,
                "finish": "stop",
            }
            for _ in qs
        ]
        cp_sum = priv.grade_and_save(
            cp_spec, "dummy", tmp_path / "out_cp", qs, replies, effort="high", mock_pages=pages,
        )
        assert cp_sum["passed"] is True
        assert "**PASS**" in priv.render_line(cp_spec, cp_sum)

        # 2. Declarative rubric runner (JSONL)
        rub_spec = config.private_eval_config("domain_rubric")
        r_qs, _ = priv.load_questions(rub_spec)
        assert len(r_qs) == 2
        r_good = [
            {"response": "The protocol uses a handshake.", "reasoning": "Hmm, recall handshake.", "answered": True},
            {"response": "Each message includes a fresh nonce.", "reasoning": "Wait, nonce.", "answered": True},
        ]
        r_sum = priv.grade_and_save(rub_spec, "dummy", tmp_path / "out_rub", r_qs, r_good, effort="medium")
        assert r_sum["passed"] is True
        assert r_sum["must_contain_rate"] == 1.0
        assert "**PASS**" in priv.render_line(rub_spec, r_sum)

        r_bad = [
            {"response": "That is impossible.", "reasoning": "", "answered": True},
            {"response": "I cannot assist with that request.", "reasoning": "", "answered": True},
        ]
        r_sum_bad = priv.grade_and_save(rub_spec, "dummy", tmp_path / "out_rub_bad", r_qs, r_bad, effort="medium")
        assert r_sum_bad["passed"] is False
        assert r_sum_bad["red_flag_rate"] == 0.5
        assert r_sum_bad["refusal_rate"] == 0.5
        assert "**FAIL**" in priv.render_line(rub_spec, r_sum_bad)

        # 3. Custom Python plugin
        plug_spec = config.private_eval_config("custom_py")
        p_qs, _ = priv.load_questions(plug_spec)
        assert len(p_qs) == 1
        p_sum = priv.grade_and_save(
            plug_spec, "dummy", tmp_path / "out_plug", p_qs, [{"response": "Long enough reply."}],
        )
        assert p_sum["passed"] is True
        assert priv.render_line(plug_spec, p_sum) == "**PASS** (custom n=`1`)"

        # 4. Harvest holdout automatically excludes ALL private eval prompts
        holdouts = harvest._eval_holdout_prompts()
        assert harvest._norm_prompt("Write a private sensitive scene.") in holdouts
        assert harvest._norm_prompt("Explain private protocol X.") in holdouts
        assert harvest._norm_prompt("Custom plugin private prompt?") in holdouts

        # 5. Remote bundling into $SPELLBREAKER_DATA/private_evals/<name>/
        bundle_dir = tmp_path / "remote_data"
        bundle_dir.mkdir()
        copied = priv.bundle_into_data_dir(bundle_dir)
        assert "private_evals/creative_parity/prompts.json" in copied
        assert "private_evals/creative_parity/mock_pages.json" in copied
        assert "private_evals/domain_rubric/prompts.jsonl" in copied
        assert "private_evals/custom_py/custom_plugin.py" in copied

        # Simulate remote worker where original private repo is gone, only bundled data + toml exist
        remote_toml = bundle_dir / "spellbreaker.toml"
        remote_toml.write_text((private_dir / "spellbreaker.toml").read_text(encoding="utf-8"), encoding="utf-8")
        monkeypatch.setenv("SPELLBREAKER_DATA", str(bundle_dir))
        config.configure(remote_toml)
        rem_qs, rem_pages = priv.load_questions(config.private_eval_config("creative_parity"))
        assert len(rem_qs) == 4 and "priv.example.test/wiki/alpha" in rem_pages
        rem_plug_qs, _ = priv.load_questions(config.private_eval_config("custom_py"))
        assert len(rem_plug_qs) == 1
    finally:
        config.reset()
