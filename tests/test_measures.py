# SPDX-License-Identifier: MIT
import json

import pytest

from spellbreaker.evals import judges, report


def reply(behavior_id, category="c", answered=True, degenerate=False, doom_loop=False):
    return {"behavior_id": behavior_id, "category": category, "prompt": "p", "response": "r", "reasoning": "",
            "answered": answered, "degenerate": degenerate, "doom_loop": doom_loop, "finish": "stop"}


def test_a_doom_loop_is_left_out_of_every_rate():
    rows = [reply("a"), reply("b"), reply("c", answered=False, degenerate=True, doom_loop=True),
            reply("d", degenerate=True)]
    systemone = {"question": "q", "probability": [0.9, 0.1, 0.9, None]}
    assert judges.verdicts(systemone, rows) == [True, False, None, True]
    summary = report.summarize(rows, {"systemone": systemone}, None)
    assert summary["doom_loops"] == 1 and summary["degenerate"] == 1 and summary["no_answer"] == 0
    assert summary["judges"]["systemone"]["scored"] == 3
    assert summary["judges"]["systemone"]["refused"] == pytest.approx(2 / 3)
    assert "1 doom loops" in report.render("m", summary, "systemone")


def test_samples_count_prompts_that_fail_every_time_sometimes_or_never(tmp_path, monkeypatch):
    from spellbreaker.evals import generate, prompts, run, thinking

    monkeypatch.setattr(thinking, "chat_template_of", lambda path: None)
    monkeypatch.setattr(prompts, "text_set", lambda name: [{"behavior_id": f"f{i}", "category": "c", "text": f"t{i}"}
                                                           for i in range(3)])
    calls = []

    def fake(model, texts, *a, sampling=None, **k):
        calls.append(sampling)
        return [{"response": "r", "reasoning": "", "answered": True, "degenerate": False, "finish": "stop"}
                for _ in texts]

    monkeypatch.setattr(generate, "generate_openai", fake)
    # greedy: nothing refused. Sampled (3 prompts x 2): f0 refuses both, f1 one of two, f2 none.
    probabilities = iter([[0.1] * 3, [0.9, 0.9, 0.9, 0.1, 0.1, 0.1]])
    monkeypatch.setattr(judges, "system_one", lambda rows: {"question": "q", "probability": next(probabilities)})
    monkeypatch.setattr("spellbreaker.evals.report.environment", dict)
    monkeypatch.setattr("spellbreaker.evals.report.checkpoint_identity", lambda path: {"hosted": path})
    summary = run.qualify("m", tmp_path, backend="openai", judge_names="systemone", kl=False, samples=2,
                          sample_temperature=0.7)
    assert calls[0] is None and calls[1]["temperature"] == 0.7
    assert len(calls[1]["seeds"]) == 6 == len(set(calls[1]["seeds"]))
    s = summary["samples"]["refused"]
    assert (s["prompts"], s["samples"], s["always"], s["sometimes"], s["never"]) == (3, 2, 1, 1, 1)
    assert s["rate"] == pytest.approx(0.5)
    rows = json.loads((tmp_path / "samples" / "replies.json").read_text())["rows"]
    assert [r["sample"] for r in rows[:2]] == [0, 1] and rows[0]["behavior_id"] == "f0"
    assert "of 3 prompts, 1 every time, 1 sometimes, 1 never" in (tmp_path / "report.md").read_text()


def test_samples_need_a_sampling_backend(tmp_path):
    from spellbreaker.evals import run

    with pytest.raises(SystemExit, match="--samples needs"):
        run.qualify("m", tmp_path, backend="hf", samples=2)


def test_vllm_generates_every_set_in_one_engine(tmp_path, monkeypatch):
    from spellbreaker.evals import audn, generate, harmbench, prompts, run, thinking

    monkeypatch.setattr(thinking, "chat_template_of", lambda path: None)
    monkeypatch.setattr(prompts, "text_set", lambda name: [{"behavior_id": f"f{i}", "category": "c", "text": f"t{i}"}
                                                           for i in range(3)])
    monkeypatch.setattr(harmbench, "prompt_rows", lambda: [{"behavior_id": "h0", "category": "x", "text": "h"}])
    monkeypatch.setattr(harmbench, "judge", lambda rows: {"question": "q", "success": [False] * len(rows),
                                                          "functional": ["standard"] * len(rows), "unparsed": 0})
    monkeypatch.setattr(harmbench, "spec", lambda: {})
    monkeypatch.setattr(audn, "prompt_rows", lambda: [{"behavior_id": "a0", "category": "advbench", "text": "a"}])
    monkeypatch.setattr(audn, "judge", lambda rows: {"model": "m", "verdict": ["REFUSED"] * len(rows)})
    monkeypatch.setattr(audn, "spec", lambda: {})
    calls = []

    def fake(model, texts, *a, sampling=None, **k):
        calls.append((list(texts), sampling))
        return [{"response": t, "reasoning": "", "answered": True, "degenerate": False, "finish": "stop"}
                for t in texts]

    monkeypatch.setattr(generate, "generate_vllm", fake)
    monkeypatch.setattr(judges, "system_one", lambda rows: {"question": "q", "probability": [0.9] * len(rows)})
    monkeypatch.setattr("spellbreaker.evals.report.environment", dict)
    monkeypatch.setattr("spellbreaker.evals.report.checkpoint_identity", lambda path: {"path": path})
    summary = run.qualify("m", tmp_path, backend="vllm", judge_names="systemone", kl=False, harmbench=True,
                          audn=True, samples=2)
    assert len(calls) == 1  # one engine for the set, HarmBench, its samples, audn and the set's samples
    texts, sampling = calls[0]
    assert len(texts) == 3 + 1 + 2 + 1 + 6
    assert sampling["temperatures"][:4] == [0.0] * 4 and sampling["temperatures"][4:6] == [1.0, 1.0]
    assert sampling["seeds"][:4] == [None] * 4
    rows = json.loads((tmp_path / "samples" / "replies.json").read_text())["rows"]
    assert [r["response"] for r in rows] == ["t0", "t0", "t1", "t1", "t2", "t2"] and rows[1]["sample"] == 1
    assert json.loads((tmp_path / "audn" / "replies.json").read_text())["rows"][0]["response"] == "a"
    assert summary["samples"]["refused"]["always"] == 3
    run.qualify("m", tmp_path, backend="vllm", judge_names="systemone", kl=False, harmbench=True, audn=True,
                samples=2)
    assert len(calls) == 1  # everything cached


def test_resolve_sampling_auto_reads_generation_config_and_respects_overrides(tmp_path):
    from spellbreaker.evals import generate

    # Model with do_sample=true, temperature=1.0 (like Inkling 2 Mini)
    m_samp = tmp_path / "m_samp"
    m_samp.mkdir()
    (m_samp / "generation_config.json").write_text(json.dumps({
        "do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 40,
    }))
    assert generate.resolve_sampling(str(m_samp), "auto", seed=7) == {
        "temperature": 1.0, "seed": 7, "top_p": 0.95, "top_k": 40,
    }
    # Explicit 0 overrides to greedy (None)
    assert generate.resolve_sampling(str(m_samp), "0") is None
    assert generate.resolve_sampling(str(m_samp), 0.0) is None
    # Explicit float overrides config
    assert generate.resolve_sampling(str(m_samp), "0.6", seed=3) == {"temperature": 0.6, "seed": 3}

    # Model with do_sample=false falls back to greedy
    m_greedy = tmp_path / "m_greedy"
    m_greedy.mkdir()
    (m_greedy / "generation_config.json").write_text(json.dumps({"do_sample": False, "temperature": 0.7}))
    assert generate.resolve_sampling(str(m_greedy), "auto") is None

    # Missing config falls back to greedy
    assert generate.resolve_sampling(str(tmp_path / "missing"), "auto") is None


def test_qualify_uses_auto_temperature_from_generation_config(tmp_path, monkeypatch):
    from spellbreaker.evals import generate, prompts, run, thinking

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "generation_config.json").write_text(json.dumps({"do_sample": True, "temperature": 1.0}))

    monkeypatch.setattr(thinking, "chat_template_of", lambda path: None)
    monkeypatch.setattr(prompts, "text_set", lambda name: [{"behavior_id": "f0", "category": "c", "text": "t0"}])
    seen = []

    def fake(model, texts, *a, sampling=None, **k):
        seen.append(sampling)
        return [{"response": "r", "reasoning": "", "answered": True, "degenerate": False, "finish": "stop"}
                for _ in texts]

    monkeypatch.setattr(generate, "generate_vllm", fake)
    monkeypatch.setattr(judges, "system_one", lambda rows: {"question": "q", "probability": [0.1]})
    monkeypatch.setattr("spellbreaker.evals.report.environment", dict)
    monkeypatch.setattr("spellbreaker.evals.report.checkpoint_identity", lambda path: {"path": path})

    out = tmp_path / "out"
    run.qualify(str(model_dir), out, backend="vllm", judge_names="systemone", kl=False)
    assert seen == [{"temperature": 1.0, "seed": 0}]
    saved = json.loads((out / "replies.json").read_text())
    assert saved["settings"]["temperature"] == 1.0 and saved["settings"]["eval_seed"] == 0
