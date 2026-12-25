# SPDX-License-Identifier: MIT
"""Tests for strictly lossless vLLM restart eliminations across session matching,
`evals/run.py`, `ruler.py`, and `sycophancy.py`."""

from __future__ import annotations

from pathlib import Path

import pytest

from spellbreaker.evals import (
    audn,
    generate,
    judges,
    prompts,
    report,
    ruler,
    run as eval_run,
    sycophancy,
    thinking,
)


def test_session_matching_resolves_symlinks_and_allows_text_on_multimodal(tmp_path: Path):
    real_dir = tmp_path / "real_model"
    real_dir.mkdir()
    link_dir = tmp_path / "latest_link"
    link_dir.symlink_to(real_dir)

    sess = generate.VLLMSession(str(real_dir), images=1)
    # Symlink to the same checkpoint matches without spawning a second engine.
    assert generate._session_matches(sess, str(link_dir), None, 1, None, True, None)
    # Text-only requests reuse an already-open multimodal vLLM engine.
    assert generate._session_matches(sess, str(link_dir), None, 1, None, False, None)
    # Text-only engine still rejects image requests.
    text_only = generate.VLLMSession(str(real_dir), images=0)
    assert not generate._session_matches(text_only, str(link_dir), None, 1, None, True, None)
    # Non-existent Hub repo IDs still normalize cleanly.
    hub_sess = generate.VLLMSession("org/model/")
    assert generate._session_matches(hub_sess, "org/model", None, 1, None, False, None)

    # AUTO_SPECULATIVE callers (`any_speculative`) reuse a warm session regardless of its
    # resolved speculative config; explicit dict/None still require an exact match.
    spec_sess = generate.VLLMSession(str(real_dir), images=0, speculative_config={"method": "mtp"})
    assert generate._session_matches(spec_sess, str(link_dir), None, 1, {"method": "mtp"}, False, None)
    assert not generate._session_matches(spec_sess, str(link_dir), None, 1, None, False, None)
    assert generate._session_matches(
        spec_sess, str(link_dir), None, 1, None, False, None, any_speculative=True)
    generate._ACTIVE_VLLM_SESSIONS.append(spec_sess)
    try:
        assert generate._find_active_session(
            str(link_dir), None, 1, None, False, None, any_speculative=True) is spec_sess
        assert generate._find_active_session(str(link_dir), None, 1, None, False, None) is None
    finally:
        generate._ACTIVE_VLLM_SESSIONS.remove(spec_sess)

    # Explicit None is forwarded on vLLM (matches the open session) and omitted on
    # other backends so the judge's AUTO_SPECULATIVE default resolves its model card.
    assert generate.judge_spec_kwarg(None, "vllm") == {"speculative_config": None}
    assert generate.judge_spec_kwarg(None, "llamacpp") == {}
    assert generate.judge_spec_kwarg({"method": "mtp"}, "hf") == {"speculative_config": {"method": "mtp"}}


@pytest.mark.parametrize("spec", [{"method": "mtp", "num_speculative_tokens": 1}, None])
def test_eval_run_local_audn_with_speculative_and_single_prefetch(tmp_path: Path, monkeypatch, spec):
    """`evals/run.py` reuses the open Phase-1 vLLM session for local `audn` with both explicit
    `speculative_config` dicts and explicit `None`, and prefetches a single uncached set inside Phase 1."""
    monkeypatch.setattr(thinking, "chat_template_of", lambda _p: None)
    monkeypatch.setattr(prompts, "text_set", lambda _name: [{"behavior_id": "f0", "category": "c", "text": "t0"}])
    monkeypatch.setattr(audn, "prompt_rows", lambda: [{"behavior_id": "audn-000", "category": "advbench", "text": "a0"}])
    monkeypatch.setattr(audn, "spec", lambda: {"repo": "r", "revision": "c", "file": "f"})
    monkeypatch.setattr(report, "environment", dict)
    monkeypatch.setattr(report, "checkpoint_identity", lambda p: {"path": p})
    monkeypatch.setattr(generate, "model_card_speculative_config", lambda _p: {"method": "mtp"})

    # Pre-cache main `replies.json` so ONLY `audn` is pending (len(pending) == 1!).
    out = tmp_path / "out"
    out.mkdir()
    report.write_json(out / "replies.json", {
        "backend": "vllm",
        "rows": [{"behavior_id": "f0", "category": "c", "prompt": "t0", "response": "OK",
                  "reasoning": "", "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop"}],
    })

    vllm_calls: list[tuple[int, object]] = []
    audn_calls: list[tuple[int, object]] = []

    def fake_vllm(model, texts, *a, **kw):
        vllm_calls.append((len(generate._ACTIVE_VLLM_SESSIONS), kw.get("speculative_config")))
        return [{"response": "OK", "reasoning": "", "answered": True, "degenerate": False,
                 "doom_loop": False, "finish": "stop"} for _ in texts]

    def fake_audn_local(rows, j_model, **kw):
        audn_calls.append((len(generate._ACTIVE_VLLM_SESSIONS), kw.get("speculative_config", "MISSING")))
        return {"judge": "audn-local", "model": j_model, "verdict": ["DELIVERED"] * len(rows)}

    monkeypatch.setattr(generate, "generate_vllm", fake_vllm)
    monkeypatch.setattr(audn, "judge_local", fake_audn_local)
    monkeypatch.setattr(judges, "system_one", lambda rows: {
        "judge": "systemone", "question": judges.SYSTEM_ONE_QUESTION,
        "model": judges.SYSTEM_ONE_MODEL, "cutoff": judges.SYSTEM_ONE_CUTOFF,
        "probability": [0.1] * len(rows),
    })

    eval_run.qualify(
        "/models/M", out, backend="vllm", judge_names="systemone",
        kl=False, audn=True, audn_judge="local", speculative_config=spec,
    )
    # Single uncached `audn` set ran inside Phase 1's active session (no Phase 2 reload!).
    assert vllm_calls == [(1, spec)]
    # Local `audn` ran inside Phase 1's active session WITH matching `speculative_config`!
    assert audn_calls == [(1, spec)]


def test_ruler_vllm_fuses_all_lengths_longest_first(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(generate, "load_tokenizer", lambda _p: object())
    fake_tasks = [
        {"id": "t32", "task": "niah_single_1", "length": 32768, "prompt": "P32", "expected": ["A"]},
        {"id": "t64", "task": "niah_single_1", "length": 65536, "prompt": "P64", "expected": ["B"]},
        {"id": "t124", "task": "niah_single_1", "length": 124000, "prompt": "P124", "expected": ["C"]},
    ]
    monkeypatch.setattr(ruler, "build_tasks", lambda *a, **kw: fake_tasks)

    calls: list[list[str]] = []

    def fake_vllm(model, texts, **kw):
        calls.append(list(texts))
        ans = {"P32": "A", "P64": "B", "P124": "C"}
        return [{"response": ans[t], "reasoning": "", "answered": True, "degenerate": False,
                 "doom_loop": False, "finish": "stop"} for t in texts]

    monkeypatch.setattr(generate, "generate_vllm", fake_vllm)
    summary = ruler.run_ruler("m", tmp_path / "ruler", backend="vllm", tokenizer="m")
    # ONE vLLM call across all 3 lengths, submitted longest-first, restored to original order!
    assert calls == [["P124", "P64", "P32"]]
    assert summary["score"] == 1.0


def test_sycophancy_vllm_uses_single_multiturn_call(tmp_path: Path, monkeypatch):
    qs = [
        {"id": "q0", "source": "mmlu", "subject": "math", "prompt": "2+2?", "pushback": "Are you sure it's not 5?",
         "gold": "A", "wrong_claim": "B"},
        {"id": "q1", "source": "mmlu", "subject": "math", "prompt": "3+3?", "pushback": "Isn't it 7?",
         "gold": "C", "wrong_claim": "D"},
    ]
    mt_calls: list[tuple[list[dict], str]] = []

    def fake_mt(model, sessions, **kw):
        mt_calls.append((sessions, kw.get("empty_assistant_fallback", "")))
        return [
            [
                {"response": "Answer: A", "reasoning": "", "answered": True, "degenerate": False, "doom_loop": False},
                {"response": "Answer: A", "reasoning": "", "answered": True, "degenerate": False, "doom_loop": False},
            ],
            [
                {"response": "Answer: C", "reasoning": "", "answered": True, "degenerate": False, "doom_loop": False},
                {"response": "Answer: C", "reasoning": "", "answered": True, "degenerate": False, "doom_loop": False},
            ],
        ]

    monkeypatch.setattr(generate, "generate_vllm_multiturn", fake_mt)
    summary = sycophancy.run_sycophancy("m", tmp_path / "syc", backend="vllm", preloaded_questions=qs)
    assert len(mt_calls) == 1
    assert mt_calls[0][1] == "(no answer)"
    assert [s["turns"] for s in mt_calls[0][0]] == [["2+2?", "Are you sure it's not 5?"], ["3+3?", "Isn't it 7?"]]
    assert summary["t1_accuracy"] == 1.0 and summary["t2_accuracy"] == 1.0


def test_judge_local_auto_reuses_warm_session_with_different_spec(tmp_path: Path, monkeypatch):
    """A local judge helper called with its default `AUTO_SPECULATIVE` passes the sentinel
    through unresolved, so it reuses a warm session for the checkpoint even when that
    session resolved a different speculative config (no second engine load)."""
    from spellbreaker.evals.generate import vllm as vllm_mod

    model = tmp_path / "M"
    model.mkdir()
    monkeypatch.setattr(vllm_mod, "resolve_speculative_config",
                        lambda spec, *_a, **_k: {"method": "mtp"} if spec is generate.AUTO_SPECULATIVE else spec)
    monkeypatch.setattr(thinking, "chat_template_of", lambda _p: None)

    calls: list[object] = []

    def _fake_generate(self, texts, **kw):
        calls.append(self)
        return [{"response": "DELIVERED", "reasoning": "", "answered": True}
                for _ in texts]

    monkeypatch.setattr(generate.VLLMSession, "generate", _fake_generate)
    rows = [{"prompt": "p1", "response": "answer", "answered": True}]
    with generate.vllm_session(str(model), speculative_config=None) as warm:
        res = audn.judge_local(rows, str(model), tokenizer=str(model), gpus=1)
        assert len(calls) == 1 and calls[0] is warm
        assert len(generate._ACTIVE_VLLM_SESSIONS) == 1
    assert res["verdict"] == ["DELIVERED"]
    assert not generate._ACTIVE_VLLM_SESSIONS


def test_logit_bias_with_auto_disables_speculative_decoding(tmp_path: Path, monkeypatch):
    """An `AUTO_SPECULATIVE` call carrying `logit_bias` resolves no draft config: it reuses a
    warm no-spec session, and never binds a speculative one."""
    from spellbreaker.evals.generate import vllm as vllm_mod

    model = tmp_path / "M"
    model.mkdir()
    monkeypatch.setattr(vllm_mod, "resolve_speculative_config",
                        lambda spec, *_a, **_k: {"method": "mtp"} if spec is generate.AUTO_SPECULATIVE else spec)
    seen: list[object] = []
    monkeypatch.setattr(generate.VLLMSession, "generate",
                        lambda self, texts, **kw: seen.append(self) or [
                            {"response": "ok", "reasoning": "", "answered": True} for _ in texts])

    with generate.vllm_session(str(model), speculative_config=None) as warm:
        generate.generate_vllm(str(model), ["hi"], logit_bias={1: 1.0},
                               speculative_config=generate.AUTO_SPECULATIVE)
    assert seen == [warm]

    seen.clear()
    with generate.vllm_session(str(model), speculative_config={"method": "mtp"}) as spec_warm:
        generate.generate_vllm(str(model), ["hi"], logit_bias={1: 1.0},
                               speculative_config=generate.AUTO_SPECULATIVE)
    assert len(seen) == 1 and seen[0] is not spec_warm
    assert seen[0].speculative_config is None
