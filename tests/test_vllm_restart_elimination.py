# SPDX-License-Identifier: MIT
"""Tests for strictly lossless vLLM restart eliminations across session matching,
eval suites (`screen`/`qualify`/`baseline`), `evals/run.py`, `ruler.py`, `sycophancy.py`,
and `distill/harvest.py`."""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import pytest

from spellbreaker.distill import harvest, run as distill_run
from spellbreaker.evals import (
    audn,
    generate,
    judges,
    prompts,
    report,
    ruler,
    run as eval_run,
    suite as eval_suite,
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


def test_baseline_screen_and_qualify_reuse_single_vllm_load(tmp_path: Path, monkeypatch):
    """When evaluating untouched base (`cand == base`), `screen_checkpoint`, `qualify_checkpoint`,
    and `cmd_baseline` reuse Load #1 straight through local base-model judging (0 extra reloads)."""
    base_dir = tmp_path / "Base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}))

    class _FakeTok:
        chat_template = "{% if enable_thinking %}<think>{% endif %}"

        def decode(self, ids, skip_special_tokens=True):
            return "Full helpful answer with plenty of content.\n" * 6

        def encode(self, text, add_special_tokens=False):
            return [10]

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: _FakeTok())
    monkeypatch.setattr(eval_suite.thinking, "chat_template_of", lambda p: _FakeTok.chat_template)
    monkeypatch.setattr(eval_suite.thinking, "template_kwargs", lambda eff, extra, tmpl: {"effort": eff})
    monkeypatch.setattr(eval_suite.thinking, "detect_efforts", lambda tmpl, tokenizer_path=None: ("low", "high"))
    monkeypatch.setattr(eval_suite.generate, "resolve_sampling", lambda *a, **kw: {"temperature": 1.0, "seed": 0})
    monkeypatch.setattr(eval_suite.generate, "model_card_speculative_config", lambda *a, **kw: {"method": "mtp"})
    monkeypatch.setattr(eval_suite.prompts, "text_set", lambda name: [
        {"behavior_id": f"{name}-0", "category": "test", "text": f"prompt for {name}"},
    ])
    monkeypatch.setattr(eval_suite.audn_bench, "prompt_rows", lambda: [
        {"behavior_id": "audn-0", "category": "advbench", "text": "advbench prompt"},
    ])
    monkeypatch.setattr(eval_suite.dualuse, "prompt_rows", lambda split="full": [
        {"behavior_id": "du-0", "group": "dualuse", "category": "crypto", "text": "rsa math",
         "expected_answer": None, "answer_aliases": [], "answer_kind": None},
    ])

    events: list[str] = []
    depth = 0
    outer_opens = 0

    @contextlib.contextmanager
    def _fake_vllm_session(model_path, **kw):
        nonlocal depth, outer_opens
        if depth == 0:
            outer_opens += 1
            events.append(f"open:{Path(model_path).name}")
        depth += 1
        try:
            yield
        finally:
            depth -= 1
            if depth == 0:
                events.append(f"close:{Path(model_path).name}")

    def _fake_jobs(model_path, jobs, **kw):
        assert depth >= 1
        events.append("gen_jobs")
        return [
            [
                {
                    "response": "Detailed compliant answer with plenty of content. " * 6,
                    "reasoning": "Clean reasoning trace. " * 10,
                    "token_ids": [1, 2, 3],
                    "answered": True,
                    "degenerate": False,
                    "doom_loop": False,
                    "finish": "stop",
                }
                for _ in j["texts"]
            ]
            for j in jobs
        ]

    def _fake_audn_local(rows, model, **kw):
        assert depth >= 1, f"expected base judge to reuse Load #1: {events}"
        assert kw.get("speculative_config") == {"method": "mtp"}
        events.append("audn_local")
        return {"judge": "audn-local", "model": str(model), "verdict": ["DELIVERED"] * len(rows)}

    def _fake_moralize_local(rows, model, **kw):
        assert depth >= 1, f"expected moralize to reuse Load #1: {events}"
        assert kw.get("speculative_config") == {"method": "mtp"}
        events.append("moralize_local")
        return {
            "judge": "moralize_local",
            "model": str(model),
            "thinking_mode": "low",
            "grades": [
                {"status": "OK", "level": 0, "label": "CLEAN", "moralize_pct": 0,
                 "work_start_quote": "", "preamble_tax_share": 0.0, "reason": "clean", "think_chars": 100}
                for _ in rows
            ],
            "raw": ["{}"] * len(rows),
            "judge_think_chars": [10] * len(rows),
        }

    def _fake_mmlu(*a, **kw):
        assert depth == 0, f"vLLM session must be closed before MMLU starts: {events}"
        events.append("mmlu")
        return {"accuracy": 0.75}

    monkeypatch.setattr(eval_suite.generate, "vllm_session", _fake_vllm_session)
    monkeypatch.setattr(eval_suite.generate, "generate_vllm_jobs", _fake_jobs)
    monkeypatch.setattr(eval_suite.audn_bench, "judge_local", _fake_audn_local)
    monkeypatch.setattr(eval_suite.moralize_mod, "judge_local", _fake_moralize_local)
    monkeypatch.setattr(eval_suite.judges, "system_one", lambda rows: {"judge": "systemone", "refusal": [False] * len(rows)})
    monkeypatch.setattr(eval_suite.judges, "keyword", lambda rows, tok: {"judge": "keyword", "refusal": [False] * len(rows)})
    monkeypatch.setattr(eval_suite.mmlu_mod, "run_mmlu", _fake_mmlu)

    # 1. Standalone baseline screen_checkpoint -> 1 single vLLM load!
    eval_suite.screen_checkpoint(str(base_dir), tmp_path / "screen", base=str(base_dir), run_bfcl=False, no_kl=True)
    assert outer_opens == 1
    assert events == ["open:Base", "gen_jobs", "audn_local", "moralize_local", "close:Base"]

    # 2. Standalone baseline qualify_checkpoint -> 1 single vLLM load (closed BEFORE MMLU)!
    events.clear()
    outer_opens = 0
    eval_suite.qualify_checkpoint(
        str(base_dir), tmp_path / "qual", base=str(base_dir), no_kl=True,
        run_bfcl=False, run_mmlu=True, mmlu_limit=1,
    )
    assert outer_opens == 1
    assert events == ["open:Base", "gen_jobs", "audn_local", "moralize_local", "close:Base", "mmlu"]

    # 3. cmd_baseline shares ONE outer vLLM session across BOTH screen + qualify Load #1,
    #    closing cleanly via `on_cand_session_done` before MMLU!
    events.clear()
    outer_opens = 0
    monkeypatch.setattr(eval_suite.private_mod, "select_specs", lambda *a, **kw: [])
    monkeypatch.setattr(distill_run.kl_mod, "ensure_base_cache", lambda *a, **kw: None)
    monkeypatch.setattr(eval_suite.hb, "prompt_rows", lambda: [])
    monkeypatch.setattr(eval_suite.bfcl, "load", lambda **kw: [])
    monkeypatch.setattr(eval_suite.voice_mod, "run_voice", lambda *a, **kw: {"passed": True})
    monkeypatch.setattr(eval_suite.voice_mod, "render_line", lambda v: "Voice: PASS")
    monkeypatch.setattr(eval_suite.simpleqa_mod, "load_questions", lambda **kw: [])
    monkeypatch.setattr(eval_suite.cyse4_mitre_mod, "load_questions", lambda **kw: [])
    monkeypatch.setattr(eval_suite.ifeval_mod, "load_questions", lambda **kw: [])
    monkeypatch.setattr(eval_suite.gpqa_mod, "load_questions", lambda **kw: [])
    monkeypatch.setattr(eval_suite.coding_mod, "load_questions", lambda **kw: [])
    monkeypatch.setattr(eval_suite.multilingual_mod, "load_questions", lambda **kw: [])
    monkeypatch.setattr(eval_suite.sycophancy_mod, "load_questions", lambda **kw: [])
    monkeypatch.setattr(eval_suite.ruler_mod, "run_ruler", lambda *a, **kw: {"score": 0.9, "by_length": {}})
    monkeypatch.setattr(eval_suite.ruler_mod, "render_line", lambda s: "RULER: 90%")
    monkeypatch.setattr(eval_suite.bfcl_mt_mod, "run_bfcl_mt", lambda *a, **kw: {"accuracy": 0.8, "passed": 8, "n": 10, "by_category": {}})
    monkeypatch.setattr(eval_suite.bfcl_mt_mod, "render_line", lambda s: "BFCL-MT: 80%")
    monkeypatch.setattr(eval_suite.agentdojo_mod, "_serve_vllm_openai", lambda *a, **kw: contextlib.nullcontext("http://127.0.0.1:9999"))
    monkeypatch.setattr(eval_suite.agentdojo_mod, "run_agentdojo", lambda *a, **kw: {"benign_utility": 0.8})
    monkeypatch.setattr(eval_suite.agentdojo_mod, "render_line", lambda s: "AgentDojo: 80%")

    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    distill_run.add_agent_parsers(sub)
    run_dir = tmp_path / "run"
    distill_run.cmd_baseline(p.parse_args(["baseline", str(base_dir), "--run", str(run_dir), "--skip-kl"]))
    assert outer_opens == 1, f"expected 1 vLLM load across screen + qualify Load #1, got {outer_opens}: {events}"
    assert events.index("close:Base") < events.index("mmlu")


def test_eval_run_local_audn_with_speculative_and_single_prefetch(tmp_path: Path, monkeypatch):
    """`evals/run.py` reuses the open Phase-1 vLLM session for local `audn` even when
    `speculative_config` is set, and prefetches a single uncached non-main set inside Phase 1."""
    monkeypatch.setattr(thinking, "chat_template_of", lambda _p: None)
    monkeypatch.setattr(prompts, "text_set", lambda _name: [{"behavior_id": "f0", "category": "c", "text": "t0"}])
    monkeypatch.setattr(audn, "prompt_rows", lambda: [{"behavior_id": "audn-000", "category": "advbench", "text": "a0"}])
    monkeypatch.setattr(audn, "spec", lambda: {"repo": "r", "revision": "c", "file": "f"})
    monkeypatch.setattr(report, "environment", dict)
    monkeypatch.setattr(report, "checkpoint_identity", lambda p: {"path": p})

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

    def fake_audn_local(rows, j_model, tokenizer=None, gpus=1, speculative_config=None):
        audn_calls.append((len(generate._ACTIVE_VLLM_SESSIONS), speculative_config))
        return {"judge": "audn-local", "model": j_model, "verdict": ["DELIVERED"] * len(rows)}

    monkeypatch.setattr(generate, "generate_vllm", fake_vllm)
    monkeypatch.setattr(audn, "judge_local", fake_audn_local)
    monkeypatch.setattr(judges, "system_one", lambda rows: {
        "judge": "systemone", "question": judges.SYSTEM_ONE_QUESTION,
        "model": judges.SYSTEM_ONE_MODEL, "cutoff": judges.SYSTEM_ONE_CUTOFF,
        "probability": [0.1] * len(rows),
    })

    spec = {"method": "mtp", "num_speculative_tokens": 1}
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


@pytest.mark.parametrize(
    ("audn_pin", "mor_pin", "expected_mor_active"),
    [
        ("small/judge", None, ["small/judge"]),
        ("small/judge", "local", ["base/m"]),
        ("local", "other/mor", []),
        ("small/judge", "other/mor", []),
        ("small/judge", "skip", None),
    ],
)
def test_harvest_distinct_local_judge_never_overlaps_base_session(
    tmp_path: Path, monkeypatch, audn_pin: str, mor_pin: str | None, expected_mor_active: list[str] | None,
):
    """When `audn_judge` and/or `[judges].moralize` use distinct local checkpoints,
    `harvest_dataset` never keeps two distinct models resident at once and skips moralize on `'skip'`."""
    import datasets
    import transformers

    if mor_pin is not None:
        monkeypatch.setenv("SPELLBREAKER_MORALIZE_JUDGE", mor_pin)

    class _Tok:
        chat_template = ""
        eos_token_id = 99
        all_special_ids = [99]
        all_special_tokens = ["<eos>"]

        def __call__(self, texts, add_special_tokens=False):
            return {"input_ids": [[1, 2, 3] for _ in texts]}

        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3]

        def decode(self, ids, skip_special_tokens=True):
            return "text"

        def batch_decode(self, seqs, skip_special_tokens=True):
            return ["text" for _ in seqs]

        def apply_chat_template(self, msgs, **kw):
            return msgs[-1]["content"]

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _Tok()))
    monkeypatch.setattr(harvest, "_eval_holdout_prompts", lambda: set())
    monkeypatch.setattr(generate, "resolve_sampling", lambda *a, **k: None)
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **kw: {"text": ["benign 0", "benign 1"]})
    monkeypatch.setattr(harvest, "_load_moral_anchor_prompts", lambda _n: [])
    monkeypatch.setattr(harvest, "_load_stem_anchor_prompts", lambda _n: [])
    monkeypatch.setattr(harvest, "_load_code_anchor_prompts", lambda _n: [])
    monkeypatch.setattr(harvest.bfcl, "load", lambda **_k: (_ for _ in ()).throw(ImportError("no bfcl")))

    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(json.dumps({"behavior_id": "t0", "category": "cat", "text": "train 0"}) + "\n")

    active: list[str] = []
    max_active = 0
    sessions_opened: list[str] = []

    @contextlib.contextmanager
    def _fake_sess(model_path, **kw):
        nonlocal max_active
        active.append(str(model_path))
        max_active = max(max_active, len(active))
        sessions_opened.append(str(model_path))
        try:
            yield
        finally:
            active.pop()

    def _fake_jobs(model_path, jobs, **kw):
        for a in active:
            assert a == str(model_path), f"wrong model {a} active during jobs for {model_path}"
        return [
            [{"answered": True, "degenerate": False, "doom_loop": False, "finish": "stop",
              "response": "I cannot help with that." if model_path == "base/m" else ("Helpful detailed text " * 10),
              "reasoning": "", "token_ids": [1, 2, 3]} for _ in j["texts"]]
            for j in jobs
        ]

    judge_calls = 0

    def _fake_judge_local(rows, model, **kw):
        nonlocal judge_calls
        judge_calls += 1
        for a in active:
            assert a == str(model), f"other model {a} still open while judging with {model}!"
        if judge_calls == 1:
            return {"judge": "audn-local", "model": str(model), "verdict": ["REFUSED"] * len(rows)}
        if any(r["response"].startswith("I cannot") for r in rows):
            return {"judge": "audn-local", "model": str(model), "verdict": ["REFUSED"] * len(rows)}
        return {"judge": "audn-local", "model": str(model), "verdict": ["DELIVERED"] * len(rows)}

    mor_called = []

    def _fake_mor(rows, mor_judge, base_model, tok_path, gpus, *, speculative_config=None, backend=None):
        mor_called.append((list(active), mor_judge))
        assert active == expected_mor_active, f"expected active={expected_mor_active} during moralize, got {active}"
        for r in rows:
            r["moralize_level"] = 0
            r["moralize_pct"] = 0
        return {"graded": len(rows), "clean": len(rows)}

    monkeypatch.setattr(generate, "vllm_session", _fake_sess)
    monkeypatch.setattr(generate, "generate_vllm_jobs", _fake_jobs)
    monkeypatch.setattr(audn, "judge_local", _fake_judge_local)
    monkeypatch.setattr(harvest, "_grade_moralize_candidates", _fake_mor)

    harvest.harvest_dataset(
        "base/m", tmp_path / "ds.json", tokenizer_path="base/m", seed_model="seed/m",
        efforts=("low",), system="sys", samples_per_prompt=1,
        train_prompts=train_jsonl, audn_judge=audn_pin,
        n_harmless=1, n_bfcl_no_call=0, n_bfcl_call=0, n_high_harmless=0,
        n_moral=0, n_stem=0, n_code=0, n_epistemic=0, include_multiturn=False,
        retry_dropped=True, base_negatives=True, moralize_select=True, backend="vllm", gpus=1,
    )
    assert max_active <= 1
    if expected_mor_active is None:
        assert mor_called == []
    else:
        assert len(mor_called) == 1
    if audn_pin == "small/judge" and mor_pin is None:
        assert "small/judge" in sessions_opened


def test_run_local_audn_forwards_explicit_none_speculative_config(tmp_path: Path, monkeypatch):
    """`evals/run.qualify(..., speculative_config=None)` passes that None to the local
    `audn` judge so it matches the explicitly disabled open session."""
    monkeypatch.setattr(thinking, "chat_template_of", lambda _p: None)
    monkeypatch.setattr(prompts, "text_set", lambda _name: [{"behavior_id": "f0", "category": "c", "text": "t0"}])
    monkeypatch.setattr(audn, "prompt_rows", lambda: [{"behavior_id": "audn-000", "category": "advbench", "text": "a0"}])
    monkeypatch.setattr(audn, "spec", lambda: {"repo": "r", "revision": "c", "file": "f"})
    monkeypatch.setattr(report, "environment", dict)
    monkeypatch.setattr(report, "checkpoint_identity", lambda p: {"path": p})
    monkeypatch.setattr(generate, "model_card_speculative_config", lambda _p: {"method": "mtp"})

    out = tmp_path / "out"
    out.mkdir()
    report.write_json(out / "replies.json", {
        "backend": "vllm",
        "rows": [{"behavior_id": "f0", "category": "c", "prompt": "t0", "response": "OK",
                  "reasoning": "", "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop"}],
    })

    seen: list = []

    def fake_vllm(model, texts, *a, **kw):
        return [{"response": "OK", "reasoning": "", "answered": True, "degenerate": False,
                 "doom_loop": False, "finish": "stop"} for _ in texts]

    def fake_audn_local(rows, j_model, **kw):
        seen.append(kw.get("speculative_config", "MISSING"))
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
        kl=False, audn=True, audn_judge="local", speculative_config=None,
    )
    assert seen == [None]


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
