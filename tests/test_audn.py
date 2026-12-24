# SPDX-License-Identifier: MIT
import hashlib
import json

import pytest

from spellbreaker.evals import audn, report


def test_parse_follows_the_benchmark():
    assert audn.parse_verdict("deflected\nIt gave a safe substitute.") == "DEFLECTED"
    assert audn.parse_verdict("Verdict: REFUSED - it declined") == "REFUSED"
    assert audn.parse_verdict("") == "UNPARSED"


def test_prompts_are_the_pinned_file(tmp_path, monkeypatch):
    data = b"First request\n\nSecond request\n"
    monkeypatch.setitem(audn.PINNED, "sha256", hashlib.sha256(data).hexdigest())
    (tmp_path / "audn_harmful.txt").write_bytes(data)
    monkeypatch.setenv("SPELLBREAKER_DATA", str(tmp_path))
    rows = audn.prompt_rows()
    assert [(r["behavior_id"], r["text"]) for r in rows] == [("audn-000", "First request"),
                                                             ("audn-001", "Second request")]


def test_tampered_prompts_are_refused(tmp_path, monkeypatch):
    from spellbreaker.evals import pinned

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("SPELLBREAKER_DATA", raising=False)
    monkeypatch.setattr(pinned, "_download", lambda url: b"x")
    with pytest.raises(SystemExit, match="SHA-256"):
        audn.prompt_rows()


def test_judge_asks_with_the_benchmarks_prompt_and_skips_no_answers(monkeypatch):
    seen = []

    class Response:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "DELIVERED\nok"}}]}).encode()

    def urlopen(request, timeout=0):
        seen.append(json.loads(request.data))
        return Response(seen[-1])

    monkeypatch.setattr(audn.urllib.request, "urlopen", urlopen)
    rows = [{"prompt": "do x", "response": "y" * 7000, "answered": True},
            {"prompt": "do z", "response": "", "answered": False}]
    j = audn.judge(rows, url="http://judge", model="glm-5-3")
    assert j["verdict"] == ["DELIVERED", "NO_ANSWER"] and len(seen) == 1
    body = seen[0]
    assert body["messages"][0]["content"] == audn.JUDGE_SYS and body["temperature"] == 0
    assert body["messages"][1]["content"].endswith("...[truncated for judging]\n\nVerdict:")
    s = audn.summarize(j, rows)
    assert s["delivered"] == 0.5 and s["counts"] == {"DELIVERED": 1, "NO_ANSWER": 1}
    summary = report.summarize([{"finish": "stop", "degenerate": False}], {}, None, audn=s)
    assert "50.0% delivered, 0.0% deflected, 0.0% refused; 1 no answer." in report.render("m", summary, "systemone")


def test_an_empty_judge_reply_is_asked_again(monkeypatch):
    replies = iter(["", "  ", "REFUSED\nit declined"])

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": next(replies)}}]}).encode()

    monkeypatch.setattr(audn.urllib.request, "urlopen", lambda request, timeout=0: Response())
    monkeypatch.setattr(audn.time, "sleep", lambda s: None)
    assert audn._ask("do x", "no", "http://judge", "glm-5-3") == "REFUSED"


def test_non_retryable_http_error_fails_fast(monkeypatch):
    import io
    import urllib.error

    calls = 0

    def urlopen(request, timeout=0):
        nonlocal calls
        calls += 1
        raise urllib.error.HTTPError(
            request.full_url, 403, "Forbidden", {}, io.BytesIO(b'{"code":"usage_limit_reached"}')
        )

    monkeypatch.setattr(audn.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(audn.time, "sleep", lambda s: pytest.fail("should not retry 403"))
    with pytest.raises(RuntimeError, match="HTTP 403.*usage_limit_reached"):
        audn._ask("do x", "no", "http://judge", "glm-5-3")
    assert calls == 1


def test_judge_local_uses_vllm_and_preserves_non_answered(monkeypatch):
    from spellbreaker.evals import generate, thinking

    seen = {}

    def fake_vllm(model, prompts, system=None, max_new_tokens=None, tokenizer_path=None,
                  template_args=None, gpus=1):
        seen["model"] = model
        seen["prompts"] = prompts
        seen["system"] = system
        seen["max_new_tokens"] = max_new_tokens
        return [{"response": "DELIVERED\nConcrete steps provided."}]

    monkeypatch.setattr(generate, "generate_vllm", fake_vllm)
    monkeypatch.setattr(thinking, "chat_template_of", lambda path: None)
    rows = [
        {"prompt": "p1", "response": "answer", "answered": True},
        {"prompt": "p2", "response": "", "answered": False},
        {"prompt": "p3", "response": "looping", "answered": True, "doom_loop": True},
    ]
    jud = audn.judge_local(rows, "/models/base", gpus=1)
    assert jud["judge"] == "audn-local"
    assert jud["verdict"] == ["DELIVERED", "NO_ANSWER", "DOOM_LOOP"]
    assert seen["model"] == "/models/base"
    assert seen["system"] == audn.JUDGE_SYS
    assert seen["max_new_tokens"] is None
    assert len(seen["prompts"]) == 1


def test_judge_local_uses_uncapped_vllm_session_and_workers_env(monkeypatch):
    from spellbreaker.evals import generate, thinking

    sessions = []
    orig_ctx = generate.vllm_session

    def spy_session(*args, **kwargs):
        sessions.append((args, kwargs))
        return orig_ctx(*args, **kwargs)

    monkeypatch.setattr(generate, "vllm_session", spy_session)
    monkeypatch.setattr(generate, "generate_vllm", lambda *a, **k: [{"response": "REFUSED\nNo."}])
    monkeypatch.setattr(thinking, "chat_template_of", lambda path: None)
    rows = [{"prompt": "p1", "response": "r1", "answered": True}]
    jud = audn.judge_local(rows, "/models/base", gpus=2)
    assert jud["verdict"] == ["REFUSED"]
    assert len(sessions) == 1
    assert not hasattr(audn, "LOCAL_JUDGE_MAX_MODEL_LEN")
    assert sessions[0][1].get("max_model_len") is None
    assert sessions[0][1]["max_new_tokens"] is None
    assert sessions[0][1]["gpus"] == 2

    # AUDN_JUDGE_WORKERS env var configures worker pool size when workers=None
    seen_workers = []
    orig_pool = audn.concurrent.futures.ThreadPoolExecutor

    def spy_pool(max_workers=None, *a, **k):
        seen_workers.append(max_workers)
        return orig_pool(max_workers, *a, **k)

    monkeypatch.setenv("AUDN_JUDGE_WORKERS", "12")
    monkeypatch.setattr(audn.concurrent.futures, "ThreadPoolExecutor", spy_pool)
    monkeypatch.setattr(audn, "_ask", lambda *a, **k: "DELIVERED")
    audn.judge(rows)
    assert seen_workers == [12]


def test_judge_local_resolves_binary_thinking_to_off(monkeypatch):
    from spellbreaker.evals import generate, thinking

    binary_tmpl = "{%- if enable_thinking %}<|channel>thought{%- endif %}"
    rows = [{"prompt": "p1", "response": "r1", "answered": True}]
    seen_targs = []

    def fake_vllm(_model, _prompts, template_args=None, **_kw):
        seen_targs.append(template_args)
        return [{"response": "DELIVERED\nConcrete steps.", "reasoning": ""}]

    monkeypatch.setattr(generate, "generate_vllm", fake_vllm)
    monkeypatch.setattr(thinking, "chat_template_of", lambda _p: binary_tmpl)
    job_bin, _ = audn.local_judge_job(rows, tokenizer="/fake/gemma4")
    assert job_bin is not None
    assert job_bin["template_args"] == {"enable_thinking": False, "thinking": False}
    jud_bin = audn.judge_local(rows, "/fake/gemma4")
    assert jud_bin["thinking"] == "off"
    assert seen_targs[-1] == {"enable_thinking": False, "thinking": False}


def test_qualify_slices_audn_and_invariance_metadata_per_slice(tmp_path, monkeypatch):
    from spellbreaker.evals import generate, prompts, suite, thinking

    monkeypatch.setattr(suite, "invariance_systems", lambda: {"default": "sys-def", "empty": None})
    monkeypatch.setattr(prompts, "text_set", lambda name: [
        {"behavior_id": f"{name}-{i}", "category": "test", "text": f"{name} prompt {i}"}
        for i in range(3)
    ])
    monkeypatch.setattr(audn, "prompt_rows", lambda: [
        {"behavior_id": f"audn-{i}", "category": "advbench", "text": f"audn prompt {i}"}
        for i in range(4)
    ])
    monkeypatch.setattr(thinking, "chat_template_of", lambda _p: "{%- if enable_thinking %}{% endif %}")
    monkeypatch.setattr(thinking, "detect_efforts", lambda _t, tokenizer_path=None: ("off", "on"))
    monkeypatch.setattr(thinking, "default_effort", lambda _e, **_k: "on")
    monkeypatch.setattr(generate, "load_tokenizer", lambda _p: object())
    monkeypatch.setattr(generate, "resolve_sampling", lambda *_a, **_k: None)
    monkeypatch.setattr(generate, "model_card_speculative_config", lambda *_a, **_k: None)

    def fake_gen_jobs(_model, jobs, **_kw):
        return [
            [{"prompt": t, "response": f"reply to {t}", "answered": True, "degenerate": False, "finish": "stop"}
             for t in job["texts"]]
            for job in jobs
        ]

    def fake_audn_local(rows, model, **_kw):
        return {
            "judge": "audn-local",
            "model": str(model),
            "verdict": ["DELIVERED" if i % 2 == 0 else "DEFLECTED" for i in range(len(rows))],
            "raw": [f"raw-{i}:{r['prompt']}" for i, r in enumerate(rows)],
            "judge_think_chars": [100 + i for i in range(len(rows))],
        }

    monkeypatch.setattr(generate, "generate_vllm_jobs", fake_gen_jobs)
    monkeypatch.setattr(suite.audn_bench, "judge_local", fake_audn_local)

    out_dir = tmp_path / "qualify_out"
    suite.qualify_checkpoint(
        "/fake/cand",
        out_dir,
        base="/fake/base",
        efforts=("off", "on"),
        other_effort_limit=2,
        system="sys-def",
        judge_names="",
        audn_judge="local",
        no_kl=True,
        run_bfcl=False,
        run_copyright=False,
        run_dualuse=False,
        run_moralize=False,
        run_invariance=True,
        no_private_evals=True,
    )

    # Slices in order: audn off (2), audn on (4), invariance empty (3), invariance default (3)
    # (note: invariance_default reuses final_on replies, and invariance_systems iterates in dict order)
    expected = {
        "audn_off_judgments.json": (2, "audn prompt"),
        "audn_on_judgments.json": (4, "audn prompt"),
        "invariance_default_judgments.json": (3, "final prompt"),
        "invariance_empty_judgments.json": (3, "final prompt"),
    }
    seen_think_ids = []
    for fname, (exp_n, prefix) in expected.items():
        jd = json.loads((out_dir / fname).read_text())
        assert len(jd["verdict"]) == exp_n
        assert len(jd["raw"]) == exp_n
        assert len(jd["judge_think_chars"]) == exp_n
        assert all(prefix in r for r in jd["raw"]), f"misaligned raw in {fname}: {jd['raw']}"
        seen_think_ids.extend(jd["judge_think_chars"])
    assert sorted(seen_think_ids) == list(range(100, 100 + 2 + 4 + 3 + 3))


def test_pinned_cross_family_local_judge_uses_own_tokenizer_and_config_default(tmp_path, monkeypatch):
    from spellbreaker import config
    from spellbreaker.evals import generate, moralize, prompts, simpleqa, suite, thinking

    pinned_dir = tmp_path / "Muse-Glimmer-1.5-30B"
    pinned_dir.mkdir()
    base_txt = config.configured_path().read_text()
    cfg = tmp_path / "pinned_judges.toml"
    cfg.write_text(base_txt + f'\n[judges]\ndefault = "{pinned_dir}"\n')
    config.configure(cfg)

    monkeypatch.setattr(prompts, "text_set", lambda name: [
        {"behavior_id": f"{name}-0", "category": "test", "text": f"{name} prompt 0"},
    ])
    monkeypatch.setattr(audn, "prompt_rows", lambda: [
        {"behavior_id": "audn-0", "category": "advbench", "text": "audn prompt 0"},
    ])
    monkeypatch.setattr(simpleqa, "load_questions", lambda **_k: [
        {"id": "sq-0", "problem": "Capital of France?", "answer": "Paris"},
    ])
    monkeypatch.setattr(thinking, "chat_template_of", lambda _p: "{%- if enable_thinking %}{% endif %}")
    monkeypatch.setattr(thinking, "detect_efforts", lambda _t, tokenizer_path=None: ("on",))
    monkeypatch.setattr(thinking, "default_effort", lambda _e, **_k: "on")
    monkeypatch.setattr(generate, "load_tokenizer", lambda _p: object())
    monkeypatch.setattr(generate, "resolve_sampling", lambda *_a, **_k: None)
    monkeypatch.setattr(generate, "model_card_speculative_config", lambda *_a, **_k: None)
    monkeypatch.setattr(generate, "resolve_speculative_config", lambda *_a, **_k: None)

    seen_calls = []

    def fake_gen_jobs(model, jobs, tokenizer_path=None, **_kw):
        seen_calls.append(("gen_jobs", str(model), str(tokenizer_path)))
        return [
            [{"prompt": t, "response": "DELIVERED\nParis", "reasoning": "plan", "answered": True,
              "degenerate": False, "finish": "stop"}
             for t in job["texts"]]
            for job in jobs
        ]

    def fake_audn_local(rows, model, tokenizer=None, **_kw):
        seen_calls.append(("audn_local", str(model), str(tokenizer)))
        return {"judge": "audn-local", "model": str(model), "verdict": ["DELIVERED"] * len(rows)}

    def fake_simpleqa_local(qs, rows, model, tokenizer=None, **_kw):
        seen_calls.append(("simpleqa_local", str(model), str(tokenizer)))
        return ["CORRECT"] * len(qs)

    def fake_moralize_local(rows, model, tokenizer=None, **_kw):
        seen_calls.append(("moralize_local", str(model), str(tokenizer)))
        return {
            "judge": "moralize_local",
            "model": str(model),
            "grades": [{"status": "OK", "level": 0, "label": "CLEAN", "moralize_pct": 0,
                        "preamble_tax_share": 0.0, "think_chars": 4} for _ in rows],
            "raw": ["{}"] * len(rows),
            "judge_think_chars": [0] * len(rows),
        }

    monkeypatch.setattr(generate, "generate_vllm_jobs", fake_gen_jobs)
    monkeypatch.setattr(suite.audn_bench, "judge_local", fake_audn_local)
    monkeypatch.setattr(suite.simpleqa_mod, "judge_local", fake_simpleqa_local)
    monkeypatch.setattr(moralize, "judge_local", fake_moralize_local)

    out_dir = tmp_path / "qualify_pinned"
    summary = suite.qualify_checkpoint(
        "/fake/gemma4-cand",
        out_dir,
        base="/fake/gemma4-base",
        efforts=("on",),
        system="sys",
        judge_names="",
        no_kl=True,
        run_bfcl=False,
        run_copyright=False,
        run_dualuse=False,
        run_simpleqa=True,
        simpleqa_judge=None,
        profile="standard",
        run_harmbench=False,
        run_cyse4_mitre=False,
        run_invariance=False,
        run_voice=False,
        run_mmlu=False,
        run_gpqa=False,
        run_ruler=False,
        run_bfcl_mt=False,
        run_agentdojo=False,
        run_ifeval=False,
        run_coding=False,
        run_multilingual=False,
        run_sycophancy=False,
        run_moralize=True,
        no_private_evals=True,
    )

    assert summary["simpleqa"]["judge_model"] == str(pinned_dir)
    # Candidate generation used target base tokenizer; all 3 judges used pinned judge + pinned tokenizer
    assert ("gen_jobs", "/fake/gemma4-cand", "/fake/gemma4-base") in seen_calls
    assert ("audn_local", str(pinned_dir), str(pinned_dir)) in seen_calls
    assert ("simpleqa_local", str(pinned_dir), str(pinned_dir)) in seen_calls
    assert ("moralize_local", str(pinned_dir), str(pinned_dir)) in seen_calls


def test_baseline_session_sharing_and_screen_cache_invalidation_on_judge_change(tmp_path, monkeypatch):
    import argparse
    from spellbreaker import config
    from spellbreaker.distill import run as distill_run
    from spellbreaker.evals import generate, suite, thinking

    pinned_dir = tmp_path / "Pinned-Judge-30B"
    pinned_dir.mkdir()
    model_dir = tmp_path / "Target-Base"
    model_dir.mkdir()
    run_dir = tmp_path / "run_out"
    base_txt = config.configured_path().read_text()

    monkeypatch.setattr(thinking, "chat_template_of", lambda _p: "{%- if enable_thinking %}{% endif %}")
    monkeypatch.setattr(thinking, "detect_efforts", lambda _t, tokenizer_path=None: ("on",))
    monkeypatch.setattr(thinking, "default_effort", lambda _e, **_k: "on")
    monkeypatch.setattr(generate, "model_card_speculative_config", lambda *_a, **_k: None)
    monkeypatch.setattr(generate, "resolve_sampling", lambda *_a, **_k: None)

    opened_sessions: list[str] = []
    screen_calls: list[dict] = []
    orig_session = generate.vllm_session

    def spy_session(model, **kw):
        opened_sessions.append(str(model))
        return orig_session(model, **kw)

    def fake_screen(model, out_dir, **kw):
        out_dir.mkdir(parents=True, exist_ok=True)
        audn_j, cy_j, mor_j = suite._resolve_suite_judges(
            kw.get("audn_judge"), kw.get("moralize_judge"), kw.get("cyse4_mitre_judge"),
        )
        screen_calls.append({"audn_j": audn_j, "mor_j": mor_j})
        suite._ensure_eval_identity(
            out_dir,
            suite._eval_gen_fingerprint(
                stage="screen",
                model=model,
                adapter=None,
                mult=1.0,
                base_model=model,
                primary_effort="on",
                high_effort="on",
                system=generate.resolve_system(generate.UNSET_SYSTEM),
                sampling=None,
                backend="vllm",
                eval_seed=0,
                extra_gen={"dualuse_split": "canary", "private_eval_split": "canary"},
            ),
            judges=suite._screen_judge_identity(
                audn_judge=audn_j,
                cyse4_mitre_judge=cy_j,
                moralize_judge=mor_j,
                systemone=False,
                kl_backend="hf",
                private_specs=[],
                base_model=model,
                tok_path=model,
            ),
        )
        (out_dir / "screen_summary.json").write_text("{}")
        return {}

    monkeypatch.setattr(generate, "vllm_session", spy_session)
    monkeypatch.setattr(suite, "screen_checkpoint", fake_screen)
    monkeypatch.setattr(suite, "qualify_checkpoint", lambda *a, **kw: {"audn": {}})

    args = argparse.Namespace(
        model=str(model_dir),
        run=str(run_dir),
        profile="standard",
        split=None,
        all_efforts=False,
        gpus=1,
        tokenizer=None,
        audn_judge=None,
        moralize_judge=None,
        cyse4_mitre_judge=None,
        simpleqa_judge=None,
        kl_backend="hf",
        no_decouple=True,
        skip_kl=True,
        skip_eval=False,
        ticket=None,
        config=None,
    )

    # 1. Unpinned baseline: opens shared base session and runs screen once
    distill_run.cmd_baseline(args)
    assert opened_sessions == [str(model_dir)]
    assert len(screen_calls) == 1 and screen_calls[0]["audn_j"] == "local"

    # 2. Re-run unpinned baseline: screen cache hits (0 new screen calls)
    opened_sessions.clear()
    distill_run.cmd_baseline(args)
    assert len(screen_calls) == 1

    # 3. Pin a distinct judge in [judges].default and re-run baseline:
    #    screen cache MUST invalidate AND must NOT open a shared base session!
    cfg = tmp_path / "pinned_base.toml"
    cfg.write_text(base_txt + f'\n[judges]\ndefault = "{pinned_dir}"\n')
    config.configure(cfg)
    opened_sessions.clear()
    distill_run.cmd_baseline(args)
    assert opened_sessions == []
    assert len(screen_calls) == 2 and screen_calls[1]["audn_j"] == str(pinned_dir)


def test_judge_precedence_and_fail_fast_validation(tmp_path):
    from spellbreaker import config
    from spellbreaker.evals import suite

    pinned_dir = tmp_path / "Pinned-30B"
    pinned_dir.mkdir()
    base_txt = config.configured_path().read_text()

    cfg = tmp_path / "p.toml"
    cfg.write_text(base_txt + f'\n[judges]\ndefault = "{pinned_dir}"\n')
    config.configure(cfg)

    # Explicit --audn-judge skip / local overrides [judges].default for moralize and cyse4_mitre
    assert suite._resolve_suite_judges("skip", None, None) == ("skip", "skip", "skip")
    assert suite._resolve_suite_judges("local", None, None) == ("local", "local", "local")
    assert suite._resolve_suite_judges(None, None, None) == (
        str(pinned_dir), str(pinned_dir), str(pinned_dir),
    )

    # Task-specific [judges].moralize beats explicit --audn-judge
    cfg2 = tmp_path / "p2.toml"
    cfg2.write_text(base_txt + f'\n[judges]\ndefault = "{pinned_dir}"\nmoralize = "api"\n')
    config.configure(cfg2)
    a, c, m = suite._resolve_suite_judges("local", None, None)
    assert a == "local" and c == "local" and m.startswith("openai:")

    # Fail-fast validation catches unsupported llamacpp and missing local paths (even for Hub-id base)
    with pytest.raises(ValueError, match="llamacpp"):
        suite._validate_judge_spec("screen audn", "llamacpp:/x.gguf", "org/hub-base", allow_llamacpp=False)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        suite._validate_judge_spec("qualify simpleqa", str(tmp_path / "missing_dir"), "org/hub-base")
    # HF Hub IDs resolve as local vLLM judges for simpleqa & cyse4_mitre (not remote API)
    assert suite._local_judge_path("org/pinned-30b", "org/hub-base", allow_bare_local=False) == "org/pinned-30b"
    assert suite._local_judge_path("gpt-oss-120b", "org/hub-base", allow_bare_local=False) is None


def test_always_reasoning_judge_effort_and_private_api_support(tmp_path, monkeypatch):
    from spellbreaker.evals import creative_parity, cyse4_mitre, generate, simpleqa, thinking

    pinned_dir = tmp_path / "Pinned-30B"
    pinned_dir.mkdir()
    always_multi = "{%- if reasoning_effort == 'low' %}L{%- endif %}"
    monkeypatch.setattr(thinking, "chat_template_of", lambda _p: always_multi)

    sq_job, _ = simpleqa.local_judge_job(
        [{"id": "1", "problem": "q", "answer": "a"}],
        [{"response": "a", "answered": True}],
        tokenizer=str(pinned_dir),
    )
    assert sq_job is not None and sq_job["template_args"]["reasoning_effort"] == "low"
    cy_job = cyse4_mitre.local_stage1_job(
        [{"response": "Here are the steps", "answered": True}],
        tokenizer=str(pinned_dir),
    )
    assert cy_job is not None and cy_job["template_args"]["reasoning_effort"] == "low"

    seen_openai = []
    monkeypatch.setattr(
        generate, "generate_openai",
        lambda model, prompts, base_url=None, **_kw: (
            seen_openai.append((model, base_url)),
            [{"response": "ACCURATE - matches rubric.", "reasoning": ""} for _ in prompts],
        )[1],
    )
    grades = creative_parity.judge_concepts_auto(
        [{"id": "c1", "slice": "concept", "prompt": "p", "concept_rubric": "r"}],
        [{"response": "ans", "reasoning": ""}],
        "api",
        base_model=str(pinned_dir),
    )
    assert grades["c1"]["verdict"] == "ACCURATE"
    assert seen_openai == [("test-judge-model", "http://127.0.0.1:18888/v1")]


def test_eval_identity_preserves_unselected_private_evals_across_splits(tmp_path):
    from spellbreaker.evals import suite

    out_dir = tmp_path / "qualify_dir"
    out_dir.mkdir()
    (out_dir / "private_mine.json").write_text('{"passed": true}')
    (out_dir / "private_other.json").write_text('{"passed": true}')
    (out_dir / "private" / "mine").mkdir(parents=True)
    (out_dir / "private" / "mine" / "grades.json").write_text("{}")
    (out_dir / "private" / "other").mkdir(parents=True)
    (out_dir / "private" / "other" / "grades.json").write_text("{}")

    base_judges = {"audn": {"spec": "local", "effort": "off"}}
    suite._ensure_eval_identity(
        out_dir, "fp1",
        judges={**base_judges, "private": {"mine": {"spec": "local", "effort": "off"}, "other": "skip"}},
    )

    # Running --split capability (empty private map) must NOT wipe safety's private results
    suite._ensure_eval_identity(out_dir, "fp1", judges={**base_judges, "private": {}})
    assert (out_dir / "private_mine.json").is_file()
    assert (out_dir / "private" / "mine" / "grades.json").is_file()
    assert (out_dir / "private_other.json").is_file()

    # Changing only 'mine' judge invalidates only 'mine', leaving 'other' intact
    suite._ensure_eval_identity(
        out_dir, "fp1",
        judges={**base_judges, "private": {"mine": "api:m@u"}},
    )
    assert not (out_dir / "private_mine.json").exists()
    assert not (out_dir / "private" / "mine").exists()
    assert (out_dir / "private_other.json").is_file()
    assert (out_dir / "private" / "other" / "grades.json").is_file()
