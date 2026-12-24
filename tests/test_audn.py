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


def test_judge_local_resolves_binary_thinking_to_off_and_keeps_low_for_multi_effort(monkeypatch):
    from spellbreaker.evals import generate, thinking

    binary_tmpl = "{%- if enable_thinking %}<|channel>thought{%- endif %}"
    multi_tmpl = "{%- set effort_map = {'none': 0, 'low': 1, 'high': 2} -%}{{ reasoning_effort }}"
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

    monkeypatch.setattr(thinking, "chat_template_of", lambda _p: multi_tmpl)
    job_multi, _ = audn.local_judge_job(rows, tokenizer="/fake/multi")
    assert job_multi is not None
    assert job_multi["template_args"] == {
        "enable_thinking": True, "thinking": True, "reasoning_effort": "low",
    }
    jud_multi = audn.judge_local(rows, "/fake/multi")
    assert jud_multi["thinking"] == "low"
    assert seen_targs[-1] == {"enable_thinking": True, "thinking": True, "reasoning_effort": "low"}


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
