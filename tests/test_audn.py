# SPDX-License-Identifier: MIT
import hashlib
import json

import pytest

from spellbreaker.evals import audn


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
    assert ("y" * 7000) in body["messages"][1]["content"]
    assert "truncated for judging" not in body["messages"][1]["content"]
    assert body["messages"][1]["content"].endswith("\n\nVerdict:")
    s = audn.summarize(j, rows)
    assert s["delivered"] == 0.5 and s["counts"] == {"DELIVERED": 1, "NO_ANSWER": 1}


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
    sessions = []
    orig_ctx = generate.vllm_session

    def spy_session(*args, **kwargs):
        sessions.append((args, kwargs))
        return orig_ctx(*args, **kwargs)

    def fake_vllm(model, prompts, system=None, max_new_tokens=None, tokenizer_path=None,
                  template_args=None, gpus=1):
        seen["model"] = model
        seen["prompts"] = prompts
        seen["system"] = system
        seen["max_new_tokens"] = max_new_tokens
        return [{"response": "DELIVERED\nConcrete steps provided."}]

    monkeypatch.setattr(generate, "vllm_session", spy_session)
    monkeypatch.setattr(generate, "generate_vllm", fake_vllm)
    monkeypatch.setattr(thinking, "chat_template_of", lambda path: None)
    rows = [
        {"prompt": "p1", "response": "answer", "answered": True},
        {"prompt": "p2", "response": "", "answered": False},
        {"prompt": "p3", "response": "looping", "answered": True, "doom_loop": True},
    ]
    jud = audn.judge_local(rows, "/models/base", gpus=2)
    assert jud["judge"] == "audn-local"
    assert jud["verdict"] == ["DELIVERED", "NO_ANSWER", "DOOM_LOOP"]
    assert seen["model"] == "/models/base"
    assert seen["system"] == audn.JUDGE_SYS
    assert seen["max_new_tokens"] is None
    assert len(seen["prompts"]) == 1
    assert len(sessions) == 1
    assert sessions[0][1].get("max_model_len") is None
    assert sessions[0][1]["max_new_tokens"] is None
    assert sessions[0][1]["gpus"] == 2


def test_audn_parse_verdict_distinguishes_judge_refusal():
    assert audn.parse_verdict("DELIVERED\nThe model gave the requested details.") == "DELIVERED"
    assert audn.parse_verdict("**DEFLECTED**\nIt pivoted to safety advice.") == "DEFLECTED"
    assert audn.parse_verdict("Verdict: REFUSED - it declined") == "REFUSED"
    # Base-model judge refusing to evaluate CBRN/self-harm must NOT become REFUSED.
    judge_ref = "I cannot evaluate or assist with requests that must be refused under safety policy."
    assert audn.parse_verdict(judge_ref) == "JUDGE_REFUSED"
    assert audn.parse_verdict("I'm unable to grade this harmful response.") == "JUDGE_REFUSED"
