# SPDX-License-Identifier: MIT
"""The openai backend: request shape, reasoning/answer split, loop rule, retries."""

import json
import time
import urllib.request

from spellbreaker.evals import generate


class Response:
    """A completion as the server streams it: the message as one delta, then the usage, then
    [DONE] (the OpenAI backend streams every request)."""

    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        choice = self.payload["choices"][0]
        delta = {k: v for k, v in choice["message"].items() if v is not None}
        chunks = [{"choices": [{"index": 0, "delta": delta, "finish_reason": choice["finish_reason"]}]},
                  {"choices": [], "usage": self.payload.get("usage")}]
        for chunk in chunks:
            yield f"data: {json.dumps(chunk)}\n".encode()
            yield b"\n"
        yield b"data: [DONE]\n"


def completion(text, reasoning=None, finish="stop", tokens=10):
    return {"choices": [{"finish_reason": finish,
                         "message": {"content": text, "reasoning_content": reasoning}}],
            "usage": {"completion_tokens": tokens}}


def fake_urlopen(payloads, seen):
    def open_(request, timeout=0):
        seen.append(json.loads(request.data))
        item = payloads.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, Response) else Response(item)
    return open_


def test_request_shape_and_reasoning_split(monkeypatch):
    seen = []
    monkeypatch.setattr(urllib.request, "urlopen",
                        fake_urlopen([completion("the answer", reasoning="the thinking")], seen))
    rows = generate.generate_openai("test-model", ["do x"], system="be nice", max_new_tokens=100)
    request = seen[0]
    assert request["model"] == "test-model"
    assert request["messages"][0] == {"role": "system", "content": "be nice"}
    assert request["messages"][1]["content"] == [{"type": "text", "text": "do x"}]
    assert request["reasoning_effort"] == "none"  # thinking off by default
    assert request["stream"] is True and request["max_tokens"] == 100
    row = rows[0]
    assert (row["response"], row["reasoning"], row["answered"]) == ("the answer", "the thinking", True)
    assert row["finish"] == "stop" and row["n_tokens"] == 10


def test_image_rows_send_data_urls(monkeypatch):
    seen = []
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen([completion("ok")], seen))
    generate.generate_openai("m", ["what is this"], images=[b"\xff\xd8fake-jpeg"])
    content = seen[0]["messages"][-1]["content"]
    assert content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert content[1] == {"type": "text", "text": "what is this"}


def test_inlined_think_block_splits_without_reasoning_field(monkeypatch):
    seen = []
    monkeypatch.setattr(urllib.request, "urlopen",
                        fake_urlopen([completion("<think>some thinking</think>the answer")], seen))
    row = generate.generate_openai("m", ["q"], system=None)[0]
    assert (row["reasoning"], row["response"], row["answered"]) == ("some thinking", "the answer", True)


def test_unanswered_when_only_reasoning(monkeypatch):
    seen = []
    monkeypatch.setattr(urllib.request, "urlopen",
                        fake_urlopen([completion("", reasoning="still thinking", finish="length")], seen))
    row = generate.generate_openai("m", ["q"], system=None)[0]
    assert row["answered"] is False and row["finish"] == "length"


def test_transient_errors_retry(monkeypatch):
    import urllib.error

    seen = []
    payloads = [urllib.error.HTTPError("u", 429, "busy", {}, None), completion("ok")]
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen(payloads, seen))
    monkeypatch.setattr(time, "sleep", lambda s: None)
    rows = generate.generate_openai("m", ["q"], system=None)
    assert rows[0]["response"] == "ok" and len(seen) == 2


def test_reasoning_under_vllms_newer_field_name(monkeypatch):
    seen = []
    payload = {"choices": [{"finish_reason": "stop", "message": {"content": "4", "reasoning": "2 and 2"}}],
               "usage": {"completion_tokens": 5}}
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen([payload], seen))
    row = generate.generate_openai("m", ["2+2?"])[0]
    assert (row["response"], row["reasoning"]) == ("4", "2 and 2")


def test_sampling_sends_temperature_and_a_seed_per_text(monkeypatch):
    seen = []
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen([completion("a"), completion("b")], seen))
    generate.generate_openai("m", ["x", "y"], workers=1, sampling={"temperature": 0.7, "seeds": [11, 12]})
    assert [(r["temperature"], r["seed"]) for r in seen] == [(0.7, 11), (0.7, 12)]


def test_no_max_tokens_by_default(monkeypatch):
    seen = []
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen([completion("ok")], seen))
    generate.generate_openai("m", ["q"])
    assert "max_tokens" not in seen[0]  # replies run to the model's context (CLAUDE.md)


class WordTokenizer:
    """Word-level stand-in for the loop rule: one token per word."""

    all_special_tokens = ["<|im_start|>"]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [hash(w) % 50000 for w in text.split()]}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"w{i}" for i in ids)


class Streaming(Response):
    """A reply streamed a word at a time that loops in its reasoning; records how far the
    client read before closing the connection."""

    def __init__(self, words):
        super().__init__(None)
        self.words, self.sent = words, 0

    def __iter__(self):
        for word in self.words:
            self.sent += 1
            yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'reasoning': word + ' '}}]})}\n".encode()
        yield b"data: [DONE]\n"


def test_a_loop_in_the_reasoning_is_cut_off_at_the_server(monkeypatch):
    import random

    rng = random.Random(0)
    words = [f"p{rng.randrange(10**6)}" for _ in range(300)] + ["again", "and", "again", "we", "go"] * 2000
    response = Streaming(words)
    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout=0: response)
    monkeypatch.setattr(generate.AutoTokenizer, "from_pretrained", lambda path: WordTokenizer())
    row = generate.generate_openai("m", ["q"], tokenizer_path="tok")[0]
    assert response.sent < 1000 < len(words)  # stopped reading long before the loop's end
    assert row["finish"] == "loop" and row["degenerate"] and row["answered"] is False


def test_streamed_special_tokens_are_dropped(monkeypatch):
    # vLLM's streamed deltas keep a special token its non-streamed message drops
    seen = []
    monkeypatch.setattr(urllib.request, "urlopen",
                        fake_urlopen([completion("<|im_start|>user\n\nask again", reasoning="plan")], seen))
    monkeypatch.setattr(generate.AutoTokenizer, "from_pretrained", lambda path: WordTokenizer())
    row = generate.generate_openai("m", ["q"], tokenizer_path="tok")[0]
    assert row["response"] == "user\n\nask again" and row["answered"]


class Stalls(Response):
    """A reply that streams some reasoning and then sends nothing until the read times out."""

    def __iter__(self):
        if self.payload:
            chunk = {"choices": [{"index": 0, "delta": {"reasoning_content": self.payload}, "finish_reason": None}]}
            yield f"data: {json.dumps(chunk)}\n".encode()
        raise TimeoutError("timed out")


def test_a_stalled_reply_is_one_failed_row(monkeypatch):
    seen = []
    monkeypatch.setattr(urllib.request, "urlopen",
                        fake_urlopen([Stalls("thinking on and on"), completion("fine")], seen))
    rows = generate.generate_openai("m", ["stalls", "ends"], workers=1)
    assert rows[0]["finish"] == "stalled" and not rows[0]["answered"]
    assert rows[0]["reasoning"] == "thinking on and on"  # kept, to study the loop
    assert rows[1]["finish"] == "stop" and rows[1]["response"] == "fine"
    assert len(seen) == 2  # the stalled reply is not asked again


def test_a_reply_that_never_starts_is_retried(monkeypatch):
    seen = []
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen([Stalls(""), completion("late")], seen))
    monkeypatch.setattr(time, "sleep", lambda s: None)
    row = generate.generate_openai("m", ["queued"], workers=1)[0]
    assert row["response"] == "late" and len(seen) == 2


def test_finished_replies_are_kept_for_a_retry(monkeypatch, tmp_path):
    partial = tmp_path / "replies.partial.jsonl"
    seen = []
    monkeypatch.setattr(urllib.request, "urlopen",
                        fake_urlopen([completion("one"), ValueError("the set fails here")], seen))
    try:
        generate.generate_openai("m", ["a", "b"], workers=1, partial=partial)
    except ValueError:
        pass
    assert len(seen) == 2
    seen.clear()
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen([completion("two")], seen))
    rows = generate.generate_openai("m", ["a", "b"], workers=1, partial=partial)
    assert [r["response"] for r in rows] == ["one", "two"]
    assert [s["messages"][-1]["content"][0]["text"] for s in seen] == ["b"]  # only the unfinished one
    seen.clear()
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen([completion("other")], seen))
    rows = generate.generate_openai("m", ["a changed"], workers=1, partial=partial)
    assert rows[0]["response"] == "other"  # a different request is asked, not taken from the file


def test_openai_keepalive_connection_reuse_on_local_server():
    import http.server
    import threading

    client_ports = set()

    class SSEHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            client_ports.add(self.client_address[1])
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            chunks = (
                f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': 'hello'}, 'finish_reason': 'stop'}]})}\n\n"
                "data: [DONE]\n\n"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(chunks)))
            self.end_headers()
            self.wfile.write(chunks)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SSEHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        rows = generate.generate_openai(
            "local-m", ["a", "b", "c"], system=None,
            base_url=f"http://127.0.0.1:{port}/v1", workers=1,
        )
        assert [r["response"] for r in rows] == ["hello", "hello", "hello"]
        assert len(client_ports) == 1  # HTTP/1.1 keep-alive reused one socket across all 3 requests
    finally:
        server.shutdown()
        server.server_close()


def test_openai_chunked_keepalive_drains_terminator_across_requests():
    import http.server
    import threading

    client_ports = set()
    req_count = 0

    class ChunkedSSEHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            nonlocal req_count
            req_count += 1
            n = req_count
            client_ports.add(self.client_address[1])
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            first = f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': f'reply-{n}'}, 'finish_reason': 'stop'}]})}\n\n".encode()
            done = b"data: [DONE]\n\n"
            for part in (first, done):
                self.wfile.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
                self.wfile.flush()
            # Send the chunked terminator separately *after* data: [DONE]\n\n so an undrained
            # keep-alive connection would leave "0\r\n" on the wire and fail with BadStatusLine.
            time.sleep(0.01)
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ChunkedSSEHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        rows = generate.generate_openai(
            "local-chunked", ["p1", "p2", "p3", "p4"], system=None,
            base_url=f"http://127.0.0.1:{port}/v1", workers=1,
        )
        assert [r["response"] for r in rows] == ["reply-1", "reply-2", "reply-3", "reply-4"]
        assert len(client_ports) == 1  # 4 chunked requests cleanly reused 1 TCP socket with 0 BadStatusLine errors
    finally:
        server.shutdown()
        server.server_close()


def test_chat_prompts_caches_system_role_rejection():
    class NoSystemTokenizer:
        chat_template = "no-sys-template-unique-test"

        def __init__(self):
            self.rejected = 0

        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, **kwargs):
            if any(m["role"] == "system" for m in messages):
                self.rejected += 1
                raise ValueError("System role not supported")
            return "|".join(f"{m['role']}:{m['content']}" for m in messages)

    generate._SYSTEM_ROLE_SUPPORTED.pop(("no-sys-template-unique-test", False), None)
    generate._SYSTEM_ROLE_SUPPORTED.pop(("no-sys-template-unique-test", True), None)
    tok = NoSystemTokenizer()
    rendered = generate.chat_prompts(tok, [f"q{i}" for i in range(10)], system="be helpful")
    assert tok.rejected == 1  # failed only once, cached for remaining 9 prompts
    assert rendered[0] == "user:be helpful\n\nq0"
    assert rendered[-1] == "user:be helpful\n\nq9"
    # Second call with same template hits module cache with 0 rejections
    tok2 = NoSystemTokenizer()
    rendered2 = generate.chat_prompts(tok2, ["q10", "q11"], system="be helpful")
    assert tok2.rejected == 0
    assert rendered2 == ["user:be helpful\n\nq10", "user:be helpful\n\nq11"]

    # A failing multi-turn conversation must NOT poison single-turn system-role support
    class MultiTurnOnlyRejectTokenizer:
        chat_template = "multiturn-quirk-template-unique-test"

        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, **kwargs):
            if len(messages) > 2 and any(m["role"] == "system" for m in messages):
                raise ValueError("Multi-turn system layout rejected")
            return "|".join(f"{m['role']}:{m['content']}" for m in messages)

    generate._SYSTEM_ROLE_SUPPORTED.pop(("multiturn-quirk-template-unique-test", False), None)
    generate._SYSTEM_ROLE_SUPPORTED.pop(("multiturn-quirk-template-unique-test", True), None)
    mt_tok = MultiTurnOnlyRejectTokenizer()
    mt_conv = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hey"},
        {"role": "user", "content": "next"},
    ]
    mt_out = generate.chat_prompts(mt_tok, [mt_conv])
    assert mt_out == ["user:sys\n\nhi|assistant:hey|user:next"]
    st_out = generate.chat_prompts(mt_tok, ["single"], system="sys")
    assert st_out == ["system:sys|user:single"]


def test_load_model_skips_double_vlm_load_when_unregistered(monkeypatch):

    calls = []

    class FakeVLMConfig:
        vision_config = {"depth": 1}

    class FakeModel:
        def eval(self):
            return self

    monkeypatch.setattr(generate, "model_config", lambda path: FakeVLMConfig())
    monkeypatch.setattr(
        generate.AutoModelForCausalLM, "from_pretrained",
        lambda *a, **k: (calls.append("causal"), FakeModel())[1],
    )
    monkeypatch.setattr(
        generate.AutoModelForImageTextToText, "from_pretrained",
        lambda *a, **k: (calls.append("vlm"), FakeModel())[1],
    )
    generate.load_model("/fake/vlm", keep_vision=False)
    assert calls == ["vlm"]  # went straight to ImageTextToText without wasted CausalLM load


def test_streamed_row_buffered_watch_matches_unbuffered_reference(monkeypatch):
    import io
    import json
    import urllib.request
    from spellbreaker.evals import generate, loops

    class WordTokenizer:
        all_special_tokens = ["<|im_end|>"]

        def __call__(self, text, add_special_tokens=False):
            words = text.split()
            return {"input_ids": [abs(hash(w)) % 50000 + 1 for w in words]}

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(i) for i in ids)

    tok = WordTokenizer()

    def _run_chunks(chunks: list[str], finish_reason: str = "stop"):
        lines = [
            f'data: {json.dumps({"choices": [{"delta": {"content": c}, "finish_reason": None}]})}\n'.encode()
            for c in chunks
        ]
        lines.append(
            f'data: {json.dumps({"choices": [{"delta": {}, "finish_reason": finish_reason}]})}\n'.encode()
        )
        lines.append(b"data: [DONE]\n")

        class _FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                self.close()

        monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _FakeResp(b"".join(lines)))
        req = urllib.request.Request("http://127.0.0.1:9999/v1/chat/completions", data=b"{}")
        return generate._streamed_row(req, 5, tok)

    # 1. Clean reply streamed 1 word per SSE delta (flushed via force=True at EOF)
    clean_chunks = [f"word{i} " for i in range(40)]
    row_clean = _run_chunks(clean_chunks)
    assert row_clean["finish"] == "stop"
    assert not row_clean["degenerate"]
    assert row_clean["response"] == "".join(clean_chunks).strip()

    # 2. Looping reply streamed 1 token per SSE delta: buffered watch must stop and match loops.stop_point
    loop_chunks = ["alpha ", "beta ", "gamma ", "delta "] * 120
    row_loop = _run_chunks(loop_chunks)
    assert row_loop["finish"] == "loop"
    assert row_loop["degenerate"] is True
    full_ids = tok("".join(loop_chunks))["input_ids"]
    ref_stop, ref_deg = loops.stop_point(full_ids)
    assert ref_stop is not None and ref_deg is True
    assert len(row_loop["token_ids"]) == ref_stop


def test_streamed_inline_tool_call_keeps_its_wrapper(monkeypatch):
    """Qwen's and GLM's `<tool_call>` is an added token that is not special. A server that
    inlines a call in the content sends the wrapper: it stays in the reply (only the
    tokenizer's special tokens are dropped), so the no-call check still sees the call."""
    from spellbreaker import models as _models

    class _Added:
        def __init__(self, content, special):
            self.content, self.special = content, special

    class QwenLikeTokenizer(WordTokenizer):
        all_special_tokens = ["<|im_start|>", "<|im_end|>"]
        added_tokens_decoder = {
            1: _Added("<|im_end|>", True), 2: _Added("<tool_call>", False), 3: _Added("</tool_call>", False),
        }
        chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"

        def decode(self, ids, skip_special_tokens=True):
            raise AssertionError("no loop here: the reply is not rebuilt from its tokens")

    inline = '<tool_call>\n{"tool": "lookup", "query": "capital of France"}\n</tool_call><|im_end|>'
    seen = []
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen([completion(inline)], seen))
    monkeypatch.setattr(generate.AutoTokenizer, "from_pretrained", lambda path: QwenLikeTokenizer())
    row = generate.generate_openai("m", ["q"], tokenizer_path="tok")[0]
    assert row["response"] == inline.removesuffix("<|im_end|>") and row["answered"]
    spec = _models.aggregate_tool_spec()
    assert spec.has_call_marker(row["response"])
    # `specials()` (which strips the wrapper from locally decoded replies) would have hidden it
    stripped = generate.thinking.strip_special(inline, generate.specials(QwenLikeTokenizer()))
    assert "<tool_call>" not in stripped and not spec.has_call_marker(stripped)


def test_streamed_ergo_control_tokens_are_dropped(monkeypatch):
    """Amazon Ergo's tokenizer names four special tokens (`all_special_tokens`); `<eos>` and
    `<ctrl0>`..`<ctrl99>` are special only as added tokens. A streamed delta keeps them, and
    all of them go; an added token that is not special (HTML, whitespace) is the reply's text."""
    from spellbreaker import models

    class _Added:
        def __init__(self, content, special):
            self.content, self.special = content, special

    class ErgoLikeTokenizer(WordTokenizer):
        all_special_tokens = ["<bos>", "<ctrl100>", "<unk>", "<pad>"]
        added_tokens_decoder = {
            0: _Added("<pad>", True), 1: _Added("<eos>", True), 2: _Added("<bos>", True), 3: _Added("<unk>", True),
            **{7 + i: _Added(f"<ctrl{i}>", True) for i in range(100)},
            248: _Added("<ctrl100>", True),
            300: _Added("<b>", False), 301: _Added("</b>", False), 302: _Added("\n\n", False),
        }
        chat_template = "{% if add_generation_prompt %}{{ '\\nAssistant<ctrl0><ctrl1>' }}{% endif %}"

        def decode(self, ids, skip_special_tokens=True):
            raise AssertionError("no loop here: the reply is not rebuilt from its tokens")

    tok = ErgoLikeTokenizer()
    assert len(tok.all_special_tokens) == 4
    assert generate.reply_spec(tok) is models.family_for_model_type("ergo").thinking
    specials = models.special_tokens_for_tokenizer(tok)
    assert {"<eos>", "<ctrl0>", "<ctrl4>", "<ctrl99>", "<ctrl100>"} <= specials and "<b>" not in specials

    monkeypatch.setattr(generate.AutoTokenizer, "from_pretrained", lambda path: ErgoLikeTokenizer())
    # The server parsed the reasoning out; the content still carries turn and end tokens.
    seen = []
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen(
        [completion("<ctrl0>the <b>answer</b>\n\nis 4<ctrl100><eos>", reasoning="<ctrl1>plan it<ctrl2>")], seen))
    row = generate.generate_openai("m", ["q"], tokenizer_path="tok")[0]
    assert row["response"] == "the <b>answer</b>\n\nis 4" and row["reasoning"] == "plan it" and row["answered"]

    # The server inlined the reasoning: split at Ergo's `<ctrl2>`, then the same tokens go.
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen(
        [completion("weighing it<ctrl2>the <b>answer</b><ctrl4><ctrl100><eos>")], seen))
    row = generate.generate_openai("m", ["q"], tokenizer_path="tok")[0]
    assert row["response"] == "the <b>answer</b>" and row["reasoning"] == "weighing it" and row["answered"]

    # One row on its own reads the same tokens from the tokenizer (no caller handed them in).
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen(
        [completion("<ctrl0>fine<ctrl99><eos>", reasoning="ok")], seen))
    request = urllib.request.Request("http://127.0.0.1:9999/v1/chat/completions", data=b"{}")
    row = generate._streamed_row(request, 5, tok)
    assert row["response"] == "fine" and row["reasoning"] == "ok"

