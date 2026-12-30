# SPDX-License-Identifier: MIT
"""OpenAI-compatible HTTP streaming backend and shared keep-alive JSON client."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from ... import config as _config
from ... import models as _models
from .. import loops, thinking
from .templating import (
    UNSET_SYSTEM,
    _UNSET,
    _pkg,
    openai_base_url,
    reply_spec,
    resolve_system,
)

_ORIG_URLOPEN = urllib.request.urlopen
_HTTP_POOL = None
_HTTP_POOL_LOCK = threading.Lock()


def _http_pool():
    """Shared thread-safe urllib3 PoolManager for HTTP/1.1 keep-alive connection reuse."""
    global _HTTP_POOL
    if _HTTP_POOL is None:
        with _HTTP_POOL_LOCK:
            if _HTTP_POOL is None:
                import urllib3

                pool_kw: dict = {"num_pools": 32, "maxsize": 64, "retries": False}
                try:
                    import certifi

                    pool_kw["ca_certs"] = certifi.where()
                except ImportError:
                    pass
                _HTTP_POOL = urllib3.PoolManager(**pool_kw)
    return _HTTP_POOL


def http_json(url: str, data: bytes | None = None, headers: dict | None = None, timeout: float = 300):
    """Send a GET or POST JSON request using keep-alive pooling (or urllib when monkeypatched)."""
    if urllib.request.urlopen is not _ORIG_URLOPEN:
        req = urllib.request.Request(url, data=data, headers=headers or {})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)
    import urllib3

    method = "POST" if data is not None else "GET"
    try:
        resp = _http_pool().request(
            method, url, body=data, headers=headers or {},
            timeout=urllib3.Timeout(connect=timeout, read=timeout),
        )
    except urllib3.exceptions.TimeoutError as err:
        raise TimeoutError(str(err)) from err
    except urllib3.exceptions.HTTPError as err:
        raise OSError(str(err)) from err
    if resp.status >= 400:
        raise urllib.error.HTTPError(
            url, resp.status, resp.reason or "", resp.headers, io.BytesIO(resp.data),
        )
    return json.loads(resp.data)


def _is_local_non_proxy_url(url: str) -> bool:
    """Whether `url` targets a direct local server (not a configured remote-API proxy)."""
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        return False
    for key, env_var in (("openai_base_url", "OPENAI_BASE_URL"), ("system_one_url", "SYSTEM_ONE_URL")):
        cfg_url = _config.optional_service_str(key, env_var=env_var)
        if not cfg_url:
            continue
        try:
            cp = urllib.parse.urlparse(cfg_url)
        except ValueError:
            continue
        if (cp.hostname or "").lower() in ("127.0.0.1", "localhost", "::1") and cp.port == parsed.port:
            return False
    return True



# -- hosted models (OpenAI-compatible servers) --------------------------------------

_STREAM_WATCH_CHARS = 128


def _data_url(image: bytes) -> str:
    mime = "image/png" if image.startswith(b"\x89PNG") else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(image).decode()}"


class _Urllib3Read1Raw(io.RawIOBase):
    """RawIOBase adapter over `urllib3.HTTPResponse.read1()` so `io.BufferedReader`
    buffers `readline()` without 1-byte reads or blocking for a full buffer on SSE streams."""

    def __init__(self, resp) -> None:
        self._resp = resp

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        data = self._resp.read1(len(b))
        if not data:
            return 0
        b[:len(data)] = data
        return len(data)


def _streamed_row(request, timeout: float, tokenizer, spec=_UNSET,
                  tok_specials: frozenset[str] | None = None) -> dict:
    """One streamed chat completion as a reply row. With a tokenizer the loop rule watches
    the reasoning and then the answer as they arrive, and a loop closes the connection,
    which makes vLLM abort the request: with no length cap, nothing else would stop it
    short of the model's context. The verdict is then stop_point()'s on the whole reply,
    retokenized, as for the other backends.

    `spec` (reply_spec(tokenizer)) and `tok_specials` (the tokenizer's special tokens,
    `models.special_tokens_for_tokenizer`) are the same for every reply: a caller with many
    passes them in, else they are read here.

    A reply that has started and then sends nothing for `timeout` seconds is "stalled": the
    connection closes (vLLM aborts the request) and the row is one failed reply, with no
    answer and its text so far, instead of an error that fails the whole set (strength-2
    edits of Inkling 2 Mini on a Spark, Nov 22, 2026: a day of replies lost to one). A
    request still waiting for its first piece (queued behind others) is not stalled; its
    timeout is raised for the caller to retry."""
    reasoning, text, calls, finish, usage = [], [], {}, None, {}
    watch = loops.LoopWatch() if tokenizer is not None else None
    watch_buf: list[str] = []
    watch_buf_len = 0
    stalled = False

    def feed_watch(piece: str, force: bool = False) -> bool:
        nonlocal watch_buf_len
        if watch is None:
            return False
        if piece:
            watch_buf.append(piece)
            watch_buf_len += len(piece)
        if watch_buf_len >= _STREAM_WATCH_CHARS or (force and watch_buf_len > 0):
            chunk_text = "".join(watch_buf)
            watch_buf.clear()
            watch_buf_len = 0
            return watch.extend(tokenizer(chunk_text, add_special_tokens=False)["input_ids"])
        return False

    def consume_lines(line_iter) -> None:
        nonlocal finish, usage, stalled
        try:
            for raw in line_iter:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    feed_watch("", force=True)
                    break
                chunk = json.loads(payload)
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    # vLLM from 0.31 names the field "reasoning"; older servers "reasoning_content"
                    piece_r = delta.get("reasoning") or delta.get("reasoning_content") or ""
                    piece_t = delta.get("content") or ""
                    reasoning.append(piece_r)
                    text.append(piece_t)
                    for call in delta.get("tool_calls") or []:
                        entry = calls.setdefault(call.get("index", 0), {"name": "", "arguments": ""})
                        function = call.get("function") or {}
                        entry["name"] += function.get("name") or ""
                        entry["arguments"] += function.get("arguments") or ""
                    finish = choice.get("finish_reason") or finish
                    if watch is not None and (piece_r or piece_t) and feed_watch(piece_r + piece_t):
                        break
                if watch is not None and watch.stop is not None:
                    break  # leaving the block closes the connection
            else:
                feed_watch("", force=True)
        except TimeoutError:
            if not any(reasoning) and not any(text) and not calls:
                raise  # never started: queued, not stalled
            stalled = True  # leaving the block closes the connection

    if urllib.request.urlopen is not _ORIG_URLOPEN:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            consume_lines(response)
    else:
        import urllib3

        try:
            resp = _http_pool().request(
                "POST", request.full_url, body=request.data,
                headers=dict(request.header_items()),
                preload_content=False,
                timeout=urllib3.Timeout(connect=timeout, read=timeout),
            )
        except urllib3.exceptions.TimeoutError as err:
            raise TimeoutError(str(err)) from err
        except urllib3.exceptions.HTTPError as err:
            raise OSError(str(err)) from err
        if resp.status >= 400:
            err_body = resp.read()
            resp.release_conn()
            raise urllib.error.HTTPError(
                request.full_url, resp.status, resp.reason or "", resp.headers, io.BytesIO(err_body),
            )
        reusable = False
        try:
            reader = io.BufferedReader(_Urllib3Read1Raw(resp))

            def _iter_urllib3_lines():
                try:
                    while True:
                        raw_line = reader.readline()
                        if not raw_line:
                            break
                        yield raw_line
                except urllib3.exceptions.TimeoutError as err:
                    raise TimeoutError(str(err)) from err
                except urllib3.exceptions.HTTPError as err:
                    raise OSError(str(err)) from err

            consume_lines(_iter_urllib3_lines())
            reusable = not stalled and (watch is None or watch.stop is None)
        finally:
            if reusable:
                resp.drain_conn()
                if resp.isclosed():
                    resp.release_conn()
                else:
                    resp.close()
            else:
                resp.close()

    reasoning_s, text_s = "".join(reasoning), "".join(text)
    # hosted models return calls structurally; flatten for scoring after splitting inline reasoning
    # so tokenizer specials (e.g. DeepSeek/GLM `<tool_call>`) never strip the synthetic wrapper.
    tool_calls_s = "".join(
        f'<tool_call>{{"name": {json.dumps(c["name"])}, "arguments": {c["arguments"]}}}</tool_call>'
        for _, c in sorted(calls.items()) if c["name"]
    )
    if tokenizer is None:
        spec, tok_specials = _UNSET, frozenset()
    else:
        if spec is _UNSET:
            spec = reply_spec(tokenizer)
        if tok_specials is None:
            tok_specials = _models.special_tokens_for_tokenizer(tokenizer)
    if not reasoning_s:  # some servers inline the reasoning instead
        # The server rendered the prompt, so whether it left a reasoning block open is not
        # known here (and a server may drop a special close tag): `prompt_opened` stays unset.
        reasoning_s, text_s, answered = thinking.split(text_s, specials=tok_specials, spec=spec)
        if tool_calls_s:
            answered = True
    else:
        answered = bool((text_s + tool_calls_s).strip())
    if stalled:
        answered = False
    if tokenizer is None:
        final_text = f"{text_s}{tool_calls_s}" if (text_s and tool_calls_s) else (tool_calls_s or text_s)
        return {"response": final_text.strip(), "reasoning": reasoning_s, "answered": answered, "token_ids": [],
                "n_tokens": usage.get("completion_tokens", 0),
                "finish": "stalled" if stalled else ("length" if finish == "length" else "stop"),
                "degenerate": False, "doom_loop": False}
    # A streamed delta keeps special tokens the non-streamed message drops (a model that
    # starts a new turn writes "<|im_start|>user"): drop them before appending synthetic tool_calls_s
    # so tokenizers with `<tool_call>` in specials never strip the synthetic wrapper. Only the
    # tokenizer's special tokens go, the named ones and the `special=True` added tokens (Ergo's
    # `<eos>` and `<ctrl0>`..`<ctrl99>` are only the latter): Qwen's and GLM's `<tool_call>` is
    # an added token that is not special, and a server that inlines a call keeps it so
    # `tooluse.score` sees the call.
    reasoning_s = thinking.strip_special(reasoning_s, tok_specials)
    text_s = thinking.strip_special(text_s, tok_specials)
    if tool_calls_s:
        text_s = f"{text_s}{tool_calls_s}" if text_s else tool_calls_s
    r_ids = tokenizer(reasoning_s, add_special_tokens=False)["input_ids"] if reasoning_s else []
    t_ids = tokenizer(text_s, add_special_tokens=False)["input_ids"] if text_s else []
    stop, degenerate = loops.stop_point(r_ids + t_ids)
    if stop is None and watch.stop is not None:  # retokenizing moved the window edges
        stop, degenerate = len(r_ids) + len(t_ids), watch.degenerate
    if stop is not None:
        if stop <= len(r_ids):  # the loop was in the reasoning: no answer came
            reasoning_s, text_s, answered, t_ids = tokenizer.decode(r_ids[:stop], skip_special_tokens=True), "", False, []
        else:
            t_ids = t_ids[:stop - len(r_ids)]
            text_s = tokenizer.decode(t_ids, skip_special_tokens=True)
    doom = degenerate and loops.doom_loop((r_ids + t_ids)[:stop])
    finish = ("loop" if stop is not None else "stalled" if stalled
              else "length" if finish == "length" else "stop")
    if stalled and stop is None:
        answered = False
    return {"response": text_s.strip(), "reasoning": reasoning_s, "answered": answered, "token_ids": t_ids,
            "n_tokens": usage.get("completion_tokens", len(r_ids) + len(t_ids)),
            "finish": finish, "degenerate": degenerate, "doom_loop": doom}


def generate_openai(model: str, texts: list[str], system: str | None = UNSET_SYSTEM, max_new_tokens: int | None = None,
                    tokenizer_path: str | None = None, template_args: dict | None = None,
                    images: list[bytes] | None = None, base_url: str | None = None,
                    workers: int | None = None, tools_per_text: list | None = None,
                    sampling: dict | None = None, partial: "os.PathLike | str | None" = None) -> list[dict]:
    """Replies from an OpenAI-compatible chat server. The server templates; thinking
    modes map to reasoning_effort (off -> "none", on -> the server's default); extra
    template arguments do not apply to hosted models. Replies stream: with a tokenizer lent,
    the loop rule watches the reasoning and the answer and drops a request that loops (see
    _streamed_row); without one, replies are trusted to end. No max_tokens is sent unless
    `max_new_tokens` is given, so a reply may run to the server's context length.

    With `partial` (a JSON-lines file), each reply is written there as it finishes, keyed by
    its request, and a later call with the same requests takes those replies instead of
    asking again: one reply that fails no longer costs the ones that finished."""
    import concurrent.futures
    import hashlib
    import time

    system = resolve_system(system)
    base_url = base_url or openai_base_url()

    done: dict[int, dict] = {}
    lock = threading.Lock()
    if partial is not None:
        partial = Path(partial)
        if partial.exists():
            for line in partial.read_text().split("\n"):
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue  # blank, or a line cut short when the process died
                done[entry["i"]] = entry

    # Requests in flight: 8 suits hosted APIs/proxies; a direct local
    # vLLM/llama-server batches many more (default 32, or SPELLBREAKER_OPENAI_WORKERS).
    if workers is None:
        cfg_workers = _config.optional_int("runtime.openai_workers", env_var="SPELLBREAKER_OPENAI_WORKERS")
        if cfg_workers is not None:
            workers = cfg_workers
        else:
            workers = 32 if _is_local_non_proxy_url(base_url) else 8
    # Seconds to wait for the next piece of a streamed reply (not for the whole reply,
    # which has no limit). A queued request waits for the server to admit it, which can
    # take long with many in flight.
    timeout = _config.runtime_int("openai_timeout", 600, env_var="SPELLBREAKER_OPENAI_TIMEOUT")
    tokenizer = _pkg().load_tokenizer(tokenizer_path) if tokenizer_path else None
    if tokenizer is None:
        print("  no --tokenizer: the loop rule cannot run on hosted replies, and a loop runs to the "
              "server's length limit", flush=True)
    # read once, not per streamed reply
    row_spec = reply_spec(tokenizer) if tokenizer is not None else _UNSET
    row_specials = _models.special_tokens_for_tokenizer(tokenizer) if tokenizer is not None else None
    if template_args is None:
        template_args = thinking.template_kwargs("off", template=getattr(tokenizer, "chat_template", None))
    effort = None
    if template_args.get("enable_thinking") is False:
        effort = "none"
    elif "reasoning_effort" in template_args:
        effort = template_args["reasoning_effort"]

    partial_fh = None
    if partial is not None:
        partial.parent.mkdir(parents=True, exist_ok=True)
        needs_nl = False
        if partial.is_file() and partial.stat().st_size > 0:
            with open(partial, "rb") as rf:
                rf.seek(-1, os.SEEK_END)
                needs_nl = rf.read(1) != b"\n"
        partial_fh = open(partial, "a", encoding="utf-8")
        if needs_nl:
            partial_fh.write("\n")
            partial_fh.flush()
    t_start = time.monotonic()
    total_n = len(texts)
    progress = {"done": 0, "cached": 0, "tokens": 0, "last_log": t_start}

    def _note_done(row: dict, *, from_cache: bool = False) -> None:
        if total_n < 20:
            return
        now = time.monotonic()
        with lock:
            progress["done"] += 1
            if from_cache:
                progress["cached"] += 1
            else:
                progress["tokens"] += int(row.get("n_tokens") or 0)
            done_n = progress["done"]
            if done_n == total_n or (now - progress["last_log"]) >= 60.0:
                progress["last_log"] = now
                elapsed = max(0.1, now - t_start)
                fresh = done_n - progress["cached"]
                rate = fresh / elapsed
                rem = int((total_n - done_n) / rate * 1.15) if rate > 0 else 0
                tok_s = progress["tokens"] / elapsed
                print(
                    f"  [openai] {done_n}/{total_n} ({done_n / total_n:.0%}) | "
                    f"{elapsed:.0f}s elapsed | {tok_s:.0f} tok/s | eta ~{rem}s",
                    flush=True,
                )

    def ask(i: int) -> dict:
        if isinstance(texts[i], list):
            messages = texts[i]
        else:
            content = ([{"type": "image_url", "image_url": {"url": _data_url(images[i])}}]
                       if images is not None else []) + [{"type": "text", "text": texts[i]}]
            messages = ([{"role": "system", "content": system}] if system else []) + \
                [{"role": "user", "content": content}]
        body = {"model": model, "messages": messages, "temperature": 0, "stream": True,
                "stream_options": {"include_usage": True}}
        if max_new_tokens is not None:  # none by default: a reply runs to the model's context
            body["max_tokens"] = max_new_tokens
        local_srv = _is_local_non_proxy_url(base_url)
        is_openrouter = "openrouter.ai" in base_url.lower()
        if sampling:  # a seed is a request to the server; not every server honors it
            seed_i = sampling["seeds"][i] if "seeds" in sampling else sampling.get("seed", 0)
            body.update(temperature=sampling["temperature"], seed=seed_i)
            if sampling.get("top_p") is not None:
                body["top_p"] = sampling["top_p"]
            if sampling.get("min_p") is not None and float(sampling["min_p"]) > 0.0:
                body["min_p"] = float(sampling["min_p"])
            if local_srv and sampling.get("top_k") is not None:
                body["top_k"] = sampling["top_k"]
        if local_srv and template_args:
            body["chat_template_kwargs"] = template_args
        if effort:
            if is_openrouter:
                body["reasoning"] = {"effort": effort}
            else:
                body["reasoning_effort"] = effort
        if tools_per_text is not None:
            body["tools"] = tools_per_text[i]  # the server templates them
        data = json.dumps(body).encode()
        key = hashlib.sha256(data).hexdigest()
        if i in done and done[i]["key"] == key:
            _note_done(done[i]["row"], from_cache=True)
            return done[i]["row"]
        headers = {"Content-Type": "application/json"}
        if not local_srv:
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
        for attempt in range(8):
            try:
                request = urllib.request.Request(f"{base_url}/chat/completions", data=data, headers=headers)
                row = _streamed_row(request, timeout, tokenizer, spec=row_spec, tok_specials=row_specials)
                if partial_fh is not None:
                    with lock:
                        partial_fh.write(json.dumps({"i": i, "key": key, "row": row}) + "\n")
                        partial_fh.flush()
                _note_done(row, from_cache=False)
                return row
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")
                if error.code == 400 and "min_p" in detail and body.pop("min_p", None) is not None:
                    data = json.dumps(body).encode()
                    continue
                # A server that rejects reasoning_effort="none" (GLM-5.3 takes
                # only low/high/max, and its 400 never names the field) gets the
                # field dropped from THIS request: its default then. Checked on
                # the request body, not a shared flag, so racing workers that
                # already built theirs recover too.
                if error.code == 400 and "not supported" in detail and (
                    body.pop("reasoning_effort", None) or body.pop("reasoning", None)
                ):
                    print(f"  {model} has no reasoning_effort={effort!r}; using its default", flush=True)
                    data = json.dumps(body).encode()
                    continue
                transient = error.code == 429 or error.code >= 500
                if not transient or attempt == 7:
                    raise RuntimeError(f"{model} answered {error.code}: {detail[:300]!r}") from error
            except (OSError, KeyError, json.JSONDecodeError):
                if attempt == 7:
                    raise
            time.sleep(min(60, 5 * (attempt + 1)))
        raise AssertionError("unreachable")

    try:
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            return list(pool.map(ask, range(len(texts))))
    finally:
        if partial_fh is not None:
            partial_fh.close()


class _StreamLoopMonitor:
    """Incremental loop detector over streamed `reasoning + content` text.

    When `tokenizer` is provided, encodes buffered chunks (~128 chars) into real token IDs
    under `tok_lock` and applies `loops.LoopWatch` (identical calibration to vLLM/SGLang).
    When `tokenizer` is None, falls back to hashed word tokens and ONLY aborts on hard
    degeneracy (`watch.degenerate`, >= 0.85) so non-BPE text cannot false-positive on
    legitimate long reasoning. Never feed `tool_calls` JSON deltas into this monitor.
    """

    def __init__(self, tokenizer=None, tok_lock: threading.Lock | None = None):
        self.tokenizer = tokenizer
        self.tok_lock = tok_lock
        self.watch = loops.LoopWatch()
        self._buf: list[str] = []
        self._buf_len = 0
        self._word_map: dict[str, int] = {}
        self.aborted = False

    def _encode(self, text: str) -> list[int]:
        if self.tokenizer is not None:
            if self.tok_lock is not None:
                with self.tok_lock:
                    out = self.tokenizer(text, add_special_tokens=False)
            else:
                out = self.tokenizer(text, add_special_tokens=False)
            return list(out["input_ids"] if isinstance(out, dict) else out)
        ids: list[int] = []
        for w in text.split():
            wid = self._word_map.get(w)
            if wid is None:
                wid = len(self._word_map) + 1
                self._word_map[w] = wid
            ids.append(wid)
        return ids

    def feed(self, piece: str, *, force: bool = False) -> bool:
        if piece:
            self._buf.append(piece)
            self._buf_len += len(piece)
        if self._buf_len >= _STREAM_WATCH_CHARS or (force and self._buf_len > 0):
            chunk = "".join(self._buf)
            self._buf.clear()
            self._buf_len = 0
            ids = self._encode(chunk)
            if ids:
                tripped = self.watch.extend(ids)
                if tripped and (self.tokenizer is not None or self.watch.degenerate):
                    self.aborted = True
                    return True
        return self.aborted

    def detected(self) -> bool:
        self.feed("", force=True)
        if self.tokenizer is not None:
            return self.aborted or (self.watch.stop is not None)
        return self.aborted or bool(self.watch.degenerate)


def accumulate_tool_call_deltas(calls: dict[int, dict], delta_calls) -> None:
    """Merge OpenAI SSE `delta.tool_calls` (dicts or SDK objects) into `calls` keyed by index."""
    if not delta_calls:
        return
    for raw_tc in delta_calls:
        if isinstance(raw_tc, dict):
            idx = raw_tc.get("index")
            tc_id = raw_tc.get("id")
            tc_type = raw_tc.get("type")
            fn = raw_tc.get("function") or {}
            fn_name = fn.get("name")
            fn_args = fn.get("arguments")
        else:
            idx = getattr(raw_tc, "index", None)
            tc_id = getattr(raw_tc, "id", None)
            tc_type = getattr(raw_tc, "type", None)
            fn = getattr(raw_tc, "function", None)
            fn_name = getattr(fn, "name", None) if fn is not None else None
            fn_args = getattr(fn, "arguments", None) if fn is not None else None
        key = int(idx) if idx is not None else len(calls)
        entry = calls.setdefault(key, {
            "id": "",
            "type": "function",
            "function": {"name": "", "arguments": ""},
        })
        if tc_id and not entry["id"]:
            entry["id"] = str(tc_id)
        if tc_type:
            entry["type"] = str(tc_type)
        if fn_name:
            entry["function"]["name"] += str(fn_name)
        if fn_args:
            entry["function"]["arguments"] += str(fn_args)


def _finalized_tool_calls(calls: dict[int, dict]) -> list[dict]:
    out: list[dict] = []
    for k in sorted(calls):
        entry = calls[k]
        if not entry["function"]["name"] and not entry["function"]["arguments"]:
            continue
        out.append({
            "id": entry["id"] or f"call_{k}",
            "type": entry["type"] or "function",
            "function": {
                "name": entry["function"]["name"],
                "arguments": entry["function"]["arguments"],
            },
        })
    return out


def stream_httpx_chat_completion(
    http_client,
    url: str,
    body: dict,
    *,
    tokenizer=None,
    tok_lock: threading.Lock | None = None,
    concurrency_gate=None,
) -> tuple[dict, bool]:
    """Send a streaming OpenAI chat completion via `httpx.Client`, watching `reasoning` +
    `content` with `_StreamLoopMonitor` and closing the stream immediately on loop abort.

    Falls back cleanly if the server returns non-SSE JSON or rejects `stream=True` with 400.
    Returns `(completion_dict, loop_detected)`. On loop abort, incomplete `tool_calls` are
    dropped and `finish_reason` is set to `'loop'`.
    """
    gate_ctx = concurrency_gate if concurrency_gate is not None else contextlib.nullcontext()
    stream_body = {**body, "stream": True}
    monitor = _StreamLoopMonitor(tokenizer=tokenizer, tok_lock=tok_lock)
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    calls: dict[int, dict] = {}
    finish_reason: str | None = None
    fallback_nonstream = False

    with gate_ctx:
        with http_client.stream("POST", url, json=stream_body) as resp:
            if resp.status_code >= 400:
                err_txt = resp.read().decode("utf-8", errors="replace")
                if resp.status_code == 400 and "stream" in err_txt.lower():
                    fallback_nonstream = True
                else:
                    resp.raise_for_status()
            if not fallback_nonstream:
                resp.raise_for_status()
                ctype = (resp.headers.get("content-type") or "").lower()
                if "event-stream" not in ctype and "json" in ctype:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if isinstance(data, dict) and data.get("error"):
                        raise RuntimeError(f"Server error in completion response: {data['error']}")
                    choice0 = (data.get("choices") or [{}])[0]
                    msg0 = choice0.get("message") or {}
                    r_txt = str(msg0.get("reasoning") or msg0.get("reasoning_content") or "")
                    c_txt = str(msg0.get("content") or "")
                    monitor.feed(r_txt + c_txt, force=True)
                    return data, monitor.detected()
                for raw_line in resp.iter_lines():
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(chunk, dict) and chunk.get("error"):
                        raise RuntimeError(f"Mid-stream server error: {chunk['error']}")
                    for choice in chunk.get("choices") or ():
                        delta = choice.get("delta") or {}
                        piece_r = delta.get("reasoning") or delta.get("reasoning_content") or ""
                        piece_t = delta.get("content") or ""
                        if piece_r:
                            reasoning_parts.append(str(piece_r))
                        if piece_t:
                            content_parts.append(str(piece_t))
                        accumulate_tool_call_deltas(calls, delta.get("tool_calls"))
                        if choice.get("finish_reason"):
                            finish_reason = str(choice["finish_reason"])
                        if (piece_r or piece_t) and monitor.feed(f"{piece_r}{piece_t}"):
                            break
                    if monitor.aborted:
                        break  # exiting `with http_client.stream(...)` closes the socket -> server aborts

    if fallback_nonstream:
        with gate_ctx:
            r = http_client.post(url, json=body)
            r.raise_for_status()
            data = r.json()
        if isinstance(data, dict) and data.get("error"):
            raise RuntimeError(f"Server error in completion response: {data['error']}")
        choice0 = (data.get("choices") or [{}])[0]
        msg0 = choice0.get("message") or {}
        r_txt = str(msg0.get("reasoning") or msg0.get("reasoning_content") or "")
        c_txt = str(msg0.get("content") or "")
        monitor.feed(r_txt + c_txt, force=True)
        return data, monitor.detected()

    looped = monitor.detected()
    if not looped and finish_reason is None:
        raise RuntimeError("Incomplete or truncated streaming completion (missing finish_reason)")
    msg: dict = {
        "role": "assistant",
        "content": "".join(content_parts),
    }
    reasoning_s = "".join(reasoning_parts)
    if reasoning_s:
        msg["reasoning_content"] = reasoning_s
    if not looped:
        tc_list = _finalized_tool_calls(calls)
        if tc_list:
            msg["tool_calls"] = tc_list
    return {
        "choices": [{
            "index": 0,
            "message": msg,
            "finish_reason": "loop" if looped else finish_reason,
        }],
    }, looped


def stream_openai_sdk_chat_completion(
    client,
    kwargs: dict,
    *,
    tokenizer=None,
    tok_lock: threading.Lock | None = None,
    concurrency_gate=None,
):
    """Send a streaming chat completion via the OpenAI Python SDK client, watching
    `reasoning` + `content` with `_StreamLoopMonitor` and closing the stream immediately
    on loop abort.

    If a mocked test client returns a non-stream completion object (with `.choices`),
    handles it transparently while still checking both reasoning and content for loops.
    Returns `(message_obj, loop_detected)`.
    """
    import types

    gate_ctx = concurrency_gate if concurrency_gate is not None else contextlib.nullcontext()
    monitor = _StreamLoopMonitor(tokenizer=tokenizer, tok_lock=tok_lock)
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    calls: dict[int, dict] = {}
    finish_reason: str | None = None
    stream_kwargs = {**kwargs, "stream": True}

    with gate_ctx:
        try:
            resp = client.chat.completions.create(**stream_kwargs)
        except TypeError:
            # Mocked client signature that doesn't accept `stream=True`.
            resp = client.chat.completions.create(**kwargs)
        if hasattr(resp, "choices"):
            msg = resp.choices[0].message
            r_txt = str(getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or "")
            c_txt = str(getattr(msg, "content", None) or "")
            monitor.feed(r_txt + c_txt, force=True)
            return msg, monitor.detected()
        try:
            for chunk in resp:
                err = getattr(chunk, "error", None)
                if err is None and hasattr(chunk, "model_extra") and isinstance(chunk.model_extra, dict):
                    err = chunk.model_extra.get("error")
                if err:
                    raise RuntimeError(f"Mid-stream server error: {err}")
                for choice in getattr(chunk, "choices", None) or ():
                    if getattr(choice, "finish_reason", None):
                        finish_reason = str(choice.finish_reason)
                    delta = getattr(choice, "delta", None)
                    if delta is None:
                        continue
                    piece_r = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None) or ""
                    if not piece_r and hasattr(delta, "model_extra") and isinstance(delta.model_extra, dict):
                        piece_r = delta.model_extra.get("reasoning") or delta.model_extra.get("reasoning_content") or ""
                    piece_t = getattr(delta, "content", None) or ""
                    if piece_r:
                        reasoning_parts.append(str(piece_r))
                    if piece_t:
                        content_parts.append(str(piece_t))
                    accumulate_tool_call_deltas(calls, getattr(delta, "tool_calls", None))
                    if (piece_r or piece_t) and monitor.feed(f"{piece_r}{piece_t}"):
                        break
                if monitor.aborted:
                    break
        finally:
            close_fn = getattr(resp, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    looped = monitor.detected()
    if not looped and finish_reason is None:
        raise RuntimeError("Incomplete or truncated streaming completion (missing finish_reason)")
    content_s = "".join(content_parts)
    reasoning_s = "".join(reasoning_parts)
    tc_dicts = [] if looped else _finalized_tool_calls(calls)

    try:
        from openai.types.chat import ChatCompletionMessage
        from openai.types.chat.chat_completion_message_tool_call import (
            ChatCompletionMessageToolCall,
            Function,
        )

        sdk_calls = [
            ChatCompletionMessageToolCall(
                id=tc["id"],
                type="function",
                function=Function(name=tc["function"]["name"], arguments=tc["function"]["arguments"]),
            )
            for tc in tc_dicts
        ] or None
        msg_obj = ChatCompletionMessage(
            role="assistant",
            content=content_s if (content_s or sdk_calls is None) else None,
            tool_calls=sdk_calls,
        )
        if reasoning_s:
            try:
                setattr(msg_obj, "reasoning_content", reasoning_s)
            except Exception:
                pass
        return msg_obj, looped
    except Exception:
        ns_calls = [
            types.SimpleNamespace(
                id=tc["id"],
                type="function",
                function=types.SimpleNamespace(
                    name=tc["function"]["name"],
                    arguments=tc["function"]["arguments"],
                ),
            )
            for tc in tc_dicts
        ] or None
        return types.SimpleNamespace(
            role="assistant",
            content=content_s if (content_s or ns_calls is None) else None,
            tool_calls=ns_calls,
            reasoning_content=reasoning_s or None,
        ), looped

