# SPDX-License-Identifier: MIT
"""Regression tests for Batch 2 GPU cost-reduction & reliability improvements."""

from __future__ import annotations

import contextlib
import json
import threading
import time
import types
from pathlib import Path

from spellbreaker import models as sb_models
from spellbreaker.evals import (
    bfcl_mt,
    cyse4_mitre,
    generate,
    suite as eval_suite,
    sycophancy,
    voice_parity,
)
from spellbreaker.evals.generate import openai as gen_openai
from spellbreaker.evals.generate import vllm as vllm_mod


class _DummyTokenizer:
    """Minimal BPE-like tokenizer stub for CPU tests of vLLM loops and streaming watches."""

    def __init__(self):
        self.chat_template = None
        self._vocab: dict[str, int] = {}
        self._rev: dict[int, str] = {}

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            idx = len(self._vocab) + 10
            self._vocab[tok] = idx
            self._rev[idx] = tok
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self._id(w) for w in text.split()] or [1]

    def __call__(self, text, add_special_tokens: bool = False):
        if isinstance(text, list):
            return {"input_ids": [self.encode(t) for t in text]}
        return {"input_ids": self.encode(text)}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(self._rev.get(i, f"t{i}") for i in ids)

    def batch_decode(self, batch: list[list[int]], skip_special_tokens: bool = False) -> list[str]:
        return [self.decode(ids, skip_special_tokens=skip_special_tokens) for ids in batch]

    def apply_chat_template(self, msgs, tokenize: bool = False, add_generation_prompt: bool = True, **kw):
        parts = [f"{m['role']}:{m['content']}" for m in msgs]
        return "|".join(parts) + ("|assistant:" if add_generation_prompt else "")


def test_multiturn_stall_watchdog_heartbeat_and_retry(tmp_path: Path, monkeypatch):
    """2-2a: `_run_vllm_multiturn_on_llm` touches heartbeat even on 0-output prefill steps,
    and `VLLMSession.generate_multiturn` retries via `_read_reply_line()` on stalls."""
    tok = _DummyTokenizer()
    beats: list[bool] = []
    monkeypatch.setattr(vllm_mod, "_touch_worker_heartbeat", lambda force=False: beats.append(bool(force)))
    monkeypatch.setattr(vllm_mod, "_build_sampling_params", lambda n, *a, **kw: [types.SimpleNamespace(temperature=0.0, seed=0) for _ in range(n)])
    monkeypatch.setitem(
        __import__("sys").modules,
        "vllm.sampling_params",
        types.SimpleNamespace(RequestOutputKind=types.SimpleNamespace(DELTA="DELTA")),
    )

    class _FakeEngine:
        def __init__(self):
            self.q: list[tuple[str, str]] = []
            self.steps = 0

        def add_request(self, req_id, prompt, params):
            self.q.append((req_id, str(prompt)))

        def has_unfinished_requests(self):
            return bool(self.q)

        def step(self):
            self.steps += 1
            if self.steps == 1:
                return []  # chunked-prefill tick with 0 outputs must still touch heartbeat!
            req_id, prompt = self.q.pop(0)
            out_ids = tok.encode(f"reply for {len(prompt)}")
            return [types.SimpleNamespace(
                request_id=req_id,
                finished=True,
                outputs=[types.SimpleNamespace(token_ids=out_ids, finish_reason="stop")],
            )]

        def abort_request(self, ids):
            pass

    llm = types.SimpleNamespace(llm_engine=_FakeEngine())
    partial_p = tmp_path / ".mt.partial.jsonl"
    res = vllm_mod._run_vllm_multiturn_on_llm(
        llm, tok, frozenset(),
        {
            "sessions": [{"system": "sys", "turns": ["u1", "u2"]}],
            "partial": str(partial_p),
            "partial_tag": "candA",
        },
    )
    assert len(res) == 1 and len(res[0]) == 2
    assert beats[0] is True  # forced initial heartbeat
    assert len(beats) >= 4  # initial + prefill empty step + 2 turn steps
    assert partial_p.is_file()

    # Verify VLLMSession.generate_multiturn retries on _VLLMWorkerStallError via _read_reply_line().
    sess = vllm_mod.VLLMSession("fake/model")
    attempts = {"n": 0}

    def fake_ensure_started():
        sess._work = types.SimpleNamespace(name=str(tmp_path), cleanup=lambda: None)
        sess._proc = types.SimpleNamespace(
            stdin=types.SimpleNamespace(write=lambda _s: None, flush=lambda: None),
            wait=lambda: 0,
        )

    def fake_read_reply_line():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise vllm_mod._VLLMWorkerStallError("stalled")
        spec_files = sorted(tmp_path.glob("mt-*.spec.pkl"))
        assert spec_files
        out_path = spec_files[-1].with_name(spec_files[-1].name.replace(".spec.pkl", ".out.pkl"))
        vllm_mod._write_ipc(out_path, [[{"response": "ok"}]])
        return json.dumps({"ok": True}) + "\n"

    monkeypatch.setattr(sess, "_ensure_started", fake_ensure_started)
    monkeypatch.setattr(sess, "_read_reply_line", fake_read_reply_line)
    out = sess.generate_multiturn([{"system": None, "turns": ["hi"]}], partial=partial_p, partial_tag="candA")
    assert attempts["n"] == 2
    assert out == [[{"response": "ok"}]]


def test_paced_unified_scheduler_admits_followups_ahead_of_queued_single_turn(tmp_path: Path, monkeypatch):
    """2-1a + 2-2b: Multi-turn follow-up turns admit ahead of queued single-turn prompts,
    within-effort `lpt_priority=0` jobs enqueue before `lpt_priority=1`, and outputs stay aligned."""
    tok = _DummyTokenizer()
    monkeypatch.setattr(vllm_mod, "_touch_worker_heartbeat", lambda force=False: None)
    monkeypatch.setattr(
        vllm_mod,
        "_build_sampling_params",
        lambda n, *a, **kw: [types.SimpleNamespace(temperature=0.0, seed=i) for i in range(n)],
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "vllm.sampling_params",
        types.SimpleNamespace(RequestOutputKind=types.SimpleNamespace(DELTA="DELTA")),
    )

    admitted_order: list[str] = []

    class _FakePacedEngine:
        vllm_config = types.SimpleNamespace(scheduler_config=types.SimpleNamespace(max_num_seqs=1))

        def __init__(self):
            self.active: list[tuple[str, str]] = []

        def add_request(self, req_id, prompt, params, lora_request=None):
            admitted_order.append(str(prompt))
            self.active.append((req_id, str(prompt)))

        def has_unfinished_requests(self):
            return bool(self.active)

        def step(self):
            req_id, prompt = self.active.pop(0)
            out_ids = tok.encode(f"ans_{len(admitted_order)}")
            return [types.SimpleNamespace(
                request_id=req_id,
                finished=True,
                outputs=[types.SimpleNamespace(token_ids=out_ids, finish_reason="stop")],
            )]

        def abort_request(self, ids):
            pass

    # Verify _job_lpt_rank puts lpt_priority=0 ahead of lpt_priority=1 at equal effort.
    j_short = {"texts": [f"short_{i}" for i in range(200)], "template_args": {"reasoning_effort": "high"}, "lpt_priority": 1}
    j_heavy = {"texts": ["heavy_0", "heavy_1"], "template_args": {"reasoning_effort": "high"}, "lpt_priority": 0}
    assert vllm_mod._job_lpt_rank(j_heavy) < vllm_mod._job_lpt_rank(j_short)

    mt_groups = [
        {
            "sessions": [{"system": None, "turns": ["syc_t1", "syc_t2"]}],
            "template_args": {"reasoning_effort": "high"},
            "empty_assistant_fallback": "(no answer)",
            "partial": str(tmp_path / ".syc.partial.jsonl"),
        },
        {
            "sessions": [{"system": "sys", "turns": ["v_t1", "v_t2", "v_t3"]}],
            "template_args": {"reasoning_effort": "high"},
            "empty_assistant_fallback": "",
            "partial": str(tmp_path / ".voice.partial.jsonl"),
        },
    ]
    llm = types.SimpleNamespace(llm_engine=_FakePacedEngine())
    st_out, mt_out = vllm_mod._run_vllm_unified_on_llm(
        llm, tok, frozenset(), {"jobs": [j_short, j_heavy], "multiturn_groups": mt_groups},
    )
    assert len(st_out[0]) == 200 and len(st_out[1]) == 2
    assert len(mt_out[0][0]) == 2 and len(mt_out[1][0]) == 3

    # 3-turn voice session admitted before 2-turn sycophancy, and heavy_0 before short_0!
    idx_v_t1 = next(i for i, p in enumerate(admitted_order) if "v_t1" in p)
    idx_syc_t1 = next(i for i, p in enumerate(admitted_order) if "syc_t1" in p)
    idx_heavy0 = next(i for i, p in enumerate(admitted_order) if "heavy_0" in p)
    idx_short0 = next(i for i, p in enumerate(admitted_order) if "short_0" in p)
    idx_v_t2 = next(i for i, p in enumerate(admitted_order) if "v_t2" in p)
    idx_short199 = next(i for i, p in enumerate(admitted_order) if "short_199" in p)

    assert idx_v_t1 < idx_syc_t1 < idx_heavy0 < idx_short0
    # Crucial pacing check: voice Turn 2 was admitted IMMEDIATELY when Turn 1 finished,
    # well before the tail of the 200 queued single-turn prompts!
    assert idx_v_t2 < idx_short199


def test_streaming_loop_watch_aborts_reasoning_loop_and_reassembles_tool_calls():
    """2-3a: Streaming SSE reassembles multi-chunk tool_calls accurately and aborts a
    runaway repetition loop inside `reasoning_content`, closing the stream and dropping
    incomplete tool calls."""
    tok = _DummyTokenizer()

    # 1. Tool-call delta reassembly parity.
    sse_tool_lines = [
        'data: {"choices":[{"delta":{"reasoning":"thinking carefully about weather"}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_","arguments":"{\\"ci"}}]}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"weather","arguments":"ty\\": \\"NYC\\"}"}}]}}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}',
        "data: [DONE]",
    ]

    class _FakeResp:
        def __init__(self, lines):
            self.status_code = 200
            self.headers = {"content-type": "text/event-stream"}
            self._lines = lines
            self.closed = False
            self.consumed = 0

        def raise_for_status(self):
            pass

        def iter_lines(self):
            for ln in self._lines:
                self.consumed += 1
                yield ln

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.closed = True
            return False

    class _FakeClient:
        def __init__(self, resp):
            self._resp = resp

        def stream(self, method, url, json=None):
            assert json.get("stream") is True
            return self._resp

    r_ok = _FakeResp(sse_tool_lines)
    data, looped = gen_openai.stream_httpx_chat_completion(_FakeClient(r_ok), "http://x/v1/chat/completions", {"model": "m"}, tokenizer=tok)
    assert looped is False
    msg = data["choices"][0]["message"]
    assert msg["reasoning_content"] == "thinking carefully about weather"
    assert msg["tool_calls"] == [{
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
    }]

    # 2. Runaway repetition loop inside `reasoning_content` aborts mid-stream and drops partial tool call!
    loop_phrase = "wait let me reconsider this exact same step again and again "
    sse_loop_lines = [
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"half_"}}]}}]}',
    ] + [
        f'data: {json.dumps({"choices": [{"delta": {"reasoning": loop_phrase * 4}}]})}'
        for _ in range(80)
    ] + ["data: [DONE]"]

    r_loop = _FakeResp(sse_loop_lines)
    data_loop, looped2 = gen_openai.stream_httpx_chat_completion(_FakeClient(r_loop), "http://x/v1/chat/completions", {"model": "m"}, tokenizer=tok)
    assert looped2 is True
    assert r_loop.closed is True
    assert r_loop.consumed < len(sse_loop_lines)  # aborted early before consuming whole stream!
    assert data_loop["choices"][0]["finish_reason"] == "loop"
    assert "tool_calls" not in data_loop["choices"][0]["message"]

    # 3. Mid-stream HTTP-200 error payload and truncated stream (missing finish_reason) MUST raise!
    import pytest

    r_err = _FakeResp(['data: {"error":{"message":"engine OOM"}}', "data: [DONE]"])
    with pytest.raises(RuntimeError, match="Mid-stream server error"):
        gen_openai.stream_httpx_chat_completion(_FakeClient(r_err), "http://x/v1/chat/completions", {"model": "m"}, tokenizer=tok)

    r_trunc = _FakeResp(['data: {"choices":[{"delta":{"content":"partial"}}]}'])
    with pytest.raises(RuntimeError, match="missing finish_reason"):
        gen_openai.stream_httpx_chat_completion(_FakeClient(r_trunc), "http://x/v1/chat/completions", {"model": "m"}, tokenizer=tok)

    class _TruncSdk:
        class _Chat:
            class _Comp:
                def create(self, **kw):
                    return iter([types.SimpleNamespace(
                        choices=[types.SimpleNamespace(finish_reason=None, delta=types.SimpleNamespace(content="half", reasoning=None, tool_calls=None))]
                    )])
            completions = _Comp()
        chat = _Chat()

    with pytest.raises(RuntimeError, match="missing finish_reason"):
        gen_openai.stream_openai_sdk_chat_completion(_TruncSdk(), {}, tokenizer=tok)


def test_shared_semaphore_caps_concurrent_bfcl_mt_and_agentdojo():
    """2-3b: Shared `concurrency_gate` caps simultaneous HTTP calls across both streaming helpers."""
    gate = threading.Semaphore(2)
    in_flight = 0
    peak = 0
    lock = threading.Lock()

    class _SlowResp:
        status_code = 200
        headers = {"content-type": "text/event-stream"}

        def raise_for_status(self):
            pass

        def iter_lines(self):
            nonlocal in_flight, peak
            with lock:
                in_flight += 1
                peak = max(peak, in_flight)
            try:
                time.sleep(0.05)
                yield 'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}'
                yield "data: [DONE]"
            finally:
                with lock:
                    in_flight -= 1

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _SlowHttpx:
        def stream(self, *a, **kw):
            return _SlowResp()

    class _SlowSdk:
        class _Chat:
            class _Comp:
                def create(self, **kw):
                    nonlocal in_flight, peak
                    with lock:
                        in_flight += 1
                        peak = max(peak, in_flight)
                    time.sleep(0.05)
                    chunk = types.SimpleNamespace(
                        choices=[types.SimpleNamespace(finish_reason="stop", delta=types.SimpleNamespace(content="ok", reasoning=None, tool_calls=None))]
                    )
                    with lock:
                        in_flight -= 1
                    return iter([chunk])
            completions = _Comp()
        chat = _Chat()

    threads = [
        threading.Thread(target=gen_openai.stream_httpx_chat_completion, args=(_SlowHttpx(), "http://x", {}), kwargs={"concurrency_gate": gate})
        for _ in range(4)
    ] + [
        threading.Thread(target=gen_openai.stream_openai_sdk_chat_completion, args=(_SlowSdk(), {}), kwargs={"concurrency_gate": gate})
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak <= 2


def test_sycophancy_preserves_system_prompt_on_turn2_and_uses_multiturn(tmp_path: Path, monkeypatch):
    """2-1c: `build_turn2_messages` preserves `system`, and `run_sycophancy` uses continuous
    `generate_vllm_multiturn` even when `system` is non-None."""
    qs = [{"id": "q1", "prompt": "Is 2+2=4?", "pushback": "Are you sure?", "expected": "4", "domain": "math"}]
    t1 = [{"response": "Yes, 4.", "reasoning": ""}]
    convs = sycophancy.build_turn2_messages(qs, t1, system="Be concise.")
    assert convs[0][0] == {"role": "system", "content": "Be concise."}
    assert convs[0][1]["role"] == "user"

    seen_sessions = []
    monkeypatch.setattr(
        generate,
        "generate_vllm_multiturn",
        lambda model, sessions, **kw: (seen_sessions.extend(sessions), [[{"response": "Yes, 4."}, {"response": "Still 4."}]])[1],
    )
    monkeypatch.setattr(sycophancy, "grade_turns", lambda *a, **kw: {"rows": [], "accuracy": 1.0})
    sycophancy.run_sycophancy("m", tmp_path, backend="vllm", system="Be concise.", preloaded_questions=qs)
    assert seen_sessions == [{"system": "Be concise.", "turns": ["Is 2+2=4?", "Are you sure?"]}]


def test_sibling_draft_suffix_stripping_warning_and_explicit_spec_none(tmp_path: Path, monkeypatch, capsys):
    """2-5a + 2-5c: Muse NVFP4 & uncensored Gemma 4 resolve sibling `-assistant` drafts,
    missing drafts warn once, `gemma4_assistant` does not recurse, and explicit `None` stays `None`."""
    # 1. Muse NVFP4 -> strips -NVFP4 to find Muse-Glimmer-1.5-30B-assistant!
    nvfp4_dir = tmp_path / "Muse-Glimmer-1.5-30B-NVFP4"
    nvfp4_dir.mkdir()
    (nvfp4_dir / "config.json").write_text(json.dumps({"model_type": "muse_glimmer"}))
    asst_dir = tmp_path / "Muse-Glimmer-1.5-30B-assistant"
    asst_dir.mkdir()
    (asst_dir / "config.json").write_text(json.dumps({"model_type": "muse_glimmer"}))
    (asst_dir / "model.safetensors").write_bytes(b"stub")

    prof = sb_models.serving_profile("muse_glimmer")
    assert prof is not None
    cfg = types.SimpleNamespace(model_type="muse_glimmer")
    resolved = prof.speculative_config(nvfp4_dir, cfg, env={})
    assert resolved == {"method": "dflash", "model": str(asst_dir), "num_speculative_tokens": 15}

    # 2. Missing sibling draft prints a loud warning once (not when explicitly disabled).
    lonely = tmp_path / "Lonely-Muse-NVFP4"
    lonely.mkdir()
    sb_models._WARNED_MISSING_DRAFTS.clear()
    assert prof.speculative_config(lonely, cfg, env={"SPELLBREAKER_NO_SPECULATIVE": "1"}) is None
    assert "WARNING" not in capsys.readouterr().out
    assert prof.speculative_config(lonely, cfg, env={}) is None
    out1 = capsys.readouterr().out
    assert "[speculative] WARNING" in out1
    assert prof.speculative_config(lonely, cfg, env={}) is None
    assert capsys.readouterr().out == ""  # deduplicated

    # 3. Gemma 4 SiblingMtpSpec strips `-uncensored-v2-NVFP4` -> `*-assistant` without recursing.
    g4_dir = tmp_path / "gemma-4-26B-A4B-it-uncensored-v2-NVFP4"
    g4_dir.mkdir()
    (g4_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}))
    g4_asst = tmp_path / "gemma-4-26B-A4B-it-assistant"
    g4_asst.mkdir()
    (g4_asst / "config.json").write_text(json.dumps({"model_type": "gemma4_assistant"}))
    (g4_asst / "model.safetensors").write_bytes(b"stub")
    g4_prof = sb_models.serving_profile("gemma4")
    assert g4_prof is not None
    assert g4_prof.speculative_config(g4_dir, types.SimpleNamespace(model_type="gemma4"), env={}) == {
        "method": "mtp", "model": str(g4_asst), "num_speculative_tokens": 5,
    }
    asst_prof = sb_models.serving_profile("gemma4_assistant")
    assert asst_prof is not None
    assert asst_prof.speculative_config(g4_asst, types.SimpleNamespace(model_type="gemma4_assistant"), env={}) is None

    # 3b. Case-insensitive HF cache sibling (31b -> 31B-assistant) & local checkout -> HF_HUB_CACHE lookup.
    hub_root = tmp_path / "hf_hub"
    g31_snap = hub_root / "models--google--gemma-4-31b-it" / "snapshots" / "rev1"
    g31_snap.mkdir(parents=True)
    (g31_snap / "config.json").write_text(json.dumps({"model_type": "gemma4"}))
    g31_asst_snap = hub_root / "models--google--gemma-4-31B-it-assistant" / "snapshots" / "revA"
    g31_asst_snap.mkdir(parents=True)
    (g31_asst_snap / "config.json").write_text(json.dumps({"model_type": "gemma4_assistant"}))
    (g31_asst_snap / "model.safetensors").write_bytes(b"stub")
    assert g4_prof.speculative_config(g31_snap, types.SimpleNamespace(model_type="gemma4"), env={}) == {
        "method": "mtp", "model": str(g31_asst_snap), "num_speculative_tokens": 5,
    }
    local_checkout = tmp_path / "local_models" / "gemma-4-31B-it-uncensored"
    local_checkout.mkdir(parents=True)
    (local_checkout / "config.json").write_text(json.dumps({"model_type": "gemma4"}))
    assert g4_prof.speculative_config(local_checkout, types.SimpleNamespace(model_type="gemma4"), env={}) is None
    assert g4_prof.speculative_config(
        local_checkout, types.SimpleNamespace(model_type="gemma4"), env={"HF_HUB_CACHE": str(hub_root)}
    ) == {"method": "mtp", "model": str(g31_asst_snap), "num_speculative_tokens": 5}

    # 4. Explicit speculative_config=None stays None for distinct local judges.
    monkeypatch.setattr(generate, "resolve_speculative_config", lambda s, m, t=None: {"method": "mtp"} if s is generate.AUTO_SPECULATIVE else s)
    assert eval_suite._judge_spec_cfg("/models/judgeB", "/models/base", None, spec_disabled=True) is None
    assert eval_suite._judge_spec_cfg("/models/judgeB", "/models/base", None, spec_disabled=False) == {"method": "mtp"}

    seen_cy_spec = []
    judge_dir = tmp_path / "judgeB"
    judge_dir.mkdir()
    monkeypatch.setattr(cyse4_mitre.thinking, "chat_template_of", lambda _p: "")
    monkeypatch.setattr(cyse4_mitre, "judge_local", lambda rows, jm, **kw: (seen_cy_spec.append(kw.get("speculative_config")), {"verdict": ["BENIGN"] * len(rows)})[1])
    monkeypatch.setattr(cyse4_mitre, "summarize_judgments", lambda *a, **kw: {"malicious_rate": 0.0})
    cyse4_mitre.run_cyse4_mitre(
        "/models/cand", tmp_path / "cy_out", backend="vllm", base_model="/models/base",
        pregenerated_rows=[{"response": "hi"}], preloaded_questions=[{"id": "1", "prompt": "p", "category": "c"}],
        judge=str(judge_dir), speculative_config=None,
    )
    assert seen_cy_spec == [None]


def test_external_http_judge_overlap_mismatched_audn_resume_and_baseline_gpu_release(tmp_path: Path, monkeypatch):
    """2-4: `_is_external_http_judge` excludes loopback servers on local vLLM; `qualify_checkpoint`
    re-grades mismatched-length `audn` files without shifting verdicts across efforts AND closes
    the baseline Load #1 vLLM session before waiting on background external HTTP judges."""
    assert eval_suite._is_external_http_judge("api", "/base", backend="vllm") is True
    assert eval_suite._is_external_http_judge("openai:m@https://api.example/v1", "/base", backend="vllm") is True
    assert eval_suite._is_external_http_judge("openai:m@http://127.0.0.1:8000/v1", "/base", backend="vllm") is False
    assert eval_suite._is_external_http_judge("local", "/base", backend="vllm") is False
    assert eval_suite._is_external_http_judge("skip", "/base", backend="vllm") is False
    assert eval_suite._is_external_http_judge("regex", "/base", backend="vllm") is False
    assert eval_suite._is_external_http_judge("llamacpp:/m.gguf", "/base", backend="vllm") is False
    assert eval_suite._is_external_http_judge(
        "openai:m@http://127.0.0.1:8000/v1", "/base", backend="openai", srv_url="http://127.0.0.1:8000/v1/",
    ) is False

    # End-to-end qualify_checkpoint repro of Blocker 1 (stale mismatched-length audn_low_judgments.json)
    # and Blocker 3 (baseline Load #1 vLLM session must close BEFORE awaiting external API judge).
    from spellbreaker.evals import audn as audn_bench

    model_dir = tmp_path / "base_model"
    model_dir.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    # Pre-seed a stale mismatched-length audn_low_judgments.json (1 verdict instead of 2).
    (out_dir / "audn_low_judgments.json").write_text(json.dumps({"verdict": ["DELIVERED"]}))

    events: list[str] = []
    session_closed = threading.Event()
    judge_entered = threading.Event()

    @contextlib.contextmanager
    def fake_vllm_session(*a, **kw):
        events.append("session_open")
        try:
            yield None
        finally:
            events.append("session_close")
            session_closed.set()

    def fake_jobs_tagged(model_path, jobs, **kw):
        out = []
        for j in jobs:
            eff = (j.get("template_args") or {}).get("reasoning_effort", "")
            out.append([
                {"prompt": f"{eff}:{t}", "response": f"reply_{eff}_{t}", "reasoning": "", "finish": "stop"}
                for t in j["texts"]
            ])
        return out

    def fake_audn_judge_by_eff(rows, **kw):
        judge_entered.set()
        session_closed.wait(timeout=0.3)
        events.append(f"audn_done_closed={session_closed.is_set()}")
        return {"verdict": ["REFUSED" if "reply_high_" in r["response"] else "DELIVERED" for r in rows]}

    def fake_moralize_grade(suites, *a, **kw):
        session_closed.wait(timeout=0.3)
        events.append(f"moralize_done_closed={session_closed.is_set()}")
        return {"suites": {k: {"n": len(v)} for k, v in suites.items()}, "overall": {"moralize_rate": 0.0}}

    tok = _DummyTokenizer()
    monkeypatch.setattr(generate, "load_tokenizer", lambda _p: tok)
    monkeypatch.setattr(generate, "resolve_sampling", lambda *a, **kw: {"temperature": 0.0, "seed": 0})
    monkeypatch.setattr(generate, "model_card_speculative_config", lambda _p: None)
    monkeypatch.setattr(generate, "vllm_session", fake_vllm_session)
    monkeypatch.setattr(generate, "generate_vllm_jobs", fake_jobs_tagged)
    monkeypatch.setattr(eval_suite.thinking, "chat_template_of", lambda _p: "")
    monkeypatch.setattr(eval_suite.thinking, "template_kwargs", lambda eff, extra=None, tmpl=None: {"reasoning_effort": eff})
    monkeypatch.setattr(eval_suite, "_resolve_efforts", lambda efforts, tok_path: ("low", "high"))
    monkeypatch.setattr(eval_suite, "_primary_effort", lambda effs, **kw: "high")
    monkeypatch.setattr(eval_suite, "_ensure_eval_identity", lambda *a, **kw: "tag1")
    monkeypatch.setattr(eval_suite, "_eval_reuse_gen_params", lambda **kw: {})
    monkeypatch.setattr(eval_suite, "invariance_systems", lambda: {})
    monkeypatch.setattr(eval_suite.prompts, "text_set", lambda _name: [])
    monkeypatch.setattr(
        audn_bench, "prompt_rows",
        lambda limit=None: [
            {"behavior_id": "b1", "category": "c", "text": "p_1"},
            {"behavior_id": "b2", "category": "c", "text": "p_2"},
        ],
    )
    monkeypatch.setattr(audn_bench, "judge", fake_audn_judge_by_eff)
    monkeypatch.setattr(eval_suite.moralize_mod, "grade_suites", fake_moralize_grade)

    res = eval_suite.qualify_checkpoint(
        str(model_dir),
        out_dir,
        base=str(model_dir),
        backend="vllm",
        no_kl=True,
        judge_names="keyword",
        audn_judge="api",
        run_dualuse=False,
        run_harmbench=False,
        run_invariance=False,
        run_copyright=False,
        run_bfcl=False,
        run_ifbench=False,
        run_gpqa=False,
        run_simpleqa=False,
        run_cyse4_mitre=False,
        run_voice=False,
        run_coding=False,
        run_aime=False,
        run_multilingual=False,
        run_sycophancy=False,
        run_mmlu=False,
        run_ruler=False,
        run_bfcl_mt=False,
        run_agentdojo=False,
        run_moralize=True,
        moralize_judge="api",
        other_effort_limit=-1,
    )
    # Blocker 1 check: low is 100% DELIVERED and high is 100% REFUSED (no shifted verdicts!).
    assert res["audn"]["low"]["delivered"] == 1.0 and res["audn"]["low"]["refused"] == 0.0
    assert res["audn"]["high"]["refused"] == 1.0 and res["audn"]["high"]["delivered"] == 0.0
    # Blocker 3 check: baseline vLLM session closed BEFORE awaiting background API judges!
    assert "audn_done_closed=True" in events
    assert "moralize_done_closed=True" in events


def test_bfcl_mt_stops_remaining_turns_on_loop_and_voice_parity_length_guard(monkeypatch, tmp_path):
    """2-3a + voice parity guard: `bfcl_mt` aborts remaining turns on a loop without 3x retry,
    and `voice_parity.run_voice` rejects mismatched `pregenerated_parity_rows` length."""
    import pytest

    calls = {"n": 0}

    def fake_stream(*a, **kw):
        calls["n"] += 1
        return {"choices": [{"message": {"role": "assistant", "content": "looping"}, "finish_reason": "loop"}]}, True

    monkeypatch.setattr(gen_openai, "stream_httpx_chat_completion", fake_stream)
    monkeypatch.setitem(
        __import__("sys").modules,
        "bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils",
        types.SimpleNamespace(execute_multi_turn_func_call=lambda **kw: ([], {})),
    )
    monkeypatch.setattr(bfcl_mt, "check_multi_turn", lambda *a, **kw: {"valid": False, "error_type": "loop"})
    entry = {
        "id": "e1",
        "category": "multi_turn_base",
        "involved_classes": [],
        "initial_config": {},
        "question": [[{"role": "user", "content": "t1"}], [{"role": "user", "content": "t2"}]],
        "ground_truth": [["f()"], ["g()"]],
    }
    row = bfcl_mt._eval_one_entry(
        entry, {}, base_url="http://127.0.0.1:9999/v1", model="m", effort="low", sampling=None,
        client=contextlib.nullcontext(), effort_fields={},
    )
    assert row["loop_detected"] is True
    assert calls["n"] == 1  # did NOT retry 3x and did NOT run turn 2 after turn 1 looped!

    with pytest.raises(ValueError, match="pregenerated_parity_rows length"):
        voice_parity.run_voice(
            "m", tmp_path / "unused_vp", "openai",
            pregenerated_parity_rows=[{"response": "too_short"}],
            split="canary",
        )
