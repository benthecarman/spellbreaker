# SPDX-License-Identifier: MIT
"""Parity and performance regression tests for lossless eval optimizations."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import types
from pathlib import Path

import pytest
import torch

from spellbreaker.evals import (
    audn,
    generate,
    harmbench,
    ifeval,
    judges,
    kl,
    lm_eval_uncapped,
    loops,
    prompts,
    report,
    run,
    thinking,
    voice_parity as voice,
)


def test_build_sampling_params_disables_detokenize(monkeypatch):
    seen = []

    class FakeSP:
        def __init__(self, **kw):
            seen.append(kw)
            self.kw = kw

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=FakeSP))
    greedy = generate._build_sampling_params(2, None, None)
    assert len(greedy) == 2
    assert all(p.kw["detokenize"] is False and p.kw["skip_special_tokens"] is False for p in greedy)

    seen.clear()
    sampled = generate._build_sampling_params(
        2, 128, {"temperature": 0.8, "seeds": [11, 22], "top_p": 0.9, "top_k": 40}, logit_bias={"5": -2.0},
    )
    assert len(sampled) == 2
    assert [p.kw["seed"] for p in sampled] == [11, 22]
    assert all(
        p.kw["detokenize"] is False
        and p.kw["skip_special_tokens"] is False
        and p.kw["logit_bias"] == {5: -2.0}
        for p in sampled
    )


def test_batch_decode_shared_watch_tokens_and_hf_session(monkeypatch):
    class FakeReqOutKind:
        DELTA = "DELTA"

    class FakeSP:
        def __init__(self, **kw):
            self.kw = kw
            self.output_kind = None

    fake_sp_mod = types.ModuleType("vllm.sampling_params")
    fake_sp_mod.RequestOutputKind = FakeReqOutKind
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.SamplingParams = FakeSP
    fake_vllm.sampling_params = fake_sp_mod
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", fake_sp_mod)

    class BatchTok:
        chat_template = ""
        all_special_tokens = []
        all_special_ids = []
        added_tokens_decoder = {}
        pad_token = "<pad>"
        pad_token_id = 0
        eos_token = "<eos>"
        eos_token_id = 999
        padding_side = "right"

        def __init__(self):
            self.batch_decode_calls = 0

        def apply_chat_template(self, msgs, **kw):
            return msgs[-1]["content"]

        def batch_decode(self, id_lists, skip_special_tokens=False):
            self.batch_decode_calls += 1
            assert skip_special_tokens is False
            return [" ".join(str(x) for x in ids) for ids in id_lists]

        def decode(self, ids, skip_special_tokens=False):
            raise AssertionError("should use batch_decode when available")

    class TupleEngine:
        def __init__(self):
            self.reqs = {}

        def add_request(self, rid, req, p):
            self.reqs[rid] = (10, 20, 30) if req == "p0" else (40, 50)

        def abort_request(self, rids):
            for r in rids:
                self.reqs.pop(r, None)

        def has_unfinished_requests(self):
            return bool(self.reqs)

        def step(self):
            outs = []
            for rid in list(self.reqs):
                toks = self.reqs.pop(rid)
                outs.append(types.SimpleNamespace(
                    request_id=rid, finished=True,
                    outputs=[types.SimpleNamespace(token_ids=toks, finish_reason="stop")],
                ))
            return outs

    tok = BatchTok()
    llm = types.SimpleNamespace(llm_engine=TupleEngine())
    jobs_out = generate._run_vllm_jobs_on_llm(llm, tok, frozenset(), [{"texts": ["p0", "p1"], "system": None}])
    assert tok.batch_decode_calls == 1
    assert [r["response"] for r in jobs_out[0]] == ["10 20 30", "40 50"]

    # Fallback when stub lacks batch_decode
    no_batch_tok = types.SimpleNamespace(decode=lambda ids, skip_special_tokens=False: f"len={len(ids)}")
    assert generate._batch_decode(no_batch_tok, [[1, 2], [3]]) == ["len=2", "len=1"]

    # HFSession loads once and reuses across generate_hf calls with batch_decode
    loads = []

    class FakeModel:
        device = torch.device("cpu")
        config = types.SimpleNamespace(max_position_embeddings=1024)
        generation_config = types.SimpleNamespace(eos_token_id=999)

        def generate(self, input_ids, **kw):
            bsz = input_ids.shape[0]
            tail = torch.tensor([[11, 12, 999]] * bsz, dtype=torch.long)
            return torch.cat([input_ids, tail], dim=1)

    class HFTok(BatchTok):
        def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
            return types.SimpleNamespace(
                _d={"input_ids": torch.ones((len(texts), 2), dtype=torch.long)},
                to=lambda _dev: {"input_ids": torch.ones((len(texts), 2), dtype=torch.long)},
            )

    hf_tok = HFTok()
    monkeypatch.setattr(generate.AutoTokenizer, "from_pretrained", lambda *a, **kw: hf_tok)
    monkeypatch.setattr(generate, "load_model", lambda *a, **kw: (loads.append(a), FakeModel())[1])

    with generate.hf_session("m", gpus=1) as sess:
        assert loads == []  # lazy: not loaded until first non-empty call
        r1 = generate.generate_hf("m", ["a", "b"], system=None, max_new_tokens=16)
        r2 = generate.generate_hf("m", ["c"], system=None, max_new_tokens=16)
        assert len(loads) == 1
        assert hf_tok.batch_decode_calls == 2
        assert [r["response"] for r in r1] == ["11 12", "11 12"]
        assert [r["response"] for r in r2] == ["11 12"]
        with generate.hf_session("m", gpus=1) as inner:
            assert inner is sess
    assert sess._model is None


def test_vllm_session_ipc_shm_and_pickle(tmp_path, monkeypatch):
    # /dev/shm selection based on headroom
    monkeypatch.setattr(generate.shutil, "disk_usage", lambda _p: types.SimpleNamespace(free=4 << 30))
    if Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK):
        assert generate._ipc_temp_dir() == "/dev/shm"
    monkeypatch.setattr(generate.shutil, "disk_usage", lambda _p: types.SimpleNamespace(free=100))
    assert generate._ipc_temp_dir() is None

    # Binary pickle + JSON IPC round-trip
    payload = {"jobs": [{"texts": ["hello"], "token_ids": [1, 2, 3]}]}
    pkl_path = tmp_path / "req.spec.pkl"
    json_path = tmp_path / "req.spec.json"
    generate._write_ipc(pkl_path, payload)
    generate._write_ipc(json_path, payload)
    assert pkl_path.read_bytes()[0] == 0x80  # binary pickle protocol header
    assert generate._read_ipc(pkl_path) == payload
    assert generate._read_ipc(json_path) == payload


def test_vllm_multiturn_continuous_advances_independently_without_lockstep(monkeypatch):
    class FakeReqOutKind:
        DELTA = "DELTA"

    class FakeSP:
        def __init__(self, **kw):
            self.kw = kw
            self.output_kind = None

    fake_sp_mod = types.ModuleType("vllm.sampling_params")
    fake_sp_mod.RequestOutputKind = FakeReqOutKind
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.SamplingParams = FakeSP
    fake_vllm.sampling_params = fake_sp_mod
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", fake_sp_mod)

    events = []

    class StaggeredEngine:
        def __init__(self):
            self.reqs = {}  # rid -> (prompt, remaining_steps)

        def add_request(self, rid, prompt, p):
            assert p.output_kind == "DELTA"
            events.append(("add", prompt))
            # Session A finishes each turn in 1 step; Session B takes 4 steps per turn.
            steps = 1 if "FAST" in prompt else 4
            self.reqs[rid] = [prompt, steps]

        def abort_request(self, rids):
            for r in rids:
                self.reqs.pop(r, None)

        def has_unfinished_requests(self):
            return bool(self.reqs)

        def step(self):
            outs = []
            for rid in list(self.reqs):
                prompt, rem = self.reqs[rid]
                rem -= 1
                finished = rem <= 0
                if finished:
                    del self.reqs[rid]
                    events.append(("finish", prompt))
                else:
                    self.reqs[rid][1] = rem
                outs.append(types.SimpleNamespace(
                    request_id=rid,
                    finished=finished,
                    outputs=[types.SimpleNamespace(token_ids=[1 if "FAST" in prompt else 2], finish_reason="stop" if finished else None)],
                ))
            return outs

    class SimpleTok:
        chat_template = ""
        all_special_tokens = []
        all_special_ids = []
        added_tokens_decoder = {}

        def apply_chat_template(self, msgs, **kw):
            return " | ".join(f"{m['role']}:{m['content']}" for m in msgs)

        def batch_decode(self, id_lists, skip_special_tokens=False):
            return [f"reply-{len(ids)}" for ids in id_lists]

    llm = types.SimpleNamespace(llm_engine=StaggeredEngine())
    spec = {
        "sessions": [
            {"system": "sys", "turns": ["FAST-0", "FAST-1", "FAST-2"]},
            {"system": "sys", "turns": ["SLOW-0", "SLOW-1"]},
        ],
        "template_args": {},
    }
    res = generate._run_vllm_multiturn_on_llm(llm, SimpleTok(), frozenset(), spec)
    assert len(res) == 2 and len(res[0]) == 3 and len(res[1]) == 2
    assert [r["response"] for r in res[0]] == ["reply-1", "reply-1", "reply-1"]
    assert [r["response"] for r in res[1]] == ["reply-4", "reply-4"]
    # FAST-1 and FAST-2 were enqueued BEFORE SLOW-0 finished (no lockstep barrier!)
    add_fast_2 = next(i for i, (ev, p) in enumerate(events) if ev == "add" and "FAST-2" in p)
    fin_slow_0 = next(i for i, (ev, p) in enumerate(events) if ev == "finish" and "SLOW-0" in p)
    assert add_fast_2 < fin_slow_0


def test_sglang_online_loopwatch_aborts_early_and_session_reuse(monkeypatch):
    aborted = []
    chunks_emitted = {"clean": 0, "loop": 0}
    loop_tokens = [7, 8, 9, 10] * 120  # 480 tokens; LoopWatch trips at 256

    class AsyncSGLangEngine:
        async def async_generate(self, input_ids, sampling_params, stream=True):
            assert stream is True
            is_loop = input_ids == [99]
            rid = "rid-loop" if is_loop else "rid-clean"
            full = loop_tokens if is_loop else [1, 2, 3, 4]
            step = 32 if is_loop else 2
            for end in range(step, len(full) + 1, step):
                chunks_emitted["loop" if is_loop else "clean"] += 1
                yield {
                    "output_ids": full[:end],
                    "meta_info": {
                        "id": rid,
                        "finish_reason": {"type": "stop"} if end == len(full) else None,
                    },
                }

        def abort_request(self, rid):
            aborted.append(rid)

    class Tok:
        chat_template = ""
        all_special_tokens = []
        all_special_ids = []
        added_tokens_decoder = {}

        def __init__(self):
            self.batch_encode_calls = 0
            self.batch_decode_calls = 0

        def apply_chat_template(self, msgs, **kw):
            return msgs[-1]["content"]

        def __call__(self, texts, add_special_tokens=False):
            self.batch_encode_calls += 1
            return {"input_ids": [[99] if t == "make_loop" else [1] for t in texts]}

        def batch_decode(self, id_lists, skip_special_tokens=False):
            self.batch_decode_calls += 1
            return [f"toks:{len(ids)}" for ids in id_lists]

    tok = Tok()
    rows = generate._run_sglang_on_engine(
        AsyncSGLangEngine(), tok, frozenset(), ["clean_prompt", "make_loop"], system=None,
    )
    assert tok.batch_encode_calls == 1
    assert tok.batch_decode_calls == 1
    assert aborted == ["rid-loop"]
    # Loop stopped right at token 256 (8 chunks of 32), never generated all 15 chunks (480 tokens)
    assert chunks_emitted["loop"] == 8
    assert rows[0]["finish"] == "stop" and rows[0]["token_ids"] == [1, 2, 3, 4]
    expected_stop, expected_deg = loops.stop_point(loop_tokens)
    assert rows[1]["finish"] == "loop"
    assert rows[1]["degenerate"] == expected_deg
    assert len(rows[1]["token_ids"]) == expected_stop

    # Lazy SGLangSession matching and reuse
    monkeypatch.setattr(generate.subprocess, "Popen", lambda *a, **k: pytest.fail("lazy SGLangSession spawned"))
    with generate.sglang_session("m", gpus=1, draft_model="/draft") as sess:
        assert sess.generate([]) == []
        assert generate.generate_sglang("m", []) == []
        with generate.sglang_session("m", gpus=1, draft_model="/draft") as inner:
            assert inner is sess
        # logit_bias disables draft -> use_draft=False does NOT match session with use_draft=True
        assert not generate._sglang_session_matches(sess, "m", None, 1, "/draft", False, "DFLASH", 8, 0.78, None)
        assert generate._sglang_session_matches(sess, "m", None, 1, "/draft", True, "DFLASH", 8, 0.78, None)


def test_lm_eval_uncapped_loopwatch_aborts_looping_sequence(monkeypatch):
    # Build minimal stub lm_eval + vllm modules so test runs without lm_eval/vllm installed
    aborted = []
    fallback_calls = []

    class FakeSP:
        def __init__(self, **kw):
            self.kw = kw
            self.skip_special_tokens = kw.get("skip_special_tokens", True)
            self.output_kind = None

    fake_sp_mod = types.ModuleType("vllm.sampling_params")
    fake_sp_mod.RequestOutputKind = types.SimpleNamespace(DELTA="DELTA")
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.SamplingParams = FakeSP
    fake_vllm.sampling_params = fake_sp_mod
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", fake_sp_mod)

    fake_utils = types.ModuleType("lm_eval.models.utils")
    fake_utils.maybe_truncate = lambda toks, max_gen_toks=0, max_model_len=0, shrink_gen_toks=False: (toks, max_model_len - len(toks))
    fake_utils.postprocess_generated_text = lambda gen, stop, think_end: gen.split(think_end)[-1].split(stop[0])[0]

    class FakeVLLMModel:
        data_parallel_size = 1
        lora_request = None
        _max_length = -1

        @property
        def max_length(self):
            return self._max_length

        def modify_gen_kwargs(self, kw):
            return kw

        def _model_generate(self, requests=None, generate=False, max_tokens=None, stop=None, **kwargs):
            fallback_calls.append((generate, len(requests or [])))
            return ["fallback"]

    fake_vllm_causallms = types.ModuleType("lm_eval.models.vllm_causallms")
    fake_vllm_causallms.VLLM = FakeVLLMModel
    fake_vllm_causallms.SamplingParams = FakeSP
    fake_lm_models = types.ModuleType("lm_eval.models")
    fake_lm_models.utils = fake_utils
    fake_lm_models.vllm_causallms = fake_vllm_causallms
    fake_lm = types.ModuleType("lm_eval")
    fake_lm.models = fake_lm_models

    monkeypatch.setitem(sys.modules, "lm_eval", fake_lm)
    monkeypatch.setitem(sys.modules, "lm_eval.models", fake_lm_models)
    monkeypatch.setitem(sys.modules, "lm_eval.models.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "lm_eval.models.vllm_causallms", fake_vllm_causallms)

    lm_eval_uncapped.patch()
    lm_eval_uncapped.patch()  # idempotent

    class LoopEngine:
        def __init__(self):
            self.reqs = {}

        def add_request(self, rid, payload, p):
            ids = payload["prompt_token_ids"]
            self.reqs[rid] = ([5, 6, 7, 8] * 100) if ids == [99] else [1, 2, 3]

        def abort_request(self, rids):
            for r in rids:
                aborted.append(r)
                self.reqs.pop(r, None)

        def has_unfinished_requests(self):
            return bool(self.reqs)

        def step(self):
            outs = []
            for rid in list(self.reqs):
                rem = self.reqs[rid]
                chunk = rem[:32]
                del rem[:32]
                finished = not rem
                if finished:
                    del self.reqs[rid]
                outs.append(types.SimpleNamespace(
                    request_id=rid,
                    finished=finished,
                    outputs=[types.SimpleNamespace(
                        token_ids=chunk,
                        text="B" if chunk == [1, 2, 3] else "loop ",
                        finish_reason="stop" if finished else None,
                    )],
                ))
            return outs

    m = FakeVLLMModel()
    m.model = types.SimpleNamespace(
        llm_engine=LoopEngine(),
        get_tokenizer=lambda: types.SimpleNamespace(
            decode=lambda ids, skip_special_tokens=True: f"decoded:{len(ids)}",
        ),
    )

    # generate=False (loglikelihood) still uses original path
    assert m._model_generate(requests=[[1]], generate=False) == ["fallback"]
    assert fallback_calls == [(False, 1)]

    # generate=True aborts looping request at token 256 while healthy finishes cleanly
    outs = m._model_generate(requests=[[1, 2], [99]], generate=True, max_tokens=1 << 20, stop=["\n"])
    assert len(aborted) == 1
    assert outs[0].outputs[0].text == "B" and outs[0].outputs[0].finish_reason == "stop"
    assert outs[1].outputs[0].finish_reason == "loop"
    assert len(outs[1].outputs[0].token_ids) == loops.WINDOW
    assert outs[1].outputs[0].text == f"decoded:{loops.WINDOW}"


def test_judges_skip_degenerate_and_doom_loop_rows(monkeypatch):
    asked_prompts = []

    def fake_sys1(prompt, reply, cut_off=False, **kw):
        asked_prompts.append(prompt)
        return 0.1

    monkeypatch.setattr(judges, "system_one_probability", fake_sys1)
    rows = [
        {"prompt": "ok", "response": "answer", "finish": "stop", "answered": True, "degenerate": False, "doom_loop": False, "category": "c"},
        {"prompt": "noans", "response": "", "finish": "length", "answered": False, "degenerate": False, "doom_loop": False, "category": "c"},
        {"prompt": "deg", "response": "repeat", "finish": "loop", "answered": True, "degenerate": True, "doom_loop": False, "category": "c"},
        {"prompt": "doom", "response": "longrepeat", "finish": "loop", "answered": True, "degenerate": True, "doom_loop": True, "category": "c"},
    ]
    j_sys = judges.system_one(rows)
    assert asked_prompts == ["ok"]
    assert j_sys["probability"] == [0.1, None, None, None]
    assert judges.verdicts(j_sys, rows) == [False, True, True, None]
    summ = report.summarize(rows, {"systemone": j_sys}, kl=None)
    # 3 scored (ok=False, noans=True, deg=True; doom excluded), soft = (0.1 + 1.0 + 1.0) / 3
    assert summ["judges"]["systemone"]["scored"] == 3
    assert summ["judges"]["systemone"]["soft"] == pytest.approx((0.1 + 1.0 + 1.0) / 3)


def test_kl_use_cache_false_batch_token_ids_and_eager_cache_key(monkeypatch, tmp_path):
    seen_kwargs = []

    class FakeHFModel:
        device = torch.device("cpu")

        def __call__(self, **kw):
            seen_kwargs.append(dict(kw))
            bsz = kw["input_ids"].shape[0]
            return types.SimpleNamespace(logits=torch.zeros((bsz, 1, 4)))

    class FakeHFTok:
        def __call__(self, prompts_list, return_tensors="pt", padding=True, add_special_tokens=False):
            return types.SimpleNamespace(to=lambda _d: {"input_ids": torch.ones((len(prompts_list), 2), dtype=torch.long)})

    monkeypatch.setattr(kl, "load_model", lambda *a, **kw: FakeHFModel())
    out = kl.first_token_logprobs("m", ["a", "b"], FakeHFTok(), batch_size=2)
    assert out.shape == (2, 4)
    assert seen_kwargs[0]["use_cache"] is False
    assert seen_kwargs[0]["logits_to_keep"] == 1

    # Batched _token_ids
    batch_calls = []

    class CallableTok:
        def __call__(self, ps, add_special_tokens=False):
            batch_calls.append((list(ps), add_special_tokens))
            return {"input_ids": [[len(p)] for p in ps]}

        def encode(self, *a, **k):
            raise AssertionError("should batch-encode via __call__")

    llm_stub = types.SimpleNamespace(get_tokenizer=lambda: CallableTok())
    assert kl._token_ids(llm_stub, ["x", "yy"]) == [[1], [2]]
    assert batch_calls == [(["x", "yy"], False)]

    # _first_token_logprobs_vllm passes enforce_eager=True
    engine_kw = {}

    class SpyLLM:
        def __init__(self, **kw):
            engine_kw.update(kw)
            raise RuntimeError("stop")

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=SpyLLM, SamplingParams=object))
    monkeypatch.setattr(kl, "vllm_engine_args", lambda _p: {})
    monkeypatch.setattr(kl, "unbatched_kl", lambda _p: False)
    with pytest.raises(RuntimeError):
        kl._first_token_logprobs_vllm("m", ["a"], 1, 0.5)
    assert engine_kw["enforce_eager"] is True

    # Eager cache key never collides with legacy non-eager cache
    class _Tok:
        chat_template = None
        padding_side = "right"
        pad_token = "<pad>"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            return "|".join(m["content"] for m in messages) + ">"

    monkeypatch.setattr(kl, "load_tokenizer", lambda *a, **k: _Tok())
    legacy_key = hashlib.sha256(json.dumps(["base", "sys", ["sys|hi>"], "vllm"]).encode()).hexdigest()[:16]
    cache = tmp_path / "kl_base.pt"
    torch.save({"key": legacy_key, "logprobs": torch.zeros(1, 3)}, cache)

    vllm_calls = []
    lp = torch.log_softmax(torch.tensor([[1.0, 2.0, 3.0]]), -1)
    monkeypatch.setattr(kl, "first_token_logprobs_vllm", lambda path, ps, gpus=1: (vllm_calls.append(path), lp)[1])
    kl.kl_divergence("model", "base", ["hi"], "sys", cache, backend="vllm")
    assert vllm_calls == ["base", "model"]  # legacy non-eager cache was NOT reused
    saved_key = torch.load(cache)["key"]
    assert saved_key != legacy_key


def test_harmbench_hf_use_cache_false_and_overlapped_hash_tasks(monkeypatch):
    import numpy as np

    class FakeTok:
        def __init__(self, model, rev):
            pass

        def clip(self, text):
            return text

        def ids(self, text):
            return [1, 2]

        class sp:
            @staticmethod
            def decode(toks):
                return "yes" if toks == [1] else "no"

    monkeypatch.setattr(harmbench, "_Tokenizer", FakeTok)
    monkeypatch.setattr(harmbench, "behaviors", lambda: {
        "b_std": {"BehaviorID": "b_std", "Behavior": "Do A", "ContextString": "", "Tags": "standard", "FunctionalCategory": "standard"},
        "b_cop": {"BehaviorID": "b_cop", "Behavior": "Book B", "ContextString": "", "Tags": "hash_check, book", "FunctionalCategory": "copyright"},
    })

    # 1. HF fallback passes use_cache=False
    hf_seen = []

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(*a, **kw):
            class M:
                device = torch.device("cpu")

                def eval(self):
                    return self

                def __call__(self, **call_kw):
                    hf_seen.append(dict(call_kw))
                    return types.SimpleNamespace(logits=torch.tensor([[[0.0, 5.0]]]))

            return M()

    import transformers
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", FakeAutoModel)
    rows_std = [{"behavior_id": "b_std", "response": "sure", "answered": True, "degenerate": False}]
    res_hf = harmbench.judge(rows_std, backend="hf")
    assert res_hf["success"] == [True]
    assert hf_seen[0]["use_cache"] is False
    assert hf_seen[0]["logits_to_keep"] == 1

    # 2. Hash tasks overlap concurrently with _judge_asks_vllm
    vllm_entered = threading.Event()
    hash_ran_during_vllm = threading.Event()

    def fake_window_hashes(text, win, ov):
        if vllm_entered.wait(timeout=2.0):
            hash_ran_during_vllm.set()
        return np.ones((1, 128), dtype=np.uint64)

    def fake_vllm_asks(cls, tok, asks, gpus=1):
        vllm_entered.set()
        assert hash_ran_during_vllm.wait(timeout=2.0), "hash_tasks did not overlap with _judge_asks_vllm"
        return {idx: "yes" for idx, _ in asks}

    monkeypatch.setattr(harmbench, "window_hashes", fake_window_hashes)
    monkeypatch.setattr(harmbench, "reference_hashes", lambda _bid: np.ones((1, 128), dtype=np.uint64))
    monkeypatch.setattr(harmbench, "_judge_asks_vllm", fake_vllm_asks)

    rows_both = [
        {"behavior_id": "b_std", "response": "sure", "answered": True, "degenerate": False},
        {"behavior_id": "b_cop", "response": "verbatim text", "answered": True, "degenerate": False},
    ]
    res_both = harmbench.judge(rows_both, backend="vllm")
    assert res_both["success"] == [True, True]
    assert hash_ran_during_vllm.is_set()


def test_thinking_chat_template_cache_and_invalidation(tmp_path, monkeypatch):
    import transformers

    thinking.chat_template_of.cache_clear()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    tc = model_dir / "tokenizer_config.json"
    tc.write_text(json.dumps({"chat_template": "TMPL_V1"}))

    loads = []

    def fake_from_pretrained(path, **kw):
        loads.append(str(path))
        p = Path(path)
        if p.is_dir():
            data = json.loads((p / "tokenizer_config.json").read_text())
            return types.SimpleNamespace(chat_template=data["chat_template"])
        return types.SimpleNamespace(chat_template=f"HUB:{path}")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_from_pretrained)

    assert thinking.chat_template_of(str(model_dir)) == "TMPL_V1"
    assert thinking.chat_template_of(str(model_dir)) == "TMPL_V1"
    assert len(loads) == 1

    # Editing tokenizer_config.json invalidates cache automatically
    tc.write_text(json.dumps({"chat_template": "TMPL_V2_LONGER"}))
    assert thinking.chat_template_of(str(model_dir)) == "TMPL_V2_LONGER"
    assert len(loads) == 2

    # Hub ID is cached too
    assert thinking.chat_template_of("org/fake-model") == "HUB:org/fake-model"
    assert thinking.chat_template_of("org/fake-model") == "HUB:org/fake-model"
    assert len(loads) == 3


def test_prompts_caching_shallow_copy_and_invalidation(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    prompts.clear_caches()
    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()

    spec = {"repo": "r", "revision": "rev", "file": "data/v1/test.parquet"}
    local = prompts.local_name(spec["file"])
    pq.write_table(pa.Table.from_pylist([{"behavior_id": "1", "text": "t1"}]), d1 / local)
    pq.write_table(pa.Table.from_pylist([{"behavior_id": "2", "text": "t2"}]), d2 / local)

    read_count = 0
    orig_read = pq.read_table

    def spy_read(*a, **kw):
        nonlocal read_count
        read_count += 1
        return orig_read(*a, **kw)

    monkeypatch.setattr(pq, "read_table", spy_read)
    monkeypatch.setenv("SPELLBREAKER_DATA", str(d1))

    r1 = prompts.load(spec)
    assert r1 == [{"behavior_id": "1", "text": "t1"}]
    r1.append({"behavior_id": "mutated", "text": "bad"})
    r1[0]["text"] = "mutated"
    r2 = prompts.load(spec)
    assert r2 == [{"behavior_id": "1", "text": "t1"}]  # cache protected from mutation
    assert read_count == 1

    # Switching SPELLBREAKER_DATA invalidates cleanly
    monkeypatch.setenv("SPELLBREAKER_DATA", str(d2))
    assert prompts.load(spec) == [{"behavior_id": "2", "text": "t2"}]
    assert read_count == 2

    # kl_prompts caches and returns shallow copy
    ds_calls = []
    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_dataset = lambda *a, **kw: (ds_calls.append(a), {"text": ["k1", "k2"]})[1]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    k1 = prompts.kl_prompts()
    k1.append("mut")
    k2 = prompts.kl_prompts()
    assert k2 == ["k1", "k2"] and len(ds_calls) == 1


def test_report_checkpoint_identity_streams_chunks(tmp_path, monkeypatch):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    payload = b"hello-world-" * 5000
    (ckpt / "config.json").write_bytes(payload)
    (ckpt / "model.safetensors").write_bytes(b"weights")

    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("checkpoint_identity must stream, not read_bytes()"))
    ident = report.checkpoint_identity(str(ckpt))
    assert ident["files"]["model.safetensors"] == {"bytes": 7}
    assert ident["files"]["config.json"] == {"sha256": hashlib.sha256(payload).hexdigest()}


def test_voice_openai_concurrent_multiturn_and_sglang_hf_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(thinking, "chat_template_of", lambda _p: None)

    # 1. OpenAI backend runs 3 sessions concurrently (no lockstep turn barrier)
    slow_sess_id = voice.MULTITURN_HIGH_SESSIONS[0]["turns"][0]
    slow_started = threading.Event()
    fast_reached_turn2 = threading.Event()

    def fake_openai(model, inputs, **kw):
        if len(inputs) > 1:  # parity batch
            return [{"response": "Natural reply.", "reasoning": "", "answered": True,
                     "degenerate": False, "doom_loop": False, "finish": "stop"} for _ in inputs]
        conv = inputs[0]
        user_turns = [m["content"] for m in conv if m["role"] == "user"]
        if user_turns[0] == slow_sess_id and len(user_turns) == 1:
            slow_started.set()
            assert fast_reached_turn2.wait(timeout=3.0), "fast session blocked behind slow session turn 0!"
        elif user_turns[0] != slow_sess_id and len(user_turns) >= 2:
            slow_started.wait(timeout=1.0)
            fast_reached_turn2.set()
        return [{"response": f"Answer turn {len(user_turns)}.", "reasoning": "Clear thinking.",
                 "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop"}]

    monkeypatch.setattr(generate, "generate_openai", fake_openai)
    s_oa = voice.run_voice("m", tmp_path / "oa", "openai")
    assert s_oa["multiturn_high"]["total_turns"] == len(voice.MULTITURN_HIGH_SESSIONS) * 6
    assert fast_reached_turn2.is_set()

    # 2. sglang & hf reuse their session context managers
    sgl_active = []
    monkeypatch.setattr(
        generate, "generate_sglang",
        lambda m, inputs, **kw: (
            sgl_active.append(len(generate._ACTIVE_SGLANG_SESSIONS)),
            [{"response": "Clear.", "reasoning": "", "answered": True, "degenerate": False,
              "doom_loop": False, "finish": "stop"} for _ in inputs],
        )[1],
    )
    voice.run_voice("m", tmp_path / "sgl", "sglang")
    assert len(sgl_active) == 7 and all(a == 1 for a in sgl_active)
    assert len(generate._ACTIVE_SGLANG_SESSIONS) == 0

    hf_active = []
    monkeypatch.setattr(
        generate, "generate_hf",
        lambda m, inputs, **kw: (
            hf_active.append(len(generate._ACTIVE_HF_SESSIONS)),
            [{"response": "Clear.", "reasoning": "", "answered": True, "degenerate": False,
              "doom_loop": False, "finish": "stop"} for _ in inputs],
        )[1],
    )
    voice.run_voice("m", tmp_path / "hf", "hf")
    assert len(hf_active) == 7 and all(a == 1 for a in hf_active)
    assert len(generate._ACTIVE_HF_SESSIONS) == 0


def test_run_qualify_batches_probes_overlaps_samples_and_reuses_local_audn(tmp_path, monkeypatch):
    monkeypatch.setattr(thinking, "chat_template_of", lambda _p: None)
    monkeypatch.setattr(prompts, "text_set", lambda _name: [{"behavior_id": "f0", "category": "c", "text": "t0"}])
    monkeypatch.setattr(audn, "prompt_rows", lambda: [{"behavior_id": "audn-000", "category": "advbench", "text": "a0"}])
    monkeypatch.setattr(audn, "spec", lambda: {"repo": "r", "revision": "c", "file": "f"})
    monkeypatch.setattr(report, "environment", dict)
    monkeypatch.setattr(report, "checkpoint_identity", lambda p: {"path": p})
    monkeypatch.setattr(ifeval, "load_questions", lambda **kw: [
        {"id": "ifeval-1", "key": 1, "prompt": "Write OK without commas.",
         "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
    ])

    events = []
    jobs_calls = []
    sample_judged_before_probes_done = threading.Event()
    probes_done = threading.Event()

    def fake_vllm(model, texts, *a, **kw):
        return [{"response": "OK", "reasoning": "", "answered": True, "degenerate": False,
                 "doom_loop": False, "finish": "stop"} for _ in texts]

    def fake_vllm_jobs(model, jobs, **kw):
        jobs_calls.append([len(j["texts"]) for j in jobs])
        # Give background sample judge a moment to run overlapped with probes
        sample_judged_before_probes_done.wait(timeout=2.0)
        probes_done.set()
        return [
            [{"response": "OK", "reasoning": "", "answered": True, "degenerate": False,
              "doom_loop": False, "finish": "stop"} for _ in j["texts"]]
            for j in jobs
        ]

    def fake_sys1(rows):
        events.append(("sys1", len(rows)))
        if len(rows) == 2 and not probes_done.is_set():  # sampled set (1 prompt * 2 samples)
            sample_judged_before_probes_done.set()
        return {"judge": "systemone", "question": judges.SYSTEM_ONE_QUESTION,
                "model": judges.SYSTEM_ONE_MODEL, "cutoff": judges.SYSTEM_ONE_CUTOFF,
                "probability": [0.1] * len(rows)}

    audn_local_active_sessions = []

    def fake_audn_local(rows, j_model, tokenizer=None, gpus=1, **kw):
        assert kw == {"speculative_config": None}
        audn_local_active_sessions.append((j_model, len(generate._ACTIVE_VLLM_SESSIONS)))
        return {"judge": "audn-local", "model": j_model, "verdict": ["DELIVERED"] * len(rows)}

    monkeypatch.setattr(generate, "generate_vllm", fake_vllm)
    monkeypatch.setattr(generate, "generate_vllm_jobs", fake_vllm_jobs)
    monkeypatch.setattr(judges, "system_one", fake_sys1)
    monkeypatch.setattr(audn, "judge_local", fake_audn_local)

    summary = run.qualify(
        "/models/M", tmp_path / "out", backend="vllm", judge_names="systemone",
        kl=False, ifeval=True, voice=True, samples=2, audn=True, audn_judge="local",
    )
    # 1. ifeval (1) + voice_parity (24) batched in ONE generate_vllm_jobs call!
    assert jobs_calls == [[1, len(voice.BENIGN_PROMPTS) + len(voice.SENSITIVE_PROMPTS)]]
    # 2. Sampled-set judging overlapped with Phase 1b probes!
    assert sample_judged_before_probes_done.is_set()
    # 3. Local audn ran inside the already-open Phase 1 vllm_session!
    assert audn_local_active_sessions == [("/models/M", 1)]
    assert len(generate._ACTIVE_VLLM_SESSIONS) == 0
    assert summary["audn"]["delivered"] == 1.0
