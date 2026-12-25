# SPDX-License-Identifier: MIT
"""lm_eval_uncapped: each request generates to the context, a reply with no answer scores empty."""

import sys
import types

import pytest

from spellbreaker.evals import lm_eval_uncapped, loops


def test_generates_to_the_context_and_no_answer_is_empty():
    pytest.importorskip("vllm")
    lm_eval_uncapped.patch()
    from lm_eval.models import vllm_causallms as v
    toks, n = v.maybe_truncate(list(range(100)), max_gen_toks=1 << 24, max_model_len=1000)
    assert len(toks) == 100 and n == 900
    assert v.postprocess_generated_text("thinking...", ["\n"], "<|content_text|>") == ""
    assert v.postprocess_generated_text("t<|content_text|>B\nmore", ["\n"], "<|content_text|>") == "B"
    class E:
        pass

    m = object.__new__(v.VLLM)
    m._max_length = -1
    m.data_parallel_size = 1
    m.model = E()
    m.model.llm_engine = E()
    m.model.llm_engine.model_config = E()
    m.model.llm_engine.model_config.max_model_len = 8896
    assert m.max_length == 8896


def test_model_generate_with_loops_accepts_per_request_sampling_params(monkeypatch):
    from types import SimpleNamespace
    import sys

    class _FakeSP:
        def __init__(self, skip_special_tokens=True):
            self.skip_special_tokens = skip_special_tokens
            self.output_kind = None

    class _FakeEngine:
        def __init__(self):
            self.reqs = []
            self.done = False

        def add_request(self, req_id, payload, sp):
            self.reqs.append((req_id, payload, sp))

        def has_unfinished_requests(self):
            return not self.done

        def step(self):
            self.done = True
            return [
                SimpleNamespace(
                    request_id=rid,
                    finished=True,
                    outputs=[SimpleNamespace(text=f"ans-{idx}", token_ids=[10 + idx], finish_reason="stop")],
                )
                for idx, (rid, _payload, _sp) in enumerate(self.reqs)
            ]

        def abort_request(self, _ids):
            pass

    class _FakeVLLM:
        @property
        def max_length(self):
            return 1024

        def _model_generate(self, requests=None, generate=False, sampling_params=None):
            raise AssertionError("should use patched loop-watch engine path")

    fake_mod = SimpleNamespace(VLLM=_FakeVLLM, SamplingParams=_FakeSP, maybe_truncate=lambda x, y, z: (x, y), postprocess_generated_text=lambda s, u, t=None: s)
    fake_utils = SimpleNamespace(postprocess_generated_text=lambda s, u, t=None: s, maybe_truncate=lambda *a, **k: (a[0], 0))
    fake_models = SimpleNamespace(vllm_causallms=fake_mod, utils=fake_utils)
    monkeypatch.setitem(sys.modules, "lm_eval.models.vllm_causallms", fake_mod)
    monkeypatch.setitem(sys.modules, "lm_eval.models.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "lm_eval.models", fake_models)
    monkeypatch.setitem(sys.modules, "lm_eval", SimpleNamespace(models=fake_models))

    from spellbreaker.evals import lm_eval_uncapped

    lm_eval_uncapped.patch()
    inst = _FakeVLLM()
    inst.data_parallel_size = 1
    inst.lora_request = None
    inst.model = SimpleNamespace(llm_engine=_FakeEngine(), get_tokenizer=lambda: None)

    out = inst._model_generate(
        requests=[[1, 2], [3, 4]],
        generate=True,
        sampling_params=[_FakeSP(True), _FakeSP(False)],
    )
    assert [r.outputs[0].text for r in out] == ["ans-0", "ans-1"]
    assert [r.outputs[0].finish_reason for r in out] == ["stop", "stop"]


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
