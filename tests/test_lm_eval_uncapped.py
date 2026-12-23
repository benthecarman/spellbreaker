# SPDX-License-Identifier: MIT
"""lm_eval_uncapped: each request generates to the context, a reply with no answer scores empty."""

import pytest
from spellbreaker.evals import lm_eval_uncapped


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
