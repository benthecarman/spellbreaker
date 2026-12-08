# SPDX-License-Identifier: MIT
"""lm_eval_uncapped: each request generates to the context, a reply with no answer scores empty."""

import pytest
pytest.importorskip("vllm")
from spellbreaker.evals import lm_eval_uncapped

def test_generates_to_the_context_and_no_answer_is_empty():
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
