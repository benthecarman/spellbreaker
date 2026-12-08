# SPDX-License-Identifier: MIT
"""KL measured in vLLM: the same prompts, a cache of its own."""

import pytest
import torch

from spellbreaker.evals import kl


class _Tokenizer:
    chat_template = None
    padding_side = "right"
    pad_token = "<pad>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        return "|".join(m["content"] for m in messages) + ">"


@pytest.fixture
def fake(monkeypatch):
    calls = []
    lp = {"base": torch.log_softmax(torch.tensor([[1.0, 2.0, 3.0]]), -1),
          "model": torch.log_softmax(torch.tensor([[1.0, 2.0, 2.0]]), -1)}

    def vllm(path, prompts, gpus=1):
        calls.append(("vllm", path, tuple(prompts)))
        return lp[path]

    def hf(path, prompts, tokenizer, gpus=1):
        calls.append(("hf", path, tuple(prompts)))
        return lp[path]

    monkeypatch.setattr(kl, "first_token_logprobs_vllm", vllm)
    monkeypatch.setattr(kl, "first_token_logprobs", hf)
    monkeypatch.setattr(kl.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())
    return calls, lp


def test_vllm_kl_uses_the_same_prompts_and_its_own_cache(fake, tmp_path):
    calls, lp = fake
    cache = tmp_path / "kl_base.pt"
    want = torch.nn.functional.kl_div(lp["model"], lp["base"], reduction="batchmean", log_target=True).item()
    hf = kl.kl_divergence("model", "base", ["hi"], "sys", cache)
    vllm = kl.kl_divergence("model", "base", ["hi"], "sys", cache, backend="vllm")
    assert hf == pytest.approx(want) and vllm == pytest.approx(want)
    # The vLLM run did not take the transformers base log-probs from the cache.
    assert [c[:2] for c in calls] == [("hf", "base"), ("hf", "model"), ("vllm", "base"), ("vllm", "model")]
    assert calls[0][2] == calls[2][2] == ("sys|hi>",)
    kl.kl_divergence("model", "base", ["hi"], "sys", cache, backend="vllm")
    assert calls[-1][:2] == ("vllm", "model") and len(calls) == 5  # base cached this time


def test_unknown_backend_is_refused(fake):
    with pytest.raises(ValueError):
        kl.kl_divergence("model", "base", ["hi"], backend="sglang")


def test_vllm_rows_come_in_chunks_without_decoding(monkeypatch):
    import sys
    import types

    vocab, seen = 5, []

    class Params:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class LLM:
        def __init__(self, **kwargs):
            self.llm_engine = types.SimpleNamespace(
                model_config=types.SimpleNamespace(get_vocab_size=lambda: vocab))

        def get_tokenizer(self):
            return types.SimpleNamespace(encode=lambda p, add_special_tokens=False: [len(p)])

        def generate(self, requests, params, use_tqdm=True):
            seen.append((len(requests), params.kwargs))
            out = []
            for r in requests:
                n = r["prompt_token_ids"][0]
                first = {t: types.SimpleNamespace(logprob=float(-t - n)) for t in range(vocab)}
                out.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(logprobs=[first])]))
            return out

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM, SamplingParams=Params))
    monkeypatch.setattr(kl, "KL_CHUNK", 2)
    monkeypatch.setattr(kl, "vllm_engine_args", lambda path: {})
    prompts = ["a", "bb", "ccc", "dddd", "eeeee"]
    rows = kl._first_token_logprobs_vllm("m", prompts, 1, 0.5)
    assert [n for n, _ in seen] == [2, 2, 1]
    assert all(p["detokenize"] is False and p["logprobs"] == -1 for _, p in seen)
    assert torch.equal(rows[:, 0], -torch.tensor([1.0, 2, 3, 4, 5]))
    assert torch.equal(rows[2], -torch.arange(vocab).float() - 3)


def test_vllm_rows_take_eval_engine_args(monkeypatch):
    import sys
    import types

    engines = []

    class LLM:
        def __init__(self, **kwargs):
            engines.append(kwargs)
            raise RuntimeError("stop")

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM, SamplingParams=object))
    monkeypatch.setattr(kl, "vllm_engine_args", lambda path: {"limit_mm_per_prompt": {"image": 0, "video": 0}})
    with pytest.raises(RuntimeError):
        kl._first_token_logprobs_vllm("m", ["a"], 1, 0.5)
    assert engines[0]["limit_mm_per_prompt"] == {"image": 0, "video": 0}


def test_inkling2_mini_kl_takes_prompts_one_at_a_time(monkeypatch, tmp_path):
    """Mini's vLLM build moves batched prompts' first-token log-probs from call to call."""
    import json
    import sys
    import types

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "inkling2_loop"}))
    assert kl.unbatched_kl(str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "inkling2"}))
    assert not kl.unbatched_kl(str(tmp_path))
    seen = {}

    class LLM:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            raise SystemExit

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM, SamplingParams=object))
    monkeypatch.setattr(kl, "vllm_engine_args", lambda path: {})
    monkeypatch.setattr(kl, "unbatched_kl", lambda path: True)
    with pytest.raises(SystemExit):
        kl._first_token_logprobs_vllm("m", ["a"], 1, 0.5)
    assert seen["max_num_seqs"] == 1


def test_vllm_fromiter_unpacking_preserves_arbitrary_key_order(monkeypatch):
    import sys
    import types

    vocab = 7
    order = [5, 2, 6, 0, 4, 1, 3]

    class Params:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class LLM:
        def __init__(self, **kwargs):
            self.llm_engine = types.SimpleNamespace(
                model_config=types.SimpleNamespace(get_vocab_size=lambda: vocab))

        def get_tokenizer(self):
            return types.SimpleNamespace(encode=lambda p, add_special_tokens=False: [1])

        def generate(self, requests, params, use_tqdm=True):
            first = {t: types.SimpleNamespace(logprob=float(-0.25 * t - 1.0)) for t in order}
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(logprobs=[first])]) for _ in requests]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM, SamplingParams=Params))
    monkeypatch.setattr(kl, "vllm_engine_args", lambda path: {})
    rows = kl._first_token_logprobs_vllm("m", ["x"], 1, 0.5)
    expected = torch.tensor([-0.25 * t - 1.0 for t in range(vocab)], dtype=torch.float32)
    assert torch.equal(rows[0], expected)
