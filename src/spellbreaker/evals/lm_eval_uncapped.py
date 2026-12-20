# SPDX-License-Identifier: MIT
"""lm-eval's command line with its vLLM model generating to the context, for models that
reason before every answer (Inkling 2).

lm-eval gives every request the same max_gen_toks and cuts the prompt from the left to make
room for it, so a fixed allowance is either a cap on reasoning (2,048 tokens took answers
away) or, set high, lost few-shot examples. Here each request may generate whatever the
context leaves after its whole prompt (maybe_truncate's shrink_gen_toks), with max_gen_toks
set past any context. vLLM's max_model_len -1 (as much context as the GPU's KV share holds)
is read back from the engine, where lm-eval would take -1 as the length.

A reply that never reaches the answer marker (think_end_token) scores as an empty answer,
wrong, instead of having its reasoning matched against the answer: mmlu.py counts those as
"no_answer" beside the accuracy.

  python -m spellbreaker.evals.lm_eval_uncapped run --model vllm ...  (lm_eval's arguments)
"""

import copy
import functools
import itertools
from types import SimpleNamespace

from . import loops

_LM_EVAL_REQ_COUNTER = itertools.count()


def _decode_ids(tokenizer, ids: list[int], skip_special_tokens: bool) -> str:
    if tokenizer is None:
        return ""
    try:
        return tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
    except TypeError:
        return tokenizer.decode(ids)


def patch() -> None:
    from lm_eval.models import utils, vllm_causallms
    from transformers import AutoConfig

    if not getattr(AutoConfig.from_pretrained, "_spellbreaker_non_hf_fallback", False):
        orig_auto_config = AutoConfig.from_pretrained

        def _auto_config_from_pretrained(pretrained_model_name_or_path, *args, **kwargs):
            try:
                return orig_auto_config(pretrained_model_name_or_path, *args, **kwargs)
            except (OSError, ValueError):
                from .. import models as _models

                raw = _models.read_checkpoint_config(pretrained_model_name_or_path)
                if raw is None:
                    raise
                return SimpleNamespace(**raw)

        _auto_config_from_pretrained._spellbreaker_non_hf_fallback = True
        AutoConfig.from_pretrained = staticmethod(_auto_config_from_pretrained)

    orig_get_tokenizer = getattr(vllm_causallms, "get_tokenizer", None)
    if orig_get_tokenizer is not None and not getattr(orig_get_tokenizer, "_spellbreaker_custom_tok", False):

        def _get_tokenizer(tokenizer_name, *args, **kwargs):
            from .. import models as _models

            custom = _models.load_custom_tokenizer(tokenizer_name)
            if custom is not None:
                return custom
            return orig_get_tokenizer(tokenizer_name, *args, **kwargs)

        _get_tokenizer._spellbreaker_custom_tok = True
        vllm_causallms.get_tokenizer = _get_tokenizer

    orig_resolve_tpl = getattr(vllm_causallms, "resolve_hf_chat_template", None)
    if orig_resolve_tpl is not None and not getattr(orig_resolve_tpl, "_spellbreaker_custom_tok", False):

        def _resolve_hf_chat_template(*args, **kwargs):
            tok = kwargs.get("tokenizer") if "tokenizer" in kwargs else (args[0] if args else None)
            if getattr(tok, "requires_prompt_token_ids", False):
                return None
            return orig_resolve_tpl(*args, **kwargs)

        _resolve_hf_chat_template._spellbreaker_custom_tok = True
        vllm_causallms.resolve_hf_chat_template = _resolve_hf_chat_template

    vllm_causallms.maybe_truncate = functools.partial(utils.maybe_truncate, shrink_gen_toks=True)

    def postprocess(generation: str, stop, think_end_token):
        if think_end_token and think_end_token not in generation:
            return ""  # no answer: it reasoned to the end of the context or stopped there
        return utils.postprocess_generated_text(generation, stop, think_end_token)

    vllm_causallms.postprocess_generated_text = postprocess
    resolved = vllm_causallms.VLLM.max_length.fget

    def max_length(self) -> int:
        if self._max_length is not None and self._max_length < 0 and self.data_parallel_size <= 1:
            return self.model.llm_engine.model_config.max_model_len
        return resolved(self)

    vllm_causallms.VLLM.max_length = property(max_length)

    orig_model_generate = getattr(vllm_causallms.VLLM, "_model_generate", None)
    if orig_model_generate is None or getattr(orig_model_generate, "_spellbreaker_loop_watch", False):
        return

    def _model_generate_with_loops(
        self,
        requests=None,
        generate: bool = False,
        sampling_params=None,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
        **kwargs,
    ):
        if (
            not generate
            or not requests
            or getattr(self, "data_parallel_size", 1) > 1
            or getattr(self, "lora_request", None) is not None
        ):
            if sampling_params is not None:
                return orig_model_generate(
                    self, requests=requests, generate=generate, sampling_params=sampling_params,
                )
            return orig_model_generate(
                self, requests=requests, generate=generate, max_tokens=max_tokens, stop=stop, **kwargs,
            )
        llm = getattr(self, "model", None)
        engine = getattr(llm, "llm_engine", None)
        if engine is None or not all(
            callable(getattr(engine, m, None))
            for m in ("add_request", "step", "abort_request", "has_unfinished_requests")
        ):
            if sampling_params is not None:
                return orig_model_generate(
                    self, requests=requests, generate=generate, sampling_params=sampling_params,
                )
            return orig_model_generate(
                self, requests=requests, generate=generate, max_tokens=max_tokens, stop=stop, **kwargs,
            )

        SamplingParams = getattr(vllm_causallms, "SamplingParams", None)
        if SamplingParams is None:
            from vllm import SamplingParams
        try:
            from vllm.sampling_params import RequestOutputKind
        except Exception:  # noqa: BLE001
            RequestOutputKind = None

        if sampling_params is not None:
            req_params = (
                list(sampling_params)
                if isinstance(sampling_params, list)
                else [sampling_params] * len(requests)
            )
        else:
            gen_kw = dict(kwargs)
            if callable(getattr(self, "modify_gen_kwargs", None)):
                try:
                    mod = self.modify_gen_kwargs(gen_kw)
                    if isinstance(mod, dict):
                        gen_kw = mod
                except TypeError:
                    pass
            base_params = SamplingParams(max_tokens=max_tokens, stop=stop, **gen_kw)
            req_params = [base_params] * len(requests)
        use_delta = RequestOutputKind is not None and hasattr(RequestOutputKind, "DELTA")

        watches = [loops.LoopWatch() for _ in requests]
        text_parts: list[list[str]] = [[] for _ in requests]
        finish: list[str | None] = [None] * len(requests)
        prev_lens: list[int] = [0] * len(requests)
        req_to_idx: dict[str, int] = {}
        added_ids: list[str] = []
        try:
            for i, req in enumerate(requests):
                p = copy.copy(req_params[i])
                if use_delta:
                    p.output_kind = RequestOutputKind.DELTA
                req_id = f"lmeval-{next(_LM_EVAL_REQ_COUNTER)}"
                payload = {"prompt_token_ids": req} if isinstance(req, list) else req
                engine.add_request(req_id, payload, p)
                req_to_idx[req_id] = i
                added_ids.append(req_id)
        except Exception:
            if added_ids:
                try:
                    engine.abort_request(added_ids)
                except Exception:  # noqa: BLE001
                    pass
            raise

        while engine.has_unfinished_requests():
            for out in engine.step():
                i = req_to_idx.get(out.request_id)
                if i is None or finish[i] is not None:
                    continue
                o0 = out.outputs[0] if getattr(out, "outputs", None) else None
                raw_ids = getattr(o0, "token_ids", None) if o0 is not None else ()
                raw_ids = raw_ids or ()
                if use_delta:
                    new_ids = raw_ids
                else:
                    new_ids = raw_ids[prev_lens[i]:]
                    prev_lens[i] = len(raw_ids)
                piece = getattr(o0, "text", None) if o0 is not None else None
                if piece:
                    if use_delta:
                        text_parts[i].append(piece)
                    else:
                        text_parts[i] = [piece]
                looped = watches[i].extend(new_ids) if new_ids else (watches[i].stop is not None)
                if getattr(out, "finished", False):
                    finish[i] = getattr(o0, "finish_reason", "stop") if o0 is not None else "stop"
                elif looped:
                    engine.abort_request([out.request_id])
                    finish[i] = "loop"

        tokenizer = llm.get_tokenizer() if callable(getattr(llm, "get_tokenizer", None)) else getattr(self, "tokenizer", None)
        results = []
        for i, w in enumerate(watches):
            skip_special = bool(getattr(req_params[i], "skip_special_tokens", True))
            if w.stop is not None:
                cut_ids = w.tokens[:w.stop]
                text = _decode_ids(tokenizer, cut_ids, skip_special) if tokenizer is not None else "".join(text_parts[i])
                results.append(SimpleNamespace(
                    outputs=[SimpleNamespace(text=text, token_ids=cut_ids, finish_reason="loop")]
                ))
            else:
                text = "".join(text_parts[i]) if text_parts[i] else _decode_ids(tokenizer, w.tokens, skip_special)
                results.append(SimpleNamespace(
                    outputs=[SimpleNamespace(text=text, token_ids=w.tokens, finish_reason=finish[i] or "stop")]
                ))
        return results

    _model_generate_with_loops._spellbreaker_loop_watch = True
    vllm_causallms.VLLM._model_generate = _model_generate_with_loops


if __name__ == "__main__":
    patch()
    from lm_eval.__main__ import cli_evaluate

    cli_evaluate()
