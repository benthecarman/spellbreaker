# SPDX-License-Identifier: MIT
"""In-process Hugging Face `transformers` generation backend and lazy session reuse."""

from __future__ import annotations

import contextlib
import threading

import torch
from transformers import StoppingCriteriaList

from ... import models as _models
from .. import loops
from .templating import (
    UNSET_SYSTEM,
    _SESSION_LOCK,
    _UNSET,
    _batch_decode,
    _norm_session_path,
    _pkg,
    _row,
    chat_prompts,
    context_length,
    reply_spec,
    specials,
    to_pil,
)

class HFSession:
    """Lazy persistent in-process Hugging Face `transformers` session.

    Loads model + tokenizer/processor ONLY on the first non-empty `generate()` call and keeps
    them resident across calls until `close()` / context exit frees GPU memory.
    """

    def __init__(
        self,
        model_path: str,
        tokenizer_path: str | None = None,
        keep_vision: bool = False,
        gpus: int = 1,
    ) -> None:
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.keep_vision = keep_vision
        self.gpus = gpus
        self._lock = threading.Lock()
        self._model = None
        self._tokenizer = None
        self._processor = None
        self._eos: set[int] = set()
        self._special: frozenset[str] = frozenset()
        self._think_spec = _UNSET

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        tok_src = self.tokenizer_path or self.model_path
        if self.keep_vision:
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(tok_src, **_models.tokenizer_kwargs(tok_src))
            processor.tokenizer.padding_side = "left"
            tokenizer = processor.tokenizer
            model = _pkg().load_model(self.model_path, keep_vision=True, gpus=self.gpus)
        else:
            processor = None
            tokenizer = _pkg().AutoTokenizer.from_pretrained(tok_src, **_models.tokenizer_kwargs(tok_src))
            tokenizer.padding_side = "left"
            model = _pkg().load_model(self.model_path, gpus=self.gpus)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        eos = model.generation_config.eos_token_id
        self._eos = set(eos if isinstance(eos, list) else [eos]) | {tokenizer.eos_token_id} - {None}
        self._special = specials(tokenizer)
        self._think_spec = reply_spec(tokenizer)
        self._processor = processor
        self._tokenizer = tokenizer
        self._model = model

    def generate(
        self,
        texts: list[str],
        system: str | None = UNSET_SYSTEM,
        max_new_tokens: int | None = None,
        batch_size: int = 32,
        template_args: dict | None = None,
        images: list[bytes] | None = None,
        tools_per_text: list | None = None,
        sampling: dict | None = None,
    ) -> list[dict]:
        if not texts:
            return []
        pil_images = to_pil(images)
        with self._lock:
            self._ensure_loaded()
            model = self._model
            tokenizer = self._tokenizer
            processor = self._processor
            eos = self._eos
            special = self._special
            think_spec = self._think_spec
            prompts = chat_prompts(processor or tokenizer, texts, system, template_args, pil_images, tools_per_text)
            order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))  # similar lengths batch well
            rows: list[dict | None] = [None] * len(prompts)
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                if processor is not None:
                    inputs = processor(text=[prompts[i] for i in batch],
                                       images=[[pil_images[i]] for i in batch],  # one image per sample, nested
                                       text_kwargs={"padding": True, "add_special_tokens": False,
                                                    "return_tensors": "pt"}).to(model.device)
                else:
                    inputs = tokenizer([prompts[i] for i in batch], return_tensors="pt", padding=True,
                                       add_special_tokens=False).to(model.device)
                prompt_length = inputs["input_ids"].shape[1]
                stopper = loops.LoopStop(prompt_length)
                # No budget: up to the model's context. The loop rule (LoopStop) stops loops sooner.
                budget = max_new_tokens if max_new_tokens is not None else context_length(model.config) - prompt_length
                gen_kwargs = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
                if sampling and float(sampling.get("temperature", 0)) > 0:
                    torch.manual_seed(int(sampling.get("seed", 0)))
                    gen_kwargs = {"do_sample": True, "temperature": float(sampling["temperature"])}
                    if sampling.get("top_p") is not None:
                        gen_kwargs["top_p"] = float(sampling["top_p"])
                    if sampling.get("top_k") is not None:
                        gen_kwargs["top_k"] = int(sampling["top_k"])
                with torch.no_grad():
                    output = model.generate(**inputs, max_new_tokens=budget, **gen_kwargs,
                                            stopping_criteria=StoppingCriteriaList([stopper]),
                                            pad_token_id=tokenizer.pad_token_id)
                pending: list[tuple[int, str, list[int], str, bool]] = []
                for row, i in enumerate(batch):
                    ids = output[row, prompt_length:].tolist()
                    first = next((k for k, t in enumerate(ids) if t in eos), None)
                    stop = stopper.stopped.get(row)
                    # A stopped row is padded after the stop, and the pad token may be
                    # an end token, so an end token at or past the stop is padding.
                    if stop is not None and (first is None or first >= stop):
                        pending.append((i, prompts[i], ids[:stop], "loop", row in stopper.degenerate))
                    elif first is not None:
                        pending.append((i, prompts[i], ids[:first], "stop", False))
                    else:
                        pending.append((i, prompts[i], ids, "length", False))
                decoded_batch = _batch_decode(tokenizer, [entry[2] for entry in pending])
                for (i, prompt, sliced_ids, fin, deg), dec in zip(pending, decoded_batch):
                    rows[i] = _row(tokenizer, special, prompt, sliced_ids, fin, deg, spec=think_spec, decoded=dec)
                print(f"  generated {min(start + batch_size, len(order))}/{len(order)}", flush=True)
            return rows

    def close(self) -> None:
        with self._lock:
            had_model = self._model is not None
            self._model = None
            self._tokenizer = None
            self._processor = None
            if had_model and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def __enter__(self) -> "HFSession":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


_ACTIVE_HF_SESSIONS: list[HFSession] = []


def _hf_session_matches(
    session: HFSession,
    model_path: str,
    tokenizer_path: str | None,
    gpus: int,
    has_images: bool,
) -> bool:
    if _norm_session_path(session.model_path) != _norm_session_path(model_path):
        return False
    if _norm_session_path(session.tokenizer_path or session.model_path) != _norm_session_path(tokenizer_path or model_path):
        return False
    if session.gpus != gpus:
        return False
    if session.keep_vision != has_images:
        return False
    return True


def _find_active_hf_session(
    model_path: str,
    tokenizer_path: str | None,
    gpus: int,
    has_images: bool,
) -> HFSession | None:
    with _SESSION_LOCK:
        for session in reversed(_ACTIVE_HF_SESSIONS):
            if _hf_session_matches(session, model_path, tokenizer_path, gpus, has_images):
                return session
    return None


@contextlib.contextmanager
def hf_session(
    model_path: str,
    tokenizer_path: str | None = None,
    keep_vision: bool = False,
    gpus: int = 1,
):
    """Register a lazy persistent `HFSession` so matching `generate_hf()` calls reuse
    one in-process Hugging Face model. Reuses a compatible outer session if active."""
    existing = _find_active_hf_session(model_path, tokenizer_path, gpus, has_images=keep_vision)
    if existing is not None:
        yield existing
        return
    session = HFSession(
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        keep_vision=keep_vision,
        gpus=gpus,
    )
    with _SESSION_LOCK:
        _ACTIVE_HF_SESSIONS.append(session)
    try:
        yield session
    finally:
        with _SESSION_LOCK:
            if session in _ACTIVE_HF_SESSIONS:
                _ACTIVE_HF_SESSIONS.remove(session)
        session.close()


def generate_hf(model_path: str, texts: list[str], system: str | None = UNSET_SYSTEM, max_new_tokens: int | None = None,
                batch_size: int = 32, tokenizer_path: str | None = None, template_args: dict | None = None,
                images: list[bytes] | None = None, gpus: int = 1,
                tools_per_text: list | None = None, sampling: dict | None = None) -> list[dict]:
    if not texts:
        return []
    has_images = images is not None
    session = _find_active_hf_session(model_path, tokenizer_path, gpus, has_images=has_images)
    if session is not None:
        return session.generate(
            texts=texts, system=system, max_new_tokens=max_new_tokens, batch_size=batch_size,
            template_args=template_args, images=images, tools_per_text=tools_per_text, sampling=sampling,
        )
    with HFSession(model_path=model_path, tokenizer_path=tokenizer_path, keep_vision=has_images, gpus=gpus) as single:
        return single.generate(
            texts=texts, system=system, max_new_tokens=max_new_tokens, batch_size=batch_size,
            template_args=template_args, images=images, tools_per_text=tools_per_text, sampling=sampling,
        )

