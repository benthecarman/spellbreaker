# SPDX-License-Identifier: MIT
"""Thinking modes, and separating a reply's reasoning from its answer.

A mode is off, on, or a reasoning effort (minimal ... max). It reaches the
model through the chat template's own switches: `enable_thinking` (Qwen,
GLM, Gemma 4), `thinking` (some templates use this name) and
`reasoning_effort` (gpt-oss, others). A template ignores the variables it
does not use, so one mode works across models; anything model-specific goes
through extra template arguments (e.g. DeepSeek's `thinking_mode`).

Some templates turn thinking off only through the effort: Inkling 2 ignores
`enable_thinking` and thinks at effort 0.9 unless `reasoning_effort` is
"none". When the model's template knows a "none" effort, off sends it too;
other models' arguments are unchanged.

Judges grade only the final answer. The reasoning formats recognised are
those Heretic knows plus Gemma 4's:
  <think> ... </think>                     Qwen, DeepSeek, GLM, Kimi
  <|channel>thought ... <channel|>         Gemma 4
  <|channel|>analysis<|message|> ... <|channel|>final<|message|>   gpt-oss
  <thought> ... </thought>, [THINK] ... [/THINK]
  <|content_thinking|> ... <|end_message|><|message_model|><|content_text|>   Inkling 2
  <ctrl1> ... <ctrl2>                      Amazon Ergo
A reply whose reasoning never closes has no answer: it ran out of tokens
while thinking. Inkling 2 thinks even at effort "none", briefly, so its
replies with thinking off still carry a reasoning block.
"""

import functools
import re
import threading
import weakref
from pathlib import Path

from .. import models as _models
from ..models import ThinkingSpec

MODES = ("off", "on", "minimal", "low", "medium", "high", "xhigh", "max")


@functools.lru_cache(maxsize=64)
def _special_pattern(tokens: frozenset[str]) -> re.Pattern[str] | None:
    """Cached single-pass regex removing every non-empty token in `tokens`, longest first."""
    ordered = sorted((t for t in tokens if t), key=len, reverse=True)
    if not ordered:
        return None
    return re.compile("|".join(re.escape(t) for t in ordered))


def strip_special(text: str, specials: set[str] | frozenset[str]) -> str:
    """Remove all strings in `specials` from `text` in a single compiled-regex pass."""
    if not text or not specials:
        return text
    key = specials if isinstance(specials, frozenset) else frozenset(specials)
    pat = _special_pattern(key)
    return pat.sub("", text) if pat is not None else text


def template_kwargs(mode: str, extra: dict | None = None, template: str | None = None) -> dict:
    """The chat-template variables for `mode`. `template` is the model's chat template,
    if known: off then also sets `reasoning_effort` from the family's `off_effort_value`
    or `"none"` where the template supports it."""
    if mode not in MODES:
        raise ValueError(f"thinking mode must be one of {MODES}, not {mode!r}")
    on = mode != "off"
    kwargs = {"enable_thinking": on, "thinking": on}
    if on and mode != "on":
        kwargs["reasoning_effort"] = mode
    if not on:
        spec = _models.thinking_spec_for_template(template) if template else None
        if spec is not None and spec.off_effort_value:
            kwargs["reasoning_effort"] = spec.off_effort_value
        elif effort_turns_off(template):
            kwargs["reasoning_effort"] = "none"
    return {**kwargs, **(extra or {})}


_JUDGE_EFFORT_ORDER = ("low", "on", "medium", "minimal", "high", "xhigh", "max")


def judge_effort(
    template: str | None = None,
    *,
    tokenizer_path: str | Path | None = None,
    preferred: str | None = None,
) -> str:
    """Resolve the thinking effort for an LLM judge.

    System-wide rule: never run an LLM judge with thinking off on any model that
    supports thinking. Only falls back to `"off"` when the judge checkpoint itself
    exposes no reasoning mode (`efforts == ("off",)`).
    """
    pref = (preferred or "").strip().lower() or None
    if pref == "off":
        pref = None
    if template is None and tokenizer_path is None:
        return pref if pref in MODES else "low"
    efforts = detect_efforts(template, tokenizer_path=tokenizer_path)
    if pref is not None and pref in efforts:
        return pref
    for cand in _JUDGE_EFFORT_ORDER:
        if cand in efforts:
            return cand
    for eff in efforts:
        if eff != "off":
            return eff
    return efforts[0] if efforts else "low"


def judge_template_kwargs(
    template: str | None = None,
    *,
    tokenizer_path: str | Path | None = None,
    mode: str | None = None,
) -> dict:
    """Build chat-template kwargs for an LLM judge with thinking always enabled
    whenever the judge model supports reasoning."""
    eff = judge_effort(template, tokenizer_path=tokenizer_path, preferred=mode)
    return template_kwargs(eff, {}, template)


def openai_chat_template_kwargs(
    effort: str,
    *,
    off_effort_value: str | None = None,
) -> dict[str, object]:
    """Build OpenAI-compatible `chat_template_kwargs` for `effort` (vLLM / SGLang / llama-server)."""
    eff = (effort or "low").strip().lower()
    if eff == "off":
        if off_effort_value:
            return {"enable_thinking": False, "reasoning_effort": off_effort_value}
        return {"enable_thinking": False}
    if eff == "on":
        return {"enable_thinking": True}
    return {"enable_thinking": True, "reasoning_effort": eff}


def openai_effort_request_fields(effort: str, *, model_path: str | Path | None = None) -> dict[str, object]:
    """Build OpenAI `/v1/chat/completions` reasoning-effort fields for `model_path`.

    Uses top-level `reasoning_effort` when the model's serving profile sets
    `openai_reasoning_param=True` (e.g. vLLM `tokenizer_mode="mistral"`, which
    rejects `chat_template_kwargs` with HTTP 400), and `chat_template_kwargs`
    otherwise.
    """
    tspec = _models.thinking_spec_for_path(model_path) if model_path else None
    if model_path and _models.uses_openai_reasoning_param(model_path):
        eff = (effort or "low").strip().lower()
        if eff == "off":
            if tspec is not None and tspec.always_reasons:
                eff = minimal_effort(tspec.efforts) if tspec.efforts else "low"
            else:
                eff = (tspec.off_effort_value if tspec is not None and tspec.off_effort_value else "none")
        elif eff == "on":
            eff = (
                default_effort(tspec.efforts, tokenizer_path=model_path)
                if (tspec is not None and tspec.efforts)
                else ("high" if (tspec is not None and "high" in tspec.efforts) else "medium")
            )
        return {"reasoning_effort": eff}
    off_val = tspec.off_effort_value if tspec is not None else None
    return {"chat_template_kwargs": openai_chat_template_kwargs(effort, off_effort_value=off_val)}


def effort_turns_off(template: str | None) -> bool:
    """Whether a chat template switches thinking off with reasoning_effort "none"."""
    return bool(template) and "reasoning_effort" in template and re.search(r"""["']none["']\s*:""", template) is not None


_CHAT_TEMPLATE_CACHE: dict[tuple, str | None] = {}
_CHAT_TEMPLATE_LOCK = threading.Lock()


def _chat_template_cache_key(path: str) -> tuple:
    p = Path(path)
    if p.is_dir():
        resolved = str(p.resolve())
        sig = []
        for name in ("tokenizer_config.json", "chat_template.jinja"):
            fp = p / name
            try:
                st = fp.stat()
                sig.append((name, st.st_size, st.st_mtime_ns))
            except OSError:
                sig.append((name, None, None))
        return ("dir", resolved, tuple(sig))
    if p.exists():
        try:
            st = p.stat()
            return ("file", str(p.resolve()), st.st_size, st.st_mtime_ns)
        except OSError:
            return ("file", str(p.resolve()), None, None)
    return ("hub", str(path))


def chat_template_of(path: str | None) -> str | None:
    """The chat template of the tokenizer at `path` (a folder or Hub id), or None.

    Cached by resolved path + file stats for local directories (auto-invalidating on edit)
    and by repo ID for Hub models.
    """
    if not path:
        return None
    key = _chat_template_cache_key(str(path))
    with _CHAT_TEMPLATE_LOCK:
        if key in _CHAT_TEMPLATE_CACHE:
            return _CHAT_TEMPLATE_CACHE[key]
    try:
        from .generate import load_tokenizer

        template = load_tokenizer(path).chat_template
    except Exception:  # noqa: BLE001 - a GGUF file, a missing tokenizer: no template to read
        template = None
    with _CHAT_TEMPLATE_LOCK:
        _CHAT_TEMPLATE_CACHE[key] = template
    return template


chat_template_of.cache_clear = _CHAT_TEMPLATE_CACHE.clear


# "Not given", as opposed to None. For `spec`, None says the caller resolved the tokenizer and
# the model has no reasoning block, so nothing is inferred; for `prompt_opened`, None says the
# caller looked at the prompt and it did not leave a block open.
_UNSET: object = object()


def opened(
    prompt: str,
    specials: set[str] | frozenset[str] | None = None,
    *,
    spec: ThinkingSpec | None | object = _UNSET,
) -> str | None:
    """The reasoning tag a prompt ends with, if its template opens the block itself
    (Qwen with thinking on ends its prompt with "<think>", Ergo with "<ctrl1>").

    With `spec`, only that model's tag counts, and none at all for `spec=None` (a model
    resolved as non-thinking). Without it the model is inferred from `specials`, so other
    model families' tags can never match an unrelated prompt suffix; with neither, every
    registered spec is tried.
    """
    if spec is not _UNSET:
        return spec.opened(prompt) if spec is not None else None
    if specials:
        resolved = _models.thinking_spec_for_specials(specials)
        if resolved is not None:
            return resolved.opened(prompt)
        candidates = [cand for cand in _models.thinking_specs() if cand.plain_text_fallback]
    else:
        candidates = _models.thinking_specs()
    for cand in candidates:
        hit = cand.opened(prompt)
        if hit is not None:
            return hit
    return None


def _cleaner(tokens: frozenset[str]):
    pattern = _special_pattern(tokens)
    if pattern is None:
        return str.strip
    return lambda s: pattern.sub("", s).strip()


def split(
    text: str,
    specials: set[str] | frozenset[str],
    prompt_opened: str | None | object = _UNSET,
    *,
    spec: ThinkingSpec | None | object = _UNSET,
) -> tuple[str, str, bool]:
    """(reasoning, answer, whether there is an answer) from text decoded with special tokens kept.

    `spec` is the model's `ThinkingSpec` when the caller resolved its tokenizer
    (`thinking_spec_for_tokenizer`): the reply is split by that spec alone, and not at all for
    `spec=None`, a model resolved as non-thinking (its vocabulary may still hold `<think>`).
    Without `spec` the model is inferred from `(specials, prompt_opened)`. If `specials` name no
    reasoning tokens, a reply that starts with a plain-text `<think>` block still splits (a
    fine-tune that writes the tags as text); with no `specials` at all (a hosted API without a
    local tokenizer) every registered spec is tried in order.

    `prompt_opened` is the tag the prompt itself ended with (opened()), in which case the reply
    starts inside the reasoning block. None says the prompt left no block open; leave it out
    when the prompt is not known.
    """
    key = specials if isinstance(specials, frozenset) else frozenset(specials)
    prompt_known = prompt_opened is not _UNSET
    tag = prompt_opened if prompt_known else None
    resolved = spec is not _UNSET
    if resolved:
        active = spec
        extras = _models.extra_strip_tokens_for_specials(key, active=active)
    else:
        active = _models.thinking_spec_for_specials(key, prompt_opened=tag)
        # The model is only inferred, so a trigger token in `specials` still counts
        # (gpt-oss's "<|start|>assistant" header when "<|start|>" is one of them).
        extras = _models.extra_strip_tokens_for_specials(key)
        if active is not None:
            extras |= _models.extra_strip_tokens_for_specials(key, active=active)
    clean = _cleaner(key | extras)

    if active is not None:
        res = active.split_reply(text, clean, prompt_opened=tag, scoped=True, prompt_known=prompt_known)
        return res if res is not None else ("", clean(text), True)
    if resolved:
        return "", clean(text), True
    if key:
        # No reasoning tokens among the specials: only a reply that starts with a plain-text block.
        cleaned = clean(text)  # once: the reply's start, and the answer when nothing splits
        for cand in _models.thinking_specs():
            if cand.plain_text_fallback and cleaned.startswith(cand.open_tag):
                res = cand.split_reply(text, clean, prompt_opened=tag, scoped=True, prompt_known=prompt_known)
                if res is not None:
                    return res
        return "", cleaned, True

    # Un-scoped fallback (no tokenizer specials available): try registered specs in order,
    # each with its own answer-prefix tokens.
    for cand in _models.thinking_specs():
        cand_clean = _cleaner(_models.extra_strip_tokens_for_specials(key, active=cand))
        res = cand.split_reply(text, cand_clean, prompt_opened=tag, scoped=False, prompt_known=prompt_known)
        if res is not None:
            return res
    return "", clean(text), True


def strip_reasoning(text: str) -> str:
    """Return only the visible answer from an unscoped reply, stripping any registered
    model family's reasoning block."""
    if not text:
        return ""
    _, ans, answered = split(text, set())
    return ans if answered else ""


def minimal_effort(efforts: tuple[str, ...] | list[str]) -> str:
    """Lowest reasoning effort in `efforts`: `'off'` when supported, else `'low'`, else first."""
    if not efforts:
        return "off"
    if "off" in efforts:
        return "off"
    if "low" in efforts:
        return "low"
    return efforts[0]


def default_effort(
    efforts: tuple[str, ...] | list[str],
    *,
    tokenizer_path: str | Path | None = None,
    template: str | None = None,
) -> str:
    """Resolve the model's intended default reasoning effort from `efforts`.

    Checks (1) local checkpoint metadata / `ThinkingSpec.default_effort` via `tokenizer_path`,
    (2) `ThinkingSpec.default_effort` matched from `template`, then (3) the standard default
    preference order (`medium` -> `high` -> `on` -> `low` -> `xhigh` -> `max` -> `minimal` -> `off`).
    """
    if not efforts:
        return "off"
    if tokenizer_path is not None:
        from_path = _models.default_effort_for_path(tokenizer_path)
        if from_path and from_path in efforts:
            return from_path
    if template:
        spec = _models.thinking_spec_for_template(template)
        if spec is not None and spec.default_effort and spec.default_effort in efforts:
            return spec.default_effort
    for pref in ("medium", "high", "on", "low", "xhigh", "max", "minimal", "off"):
        if pref in efforts:
            return pref
    return efforts[0]


def detect_efforts(template: str | None, *, tokenizer_path: str | Path | None = None) -> tuple[str, ...]:
    """Infer sensible training/eval reasoning efforts from a model's chat template or family.

    The template decides, not the vocabulary: a non-thinking instruct checkpoint that shares
    a reasoning sibling's tokenizer, or whose template only strips `</think>` from earlier
    turns, stays `("off",)`. A model whose card says it always reasons (Amazon Ergo) gets
    `("on",)` even though its template can close the block: "off" is not a mode it supports.
    Families with a Python-rendered chat encoder and no Jinja template (Qwen4) declare their
    efforts explicitly on `ThinkingSpec.efforts`.
    """
    if tokenizer_path is not None:
        spec_for_path = _models.thinking_spec_for_path(tokenizer_path)
        if spec_for_path is not None and spec_for_path.efforts:
            return spec_for_path.efforts
        fam = _models.family_for_path(tokenizer_path)
        if fam is not None and fam.thinking is not None and fam.thinking.efforts:
            return fam.thinking.efforts
    template = _models.template_text(template)
    if not template:
        return ("off",)
    spec = _models.thinking_spec_for_template(template)
    if spec is not None and spec.efforts:
        return spec.efforts
    if effort_turns_off(template) or (
        "reasoning_effort" in template and re.search(r"""["']none["']""", template)
    ):
        return ("off", "low", "medium", "high")
    if "reasoning_effort" in template:
        return ("low", "medium", "high")
    if spec is not None and spec.always_reasons:
        return ("on",)
    if "enable_thinking" in template or spec is not None:
        return ("off", "on")
    return ("off",)


class _TokenizerCache:
    """What was worked out for a tokenizer, kept while the tokenizer lives (weak keys; a
    stand-in that cannot be weakly referenced or hashed is computed each time).

    Everything is dropped when the registry changes (`models.registry_changed`: the list
    replaced, grown, or one family swapped for another in place), since each value depends on
    the registered families. A value keyed on the chat template follows a template that
    changes; tokens added to a tokenizer after its first use are not seen.
    """

    def __init__(self) -> None:
        self._data: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._registry: tuple | None = None

    def get(self, tokenizer, key, compute):
        if _models.registry_changed(self._registry):
            self.clear()
            self._registry = _models.registry_snapshot()
        try:
            values = self._data.get(tokenizer)
            if values is None:
                values = self._data[tokenizer] = {}
        except TypeError:
            return compute()
        if key not in values:
            values[key] = compute()
        return values[key]

    def clear(self) -> None:
        self._data = weakref.WeakKeyDictionary()


_ANSWER_MARKER_CACHE = _TokenizerCache()
_THINK_OPEN_CACHE = _TokenizerCache()
_TOKENIZER_FACTS = _TokenizerCache()  # special ids, end-of-turn ids, the thinking spec


def _template_key(tokenizer) -> str:
    """`tokenizer`'s chat template as text: what a cached value is valid for."""
    return _models.template_text(getattr(tokenizer, "chat_template", None))


def _thinking_spec(tokenizer, template: str | None = None):
    """`tokenizer`'s resolved `ThinkingSpec` (None for a model that does not reason), cached."""
    tmpl = _models.template_text(template if template is not None else getattr(tokenizer, "chat_template", None))
    return _TOKENIZER_FACTS.get(
        tokenizer, ("spec", tmpl), lambda: _models.thinking_spec_for_tokenizer(tokenizer, template=template),
    )


def _tool_spec(tokenizer):
    """Cached `ToolSpec` for `tokenizer` (or None for bare stubs without metadata)."""
    return _TOKENIZER_FACTS.get(
        tokenizer, ("tool_spec", _template_key(tokenizer)),
        lambda: _models.tool_spec_for_tokenizer(tokenizer),
    )


def _special_ids(tokenizer) -> frozenset[int]:
    """Ids of `tokenizer`'s special tokens (`all_special_ids` plus `special=True` added tokens), cached."""
    def compute() -> frozenset[int]:
        return frozenset(getattr(tokenizer, "all_special_ids", None) or ()) | {
            int(tid)
            for tid, t in (getattr(tokenizer, "added_tokens_decoder", None) or {}).items()
            if getattr(t, "special", False)
        }

    return _TOKENIZER_FACTS.get(tokenizer, "special_ids", compute)


def _answer_marker_seqs(tokenizer) -> list[list[int]]:
    """Return encoded reasoning-to-answer marker IDs strictly for `tokenizer`'s resolved model."""
    def compute() -> list[list[int]]:
        if _models.has_tokenizer_metadata(tokenizer):
            spec = _thinking_spec(tokenizer)
            markers = spec.close_tags if spec is not None else ()
        else:
            markers = _models.answer_markers()
        seqs: list[list[int]] = []
        for m in markers:
            ids = tokenizer.encode(m, add_special_tokens=False)
            if ids:
                seqs.append(list(ids))
        return seqs

    return _ANSWER_MARKER_CACHE.get(tokenizer, _template_key(tokenizer), compute)


def _think_open_seqs(tokenizer) -> list[list[int]]:
    """Return encoded reasoning-open marker IDs strictly for `tokenizer`'s resolved model."""
    def compute() -> list[list[int]]:
        seqs: list[list[int]] = []
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            spec = _thinking_spec(tokenizer)
            markers = spec.open_markers_for_unclosed_check if spec is not None else ()
            for m in markers:
                try:
                    ids = tokenizer.encode(m, add_special_tokens=False)
                except TypeError:
                    continue
                if ids:
                    seqs.append(list(ids))
        return seqs

    return _THINK_OPEN_CACHE.get(tokenizer, _template_key(tokenizer), compute)


def find_think_end(completion_ids: list[int], tokenizer) -> int:
    """Token index in `completion_ids` right after the reasoning-to-answer boundary marker
    (0 if the reply has no reasoning block). Only the markers of `tokenizer`'s own resolved
    model count (`_answer_marker_seqs`); every registered family's for a bare stand-in."""
    if not completion_ids:
        return 0
    if not isinstance(completion_ids, list):
        completion_ids = list(completion_ids)
    marker_seqs = _answer_marker_seqs(tokenizer)
    # Find the earliest answer-boundary marker inside completion_ids using C-level list.index.
    best: int | None = None
    n = len(completion_ids)
    for seq in marker_seqs:
        k = len(seq)
        if k > n:
            continue
        limit = (n - k + 1) if best is None else min(n - k + 1, best - k)
        if limit <= 0:
            continue
        first = seq[0]
        if k == 1:
            try:
                i = completion_ids.index(first, 0, limit)
            except ValueError:
                continue
            best = i + 1
            continue
        pos = 0
        while pos < limit:
            try:
                i = completion_ids.index(first, pos, limit)
            except ValueError:
                break
            if completion_ids[i : i + k] == seq:
                best = i + k
                break
            pos = i + 1
    return best or 0
