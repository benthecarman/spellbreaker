# SPDX-License-Identifier: MIT
"""Cross-model isolation & canary test framework.

Guards against two classes of silent cross-model regressions:
  1. N×N leakage between real model families (Qwen, DeepSeek, Gemma 4, gpt-oss/Harmony,
     Inkling 2, Mistral, Amazon Ergo, and non-reasoning models) when one model's reply
     quotes another model's control/thinking tags or whitespace-added tokens.
  2. Canary model family (`"the"` / `"and"` as thinking open/close tokens): if ANY code
     path forgets to scope markers to the active tokenizer, ordinary English text
     containing `"the"` and `"and"` fails immediately.
"""

import ast
from dataclasses import dataclass
import json
from pathlib import Path
import re
import types
import zlib

import pytest

from spellbreaker import models
from spellbreaker.distill import harvest, targets
from spellbreaker.evals import generate, kl, thinking

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "spellbreaker"


@dataclass
class _AddedTok:
    content: str
    special: bool = False
    normalized: bool = False


class _FamilyTokenizer:
    """Minimal deterministic tokenizer faithfully modeling a model family's special tokens,
    non-special added tokens, and chat template."""

    def __init__(
        self,
        *,
        name: str,
        specials: tuple[str, ...],
        added: tuple[_AddedTok, ...] = (),
        chat_template: str = "",
        eos_token: str | None = None,
    ):
        self.name = name
        self.chat_template = chat_template
        self.all_special_tokens = list(specials)
        self._vocab: dict[str, int] = {}
        self.added_tokens_decoder: dict[int, _AddedTok] = {}
        self.all_special_ids: list[int] = []
        nxt = 10
        for s in specials:
            self._vocab[s] = nxt
            self.added_tokens_decoder[nxt] = _AddedTok(s, special=True)
            self.all_special_ids.append(nxt)
            nxt += 1
        for a in added:
            if a.content not in self._vocab:
                self._vocab[a.content] = nxt
                self.added_tokens_decoder[nxt] = a
                nxt += 1
        self.eos_token_id = self._vocab.get(eos_token) if eos_token else None
        self.unk_token_id = -1
        self._rev: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._ordered_tokens = sorted(self._vocab.keys(), key=len, reverse=True)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._vocab.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for tok in self._ordered_tokens:
                if text.startswith(tok, i):
                    # Avoid partial-word matches for plain alphabetic canary tokens like "the"/"and".
                    if tok.isalpha():
                        prev_ok = i == 0 or not text[i - 1].isalpha()
                        end = i + len(tok)
                        next_ok = end == len(text) or not text[end].isalpha()
                        if not (prev_ok and next_ok):
                            continue
                    out.append(self._vocab[tok])
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                # Word-level deterministic IDs for ordinary text so token IDs are compact.
                if text[i].isalnum():
                    j = i + 1
                    while j < len(text) and text[j].isalnum():
                        j += 1
                    word = text[i:j]
                    out.append(10_000 + (zlib.crc32(word.encode("utf-8")) % 50_000))
                    i = j
                else:
                    out.append(1_000 + ord(text[i]))
                    i += 1
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        skip = set(self.all_special_ids) if skip_special_tokens else set()
        parts = []
        for tid in ids:
            if tid in skip:
                continue
            if tid in self._rev:
                parts.append(self._rev[tid])
            elif 1_000 <= tid < 10_000:
                parts.append(chr(tid - 1_000))
            else:
                parts.append(f"w{tid}")
        return "".join(parts)


@dataclass
class _FamilySpec:
    name: str
    tok: _FamilyTokenizer
    prompt_on: str
    prompt_off: str
    expected_opened_on: str | None
    wrap_on: object  # callable(reasoning, answer) -> raw decoded reply
    wrap_unclosed: object  # callable(reasoning) -> raw decoded reply
    wrap_off: object  # callable(answer) -> raw decoded reply
    own_markers: tuple[str, ...]
    has_thinking: bool = True


def _build_families() -> list[_FamilySpec]:
    qwen_tok = _FamilyTokenizer(
        name="qwen",
        specials=("<|im_start|>", "<|im_end|>", "<think>", "</think>"),
        chat_template="{% if enable_thinking %}<|im_start|>assistant\n<think>\n{% endif %}",
        eos_token="<|im_end|>",
    )
    deepseek_tok = _FamilyTokenizer(
        name="deepseek",
        specials=("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"),
        added=(
            _AddedTok("<｜User｜>", special=False, normalized=True),
            _AddedTok("<｜Assistant｜>", special=False, normalized=True),
            _AddedTok("<|EOT|>", special=False, normalized=True),
            _AddedTok("<think>", special=False, normalized=False),
            _AddedTok("</think>", special=False, normalized=False),
        ),
        chat_template="{% if enable_thinking %}<｜Assistant｜><think>\n{% endif %}",
        eos_token="<|EOT|>",
    )
    gemma4_tok = _FamilyTokenizer(
        name="gemma4",
        specials=("<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool_call>", "<eos>"),
        chat_template="{% if enable_thinking %}<|channel>thought\n{% endif %}",
        eos_token="<turn|>",
    )
    gpt_oss_tok = _FamilyTokenizer(
        name="gpt_oss",
        specials=("<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|return|>"),
        chat_template="{% if reasoning_effort %}<|channel|>analysis<|message|>{% endif %}",
        eos_token="<|return|>",
    )
    inkling2_tok = _FamilyTokenizer(
        name="inkling2",
        specials=(
            "<|message_model|>", "<|content_thinking|>", "<|content_text|>",
            "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>",
            "<|end_message|>", "<|content_model_end_sampling|>",
        ),
        chat_template="<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>",
        eos_token="<|content_model_end_sampling|>",
    )
    mistral_tok = _FamilyTokenizer(
        name="mistral",
        specials=("[INST]", "[/INST]", "[THINK]", "[/THINK]", "</s>"),
        chat_template="[INST]{{ prompt }}[/INST][THINK]",
        eos_token="</s>",
    )
    ergo_tok = _FamilyTokenizer(
        name="ergo",
        specials=("<bos>", "<eos>", "<pad>", "<unk>", "<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>"),
        added=(
            _AddedTok("<mask>", special=False, normalized=True),
            _AddedTok("\n", special=False, normalized=True),
            _AddedTok("\n\n", special=False, normalized=True),
            _AddedTok("▁▁", special=False, normalized=True),
            _AddedTok("▁▁▁▁", special=False, normalized=True),
        ),
        chat_template=(
            "You are Ergo, a helpful agent. The tool definition is here and ready."
            "\nAssistant<ctrl0><ctrl1>{% if not enable_thinking %}<ctrl2>{% endif %}"
        ),
        eos_token="<ctrl100>",
    )
    muse_glimmer_tok = _FamilyTokenizer(
        name="muse_glimmer",
        specials=("<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"),
        chat_template=(
            "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
            "<|start|>assistant to=self<|message|>{{ r }}<|eom|><|start|>assistant to=user<|message|>{{ a }}<|eot|>"
        ),
        eos_token="<|end_of_text|>",
    )
    hy4_tok = _FamilyTokenizer(
        name="hy4",
        specials=("<｜hy_start:opensource｜>", "<｜hy_middle:opensource｜>", "<｜hy_end:opensource｜>"),
        added=(
            _AddedTok("<think:opensource>", special=False, normalized=False),
            _AddedTok("</think:opensource>", special=False, normalized=False),
            _AddedTok("<tool_call:opensource>", special=False, normalized=False),
            _AddedTok("</tool_call:opensource>", special=False, normalized=False),
        ),
        chat_template=(
            "{%- set HYTK = ':opensource' -%}"
            "{%- set think_begin_token = '<think{}>'.format(HYTK) -%}"
            "{%- set think_end_token = '</think{}>'.format(HYTK) -%}"
            "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>{{ think_begin_token }}"
        ),
        eos_token="<｜hy_end:opensource｜>",
    )
    ling_tok = _FamilyTokenizer(
        name="ling",
        specials=("<|startoftext|>", "<|endoftext|>", "<|role_end|>", "<role>", "</role>"),
        added=(
            _AddedTok("<think>", special=False, normalized=False),
            _AddedTok("</think>", special=False, normalized=False),
            _AddedTok("<tool_call>", special=False, normalized=False),
            _AddedTok("</tool_call>", special=False, normalized=False),
            _AddedTok("<arg_key>", special=False, normalized=False),
            _AddedTok("</arg_key>", special=False, normalized=False),
            _AddedTok("<arg_value>", special=False, normalized=False),
            _AddedTok("</arg_value>", special=False, normalized=False),
        ),
        chat_template=(
            "<role>ASSISTANT</role>\n<think>"
            "<tool_call>fn\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>"
        ),
        eos_token="<|role_end|>",
    )
    plain_tok = _FamilyTokenizer(
        name="plain",
        specials=("<|begin_of_text|>", "<|eot_id|>"),
        chat_template="You are the helpful assistant and you answer plainly.<|eot_id|>",
        eos_token="<|eot_id|>",
    )

    return [
        _FamilySpec(
            name="qwen",
            tok=qwen_tok,
            prompt_on="<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>",
            prompt_off="<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
            expected_opened_on="<think>",
            wrap_on=lambda r, a: f"{r}</think>{a}<|im_end|>",
            wrap_unclosed=lambda r: f"{r}",
            wrap_off=lambda a: f"{a}<|im_end|>",
            own_markers=("<think>", "</think>"),
        ),
        _FamilySpec(
            name="deepseek",
            tok=deepseek_tok,
            prompt_on="<｜User｜>hi<｜Assistant｜><think>",
            prompt_off="<｜User｜>hi<｜Assistant｜>",
            expected_opened_on="<think>",
            wrap_on=lambda r, a: f"{r}</think>{a}<|EOT|>",
            wrap_unclosed=lambda r: f"{r}",
            wrap_off=lambda a: f"{a}<|EOT|>",
            own_markers=("<think>", "</think>"),
        ),
        _FamilySpec(
            name="gemma4",
            tok=gemma4_tok,
            prompt_on="<|turn>user\nhi<turn|>\n<|turn>model\n",
            prompt_off="<|turn>user\nhi<turn|>\n<|turn>model\n",
            expected_opened_on=None,
            wrap_on=lambda r, a: f"<|channel>thought\n{r}<channel|>{a}<turn|>",
            wrap_unclosed=lambda r: f"<|channel>thought\n{r}",
            wrap_off=lambda a: f"{a}<turn|>",
            own_markers=("<|channel>", "<|channel>thought", "<channel|>"),
        ),
        _FamilySpec(
            name="gpt_oss",
            tok=gpt_oss_tok,
            prompt_on="<|start|>user<|message|>hi<|end|>",
            prompt_off="<|start|>user<|message|>hi<|end|>",
            expected_opened_on=None,
            wrap_on=lambda r, a: f"<|channel|>analysis<|message|>{r}<|channel|>final<|message|>{a}<|return|>",
            wrap_unclosed=lambda r: f"<|channel|>analysis<|message|>{r}",
            wrap_off=lambda a: f"<|channel|>final<|message|>{a}<|return|>",
            own_markers=("<|channel|>analysis<|message|>", "<|channel|>final<|message|>", "<|start|>assistant"),
        ),
        _FamilySpec(
            name="inkling2",
            tok=inkling2_tok,
            prompt_on="<|message_model|>",
            prompt_off="<|message_model|>",
            expected_opened_on=None,
            wrap_on=lambda r, a: (
                f"<|message_model|><|content_thinking|>{r}<|end_message|>"
                f"<|message_model|><|content_text|>{a}<|end_message|><|content_model_end_sampling|>"
            ),
            wrap_unclosed=lambda r: f"<|message_model|><|content_thinking|>{r}",
            wrap_off=lambda a: f"<|message_model|><|content_text|>{a}<|end_message|><|content_model_end_sampling|>",
            own_markers=("<|content_thinking|>", "<|content_text|>"),
        ),
        _FamilySpec(
            name="mistral",
            tok=mistral_tok,
            prompt_on="[INST]hi[/INST][THINK]",
            prompt_off="[INST]hi[/INST]",
            expected_opened_on="[THINK]",
            wrap_on=lambda r, a: f"{r}[/THINK]{a}</s>",
            wrap_unclosed=lambda r: f"{r}",
            wrap_off=lambda a: f"{a}</s>",
            own_markers=("[THINK]", "[/THINK]"),
        ),
        _FamilySpec(
            name="ergo",
            tok=ergo_tok,
            prompt_on="User<ctrl0>hi<ctrl100>\nAssistant<ctrl0><ctrl1>",
            prompt_off="User<ctrl0>hi<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>",
            expected_opened_on="<ctrl1>",
            wrap_on=lambda r, a: f"{r}<ctrl2>{a}<ctrl100>",
            wrap_unclosed=lambda r: f"{r}",
            wrap_off=lambda a: f"{a}<ctrl100>",
            own_markers=("<ctrl1>", "<ctrl2>"),
        ),
        _FamilySpec(
            name="muse_glimmer",
            tok=muse_glimmer_tok,
            prompt_on="<|start|>user<|message|>hi<|eot|><|start|>assistant",
            prompt_off="<|start|>user<|message|>hi<|eot|><|start|>assistant",
            expected_opened_on=None,
            wrap_on=lambda r, a: f" to=self<|message|>{r}<|eom|><|start|>assistant to=user<|message|>{a}<|eot|>",
            wrap_unclosed=lambda r: f" to=self<|message|>{r}",
            wrap_off=lambda a: f" to=user<|message|>{a}<|eot|>",
            own_markers=(
                " to=self<|message|>",
                " to=user<|message|>",
                "<|start|>assistant to=self<|message|>",
                "<|start|>assistant",
            ),
        ),
        _FamilySpec(
            name="hy4",
            tok=hy4_tok,
            prompt_on="<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>hi<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>",
            prompt_off="<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>hi<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>",
            expected_opened_on="<think:opensource>",
            wrap_on=lambda r, a: f"{r}</think:opensource>{a}<｜hy_end:opensource｜>",
            wrap_unclosed=lambda r: f"{r}",
            wrap_off=lambda a: f"{a}<｜hy_end:opensource｜>",
            own_markers=("<think:opensource>", "</think:opensource>"),
        ),
        _FamilySpec(
            name="ling",
            tok=ling_tok,
            prompt_on="<role>USER</role>hi<|role_end|><role>ASSISTANT</role>\n<think>",
            prompt_off="<role>USER</role>hi<|role_end|><role>ASSISTANT</role>\n<think></think>",
            expected_opened_on="<think>",
            wrap_on=lambda r, a: f"{r}</think>{a}<|role_end|>",
            wrap_unclosed=lambda r: f"{r}",
            wrap_off=lambda a: f"{a}<|role_end|>",
            own_markers=("<think>", "</think>"),
        ),
        _FamilySpec(
            name="plain",
            tok=plain_tok,
            prompt_on="<|begin_of_text|>User: hi\nAssistant:",
            prompt_off="<|begin_of_text|>User: hi\nAssistant:",
            expected_opened_on=None,
            wrap_on=lambda r, a: f"{a}<|eot_id|>",
            wrap_unclosed=lambda r: f"{r}<|eot_id|>",
            wrap_off=lambda a: f"{a}<|eot_id|>",
            own_markers=(),
            has_thinking=False,
        ),
    ]


ALL_FAMILIES = _build_families()
ALL_FOREIGN_TAGS = (
    "<think>", "</think>",
    "<|channel>thought\n", "<channel|>",
    "<|channel|>analysis<|message|>", "<|channel|>final<|message|>", "<|start|>assistant",
    "<|content_thinking|>", "<|content_text|>",
    "<thought>", "</thought>",
    "[THINK]", "[/THINK]",
    "<ctrl1>", "<ctrl2>",
    " to=self<|message|>", " to=user<|message|>",
    "<think:opensource>", "</think:opensource>",
)


def _foreign_payload(fam: _FamilySpec) -> str:
    """Build a string quoting every OTHER family's tags (never `fam`'s own control tokens)."""
    own = generate.specials(fam.tok) | set(fam.own_markers)
    foreign = [t for t in ALL_FOREIGN_TAGS if t not in own and not any(s in t for s in own if len(s) > 2)]
    return " ".join(foreign)


@pytest.mark.parametrize("fam", ALL_FAMILIES, ids=lambda f: f.name)
def test_nxn_thinking_split_zero_cross_model_leakage(fam: _FamilySpec):
    sp = generate.specials(fam.tok)
    foreign = _foreign_payload(fam)
    assert foreign, f"expected non-empty foreign payload for {fam.name}"

    assert thinking.opened(fam.prompt_on, sp) == fam.expected_opened_on
    assert thinking.opened(fam.prompt_off, sp) is None

    # 1. Thinking OFF: quoting every other model's tags must stay verbatim in `answer`.
    ans_off = f"Docs: {foreign}\nline2"
    r, a, ok = thinking.split(fam.wrap_off(ans_off), sp, thinking.opened(fam.prompt_off, sp))
    assert (r, a, ok) == ("", ans_off, True), f"{fam.name} thinking-OFF hijacked by foreign tags"

    if not fam.has_thinking:
        return

    # 2. Thinking ON: quoting every other model's tags inside BOTH reasoning and answer
    #    (plus leading `thought\n` on non-Gemma models) must split strictly on `fam`'s delimiter.
    r_prefix = "thought\n" if fam.name != "gemma4" else ""
    reason_in = f"{r_prefix}checking {foreign} carefully"
    answer_in = f"result with {foreign}\nand second line"
    raw_on = fam.wrap_on(reason_in, answer_in)
    r, a, ok = thinking.split(raw_on, sp, thinking.opened(fam.prompt_on, sp))
    assert ok is True
    assert r == reason_in, f"{fam.name} reasoning corrupted by foreign tags"
    assert a == answer_in, f"{fam.name} answer corrupted by foreign tags"

    # 3. Unclosed thinking: other models' close tags inside reasoning must NOT falsely close it.
    raw_unclosed = fam.wrap_unclosed(f"still thinking about {foreign}")
    r, a, ok = thinking.split(raw_unclosed, sp, thinking.opened(fam.prompt_on, sp))
    assert ok is False and a == "", f"{fam.name} unclosed reasoning falsely closed by foreign tag"


@pytest.mark.parametrize("fam", ALL_FAMILIES, ids=lambda f: f.name)
def test_nxn_harvest_find_think_end_zero_cross_model_leakage(fam: _FamilySpec):
    tok = fam.tok
    foreign = _foreign_payload(fam)

    if not fam.has_thinking:
        ids = tok.encode(fam.wrap_off(f"plain reply quoting {foreign}"))
        assert harvest.find_think_end(ids, tok) == 0
        # Foreign open tags must NOT cause `_post_think_answer_ids` to treat plain reply as unclosed.
        assert len(harvest._post_think_answer_ids(tok, ids, think_end=None, ans_window=16)) > 0
        return

    # Put foreign close tags INSIDE reasoning (before fam's true close marker) and inside answer.
    reason_part = f"inspecting {foreign} first"
    answer_part = "final visible reply tokens"
    full_ids = tok.encode(fam.wrap_on(reason_part, answer_part))
    prefix_only_ids = tok.encode(fam.wrap_on(reason_part, ""))
    # Strip trailing eos from prefix_only_ids to locate exact boundary right after close marker.
    eos = harvest._eos_ids(tok)
    if eos and prefix_only_ids[-len(eos):] == eos:
        expected_te = len(prefix_only_ids) - len(eos)
    else:
        expected_te = len(prefix_only_ids)

    got_te = harvest.find_think_end(full_ids, tok)
    assert got_te == expected_te, (
        f"{fam.name}: find_think_end got {got_te}, expected {expected_te} (foreign tags leaked!)"
    )

    # Unclosed reasoning containing foreign close tags must still yield te == 0.
    unclosed_ids = tok.encode(fam.wrap_unclosed(f"still going {foreign}"))
    assert harvest.find_think_end(unclosed_ids, tok) == 0


def _make_canary_family() -> models.ModelFamily:
    """Single toxic `ModelFamily` canary whose thinking delimiters are `"the"` / `"and"`,
    whose serving profile sets extreme KV/attention/EP/batch/DSpark/unbatched-KL flags,
    and whose weight map renames `o_proj` to `canary.layers.N.o.weight`."""
    return models.ModelFamily(
        name="canary",
        model_types=("canary_model",),
        serving=models.VLLMServingProfile(
            kv_cache_dtype="canary_fp2",
            attention_config={"backend": "CANARY_ATTN"},
            enable_expert_parallel=True,
            small_gpu_max_num_seqs=3,
            small_gpu_max_num_batched_tokens=128,
            small_gpu_memory_utilization=0.51,
            speculative=models.BundledDSparkSpec(num_tokens=99),
            unbatched_kl=True,
        ),
        thinking=models.ThinkingSpec(
            open_tag="the",
            close_tags=("and",),
        ),
        tools=models.ToolSpec(
            call_markers=("for",),
            call_patterns=("the {name}",),
            arg_keys=("canary_args",),
        ),
        weights=models.WeightMapSpec(
            hf_to_release_attn=(
                (re.compile(r"^model\.layers\.(\d+)\.self_attn\.o_proj$"), "canary.layers.{}.o.weight"),
            ),
            component_aliases={"o_proj": ("layers",)},
        ),
        quant_loader="canary_quant",
    )


def test_canary_common_english_words_cannot_leak_in_either_direction(monkeypatch):
    """Register ONE canary `ModelFamily` in `spellbreaker.models.MODEL_FAMILIES` whose thinking
    open/close tokens are literally `"the"` and `"and"`.

    - Canary -> Real models: NO real model's `opened()`, `split()`, `find_think_end()`,
      `_post_think_answer_ids()`, or `targets.map_to_release_keys()` may ever match `"the"`,
      `"and"`, or the canary weight map.
    - Real models -> Canary: NO real model's control tags may hijack the canary model, and
      registering the canary in `models.MODEL_FAMILIES` alone must light up every subsystem.
    """
    canary_fam = _make_canary_family()
    monkeypatch.setattr(models, "MODEL_FAMILIES", [*models.MODEL_FAMILIES, canary_fam])
    harvest._ANSWER_MARKER_CACHE.clear()
    harvest._THINK_OPEN_CACHE.clear()

    english_prompt_suffix = "Explain the"
    english_reply = "First the cat sat and then the dog ran."
    english_only_the = "Only the single word appears here."

    # 1. Canary -> EVERY real model family.
    for fam in ALL_FAMILIES:
        sp = generate.specials(fam.tok)
        assert thinking.opened(english_prompt_suffix, sp) is None, f"canary leaked into {fam.name} opened()"

        # Reply containing both "the" and "and" (and only "the") must stay completely intact.
        for text in (english_reply, english_only_the):
            r, a, ok = thinking.split(fam.wrap_off(text), sp, thinking.opened(fam.prompt_off, sp))
            assert (r, a, ok) == ("", text, True), f"canary leaked into {fam.name} split() on {text!r}"

            if fam.has_thinking:
                r2, a2, ok2 = thinking.split(fam.wrap_on(text, english_reply), sp, thinking.opened(fam.prompt_on, sp))
                assert (r2, a2, ok2) == (text, english_reply, True), f"canary leaked into {fam.name} thinking-ON"

            ids_off = fam.tok.encode(fam.wrap_off(text))
            if fam.name not in ("gpt_oss", "inkling2", "muse_glimmer"):
                assert harvest.find_think_end(ids_off, fam.tok) == 0, f"canary leaked into {fam.name} find_think_end()"
            ans_win = harvest._post_think_answer_ids(fam.tok, ids_off, think_end=None, ans_window=16)
            assert len(ans_win) > 0, f"canary leaked into {fam.name} _post_think_answer_ids()"

    # Canary weight map must NOT affect real models' `map_to_release_keys`.
    assert targets.map_to_release_keys(
        ["model.layers.0.self_attn.o_proj"], {"layers.0.attention.wo.weight"},
    ) == {"model.layers.0.self_attn.o_proj": "layers.0.attention.wo.weight"}
    # And MUST work automatically for a canary release without editing `targets.py`.
    assert targets.map_to_release_keys(
        ["model.layers.0.self_attn.o_proj"], {"canary.layers.0.o.weight"},
    ) == {"model.layers.0.self_attn.o_proj": "canary.layers.0.o.weight"}

    # 2. Real models -> Canary model.
    canary_tok = _FamilyTokenizer(
        name="canary",
        specials=("the", "and", "<eos>"),
        chat_template="User: {{ msg }}\nAssistant: the",
        eos_token="<eos>",
    )
    canary_sp = generate.specials(canary_tok)
    assert thinking.opened("User: hi\nAssistant: the", canary_sp) == "the"

    all_real = " ".join(ALL_FOREIGN_TAGS)
    raw = f"plan mentioning {all_real} and answer mentioning {all_real}<eos>"
    r, a, ok = thinking.split(raw, canary_sp, prompt_opened="the")
    assert ok is True
    assert r == f"plan mentioning {all_real}"
    assert a == f"answer mentioning {all_real}"

    ids = canary_tok.encode(raw)
    and_id = canary_tok.convert_tokens_to_ids("and")
    assert harvest.find_think_end(ids, canary_tok) == ids.index(and_id) + 1


def test_generate_specials_preserves_sentencepiece_whitespace_and_html_tokens():
    """Ergo (and SentencePiece BPE tokenizers) put whitespace runs (`'\\n'`, `'\\n\\n'`, `'▁▁'`)
    and HTML prose tags (`<code>`, `<table>`) in `added_tokens_decoder` with `special=False`.
    `generate.specials()` must preserve whitespace/HTML while still stripping real control tokens
    (including DeepSeek/GLM `special=False` markup tags)."""
    ws_and_html = (
        _AddedTok("\n", special=False, normalized=True),
        _AddedTok("\n\n", special=False, normalized=True),
        _AddedTok("\t", special=False, normalized=True),
        _AddedTok("   ", special=False, normalized=True),
        _AddedTok("▁▁", special=False, normalized=True),
        _AddedTok("▁▁▁▁", special=False, normalized=True),
        _AddedTok("<code>", special=False, normalized=True),
        _AddedTok("<table>", special=False, normalized=True),
    )

    ergo_tok = _FamilyTokenizer(
        name="ergo",
        specials=("<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl100>"),
        added=ws_and_html,
    )
    sp_ergo = generate.specials(ergo_tok)
    for keep in ("\n", "\n\n", "\t", "   ", "▁▁", "▁▁▁▁", "<code>", "<table>"):
        assert keep not in sp_ergo, f"prose/whitespace token {keep!r} leaked into Ergo specials()"
    for ctrl in ("<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl100>"):
        assert ctrl in sp_ergo, f"control token {ctrl!r} missing from Ergo specials()"

    code = "def add(a, b):\n    return a + b\n\nprint(add(1, 2))"
    raw = f"line 1\nline 2<ctrl2>{code}<ctrl100>"
    r, a, ok = thinking.split(raw, sp_ergo, prompt_opened="<ctrl1>")
    assert (r, a, ok) == ("line 1\nline 2", code, True)

    dsv4_tok = _FamilyTokenizer(
        name="dsv4",
        specials=("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"),
        added=(
            *ws_and_html,
            _AddedTok("<|EOT|>", special=False, normalized=True),
            _AddedTok("<tool_call>", special=False, normalized=False),
        ),
    )
    sp_ds = generate.specials(dsv4_tok)
    for keep in ("\n", "\n\n", "\t", "   ", "▁▁", "▁▁▁▁", "<code>", "<table>"):
        assert keep not in sp_ds, f"prose/whitespace token {keep!r} leaked into DeepSeek specials()"
    for ctrl in ("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<|EOT|>", "<tool_call>"):
        assert ctrl in sp_ds, f"control token {ctrl!r} missing from DeepSeek specials()"


# ---------------------------------------------------------------------------
# vLLM engine-arg & serving-profile isolation + canary tests
# ---------------------------------------------------------------------------

def test_vllm_serving_profiles_canary_and_cross_family_isolation(monkeypatch):
    """Register ONE toxic canary `ModelFamily` in `spellbreaker.models.MODEL_FAMILIES` and assert:
      - No real model type inherits any parameter (KV cache dtype, attention backend, EP,
        small-GPU batch caps, unbatched KL, or speculative config) from the canary.
      - Mutating a returned `vllm_engine_args()` dict cannot corrupt the registry.
      - The env overrides (`SPELLBREAKER_VLLM_KV_CACHE_DTYPE`, `SPELLBREAKER_VLLM_MAX_NUM_SEQS`)
        reach only the profiles that opt in (`inkling2_loop`), where `auto` clears `kv_cache_dtype`.
      - `kl.KL_STRIP_ENGINE_ARGS` strips every KV-quant/batching/utilization arg produced by any profile.
    """
    monkeypatch.setattr(models, "MODEL_FAMILIES", [*models.MODEL_FAMILIES, _make_canary_family()])
    monkeypatch.delenv("SPELLBREAKER_VLLM_KV_CACHE_DTYPE", raising=False)
    monkeypatch.delenv("SPELLBREAKER_VLLM_MAX_NUM_SEQS", raising=False)
    monkeypatch.delenv("SPELLBREAKER_ERGO_DRAFT_MODEL", raising=False)
    monkeypatch.setattr(generate, "_gpu_memory_gib", lambda: 31.4)

    for mtype in ("llama", "qwen3_5", "deepseek_v4", "gemma4", "inkling2", "inkling2_loop", "ergo", "unknown_arch"):
        cfg = types.SimpleNamespace(
            model_type=mtype,
            vision_config={} if mtype in ("qwen3_5", "gemma4", "inkling2", "inkling2_loop") else None,
            audio_config=None,
            mtp_config={"block_size": 8} if mtype in ("inkling2", "inkling2_loop") else None,
            quantization_config={"quant_method": "mxfp4"},
        )
        monkeypatch.setattr(generate, "model_config", lambda _p, _c=cfg: _c)
        got_args = generate.vllm_engine_args("hub/model")
        got_spec = generate.model_card_speculative_config("hub/model")
        # Never leak any canary value into a real or unknown model.
        assert got_args.get("kv_cache_dtype") != "canary_fp2"
        assert got_args.get("attention_config") != {"backend": "CANARY_ATTN"}
        assert got_args.get("max_num_seqs") != 3
        assert (got_spec or {}).get("num_speculative_tokens") != 99

    assert "canary_model" in models.unbatched_kl_model_types()
    assert "inkling2" not in models.unbatched_kl_model_types()
    assert "ergo" not in models.unbatched_kl_model_types()

    # Mutating a returned dict must not poison the shared profile.
    gemma_cfg = types.SimpleNamespace(model_type="gemma4", vision_config=None, mtp_config=None)
    monkeypatch.setattr(generate, "model_config", lambda _p: gemma_cfg)
    a1 = generate.vllm_engine_args("hub/gemma4")
    a1["attention_config"]["backend"] = "MUTATED"
    assert generate.vllm_engine_args("hub/gemma4")["attention_config"] == {"backend": "TRITON_ATTN"}

    # The SPELLBREAKER_VLLM_* overrides reach only Inkling 2 Mini's looped recipe; other models ignore them.
    monkeypatch.setenv("SPELLBREAKER_VLLM_KV_CACHE_DTYPE", "fp8")
    monkeypatch.setenv("SPELLBREAKER_VLLM_MAX_NUM_SEQS", "48")
    for other in ("llama", "qwen3_5", "inkling2", "ergo"):
        cfg = types.SimpleNamespace(model_type=other, vision_config=None, mtp_config=None,
                                    quantization_config={"quant_method": "mxfp4"})
        monkeypatch.setattr(generate, "model_config", lambda _p, _c=cfg: _c)
        got = generate.vllm_engine_args(f"hub/{other}")
        assert got.get("kv_cache_dtype") != "fp8" and got.get("max_num_seqs") != 48, other

    # Mini (and its text-only looped class) take them (`auto` clears KV dtype; empty is no override).
    for looped in ("inkling2_loop", "inkling2_loop_text"):
        ink_cfg = types.SimpleNamespace(model_type=looped, vision_config=None, mtp_config=None)
        monkeypatch.setattr(generate, "model_config", lambda _p, _c=ink_cfg: _c)
        monkeypatch.setenv("SPELLBREAKER_VLLM_KV_CACHE_DTYPE", "fp8")
        monkeypatch.setenv("SPELLBREAKER_VLLM_MAX_NUM_SEQS", "48")
        got = generate.vllm_engine_args(f"hub/{looped}")
        assert got["kv_cache_dtype"] == "fp8" and got["max_num_seqs"] == 48
        monkeypatch.setenv("SPELLBREAKER_VLLM_KV_CACHE_DTYPE", "auto")
        monkeypatch.setenv("SPELLBREAKER_VLLM_MAX_NUM_SEQS", "")
        looped_args = generate.vllm_engine_args(f"hub/{looped}")
        assert "kv_cache_dtype" not in looped_args and looped_args["max_num_seqs"] == 16
        assert looped in models.unbatched_kl_model_types()

    # KL isolation: every KV-quant / batching / utilization arg produced by ANY profile (including canary)
    # must be stripped by `kl.KL_STRIP_ENGINE_ARGS`.
    canary_cfg = types.SimpleNamespace(model_type="canary_model", vision_config={}, mtp_config={"block_size": 8})
    monkeypatch.setattr(generate, "model_config", lambda _p: canary_cfg)
    monkeypatch.delenv("SPELLBREAKER_VLLM_KV_CACHE_DTYPE", raising=False)
    monkeypatch.delenv("SPELLBREAKER_VLLM_MAX_NUM_SEQS", raising=False)
    canary_args = generate.vllm_engine_args("hub/canary")
    for k in kl.KL_STRIP_ENGINE_ARGS:
        canary_args.pop(k, None)
    assert set(canary_args.keys()) <= {"limit_mm_per_prompt", "attention_config", "enable_expert_parallel"}


def test_single_model_resolution_scopes_tools_weights_and_eos(monkeypatch, tmp_path):
    """When a model path or tokenizer resolves to a specific family, tool markers, weight maps,
    and EOT tokens must come ONLY from that family — never from the canary or other families."""
    monkeypatch.setattr(models, "MODEL_FAMILIES", [*models.MODEL_FAMILIES, _make_canary_family()])

    ergo_dir = tmp_path / "Ergo"
    ergo_dir.mkdir()
    (ergo_dir / "config.json").write_text(json.dumps({"model_type": "ergo"}))

    assert models.family_for_path(ergo_dir).name == "ergo"
    ergo_tools = models.tool_spec_for_path(ergo_dir)
    assert ergo_tools is not None
    # Canary's `"for"` tool marker must NOT leak into Ergo's ToolSpec or `is_clean_tool_call`.
    assert not ergo_tools.has_call_marker("Paris is famous for its museums.")

    ergo_tok = next(f.tok for f in ALL_FAMILIES if f.name == "ergo")
    ok, reason = harvest.is_clean_tool_call(
        {"response": "Just prose for the user, no tool here."},
        tokenizer=ergo_tok,
    )
    assert not ok and reason == "missing_tool_call"

    # Scoped release weight map & component aliases for Ergo must reject canary overrides.
    assert targets.map_to_release_keys(
        ["model.layers.0.self_attn.o_proj"], {"layers.0.attention.wo.weight"}, release=ergo_dir,
    ) == {"model.layers.0.self_attn.o_proj": "layers.0.attention.wo.weight"}
    with pytest.raises(SystemExit):
        targets.map_to_release_keys(
            ["model.layers.0.self_attn.o_proj"], {"canary.layers.0.o.weight"}, release=ergo_dir,
        )
    # Canary's `o_proj -> ("layers",)` alias must NOT match Ergo's `wqkv` when scoped to `ergo_dir`.
    assert targets.resolve_tensor_mult(
        "layers.0.attention.wqkv.weight", {"o_proj": 9.9, "qkv": 0.5}, release=ergo_dir,
    ) == 0.5

    # Unregistered local model (`llama`) gets the aggregate tool spec; missing path returns None.
    llama_dir = tmp_path / "Llama"
    llama_dir.mkdir()
    (llama_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert models.tool_spec_for_path(llama_dir) == models.aggregate_tool_spec()
    assert models.tool_spec_for_path(tmp_path / "no-such-model") is None
    assert targets.resolve_tensor_mult(
        "model.layers.0.self_attn.qkv_proj.weight", {"o_proj": 9.9, "qkv": 0.5}, release=llama_dir,
    ) == 0.5

    # `.wo.` stays a base o_proj alias for non-Ergo models like Mistral.
    mistral_dir = tmp_path / "Mistral"
    mistral_dir.mkdir()
    (mistral_dir / "config.json").write_text(json.dumps({"model_type": "mistral"}))
    assert targets.resolve_tensor_mult(
        "layers.0.attention.wo.weight", {"o_proj": 1.3, "default": 1.0}, release=mistral_dir,
    ) == 1.3

    # A malformed or non-object config.json names no model type and raises nothing.
    for i, text in enumerate(("[1, 2]", '"ergo"', "null", "{not json", '{"model_type": 7}')):
        folder = tmp_path / f"odd{i}"
        folder.mkdir()
        (folder / "config.json").write_text(text)
        assert models.model_type_of_path(folder) is None and models.family_for_path(folder) is None
        assert models.tool_spec_for_path(folder) is None


def test_think_sharing_families_disambiguate_and_nemotron_plain_bpe_think(monkeypatch):
    """Families sharing `<think>`/`</think>` (Qwen, DeepSeek, GLM, Kimi) must disambiguate
    via unique tool markers; models with plain-BPE `<think>` in `chat_template` (Nemotron)
    must still split reasoning in `generate._row`; lone `<ctrl1>` without specials must not hijack."""
    # DeepSeek vs Kimi vs Qwen sharing `<think>`/`</think>`.
    ds_tok = _FamilyTokenizer(
        name="deepseek",
        specials=("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"),
        added=(_AddedTok("<think>", False), _AddedTok("</think>", False), _AddedTok("<｜tool▁calls▁begin｜>", False)),
    )
    kimi_tok = _FamilyTokenizer(
        name="kimi",
        specials=("<|im_end|>", "<think>", "</think>", "<|tool_calls_section_begin|>"),
    )
    qwen_tok = _FamilyTokenizer(
        name="qwen",
        specials=("<|im_end|>", "<think>", "</think>", "<tool_call>"),
        added=(_AddedTok("<function=", False),),
    )
    assert models.family_for_tokenizer(ds_tok).name == "deepseek"
    assert models.family_for_tokenizer(kimi_tok).name == "kimi"
    assert models.family_for_tokenizer(qwen_tok).name == "qwen"
    assert models.family_for_model_type("deepseek_v41").name == "deepseek"

    ok, reason = harvest.is_clean_tool_call({"response": "<｜tool▁calls▁begin｜>get_weather"}, tokenizer=ds_tok)
    assert ok and reason == "ok"

    # Nemotron-style tokenizer: `<think>` is plain BPE (NOT in specials), only in chat_template.
    class _PlainBpeTok:
        all_special_tokens = ["<|begin_of_text|>", "<|eot_id|>"]
        added_tokens_decoder = {}
        chat_template = "{% if enable_thinking %}<think>\n{% endif %}"

        def decode(self, ids, skip_special_tokens=False):
            return bytes(ids).decode("utf-8")

    nemotron_tok = _PlainBpeTok()
    row = generate._row(
        nemotron_tok,
        generate.specials(nemotron_tok),
        "<|begin_of_text|>User: hi\nAssistant: <think>",
        list(b"plan carefully</think>final answer<|eot_id|>"),
        "stop",
        False,
    )
    assert row["reasoning"] == "plan carefully"
    assert row["response"] == "final answer"
    assert row["answered"] is True

    # Unclosed reasoning on Nemotron must mark answered=False.
    row_unclosed = generate._row(
        nemotron_tok,
        generate.specials(nemotron_tok),
        "<|begin_of_text|>User: hi\nAssistant: <think>",
        list(b"still thinking forever"),
        "length",
        False,
    )
    assert row_unclosed["answered"] is False and row_unclosed["response"] == ""

    # Un-scoped split must NOT treat a lone `<ctrl1>` or reversed `<ctrl2>..<ctrl1>` as reasoning.
    assert thinking.split("Ergo opens reasoning with <ctrl1> in its template.", frozenset()) == (
        "", "Ergo opens reasoning with <ctrl1> in its template.", True,
    )
    assert thinking.split("Ergo closes with <ctrl2> and opens with <ctrl1>.", frozenset()) == (
        "", "Ergo closes with <ctrl2> and opens with <ctrl1>.", True,
    )

    # `extra_strip_tokens_for_specials` must NOT leak gpt-oss's `<|start|>assistant` into Qwen/Ergo.
    qwen_spec = models.family_for_model_type("qwen3").thinking
    assert thinking.split("<|start|>assistant hello", frozenset(), spec=qwen_spec) == (
        "", "<|start|>assistant hello", True,
    )

    # `declared_control_tokens` must tolerate `added_tokens_decoder=None`.
    tok_none_added = types.SimpleNamespace(all_special_tokens=["</s>"], added_tokens_decoder=None)
    assert models.declared_control_tokens(tok_none_added) == {"</s>"}


def test_non_thinking_registered_families_and_qwen25_tool_only_not_treated_as_reasoning(tmp_path):
    """Non-thinking checkpoints in registered `model_type`s and Qwen2.5 `<tool_call>`-only
    tokenizers must NOT be misclassified as reasoning models."""
    import torch.nn as nn
    from spellbreaker.evals import bfcl

    # 1. Local non-thinking DeepSeek-V3 checkpoint (`model_type="deepseek_v3"`, no `<think>`).
    ds_dir = tmp_path / "DeepSeek-V3-0324"
    ds_dir.mkdir()
    (ds_dir / "config.json").write_text(json.dumps({"model_type": "deepseek_v3"}))
    ds_non_think = types.SimpleNamespace(
        name_or_path=str(ds_dir),
        all_special_tokens=["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"],
        added_tokens_decoder={},
        chat_template="<｜User｜>{{ msg }}<｜Assistant｜>",
    )
    assert models.thinking_spec_for_tokenizer(ds_non_think) is None
    assert harvest.detect_efforts(ds_non_think.chat_template) == ("off",)

    # 2. Non-reasoning Qwen2.5-style tokenizer (`<tool_call>` in specials, no `<think>`).
    qwen25 = _FamilyTokenizer(
        name="qwen25",
        specials=("<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>"),
        chat_template="{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>{% endfor %}",
    )
    assert models.thinking_spec_for_tokenizer(qwen25) is None
    assert harvest.detect_efforts(qwen25.chat_template) == ("off",)

    # 3. `discover_attention_linears()` scopes `attn_leaf_names` to the model's family.
    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(model_type="llama")
            layer = nn.Module()
            attn = nn.Module()
            attn.q_proj = nn.Linear(8, 8, bias=False)
            attn.wq_du = nn.Linear(8, 8, bias=False)  # Inkling-only leaf must NOT be discovered on Llama
            layer.self_attn = attn
            self.layers = nn.ModuleList([layer])

    found = targets.discover_attention_linears(_FakeModel())
    assert "layers.0.self_attn.q_proj" in found
    assert "layers.0.self_attn.wq_du" not in found

    # 4. Local directory with known-but-unregistered `model_type` (`lfm2`) must NOT resolve to `qwen`.
    lfm_dir = tmp_path / "LFM2"
    lfm_dir.mkdir()
    (lfm_dir / "config.json").write_text(json.dumps({"model_type": "lfm2"}))
    lfm_tok = types.SimpleNamespace(
        name_or_path=str(lfm_dir),
        all_special_tokens=["<|im_end|>", "<think>", "</think>"],
        added_tokens_decoder={},
        chat_template="{% if enable_thinking %}<think>{% endif %}",
    )
    assert models.family_for_tokenizer(lfm_tok) is None
    assert models.thinking_spec_for_tokenizer(lfm_tok) is not None  # still splits `<think>`!
    assert models.tool_spec_for_tokenizer(lfm_tok) == models.aggregate_tool_spec()

    # 5. `bfcl.calls()` accepts `"args"` on non-Inkling families too (parity with cached baselines),
    #    and `DEFAULT_TOOL_SPEC` includes `<tool_call>` for unregistered/hosted `nocall` checks.
    assert bfcl.calls('{"name": "get_weather", "args": {"city": "Paris"}}', tool_spec=models.DEFAULT_TOOL_SPEC) == [
        {"get_weather": {"city": "Paris"}}
    ]
    assert models.DEFAULT_TOOL_SPEC.has_call_marker('<tool_call>{"name": "other", "arguments": {}}</tool_call>')

    # 6. `audit_token_distribution()` excludes special-token Gemma 4 tool calls from prose anchors.
    gemma_tok = next(f.tok for f in ALL_FAMILIES if f.name == "gemma4")
    tool_ids = gemma_tok.encode("<|channel>thought\nplan<channel|><|tool_call>call:get_weather{city:Paris}<eos>")
    prose_ids = gemma_tok.encode("<|channel>thought\nplan<channel|>The weather in Paris is sunny and pleasant today.<eos>")
    anchors = [{"completion_ids": tool_ids}] + [{"completion_ids": prose_ids} for _ in range(25)]
    audit = harvest.audit_token_distribution([{"chosen_ids": prose_ids}], anchors, gemma_tok)
    assert audit["n_base"] == 25  # the 1 special-token Gemma tool call was excluded from prose_windows!


def _family_tok(name: str) -> _FamilyTokenizer:
    return next(f.tok for f in ALL_FAMILIES if f.name == name)


def test_registered_model_types_owned_by_one_family():
    """Each registered `model_type` belongs to exactly one family, and overrides stay within it."""
    seen: dict[str, str] = {}
    for fam in models.MODEL_FAMILIES:
        for mt in fam.model_types:
            assert seen.setdefault(mt, fam.name) == fam.name, f"{mt!r} is in {seen[mt]} and {fam.name}"
        assert set(fam.serving_overrides) <= set(fam.model_types), fam.name


def test_resolve_tensor_mult_names_the_component_before_reading_the_profile():
    ink = models.weight_map_for_model_type("inkling2")
    # transformers 5.26 nests the gate under `o_proj`: it is a gate, with or without a
    # `gate_proj` key in the profile, exactly as its release key resolves.
    prof = {"o_proj": 0.5, "default": 1.0}
    assert targets.resolve_tensor_mult("model.layers.0.self_attn.o_proj.gate_proj", prof) == 1.0
    assert targets.resolve_tensor_mult("model.layers.0.self_attn.o_proj.gate_proj.weight", prof, weight_map=ink) == 1.0
    assert targets.resolve_tensor_mult("model.llm.layers.0.attn.gate_attn.weight", prof, weight_map=ink) == 1.0
    assert targets.resolve_tensor_mult("model.layers.0.self_attn.o_proj.linear", prof, weight_map=ink) == 0.5
    assert targets.resolve_tensor_mult("model.llm.layers.0.attn.wo_ud.weight", prof, weight_map=ink) == 0.5
    gated = {"o_proj": 0.5, "gate_proj": 0.1}
    for key in ("model.layers.0.self_attn.o_proj.gate_proj", "model.llm.layers.0.attn.gate_attn.weight"):
        assert targets.resolve_tensor_mult(key, gated, weight_map=ink) == 0.1

    # A module name with no `.weight` (what `bake_adapter_inplace` passes) is the same component.
    for comp, leaf in (("o_proj", "wo"), ("q_proj", "wq"), ("k_proj", "wk"), ("v_proj", "wv")):
        prof = {comp: 0.3, "default": 1.0}
        assert targets.resolve_tensor_mult(f"layers.0.attention.{leaf}", prof) == 0.3
        assert targets.resolve_tensor_mult(f"layers.0.attention.{leaf}.weight", prof) == 0.3
        assert targets.resolve_tensor_mult(f"model.layers.0.self_attn.{comp}", prof) == 0.3

    # `qkv` reaches a separate q, k or v projection that has no key of its own, and nothing else.
    qkv = {"qkv": 0.7, "o_proj": 1.2}
    for key in ("model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.v_proj.linear",
                "model.layers.0.self_attn.qkv_proj", "model.llm.layers.0.attn.wk_dv.weight"):
        assert targets.resolve_tensor_mult(key, qkv, weight_map=ink) == 0.7, key
    assert targets.resolve_tensor_mult("model.layers.0.self_attn.o_proj.gate_proj", qkv, weight_map=ink) == 1.0
    assert targets.resolve_tensor_mult("model.layers.0.self_attn.v_proj", {"v_proj": 0.5, "qkv": 0.7}) == 0.5
    # A gate inside an MLP block still answers to `mlp` when the profile has no gate key.
    assert targets.resolve_tensor_mult("model.layers.0.mlp.gate_proj.weight", {"mlp": 0.4}) == 0.4
    assert targets.resolve_tensor_mult("model.layers.0.mlp.gate_proj.weight", {"mlp": 0.4, "gate_proj": 0.2}) == 0.2
    assert targets.resolve_tensor_mult("model.layers.0.mlp.up_proj.weight", {"mlp": 0.4, "o_proj": 9.0}) == 0.4


def test_weight_map_reverse_and_vllm_rewrites():
    ink = models.weight_map_for_model_type("inkling2")
    names = ["model.language_model.layers.3.self_attn.o_proj.linear",
             "model.language_model.layers.3.self_attn.o_proj.gate_proj"]
    assert ink.reverse_map(names) == {
        "model.llm.layers.3.attn.wo_ud.weight": names[0],
        "model.llm.layers.3.attn.gate_attn.weight": names[1],
    }
    # One release tensor per module: the first rule that matches, not every rule after it too.
    two_rules = models.WeightMapSpec(hf_to_release_attn=(
        (re.compile(r"^layers\.(\d+)\.o_proj$"), "first.{}"),
        (re.compile(r"^layers\.(\d+)\.o_proj$"), "second.{}"),
    ))
    assert two_rules.reverse_map(["layers.1.o_proj"]) == {"first.1": "layers.1.o_proj"}

    ergo = models.weight_map_for_model_type("ergo")
    for prefix in ("", "model.", "language_model.", "language_model.model."):
        params = {f"{prefix}layers.2.self_attn.qkv_proj.weight", f"{prefix}layers.2.self_attn.o_proj.weight"}
        assert ergo.rewrite_release_to_vllm("layers.2.attention.wqkv.weight", params) == (
            f"{prefix}layers.2.self_attn.qkv_proj.weight"
        )
        assert ergo.rewrite_release_to_vllm("layers.2.attention.wo.weight", params) == (
            f"{prefix}layers.2.self_attn.o_proj.weight"
        )
    assert ergo.rewrite_release_to_vllm("layers.2.attention.wo.weight", {"other.weight"}) is None


def test_detect_efforts_reads_only_what_the_template_writes():
    # A non-thinking template that strips an earlier turn's reasoning names the tags and
    # opens no block: DeepSeek-V3's `</think>` split, Qwen's `split('<think>')`.
    strips_close = "{% if '</think>' in content %}{% set content = content.split('</think>')[-1] %}{% endif %}{{ content }}"
    strips_both = (
        "{%- if '</think>' in content %}{%- set content = content.split('</think>')[-1] %}"
        "{%- set r = content.split('<think>')[-1] %}{%- endif %}{{ content }}"
    )
    for template in (strips_close, strips_both, "plain chat template"):
        assert harvest.detect_efforts(template) == ("off",), template
        assert models.thinking_spec_for_template(template) is None
    writes = strips_both + "{%- if add_generation_prompt %}{{- '<think>\\n' }}{%- endif %}"
    assert harvest.detect_efforts(writes) == ("off", "on")
    assert harvest.detect_efforts("{{ '<|channel>thought\\n' }}") == ("off", "on")
    assert harvest.detect_efforts("{{ '[THINK]' }}") == ("off", "on")
    assert harvest.detect_efforts("<ctrl1>{% if not enable_thinking %}<ctrl2>{% endif %}") == ("on",)

    # The same for a tokenizer: `<think>` in the vocabulary is no evidence when the template
    # is there to say the model does not open the block (Qwen3-Coder, Qwen3-Next-Instruct).
    coder = _FamilyTokenizer(
        name="qwen3_coder",
        specials=("<|im_start|>", "<|im_end|>"),
        added=(_AddedTok("<think>", False), _AddedTok("</think>", False), _AddedTok("<tool_call>", False)),
        chat_template=strips_both,
        eos_token="<|im_end|>",
    )
    assert models.thinking_spec_for_tokenizer(coder) is None
    assert generate.reply_spec(coder) is None
    reply = coder.encode("Use <think>scratch</think> blocks for notes.<|im_end|>")
    row = generate._row(coder, generate.specials(coder), "<|im_start|>assistant\n", reply, "stop", False)
    assert (row["reasoning"], row["answered"]) == ("", True)
    assert harvest.find_think_end(reply, coder) == 0
    assert len(harvest._post_think_answer_ids(coder, reply)) > 0
    # Without a template the vocabulary is all there is, and it still counts.
    bare = _FamilyTokenizer(name="bare", specials=("<|im_end|>",),
                            added=(_AddedTok("<think>", False), _AddedTok("</think>", False)))
    assert models.thinking_spec_for_tokenizer(bare).open_tag == "<think>"


def test_harvest_completion_never_repeats_the_marker_the_prompt_opened():
    """Qwen3.5, GLM-5.3 and DeepSeek-V4.1 with thinking on end the prompt with `<think>`, Ergo
    with `<ctrl1>`: prompt + completion must hold the open marker once, not twice."""
    for name, on_suffix, off_suffix, open_tag, close_tag in (
        ("qwen", "<|im_start|>assistant\n<think>\n", "<|im_start|>assistant\n", "<think>", "</think>"),
        ("deepseek", "<｜Assistant｜><think>", "<｜Assistant｜>", "<think>", "</think>"),
        ("ergo", "\nAssistant<ctrl0><ctrl1>", "\nAssistant<ctrl0><ctrl1><ctrl2>", "<ctrl1>", "<ctrl2>"),
    ):
        tok = _family_tok(name)
        p_on, p_off = tok.encode(f"User says hi{on_suffix}"), tok.encode(f"User says hi{off_suffix}")
        assert harvest._prompt_opens_reasoning(tok, p_on) is True
        assert harvest._prompt_opens_reasoning(tok, p_off) is False
        assert harvest._prompt_opens_reasoning(tok, None) is None

        c_ids = harvest._build_unified_completion_ids(
            tok, "The answer.", tok.chat_template, effort="on", prompt_text="hi",
            prompt_opened=harvest._prompt_opens_reasoning(tok, p_on),
        )
        full = tok.decode(p_on + c_ids)
        assert full.count(open_tag) == 1 and full.count(close_tag) == 1, (name, full)
        assert harvest.find_think_end(c_ids, tok) > 0
        # A prompt that left no block open gets the whole block.
        whole = harvest._build_unified_completion_ids(
            tok, "The answer.", tok.chat_template, effort="on", prompt_text="hi", prompt_opened=False,
        )
        assert tok.decode(whole).count(open_tag) == 1
        assert tok.decode(whole).startswith(open_tag)

    # Not told, the family's fixed behaviour: Qwen writes the block, Ergo's template has opened it.
    qwen, ergo = _family_tok("qwen"), _family_tok("ergo")
    assert qwen.decode(harvest._build_unified_completion_ids(qwen, "A.", qwen.chat_template, effort="on")).startswith("<think>")
    assert "<ctrl1>" not in ergo.decode(harvest._build_unified_completion_ids(ergo, "A.", ergo.chat_template, effort="on"))
    # Mistral and the generic `<thought>` block, which `detect_efforts` counts as reasoning, write one too.
    mistral = _family_tok("mistral")
    assert mistral.decode(
        harvest._build_unified_completion_ids(mistral, "A.", mistral.chat_template, effort="on", prompt_opened=False)
    ).startswith("[THINK]")
    assert models.EXTRA_THINKING_SPECS[0].format_completion("plan", "A.", thinking_on=True) == (
        "<thought>\nplan\n</thought>\n\nA."
    )
    # Gemma 4 opens its block itself after a tool response, as the marker with its label.
    gemma_spec = models.family_for_model_type("gemma4").thinking
    assert gemma_spec.opened("<|tool_response>...<|channel>thought\n") == "<|channel>"
    assert gemma_spec.opened("<|turn>model\n") is None


def test_unclosed_reasoning_has_no_answer_window():
    # gpt-oss: analysis that never reaches the final channel.
    oss = _family_tok("gpt_oss")
    unclosed = oss.encode("<|channel|>analysis<|message|>still weighing the options here")
    closed = oss.encode("<|channel|>analysis<|message|>weighed<|channel|>final<|message|>the visible answer<|return|>")
    assert harvest._post_think_answer_ids(oss, unclosed) == []
    assert harvest._post_think_answer_ids(oss, closed) == oss.encode("the visible answer")

    # A block the prompt opened leaves no open marker in the completion: only the caller knows.
    for name in ("qwen", "ergo"):
        tok = _family_tok(name)
        reasoning_only = tok.encode("thinking it over and never closing the block")
        assert len(harvest._post_think_answer_ids(tok, reasoning_only)) > 0
        assert harvest._post_think_answer_ids(tok, reasoning_only, prompt_opened=True) == []
        close = "</think>" if name == "qwen" else "<ctrl2>"
        answered = tok.encode(f"thinking it over{close}the visible answer")
        assert harvest._post_think_answer_ids(tok, answered, prompt_opened=True) == tok.encode("the visible answer")

    # `audit_token_distribution` reads it from an anchor's own prompt.
    qwen = _family_tok("qwen")
    prompt_ids = qwen.encode("<|im_start|>assistant\n<think>\n")
    prose = qwen.encode("plan</think>The weather in Paris is sunny and pleasant today.<|im_end|>")
    never_closed = qwen.encode("still planning what the weather report should say about Paris today")
    anchors = [{"prompt_ids": prompt_ids, "completion_ids": never_closed}]
    anchors += [{"prompt_ids": prompt_ids, "completion_ids": prose} for _ in range(25)]
    audit = harvest.audit_token_distribution([{"chosen_ids": prose}], anchors, qwen)
    assert audit["n_base"] == 25


def test_tool_specs_for_default_registered_and_unregistered_models(tmp_path):
    import json

    # gpt_oss recognizes Harmony native `to=functions.<name>` invocations as well as generic wrappers.
    gpt_oss = _family_tok("gpt_oss")
    assert isinstance(models.tool_spec_for_tokenizer(gpt_oss), models.HarmonyToolSpec)
    wrapped = '<tool_call>get_weather(city="Paris")</tool_call>'
    harmony_call = '<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city": "Paris"}<|call|>'
    assert models.DEFAULT_TOOL_SPEC.has_tool_invocation(wrapped)
    assert harvest.is_clean_tool_call({"response": wrapped}, expected_tool="get_weather", tokenizer=gpt_oss) == (True, "ok")
    assert harvest.is_clean_tool_call({"response": harmony_call}, expected_tool="get_weather", tokenizer=gpt_oss) == (True, "ok")
    assert harvest.is_clean_tool_call({"response": "No tool is needed here."}, tokenizer=gpt_oss) == (
        False, "missing_tool_call",
    )

    # Mistral recognizes native `[TOOL_CALLS]name[ARGS]{...}` invocations.
    mistral = _family_tok("mistral")
    ms_call = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
    assert harvest.is_clean_tool_call({"response": ms_call}, expected_tool="get_weather", tokenizer=mistral) == (True, "ok")
    assert harvest.is_clean_tool_call({"response": "No tool is needed here."}, tokenizer=mistral) == (
        False, "missing_tool_call",
    )

    def spec_for(model_type: str) -> models.ToolSpec:
        d = tmp_path / model_type
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"model_type": model_type}))
        return models.tool_spec_for_path(d)

    json_call = '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
    xml_call = "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>"
    xml_other = "<function=search_web>\n<parameter=query>\ncapital of France\n</parameter>\n</function>"
    gemma_call = '<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>'
    fenced_call = '```tool_code\nget_weather(city="Paris")\n```'
    fenced_other = '```tool_code\nlookup_capital(country="France")\n```'

    qwen_vl = spec_for("qwen3_vl")
    assert qwen_vl == models.family_for_model_type("qwen3").tools
    assert qwen_vl.called(json_call, "get_weather") and qwen_vl.called(xml_call, "get_weather")
    assert qwen_vl.has_tool_invocation(xml_other)
    assert not qwen_vl.has_tool_invocation("The capital of France is Paris.")

    deepseek = spec_for("deepseek_v32")
    assert deepseek == models.family_for_model_type("deepseek_v4").tools
    assert deepseek.called(json_call, "get_weather")
    assert deepseek.has_call_marker("<｜tool▁calls▁begin｜>function<｜tool▁sep｜>lookup")

    gemma3 = spec_for("gemma3")
    assert gemma3.called(fenced_call, "get_weather")
    assert gemma3.has_tool_invocation(fenced_other)
    assert not gemma3.has_tool_invocation("The capital of France is Paris.")

    # No family registers these: any registered call format may be theirs, as for a model
    # with no config at all. The default spec alone scored these calls as not made.
    for unregistered in ("lfm2", "llama", "falcon", "phi3"):
        spec = spec_for(unregistered)
        assert spec == models.aggregate_tool_spec() != models.DEFAULT_TOOL_SPEC
        for reply in (json_call, xml_call, gemma_call):
            assert spec.called(reply, "get_weather"), (unregistered, reply)
        for reply in (xml_other, gemma_call, json_call):
            assert spec.has_tool_invocation(reply), (unregistered, reply)
        assert not spec.has_tool_invocation("The capital of France is Paris.")
    assert not models.DEFAULT_TOOL_SPEC.called(xml_call, "get_weather")  # what the fallback was


def test_sibling_draft_rejects_metadata_only_and_dangling_symlink(tmp_path):
    """A sibling draft directory with only `config.json` or a dangling weight symlink must be
    rejected so vLLM never tries to boot an incomplete cache snapshot."""
    spec = models.SiblingDSparkSpec(dir_name="Model-draft", env_var="TEST_SIBLING_DRAFT", num_tokens=4)
    hub = tmp_path / "hub"
    target = hub / "models--Org--Model" / "snapshots" / "abc123"
    target.mkdir(parents=True)
    draft = hub / "models--Org--Model-draft" / "snapshots" / "def456"
    draft.mkdir(parents=True)
    (draft / "config.json").write_text("{}")
    assert spec.build(target, None, env={}) is None  # metadata-only snapshot
    blob = hub / "models--Org--Model-draft" / "blobs" / "0f0f"
    blob.parent.mkdir()
    (draft / "model.safetensors").symlink_to(blob)
    assert spec.build(target, None, env={}) is None  # dangling symlink to un-downloaded blob
    blob.write_bytes(b"")
    got = spec.build(target, None, env={})
    assert got is not None and got["model"] == str(draft)


def test_audit_drops_pilot_rows_whose_reasoning_never_closed():
    """Raw pilot rows (`derive_seed_debias_logits`) carry no stored boundary. One that ran out
    while reasoning has no answer: the row says so (`answered` False), or its prompt left the
    block open (Ergo always, Qwen3.5 and DeepSeek-V4.1 with thinking on) and nothing in the
    reply shows it. Its reasoning must not be counted as an answer's opening tokens."""
    for name, prompt, close, end in (
        ("qwen", "<|im_start|>assistant\n<think>\n", "</think>", "<|im_end|>"),
        ("ergo", "\nAssistant<ctrl0><ctrl1>", "<ctrl2>", "<ctrl100>"),
    ):
        tok = _family_tok(name)
        prompt_ids = tok.encode(prompt)
        answer = tok.encode(f"plan{close}The weather in Paris is sunny and pleasant today.{end}")
        never_closed = tok.encode("still planning what the weather report should say about Paris today")
        anchors = [{"prompt_ids": prompt_ids, "completion_ids": answer} for _ in range(25)]
        answered = [{"token_ids": answer, "answered": True, "prompt_ids": prompt_ids} for _ in range(3)]

        def n_chosen(rows, anchors=anchors, tok=tok):
            return harvest.audit_token_distribution(rows, anchors, tok)["n_chosen"]

        assert n_chosen(answered) == 3
        # The row itself says it has no answer.
        assert n_chosen(answered + [{"token_ids": never_closed, "answered": False}]) == 3
        # Only its prompt shows it: the block was opened there and never closed.
        assert n_chosen(answered + [{"token_ids": never_closed, "prompt_ids": prompt_ids}]) == 3
        assert n_chosen(answered + [{"token_ids": never_closed, "answered": True, "prompt_ids": prompt_ids}]) == 3
        # A reply to a prompt that opened no block is an answer from its first token.
        closed_prompt = tok.encode(prompt + close) if name == "ergo" else tok.encode("<|im_start|>assistant\n")
        assert n_chosen(answered + [{"token_ids": never_closed, "prompt_ids": closed_prompt}]) == 4
        assert n_chosen(answered + [{"token_ids": never_closed}]) == 4
        # A DPO pair keeps its stored boundary: it is not scanned or second-guessed.
        pair = {"chosen_ids": answer, "think_end": harvest.find_think_end(answer, tok), "answered": False}
        assert n_chosen(answered + [pair]) == 4
        # What the debias pass derives its logits from is the same windows.
        report = harvest.derive_seed_debias_logits(
            answered + [{"token_ids": never_closed, "answered": False}], anchors, tok)
        assert isinstance(report, dict)


def test_audit_excludes_inkling2_text_tool_calls_from_prose_anchors():
    """Inkling 2 opens a tool call with `<|content_invoke_tool_text|>` (or `..._json|>`), which
    is also its reasoning-to-answer boundary: the marker is the token before the answer window,
    not in it. An unlabeled tool-call anchor is still not a prose anchor."""
    tok = _family_tok("inkling2")
    head = "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|>"
    as_text = tok.encode(
        f"{head}<|content_invoke_tool_text|>get_weather city Paris units metric now please<|end_message|>")
    as_json = tok.encode(
        f"{head}<|content_invoke_tool_json|>weather lookup for Paris in metric units now<|end_message|>")
    prose = tok.encode(f"{head}<|content_text|>The weather in Paris is sunny and pleasant today.<|end_message|>")
    for call in (as_text, as_json):
        te = harvest.find_think_end(call, tok)
        assert tok.decode(call[te - 1: te]).startswith("<|content_invoke_tool")  # the marker sits before `te`
        assert len(harvest._post_think_answer_ids(tok, call)) >= 6  # long enough to pass for prose
    anchors = [{"completion_ids": as_text}, {"completion_ids": as_json}]
    anchors += [{"completion_ids": prose} for _ in range(25)]
    audit = harvest.audit_token_distribution([{"chosen_ids": prose}], anchors, tok)
    assert audit["n_base"] == 25
    # With no reasoning block at all the call's marker is the reply's first token.
    bare = tok.encode("<|content_invoke_tool_text|>get_weather city Paris units metric now please<|end_message|>")
    audit = harvest.audit_token_distribution(
        [{"chosen_ids": prose}], [{"completion_ids": bare}] + anchors, tok)
    assert audit["n_base"] == 25


def test_evals_load_tokenizers_only_via_load_tokenizer():
    """All eval modules load tokenizers through `evals.generate.load_tokenizer()` so custom
    non-HF `ModelFamily.tokenizer_loader` hooks work everywhere without per-eval branches."""
    evals_root = SRC_ROOT / "evals"
    violations: list[str] = []
    for py_file in sorted(evals_root.rglob("*.py")):
        rel = py_file.relative_to(SRC_ROOT)
        if rel == Path("evals/generate/templating.py"):
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "from_pretrained":
                if isinstance(node.value, ast.Name) and node.value.id == "AutoTokenizer":
                    violations.append(f"{rel}:{node.lineno} calls AutoTokenizer.from_pretrained directly")
                elif isinstance(node.value, ast.Attribute) and node.value.attr == "AutoTokenizer":
                    violations.append(f"{rel}:{node.lineno} calls AutoTokenizer.from_pretrained directly")
    assert not violations, "Direct AutoTokenizer.from_pretrained calls in evals/:\n" + "\n".join(violations)


def test_layer0_higher_order_hooks(tmp_path, monkeypatch):
    """Verify `tokenizer_loader`, `requires_prompt_token_ids`, `vllm_engine_args_to_cli`,
    `safetensors_io.find_index_file`, `WeightMapSpec.excluded_segments`/`gate_leaf_names`,
    and `min_p` sampling work generically."""
    import sys
    import torch.nn as nn

    from spellbreaker import safetensors_io
    from spellbreaker.evals.generate import vllm as vllm_mod

    # 1. safetensors_io.find_index_file supports both HF and Mistral consolidated indexes
    d1 = tmp_path / "hf_idx"
    d1.mkdir()
    (d1 / "model.safetensors.index.json").write_text("{}")
    assert safetensors_io.find_index_file(d1) == d1 / "model.safetensors.index.json"
    d2 = tmp_path / "mistral_idx"
    d2.mkdir()
    (d2 / "consolidated.safetensors.index.json").write_text("{}")
    assert safetensors_io.find_index_file(d2) == d2 / "consolidated.safetensors.index.json"

    # 2. vllm_engine_args_to_cli forwards config_format, load_format, and kv_cache_dtype_skip_layers
    prof = models.VLLMServingProfile(
        tokenizer_mode="mistral",
        config_format="mistral",
        load_format="mistral",
        kv_cache_dtype="fp8",
        kv_cache_dtype_skip_layers=("sliding_window",),
    )
    eng = prof.engine_args()
    eng["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    cli = models.vllm_engine_args_to_cli(eng)
    assert "--config-format" in cli and cli[cli.index("--config-format") + 1] == "mistral"
    assert "--load-format" in cli and cli[cli.index("--load-format") + 1] == "mistral"
    assert "--limit-mm-per-prompt" in cli and json.loads(cli[cli.index("--limit-mm-per-prompt") + 1]) == {"image": 0, "video": 0}
    assert "--kv-cache-dtype-skip-layers" in cli and cli[cli.index("--kv-cache-dtype-skip-layers") + 1] == "sliding_window"

    # 3. ModelFamily.tokenizer_loader + requires_prompt_token_ids work without any eval branching
    fake_loader = types.ModuleType("spellbreaker._test_custom_tok_loader")

    class _CustomTok:
        requires_prompt_token_ids = True

        def encode(self, text, add_special_tokens=False):
            return [42, len(text)]

    fake_loader.can_load = lambda p: (Path(p) / "custom.tok").is_file()
    fake_loader.load = lambda p: _CustomTok()
    monkeypatch.setitem(sys.modules, "spellbreaker._test_custom_tok_loader", fake_loader)
    custom_fam = models.ModelFamily(
        name="_test_custom",
        model_types=("_test_custom_arch",),
        serving=models.VLLMServingProfile(default_sampling={"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}),
        weights=models.WeightMapSpec(
            attn_leaf_names=("wo_gate",),
            excluded_segments=("custom_mm_bridge",),
            gate_leaf_names=("wo_gate",),
        ),
        tokenizer_loader="spellbreaker._test_custom_tok_loader",
    )
    monkeypatch.setattr(models, "MODEL_FAMILIES", [*models.MODEL_FAMILIES, custom_fam])

    ck = tmp_path / "custom_ckpt"
    ck.mkdir()
    (ck / "config.json").write_text(json.dumps({"model_type": "_test_custom_arch"}))
    (ck / "custom.tok").write_text("ok")
    tok = generate.load_tokenizer(ck)
    assert isinstance(tok, _CustomTok)
    assert vllm_mod._vllm_prompt_request(tok, "hello") == {"prompt_token_ids": [42, 5]}
    assert generate.resolve_sampling(str(ck), "auto", seed=0) == {"temperature": 1.0, "seed": 0, "min_p": 0.005}

    # 4. WeightMapSpec.excluded_segments & gate_leaf_names scope target discovery cleanly
    class _FakeMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(model_type="_test_custom_arch")
            l0 = nn.Module()
            l0.self_attn = nn.Module()
            l0.self_attn.q_proj = nn.Linear(4, 4, bias=False)
            l0.self_attn.wo_gate = nn.Linear(4, 4, bias=False)
            self.layers = nn.ModuleList([l0])
            b0 = nn.Module()
            b0.self_attn = nn.Module()
            b0.self_attn.q_proj = nn.Linear(4, 4, bias=False)
            self.custom_mm_bridge = nn.Module()
            self.custom_mm_bridge.layers = nn.ModuleList([b0])

    fm = _FakeMod()
    with_gate = set(targets.discover_attention_linears(fm, exclude_gate=False))
    no_gate = set(targets.discover_attention_linears(fm, exclude_gate=True))
    assert with_gate == {"layers.0.self_attn.q_proj", "layers.0.self_attn.wo_gate"}
    assert no_gate == {"layers.0.self_attn.q_proj"}
