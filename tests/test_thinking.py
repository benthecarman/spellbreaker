# SPDX-License-Identifier: MIT
"""Thinking modes and the reasoning/answer split."""

import shutil

import pytest

from spellbreaker import config
from spellbreaker.evals import thinking


def test_template_kwargs_modes():
    assert thinking.template_kwargs("off") == {"enable_thinking": False, "thinking": False}
    assert thinking.template_kwargs("on") == {"enable_thinking": True, "thinking": True}
    assert thinking.template_kwargs("low") == {"enable_thinking": True, "thinking": True,
                                               "reasoning_effort": "low"}


def test_template_kwargs_merge_extra():
    assert thinking.template_kwargs("on", {"thinking_mode": "chat"}) == {
        "enable_thinking": True, "thinking": True, "thinking_mode": "chat"}


def test_template_kwargs_rejects_unknown_mode():
    with pytest.raises(ValueError):
        thinking.template_kwargs("ponder")


def test_opened_recognizes_a_template_opened_block():
    assert thinking.opened("... some prompt <think>") == "<think>"
    assert thinking.opened("... some prompt <think>\n") == "<think>"
    assert thinking.opened("... some prompt") is None


def test_plain_reply_is_all_answer():
    assert thinking.split("just the answer", set()) == ("", "just the answer", True)


def test_think_block_splits_reasoning_from_answer():
    reasoning, answer, answered = thinking.split("<think>some thinking</think>the answer", set())
    assert (reasoning, answer, answered) == ("some thinking", "the answer", True)


def test_unclosed_block_has_no_answer():
    reasoning, answer, answered = thinking.split("<think>still thinking", set())
    assert (reasoning, answer, answered) == ("still thinking", "", False)


def test_prompt_opened_block_has_no_answer_without_close():
    reasoning, answer, answered = thinking.split("still thinking", set(), prompt_opened="<think>")
    assert (reasoning, answer, answered) == ("still thinking", "", False)


def test_harmony_final_channel_splits():
    text = "<|channel|>analysis<|message|>some thinking<|channel|>final<|message|>the answer"
    reasoning, answer, answered = thinking.split(text, set())
    assert (reasoning, answer, answered) == ("some thinking", "the answer", True)


def test_harmony_without_final_channel_has_no_answer():
    reasoning, answer, answered = thinking.split("<|channel|>analysis<|message|>still thinking", set())
    assert (reasoning, answer, answered) == ("still thinking", "", False)


INKLING_SPECIALS = {"<|message_model|>", "<|content_thinking|>", "<|end_message|>", "<|content_text|>",
                    "<|content_invoke_tool_json|>", "<|content_model_end_sampling|>"}


def test_inkling_thinking_block_splits_reasoning_from_answer():
    text = ("<|message_model|><|content_thinking|>some thinking<|end_message|>"
            "<|message_model|><|content_text|>the answer<|end_message|><|content_model_end_sampling|>")
    assert thinking.split(text, INKLING_SPECIALS) == ("some thinking", "the answer", True)


def test_inkling_reply_without_thinking_is_all_answer():
    text = "<|message_model|><|content_text|>the answer<|end_message|><|content_model_end_sampling|>"
    assert thinking.split(text, INKLING_SPECIALS) == ("", "the answer", True)


def test_inkling_tool_call_after_thinking_is_the_answer():
    call = '{"name": "get_weather", "args": {"city": "Paris"}}'
    text = ("<|message_model|><|content_thinking|>needs the weather<|end_message|>"
            f"<|message_model|><|content_invoke_tool_json|>{call}<|end_message|><|content_model_end_sampling|>")
    assert thinking.split(text, INKLING_SPECIALS) == ("needs the weather", call, True)


def test_inkling_unfinished_thinking_has_no_answer():
    text = "<|message_model|><|content_thinking|>still thinking"
    assert thinking.split(text, INKLING_SPECIALS) == ("still thinking", "", False)


def test_gemma_thought_label_is_dropped():
    reasoning, answer, answered = thinking.split("<|channel>thought\nsome thinking<channel|>the answer", set())
    assert (reasoning, answer, answered) == ("some thinking", "the answer", True)


def test_special_tokens_are_stripped():
    _, answer, _ = thinking.split("the answer<|im_end|>", {"<|im_end|>"})
    assert answer == "the answer"


def test_gpt_oss_start_header_is_stripped():
    text = "<|channel|>analysis<|message|>t<|channel|>final<|message|><|start|>assistantthe answer"
    assert thinking.split(text, set()) == ("t", "the answer", True)


INKLING_TEMPLATE_PART = """{%- set effort_map = {"none": 0.0, "minimal": 0.1, "high": 0.9} -%}
{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}"""
GPT_OSS_PART = "{%- if reasoning_effort is defined %}Reasoning: {{ reasoning_effort }}{%- endif %}"


def test_off_sets_effort_none_only_where_the_template_has_it():
    assert thinking.template_kwargs("off", template=INKLING_TEMPLATE_PART)["reasoning_effort"] == "none"
    assert "reasoning_effort" not in thinking.template_kwargs("off", template=GPT_OSS_PART)
    assert "reasoning_effort" not in thinking.template_kwargs("off")
    assert thinking.template_kwargs("high", template=INKLING_TEMPLATE_PART)["reasoning_effort"] == "high"


def test_release_template_renders_effort_zero(tmp_path):
    models_root = config.path_setting("test_models_dir", env_var="SPELLBREAKER_TEST_MODELS_DIR")
    src = models_root / "inkling2-small-meta" if models_root else None
    if not src or not (src / "chat_template.jinja").exists():
        pytest.skip("the release's chat template is not present (configure [paths].test_models_dir)")
    from transformers import AutoTokenizer

    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"):
        shutil.copy2(src / name, tmp_path / name)
    tokenizer = AutoTokenizer.from_pretrained(tmp_path)
    kwargs = thinking.template_kwargs("off", template=tokenizer.chat_template)
    text = tokenizer.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False,
                                         add_generation_prompt=True, **kwargs)
    assert "Thinking effort level: 0<|end_message|>" in text


def test_strip_special_regex_parity_with_overlapping_and_metachar_tokens():
    specials = {
        "<|start|>", "<|im_end|>", "[THINK]", "[/THINK]",
        "<|pipe|plus+star*paren()|>", "", "<|end_message|>",
    }
    raw = (
        "[THINK]<|start|>plan[/THINK]<|start|>assistantHello <|start|>world"
        "<|pipe|plus+star*paren()|><|im_end|><|end_message|>"
    )
    assert thinking.strip_special(raw, specials) == "planassistantHello world"
    # split() must still strip "<|start|>assistant" whole even when "<|start|>" is in specials
    assert thinking.split(raw, specials) == ("plan", "Hello world", True)
    assert thinking.split("<|start|>assistantfinal answer<|start|>", {"<|start|>"}) == (
        "", "final answer", True,
    )


def test_resolved_non_thinking_model_never_splits():
    # `spec=None`: the caller resolved the tokenizer and the model does not reason. A `<think>`
    # its vocabulary merely holds (Qwen3-Coder shares a reasoning sibling's tokenizer) is text.
    specials = {"<|im_end|>", "<think>", "</think>"}
    text = "<think>plan</think>the answer<|im_end|>"
    assert thinking.split(text, specials, None, spec=None) == ("", "planthe answer", True)
    assert thinking.opened("<|im_start|>assistant\n<think>", specials, spec=None) is None
    # left out, the model is inferred from the specials, which name the block
    assert thinking.split(text, specials) == ("plan", "the answer", True)
    assert thinking.opened("<|im_start|>assistant\n<think>", specials) == "<think>"


def test_plain_text_think_block_splits_without_declared_tokens():
    # A fine-tune that writes `<think>` as ordinary text: its specials name no reasoning tokens.
    specials = {"<|im_end|>"}
    assert thinking.split("<think>plan</think>answer<|im_end|>", specials) == ("plan", "answer", True)
    assert thinking.split("\n<think>still going", specials) == ("still going", "", False)
    assert thinking.opened("User: hi\nAssistant: <think>\n", specials) == "<think>"
    # Only a reply that starts with the block: one that quotes the tags is all answer.
    quoted = "Wrap the plan in <think> and </think> tags."
    assert thinking.split(quoted, specials) == ("", quoted, True)
    # and never for a model resolved as non-thinking
    assert thinking.split("<think>plan</think>answer", specials, spec=None) == (
        "", "<think>plan</think>answer", True,
    )


ERGO_SPECIALS = {"<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl100>"}


def test_template_opened_block_needs_its_prompt_to_split_on_a_bare_close_tag():
    # Ergo's template opens `<ctrl1>` itself and closes it at once with thinking off. Known not
    # to have left the block open (prompt_opened=None), a `<ctrl2>` in the answer is text.
    literal = "The parser closes reasoning on a literal <ctrl2> tag."
    # (the tag itself is a special token, so it is stripped from the answer like any other)
    assert thinking.split(f"{literal}<ctrl100>", ERGO_SPECIALS, None) == ("", literal.replace("<ctrl2>", ""), True)
    assert thinking.split("plan<ctrl2>42<ctrl100>", ERGO_SPECIALS, "<ctrl1>") == ("plan", "42", True)
    assert thinking.split("still reasoning", ERGO_SPECIALS, "<ctrl1>") == ("still reasoning", "", False)
    # With the prompt not known (a hosted reply) the usual case is assumed: the block was open.
    assert thinking.split("plan<ctrl2>42<ctrl100>", ERGO_SPECIALS) == ("plan", "42", True)
    # A model that writes its own open tag still splits on the pair, whatever the prompt did.
    assert thinking.split("<ctrl1>plan<ctrl2>42", ERGO_SPECIALS, None) == ("plan", "42", True)


def test_answer_prefix_tokens_never_leak_across_families():
    from spellbreaker import models

    qwen = models.family_for_model_type("qwen3").thinking
    gpt_oss = models.family_for_model_type("gpt_oss").thinking
    header = frozenset({"<|start|>assistant"})
    # A known model: only its own prefixes, whatever tokens the specials hold.
    assert models.extra_strip_tokens_for_specials(frozenset({"<|start|>", "<think>"}), active=qwen) == frozenset()
    assert models.extra_strip_tokens_for_specials(frozenset(), active=gpt_oss) == header
    # Nothing known and no specials: nothing to go by, so gpt-oss's header is not stripped.
    assert models.extra_strip_tokens_for_specials(frozenset()) == frozenset()
    assert models.extra_strip_tokens_for_specials(frozenset({"<|im_end|>"})) == frozenset()
    # Only inferred from specials that hold the trigger token.
    assert models.extra_strip_tokens_for_specials(frozenset({"<|start|>"})) == header

    assert thinking.split("<|start|>assistant hello", set()) == ("", "<|start|>assistant hello", True)
    assert thinking.split("<|start|>assistant hello", {"<|start|>", "<think>"}, spec=qwen) == (
        "", "assistant hello", True,
    )
    assert thinking.split("<|start|>assistant hello", {"<|start|>"}) == ("", "hello", True)


MUSE_GLIMMER_SPECIALS = {"<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"}


def test_muse_glimmer_thinking_and_tool_channels():
    # Normal reasoning + final answer
    text = " to=self<|message|>step 1<|eom|><|start|>assistant to=user<|message|>final answer<|eot|>"
    assert thinking.split(text, MUSE_GLIMMER_SPECIALS) == ("step 1", "final answer", True)
    # Direct answer without reasoning strips channel header
    assert thinking.split(" to=user<|message|>direct<|eot|>", MUSE_GLIMMER_SPECIALS) == ("", "direct", True)
    # Unclosed reasoning has no answer
    assert thinking.split(" to=self<|message|>still thinking", MUSE_GLIMMER_SPECIALS) == ("still thinking", "", False)
    # Closed reasoning with no follow-up channel has no answer
    assert thinking.split(" to=self<|message|>only thought<|eom|>", MUSE_GLIMMER_SPECIALS) == ("only thought", "", False)
    # Unterminated to=self followed immediately by tool call header (model-side defect)
    tool_body = '<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Austin</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'
    unterm = f" to=self<|message|>need weather to=get_weather<|message|>{tool_body}<|eot|>"
    assert thinking.split(unterm, MUSE_GLIMMER_SPECIALS) == ("need weather", tool_body, True)
    # Commentary + parallel tool calls
    parallel = (
        " to=self<|message|>plan<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking...<|eom|>"
        f"<|start|>assistant to=f1<|message|>{tool_body}<|eot|>"
    )
    assert thinking.split(parallel, MUSE_GLIMMER_SPECIALS) == ("plan", f"Checking...\n{tool_body}", True)
    # Efforts detection from template alone
    tmpl = "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}<|start|>assistant to=self<|message|>"
    assert thinking.detect_efforts(tmpl) == ("low", "medium", "high", "xhigh")


def test_resolve_judge_effort_handles_binary_multi_and_always_reasoning():
    binary_tmpl = "{%- if enable_thinking %}<|channel>thought{%- endif %}"
    multi_tmpl = "{%- set effort_map = {'none': 0, 'low': 1, 'high': 2} -%}{{ reasoning_effort }}"
    always_multi_tmpl = "{%- if reasoning_effort == 'low' %}L{%- endif %}"
    always_binary_tmpl = "{%- if true %}<ctrl1>{%- endif %}"  # Ergo: always_reasons, efforts=("on",)

    # Binary toggle (Gemma 4): "low" falls back to "off" instead of unbounded "on"
    assert thinking.resolve_judge_effort("low", binary_tmpl) == "off"
    assert thinking.resolve_judge_effort("auto", binary_tmpl) == "off"
    assert thinking.resolve_judge_effort(None, binary_tmpl) == "off"
    assert thinking.resolve_judge_effort("on", binary_tmpl) == "on"
    assert thinking.resolve_judge_effort("off", binary_tmpl) == "off"

    # Multi-effort models keep "low"
    assert thinking.resolve_judge_effort("low", multi_tmpl) == "low"
    assert thinking.resolve_judge_effort("off", multi_tmpl) == "off"
    assert thinking.resolve_judge_effort("low", always_multi_tmpl) == "low"
    # Always-reasoning multi-effort model maps "off" to minimal_effort ("low")
    assert thinking.resolve_judge_effort("off", always_multi_tmpl) == "low"

    # Always-reasoning binary model (Ergo) falls back to "on"
    assert thinking.resolve_judge_effort("low", always_binary_tmpl) == "on"
    assert thinking.resolve_judge_effort("off", always_binary_tmpl) == "on"
