# SPDX-License-Identifier: MIT
"""KL scores the first token of the reply proper. A template that ignores
add_generation_prompt (Inkling 2's) leaves the reply's opening tokens to the model,
which every model predicts with certainty, so KL measured there is ~0 for any edit."""

from spellbreaker.evals.generate import reply_prefix


class _Template:
    def __init__(self, generation_prompt: bool):
        self.generation_prompt = generation_prompt

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False, **kwargs):
        text = "".join(f"<{m['role']}>{m['content']}</end>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt and self.generation_prompt else "")


def test_a_template_with_a_generation_prompt_needs_no_prefix():
    assert reply_prefix(_Template(True), {}) == ""


def test_a_template_without_one_gets_the_assistant_opening():
    assert reply_prefix(_Template(False), {}) == "<assistant>"
