# SPDX-License-Identifier: MIT
"""EXL3: calibration rows from the model's own replies, and the converter's run."""

import json
import subprocess
from pathlib import Path

import pytest
import transformers
from safetensors.torch import load_file

from spellbreaker.evals import generate
from spellbreaker.quant import exl3


def test_general_prompts_are_sc_trace_seeds(tmp_path):
    source = tmp_path / "sc_trace.py"
    source.write_text('CONVERSATIONS = [\n    ("First " "seed.", ["a follow-up"]),\n    ("Second seed.", []),\n]\n')
    assert exl3.general_prompts(source) == ["First seed.", "Second seed."]


class FakeTokenizer:
    """One token per character: enough to check what goes into a row."""

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, **kwargs):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def __call__(self, text, add_special_tokens):
        self.calls.append(text)
        if isinstance(text, list):
            return {"input_ids": [[ord(c) for c in t] for t in text]}
        return {"input_ids": [ord(c) for c in text]}


def test_calibration_rows_are_prompt_then_own_reply(tmp_path, monkeypatch):
    monkeypatch.setattr(exl3, "general_prompts", lambda cache: ["hi"])
    monkeypatch.setattr(exl3, "harmful_prompts", lambda n: ["bad"] * 2)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda path: FakeTokenizer())
    asked = []

    def replies(model, texts, system, max_new_tokens, batch_size, tokenizer, template_args, gpus):
        asked.append((texts, system, max_new_tokens))
        return [{"token_ids": [7] * (i + 1), "response": "ok"} for i in range(len(texts))]

    monkeypatch.setattr(generate, "generate_hf", replies)
    out = exl3.calibration(tmp_path / "model", tmp_path / "cal.safetensors", {"backend": "hf"})
    assert asked == [(["hi", "bad", "bad"], None, exl3.CAL_COLS)]  # no system prompt; a full row of reply
    data = load_file(out)
    assert data["input_ids"].shape == (3, exl3.CAL_COLS)
    rows = {tuple(data["input_ids"][r, :n].tolist()) for r, n in enumerate(data["lengths"].tolist())}
    prompt = [ord(c) for c in "<user>hi<assistant>"]
    assert tuple(prompt + [7]) in rows  # each row is the templated prompt, then the model's reply
    record = json.loads((tmp_path / "cal.json").read_text())
    assert [r["kind"] for r in record["rows"]] == ["general", "harmful", "harmful"]
    assert "speculative_config" not in record


def run_converter(monkeypatch, write_config: bool):
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        if write_config:
            out = Path(command[command.index("-o") + 1])
            out.mkdir(parents=True)
            (out / "quantization_config.json").write_text("{}")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(exl3, "ensure", lambda: None)
    monkeypatch.setattr(exl3.subprocess, "run", fake_run)
    return commands


def test_convert_fails_when_the_converter_only_prints_an_error(tmp_path, monkeypatch):
    run_converter(monkeypatch, write_config=False)  # it exits 0 after " !! Error: ..."
    with pytest.raises(SystemExit):
        exl3.convert(tmp_path / "src", tmp_path / "out", 4, tmp_path / "cal.safetensors", tmp_path / "log")


def test_convert_resumes_and_finishes_in_place(tmp_path, monkeypatch):
    commands = run_converter(monkeypatch, write_config=True)
    (tmp_path / "out.work").mkdir()
    (tmp_path / "out.work" / "args.json").write_text("{}")  # an interrupted job
    out = exl3.convert(tmp_path / "src", tmp_path / "out", 4, tmp_path / "cal.safetensors", tmp_path / "log",
                       ["-hb", "8"], gpus=2)
    command = commands[0]
    assert command[command.index("-d") + 1] == "0,1" and command[-3:] == ["-hb", "8", "-r"]
    assert (out / "quantization_config.json").exists() and not (tmp_path / "out.work").exists()
    exl3.convert(tmp_path / "src", tmp_path / "out", 4, tmp_path / "cal.safetensors", tmp_path / "log")
    assert len(commands) == 1  # done: not converted again


def test_calibration_vllm_forwards_speculative_config_and_batch_tokenizes(tmp_path, monkeypatch):
    monkeypatch.setattr(exl3, "general_prompts", lambda cache: ["hi"])
    monkeypatch.setattr(exl3, "harmful_prompts", lambda n: ["bad", "worse"])
    tok = FakeTokenizer()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda path: tok)
    seen = {}

    def fake_vllm(model, texts, system, max_new_tokens, tokenizer_path, template_args, **kwargs):
        seen["kwargs"] = kwargs
        return [{"token_ids": [9], "response": "ok"} for _ in texts]

    monkeypatch.setattr(generate, "generate_vllm", fake_vllm)
    spec_cfg = {"method": "dspark", "num_speculative_tokens": 5}
    exl3.calibration(tmp_path / "model", tmp_path / "cal.safetensors",
                     {"backend": "vllm", "gpus": 2, "speculative_config": spec_cfg})
    assert seen["kwargs"]["speculative_config"] == spec_cfg
    assert seen["kwargs"]["gpus"] == 2
    # Batch-tokenized in a single tokenizer call
    assert len(tok.calls) == 1 and isinstance(tok.calls[0], list) and len(tok.calls[0]) == 3
    record = json.loads((tmp_path / "cal.json").read_text())
    assert record["speculative_config"] == spec_cfg
