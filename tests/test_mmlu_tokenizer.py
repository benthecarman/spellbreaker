# SPDX-License-Identifier: MIT
"""The tokenizer evals hand lm-eval: Inkling 2's answer marker decodes as text."""

import json

from tokenizers import Tokenizer, models, pre_tokenizers
from tokenizers.decoders import DecodeStream
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from spellbreaker.evals import mmlu
from spellbreaker.evals.mmlu import _lm_eval_tokenizer

SPECIALS = ["<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|end_message|>",
            "<|content_model_end_sampling|>"]


def _tokenizer(folder, specials):
    vocab = {w: i for i, w in enumerate(["[UNK]", "Need", "answer.", "B"])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                        additional_special_tokens=specials)
    tokenizer.save_pretrained(folder)
    end = tokenizer.convert_tokens_to_ids(specials[-1])  # the model's end token, which the tokenizer does not name
    (folder / "config.json").write_text(json.dumps({"model_type": "gpt2", "eos_token_id": end}))
    return tokenizer


def test_inkling_answer_marker_decodes_as_text(tmp_path):
    source = tmp_path / "model"
    original = _tokenizer(source, SPECIALS)
    path, marker = _lm_eval_tokenizer(str(source), tmp_path / "copy")
    assert marker == "<|content_text|>"
    copy = AutoTokenizer.from_pretrained(path)
    reply = "<|message_model|><|content_thinking|> Need answer. <|end_message|><|message_model|><|content_text|> B <|end_message|>"
    ids = original.encode(reply, add_special_tokens=False)
    assert copy.encode(reply, add_special_tokens=False) == ids  # prompts tokenize the same
    assert copy.decode(ids, skip_special_tokens=True).split(marker)[-1].strip() == "B"
    stream = DecodeStream(skip_special_tokens=True)  # vLLM's incremental detokenizer
    text = "".join(piece for piece in (stream.step(copy.backend_tokenizer, i) for i in ids) if piece)
    assert text.split(marker)[-1].strip() == "B"
    assert copy.eos_token == "<|content_model_end_sampling|>"


def test_other_tokenizers_are_used_as_they_are(tmp_path):
    source = tmp_path / "model"
    _tokenizer(source, ["<|im_end|>"])
    config = json.loads((source / "tokenizer_config.json").read_text())
    config["eos_token"] = "<|im_end|>"
    (source / "tokenizer_config.json").write_text(json.dumps(config))
    assert _lm_eval_tokenizer(str(source), tmp_path / "copy") == (str(source), None)


def test_inkling_runs_stop_at_the_end_of_the_answer(tmp_path, monkeypatch):
    source = tmp_path / "model"
    _tokenizer(source, SPECIALS)
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        out = tmp_path / "out" / "m"
        out.mkdir(parents=True, exist_ok=True)
        (out / "results_1.json").write_text(json.dumps(
            {"results": {"mmlu_generative": {"exact_match,get_response": 0.5, "sample_len": 2}}}))

    monkeypatch.setattr(mmlu.subprocess, "run", fake_run)
    result = mmlu.run_mmlu(str(source), tmp_path / "out", backend="vllm")
    command = commands[0]
    args = json.loads(command[command.index("--model_args") + 1])
    assert args["think_end_token"] == "<|content_text|>"
    gen_kwargs = json.loads(command[command.index("--gen_kwargs") + 1])
    assert gen_kwargs == {"until": ["</s>", "\n", "<|end_message|>"]}
    assert result["accuracy"] == 0.5


def test_mmlu_sharding_and_merge(tmp_path, monkeypatch):
    import pytest

    assert len(mmlu.ALL_SUBJECTS) == 57
    assert len(set(mmlu.ALL_SUBJECTS)) == 57
    s1 = mmlu.shard_subjects("1/3")
    s2 = mmlu.shard_subjects("2/3")
    s3 = mmlu.shard_subjects("3/3")
    assert len(s1) == 19 and len(s2) == 19 and len(s3) == 19
    assert set(s1) | set(s2) | set(s3) == set(mmlu.ALL_SUBJECTS)
    assert not (set(s1) & set(s2)) and not (set(s2) & set(s3))

    with pytest.raises(ValueError):
        mmlu.parse_shard("0/3")
    with pytest.raises(ValueError):
        mmlu.parse_shard("4/3")

    merged = mmlu.merge_mmlu_shards([
        {"accuracy": 0.8, "questions": 100, "subjects": {"anatomy": 0.8}, "no_answer": 1, "backend": "vllm"},
        {"accuracy": 0.6, "questions": 300, "subjects": {"astronomy": 0.6}, "no_answer": 2, "backend": "vllm"},
    ])
    assert merged["accuracy"] == pytest.approx(0.65)
    assert merged["questions"] == 400 and merged["no_answer"] == 3 and merged["shards_merged"] == 2
    with pytest.raises(ValueError, match="overlapping"):
        mmlu.merge_mmlu_shards([
            {"accuracy": 0.8, "questions": 10, "subjects": {"anatomy": 0.8}},
            {"accuracy": 0.7, "questions": 10, "subjects": {"anatomy": 0.7}},
        ])

    source = tmp_path / "model"
    _tokenizer(source, SPECIALS)
    seen = []

    def fake_run(command, **_kwargs):
        seen.append(command)
        tasks_s = command[command.index("--tasks") + 1].split(",")
        out = tmp_path / "out" / "m"
        out.mkdir(parents=True, exist_ok=True)
        (out / "results_1.json").write_text(json.dumps({
            "results": {t: {"exact_match,get_response": 0.75, "sample_len": 10} for t in tasks_s}
        }))

    monkeypatch.setattr(mmlu.subprocess, "run", fake_run)
    res = mmlu.run_mmlu(str(source), tmp_path / "out", backend="vllm", shard="2/3")
    assert res["shard"] == "2/3" and len(res["subjects"]) == 19 and res["accuracy"] == pytest.approx(0.75)


def test_mmlu_prefix_caching_speculative_tokenizer_copy_and_concurrency(tmp_path, monkeypatch):
    source = tmp_path / "model"
    _tokenizer(source, SPECIALS)
    # Inkling-shaped checkpoint metadata + nested tiktoken subdir that MUST be copied
    (source / "tiktoken").mkdir()
    (source / "tiktoken" / "tokenizer.model").write_bytes(b"tiktoken-vocab")
    (source / "processor_config.json").write_text(json.dumps({"processor_class": "InklingProcessor"}))
    # Weight shards, download logs, VCS/cache dirs that _lm_eval_tokenizer must NOT copy
    (source / "model.safetensors").write_bytes(b"weights")
    (source / "model.safetensors.index.json").write_text("{}")
    (source / "download.log").write_text("big log")
    (source / "weights.bin").write_bytes(b"bin")
    (source / "shard.pt").write_bytes(b"pt")
    (source / "extra.pth").write_bytes(b"pth")
    (source / "quant.gguf").write_bytes(b"gguf")
    (source / "tmp.partial").write_bytes(b"partial")
    (source / ".git").mkdir()
    (source / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (source / "__pycache__").mkdir()
    (source / "__pycache__" / "mod.pyc").write_bytes(b"pyc")

    copy_dir = tmp_path / "tok-copy"
    path, marker = _lm_eval_tokenizer(str(source), copy_dir)
    assert marker == "<|content_text|>"
    assert (copy_dir / "tokenizer_config.json").is_file()
    assert (copy_dir / "tokenizer.json").is_file()
    assert (copy_dir / "config.json").is_file()
    assert (copy_dir / "processor_config.json").is_file()
    assert (copy_dir / "tiktoken" / "tokenizer.model").read_bytes() == b"tiktoken-vocab"
    for skipped in (
        "model.safetensors",
        "model.safetensors.index.json",
        "download.log",
        "weights.bin",
        "shard.pt",
        "extra.pth",
        "quant.gguf",
        "tmp.partial",
        ".git",
        "__pycache__",
    ):
        assert not (copy_dir / skipped).exists(), f"{skipped} should not be copied"

    seen_cmds = []

    def fake_run(command, **_kwargs):
        seen_cmds.append(command)
        out = tmp_path / "out" / "m"
        out.mkdir(parents=True, exist_ok=True)
        (out / "results_1.json").write_text(json.dumps(
            {"results": {"mmlu_generative": {"exact_match,get_response": 0.6, "sample_len": 4}}}))

    monkeypatch.setattr(mmlu.subprocess, "run", fake_run)
    spec = {"method": "dspark", "num_speculative_tokens": 7}
    mmlu.run_mmlu(str(source), tmp_path / "out", backend="vllm", speculative_config=spec)
    vllm_args = json.loads(seen_cmds[0][seen_cmds[0].index("--model_args") + 1])
    assert vllm_args["enable_prefix_caching"] is True
    assert vllm_args["speculative_config"] == spec

    monkeypatch.setenv("SPELLBREAKER_MMLU_CONCURRENT", "48")
    mmlu.run_mmlu(str(source), tmp_path / "out", backend="llamacpp", base_url="http://127.0.0.1:8080/v1")
    llama_args = seen_cmds[1][seen_cmds[1].index("--model_args") + 1]
    assert "num_concurrent=48" in llama_args


ERGO_SPECIALS = ["<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>"]


def _ergo_folder(folder):
    tokenizer = _tokenizer(folder, ERGO_SPECIALS)
    config = json.loads((folder / "tokenizer_config.json").read_text())
    config["eos_token"] = "<ctrl100>"  # Ergo's tokenizer names its end token
    (folder / "tokenizer_config.json").write_text(json.dumps(config))
    (folder / "config.json").write_text(json.dumps(
        {"model_type": "ergo", "eos_token_id": tokenizer.convert_tokens_to_ids("<ctrl100>")}))
    return tokenizer


def test_ergo_always_reasons_so_mmlu_leaves_thinking_on(tmp_path, monkeypatch):
    """The model card: "Fixed reasoning effort: Amazon Ergo always reasons." MMLU must not
    close the reasoning block through the template (`enable_thinking=False`): it lets Ergo
    reason and scores what follows `<ctrl2>`, as it scores Inkling 2 after `<|content_text|>`."""
    source = tmp_path / "ergo"
    original = _ergo_folder(source)
    path, marker = _lm_eval_tokenizer(str(source), tmp_path / "copy")
    assert marker == "<ctrl2>" and path == str(tmp_path / "copy")
    copy = AutoTokenizer.from_pretrained(path)
    reply = "Need answer. <ctrl2> B <ctrl100>"
    ids = original.encode(reply, add_special_tokens=False)
    assert copy.encode(reply, add_special_tokens=False) == ids
    assert copy.decode(ids, skip_special_tokens=True).split(marker)[-1].strip() == "B"

    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        out = tmp_path / "out" / "m"
        out.mkdir(parents=True, exist_ok=True)
        (out / "results_1.json").write_text(json.dumps(
            {"results": {"mmlu_generative": {"exact_match,get_response": 0.5, "sample_len": 2}}}))

    monkeypatch.setattr(mmlu.subprocess, "run", fake_run)

    def run(model, tokenizer=None):
        mmlu.run_mmlu(str(model), tmp_path / "out", backend="vllm", tokenizer=tokenizer and str(tokenizer))
        command = commands[-1]
        gen = json.loads(command[command.index("--gen_kwargs") + 1]) if "--gen_kwargs" in command else None
        return json.loads(command[command.index("--model_args") + 1]), gen, command

    args, gen_kwargs, command = run(source)
    assert args["enable_thinking"] is True and args["think_end_token"] == "<ctrl2>"
    assert args["max_gen_toks"] == 1 << 24  # the reasoning is not capped
    assert args["enable_expert_parallel"] is True
    assert gen_kwargs == {"until": ["</s>", "\n"]}  # <ctrl100> is the tokenizer's own end token
    assert "spellbreaker.evals.lm_eval_uncapped" in command

    # The family comes from the tokenizer the answer marker and template were read from, also
    # when the model folder itself says nothing (a tokenizer lent from another folder).
    other = tmp_path / "weights-only"
    other.mkdir()
    (other / "config.json").write_text(json.dumps({"model_type": "gpt2"}))
    args, gen_kwargs, _ = run(other, tokenizer=source)
    assert args["enable_thinking"] is True and args["think_end_token"] == "<ctrl2>"
    assert "enable_expert_parallel" not in args

    # Inkling 2 thinks briefly even at effort "none": its MMLU still runs with thinking off.
    inkling = tmp_path / "inkling"
    _tokenizer(inkling, SPECIALS)
    args, gen_kwargs, _ = run(inkling)
    assert args["enable_thinking"] is False and args["think_end_token"] == "<|content_text|>"
    assert gen_kwargs == {"until": ["</s>", "\n", "<|end_message|>"]}

    # A model with no reasoning block: as before.
    plain = tmp_path / "plain"
    _tokenizer(plain, ["<|im_end|>"])
    config = json.loads((plain / "tokenizer_config.json").read_text())
    config["eos_token"] = "<|im_end|>"
    (plain / "tokenizer_config.json").write_text(json.dumps(config))
    args, gen_kwargs, command = run(plain)
    assert args["enable_thinking"] is False and "think_end_token" not in args and gen_kwargs is None
    assert "lm_eval" in command and "spellbreaker.evals.lm_eval_uncapped" not in command


def test_mmlu_finds_a_hub_repo_ids_family_without_the_network(tmp_path, monkeypatch):
    """A model named by its Hub repo id ("Amazon-FMR/Ergo") is the same model as its folder:
    Ergo always reasons, so MMLU must not score it with thinking off because no local path
    was given. Its snapshot in the local cache is read from disk; nothing is fetched."""
    import socket

    import huggingface_hub

    from spellbreaker.evals import generate, thinking

    hub = tmp_path / "hub"
    repo = hub / "models--Amazon-FMR--Ergo"
    snapshot = repo / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    _ergo_folder(snapshot)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("abc123")
    # A repo of which only the config was downloaded (as `Amazon-FMR/Ergo-bf16` on the dev host).
    config_only = hub / "models--Amazon-FMR--Ergo-bf16" / "snapshots" / "def456"
    config_only.mkdir(parents=True)
    (config_only / "config.json").write_text(json.dumps({"model_type": "ergo"}))
    (config_only.parent.parent / "refs").mkdir()
    (config_only.parent.parent / "refs" / "main").write_text("def456")
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(hub))

    def no_network(*_args, **_kwargs):
        raise AssertionError("a lookup went to the network")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)

    assert mmlu._local_checkpoint_dir("Amazon-FMR/Ergo") == str(snapshot)
    assert mmlu._local_checkpoint_dir(str(snapshot)) == str(snapshot)
    assert mmlu._local_checkpoint_dir("Amazon-FMR/Ergo-bf16") == str(config_only)
    for nothing in (None, "", "Amazon-FMR/Not-Cached", str(tmp_path / "model.gguf"), "served model name"):
        assert mmlu._local_checkpoint_dir(nothing) is None

    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        out = tmp_path / "out" / "m"
        out.mkdir(parents=True, exist_ok=True)
        (out / "results_1.json").write_text(json.dumps(
            {"results": {"mmlu_generative": {"exact_match,get_response": 0.5, "sample_len": 2}}}))

    monkeypatch.setattr(mmlu.subprocess, "run", fake_run)
    # The engine arguments and the template are read from the model itself (its config), which
    # for a repo id is transformers' business: stood in for here, as nothing may be fetched.
    monkeypatch.setattr(generate, "vllm_engine_args", lambda _model: {"enable_expert_parallel": True})
    monkeypatch.setattr(thinking, "chat_template_of", lambda _path: None)

    def run(model, tokenizer=None):
        mmlu.run_mmlu(model, tmp_path / "out", backend="vllm", tokenizer=tokenizer)
        command = commands[-1]
        return json.loads(command[command.index("--model_args") + 1]), command

    # The cached snapshot: its tokenizer is copied with the marker as plain text, as for a folder.
    args, command = run("Amazon-FMR/Ergo")
    assert args["pretrained"] == "Amazon-FMR/Ergo"
    assert args["enable_thinking"] is True and args["think_end_token"] == "<ctrl2>"
    assert args["tokenizer"] == str(tmp_path / "tokenizer-for-lm-eval")
    assert "spellbreaker.evals.lm_eval_uncapped" in command
    copied = AutoTokenizer.from_pretrained(args["tokenizer"])
    assert copied.decode(copied.encode("Need <ctrl2> B", add_special_tokens=False),
                         skip_special_tokens=True).split("<ctrl2>")[-1].strip() == "B"

    # The config alone: no tokenizer to copy, so lm-eval loads the repo's own, and the
    # family's marker (which lm-eval's vLLM backend keeps in the text) still marks the answer.
    args, command = run("Amazon-FMR/Ergo-bf16")
    assert args["enable_thinking"] is True and args["think_end_token"] == "<ctrl2>"
    assert args["tokenizer"] == "Amazon-FMR/Ergo-bf16" and "spellbreaker.evals.lm_eval_uncapped" in command

    # Nothing of the repo on this machine: its family is in the config the run loads anyway.
    loaded = []

    def fake_model_config(path):
        loaded.append(path)
        if path == "Amazon-FMR/Ergo-mxfp8":
            return type("Config", (), {"model_type": "ergo"})()
        if path == "Qwen/Qwen3-8B":
            return type("Config", (), {"model_type": "qwen3"})()
        raise OSError(f"{path} is not a model")

    monkeypatch.setattr(generate, "model_config", fake_model_config)
    args, command = run("Amazon-FMR/Ergo-mxfp8")
    assert args["enable_thinking"] is True and args["think_end_token"] == "<ctrl2>"
    assert args["tokenizer"] == "Amazon-FMR/Ergo-mxfp8" and loaded == ["Amazon-FMR/Ergo-mxfp8"]

    # Any other model by repo id, and a name that is no checkpoint at all: as before.
    for other in ("Qwen/Qwen3-8B", "served model name"):
        args, command = run(other)
        assert args["enable_thinking"] is False and "think_end_token" not in args
        assert args["tokenizer"] == other and "spellbreaker.evals.lm_eval_uncapped" not in command
    # A model on disk is never asked for its config a second time here.
    loaded.clear()
    run(str(snapshot))
    assert loaded == []

