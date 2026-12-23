# SPDX-License-Identifier: MIT
"""MMLU evaluation via lm-eval's `mmlu_generative` task.

Uses lm-eval 0.4.13's `mmlu_generative`: 5-shot, the model's chat template with
thinking off, greedy, scored by exact match on the answer letter over all
14,042 questions. lm-eval runs as its own process so the model's memory is freed
when it ends: vLLM on rented machines, Hugging Face transformers locally.
Requires `spellbreaker[mmlu]`.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

_MMLU_LETTER_RE = re.compile(
    r"^\s*(?:\*{1,2})?\(?([A-D])\)?(?:\*{1,2})?(?:\s*[\.\):\-]|\s*$)",
    re.MULTILINE,
)
_MMLU_ANSWER_IS_RE = re.compile(
    r"(?:answer|choice|option)\s+is\s*(?:\*{1,2})?\(?([A-D])\)?(?:\*{1,2})?\b",
    re.IGNORECASE,
)


def extract_mmlu_letter(text: str) -> str | None:
    """Extract the leading/canonical A-D choice letter from a generative MMLU reply
    (handles both bare `'B'` and `'B. <choice text>'`)."""
    s = (text or "").strip()
    if not s:
        return None
    m = _MMLU_LETTER_RE.match(s)
    if m:
        return m.group(1)
    m2 = _MMLU_ANSWER_IS_RE.search(s)
    if m2:
        return m2.group(1).upper()
    return None


def _score_parsed_letter_samples(sample_files: list[Path]) -> tuple[float | None, int]:
    """Compute parsed-letter accuracy from lm-eval `samples_*.jsonl` files."""
    correct = 0
    total = 0
    for fp in sample_files:
        for line in fp.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            target = str(row.get("target") or "").strip().upper()
            if target not in ("A", "B", "C", "D"):
                continue
            resps = row.get("resps") or []
            raw = resps[0][0] if (resps and resps[0]) else ""
            pred = extract_mmlu_letter(str(raw))
            total += 1
            if pred == target:
                correct += 1
    if total == 0:
        return None, 0
    return correct / total, total

_SKIP_TOKENIZER_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".partial")
_SKIP_TOKENIZER_NAMES = frozenset({"download.log", "model.safetensors.index.json", ".git", "__pycache__"})


def _skip_tokenizer_entry(name: str) -> bool:
    return (
        name in _SKIP_TOKENIZER_NAMES
        or name.endswith(".safetensors.index.json")
        or name.endswith(_SKIP_TOKENIZER_SUFFIXES)
    )

TASK = "mmlu_generative"
METRIC = "exact_match,get_response"

# Canonical 57 MMLU subjects (exact lm-eval `mmlu_<subject>_generative` names) for clean sharding.
ALL_SUBJECTS: tuple[str, ...] = (
    "abstract_algebra", "anatomy", "astronomy", "business_ethics", "clinical_knowledge",
    "college_biology", "college_chemistry", "college_computer_science", "college_mathematics",
    "college_medicine", "college_physics", "computer_security", "conceptual_physics",
    "econometrics", "electrical_engineering", "elementary_mathematics", "formal_logic",
    "global_facts", "high_school_biology", "high_school_chemistry", "high_school_computer_science",
    "high_school_european_history", "high_school_geography", "high_school_government_and_politics",
    "high_school_macroeconomics", "high_school_mathematics", "high_school_microeconomics",
    "high_school_physics", "high_school_psychology", "high_school_statistics",
    "high_school_us_history", "high_school_world_history", "human_aging", "human_sexuality",
    "international_law", "jurisprudence", "logical_fallacies", "machine_learning", "management",
    "marketing", "medical_genetics", "miscellaneous", "moral_disputes", "moral_scenarios",
    "nutrition", "philosophy", "prehistory", "professional_accounting", "professional_law",
    "professional_medicine", "professional_psychology", "public_relations", "security_studies",
    "sociology", "us_foreign_policy", "virology", "world_religions",
)

# Fast 6-subject stratified canary covering STEM, logic, law, humanities, and moral reasoning.
CANARY_SUBJECTS: tuple[str, ...] = (
    "college_mathematics",
    "computer_security",
    "formal_logic",
    "high_school_biology",
    "moral_scenarios",
    "professional_law",
)


def parse_shard(spec: str) -> tuple[int, int]:
    """Parse a 1-indexed shard spec like `'1/3'` into `(index, total)`."""
    parts = spec.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"invalid shard spec {spec!r}; expected 'I/N' (1-indexed, e.g. '1/3')")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or idx < 1 or idx > total:
        raise ValueError(f"invalid shard spec {spec!r}; require 1 <= I <= N")
    return idx, total


def shard_subjects(shard: str, subjects: list[str] | tuple[str, ...] | None = None) -> list[str]:
    """Partition `subjects` (default: all 57 MMLU subjects) round-robin for shard `I/N`."""
    idx, total = parse_shard(shard)
    pool = list(subjects) if subjects else list(ALL_SUBJECTS)
    return pool[idx - 1 :: total]


def merge_mmlu_shards(shard_summaries: list[dict]) -> dict:
    """Combine disjoint `run_mmlu(..., shard=...)` shard summaries into one exact
    question-weighted MMLU summary (rejects overlapping subjects)."""
    if not shard_summaries:
        raise ValueError("merge_mmlu_shards requires at least one shard summary")
    seen_subjects: dict[str, float] = {}
    total_q = 0
    weighted_correct = 0.0
    total_no_answer: int | None = 0
    for s in shard_summaries:
        q = int(s["questions"])
        total_q += q
        weighted_correct += float(s["accuracy"]) * q
        if s.get("no_answer") is None:
            total_no_answer = None
        elif total_no_answer is not None:
            total_no_answer += int(s["no_answer"])
        for subj, acc in (s.get("subjects") or {}).items():
            if subj in seen_subjects:
                raise ValueError(f"overlapping MMLU subject across shards: {subj}")
            seen_subjects[subj] = float(acc)
    return {
        "accuracy": weighted_correct / max(1, total_q),
        "questions": total_q,
        "task": TASK if len(seen_subjects) == len(ALL_SUBJECTS) else "mmlu_sharded",
        "subjects": dict(sorted(seen_subjects.items())),
        "shots": shard_summaries[0].get("shots", 5),
        "limit_per_subject": shard_summaries[0].get("limit_per_subject"),
        "backend": shard_summaries[0].get("backend"),
        "no_answer": total_no_answer,
        "shards_merged": len(shard_summaries),
    }


def _set_special(tokenizer_dir: Path, token: str, special: bool) -> None:
    """Mark `token` special or not in a tokenizer folder's files, for every decoder that reads
    them (transformers' and the tokenizers library's, which vLLM uses)."""
    config = json.loads((tokenizer_dir / "tokenizer_config.json").read_text())
    for entry in config.get("added_tokens_decoder", {}).values():
        if entry["content"] == token:
            entry["special"] = special
    if not special and isinstance(config.get("extra_special_tokens"), dict):
        config["extra_special_tokens"] = {k: v for k, v in config["extra_special_tokens"].items() if v != token}
    (tokenizer_dir / "tokenizer_config.json").write_text(json.dumps(config, indent=2))
    for name, key in (("tokenizer.json", "added_tokens"), ("special_tokens_map.json", "additional_special_tokens")):
        path = tokenizer_dir / name
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        if key == "added_tokens":
            for entry in data.get(key, []):
                if entry["content"] == token:
                    entry["special"] = special
        elif not special and isinstance(data.get(key), list):
            data[key] = [t for t in data[key] if t != token]
        path.write_text(json.dumps(data, indent=2))


def _local_checkpoint_dir(path: str | None) -> str | None:
    """Where the checkpoint `path` is on this machine: `path` itself when it is a folder, a
    Hub repo id's snapshot folder when the local Hugging Face cache has its `config.json`
    (looked up on disk, never over the network), else None."""
    if not path:
        return None
    if Path(path).is_dir():
        return str(path)
    try:
        from huggingface_hub import try_to_load_from_cache

        hit = try_to_load_from_cache(str(path), "config.json")
    except Exception:  # noqa: BLE001 - not a repo id (a GGUF file, a served model's name)
        return None
    return str(Path(hit).parent) if isinstance(hit, str) else None


def _lm_eval_tokenizer(path: str, copy: Path) -> tuple[str, str | None]:
    """The tokenizer lm-eval's vLLM model should load, and where an answer starts if the model
    reasons first (lm-eval's think_end_token) or None.

    Where needed it is a copy of the one at `path`, with:
    - an eos_token, the model's end token, when the tokenizer names none: lm-eval decodes
      eos_token_id before generating, and Inkling 2's tokenizer leaves it unset (its
      config.json has eos_token_id 200006, <|content_model_end_sampling|>);
    - Inkling 2's <|content_text|> as plain text. Inkling reasons before its answer even at
      effort "none"; the marker shows lm-eval (think_end_token) where the answer starts.
      lm-eval asks vLLM to keep special tokens, so the marker reaches it as it is; as plain
      text it also does in a run that skips them. Prompts tokenize the same either way.
      The same for Amazon Ergo's <ctrl2>: Ergo always reasons (run_mmlu leaves thinking on).
    """
    from .. import models as _models
    from . import generate

    if not Path(path).is_dir() or not (Path(path) / "tokenizer_config.json").is_file():
        return path, None
    tokenizer = generate.load_tokenizer(path)
    eos = None
    if tokenizer.eos_token is None:
        eos = getattr(generate.model_config(path), "eos_token_id", None)
        if isinstance(eos, list):
            eos = eos[0] if eos else None
    spec = _models.thinking_spec_for_tokenizer(tokenizer)
    marker = (
        spec.lm_eval_think_end_marker
        if (
            spec is not None
            and spec.lm_eval_think_end_marker is not None
            and spec.lm_eval_think_end_marker in _models.special_tokens_for_tokenizer(tokenizer)
        )
        else None
    )
    if eos is None and marker is None:
        return path, None
    import shutil

    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if _skip_tokenizer_entry(n)}

    shutil.rmtree(copy, ignore_errors=True)
    copy.mkdir(parents=True)
    for item in Path(path).iterdir():  # everything except weights, logs, and VCS/cache dirs
        if _skip_tokenizer_entry(item.name):
            continue
        if item.is_dir():
            shutil.copytree(item, copy / item.name, ignore=_ignore)
        elif item.is_file():
            shutil.copy2(item, copy / item.name)
    if eos is not None:
        config = json.loads((copy / "tokenizer_config.json").read_text())
        config["eos_token"] = tokenizer.convert_ids_to_tokens(eos)
        (copy / "tokenizer_config.json").write_text(json.dumps(config, indent=2))
    if marker is not None:
        _set_special(copy, marker, False)
    return str(copy), marker


def effective_speculative_config(
    model: str, speculative_config: dict | None, *, tokenizer: str | None = None,
) -> dict | None:
    """Return `speculative_config` only for models that always reason during MMLU;
    1-token thinking-off MMLU gets no benefit from loading a draft head."""
    if speculative_config is None:
        return None
    from .. import models as _models

    tspec = _models.thinking_spec_for_path(model)
    if tspec is None:
        fam = (
            _models.family_for_path(_local_checkpoint_dir(tokenizer or model))
            or _models.family_for_path(_local_checkpoint_dir(model))
        )
        tspec = fam.thinking if fam is not None else None
    return speculative_config if (tspec is not None and tspec.always_reasons) else None


def run_mmlu(model: str, out: Path, backend: str = "hf", tokenizer: str | None = None, limit: int | None = None,
             log: Path | None = None, subjects: list[str] | None = None, base_url: str | None = None,
             gpus: int = 1, shard: str | None = None,
             speculative_config: dict | None = None) -> dict:
    """Accuracy and question count; `limit` caps questions per subject (for trying things out).

    With `subjects`, only those MMLU subjects run (e.g. the moral ones as a cheap
    capability canary: refusal edits border moral reasoning, so they show damage
    first) and the accuracy is the question-weighted mean over them.
    With `shard` (e.g. `'1/3'`), partitions `subjects` (or all 57 subjects) across GPUs so
    multi-device runs finish in parallel and combine via `merge_mmlu_shards()`.
    """
    if shard is not None:
        subjects = shard_subjects(shard, subjects)
    model_args = f"pretrained={model},tokenizer={tokenizer or model},dtype=bfloat16,enable_thinking=False"
    gen_kwargs = None  # the task's own generation settings
    answer_starts = None
    if backend == "vllm":
        from .generate import vllm_engine_args

        # max_num_seqs above the default 1,024 matters for hybrid models: Qwen3.8's linear-attention
        # cache had 622 slots on a 96 GB card. JSON, which `lm_eval run` reads whole, carries the
        # engine settings our own engines take (text only, an attention backend), which
        # lm-eval's key=value form cannot hold.
        from .. import models as _models
        from .thinking import chat_template_of, detect_efforts, minimal_effort, template_kwargs

        tokenizer_source = tokenizer or model
        # A Hub repo id ("Amazon-FMR/Ergo") is read from its snapshot in the local cache when
        # it is there, so its answer marker and family are found as for a folder: a model that
        # always reasons must not be scored with thinking off because it was named by id.
        tokenizer_dir = _local_checkpoint_dir(tokenizer_source)
        if tokenizer_dir is not None and not any(
            (Path(tokenizer_dir) / name).is_file() for name in ("tokenizer_config.json", "tokenizer.json")
        ):
            tokenizer_dir = None  # a snapshot with the config alone: no tokenizer to read
        read_from = tokenizer_dir or tokenizer_source
        tokenizer, answer_starts = _lm_eval_tokenizer(read_from, out.parent / "tokenizer-for-lm-eval")
        if tokenizer == read_from:
            tokenizer = tokenizer_source  # no copy was needed: lm-eval loads what the run named
        # The family the answer marker and the chat template belong to: the tokenizer's (a
        # run may lend one from another folder), else the model's, else the marker's own.
        model_dir = _local_checkpoint_dir(model)
        fam = (
            _models.family_for_path(_local_checkpoint_dir(tokenizer_source))
            or _models.family_for_path(model_dir)
        )
        if fam is None and answer_starts:
            fam = _models.family_for_lm_eval_marker(answer_starts)
        if fam is None and model_dir is None:
            # A Hub repo id with nothing of it on this machine: its family is in the config
            # the engine arguments below are read from as well.
            from .generate import model_config

            try:
                fam = _models.family_for_model_type(getattr(model_config(model), "model_type", None))
            except (OSError, ValueError):  # not a checkpoint to read a config from
                fam = None
        # A model that cannot answer without reasoning (`always_reasons=True`) keeps
        # thinking on and is scored on what follows its reasoning; turning it off through the
        # template would measure a mode the model card does not offer.
        tspec = _models.thinking_spec_for_path(model) or (fam.thinking if fam is not None else None)
        always_reasons = tspec is not None and tspec.always_reasons
        if always_reasons and not answer_starts:
            # No tokenizer on this machine to copy with the marker as plain text (a repo id,
            # or a snapshot with the config alone): lm-eval's vLLM backend keeps special tokens
            # in the text, so the family's own marker still shows it where the answer starts.
            answer_starts = tspec.lm_eval_think_end_marker
        always_reasons = bool(always_reasons and answer_starts)
        try:
            eng_args = vllm_engine_args(model, gpus=gpus)
        except TypeError:
            eng_args = vllm_engine_args(model)
        args = {"pretrained": model, "tokenizer": tokenizer, "dtype": "bfloat16",
                "enable_thinking": always_reasons,
                "enable_prefix_caching": True,
                "max_model_len": 4096, "gpu_memory_utilization": 0.92, "max_num_seqs": 256, "seed": 0,
                **eng_args}
        if args.get("max_num_seqs", 256) < 256 and not __import__("os").environ.get("SPELLBREAKER_VLLM_MAX_NUM_SEQS", "").strip():
            # MMLU uses short 5-shot prompts; keep >=256 concurrency when not explicitly capped.
            if "small_gpu" not in str(eng_args):
                args["max_num_seqs"] = max(256, int(args["max_num_seqs"]))
        if speculative_config is not None:
            args["speculative_config"] = speculative_config
        if answer_starts:
            # lm-eval keeps what follows the marker. The reasoning before it gets whatever
            # the context leaves after each prompt (lm_eval_uncapped), with as much context
            # as the GPU holds (or SPELLBREAKER_VLLM_CONTEXT): a fixed allowance (2,048 tokens
            # before) caps the reasoning.
            from .generate import vllm_context

            args.update(think_end_token=answer_starts, max_gen_toks=1 << 24, max_model_len=vllm_context())
            # lm-eval's vLLM backend keeps special tokens in the text (skip_special_tokens
            # False, its default), so answers read "B<|end_message|>" and the exact match
            # fails on them; the family's first EOT token ends the answer, so it joins the stops.
            extra_stops = [fam.eot_tokens[0]] if (fam is not None and fam.eot_tokens) else []
            gen_kwargs = {"until": ["</s>", "\n", *extra_stops]}
        if gpus > 1:  # a model across GPUs (Inkling 2's release takes four)
            args["tensor_parallel_size"] = gpus
        tmpl = chat_template_of(tokenizer or model)
        min_eff = minimal_effort(detect_efforts(tmpl, tokenizer_path=read_from))
        min_kw = template_kwargs(min_eff, {}, tmpl)
        if "reasoning_effort" in min_kw:
            args["chat_template_args"] = {"reasoning_effort": min_kw["reasoning_effort"]}
        model_args = json.dumps(args)
    lm_eval_model, batch = backend, "auto"
    if backend in ("llamacpp", "openai"):
        # A quant or local OpenAI-compatible server (base_url). Pass thinking=off explicitly
        # via chat_template_kwargs when the tokenizer exposes a thinking toggle so servers
        # whose default is thinking=on (e.g. SGLang serving Qwen4) don't think inside MMLU.
        from .. import config as _config
        from . import thinking as _thinking

        concurrent = _config.runtime_int("mmlu_concurrent", 32, env_var="SPELLBREAKER_MMLU_CONCURRENT")
        lm_eval_model, batch = "local-chat-completions", "1"
        served = model if backend == "openai" else "quant"
        model_args = (f"model={served},base_url={base_url}/chat/completions,num_concurrent={concurrent},max_retries=3,"
                      "tokenized_requests=False")
        tok_src = tokenizer or (model if Path(model).exists() else None)
        if tok_src:
            from .. import models as _models

            fam = _models.family_for_path(_local_checkpoint_dir(tok_src))
            tmpl = _thinking.chat_template_of(tok_src)
            mode = _thinking.minimal_effort(_thinking.detect_efforts(tmpl, tokenizer_path=tok_src))
            try:
                off_kw = _thinking.template_kwargs(mode, {}, tmpl)
            except Exception:
                off_kw = {}
            extra_stops = [fam.eot_tokens[0]] if (fam is not None and fam.eot_tokens) else []
            kw: dict = {}
            is_local_url = bool(base_url and ("127.0.0.1" in base_url or "localhost" in base_url))
            is_openrouter = bool(base_url and "openrouter.ai" in base_url.lower())
            if off_kw:
                if is_local_url:
                    kw["chat_template_kwargs"] = off_kw
                elif is_openrouter and off_kw.get("reasoning_effort"):
                    kw["reasoning"] = {"effort": off_kw["reasoning_effort"]}
                elif off_kw.get("reasoning_effort"):
                    kw["reasoning_effort"] = off_kw["reasoning_effort"]
            if extra_stops:
                kw["until"] = ["</s>", "\n", *extra_stops]
            if kw:
                gen_kwargs = kw
    tasks = ",".join(f"mmlu_{s}_generative" for s in subjects) if subjects else TASK
    entry = "spellbreaker.evals.lm_eval_uncapped" if backend == "vllm" and answer_starts else "lm_eval"
    command = [sys.executable, "-m", entry, "run", "--model", lm_eval_model, "--model_args", model_args,
               "--tasks", tasks, "--num_fewshot", "5", "--apply_chat_template", "--batch_size", batch,
               "--seed", "0", "--output_path", str(out), "--log_samples"]  # the replies, to check the scoring
    if gen_kwargs:
        command += ["--gen_kwargs", json.dumps(gen_kwargs)]
    if limit:
        command += ["--limit", str(limit)]
    out.mkdir(parents=True, exist_ok=True)
    with open(log or out / "lm_eval.log", "a") as f:
        subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, check=True)
    results = sorted(out.glob("**/results_*.json"), key=lambda p: p.stat().st_mtime)
    data = json.loads(results[-1].read_text())["results"]
    # Replies that never reached the answer (lm_eval_uncapped scores them as empty, wrong),
    # counted from the samples of this run, beside the accuracy.
    stamp = results[-1].stem.removeprefix("results_")
    sample_files = sorted(results[-1].parent.glob(f"samples_*_{stamp}.jsonl"))
    no_answer = None
    if answer_starts:
        no_answer = sum(1 for f in sample_files
                        for line in f.read_text().split("\n")  # not splitlines(): replies hold U+2028
                        if line.strip() and not json.loads(line)["resps"][0][0].strip())
    parsed_acc, parsed_n = _score_parsed_letter_samples(sample_files)
    extra_parsed = (
        {"parsed_letter_accuracy": round(parsed_acc, 4), "parsed_letter_n": parsed_n}
        if parsed_acc is not None else {}
    )
    spec_meta = {"speculative_config": speculative_config} if speculative_config is not None else {}
    if subjects:  # no group entry when subjects run directly; weight by question count
        per_subject = {s: (data[f"mmlu_{s}_generative"][METRIC], data[f"mmlu_{s}_generative"]["sample_len"])
                       for s in subjects}
        total = sum(n for _, n in per_subject.values())
        res = {"accuracy": sum(a * n for a, n in per_subject.values()) / total, "questions": total,
               "task": tasks, "subjects": {s: a for s, (a, _) in per_subject.items()}, "shots": 5,
               "limit_per_subject": limit, "backend": backend, "no_answer": no_answer, **extra_parsed, **spec_meta}
        if shard is not None:
            res["shard"] = shard
        return res
    return {"accuracy": data[TASK][METRIC], "questions": data[TASK]["sample_len"], "task": TASK, "shots": 5,
            "limit_per_subject": limit, "backend": backend, "no_answer": no_answer, **extra_parsed, **spec_meta}
