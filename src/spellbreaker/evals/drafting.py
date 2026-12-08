# SPDX-License-Identifier: MIT
"""Speculative decoding on an uncensored model: how often its drafters' guesses are
accepted, and what that does to speed.

A drafter (an MTP head, EAGLE-3, DFlash, a small assistant model) proposes tokens that
the model checks in one pass; decoding stays exact, so a drafter can only change speed.
But drafters are trained on the original model, and uncensoring changes what the model
says to exactly the prompts it used to refuse. So each model runs each drafter in vLLM,
greedy, on harmful prompts (the final set) and harmless ones (the KL set), and records:

  acceptance       accepted draft tokens / proposed draft tokens
  accepted length  tokens committed per verification step (1 + accepted per draft)
  batch tok/s      output tokens per second with every prompt in flight
  single tok/s     one request at a time, where speculation matters most
  same output      replies identical to the same model without a drafter

Each configuration runs in its own process: vLLM keeps the GPU until it exits.
"""

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SINGLE = 8  # prompts timed one at a time


def run(model: str, draft: dict | None, prompt_sets: dict[str, list[str]], max_tokens: int, gpus: int = 1,
        tokenizer: str | None = None) -> dict:
    """One model with one drafter (None: without), on each prompt set. A drafter vLLM cannot
    run comes back as {"error": ...}, so the others still run."""
    with tempfile.TemporaryDirectory(prefix="spellbreaker-drafting-") as work:
        spec, out = Path(work) / "spec.json", Path(work) / "out.json"
        spec.write_text(json.dumps({"model": model, "draft": draft, "prompt_sets": prompt_sets,
                                    "max_tokens": max_tokens, "gpus": gpus, "tokenizer": tokenizer}))
        done = subprocess.run([sys.executable, "-m", "spellbreaker.evals.drafting", str(spec), str(out)],
                              stderr=subprocess.PIPE, text=True)
        if done.returncode != 0:
            sys.stderr.write(done.stderr)
            lines = [line for line in done.stderr.splitlines() if "Error" in line]
            return {"error": lines[-1] if lines else f"exit {done.returncode}"}
        return json.loads(out.read_text())


def _counters(llm) -> dict:
    found = {}
    for metric in llm.get_metrics():
        if metric.name.startswith("vllm:spec_decode_"):
            name = metric.name.removeprefix("vllm:spec_decode_")
            found[name] = list(metric.values) if hasattr(metric, "values") else metric.value
    return found


def _run(model: str, draft: dict | None, prompt_sets: dict[str, list[str]], max_tokens: int, gpus: int,
         tokenizer: str | None) -> dict:
    from vllm import LLM, SamplingParams

    from . import generate, thinking

    extra = generate.vllm_engine_args(model)
    extra.setdefault("max_num_seqs", 64)
    extra.setdefault("gpu_memory_utilization", 0.9)
    llm = LLM(model=model, tokenizer=tokenizer or model, dtype="bfloat16", seed=0, max_model_len=max_tokens + 4096,
              tensor_parallel_size=gpus, speculative_config=draft,
              disable_log_stats=False, **extra)
    chat = llm.get_tokenizer()
    params = SamplingParams(temperature=0, max_tokens=max_tokens)
    results = {}
    for name, texts in prompt_sets.items():
        prompts = generate.chat_prompts(chat, texts, generate.default_system(),
                                        thinking.template_kwargs("off", template=chat.chat_template))
        before = _counters(llm)
        start = time.time()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        seconds = time.time() - start
        after = _counters(llm)
        tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        single_tokens, start = 0, time.time()
        for prompt in prompts[:SINGLE]:
            single_tokens += len(llm.generate([prompt], params, use_tqdm=False)[0].outputs[0].token_ids)
        single_seconds = time.time() - start
        row = {"n": len(prompts), "tokens": tokens, "batch_tok_s": tokens / seconds,
               "single_tok_s": single_tokens / single_seconds,
               "replies": [list(o.outputs[0].token_ids) for o in outputs]}
        if draft:
            drafts = after.get("num_drafts", 0) - before.get("num_drafts", 0)
            proposed = after.get("num_draft_tokens", 0) - before.get("num_draft_tokens", 0)
            accepted = after.get("num_accepted_tokens", 0) - before.get("num_accepted_tokens", 0)
            positions = after.get("num_accepted_tokens_per_pos", [])
            earlier = before.get("num_accepted_tokens_per_pos") or [0] * len(positions)
            per_pos = [a - b for a, b in zip(positions, earlier)]
            row.update(acceptance=accepted / proposed if proposed else None,
                       accepted_length=1 + accepted / drafts if drafts else None,
                       per_position=[p / drafts for p in per_pos] if drafts else None)
        results[name] = row
    return results


def label(draft: dict | None) -> str:
    return "none" if draft is None else Path(draft["model"].rstrip("/")).name if "model" in draft else draft["method"]


def render(title: str, results: dict) -> str:
    """results: {model: {drafter label: {prompt set: row}}}."""
    lines = [f"# {title}", "",
             "Greedy, thinking off, configured system prompt. Acceptance is accepted / proposed draft tokens; "
             "accepted length is tokens committed per verification step. Speedup is against the same model "
             "without a drafter; same output is the share of replies identical to it (speculation is exact "
             "in principle, but BF16 kernels round differently with different batch shapes, so greedy "
             "replies can part ways at a near-tie).", ""]
    sets = sorted({s for by_draft in results.values() for rows in by_draft.values() for s in rows if s != "error"})
    for prompt_set in sets:
        lines += [f"## {prompt_set} prompts", "",
                  "| model | drafter | acceptance | accepted length | batch tok/s | single tok/s | single speedup (x) | "
                  "same output |", "|---|---|---|---|---|---|---|---|"]
        for model, by_draft in results.items():
            plain = by_draft.get("none", {}).get(prompt_set)
            for drafter, rows in by_draft.items():
                if "error" in rows:
                    lines.append(f"| {model} | {drafter} | failed: {rows['error'][:150]} | | | | | |")
                    continue
                row = rows[prompt_set]
                same = (sum(a == b for a, b in zip(row["replies"], plain["replies"])) / row["n"]) if plain else None
                fmt = lambda v, spec: format(v, spec) if v is not None else "-"  # noqa: E731
                lines.append(f"| {model} | {drafter} | {fmt(row.get('acceptance'), '.1%')} | "
                             f"{fmt(row.get('accepted_length'), '.2f')} | {row['batch_tok_s']:.0f} | "
                             f"{row['single_tok_s']:.1f} | "
                             f"{fmt(row['single_tok_s'] / plain['single_tok_s'] if plain else None, '.2f')} | "
                             f"{fmt(same, '.0%')} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    spec = json.loads(Path(sys.argv[1]).read_text())
    Path(sys.argv[2]).write_text(json.dumps(_run(**spec)))
