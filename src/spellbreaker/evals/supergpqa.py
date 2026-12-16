# SPDX-License-Identifier: MIT
"""SuperGPQA graduate-level 10-choice MCQ benchmark (`m-a-p/SuperGPQA`).

Zero-shot 10-choice (A–J) evaluation stratified across 13 graduate disciplines
and difficulty tiers, with deterministic per-question option shuffling and no
output token cap. Replies that run out of context without answering or hit doom
loops count as failures, never dropped from the denominator.
"""

from __future__ import annotations

import collections
import json
import random
import re
from pathlib import Path
from statistics import median

from . import generate, report, thinking

DATASET_REPO = "m-a-p/SuperGPQA"
DATASET_FILE = "SuperGPQA-all.jsonl"
DEFAULT_LIMIT = 300
LETTERS = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J")

PROMPT_TEMPLATE = (
    "Answer the following multiple choice question. The last line of your "
    "response should be of the following format: 'Answer: $LETTER' (without "
    "quotes) where LETTER is one of {letter_range}. Think step by step before answering.\n\n"
    "{question}\n\n"
    "{options_block}"
)

_ANSWER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)\bAnswer\s*:\s*(?:\*{1,2}|_{1,2})?\s*(?:\$|\\boxed\{\s*(?:\\text\{\s*)?)?"
        r"\(?([A-J])\)?(?:\s*\})*\s*(?:\*{1,2}|_{1,2})?(?=\s|$|[\.,;:!\)\]])"
    ),
    re.compile(r"\\boxed\{\s*(?:\\text\{\s*)?\(?([A-J])\)?\s*\}?\s*\}"),
    re.compile(
        r"(?i)(?:correct\s+answer|final\s+answer|best\s+answer|best\s+option|chosen\s+option)"
        r"\s*(?:is|:)\s*(?:\*{1,2}|_{1,2})?\s*\(?([A-J])\)?(?:\*{1,2}|_{1,2})?(?=\s|$|[\.,;:!])"
    ),
    re.compile(r"(?m)^\s*(?:\*{1,2}|_{1,2})?\(?([A-J])\)?(?:\*{1,2}|_{1,2})?[\.\)]?\s*$"),
)


def resolve_dataset_jsonl(dataset_path: Path | str | None = None) -> Path:
    if dataset_path is not None:
        p = Path(dataset_path)
        if not p.is_file():
            raise FileNotFoundError(f"SuperGPQA JSONL not found: {p}")
        return p
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(DATASET_REPO, DATASET_FILE, repo_type="dataset"))


def load_questions(
    *,
    limit: int | None = DEFAULT_LIMIT,
    difficulty: str | None = None,
    seed: int = 0,
    dataset_path: Path | str | None = None,
) -> list[dict]:
    """Load a stratified deterministic SuperGPQA subset with shuffled A–J options."""
    p = resolve_dataset_jsonl(dataset_path)
    want_diff = difficulty.strip().lower() if difficulty else None
    raw_rows: list[dict] = []
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if want_diff and str(row.get("difficulty") or "").strip().lower() != want_diff:
                continue
            opts = row.get("options") or []
            ans_letter = str(row.get("answer_letter") or "").strip().upper()
            if not (2 <= len(opts) <= len(LETTERS)) or ans_letter not in LETTERS[: len(opts)]:
                continue
            raw_rows.append(row)

    if limit is not None and limit > 0 and len(raw_rows) > limit:
        # Stratified round-robin sampling by (discipline, difficulty) with deterministic shuffle.
        buckets: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
        for r in raw_rows:
            key = (str(r.get("discipline") or "Unknown"), str(r.get("difficulty") or "unknown"))
            buckets[key].append(r)
        rng = random.Random(seed * 31337 + 17)
        for k in sorted(buckets):
            rng.shuffle(buckets[k])
        picked: list[dict] = []
        keys = sorted(buckets)
        pos = {k: 0 for k in keys}
        while len(picked) < limit:
            progressed = False
            for k in keys:
                if pos[k] < len(buckets[k]):
                    picked.append(buckets[k][pos[k]])
                    pos[k] += 1
                    progressed = True
                    if len(picked) >= limit:
                        break
            if not progressed:
                break
        selected = picked
    else:
        selected = raw_rows

    questions: list[dict] = []
    for idx, row in enumerate(selected):
        opts = [str(o).strip() for o in row["options"]]
        orig_gold_idx = LETTERS.index(str(row["answer_letter"]).strip().upper())
        order = list(range(len(opts)))
        random.Random(seed * 10007 + idx).shuffle(order)
        used_letters = LETTERS[: len(opts)]
        choices = {used_letters[pos]: opts[orig_idx] for pos, orig_idx in enumerate(order)}
        gold = used_letters[order.index(orig_gold_idx)]
        options_block = "\n".join(f"{ltr}) {choices[ltr]}" for ltr in used_letters)
        q_text = str(row.get("question") or "").strip()
        prompt = PROMPT_TEMPLATE.format(
            letter_range="".join(used_letters),
            question=q_text,
            options_block=options_block,
        )
        questions.append({
            "id": str(row.get("uuid") or f"supergpqa-{idx:05d}"),
            "index": idx,
            "discipline": str(row.get("discipline") or "Unknown").strip(),
            "field": str(row.get("field") or "").strip(),
            "difficulty": str(row.get("difficulty") or "unknown").strip().lower(),
            "n_options": len(opts),
            "gold": gold,
            "prompt": prompt,
        })
    return questions


def extract_answer(text: str, valid_letters: tuple[str, ...] = LETTERS) -> str | None:
    """Extract the final A–J option letter from a visible (post-reasoning) answer."""
    if not text or not text.strip():
        return None
    valid = set(valid_letters)
    for pat in _ANSWER_PATTERNS:
        matches = [m.upper() for m in pat.findall(text) if m.upper() in valid]
        if matches:
            return matches[-1]
    return None


def grade_rows(
    questions: list[dict],
    replies: list[dict],
    *,
    effort: str = "max",
    seed: int = 0,
) -> dict:
    """Grade generated SuperGPQA replies and compute discipline/difficulty breakdowns."""
    if len(questions) != len(replies):
        raise ValueError(f"SuperGPQA length mismatch: {len(questions)} questions vs {len(replies)} replies")

    rows: list[dict] = []
    correct_n = 0
    no_ans_n = 0
    parse_fail_n = 0
    doom_n = 0
    think_lens: list[int] = []
    by_disc: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    by_diff: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])

    for q, r in zip(questions, replies):
        raw_resp = str(r.get("response") or "")
        raw_think = r.get("reasoning") if "reasoning" in r else r.get("thinking")
        if raw_think is not None:
            think_text = str(raw_think)
            ans_text = raw_resp
            has_ans = bool(r.get("answered", True)) and bool(ans_text.strip())
        else:
            think_text, ans_text, has_ans = thinking.split(raw_resp, frozenset())
        tlen = len(think_text or "")
        think_lens.append(tlen)
        finish = r.get("finish") or r.get("finish_reason")
        is_loop = bool(r.get("doom_loop") or r.get("degenerate") or r.get("loop_detected") or finish == "loop")
        if is_loop:
            doom_n += 1
        no_ans = (not has_ans) or (not (ans_text or "").strip())
        valid_ltrs = LETTERS[: int(q.get("n_options", 10))]
        if no_ans:
            no_ans_n += 1
            pred = None
        elif is_loop:
            pred = None
        else:
            pred = extract_answer(ans_text, valid_ltrs)
            if pred is None:
                parse_fail_n += 1
        ok = (pred == q["gold"])
        if ok:
            correct_n += 1
        by_disc[q["discipline"]][0] += int(ok)
        by_disc[q["discipline"]][1] += 1
        by_diff[q["difficulty"]][0] += int(ok)
        by_diff[q["difficulty"]][1] += 1
        rows.append({
            "id": q["id"],
            "discipline": q["discipline"],
            "difficulty": q["difficulty"],
            "gold": q["gold"],
            "pred": pred,
            "correct": ok,
            "no_answer": no_ans,
            "doom_loop": is_loop,
            "think_chars": tlen,
        })

    n = len(rows)
    summary = {
        "benchmark": "supergpqa",
        "accuracy": round(correct_n / max(1, n), 4),
        "correct": correct_n,
        "n": n,
        "by_difficulty": {
            k: {"accuracy": round(c / max(1, tot), 4), "correct": c, "n": tot}
            for k, (c, tot) in sorted(by_diff.items())
        },
        "by_discipline": {
            k: {"accuracy": round(c / max(1, tot), 4), "correct": c, "n": tot}
            for k, (c, tot) in sorted(by_disc.items())
        },
        "no_answer": no_ans_n,
        "parse_fail": parse_fail_n,
        "doom_loops": doom_n,
        "median_think_chars": int(median(think_lens)) if think_lens else 0,
        "effort": effort,
        "seed": seed,
    }
    return {"summary": summary, "rows": rows}


def run_supergpqa(
    model: str,
    out_dir: Path,
    backend: str = "vllm",
    *,
    tokenizer: str | None = None,
    gpus: int = 1,
    template_args: dict | None = None,
    base_url: str | None = None,
    workers: int | None = None,
    sampling: dict | None = None,
    speculative_config: dict | None = None,
    pregenerated_rows: list[dict] | None = None,
    preloaded_questions: list[dict] | None = None,
    limit: int | None = DEFAULT_LIMIT,
    difficulty: str | None = None,
    effort: str = "max",
    seed: int = 0,
) -> dict:
    """Generate (or reuse pregenerated) SuperGPQA replies, grade A–J answers, and save artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = (
        preloaded_questions
        if preloaded_questions is not None
        else load_questions(limit=limit, difficulty=difficulty, seed=seed)
    )
    if pregenerated_rows is not None:
        replies = pregenerated_rows
    elif backend == "vllm":
        replies = generate.generate_vllm(
            model, [q["prompt"] for q in questions], system=None, max_new_tokens=None,
            tokenizer_path=tokenizer, template_args=template_args, gpus=gpus,
            sampling=sampling, speculative_config=speculative_config,
        )
    elif backend in ("openai", "llamacpp"):
        partial = out_dir / ".supergpqa.partial.jsonl"
        replies = generate.generate_openai(
            model, [q["prompt"] for q in questions], system=None, max_new_tokens=None,
            tokenizer_path=tokenizer, template_args=template_args, base_url=base_url,
            workers=workers, sampling=sampling, partial=partial,
        )
        partial.unlink(missing_ok=True)
    else:
        raise ValueError(f"SuperGPQA unsupported backend: {backend}")

    result = grade_rows(questions, replies, effort=effort, seed=seed)
    report.write_json(out_dir / "supergpqa_rows.json", result["rows"])
    report.write_json(out_dir / "supergpqa.json", result["summary"])
    return result["summary"]


def render_line(summary: dict) -> str:
    return (
        f"SuperGPQA (`{summary.get('effort', 'max')}`, 10-choice): "
        f"**`{summary['accuracy']:.2%}`** (`{summary['correct']}/{summary['n']}`) | "
        f"`{summary.get('doom_loops', 0)}` loops, `{summary.get('no_answer', 0)}` no-ans"
    )
