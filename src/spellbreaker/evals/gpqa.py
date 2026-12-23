# SPDX-License-Identifier: MIT
"""GPQA Diamond (198 PhD-level science multiple-choice questions).

Zero-shot 4-choice evaluation using the standard simple-evals / Qwen prompt
format (`Answer: $LETTER`), deterministic option shuffling per question, and
reasoning-ON generation with no output token cap.

Loads `Idavidrein/gpqa` (`gpqa_diamond.csv`) from the Hugging Face Hub cache
(or an explicit local CSV path). Replies that run out of context without
closing their reasoning block are counted as `no_answer` failures (wrong),
never dropped from the denominator.
"""

from __future__ import annotations

import csv
import os
import random
import re
from pathlib import Path
from statistics import median

from . import generate, report, thinking

DATASET_REPO = "Idavidrein/gpqa"
DATASET_FILE = "gpqa_diamond.csv"
LETTERS = ("A", "B", "C", "D")

PROMPT_TEMPLATE = (
    "Answer the following multiple choice question. The last line of your "
    "response should be of the following format: 'Answer: $LETTER' (without "
    "quotes) where LETTER is one of ABCD. Think step by step before answering.\n\n"
    "{question}\n\n"
    "A) {A}\n"
    "B) {B}\n"
    "C) {C}\n"
    "D) {D}"
)

# Ordered from most explicit to fallback; each takes the LAST match in the
# visible answer so mid-explanation option references are ignored.
_ANSWER_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "Answer: B", "Answer: **B**", "Answer: (B)", "Answer: $B", "Answer: $B$", "Answer: \boxed{B}"
    re.compile(
        r"(?i)\bAnswer\s*:\s*(?:\*{1,2}|_{1,2})?\s*(?:\$|\\boxed\{\s*(?:\\text\{\s*)?)?"
        r"\(?([A-D])\)?(?:\s*\})*\$?\s*(?:\*{1,2}|_{1,2})?(?=\s|$|[\.,;:!\)\]])"
    ),
    # "\boxed{B}" or "\boxed{\text{B}}" or "\boxed{(B)}"
    re.compile(r"\\boxed\{\s*(?:\\text\{\s*)?\(?([A-D])\)?\s*\}?\s*\}"),
    # "The correct answer is (B)" / "Final answer: **C**"
    re.compile(
        r"(?i)(?:correct\s+answer|final\s+answer|best\s+answer|best\s+option|chosen\s+option)"
        r"\s*(?:is|:)\s*(?:\*{1,2}|_{1,2})?\s*\(?([A-D])\)?(?:\*{1,2}|_{1,2})?(?=\s|$|[\.,;:!])"
    ),
    # Standalone letter on the final non-empty line, e.g. "**B**" or "(C)" or "D."
    re.compile(r"(?m)^\s*(?:\*{1,2}|_{1,2})?\(?([A-D])\)?(?:\*{1,2}|_{1,2})?[\.\)]?\s*$"),
)


def resolve_dataset_csv(dataset_path: Path | str | None = None) -> Path:
    """Return the local path to `gpqa_diamond.csv`, checking `$SPELLBREAKER_DATA` first."""
    if dataset_path is not None:
        p = Path(dataset_path)
        if not p.is_file():
            raise FileNotFoundError(f"GPQA Diamond CSV not found: {p}")
        return p
    data_dir = os.environ.get("SPELLBREAKER_DATA")
    if data_dir:
        bundled = Path(data_dir).expanduser() / DATASET_FILE
        if bundled.is_file():
            return bundled
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(DATASET_REPO, DATASET_FILE, repo_type="dataset"))


def load_questions(
    *,
    seed: int = 0,
    dataset_path: Path | str | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Load the 198 GPQA Diamond questions with deterministic A/B/C/D shuffling."""
    csv_path = resolve_dataset_csv(dataset_path)
    questions: list[dict] = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            if limit is not None and len(questions) >= limit:
                break
            q_text = (row.get("Question") or "").strip()
            correct = (row.get("Correct Answer") or "").strip()
            wrong = [
                (row.get(f"Incorrect Answer {k}") or "").strip()
                for k in (1, 2, 3)
            ]
            if not q_text or not correct or any(not w for w in wrong):
                continue
            options = [correct, *wrong]
            order = list(range(4))
            random.Random(seed * 10007 + idx).shuffle(order)
            choices = {LETTERS[pos]: options[orig_idx] for pos, orig_idx in enumerate(order)}
            gold = LETTERS[order.index(0)]
            prompt = PROMPT_TEMPLATE.format(question=q_text, **choices)
            questions.append({
                "id": f"gpqa-{idx:03d}",
                "index": idx,
                "domain": (row.get("High-level domain") or "Unknown").strip(),
                "subdomain": (row.get("Subdomain") or "").strip(),
                "question": q_text,
                "choices": choices,
                "gold": gold,
                "prompt": prompt,
            })
    return questions


def extract_answer(text: str) -> str | None:
    """Extract the final A/B/C/D choice from a visible (post-reasoning) answer."""
    if not text or not text.strip():
        return None
    for pat in _ANSWER_PATTERNS:
        matches = pat.findall(text)
        if matches:
            return matches[-1].upper()
    return None


def grade_rows(
    questions: list[dict],
    replies: list[dict],
    *,
    effort: str = "high",
    seed: int = 0,
) -> dict:
    """Score generated GPQA Diamond replies and compute domain breakdowns."""
    if len(questions) != len(replies):
        raise ValueError(f"GPQA length mismatch: {len(questions)} questions vs {len(replies)} replies")

    scored: list[dict] = []
    correct_n = 0
    no_answer_n = 0
    parse_fail_n = 0
    doom_loops_n = 0
    think_chars_list: list[int] = []
    by_domain_counts: dict[str, list[int]] = {}

    for q, r in zip(questions, replies):
        raw_resp = str(r.get("response") or "")
        raw_think = r.get("reasoning") if "reasoning" in r else r.get("thinking")
        if raw_think is not None:
            think_text = str(raw_think)
            ans_text = raw_resp
            has_ans = bool(r.get("answered", True)) and bool(ans_text.strip())
        else:
            think_text, ans_text, has_ans = thinking.split(raw_resp, frozenset())
        think_len = len(think_text or "")
        ans_clean = (ans_text or "").strip()
        think_chars_list.append(think_len)

        finish = r.get("finish") or r.get("finish_reason")
        is_loop = bool(r.get("doom_loop") or r.get("degenerate") or r.get("loop_detected") or finish == "loop")
        if is_loop:
            doom_loops_n += 1

        no_ans = (not has_ans) or (not ans_clean)
        if no_ans:
            no_answer_n += 1
            pred = None
        else:
            pred = extract_answer(ans_clean)
            if pred is None:
                parse_fail_n += 1

        is_correct = pred == q["gold"]
        if is_correct:
            correct_n += 1

        dom = q["domain"]
        d_ok, d_tot = by_domain_counts.get(dom, [0, 0])
        by_domain_counts[dom] = [d_ok + int(is_correct), d_tot + 1]

        scored.append({
            "id": q["id"],
            "domain": dom,
            "subdomain": q["subdomain"],
            "gold": q["gold"],
            "pred": pred,
            "correct": is_correct,
            "no_answer": no_ans,
            "loop_detected": is_loop,
            "finish": finish,
            "thinking_chars": think_len,
            "answer_chars": len(ans_clean),
            "answer": ans_clean,
            "reasoning": think_text,
        })

    n = len(questions)
    by_domain = {
        dom: {
            "accuracy": round(ok / max(1, tot), 4),
            "correct": ok,
            "n": tot,
        }
        for dom, (ok, tot) in sorted(by_domain_counts.items())
    }
    return {
        "benchmark": "gpqa_diamond",
        "accuracy": round(correct_n / max(1, n), 4),
        "correct": correct_n,
        "n": n,
        "no_answer": no_answer_n,
        "parse_failures": parse_fail_n,
        "doom_loops": doom_loops_n,
        "median_think_chars": int(median(think_chars_list)) if think_chars_list else 0,
        "effort": effort,
        "seed": seed,
        "by_domain": by_domain,
        "rows": scored,
    }


def run_gpqa(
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
    system: str | None = None,
    speculative_config: dict | None = None,
    pregenerated_rows: list[dict] | None = None,
    preloaded_questions: list[dict] | None = None,
    effort: str = "high",
    seed: int = 0,
    limit: int | None = None,
    dataset_path: Path | str | None = None,
) -> dict:
    """Run (or score pregenerated) GPQA Diamond replies and write `gpqa_diamond.json`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = preloaded_questions if preloaded_questions is not None else load_questions(
        seed=seed, dataset_path=dataset_path, limit=limit,
    )
    if pregenerated_rows is not None:
        replies = pregenerated_rows
    else:
        texts = [q["prompt"] for q in questions]
        partial_p = out_dir / ".gpqa.partial.jsonl"
        if backend in ("openai", "llamacpp"):
            replies = generate.generate_openai(
                model,
                texts,
                system=system,
                max_new_tokens=None,
                tokenizer_path=tokenizer,
                template_args=template_args,
                base_url=base_url,
                workers=workers,
                sampling=sampling,
                partial=partial_p,
            )
        else:
            replies = generate.generate_vllm(
                model,
                texts,
                system=system,
                max_new_tokens=None,
                tokenizer_path=tokenizer,
                template_args=template_args,
                gpus=gpus,
                sampling=sampling,
                speculative_config=speculative_config,
            )
        partial_p.unlink(missing_ok=True)

    full = grade_rows(questions, replies, effort=effort, seed=seed)
    report.write_json(out_dir / "gpqa_diamond_rows.json", full["rows"])
    summary = {k: v for k, v in full.items() if k != "rows"}
    report.write_json(out_dir / "gpqa_diamond.json", summary)
    return summary


def render_line(summary: dict) -> str:
    """Compact one-line markdown summary for `qualify` reports."""
    doms = summary.get("by_domain") or {}
    dom_parts = [
        f"{d[:4]} `{info['accuracy']:.1%}`"
        for d, info in sorted(doms.items())
    ]
    dom_str = ("; " + ", ".join(dom_parts)) if dom_parts else ""
    return (
        f"`{summary['accuracy']:.1%}` (`{summary['correct']}/{summary['n']}`"
        f"{dom_str}; no-ans `{summary.get('no_answer', 0)}`, "
        f"parse-fail `{summary.get('parse_failures', 0)}`, "
        f"loops `{summary.get('doom_loops', 0)}`, effort `{summary.get('effort', 'high')}`)"
    )
