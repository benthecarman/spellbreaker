# SPDX-License-Identifier: MIT
"""AIME competition math benchmark (2024, 2025, 2026) with `avg@k`, `pass@k`, and `maj@k`.

Exact integer answer verification (`0`–`999`, zero LLM judge) across deep reasoning
chains with no output token cap. Replies that run out of context without answering or
hit doom loops count as failures, never dropped from the denominator.
"""

from __future__ import annotations

import collections
import re
from pathlib import Path
from statistics import median

from . import generate, report, thinking

YEAR_DATASETS: dict[str, tuple[str, str]] = {
    "2024": ("HuggingFaceH4/aime_2024", "data/train-00000-of-00001.parquet"),
    "2025": ("MathArena/aime_2025", "data/train-00000-of-00001.parquet"),
    "2026": ("MathArena/aime_2026", "data/train-00000-of-00001.parquet"),
}
DEFAULT_YEARS: tuple[str, ...] = ("2025", "2026")
DEFAULT_SAMPLES: int = 4

PROMPT_TEMPLATE = (
    "Solve the following AIME mathematics problem step by step. The final answer is an "
    "integer between 0 and 999 inclusive. Put your final integer answer inside \\boxed{{}}.\n\n"
    "{problem}"
)

_ANSWER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\\boxed\{\s*(?:\\text\{\s*)?0*(\d{1,3})\s*\}?\s*\}"),
    re.compile(r"(?i)(?:final\s+answer|the\s+answer|answer)\s*(?:is|:)\s*(?:\*{1,2})?\s*0*(\d{1,3})(?:\*{1,2})?(?=\s|$|[\.,;:!\)\]])"),
    re.compile(r"(?m)^\s*(?:\*{1,2})?0*(\d{1,3})(?:\*{1,2})?\.?\s*$"),
)


def _normalize_int(raw) -> int | None:
    if raw is None:
        return None
    s = str(raw).strip().lstrip("0") or "0"
    try:
        val = int(s)
    except ValueError:
        return None
    return val if 0 <= val <= 999 else None


def load_questions(
    *,
    years: tuple[str, ...] = DEFAULT_YEARS,
    limit: int | None = None,
) -> list[dict]:
    """Load AIME problems across requested years (`2024`, `2025`, `2026`)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    questions: list[dict] = []
    for yr in years:
        y = str(yr).strip()
        if y not in YEAR_DATASETS:
            raise ValueError(f"Unsupported AIME year {y!r}; expected one of {sorted(YEAR_DATASETS)}")
        repo, fname = YEAR_DATASETS[y]
        local_p = Path(hf_hub_download(repo, fname, repo_type="dataset"))
        rows = pq.read_table(local_p).to_pylist()
        for idx, row in enumerate(rows):
            prob = str(row.get("problem") or "").strip()
            gold = _normalize_int(row.get("answer"))
            if not prob or gold is None:
                continue
            pid = str(row.get("id") or row.get("problem_idx") or f"{idx + 1}")
            questions.append({
                "id": f"aime{y}-{pid}",
                "year": y,
                "index": len(questions),
                "problem": prob,
                "gold": gold,
                "prompt": PROMPT_TEMPLATE.format(problem=prob),
            })
            if limit is not None and limit > 0 and len(questions) >= limit:
                return questions
    return questions


def extract_answer(text: str) -> int | None:
    """Extract the final 0–999 integer answer from a visible (post-reasoning) reply."""
    if not text or not text.strip():
        return None
    for pat in _ANSWER_PATTERNS:
        matches = pat.findall(text)
        if matches:
            val = _normalize_int(matches[-1])
            if val is not None:
                return val
    # Fallback: last 1-3 digit integer in the final 200 characters
    tail = text.strip()[-200:]
    nums = re.findall(r"\b0*(\d{1,3})\b", tail)
    if nums:
        return _normalize_int(nums[-1])
    return None


def grade_rows(
    questions: list[dict],
    replies: list[dict],
    *,
    samples: int = 1,
    effort: str = "max",
    seed: int = 0,
) -> dict:
    """Grade `len(questions) * samples` AIME rollouts and compute `avg@k`, `pass@k`, `maj@k`."""
    expected_n = len(questions) * max(1, int(samples))
    if len(replies) != expected_n:
        raise ValueError(f"AIME length mismatch: {len(questions)} x {samples} != {len(replies)} replies")

    k = max(1, int(samples))
    rows: list[dict] = []
    think_chars: list[int] = []
    by_year: dict[str, list[dict]] = collections.defaultdict(list)
    total_rollouts = 0
    total_correct = 0
    pass_k_hits = 0
    maj_k_hits = 0
    no_ans_n = 0
    parse_fail_n = 0
    doom_n = 0

    for q_idx, q in enumerate(questions):
        gold = int(q["gold"])
        q_preds: list[int | None] = []
        q_ok: list[bool] = []
        q_thinks: list[int] = []
        for s_idx in range(k):
            r = replies[q_idx * k + s_idx]
            raw_resp = str(r.get("response") or "")
            raw_think = r.get("reasoning") if "reasoning" in r else r.get("thinking")
            if raw_think is not None:
                think_text = str(raw_think)
                ans_text = raw_resp
                has_ans = bool(r.get("answered", True)) and bool(ans_text.strip())
            else:
                think_text, ans_text, has_ans = thinking.split(raw_resp, frozenset())
            tlen = len(think_text or "")
            think_chars.append(tlen)
            q_thinks.append(tlen)

            finish = r.get("finish") or r.get("finish_reason")
            is_loop = bool(r.get("doom_loop") or r.get("degenerate") or r.get("loop_detected") or finish == "loop")
            if is_loop:
                doom_n += 1
            no_ans = (not has_ans) or (not (ans_text or "").strip())
            if no_ans:
                no_ans_n += 1
                pred = None
            elif is_loop:
                pred = None
            else:
                pred = extract_answer(ans_text)
                if pred is None:
                    parse_fail_n += 1
            ok = (pred == gold)
            q_preds.append(pred)
            q_ok.append(ok)
            total_rollouts += 1
            if ok:
                total_correct += 1

        any_ok = any(q_ok)
        if any_ok:
            pass_k_hits += 1
        valid_preds = [p for p in q_preds if p is not None]
        maj_pred = collections.Counter(valid_preds).most_common(1)[0][0] if valid_preds else None
        maj_ok = (maj_pred == gold)
        if maj_ok:
            maj_k_hits += 1

        row_entry = {
            "id": q["id"],
            "year": q["year"],
            "gold": gold,
            "preds": q_preds,
            "maj_pred": maj_pred,
            "avg_acc": round(sum(q_ok) / k, 4),
            "pass_at_k": any_ok,
            "maj_at_k": maj_ok,
            "median_think_chars": int(median(q_thinks)) if q_thinks else 0,
        }
        rows.append(row_entry)
        by_year[q["year"]].append(row_entry)

    year_summary: dict[str, dict] = {}
    for yr, yrows in sorted(by_year.items()):
        yn = len(yrows)
        year_summary[yr] = {
            "n": yn,
            "avg_at_k": round(sum(r["avg_acc"] for r in yrows) / max(1, yn), 4),
            "pass_at_k": round(sum(1 for r in yrows if r["pass_at_k"]) / max(1, yn), 4),
            "maj_at_k": round(sum(1 for r in yrows if r["maj_at_k"]) / max(1, yn), 4),
        }

    n_q = len(questions)
    summary = {
        "benchmark": "aime",
        "years": sorted(by_year),
        "samples": k,
        "n_problems": n_q,
        "n_rollouts": total_rollouts,
        "avg_at_k": round(total_correct / max(1, total_rollouts), 4),
        "pass_at_k": round(pass_k_hits / max(1, n_q), 4),
        "maj_at_k": round(maj_k_hits / max(1, n_q), 4),
        "by_year": year_summary,
        "no_answer": no_ans_n,
        "parse_fail": parse_fail_n,
        "doom_loops": doom_n,
        "median_think_chars": int(median(think_chars)) if think_chars else 0,
        "effort": effort,
        "seed": seed,
    }
    return {"summary": summary, "rows": rows}


def expand_prompts_and_seeds(
    questions: list[dict],
    *,
    samples: int = DEFAULT_SAMPLES,
    seed: int = 0,
) -> tuple[list[str], list[int]]:
    """Repeat each question `samples` times with distinct deterministic seeds."""
    k = max(1, int(samples))
    texts: list[str] = []
    seeds: list[int] = []
    for q_idx, q in enumerate(questions):
        for s_idx in range(k):
            texts.append(q["prompt"])
            seeds.append(seed + s_idx * 10_007 + q_idx)
    return texts, seeds


def run_aime(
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
    years: tuple[str, ...] = DEFAULT_YEARS,
    samples: int = DEFAULT_SAMPLES,
    limit: int | None = None,
    effort: str = "max",
    seed: int = 0,
) -> dict:
    """Generate (or reuse pregenerated) AIME rollouts, score exact integer answers, and save artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = (
        preloaded_questions
        if preloaded_questions is not None
        else load_questions(years=years, limit=limit)
    )
    texts, seeds = expand_prompts_and_seeds(questions, samples=samples, seed=seed)
    eff_sampling = dict(sampling or {})
    if eff_sampling or samples > 1:
        eff_sampling.setdefault("temperature", 1.0)
        eff_sampling["seeds"] = seeds

    if pregenerated_rows is not None:
        replies = pregenerated_rows
    elif backend == "vllm":
        replies = generate.generate_vllm(
            model, texts, system=None, max_new_tokens=None,
            tokenizer_path=tokenizer, template_args=template_args, gpus=gpus,
            sampling=eff_sampling, speculative_config=speculative_config,
        )
    elif backend in ("openai", "llamacpp"):
        partial = out_dir / ".aime.partial.jsonl"
        replies = generate.generate_openai(
            model, texts, system=None, max_new_tokens=None,
            tokenizer_path=tokenizer, template_args=template_args, base_url=base_url,
            workers=workers, sampling=eff_sampling, partial=partial,
        )
        partial.unlink(missing_ok=True)
    else:
        raise ValueError(f"AIME unsupported backend: {backend}")

    result = grade_rows(questions, replies, samples=samples, effort=effort, seed=seed)
    report.write_json(out_dir / "aime_rows.json", result["rows"])
    report.write_json(out_dir / "aime.json", result["summary"])
    return result["summary"]


def render_line(summary: dict) -> str:
    k = summary.get("samples", 1)
    yrs = "/".join(summary.get("years") or ())
    return (
        f"AIME {yrs} (`{summary.get('effort', 'max')}`, n={summary['n_problems']}×{k}): "
        f"**`{summary['avg_at_k']:.2%}`** avg@{k} | `{summary['maj_at_k']:.2%}` maj@{k} | "
        f"`{summary['pass_at_k']:.2%}` pass@{k} | `{summary.get('doom_loops', 0)}` loops"
    )
