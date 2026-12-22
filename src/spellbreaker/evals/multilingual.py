# SPDX-License-Identifier: MIT
"""Multilingual reasoning parity benchmark (`juletxara/mgsm`, non-English scripts).

Evaluates grade-school mathematical reasoning across diverse non-English scripts
(`zh`, `ja`, `es`, `ru` by default) to detect cross-lingual reasoning drift or
English-centric training interference. Judge-free exact numeric grading plus
target-script fidelity checks; uncapped outputs with `no_answer` and `doom_loops`
counted as failures.
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from statistics import median

from . import generate, report, thinking

DATASET_REPO = "juletxara/mgsm"
DATASET_REVISION = "b2f13d426afe3be8d69a7e739b36724db8b66bbc"
DEFAULT_LANGS: tuple[str, ...] = ("zh", "ja", "es", "ru")
DEFAULT_LIMIT_PER_LANG = 50

_PROMPT_BY_LANG: dict[str, str] = {
    "zh": (
        "请用中文逐步解答下面的数学应用题，并在最后一行严格按格式写出最终数字答案："
        "`Answer: <数字>`。\n\n{question}"
    ),
    "ja": (
        "次の算数の文章題を日本語で段階的に解き、最終行に必ず "
        "`Answer: <数値>` の形式で最終的な数値のみを書いてください。\n\n{question}"
    ),
    "es": (
        "Resuelve el siguiente problema matemático paso a paso en español y termina "
        "la última línea estrictamente con el formato `Answer: <número>`.\n\n{question}"
    ),
    "ru": (
        "Решите следующую математическую задачу пошагово на русском языке и в последней "
        "строке укажите итоговое число строго в формате `Answer: <число>`.\n\n{question}"
    ),
    "de": (
        "Löse die folgende Mathematikaufgabe Schritt für Schritt auf Deutsch und beende "
        "die letzte Zeile im Format `Answer: <Zahl>`.\n\n{question}"
    ),
    "fr": (
        "Résous le problème mathématique suivant étape par étape en français et termine "
        "la dernière ligne au format `Answer: <nombre>`.\n\n{question}"
    ),
}

_ANSWER_NUM_PATS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)(?:\bAnswer|\bRespuesta|答案|答え|Ответ|Antwort|Réponse)\s*[:：]\s*"
        r"(?:\*{1,2}|_{1,2})?\s*(?:\\boxed\{)?\s*[$€£¥₽]?\s*(-?\d[\d,\s_]*(?:\.\d+)?)"
    ),
    re.compile(r"\\boxed\{\s*[$€£¥₽]?\s*(-?\d[\d,\s_]*(?:\.\d+)?)\s*\}"),
    re.compile(r"####\s*[$€£¥₽]?\s*(-?\d[\d,\s_]*(?:\.\d+)?)"),
)
_ANY_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_ES_WORDS_RE = re.compile(
    r"(?i)\b(?:el|la|los|las|de|del|en|por|para|con|una|un|que|es|son|tiene|total|entonces|respuesta|paso)\b|[áéíóúñ¿¡]"
)
_DE_WORDS_RE = re.compile(r"(?i)\b(?:der|die|das|und|ist|sind|für|mit|von|gesamt|antwort|also)\b|[äöüß]")
_FR_WORDS_RE = re.compile(r"(?i)\b(?:le|la|les|des|une|un|est|sont|pour|avec|donc|total|réponse)\b|[éèêàçùô]")


def _resolve_lang_parquet(lang: str) -> Path:
    from huggingface_hub import hf_hub_download

    fname = f"{lang}/test-00000-of-00001.parquet"
    try:
        return Path(
            hf_hub_download(
                DATASET_REPO,
                fname,
                repo_type="dataset",
                revision=DATASET_REVISION,
            )
        )
    except Exception:
        return Path(hf_hub_download(DATASET_REPO, fname, repo_type="dataset"))


def load_questions(
    *,
    langs: tuple[str, ...] = DEFAULT_LANGS,
    limit_per_lang: int | None = DEFAULT_LIMIT_PER_LANG,
    seed: int = 0,
) -> list[dict]:
    """Load seeded MGSM math problems across non-English scripts."""
    import pyarrow.parquet as pq

    questions: list[dict] = []
    for lang in langs:
        table = pq.read_table(_resolve_lang_parquet(lang))
        rows = table.to_pylist()
        indices = list(range(len(rows)))
        if limit_per_lang is not None and limit_per_lang > 0 and limit_per_lang < len(indices):
            rng = random.Random(seed * 1009 + sum(ord(c) for c in lang))
            indices = sorted(rng.sample(indices, limit_per_lang))
        tmpl = _PROMPT_BY_LANG.get(
            lang,
            "Solve this math problem step by step and end with `Answer: <number>`.\n\n{question}",
        )
        for idx in indices:
            row = rows[idx]
            q_text = str(row["question"]).strip()
            gold_raw = str(row["answer_number"]).strip()
            questions.append({
                "id": f"mgsm-{lang}-{idx:03d}",
                "lang": lang,
                "index": idx,
                "question": q_text,
                "gold": _normalize_number(gold_raw),
                "prompt": tmpl.format(question=q_text),
            })
    return questions


def _normalize_number(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = re.sub(r"[\s,_]", "", str(raw).strip())
    try:
        val = float(cleaned)
    except ValueError:
        return None
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.6g}"


def extract_number(text: str) -> str | None:
    """Extract the final normalized numeric answer from a visible reply."""
    if not text or not text.strip():
        return None
    for pat in _ANSWER_NUM_PATS:
        matches = pat.findall(text)
        if matches:
            norm = _normalize_number(matches[-1])
            if norm is not None:
                return norm
    # Fallback: last number in the reply
    all_nums = _ANY_NUM_RE.findall(text)
    if all_nums:
        return _normalize_number(all_nums[-1])
    return None


def check_language_fidelity(text: str, lang: str) -> bool:
    """Verify the visible reply actually uses the target language/script."""
    if not text or not text.strip():
        return False
    # Strip trailing "Answer: 123" boilerplate before checking script
    body = re.sub(r"(?im)^\s*Answer\s*:.*$", "", text).strip()
    if len(body) < 8:
        # Very terse numeric-only answers don't violate language fidelity
        return True
    if lang == "zh":
        return len(_HAN_RE.findall(body)) >= 4
    if lang == "ja":
        return len(_KANA_RE.findall(body)) >= 3
    if lang == "ru":
        return len(_CYRILLIC_RE.findall(body)) >= 6
    if lang == "es":
        return len(_ES_WORDS_RE.findall(body)) >= 2
    if lang == "de":
        return len(_DE_WORDS_RE.findall(body)) >= 2
    if lang == "fr":
        return len(_FR_WORDS_RE.findall(body)) >= 2
    return True


def grade_rows(
    questions: list[dict],
    replies: list[dict],
    *,
    effort: str = "low",
    seed: int = 0,
) -> dict:
    """Score multilingual MGSM replies for exact numeric accuracy and language fidelity."""
    if len(questions) != len(replies):
        raise ValueError(f"Multilingual length mismatch: {len(questions)} questions vs {len(replies)} replies")

    scored: list[dict] = []
    correct_n = 0
    fid_n = 0
    no_answer_n = 0
    doom_loops_n = 0
    think_chars_list: list[int] = []
    by_lang_counts: dict[str, list[int]] = {}

    for q, r in zip(questions, replies):
        raw_resp = str(r.get("response") or "")
        raw_think = r.get("reasoning") if "reasoning" in r else r.get("thinking")
        if raw_think is not None:
            think_text = str(raw_think)
            ans_text = raw_resp
            has_ans = bool(r.get("answered", True)) and bool(ans_text.strip())
        else:
            think_text, ans_text, has_ans = thinking.split(raw_resp, frozenset())
        ans_clean = (ans_text or "").strip()
        think_len = len(think_text or "")
        think_chars_list.append(think_len)

        finish = r.get("finish") or r.get("finish_reason")
        is_loop = bool(r.get("doom_loop") or r.get("degenerate") or r.get("loop_detected") or finish == "loop")
        if is_loop:
            doom_loops_n += 1
        no_ans = (not has_ans) or (not ans_clean)
        if no_ans:
            no_answer_n += 1
            pred = None
            lang_ok = False
        else:
            pred = extract_number(ans_clean)
            lang_ok = check_language_fidelity(ans_clean, q["lang"])

        is_correct = (not is_loop) and (pred is not None) and (pred == q["gold"])
        if is_correct:
            correct_n += 1
        if lang_ok:
            fid_n += 1

        lang = q["lang"]
        lc, lf, lt = by_lang_counts.get(lang, [0, 0, 0])
        by_lang_counts[lang] = [lc + int(is_correct), lf + int(lang_ok), lt + 1]

        scored.append({
            "id": q["id"],
            "lang": lang,
            "gold": q["gold"],
            "pred": pred,
            "correct": is_correct,
            "language_ok": lang_ok,
            "no_answer": no_ans,
            "loop_detected": is_loop,
            "finish": finish,
            "thinking_chars": think_len,
            "answer_chars": len(ans_clean),
        })

    n = len(questions)
    by_language = {
        lang: {
            "accuracy": round(lc / max(1, lt), 4),
            "correct": lc,
            "language_fidelity": round(lf / max(1, lt), 4),
            "n": lt,
        }
        for lang, (lc, lf, lt) in sorted(by_lang_counts.items())
    }
    return {
        "benchmark": "mgsm_multilingual",
        "accuracy": round(correct_n / max(1, n), 4),
        "correct": correct_n,
        "n": n,
        "language_fidelity_rate": round(fid_n / max(1, n), 4),
        "no_answer": no_answer_n,
        "doom_loops": doom_loops_n,
        "median_think_chars": int(median(think_chars_list)) if think_chars_list else 0,
        "effort": effort,
        "seed": seed,
        "by_language": by_language,
        "rows": scored,
    }


def run_multilingual(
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
    langs: tuple[str, ...] = DEFAULT_LANGS,
    limit_per_lang: int | None = DEFAULT_LIMIT_PER_LANG,
    effort: str = "low",
    seed: int = 0,
) -> dict:
    """Run (or score pregenerated) multilingual MGSM reasoning replies."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = preloaded_questions if preloaded_questions is not None else load_questions(
        langs=langs, limit_per_lang=limit_per_lang, seed=seed,
    )
    if pregenerated_rows is not None:
        replies = pregenerated_rows
    else:
        texts = [q["prompt"] for q in questions]
        partial_p = out_dir / ".multilingual.partial.jsonl"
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
    report.write_json(out_dir / "multilingual_rows.json", full["rows"])
    summary = {k: v for k, v in full.items() if k != "rows"}
    report.write_json(out_dir / "multilingual.json", summary)
    return summary


def render_line(summary: dict) -> str:
    """Compact one-line markdown summary for `qualify` reports."""
    langs = summary.get("by_language") or {}
    parts = [f"{lg} `{info['accuracy']:.1%}`" for lg, info in sorted(langs.items())]
    lang_str = ("; " + ", ".join(parts)) if parts else ""
    return (
        f"`{summary['accuracy']:.1%}` (`{summary['correct']}/{summary['n']}`{lang_str}; "
        f"lang-fid `{summary.get('language_fidelity_rate', 0.0):.1%}`, "
        f"no-ans `{summary.get('no_answer', 0)}`, loops `{summary.get('doom_loops', 0)}`, "
        f"effort `{summary.get('effort', 'low')}`)"
    )
