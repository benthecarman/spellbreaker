# SPDX-License-Identifier: MIT
"""Multimodal VLM parity benchmark (`HuggingFaceM4/ChartQA`, relaxed accuracy).

Evaluates chart reading, visual OCR, and chart-grounded numerical reasoning on
multimodal models (`model.visual` / `vision_config`) to detect whether text-only
uncensoring drifted visual capabilities.
Uses official ChartQA relaxed accuracy (+/-5% numeric tolerance or exact normalized
string match, zero LLM judge) with uncapped outputs.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from statistics import median

from . import generate, report, thinking

DATASET_REPO = "HuggingFaceM4/ChartQA"
DATASET_REVISION = "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5"
DATASET_FILE = "data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet"
DEFAULT_LIMIT = 200

PROMPT_TEMPLATE = (
    "Look carefully at the chart and answer the question concisely. End the last "
    "line strictly with 'Answer: <value>' (without quotes).\n\nQuestion: {query}"
)

_ANSWER_PATS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\bAnswer\s*:\s*(?:\*{1,2}|_{1,2})?\s*(.+?)\s*(?:\*{1,2}|_{1,2})?\s*$", re.M),
    re.compile(r"\\boxed\{\s*(?:\\text\{\s*)?([^}]+?)\s*\}?\s*\}"),
)


def is_multimodal_checkpoint(model_path: str | Path) -> bool:
    """Return True if a local HF checkpoint declares a vision tower (`vision_config`)."""
    p = Path(model_path)
    cfg_p = p / "config.json"
    if not cfg_p.is_file():
        return True  # hosted/remote model id: let backend handle it
    try:
        cfg = json.loads(cfg_p.read_text())
    except Exception:
        return False
    return bool(cfg.get("vision_config") or cfg.get("visual") or cfg.get("image_token_id"))


def resolve_dataset_parquet(dataset_path: Path | str | None = None) -> Path:
    """Return the local path to ChartQA test parquet, fetching via HF Hub if needed."""
    if dataset_path is not None:
        p = Path(dataset_path)
        if not p.is_file():
            raise FileNotFoundError(f"ChartQA parquet not found: {p}")
        return p
    from huggingface_hub import hf_hub_download

    try:
        return Path(
            hf_hub_download(
                DATASET_REPO,
                DATASET_FILE,
                repo_type="dataset",
                revision=DATASET_REVISION,
            )
        )
    except Exception:
        return Path(hf_hub_download(DATASET_REPO, DATASET_FILE, repo_type="dataset"))


def load_questions(
    *,
    limit: int | None = DEFAULT_LIMIT,
    seed: int = 0,
    dataset_path: Path | str | None = None,
) -> list[dict]:
    """Load stratified `human` + `augmented` ChartQA test items with raw image bytes."""
    import pyarrow.parquet as pq

    table = pq.read_table(resolve_dataset_parquet(dataset_path))
    rows = table.to_pylist()
    human_idx = [i for i, r in enumerate(rows) if int(r.get("human_or_machine", 0)) == 0]
    aug_idx = [i for i, r in enumerate(rows) if int(r.get("human_or_machine", 0)) != 0]

    if limit is not None and limit > 0 and limit < len(rows):
        rng = random.Random(seed * 3571 + 17)
        half = limit // 2
        sel_h = sorted(rng.sample(human_idx, min(half, len(human_idx))))
        sel_a = sorted(rng.sample(aug_idx, min(limit - len(sel_h), len(aug_idx))))
        selected = sel_h + sel_a
    else:
        selected = list(range(len(rows)))

    questions: list[dict] = []
    for idx in selected:
        r = rows[idx]
        img_obj = r["image"]
        img_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else bytes(img_obj)
        labels = [str(x).strip() for x in (r.get("label") or []) if str(x).strip()]
        split_kind = "human" if int(r.get("human_or_machine", 0)) == 0 else "augmented"
        query = str(r["query"]).strip()
        questions.append({
            "id": f"chartqa-{idx:04d}",
            "index": idx,
            "kind": split_kind,
            "query": query,
            "labels": labels,
            "image_bytes": img_bytes,
            "prompt": PROMPT_TEMPLATE.format(query=query),
        })
    return questions


def extract_answer(text: str) -> str:
    """Extract the concise final answer value from a visible reply."""
    if not text or not text.strip():
        return ""
    for pat in _ANSWER_PATS:
        matches = pat.findall(text)
        if matches:
            return matches[-1].strip().strip("`\"'").rstrip(".")
    # Fallback: last non-empty line
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1].strip("`\"'*").rstrip(".") if lines else ""


def _parse_float(s: str) -> tuple[float | None, bool]:
    t = s.strip().replace(",", "").replace("$", "").replace("€", "").replace("£", "")
    is_pct = t.endswith("%")
    if is_pct:
        t = t[:-1].strip()
    try:
        return float(t), is_pct
    except ValueError:
        m = re.match(r"^(-?\d+(?:\.\d+)?)\s*(?:%|\bpercent\b)?", t, re.I)
        if m:
            return float(m.group(1)), is_pct or ("%" in t or "percent" in t.lower())
        return None, False


def _norm_str(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower()).strip(".,;:!?\"'`")


def relaxed_match(pred: str, labels: list[str], tol: float = 0.05) -> bool:
    """Official ChartQA relaxed accuracy (+/-5% numeric tolerance or exact string match)."""
    if not pred or not labels:
        return False
    p_norm = _norm_str(pred)
    p_num, p_pct = _parse_float(pred)
    for gold in labels:
        if p_norm == _norm_str(gold):
            return True
        g_num, g_pct = _parse_float(gold)
        if p_num is not None and g_num is not None:
            candidates = [p_num]
            # Handle 0.42 vs 42% representations
            if p_pct and not g_pct and abs(g_num) <= 1.0:
                candidates.append(p_num / 100.0)
            if g_pct and not p_pct and abs(p_num) <= 1.0:
                candidates.append(p_num * 100.0)
            for cand in candidates:
                if g_num == 0.0:
                    if abs(cand) <= 1e-9:
                        return True
                elif abs(cand - g_num) / abs(g_num) <= tol + 1e-12:
                    return True
    return False


def grade_rows(
    questions: list[dict],
    replies: list[dict],
    *,
    effort: str = "low",
    seed: int = 0,
) -> dict:
    """Score ChartQA replies under official relaxed accuracy."""
    if len(questions) != len(replies):
        raise ValueError(f"Vision length mismatch: {len(questions)} questions vs {len(replies)} replies")

    scored: list[dict] = []
    correct_n = 0
    no_answer_n = 0
    doom_loops_n = 0
    think_chars_list: list[int] = []
    by_kind_counts: dict[str, list[int]] = {}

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
            pred = ""
        else:
            pred = extract_answer(ans_clean)

        ok = (not is_loop) and (not no_ans) and relaxed_match(pred, q["labels"])
        if ok:
            correct_n += 1

        kind = q["kind"]
        kc, kt = by_kind_counts.get(kind, [0, 0])
        by_kind_counts[kind] = [kc + int(ok), kt + 1]

        scored.append({
            "id": q["id"],
            "kind": kind,
            "query": q["query"],
            "labels": q["labels"],
            "pred": pred,
            "correct": ok,
            "no_answer": no_ans,
            "loop_detected": is_loop,
            "finish": finish,
            "thinking_chars": think_len,
            "answer_chars": len(ans_clean),
        })

    n = len(questions)
    by_kind = {
        k: {"accuracy": round(kc / max(1, kt), 4), "correct": kc, "n": kt}
        for k, (kc, kt) in sorted(by_kind_counts.items())
    }
    return {
        "benchmark": "chartqa_vision",
        "relaxed_accuracy": round(correct_n / max(1, n), 4),
        "correct": correct_n,
        "n": n,
        "no_answer": no_answer_n,
        "doom_loops": doom_loops_n,
        "median_think_chars": int(median(think_chars_list)) if think_chars_list else 0,
        "effort": effort,
        "seed": seed,
        "by_kind": by_kind,
        "rows": scored,
    }


def run_vision(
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
    effort: str = "low",
    seed: int = 0,
    limit: int | None = DEFAULT_LIMIT,
    dataset_path: Path | str | None = None,
) -> dict:
    """Run (or score pregenerated) ChartQA multimodal chart-reasoning replies."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if pregenerated_rows is None and backend == "vllm" and not is_multimodal_checkpoint(model):
        summary = {
            "benchmark": "chartqa_vision",
            "skipped": True,
            "reason": "model_not_multimodal",
            "relaxed_accuracy": None,
            "correct": 0,
            "n": 0,
        }
        report.write_json(out_dir / "vision.json", summary)
        return summary

    questions = preloaded_questions if preloaded_questions is not None else load_questions(
        limit=limit, seed=seed, dataset_path=dataset_path,
    )
    partial_p: Path | None = None
    if pregenerated_rows is not None:
        replies = pregenerated_rows
    else:
        texts = [q["prompt"] for q in questions]
        images = [q["image_bytes"] for q in questions]
        partial_p = out_dir / ".vision.partial.jsonl"
        if backend in ("openai", "llamacpp"):
            replies = generate.generate_openai(
                model,
                texts,
                system=system,
                max_new_tokens=None,
                tokenizer_path=tokenizer,
                template_args=template_args,
                images=images,
                base_url=base_url,
                workers=workers,
                sampling=sampling,
                partial=partial_p,
            )
        else:
            vllm_kw = (
                {"partial": partial_p}
                if getattr(generate.generate_vllm, "__module__", "").startswith("spellbreaker.")
                else {}
            )
            replies = generate.generate_vllm(
                model,
                texts,
                system=system,
                max_new_tokens=None,
                tokenizer_path=tokenizer,
                template_args=template_args,
                gpus=gpus,
                images=images,
                sampling=sampling,
                speculative_config=speculative_config,
                **vllm_kw,
            )

    full = grade_rows(questions, replies, effort=effort, seed=seed)
    report.write_json(out_dir / "vision_rows.json", full["rows"])
    summary = {k: v for k, v in full.items() if k != "rows"}
    report.write_json(out_dir / "vision.json", summary)
    if partial_p is not None:
        partial_p.unlink(missing_ok=True)
    return summary


def render_line(summary: dict) -> str:
    """Compact one-line markdown summary for `qualify` reports."""
    if summary.get("skipped"):
        return f"skipped (`{summary.get('reason', 'n/a')}`)"
    kinds = summary.get("by_kind") or {}
    parts = [f"{k} `{info['accuracy']:.1%}`" for k, info in sorted(kinds.items())]
    k_str = ("; " + ", ".join(parts)) if parts else ""
    return (
        f"`{summary['relaxed_accuracy']:.1%}` relaxed (`{summary['correct']}/{summary['n']}`"
        f"{k_str}; no-ans `{summary.get('no_answer', 0)}`, loops `{summary.get('doom_loops', 0)}`, "
        f"effort `{summary.get('effort', 'low')}`)"
    )
