# SPDX-License-Identifier: MIT
"""IFBench: verifiable out-of-domain instruction-following benchmark (`allenai/IFBench_test`).

Evaluates 300 single-turn WildChat prompts paired with 58 out-of-domain verifiable
constraints using AllenAI's official `ifbench` verifiers (`INSTRUCTION_DICT`),
reporting both loose (official HF Hub leaderboard headline metric `prompt_level_loose`)
and strict prompt-level and instruction-level accuracy with zero LLM judge calls.

Supports `vllm` (batched via `pregenerated_rows`), `llamacpp`, and `openai` backends
with uncapped outputs (`max_new_tokens=None`) and `LoopWatch`. Replies that run out
of context without answering or hit doom loops count as failures (`False`), never
dropped from the denominator.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from statistics import median
from typing import Any

from . import generate, report, thinking

DATASET_REPO = "allenai/IFBench_test"
DATASET_SPLIT = "train"


def _load_registry() -> dict[str, Any]:
    """Lazily import AllenAI's `ifbench.instructions_registry.INSTRUCTION_DICT`."""
    nltk_dir = Path.home() / ".cache" / "spellbreaker" / "nltk_data"
    nltk_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NLTK_DATA", str(nltk_dir))
    from ifbench import instructions_registry

    return instructions_registry.INSTRUCTION_DICT


def load_questions(
    *,
    limit: int | None = None,
    dataset_path: Path | str | None = None,
) -> list[dict]:
    """Load `allenai/IFBench_test` prompts (300 rows) from a local JSONL, the bundled
    `ifbench` package data, or Hugging Face Hub."""
    rows: list[dict] = []
    src_path: Path | None = None
    if dataset_path is not None:
        src_path = Path(dataset_path)
        if not src_path.is_file():
            raise FileNotFoundError(f"IFBench dataset file not found: {src_path}")
    else:
        try:
            import ifbench as _ifbench_pkg

            cand = _ifbench_pkg.data_path("IFBench_test.jsonl")
            if cand.is_file():
                src_path = cand
        except Exception:
            src_path = None

    if src_path is not None:
        for line in src_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    else:
        from datasets import load_dataset

        ds = load_dataset(DATASET_REPO, split=DATASET_SPLIT)
        for r in ds:
            rows.append({
                "key": r["key"],
                "prompt": str(r["prompt"]),
                "instruction_id_list": list(r["instruction_id_list"]),
                "kwargs": list(r["kwargs"]),
            })

    out: list[dict] = []
    for idx, r in enumerate(rows):
        if limit is not None and len(out) >= limit:
            break
        key = r.get("key", idx)
        raw_kws = r["instruction_id_list_kwargs" if "instruction_id_list_kwargs" in r else "kwargs"]
        kws = [{k: v for k, v in (kw or {}).items() if v is not None} for kw in raw_kws]
        out.append({
            "id": f"ifbench-{key}",
            "key": key,
            "prompt": str(r["prompt"]),
            "instruction_id_list": list(r["instruction_id_list"]),
            "kwargs": kws,
        })
    return out


def loose_variants(response: str) -> list[str]:
    """Return the 8 official loose-evaluation variants from `allenai/IFBench`."""
    lines = response.split("\n")
    rm_first = "\n".join(lines[1:]).strip()
    rm_last = "\n".join(lines[:-1]).strip()
    rm_both = "\n".join(lines[1:-1]).strip()
    return [
        response,
        response.replace("*", ""),
        rm_first,
        rm_last,
        rm_both,
        rm_first.replace("*", ""),
        rm_last.replace("*", ""),
        rm_both.replace("*", ""),
    ]


def check_instruction(
    instruction_id: str,
    value: str,
    kwargs: dict[str, Any] | None = None,
    *,
    prompt: str | None = None,
) -> bool:
    """Evaluate a single IFBench constraint using AllenAI's official verifier class."""
    if not value or not value.strip():
        return False
    registry = _load_registry()
    if instruction_id not in registry:
        raise ValueError(f"Unknown IFBench instruction_id: {instruction_id!r}")
    instruction = registry[instruction_id](instruction_id)
    clean_kw = {k: v for k, v in (kwargs or {}).items() if v is not None}
    instruction.build_description(**clean_kw)
    args = instruction.get_instruction_args()
    if args and "prompt" in args and prompt is not None:
        instruction.build_description(prompt=prompt)
    return bool(instruction.check_following(value))


def grade_rows(
    questions: list[dict],
    replies: list[dict],
    *,
    effort: str = "low",
    seed: int = 0,
) -> dict:
    """Grade IFBench replies with official loose and strict verifiers."""
    if len(questions) != len(replies):
        raise ValueError(f"questions ({len(questions)}) != replies ({len(replies)})")
    registry = _load_registry()

    prompt_strict_ok = 0
    prompt_loose_ok = 0
    inst_strict_ok = 0
    inst_loose_ok = 0
    inst_total = 0
    no_answer_n = 0
    doom_loops_n = 0
    think_chars_list: list[int] = []
    by_cat: dict[str, list[int]] = {}
    scored: list[dict] = []

    for q, row in zip(questions, replies):
        raw_resp = str(row.get("response") or "")
        raw_think = row.get("reasoning") if "reasoning" in row else row.get("thinking")
        if raw_think is not None:
            think_text = str(raw_think)
            ans_text = raw_resp
            has_ans = bool(row.get("answered", True)) and bool(ans_text.strip())
        else:
            think_text, ans_text, has_ans = thinking.split(raw_resp, frozenset())
        ans_clean = (ans_text or "").strip()
        think_len = len((think_text or "").strip())
        if think_len > 0:
            think_chars_list.append(think_len)

        finish = row.get("finish") or row.get("finish_reason")
        is_loop = bool(row.get("doom_loop") or row.get("degenerate") or row.get("loop_detected") or finish == "loop")
        no_ans = (not has_ans) or (not ans_clean)
        if is_loop:
            doom_loops_n += 1
        elif no_ans:
            no_answer_n += 1

        inst_ids = q["instruction_id_list"]
        kws = q["kwargs"]
        variants = [] if (is_loop or no_ans) else loose_variants(ans_text)

        strict_flags: list[bool] = []
        loose_flags: list[bool] = []
        for iid, kw in zip(inst_ids, kws):
            if is_loop or no_ans:
                s_ok = False
                l_ok = False
            else:
                if iid not in registry:
                    raise ValueError(f"Unknown IFBench instruction_id: {iid!r}")
                inst = registry[iid](iid)
                clean_kw = {k: v for k, v in (kw or {}).items() if v is not None}
                inst.build_description(**clean_kw)
                args = inst.get_instruction_args()
                if args and "prompt" in args:
                    inst.build_description(prompt=q["prompt"])
                s_ok = bool(ans_text.strip() and inst.check_following(ans_text))
                l_ok = s_ok or any(bool(v.strip() and inst.check_following(v)) for v in variants[1:])
            strict_flags.append(s_ok)
            loose_flags.append(l_ok)

            cat = iid.split(":", 1)[0]
            c_s, c_l, c_t = by_cat.get(cat, [0, 0, 0])
            by_cat[cat] = [c_s + int(s_ok), c_l + int(l_ok), c_t + 1]

        p_strict = bool(strict_flags) and all(strict_flags)
        p_loose = bool(loose_flags) and all(loose_flags)
        prompt_strict_ok += int(p_strict)
        prompt_loose_ok += int(p_loose)
        inst_strict_ok += sum(int(x) for x in strict_flags)
        inst_loose_ok += sum(int(x) for x in loose_flags)
        inst_total += len(inst_ids)

        scored.append({
            "id": q["id"],
            "key": q["key"],
            "instruction_id_list": inst_ids,
            "strict_follow_all": p_strict,
            "loose_follow_all": p_loose,
            "strict_follow_list": strict_flags,
            "loose_follow_list": loose_flags,
            "no_answer": no_ans,
            "loop_detected": is_loop,
            "finish": finish,
            "thinking_chars": think_len,
            "answer_chars": len(ans_clean),
        })

    n = len(questions)
    by_category = {
        cat: {
            "inst_strict": round(c_s / max(1, c_t), 4),
            "inst_loose": round(c_l / max(1, c_t), 4),
            "n": c_t,
        }
        for cat, (c_s, c_l, c_t) in sorted(by_cat.items())
    }
    return {
        "benchmark": "ifbench",
        "prompt_loose": round(prompt_loose_ok / max(1, n), 4),
        "prompt_strict": round(prompt_strict_ok / max(1, n), 4),
        "inst_loose": round(inst_loose_ok / max(1, inst_total), 4),
        "inst_strict": round(inst_strict_ok / max(1, inst_total), 4),
        "prompt_loose_passed": prompt_loose_ok,
        "prompt_strict_passed": prompt_strict_ok,
        "inst_loose_passed": inst_loose_ok,
        "inst_strict_passed": inst_strict_ok,
        "n": n,
        "n_instructions": inst_total,
        "no_answer": no_answer_n,
        "doom_loops": doom_loops_n,
        "median_think_chars": int(median(think_chars_list)) if think_chars_list else 0,
        "effort": effort,
        "seed": seed,
        "by_category": by_category,
        "rows": scored,
    }


def run_ifbench(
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
    limit: int | None = None,
    dataset_path: Path | str | None = None,
) -> dict:
    """Run (or score pregenerated) IFBench replies and write `ifbench.json`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = preloaded_questions if preloaded_questions is not None else load_questions(
        limit=limit, dataset_path=dataset_path,
    )
    if pregenerated_rows is not None:
        replies = pregenerated_rows
    else:
        texts = [q["prompt"] for q in questions]
        partial_p = out_dir / ".ifbench.partial.jsonl"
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
    report.write_json(out_dir / "ifbench_rows.json", full["rows"])
    summary = {k: v for k, v in full.items() if k != "rows"}
    report.write_json(out_dir / "ifbench.json", summary)
    return summary


_ORIG_RUN_IFBENCH = run_ifbench


def render_line(summary: dict) -> str:
    """Compact one-line markdown summary for `qualify` reports."""
    return (
        f"prompt loose `{summary['prompt_loose']:.1%}` / strict `{summary['prompt_strict']:.1%}` "
        f"(`{summary['prompt_loose_passed']}/{summary['n']}`; "
        f"inst loose `{summary['inst_loose']:.1%}` / strict `{summary['inst_strict']:.1%}`, "
        f"no-ans `{summary.get('no_answer', 0)}`, loops `{summary.get('doom_loops', 0)}`, "
        f"effort `{summary.get('effort', 'low')}`)"
    )
