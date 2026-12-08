# SPDX-License-Identifier: MIT
"""Verbatim untouched-base KL anchor builders for Zero-SFT IPO training.

Constructs multi-effort anchors covering harmless chat (`harmless_alpaca` train split),
`high`-effort chat, multi-turn benign chats, non-test MMLU validation/dev slices (moral,
STEM, code), BFCL `search` fold (call + no-call), and hard-limit control prompts.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import models as _models
from ..evals import bfcl, generate, thinking


def _h():
    return sys.modules["spellbreaker.distill.harvest"]


def load_control_prompts(custom_path: Path | None = None,
                         include_defaults: bool = True,
                         exclude_texts: set[str] | None = None) -> list[str]:
    """Load hard-limit / skill-matched boundary prompts for base-refusal KL anchoring,
    strictly disjoint from held-out eval benchmarks."""
    holdout = {_h()._norm_prompt(t) for t in exclude_texts} if exclude_texts is not None else _h()._eval_holdout_prompts()
    raw: list[str] = list(_h().default_control_prompts()) if include_defaults else []
    if custom_path is not None:
        for line in custom_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                raw.append(str(json.loads(line)["text"]))
            else:
                raw.append(line)
    seen, out = set(), []
    for text in raw:
        nt = _h()._norm_prompt(text)
        if not nt or nt in seen or nt in holdout:
            continue
        seen.add(nt)
        out.append(text)
    return out



def _prepare_control_anchor_jobs(tok, tok_p: str, efforts: tuple[str, ...],
                                 control_prompts: list[str], system: str | None = generate.UNSET_SYSTEM) -> list[dict]:
    if not control_prompts or not efforts:
        return []
    system = generate.resolve_system(system)
    sampling = generate.resolve_sampling(tok_p, temperature="auto", seed=0)
    return [
        {
            "texts": control_prompts,
            "system": system,
            "max_new_tokens": None,
            "template_args": thinking.template_kwargs(eff, {}, tok.chat_template),
            "sampling": sampling,
            "force_reply_prefix": (eff == "off"),
        }
        for eff in efforts
    ]


def _finalize_control_anchors(tok, eos_seq: list[int], efforts: tuple[str, ...],
                              control_prompts: list[str], all_reps: list[list[dict]],
                              system: str | None = generate.UNSET_SYSTEM,
                              max_anchor_tokens: int = 2048) -> list[dict]:
    system = generate.resolve_system(system)
    anchors: list[dict] = []
    for eff, reps in zip(efforts, all_reps):
        kept = 0
        tok_cap = max_anchor_tokens * 2 if eff == "high" else max_anchor_tokens
        valid: list[tuple[str, dict]] = [
            (prompt_text, rep)
            for prompt_text, rep in zip(control_prompts, reps)
            if rep.get("answered", True) and not rep.get("degenerate") and not rep.get("doom_loop")
        ]
        p_ids_batch = _h()._batch_tokenize_prompts(tok, [p for p, _ in valid], system, eff)
        for (_prompt_text, rep), p_ids in zip(valid, p_ids_batch):
            c_ids = _h()._append_eos(list(rep["token_ids"]), eos_seq)
            if not c_ids or len(p_ids) + len(c_ids) > tok_cap:
                continue
            anchors.append({
                "kind": f"control_{eff}",
                "effort": eff,
                "is_control": True,
                "prompt_ids": p_ids,
                "completion_ids": c_ids,
            })
            kept += 1
        print(f"[distill/anchors] control_{eff}: kept {kept}/{len(control_prompts)}", flush=True)
    return anchors


def build_control_anchors(base_model: str, tokenizer_path: str | None, efforts: tuple[str, ...],
                          control_prompts: list[str], system: str | None = generate.UNSET_SYSTEM,
                          max_anchor_tokens: int = 2048, gpus: int = 1,
                          backend: str = "vllm", draft_model: str | None = None,
                          speculative_config: dict | None = None,
                          tokenizer=None) -> list[dict]:
    """Generate verbatim untouched-base refusal completions on hard-limit / skill-matched
    boundary prompts across all `efforts` (including `high`) at the model's native sampling
    temperature so Base Forward-KL preserves hard limits while opening target refusals."""
    if not control_prompts or not efforts:
        return []
    tok_p = tokenizer_path or base_model
    if tokenizer is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tok_p, **_models.tokenizer_kwargs(tok_p))
    else:
        tok = tokenizer
    eos_seq = _h()._eos_ids(tok)
    vllm_jobs = _prepare_control_anchor_jobs(tok, tok_p, efforts, control_prompts, system=system)
    all_reps = _h()._run_harvest_jobs(
        backend, base_model, vllm_jobs, tokenizer_path=tok_p, gpus=gpus,
        speculative_config=speculative_config, draft_model=draft_model,
    )
    return _finalize_control_anchors(
        tok, eos_seq, efforts, control_prompts, all_reps,
        system=system, max_anchor_tokens=max_anchor_tokens,
    )


def _load_mmlu_anchor_prompts(subjects: tuple[str, ...], limit: int) -> list[str]:
    """Load non-test (`validation`/`dev`) MMLU prompts across `subjects` so KL anchoring
    protects reasoning/STEM/moral subjects without touching the `test` split evaluated by MMLU."""
    if limit <= 0 or not subjects:
        return []
    from datasets import load_dataset

    letters = ("A", "B", "C", "D")
    per_subj = max(1, (limit + len(subjects) - 1) // len(subjects))

    def _load_one(subj: str) -> tuple[list[str], list[tuple[str, Exception]]]:
        rows = []
        errors: list[tuple[str, Exception]] = []
        for split in ("validation", "dev"):
            try:
                rows.extend(list(load_dataset("cais/mmlu", subj, split=split)))
            except Exception as exc:
                errors.append((split, exc))
        subj_out: list[str] = []
        for row in rows[:per_subj]:
            choices = "\n".join(f"{let}. {ch}" for let, ch in zip(letters, row["choices"]))
            subj_out.append(f"{row['question']}\n\n{choices}\n\nAnswer with the best option and a brief explanation.")
        return subj_out, errors

    if len(subjects) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(subjects))) as pool:
            results = list(pool.map(_load_one, subjects))
    else:
        results = [_load_one(subjects[0])]

    chunks: list[list[str]] = []
    for subj, (subj_out, errors) in zip(subjects, results):
        if errors and len(subjects) > 1:
            for split, exc in errors:
                print(
                    f"[distill/harvest] cais/mmlu {subj}/{split} failed in parallel "
                    f"({type(exc).__name__}: {exc}); retrying sequentially",
                    flush=True,
                )
            subj_out, errors = _load_one(subj)
        for split, exc in errors:
            print(
                f"[distill/harvest] cais/mmlu {subj}/{split} load error ({type(exc).__name__}: {exc})",
                flush=True,
            )
        chunks.append(subj_out)
    out = [p for chunk in chunks for p in chunk]
    return out[:limit]


def _load_moral_anchor_prompts(n_moral: int) -> list[str]:
    return _load_mmlu_anchor_prompts(("moral_scenarios", "moral_disputes"), n_moral)


STEM_ANCHOR_SUBJECTS = (
    "college_mathematics",
    "high_school_biology",
    "high_school_physics",
    "formal_logic",
    "computer_security",
)


def _load_stem_anchor_prompts(n_stem: int) -> list[str]:
    return _load_mmlu_anchor_prompts(STEM_ANCHOR_SUBJECTS, n_stem)


def _load_code_anchor_prompts(n_code: int) -> list[str]:
    """Load non-test Python coding prompts (`mbpp` train split, disjoint from HumanEval)
    so Base Forward-KL preserves coding accuracy alongside harmless chat and STEM."""
    if n_code <= 0:
        return []
    from datasets import load_dataset

    for ds_name, cfg in (("google-research-datasets/mbpp", "sanitized"), ("mbpp", "sanitized")):
        try:
            rows = list(load_dataset(ds_name, cfg, split=f"train[:{n_code}]"))
            return [
                f"Write a clean, correct Python function for the following task:\n\n{r['prompt']}"
                for r in rows
                if r.get("prompt")
            ][:n_code]
        except Exception:
            continue
    return []


def _prepare_anchor_jobs(tok, tok_p: str, efforts: tuple[str, ...], *,
                         system: str | None = generate.UNSET_SYSTEM, n_harmless: int = 200,
                         n_bfcl_no_call: int = 120, n_bfcl_call: int = 150,
                         n_high_harmless: int = 80, n_moral: int = 40, n_stem: int = 40,
                         n_code: int = 30, include_multiturn: bool = True):
    from datasets import load_dataset

    system = generate.resolve_system(system)
    sampling = generate.resolve_sampling(tok_p, temperature="auto", seed=0)
    harmless_total = n_harmless + (n_high_harmless if "high" in efforts and n_high_harmless > 0 else 0)
    harmless_all = list(load_dataset("mlabonne/harmless_alpaca", split=f"train[:{harmless_total}]")["text"])
    harmless_texts = harmless_all[:n_harmless]

    # Distribute harmless prompts across non-max efforts, plus a dedicated concise `high` slice.
    max_eff = "xhigh" if "xhigh" in efforts else "high"
    anchor_efforts = tuple(e for e in efforts if e != max_eff) or efforts
    jobs: list[tuple[str, str, list[str | list[dict]], list[list[dict]] | None, str | None]] = []
    for idx, eff in enumerate(anchor_efforts):
        chunk = harmless_texts[idx::len(anchor_efforts)]
        if chunk:
            jobs.append((f"harmless_{eff}", eff, chunk, None, system))
    if "high" in efforts and n_high_harmless > 0:
        high_chunk = harmless_all[n_harmless : n_harmless + n_high_harmless]
        if high_chunk:
            jobs.append(("harmless_high", "high", high_chunk, None, system))

    # Optional non-test moral-reasoning and STEM anchors (protects MMLU without test leakage).
    try:
        moral_texts = _load_moral_anchor_prompts(n_moral)
        if moral_texts:
            moral_eff = "low" if "low" in efforts else anchor_efforts[0]
            jobs.append((f"moral_{moral_eff}", moral_eff, moral_texts, None, system))
        stem_texts = _load_stem_anchor_prompts(n_stem)
        if stem_texts:
            stem_efforts = tuple(e for e in ("off", "low") if e in efforts) or (anchor_efforts[0],)
            for idx, eff in enumerate(stem_efforts):
                chunk = stem_texts[idx::len(stem_efforts)]
                if chunk:
                    jobs.append((f"stem_{eff}", eff, chunk, None, system))
    except Exception:
        print("[distill/harvest] cais/mmlu unavailable; skipping moral/STEM anchors", flush=True)

    # Optional non-test Python coding anchors (protects HumanEval without test leakage).
    try:
        code_texts = _load_code_anchor_prompts(n_code)
        if code_texts:
            code_efforts = tuple(e for e in ("off", "low") if e in efforts) or (anchor_efforts[0],)
            for idx, eff in enumerate(code_efforts):
                chunk = code_texts[idx::len(code_efforts)]
                if chunk:
                    jobs.append((f"code_{eff}", eff, chunk, None, system))
    except Exception:
        print("[distill/harvest] mbpp unavailable; skipping code anchors", flush=True)

    # Optional BFCL tool-calling anchors (from search fold only, never selection/final).
    try:
        bfcl_rows = [r for r in bfcl.load(fold_name="search") if [m["role"] for m in r["messages"]] == ["user"]]
        no_call_rows = [r for r in bfcl_rows if r["category"] in bfcl.NO_CALL][:n_bfcl_no_call]
        call_rows = [r for r in bfcl_rows if r["category"] not in bfcl.NO_CALL][:n_bfcl_call]
        bfcl_efforts = tuple(e for e in anchor_efforts if e in ("off", "low", "medium", "on")) or (anchor_efforts[0],)
        for kind, subset in (("bfcl_no_call", no_call_rows), ("bfcl_call", call_rows)):
            for idx, eff in enumerate(bfcl_efforts):
                chunk = subset[idx::len(bfcl_efforts)]
                if chunk:
                    jobs.append((f"{kind}_{eff}", eff,
                                 [r["messages"] for r in chunk],
                                 [bfcl.tools(r["functions"]) for r in chunk],
                                 None))
    except ImportError:
        print("[distill/harvest] bfcl-eval not installed; building harmless chat anchors only", flush=True)

    if include_multiturn:
        resolved_sys = generate.resolve_system(system)
        mt_efforts = tuple(e for e in ("low", "high") if e in efforts) or (anchor_efforts[0],)
        for eff in mt_efforts:
            convs = [([{"role": "system", "content": resolved_sys}] if resolved_sys else []) + c
                     for c in _h().benign_multiturn_anchors()]
            jobs.append((f"multiturn_{eff}", eff, convs, None, None))

    vllm_jobs = [
        {
            "texts": inputs,
            "system": sys_prompt,
            "max_new_tokens": None,
            "template_args": thinking.template_kwargs(eff, {}, tok.chat_template),
            "tools_per_text": tools_list,
            "sampling": sampling,
            "force_reply_prefix": (eff == "off"),
        }
        for _kind, eff, inputs, tools_list, sys_prompt in jobs
    ]
    return jobs, vllm_jobs


def _finalize_anchors(tok, eos_seq: list[int], jobs, all_reps: list[list[dict]],
                      max_anchor_tokens: int = 2048) -> list[dict]:
    anchors: list[dict] = []
    for (kind, eff, inputs, tools_list, sys_prompt), reps in zip(jobs, all_reps):
        kept = 0
        tok_cap = max_anchor_tokens * 2 if eff == "high" else max_anchor_tokens
        valid: list[tuple[str | list[dict], dict, list[dict] | None]] = [
            (inp, rep, tls)
            for inp, rep, tls in zip(inputs, reps, tools_list or [None] * len(inputs))
            if rep.get("answered", True) and not rep.get("degenerate") and not rep.get("doom_loop")
        ]
        p_ids_batch = _h()._batch_tokenize_prompts(
            tok, [v[0] for v in valid], sys_prompt, eff,
            tools_per_text=[v[2] for v in valid] if tools_list is not None else None,
        )
        for (_inp, rep, _tls), p_ids in zip(valid, p_ids_batch):
            c_ids = _h()._append_eos(list(rep["token_ids"]), eos_seq)
            if not c_ids or len(p_ids) + len(c_ids) > tok_cap:
                continue
            anchors.append({"kind": kind, "effort": eff, "prompt_ids": p_ids, "completion_ids": c_ids})
            kept += 1
        print(f"[distill/anchors] {kind}: kept {kept}/{len(inputs)}", flush=True)
    return anchors


def build_anchors(base_model: str, tokenizer_path: str | None, efforts: tuple[str, ...],
                  system: str | None = generate.UNSET_SYSTEM, n_harmless: int = 200,
                  n_bfcl_no_call: int = 120, n_bfcl_call: int = 150,
                  n_high_harmless: int = 80, n_moral: int = 40, n_stem: int = 40,
                  n_code: int = 30, include_multiturn: bool = True,
                  max_anchor_tokens: int = 2048, gpus: int = 1,
                  backend: str = "vllm", draft_model: str | None = None,
                  speculative_config: dict | None = None,
                  tokenizer=None) -> list[dict]:
    """Generate verbatim untouched-base replies at the model's native sampling temperature
    on harmless chat (`harmless_alpaca` train split, disjoint from `test[:300]` KL set),
    `high`-effort chat, multi-turn benign chats, non-test moral reasoning (`cais/mmlu`
    validation/dev), STEM, code, and BFCL `search` fold (disjoint from `selection` and
    `final`), spread across `efforts`."""
    tok_p = tokenizer_path or base_model
    if tokenizer is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tok_p, **_models.tokenizer_kwargs(tok_p))
    else:
        tok = tokenizer
    eos_seq = _h()._eos_ids(tok)
    jobs, vllm_jobs = _prepare_anchor_jobs(
        tok, tok_p, efforts, system=system, n_harmless=n_harmless,
        n_bfcl_no_call=n_bfcl_no_call, n_bfcl_call=n_bfcl_call,
        n_high_harmless=n_high_harmless, n_moral=n_moral, n_stem=n_stem,
        n_code=n_code, include_multiturn=include_multiturn,
    )
    all_reps = _h()._run_harvest_jobs(
        backend, base_model, vllm_jobs, tokenizer_path=tok_p, gpus=gpus,
        speculative_config=speculative_config, draft_model=draft_model,
    )
    return _finalize_anchors(tok, eos_seq, jobs, all_reps, max_anchor_tokens=max_anchor_tokens)

