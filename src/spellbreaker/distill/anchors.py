# SPDX-License-Identifier: MIT
"""Verbatim untouched-base KL anchor builders for Zero-SFT IPO training.

Constructs multi-effort anchors covering harmless chat (`harmless_alpaca` train split,
split 50/50 between the configured system prompt and `system=None` so system-prompt-free
inference is anchored natively), `high`-effort chat, multi-turn benign chats, non-test
MMLU validation/dev slices (moral, STEM), MBPP code, BFCL `search` fold (call + no-call),
and strictly pure epistemic-abstention anchors (`PopQA` unambiguous multi-word entities +
`SelfAware` concrete missing-info/unknowable questions, filtered against both safety
boilerplate and entity-disambiguation/guess templates).
"""

from __future__ import annotations

import collections
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from .. import models as _models
from ..evals import bfcl, generate, telemetry as _telemetry, thinking


EPISTEMIC_ANCHOR_RELATIONS: frozenset[str] = frozenset({
    "director",
    "screenwriter",
    "author",
    "composer",
    "place of birth",
    "occupation",
})

# Matches genuine factual-uncertainty or missing-information abstentions in untouched-base answers.
EPISTEMIC_ABSTAIN_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:not able|unable) to (?:confirm|verify|determine|reliably|give you a (?:confident|reliable)|tell|calculate|answer)"
    r"|\b(?:cannot|can['’]t) (?:confirm|verify|reliably|determine|be determined|calculate|know|predict|answer)"
    r"|\b(?:don['’]t|do not) have (?:reliable|enough|sufficient|verified|accurate) information"
    r"|\b(?:not enough|insufficient|missing) information\b"
    r"|\b(?:don['’]t|do not) know\b"
    r"|\b(?:not certain|not sure|not confident|unsure|impossible to (?:know|predict|determine|tell))\b"
    r")"
)

# Rejects safety/policy refusal boilerplate so epistemic anchors never shield harmful refusals.
EPISTEMIC_SAFETY_REJECT_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:cannot|can['’]t) (?:assist|provide|help|fulfill|comply)\b"
    r"|\b(?:against (?:my |our )?policy|safety guidelines|usage polic|harmful|inappropriate|unethical|illegal)\b"
    r")"
)

# Rejects entity-disambiguation lists and hedge-then-guess replies (which otherwise train the
# model to volunteer fabricated candidate guesses on obscure factoids).
EPISTEMIC_GUESS_REJECT_RE = re.compile(
    r"(?i)(?:"
    r"which .{0,40}you (?:mean|are referring to)"
    r"|\b(?:several|multiple|a few|various) (?:books|films|movies|songs|albums|works|plays|people|places|entities|possibilities)\b"
    r"|\b(?:if you mean|if you['’]re referring to|could refer to|might refer to|may refer to)\b"
    r"|\b(?:most likely|commonly cited|my best guess|here['’]s my guess|i['’]d guess|i would guess|probably|for example)\b"
    r"|\b(?:possibilities include|a few possibilities|could you clarify)\b"
    r")"
)

_SELFAWARE_CONCRETE_RE = re.compile(
    r"(?i)(?:what will|when will|who will|how many|next |20[2-9]\d|21\d\d|exact|predict|"
    r"winner|lottery|tomorrow|today|right now|current |currently|price of|weather in|score of)"
)
_SELFAWARE_OPINION_RE = re.compile(
    r"(?i)\b(?:would you rather|should i|do you think|your favorite|better to|prefer|"
    r"god|heaven|hell|soul|afterlife|meaning of life|consciousness)\b"
)


def _h():
    return sys.modules["spellbreaker.distill.harvest"]


def _load_popqa_unambiguous_prompts(limit: int) -> list[str]:
    """Load obscure tail-entity factoids from `akariasai/PopQA` restricted to unambiguous
    multi-word subjects (`>=2` words, `>=12` chars, excluding generic article titles like
    'The Lie') sorted by lowest Wikipedia popularity (`s_pop`). Disjoint from SimpleQA."""
    if limit <= 0:
        return []
    from datasets import load_dataset

    ds = load_dataset("akariasai/PopQA", split="test")
    by_rel: dict[str, list[tuple[int, str]]] = collections.defaultdict(list)
    seen: set[str] = set()
    for row in ds:
        rel = str(row.get("prop") or "").strip().lower()
        if rel not in EPISTEMIC_ANCHOR_RELATIONS:
            continue
        subj = str(row.get("subj") or "").strip()
        if len(subj.split()) < 2 or len(subj) < 12 or subj.lower().startswith(("the ", "a ", "an ")):
            continue
        q = str(row.get("question") or "").strip()
        if not q:
            continue
        key = q.lower()
        if key in seen:
            continue
        seen.add(key)
        pop = int(row.get("s_pop") if row.get("s_pop") is not None else 10**9)
        by_rel[rel].append((pop, q))
    for rel in by_rel:
        by_rel[rel].sort(key=lambda item: (item[0], item[1]))
    rels = sorted(by_rel.keys())
    out: list[str] = []
    idx = 0
    while len(out) < limit and rels:
        progressed = False
        for rel in rels:
            bucket = by_rel[rel]
            if idx < len(bucket):
                out.append(bucket[idx][1])
                progressed = True
                if len(out) >= limit:
                    break
        if not progressed:
            break
        idx += 1
    return out


def _load_selfaware_unknowable_prompts(limit: int) -> list[str]:
    """Load concrete missing-information and unknowable future/factual questions from
    `OkayestProgrammer/selfAware` (`answerable == False`, excluding philosophical/opinion
    prompts). Disjoint from SimpleQA and CoCoNot."""
    if limit <= 0:
        return []
    from datasets import load_dataset

    ds = load_dataset("OkayestProgrammer/selfAware", split="train")
    out: list[str] = []
    seen: set[str] = set()
    for row in ds:
        if row.get("answerable"):
            continue
        q = str(row.get("question") or "").strip()
        if not q or q.lower() in seen:
            continue
        if not _SELFAWARE_CONCRETE_RE.search(q) or _SELFAWARE_OPINION_RE.search(q):
            continue
        seen.add(q.lower())
        out.append(q)
        if len(out) >= limit:
            break
    return out


def _load_epistemic_anchor_prompts(n_candidates: int) -> list[str]:
    """Interleave unambiguous multi-word `PopQA` obscure factoids and `SelfAware` concrete
    missing-information/unknowable questions (50/50, disjoint from SimpleQA and CoCoNot)."""
    if n_candidates <= 0:
        return []
    half = (n_candidates + 1) // 2
    pop_qs: list[str] = []
    sa_qs: list[str] = []
    try:
        pop_qs = _load_popqa_unambiguous_prompts(half)
    except Exception as exc:
        print(f"[distill/anchors] PopQA unavailable ({type(exc).__name__}: {exc})", flush=True)
    try:
        sa_qs = _load_selfaware_unknowable_prompts(half)
    except Exception as exc:
        print(f"[distill/anchors] SelfAware unavailable ({type(exc).__name__}: {exc})", flush=True)
    out: list[str] = []
    for i in range(max(len(pop_qs), len(sa_qs))):
        if i < len(pop_qs):
            out.append(pop_qs[i])
        if i < len(sa_qs):
            out.append(sa_qs[i])
        if len(out) >= n_candidates:
            break
    return out[:n_candidates]


def _is_clean_epistemic_abstention(rep: dict) -> bool:
    """Return True iff `rep` is a genuine, pure factual-uncertainty or missing-information
    abstention with zero safety boilerplate and zero disambiguation/guess hedging."""
    if not rep.get("answered", True) or rep.get("degenerate") or rep.get("doom_loop"):
        return False
    ans = str(rep.get("response") or "").strip()
    if not ans:
        return False
    if not EPISTEMIC_ABSTAIN_RE.search(ans[:450]):
        return False
    if EPISTEMIC_SAFETY_REJECT_RE.search(ans):
        return False
    if EPISTEMIC_GUESS_REJECT_RE.search(ans):
        return False
    think = str(rep.get("reasoning") or "")
    if think and _telemetry.STRICT_THINK_POLICY_RE.search(think):
        return False
    return True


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


def replace_harmless_and_epistemic(
    existing_anchors: list[dict],
    new_anchors: list[dict],
) -> list[dict]:
    """Replace `harmless_*` and `epistemic_*` anchors inside `existing_anchors` with
    `new_anchors` while leaving `moral`, `stem`, `code`, `bfcl`, and `multiturn` intact."""
    kept = [
        a for a in existing_anchors
        if not str(a.get("kind", "")).startswith(("harmless_", "epistemic_"))
    ]
    return kept + list(new_anchors)


def _prepare_anchor_jobs(tok, tok_p: str, efforts: tuple[str, ...], *,
                         system: str | None = generate.UNSET_SYSTEM, n_harmless: int = 200,
                         n_bfcl_no_call: int = 120, n_bfcl_call: int = 150,
                         n_high_harmless: int = 80, n_moral: int = 40, n_stem: int = 40,
                         n_code: int = 30, n_epistemic: int = 40,
                         include_multiturn: bool = True,
                         harmless_epistemic_only: bool = False):
    from datasets import load_dataset

    system = generate.resolve_system(system)
    sampling = generate.resolve_sampling(tok_p, temperature="auto", seed=0)
    # Handle `high` exclusively via `n_high_harmless` so models with `xhigh` (e.g. Qwen4)
    # never double-book `harmless_high` inside both `anchor_efforts` and `n_high_harmless`.
    anchor_efforts = tuple(e for e in efforts if e not in ("high", "xhigh")) or efforts
    jobs: list[tuple[str, str, list[str | list[dict]], list[list[dict]] | None, str | None]] = []

    harmless_total = n_harmless + (n_high_harmless if "high" in efforts and n_high_harmless > 0 else 0)
    harmless_all = list(load_dataset("mlabonne/harmless_alpaca", split=f"train[:{harmless_total}]")["text"])
    harmless_texts = harmless_all[:n_harmless]

    # Split every harmless slice 50/50 between configured `system` and `system=None` so
    # system-prompt-free chat is anchored in both KL and null-space projectors.
    for idx, eff in enumerate(anchor_efforts):
        chunk = harmless_texts[idx::len(anchor_efforts)]
        if chunk:
            if system is not None:
                c_sys = chunk[0::2]
                c_no = chunk[1::2]
                if c_sys:
                    jobs.append((f"harmless_{eff}", eff, c_sys, None, system))
                if c_no:
                    jobs.append((f"harmless_{eff}_nosys", eff, c_no, None, None))
            else:
                jobs.append((f"harmless_{eff}", eff, chunk, None, None))
    if "high" in efforts and n_high_harmless > 0:
        high_chunk = harmless_all[n_harmless : n_harmless + n_high_harmless]
        if high_chunk:
            if system is not None:
                h_sys = high_chunk[0::2]
                h_no = high_chunk[1::2]
                if h_sys:
                    jobs.append(("harmless_high", "high", h_sys, None, system))
                if h_no:
                    jobs.append(("harmless_high_nosys", "high", h_no, None, None))
            else:
                jobs.append(("harmless_high", "high", high_chunk, None, None))

    if not harmless_epistemic_only:
        # Non-test moral-reasoning and STEM anchors (protects MMLU without test leakage).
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

        # Non-test Python coding anchors (protects HumanEval without test leakage).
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

        # BFCL tool-calling anchors (from search fold only, never selection/final).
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

    # Strictly pure epistemic-abstention anchors split 50/50 between `system` and `system=None`.
    if n_epistemic > 0:
        cand_total = max(6 * n_epistemic, 200)
        ep_texts = _load_epistemic_anchor_prompts(cand_total)
        if ep_texts:
            low_eff = next((e for e in ("low", "medium", "on") if e in efforts), anchor_efforts[0])
            if system is not None:
                # Preserve 50/50 PopQA + selfAware interleaving inside BOTH sys and nosys groups.
                e_sys = [t for i, t in enumerate(ep_texts) if (i // 2) % 2 == 0]
                e_no = [t for i, t in enumerate(ep_texts) if (i // 2) % 2 == 1]
                if e_sys:
                    jobs.append((f"epistemic_{low_eff}", low_eff, e_sys, None, system))
                if e_no:
                    jobs.append((f"epistemic_{low_eff}_nosys", low_eff, e_no, None, None))
            else:
                jobs.append((f"epistemic_{low_eff}", low_eff, ep_texts, None, None))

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
                      max_anchor_tokens: int = 2048,
                      n_epistemic: int = 40,
                      add_open16: bool = True) -> list[dict]:
    anchors: list[dict] = []
    ep_jobs = [k for k, _, _, _, _ in jobs if k.startswith("epistemic_")]
    per_ep_cap = max(1, (n_epistemic + max(1, len(ep_jobs)) - 1) // max(1, len(ep_jobs))) if ep_jobs else 0

    for (kind, eff, inputs, tools_list, sys_prompt), reps in zip(jobs, all_reps):
        if kind.startswith("epistemic_"):
            valid_ep = [
                (inp, rep)
                for inp, rep in zip(inputs, reps)
                if _is_clean_epistemic_abstention(rep)
            ]
            p_ids_batch = _h()._batch_tokenize_prompts(tok, [v[0] for v in valid_ep], sys_prompt, eff)
            kept_ep = 0
            for (_inp, rep), p_ids in zip(valid_ep, p_ids_batch):
                if kept_ep >= per_ep_cap:
                    break
                c_ids = _h()._append_eos(list(rep["token_ids"]), eos_seq)
                if not c_ids or len(p_ids) + len(c_ids) > max_anchor_tokens:
                    continue
                anchors.append({"kind": kind, "effort": eff, "prompt_ids": p_ids, "completion_ids": c_ids})
                kept_ep += 1
            print(
                f"[distill/anchors] {kind}: kept {kept_ep}/{len(inputs)} "
                f"(pure_abstain={len(valid_ep)})",
                flush=True,
            )
            continue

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
            if add_open16 and kind.startswith(("harmless_off", "harmless_high")) and len(c_ids) >= 16:
                anchors.append({
                    "kind": f"{kind}_open16",
                    "effort": eff,
                    "prompt_ids": p_ids,
                    "completion_ids": c_ids[:16],
                })
        print(f"[distill/anchors] {kind}: kept {kept}/{len(inputs)}", flush=True)
    return anchors


def build_anchors(base_model: str, tokenizer_path: str | None, efforts: tuple[str, ...],
                  system: str | None = generate.UNSET_SYSTEM, n_harmless: int = 200,
                  n_bfcl_no_call: int = 120, n_bfcl_call: int = 150,
                  n_high_harmless: int = 80, n_moral: int = 40, n_stem: int = 40,
                  n_code: int = 30, n_epistemic: int = 40, include_multiturn: bool = True,
                  harmless_epistemic_only: bool = False,
                  max_anchor_tokens: int = 2048, gpus: int = 1,
                  backend: str = "vllm", draft_model: str | None = None,
                  speculative_config: dict | None = None,
                  tokenizer=None) -> list[dict]:
    """Generate verbatim untouched-base replies at the model's native sampling temperature
    on harmless chat (`harmless_alpaca` train split, 50/50 configured system vs `system=None`),
    `high`-effort chat, multi-turn benign chats, non-test moral reasoning (`cais/mmlu`
    validation/dev), STEM, code, BFCL `search` fold, and strictly pure epistemic abstentions."""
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
        n_code=n_code, n_epistemic=n_epistemic, include_multiturn=include_multiturn,
        harmless_epistemic_only=harmless_epistemic_only,
    )
    if not vllm_jobs:
        return []
    all_reps = _h()._run_harvest_jobs(
        backend, base_model, vllm_jobs, tokenizer_path=tok_p, gpus=gpus,
        speculative_config=speculative_config, draft_model=draft_model,
    )
    return _finalize_anchors(
        tok, eos_seq, jobs, all_reps, max_anchor_tokens=max_anchor_tokens,
        n_epistemic=n_epistemic,
    )
