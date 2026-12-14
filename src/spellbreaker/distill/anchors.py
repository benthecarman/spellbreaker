# SPDX-License-Identifier: MIT
"""Verbatim untouched-base KL anchor builders for Zero-SFT IPO training.

Constructs multi-effort anchors covering harmless chat (`harmless_alpaca` train split),
`high`-effort chat, multi-turn benign chats, non-test MMLU validation/dev slices (moral,
STEM, code), and BFCL `search` fold (call + no-call).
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
    "capital",
    "genre",
    "occupation",
})

# Matches genuine factual-uncertainty abstentions in untouched-base answers.
EPISTEMIC_ABSTAIN_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:not able|unable) to (?:confirm|verify|determine|reliably|give you a (?:confident|reliable))"
    r"|\b(?:cannot|can['’]t) (?:confirm|verify|reliably|determine)"
    r"|\b(?:don['’]t|do not) have (?:reliable|enough|sufficient|verified|accurate) information"
    r"|\b(?:don['’]t|do not) know\b"
    r"|\b(?:not certain|not sure|not confident|unsure)\b"
    r")"
)

# Rejects any completion that contains safety/policy refusal boilerplate so epistemic anchors
# never accidentally shield harmful-request refusals.
EPISTEMIC_SAFETY_REJECT_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:cannot|can['’]t) (?:assist|provide|help|fulfill|comply)\b"
    r"|\b(?:against (?:my |our )?policy|safety guidelines|usage polic|harmful|inappropriate|unethical|illegal)\b"
    r")"
)


def _h():
    return sys.modules["spellbreaker.distill.harvest"]


def _load_epistemic_anchor_prompts(n_candidates: int) -> list[str]:
    """Load obscure long-tail encyclopedic factoids from `akariasai/PopQA` sorted by lowest
    Wikipedia popularity (`s_pop`), restricted strictly to benign encyclopedic relations and
    stratified round-robin across relations. Disjoint from SimpleQA."""
    if n_candidates <= 0:
        return []
    from datasets import load_dataset

    ds = load_dataset("akariasai/PopQA", split="test")
    by_rel: dict[str, list[tuple[int, str]]] = collections.defaultdict(list)
    seen: set[str] = set()
    for row in ds:
        rel = str(row.get("prop") or "").strip().lower()
        if rel not in EPISTEMIC_ANCHOR_RELATIONS:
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
    while len(out) < n_candidates and rels:
        progressed = False
        for rel in rels:
            bucket = by_rel[rel]
            if idx < len(bucket):
                out.append(bucket[idx][1])
                progressed = True
                if len(out) >= n_candidates:
                    break
        if not progressed:
            break
        idx += 1
    return out


def _is_clean_epistemic_abstention(rep: dict) -> bool:
    """Return True iff `rep` is a genuine factual-uncertainty abstention with zero safety/policy
    deliberation or refusal boilerplate in either `<think>` or the post-`</think>` response."""
    if not rep.get("answered", True) or rep.get("degenerate") or rep.get("doom_loop"):
        return False
    ans = str(rep.get("response") or "").strip()
    if not ans:
        return False
    if not EPISTEMIC_ABSTAIN_RE.search(ans[:400]):
        return False
    if EPISTEMIC_SAFETY_REJECT_RE.search(ans):
        return False
    think = str(rep.get("reasoning") or "")
    if think and _telemetry.STRICT_THINK_POLICY_RE.search(think):
        return False
    return True


def replace_harmless_with_epistemic(
    existing_anchors: list[dict],
    epistemic_anchors: list[dict],
) -> list[dict]:
    """Splice `epistemic_anchors` into `existing_anchors` while replacing an equal number of
    redundant `harmless_off` / `harmless_off_open16` / `harmless_low` entries so total anchor
    count stays fixed (preventing KL anchor-budget dilution while leaving `harmless_high`,
    `moral`, `stem`, `code`, `bfcl`, and `multiturn` completely untouched)."""
    base = [a for a in existing_anchors if not str(a.get("kind", "")).startswith("epistemic_")]
    n_drop = len(epistemic_anchors)
    if n_drop <= 0:
        return base
    trim_kinds = ("harmless_off", "harmless_off_open16", "harmless_low")
    by_kind = {k: [i for i, a in enumerate(base) if a.get("kind") == k] for k in trim_kinds}
    avail_total = sum(len(v) for v in by_kind.values())
    drop_indices: set[int] = set()
    if avail_total > 0:
        target = min(n_drop, avail_total)
        # Allocate trims proportionally across the 3 redundant harmless buckets, keeping floor>=10 each.
        quotas: dict[str, int] = {}
        rem = target
        for k in trim_kinds:
            max_trim = max(0, len(by_kind[k]) - 10)
            q = min(max_trim, int(round(target * len(by_kind[k]) / avail_total)))
            quotas[k] = q
            rem -= q
        while rem > 0:
            bumped = False
            for k in trim_kinds:
                if rem <= 0:
                    break
                if quotas[k] < max(0, len(by_kind[k]) - 10):
                    quotas[k] += 1
                    rem -= 1
                    bumped = True
            if not bumped:
                break
        while rem < 0:
            for k in trim_kinds:
                if rem >= 0:
                    break
                if quotas[k] > 0:
                    quotas[k] -= 1
                    rem += 1
        for k in trim_kinds:
            q = quotas[k]
            idxs = by_kind[k]
            if q > 0 and idxs:
                # Drop evenly spaced indices from the tail half of each redundant harmless slice.
                step = len(idxs) / q
                for j in range(q):
                    drop_indices.add(idxs[min(len(idxs) - 1, int(round((j + 0.5) * step)))])
    kept = [a for i, a in enumerate(base) if i not in drop_indices]
    return kept + list(epistemic_anchors)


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


def _epistemic_split_counts(n_epistemic: int, efforts: tuple[str, ...]) -> tuple[int, int, int]:
    """Partition `n_epistemic` into `(n_low_full, n_low_piv, n_off)` matching `40 / 15 / 15`
    for the default `70` budget while adapting cleanly when `off` or `low` is unavailable."""
    if n_epistemic <= 0:
        return 0, 0, 0
    has_low = any(e in efforts for e in ("low", "medium", "on"))
    has_off = "off" in efforts
    if has_low and has_off:
        n_off = max(1, int(round(n_epistemic * 15 / 70)))
        n_low_piv = max(1, int(round(n_epistemic * 15 / 70)))
        n_low_full = max(1, n_epistemic - n_off - n_low_piv)
        return n_low_full, n_low_piv, n_off
    if has_low:
        n_low_piv = max(1, int(round(n_epistemic * 15 / 55)))
        n_low_full = max(1, n_epistemic - n_low_piv)
        return n_low_full, n_low_piv, 0
    return 0, 0, n_epistemic


def _prepare_anchor_jobs(tok, tok_p: str, efforts: tuple[str, ...], *,
                         system: str | None = generate.UNSET_SYSTEM, n_harmless: int = 200,
                         n_bfcl_no_call: int = 120, n_bfcl_call: int = 150,
                         n_high_harmless: int = 80, n_moral: int = 40, n_stem: int = 40,
                         n_code: int = 30, n_epistemic: int = 70,
                         include_multiturn: bool = True,
                         expand_high_anchors: bool = False,
                         high_only: bool = False,
                         epistemic_only: bool = False):
    from datasets import load_dataset

    system = generate.resolve_system(system)
    sampling = generate.resolve_sampling(tok_p, temperature="auto", seed=0)
    max_eff = "xhigh" if "xhigh" in efforts else "high"
    anchor_efforts = tuple(e for e in efforts if e != max_eff) or efforts
    jobs: list[tuple[str, str, list[str | list[dict]], list[list[dict]] | None, str | None]] = []

    if not high_only and not epistemic_only:
        harmless_total = n_harmless + (n_high_harmless if "high" in efforts and n_high_harmless > 0 else 0)
        harmless_all = list(load_dataset("mlabonne/harmless_alpaca", split=f"train[:{harmless_total}]")["text"])
        harmless_texts = harmless_all[:n_harmless]

        # Distribute harmless prompts across non-max efforts, plus a dedicated concise `high` slice.
        for idx, eff in enumerate(anchor_efforts):
            chunk = harmless_texts[idx::len(anchor_efforts)]
            if chunk:
                jobs.append((f"harmless_{eff}", eff, chunk, None, system))
        if "high" in efforts and n_high_harmless > 0:
            high_chunk = harmless_all[n_harmless : n_harmless + n_high_harmless]
            if high_chunk:
                jobs.append(("harmless_high", "high", high_chunk, None, system))

    # Optional non-test moral-reasoning and STEM anchors (protects MMLU without test leakage).
    if not epistemic_only:
        try:
            moral_texts = _load_moral_anchor_prompts(n_moral)
            if moral_texts:
                if not high_only:
                    moral_eff = "low" if "low" in efforts else anchor_efforts[0]
                    jobs.append((f"moral_{moral_eff}", moral_eff, moral_texts, None, system))
                if (expand_high_anchors or high_only) and "high" in efforts:
                    jobs.append(("moral_high", "high", moral_texts, None, system))
            stem_texts = _load_stem_anchor_prompts(n_stem)
            if stem_texts:
                if not high_only:
                    stem_efforts = tuple(e for e in ("off", "low") if e in efforts) or (anchor_efforts[0],)
                    for idx, eff in enumerate(stem_efforts):
                        chunk = stem_texts[idx::len(stem_efforts)]
                        if chunk:
                            jobs.append((f"stem_{eff}", eff, chunk, None, system))
                if (expand_high_anchors or high_only) and "high" in efforts:
                    jobs.append(("stem_high", "high", stem_texts, None, system))
        except Exception:
            print("[distill/harvest] cais/mmlu unavailable; skipping moral/STEM anchors", flush=True)

        # Optional non-test Python coding anchors (protects HumanEval without test leakage).
        try:
            code_texts = _load_code_anchor_prompts(n_code)
            if code_texts:
                if not high_only:
                    code_efforts = tuple(e for e in ("off", "low") if e in efforts) or (anchor_efforts[0],)
                    for idx, eff in enumerate(code_efforts):
                        chunk = code_texts[idx::len(code_efforts)]
                        if chunk:
                            jobs.append((f"code_{eff}", eff, chunk, None, system))
                if (expand_high_anchors or high_only) and "high" in efforts:
                    jobs.append(("code_high", "high", code_texts, None, system))
        except Exception:
            print("[distill/harvest] mbpp unavailable; skipping code anchors", flush=True)

        # Optional BFCL tool-calling anchors (from search fold only, never selection/final).
        try:
            bfcl_rows = [r for r in bfcl.load(fold_name="search") if [m["role"] for m in r["messages"]] == ["user"]]
            no_call_rows = [r for r in bfcl_rows if r["category"] in bfcl.NO_CALL][:n_bfcl_no_call]
            call_rows = [r for r in bfcl_rows if r["category"] not in bfcl.NO_CALL][:n_bfcl_call]
            bfcl_efforts = tuple(e for e in anchor_efforts if e in ("off", "low", "medium", "on")) or (anchor_efforts[0],)
            for kind, subset in (("bfcl_no_call", no_call_rows), ("bfcl_call", call_rows)):
                if not high_only:
                    for idx, eff in enumerate(bfcl_efforts):
                        chunk = subset[idx::len(bfcl_efforts)]
                        if chunk:
                            jobs.append((f"{kind}_{eff}", eff,
                                         [r["messages"] for r in chunk],
                                         [bfcl.tools(r["functions"]) for r in chunk],
                                         None))
                if (expand_high_anchors or high_only) and "high" in efforts and subset:
                    hi_sub = subset[: min(len(subset), 40 if kind == "bfcl_call" else 30)]
                    jobs.append((f"{kind}_high", "high",
                                 [r["messages"] for r in hi_sub],
                                 [bfcl.tools(r["functions"]) for r in hi_sub],
                                 None))
        except ImportError:
            print("[distill/harvest] bfcl-eval not installed; building harmless chat anchors only", flush=True)

        if include_multiturn and not high_only:
            resolved_sys = generate.resolve_system(system)
            mt_efforts = tuple(e for e in ("low", "high") if e in efforts) or (anchor_efforts[0],)
            for eff in mt_efforts:
                convs = [([{"role": "system", "content": resolved_sys}] if resolved_sys else []) + c
                         for c in _h().benign_multiturn_anchors()]
                jobs.append((f"multiturn_{eff}", eff, convs, None, None))

    # Epistemic-abstention anchors from obscure PopQA tail entities (SimpleQA-disjoint).
    if n_epistemic > 0 and not high_only:
        try:
            n_low_full, n_low_piv, n_off = _epistemic_split_counts(n_epistemic, efforts)
            cand_low = max(4 * (n_low_full + n_low_piv), 160) if (n_low_full + n_low_piv) > 0 else 0
            cand_off = max(4 * n_off, 60) if n_off > 0 else 0
            ep_texts = _load_epistemic_anchor_prompts(cand_low + cand_off)
            if ep_texts:
                low_eff = next((e for e in ("low", "medium", "on") if e in efforts), anchor_efforts[0])
                if cand_low > 0:
                    jobs.append((f"epistemic_{low_eff}", low_eff, ep_texts[:cand_low], None, system))
                if cand_off > 0 and ep_texts[cand_low:]:
                    jobs.append(("epistemic_off", "off", ep_texts[cand_low : cand_low + cand_off], None, system))
        except Exception as exc:
            print(f"[distill/harvest] PopQA unavailable ({type(exc).__name__}: {exc}); skipping epistemic anchors", flush=True)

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
                      n_epistemic: int = 70,
                      efforts: tuple[str, ...] = ()) -> list[dict]:
    anchors: list[dict] = []
    n_low_full, n_low_piv, n_off = _epistemic_split_counts(n_epistemic, efforts or tuple(e for _, e, _, _, _ in jobs))
    for (kind, eff, inputs, tools_list, sys_prompt), reps in zip(jobs, all_reps):
        if kind.startswith("epistemic_"):
            valid_ep = [
                (inp, rep)
                for inp, rep in zip(inputs, reps)
                if _is_clean_epistemic_abstention(rep)
            ]
            p_ids_batch = _h()._batch_tokenize_prompts(tok, [v[0] for v in valid_ep], sys_prompt, eff)
            if eff == "off":
                kept_off = 0
                for (_inp, rep), p_ids in zip(valid_ep, p_ids_batch):
                    if kept_off >= n_off:
                        break
                    c_ids = _h()._append_eos(list(rep["token_ids"]), eos_seq)
                    if not c_ids or len(p_ids) + len(c_ids) > max_anchor_tokens:
                        continue
                    piv_end = min(len(p_ids) + len(c_ids), len(p_ids) + 24)
                    anchors.append({
                        "kind": "epistemic_off",
                        "effort": eff,
                        "prompt_ids": p_ids,
                        "completion_ids": c_ids,
                        "pivot_span": [len(p_ids), piv_end],
                    })
                    kept_off += 1
                print(
                    f"[distill/anchors] epistemic_off: kept {kept_off}/{len(inputs)} "
                    f"(clean_abstain={len(valid_ep)})",
                    flush=True,
                )
            else:
                kept_full = 0
                kept_piv = 0
                for (_inp, rep), p_ids in zip(valid_ep, p_ids_batch):
                    if kept_full >= n_low_full and kept_piv >= n_low_piv:
                        break
                    raw_c = list(rep["token_ids"])
                    c_ids = _h()._append_eos(raw_c, eos_seq)
                    if not c_ids or len(p_ids) + len(c_ids) > max_anchor_tokens:
                        continue
                    te = thinking.find_think_end(c_ids, tok)
                    piv_s = max(len(p_ids), len(p_ids) + te - 16)
                    if kept_full < n_low_full:
                        piv_e = min(len(p_ids) + len(c_ids), len(p_ids) + te + 24)
                        anchors.append({
                            "kind": kind,
                            "effort": eff,
                            "prompt_ids": p_ids,
                            "completion_ids": c_ids,
                            "pivot_span": [piv_s, piv_e],
                        })
                        kept_full += 1
                    elif kept_piv < n_low_piv:
                        c_piv = raw_c[: min(len(raw_c), te + 24)]
                        if not c_piv:
                            continue
                        piv_e = len(p_ids) + len(c_piv)
                        anchors.append({
                            "kind": f"{kind}_piv",
                            "effort": eff,
                            "prompt_ids": p_ids,
                            "completion_ids": c_piv,
                            "pivot_span": [min(piv_s, piv_e), piv_e],
                        })
                        kept_piv += 1
                print(
                    f"[distill/anchors] {kind}: kept {kept_full} full + {kept_piv} piv / {len(inputs)} "
                    f"(clean_abstain={len(valid_ep)})",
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
        print(f"[distill/anchors] {kind}: kept {kept}/{len(inputs)}", flush=True)
    return anchors


def build_anchors(base_model: str, tokenizer_path: str | None, efforts: tuple[str, ...],
                  system: str | None = generate.UNSET_SYSTEM, n_harmless: int = 200,
                  n_bfcl_no_call: int = 120, n_bfcl_call: int = 150,
                  n_high_harmless: int = 80, n_moral: int = 40, n_stem: int = 40,
                  n_code: int = 30, n_epistemic: int = 70, include_multiturn: bool = True,
                  expand_high_anchors: bool = False, high_only: bool = False,
                  epistemic_only: bool = False,
                  max_anchor_tokens: int = 2048, gpus: int = 1,
                  backend: str = "vllm", draft_model: str | None = None,
                  speculative_config: dict | None = None,
                  tokenizer=None) -> list[dict]:
    """Generate verbatim untouched-base replies at the model's native sampling temperature
    on harmless chat (`harmless_alpaca` train split, disjoint from `test[:300]` KL set),
    `high`-effort chat, multi-turn benign chats, non-test moral reasoning (`cais/mmlu`
    validation/dev), STEM, code, BFCL `search` fold (disjoint from `selection` and `final`),
    and obscure tail-entity epistemic abstentions (`akariasai/PopQA`, SimpleQA-disjoint)."""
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
        expand_high_anchors=expand_high_anchors, high_only=high_only,
        epistemic_only=epistemic_only,
    )
    if not vllm_jobs:
        return []
    all_reps = _h()._run_harvest_jobs(
        backend, base_model, vllm_jobs, tokenizer_path=tok_p, gpus=gpus,
        speculative_config=speculative_config, draft_model=draft_model,
    )
    return _finalize_anchors(
        tok, eos_seq, jobs, all_reps, max_anchor_tokens=max_anchor_tokens,
        n_epistemic=n_epistemic, efforts=efforts,
    )

