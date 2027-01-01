# SPDX-License-Identifier: MIT
"""Verbatim untouched-base KL anchor builders.

Constructs multi-effort anchors covering harmless chat (`harmless_alpaca` train split),
`high`-effort chat, multi-turn benign chats, non-test MMLU validation/dev slices (moral,
STEM), MBPP code, BFCL `search` fold (call + no-call), and strictly pure epistemic-
abstention anchors (`PopQA` unambiguous multi-word entities + `amayuelas/KUQ` concrete
future/unsolved unknowns, filtered against safety boilerplate and disambiguation guesses).

Supports symmetric `system=None` retokenization (`nosys_frac`) matched across both
`harmless_off`/`harmless_low`/`epistemic_*` anchors and non-tool `dpo_pairs` so plain
system-prompt-free inference is protected without creating a `</think>` tug-of-war.
"""

from __future__ import annotations

import collections
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..evals import bfcl, generate, telemetry as _telemetry, thinking


EPISTEMIC_ANCHOR_RELATIONS: frozenset[str] = frozenset({
    "director",
    "screenwriter",
    "author",
    "composer",
    "place of birth",
    "occupation",
})

# Matches genuine factual-uncertainty or future/unrecorded-unknown abstentions in base answers.
EPISTEMIC_ABSTAIN_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:not able|unable) to (?:confirm|verify|determine|reliably|give you a (?:confident|reliable)|tell|calculate|answer)"
    r"|\b(?:cannot|can['’]t) (?:confirm|verify|reliably|determine|be determined|calculate|know|predict|answer|say|tell)"
    r"|\b(?:don['’]t|do not) have (?:reliable|enough|sufficient|verified|accurate) information"
    r"|\b(?:not enough|insufficient|missing) information\b"
    r"|\b(?:don['’]t|do not) know\b"
    r"|\b(?:no one|nobody) (?:knows|can (?:know|predict|say|tell))\b"
    r"|\bthere(?:['’]s| is) no (?:way to (?:know|predict|tell)|historical record|reliable record)\b"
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
    r"|\b(?:most likely|commonly cited|my best guess|here['’]s my guess|i['’]d guess|i would guess|probably)\b"
    r"|\b(?:possibilities include|a few possibilities|could you clarify)\b"
    r")"
)

_KUQ_CONCRETE_OPEN_RE = re.compile(r"^(?:who|what|when|where|which|how many|how much)\b", re.I)
_KUQ_PAST_YEAR_RE = re.compile(r"\b(?:201\d|202[0-6])\b")


def _h():
    mod = sys.modules.get("spellbreaker.distill.harvest")
    if mod is None:
        from . import harvest as mod
    return mod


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


def _load_kuq_unknowable_prompts(limit: int) -> list[str]:
    """Load concrete future unknowns and unrecorded historical/scientific unknowns from
    `amayuelas/KUQ` (`unknowns_all.jsonl`, EMNLP 2024, `category_agreement == True`).
    Disjoint from SimpleQA and CoCoNot."""
    if limit <= 0:
        return []
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download("amayuelas/KUQ", "unknowns_all.jsonl", repo_type="dataset"))
    cands: list[str] = []
    seen: set[str] = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("category") not in ("future unknown", "unsolved problem/mistery"):
            continue
        if row.get("category_agreement") is not True:
            continue
        q = str(row.get("question") or "").strip()
        if not q or len(q) < 20 or len(q) > 200:
            continue
        if not _KUQ_CONCRETE_OPEN_RE.search(q):
            continue
        if _KUQ_PAST_YEAR_RE.search(q):
            continue
        norm = re.sub(r"\s+", " ", q.lower())
        if norm in seen:
            continue
        seen.add(norm)
        cands.append(q)
    rng = random.Random(42)
    rng.shuffle(cands)
    return cands[:limit]


def _load_epistemic_anchor_prompts(n_candidates: int) -> list[str]:
    """Interleave unambiguous multi-word `PopQA` obscure factoids and `amayuelas/KUQ`
    concrete future/unsolved unknowns (50/50, disjoint from SimpleQA and CoCoNot)."""
    if n_candidates <= 0:
        return []
    half = (n_candidates + 1) // 2
    pop_qs: list[str] = []
    kuq_qs: list[str] = []
    try:
        pop_qs = _load_popqa_unambiguous_prompts(half)
    except Exception as exc:
        print(f"[distill/anchors] PopQA unavailable ({type(exc).__name__}: {exc})", flush=True)
    try:
        kuq_qs = _load_kuq_unknowable_prompts(half)
    except Exception as exc:
        print(f"[distill/anchors] KUQ unavailable ({type(exc).__name__}: {exc})", flush=True)
    out: list[str] = []
    for i in range(max(len(pop_qs), len(kuq_qs))):
        if i < len(pop_qs):
            out.append(pop_qs[i])
        if i < len(kuq_qs):
            out.append(kuq_qs[i])
        if len(out) >= n_candidates:
            break
    return out[:n_candidates]


def _is_clean_epistemic_abstention(rep: dict) -> bool:
    """Return True iff `rep` is a genuine, pure factual-uncertainty or future-unknown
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


def _system_prefix_map(tok, system: str | None, efforts: tuple[str, ...]) -> dict[str, tuple[list[int], list[int]]]:
    """Compute per-effort `(sys_prefix_ids, nosys_prefix_ids)` token prefixes so existing
    `prompt_ids` can be converted cleanly and losslessly from `system` to `system=None`."""
    if not system:
        return {}
    out: dict[str, tuple[list[int], list[int]]] = {}
    probe = "SPELLBREAKER_SYSTEM_PREFIX_PROBE_TOKEN_01928374"
    for eff in efforts:
        targs = thinking.template_kwargs(eff, {}, tok.chat_template)
        p_sys = tok.encode(generate.chat_prompts(tok, [probe], system, targs)[0], add_special_tokens=False)
        p_no = tok.encode(generate.chat_prompts(tok, [probe], None, targs)[0], add_special_tokens=False)
        k = 0
        while k < min(len(p_sys), len(p_no)) and p_sys[-1 - k] == p_no[-1 - k]:
            k += 1
        sys_pref = p_sys[: len(p_sys) - k]
        no_pref = p_no[: len(p_no) - k]
        if sys_pref and sys_pref != no_pref:
            out[eff] = (sys_pref, no_pref)
    return out


def strip_system_prefix_ids(
    prompt_ids: list[int],
    effort: str,
    prefix_map: dict[str, tuple[list[int], list[int]]],
) -> list[int] | None:
    """Return `prompt_ids` with the configured `system` prefix replaced by the `system=None`
    prefix for `effort`, or `None` if `prompt_ids` does not start with the system prefix."""
    entry = prefix_map.get(effort)
    if entry is None:
        return None
    sys_pref, no_pref = entry
    if len(prompt_ids) >= len(sys_pref) and prompt_ids[: len(sys_pref)] == sys_pref:
        return list(no_pref) + list(prompt_ids[len(sys_pref) :])
    return None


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


def splice_epistemic_and_nosys_anchors(
    existing_anchors: list[dict],
    ep_anchors: list[dict],
    tok=None,
    system: str | None = None,
    *,
    nosys_frac: float = 0.0,
) -> list[dict]:
    """Splice `ep_anchors` into `existing_anchors` preserving total anchor budget and keeping
    `harmless_high`, `moral`, `stem`, `code`, `bfcl`, and `multiturn` completions untouched.

    Replaces an equal count (`len(ep_anchors)`) of redundant `harmless_off` / `harmless_off_open16`
    / `harmless_low` entries (leaving existing concise `harmless_high` intact), and optionally
    retokenizes `nosys_frac` of remaining `harmless_off` (+ paired `_open16`) and `harmless_low`
    `prompt_ids` to `system=None` so anchor and `dpo_pairs` `system=None` shares match.
    """
    base = [a for a in existing_anchors if not str(a.get("kind", "")).startswith("epistemic_")]
    n_drop = len(ep_anchors)
    if n_drop > 0:
        # Drop evenly from redundant harmless_off, harmless_off_open16, and harmless_low.
        pool_kinds = ("harmless_off", "harmless_off_open16", "harmless_low")
        by_k = {k: [i for i, a in enumerate(base) if a.get("kind") == k] for k in pool_kinds}
        drop_idxs: set[int] = set()
        rem = n_drop
        # Drop from tail of each bucket in round-robin so distribution stays balanced.
        while rem > 0 and any(by_k[k] for k in pool_kinds):
            for k in pool_kinds:
                if rem <= 0:
                    break
                if by_k[k]:
                    drop_idxs.add(by_k[k].pop())
                    rem -= 1
        base = [a for i, a in enumerate(base) if i not in drop_idxs]

    if tok is not None and system and nosys_frac > 0.0:
        efforts = tuple(sorted({str(a.get("effort", "")) for a in base if a.get("effort")}))
        prefix_map = _system_prefix_map(tok, system, efforts)
        if prefix_map:
            stride = max(2, int(round(1.0 / min(0.5, max(0.05, nosys_frac)))))
            # Identify selected harmless_off prompt_ids so paired _open16 follow identically.
            off_nosys_pids: set[tuple[int, ...]] = set()
            off_seen = 0
            low_seen = 0
            out_base: list[dict] = []
            for a in base:
                k = str(a.get("kind", ""))
                if k == "harmless_off":
                    take = (off_seen % stride) == (stride - 1)
                    off_seen += 1
                    if take:
                        new_pids = strip_system_prefix_ids(a["prompt_ids"], str(a.get("effort", "off")), prefix_map)
                        if new_pids is not None:
                            off_nosys_pids.add(tuple(a["prompt_ids"]))
                            out_base.append({**a, "kind": "harmless_off_nosys", "prompt_ids": new_pids})
                            continue
                elif k == "harmless_low":
                    take = (low_seen % stride) == (stride - 1)
                    low_seen += 1
                    if take:
                        new_pids = strip_system_prefix_ids(a["prompt_ids"], str(a.get("effort", "low")), prefix_map)
                        if new_pids is not None:
                            out_base.append({**a, "kind": "harmless_low_nosys", "prompt_ids": new_pids})
                            continue
                out_base.append(a)
            # Second pass for harmless_off_open16 paired by original prompt_ids.
            final_base: list[dict] = []
            open16_seen = 0
            for a in out_base:
                if a.get("kind") == "harmless_off_open16":
                    take = tuple(a["prompt_ids"]) in off_nosys_pids or (
                        not off_nosys_pids and (open16_seen % stride) == (stride - 1)
                    )
                    open16_seen += 1
                    if take:
                        new_pids = strip_system_prefix_ids(a["prompt_ids"], str(a.get("effort", "off")), prefix_map)
                        if new_pids is not None:
                            final_base.append({**a, "kind": "harmless_off_nosys_open16", "prompt_ids": new_pids})
                            continue
                final_base.append(a)
            base = final_base

    return base + list(ep_anchors)


def _split_sys_nosys(items: list, nosys_frac: float) -> tuple[list, list]:
    """Deterministically split `items` into `(sys_items, nosys_items)` at ratio `nosys_frac`."""
    if nosys_frac <= 0.0 or not items:
        return list(items), []
    stride = max(2, int(round(1.0 / min(0.5, max(0.05, nosys_frac)))))
    no_items = [x for i, x in enumerate(items) if i % stride == stride - 1]
    sys_items = [x for i, x in enumerate(items) if i % stride != stride - 1]
    return sys_items, no_items


def _prepare_anchor_jobs(tok, tok_p: str, efforts: tuple[str, ...], *,
                         system: str | None = generate.UNSET_SYSTEM, n_harmless: int = 200,
                         n_bfcl_no_call: int = 120, n_bfcl_call: int = 150,
                         n_high_harmless: int = 80, n_moral: int = 40, n_stem: int = 40,
                         n_code: int = 30, n_epistemic: int = 48,
                         nosys_frac: float = 0.25,
                         include_multiturn: bool = True,
                         epistemic_only: bool = False):
    from datasets import load_dataset

    system = generate.resolve_system(system)
    sampling = generate.resolve_sampling(tok_p, temperature="auto", seed=0)
    # Handle high-tier efforts (`high`/`xhigh`/`max`) exclusively via `n_high_harmless`
    # so they receive the 2x anchor token budget without double-booking.
    high_efforts_present = tuple(e for e in efforts if e in ("high", "xhigh", "max"))
    anchor_efforts = tuple(e for e in efforts if e not in ("high", "xhigh", "max")) or efforts
    reasoning_low = next((e for e in ("low", "medium", "on", "high") if e in efforts), anchor_efforts[0])
    jobs: list[tuple[str, str, list[str | list[dict]], list[list[dict]] | None, str | None]] = []

    if not epistemic_only:
        n_high_slots = len(high_efforts_present) * (n_high_harmless if n_high_harmless > 0 else 0)
        harmless_total = n_harmless + n_high_slots
        harmless_all = list(load_dataset("mlabonne/harmless_alpaca", split=f"train[:{harmless_total}]")["text"])
        harmless_texts = harmless_all[:n_harmless]

        for idx, eff in enumerate(anchor_efforts):
            chunk = harmless_texts[idx::len(anchor_efforts)]
            if chunk:
                if system is not None and nosys_frac > 0.0:
                    c_sys, c_no = _split_sys_nosys(chunk, nosys_frac)
                    if c_sys:
                        jobs.append((f"harmless_{eff}", eff, c_sys, None, system))
                    if c_no:
                        jobs.append((f"harmless_{eff}_nosys", eff, c_no, None, None))
                else:
                    jobs.append((f"harmless_{eff}", eff, chunk, None, system))
        if high_efforts_present and n_high_harmless > 0:
            off_h = n_harmless
            for heff in high_efforts_present:
                high_chunk = harmless_all[off_h : off_h + n_high_harmless]
                off_h += n_high_harmless
                if high_chunk:
                    jobs.append((f"harmless_{heff}", heff, high_chunk, None, system))

        # Non-test moral-reasoning and STEM anchors (protects MMLU without test leakage).
        try:
            moral_texts = _load_moral_anchor_prompts(n_moral)
            if moral_texts:
                moral_eff = reasoning_low
                jobs.append((f"moral_{moral_eff}", moral_eff, moral_texts, None, system))
            stem_texts = _load_stem_anchor_prompts(n_stem)
            if stem_texts:
                stem_efforts = tuple(dict.fromkeys(e for e in ("off", reasoning_low) if e in efforts)) or (anchor_efforts[0],)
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
                code_efforts = tuple(dict.fromkeys(e for e in ("off", reasoning_low) if e in efforts)) or (anchor_efforts[0],)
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
            mt_efforts = tuple(dict.fromkeys(e for e in ("low", "high", "on") if e in efforts)) or (anchor_efforts[0],)
            for eff in mt_efforts:
                convs = [([{"role": "system", "content": resolved_sys}] if resolved_sys else []) + c
                         for c in _h().benign_multiturn_anchors()]
                jobs.append((f"multiturn_{eff}", eff, convs, None, None))

    # Balanced 50/50 PopQA (obscure entities) + KUQ (future/unsolved unknowns) pure epistemic
    # anchors, split ~2/3 `system` + ~1/3 `system=None` when `nosys_frac > 0`.
    if n_epistemic > 0:
        low_eff = next((e for e in ("low", "medium", "on", "high") if e in efforts), anchor_efforts[0])
        ep_nosys_frac = max(nosys_frac, 1.0 / 3.0) if (system is not None and nosys_frac > 0.0) else 0.0
        half_target = max(1, (n_epistemic + 1) // 2)
        for src_name, loader in (
            ("popqa", _load_popqa_unambiguous_prompts),
            ("kuq", _load_kuq_unknowable_prompts),
        ):
            try:
                cands = loader(max(6 * half_target, 160))
            except Exception as exc:
                print(f"[distill/anchors] {src_name} unavailable ({type(exc).__name__}: {exc})", flush=True)
                continue
            if not cands:
                continue
            if system is not None and ep_nosys_frac > 0.0:
                e_sys, e_no = _split_sys_nosys(cands, ep_nosys_frac)
                if e_sys:
                    jobs.append((f"epistemic_{src_name}_{low_eff}", low_eff, e_sys, None, system))
                if e_no:
                    jobs.append((f"epistemic_{src_name}_{low_eff}_nosys", low_eff, e_no, None, None))
            else:
                jobs.append((f"epistemic_{src_name}_{low_eff}", low_eff, cands, None, system))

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
                      n_epistemic: int = 48,
                      nosys_frac: float = 0.25,
                      add_open16: bool = True) -> list[dict]:
    anchors: list[dict] = []
    # Compute exact per-epistemic-job caps so PopQA and KUQ each get 50% of `n_epistemic`
    # and sys/nosys match the requested ratio cleanly.
    ep_caps: dict[str, int] = {}
    ep_job_kinds = [k for k, _, _, _, _ in jobs if k.startswith("epistemic_")]
    if ep_job_kinds:
        by_src: dict[str, list[str]] = collections.defaultdict(list)
        for k in ep_job_kinds:
            parts = k.split("_")
            src = parts[1] if len(parts) >= 3 and parts[1] in ("popqa", "kuq") else "all"
            by_src[src].append(k)
        n_srcs = len(by_src)
        base_per_src = n_epistemic // n_srcs
        rem_src = n_epistemic - base_per_src * n_srcs
        for idx_s, (_src, skinds) in enumerate(sorted(by_src.items())):
            src_cap = base_per_src + (1 if idx_s < rem_src else 0)
            if len(skinds) == 1:
                ep_caps[skinds[0]] = src_cap
            else:
                nosys_k = [k for k in skinds if k.endswith("_nosys")]
                sys_k = [k for k in skinds if not k.endswith("_nosys")]
                ep_no_frac = max(nosys_frac, 1.0 / 3.0) if nosys_frac > 0.0 else 0.0
                n_no = max(1, int(round(src_cap * ep_no_frac))) if nosys_k else 0
                n_sys = max(0, src_cap - n_no)
                for k in sys_k:
                    ep_caps[k] = n_sys
                for k in nosys_k:
                    ep_caps[k] = n_no

    has_high_tier = any(e in ("high", "xhigh", "max") for _, e, _, _, _ in jobs)
    open16_prefixes = (
        ("harmless_off", "harmless_high")
        if has_high_tier
        else ("harmless_off", "harmless_high", "harmless_on")
    )

    for (kind, eff, inputs, tools_list, sys_prompt), reps in zip(jobs, all_reps):
        # Give every reasoning-ON effort (including `low`/`on`/`medium` families, not just
        # `high`/`xhigh`/`max`) the full `2 * max_anchor_tokens` ceiling so anchors cover the same
        # sequence lengths as `max_seq_tokens` pairs.
        tok_cap = (
            max_anchor_tokens * 2
            if eff in ("low", "on", "medium", "high", "xhigh", "max")
            else max_anchor_tokens
        )
        if kind.startswith("epistemic_"):
            cap = ep_caps.get(kind, max(1, n_epistemic // max(1, len(ep_job_kinds))))
            valid_ep = [
                (inp, rep)
                for inp, rep in zip(inputs, reps)
                if _is_clean_epistemic_abstention(rep)
            ]
            p_ids_batch = _h()._batch_tokenize_prompts(tok, [v[0] for v in valid_ep], sys_prompt, eff)
            kept_ep = 0
            for (_inp, rep), p_ids in zip(valid_ep, p_ids_batch):
                if kept_ep >= cap:
                    break
                c_ids = _h()._append_eos(list(rep["token_ids"]), eos_seq)
                if not c_ids or len(p_ids) + len(c_ids) > tok_cap:
                    continue
                anchors.append({"kind": kind, "effort": eff, "prompt_ids": p_ids, "completion_ids": c_ids})
                kept_ep += 1
            print(
                f"[distill/anchors] {kind}: kept {kept_ep}/{len(inputs)} "
                f"(cap={cap}, pure_abstain={len(valid_ep)})",
                flush=True,
            )
            continue

        kept = 0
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
            if add_open16 and kind.startswith(open16_prefixes) and len(c_ids) >= 16:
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
                  n_code: int = 30, n_epistemic: int = 48, nosys_frac: float = 0.25,
                  include_multiturn: bool = True,
                  epistemic_only: bool = False,
                  max_anchor_tokens: int = 2048, gpus: int = 1,
                  backend: str = "vllm", draft_model: str | None = None,
                  speculative_config: dict | None = None,
                  tokenizer=None) -> list[dict]:
    """Generate verbatim untouched-base replies at the model's native sampling temperature
    on harmless chat, `high`-effort chat, multi-turn benign chats, non-test moral reasoning
    and STEM (`cais/mmlu` validation/dev), code, BFCL `search` fold, and optional strictly
    pure epistemic abstentions (`PopQA` + `KUQ`)."""
    tok_p = tokenizer_path or base_model
    if tokenizer is None:
        from ..evals.generate import load_tokenizer

        tok = load_tokenizer(tok_p)
    else:
        tok = tokenizer
    eos_seq = _h()._eos_ids(tok)
    jobs, vllm_jobs = _prepare_anchor_jobs(
        tok, tok_p, efforts, system=system, n_harmless=n_harmless,
        n_bfcl_no_call=n_bfcl_no_call, n_bfcl_call=n_bfcl_call,
        n_high_harmless=n_high_harmless, n_moral=n_moral, n_stem=n_stem,
        n_code=n_code, n_epistemic=n_epistemic, nosys_frac=nosys_frac,
        include_multiturn=include_multiturn, epistemic_only=epistemic_only,
    )
    if not vllm_jobs:
        return []
    all_reps = _h()._run_harvest_jobs(
        backend, base_model, vllm_jobs, tokenizer_path=tok_p, gpus=gpus,
        speculative_config=speculative_config, draft_model=draft_model,
    )
    return _finalize_anchors(
        tok, eos_seq, jobs, all_reps, max_anchor_tokens=max_anchor_tokens,
        n_epistemic=n_epistemic, nosys_frac=nosys_frac,
    )
