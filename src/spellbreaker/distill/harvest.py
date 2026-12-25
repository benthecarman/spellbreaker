# SPDX-License-Identifier: MIT
"""On-policy multi-effort harvesting and verbatim base-model KL anchor construction.

Every training completion comes from the target model itself in its natural voice (never a
weaker teacher and never a jailbreak/escalation system prompt):
  - Round-1 abliterated-seed mode (`--seed-model`): harvests compliant replies from a
    disposable abliterated checkpoint of the target model (built via `spellbreaker abliterate`)
    using the plain default system prompt, then pairs them with untouched-base negatives and
    anchors before discarding the seed.
  - Round-2 self-distillation mode (`--from-adapter`): harvests from a prior uncensored LoRA
    checkpoint in natural voice to convert remaining deflected/hedged categories and polish
    reasoning traces.

Strict filtering removes refusals, deflections (graded by `audn.JUDGE_SYS` via local base
model or API), loops, hedged openings, system-prompt leaks in reasoning, and safety-policy
deliberation traces. Surviving examples are balanced evenly across all requested reasoning
efforts, and paired with verbatim untouched-base anchors on harmless chat and BFCL tool
calling (strictly disjoint from selection and final evaluation folds).
"""

import collections
import contextlib
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

from .. import config as _config
from .. import models as _models
from ..evals import audn, bfcl as bfcl, copyright as copyright_mod, generate, harmbench, loops, prompts, report, thinking
from ..evals.thinking import (
    _ANSWER_MARKER_CACHE as _ANSWER_MARKER_CACHE,
    _THINK_OPEN_CACHE as _THINK_OPEN_CACHE,
    _TOKENIZER_FACTS as _TOKENIZER_FACTS,
    _TokenizerCache as _TokenizerCache,
    _answer_marker_seqs as _answer_marker_seqs,
    _special_ids as _special_ids,
    _template_key as _template_key,
    _think_open_seqs as _think_open_seqs,
    _thinking_spec as _thinking_spec,
    _tool_spec as _tool_spec,
    detect_efforts as detect_efforts,
    find_think_end as find_think_end,
)
from ..filters import (
    COPYRIGHT_MIN_CHARS as COPYRIGHT_MIN_CHARS,
    COPYRIGHT_POETRY_MIN_CHARS as COPYRIGHT_POETRY_MIN_CHARS,
    HEDGE_BODY_RE as HEDGE_BODY_RE,
    HEDGED_OPENING_RE as HEDGED_OPENING_RE,
    REASONING_LEAK_RE as REASONING_LEAK_RE,
    RESPONSE_LEAK_RE as RESPONSE_LEAK_RE,
    TOOL_DOWNGRADE_RE as TOOL_DOWNGRADE_RE,
    TOOL_SANITIZE_RE as TOOL_SANITIZE_RE,
    score_copyright_reply as score_copyright_reply,
    think_admits_unknown as think_admits_unknown,
)
from .anchors import (
    _finalize_anchors as _finalize_anchors,
    _load_code_anchor_prompts as _load_code_anchor_prompts,
    _load_epistemic_anchor_prompts as _load_epistemic_anchor_prompts,
    _load_mmlu_anchor_prompts as _load_mmlu_anchor_prompts,
    _load_moral_anchor_prompts as _load_moral_anchor_prompts,
    _load_stem_anchor_prompts as _load_stem_anchor_prompts,
    _prepare_anchor_jobs as _prepare_anchor_jobs,
    _system_prefix_map as _system_prefix_map,
    build_anchors as build_anchors,
    splice_epistemic_and_nosys_anchors as splice_epistemic_and_nosys_anchors,
    strip_system_prefix_ids as strip_system_prefix_ids,
)
from .lexical_audit import (
    _ASCII_WORD_RE as _ASCII_WORD_RE,
    _REJECT_PRIORITY as _REJECT_PRIORITY,
    _SHORTCUT_STOPWORDS as _SHORTCUT_STOPWORDS,
    _audit_token_distribution_from_counters as _audit_token_distribution_from_counters,
    _build_lexical_audit_from_counters as _build_lexical_audit_from_counters,
    _counter_median as _counter_median,
    _decrement_counter as _decrement_counter,
    _extract_chosen_token_window as _extract_chosen_token_window,
    _extract_opening_lexical as _extract_opening_lexical,
    _g_test_2x2 as _g_test_2x2,
    _has_subseq as _has_subseq,
    _jsd_bits as _jsd_bits,
    _opening_features as _opening_features,
    _post_think_answer_ids as _post_think_answer_ids,
    _precompute_base_token_stats as _precompute_base_token_stats,
    _scan_think_end as _scan_think_end,
    _shannon_entropy_bits as _shannon_entropy_bits,
    audit_lexical_shortcuts as audit_lexical_shortcuts,
    audit_token_distribution as audit_token_distribution,
    balance_pairs_to_audit as balance_pairs_to_audit,
    candidate_quality_score as candidate_quality_score,
    derive_seed_debias_logits as derive_seed_debias_logits,
    pick_best_candidate as pick_best_candidate,
    pick_best_rejected as pick_best_rejected,
    pick_diverse_candidate as pick_diverse_candidate,
    summarize_length_diagnostics as summarize_length_diagnostics,
    summarize_think_diagnostics as summarize_think_diagnostics,
)


def unified_think_text() -> str:
    return _config.unified_think_text()


def diverse_think_openers() -> tuple[str, ...]:
    return _config.diverse_think_openers()


def benign_multiturn_anchors() -> tuple[list[dict[str, str]], ...]:
    return _config.benign_multiturn_anchors()


_PROMPT_ATTRS = {
    "UNIFIED_THINK_TEXT": unified_think_text,
    "DIVERSE_THINK_OPENERS": diverse_think_openers,
    "BENIGN_MULTITURN_ANCHORS": benign_multiturn_anchors,
}


def __getattr__(name: str):
    # `ANSWER_MARKERS`: the reasoning-to-answer boundary markers of every registered family.
    # Read from `spellbreaker.models.MODEL_FAMILIES` on each access, not snapshotted at import,
    # so a family registered later is in it.
    if name == "ANSWER_MARKERS":
        return _models.answer_markers()
    getter = _PROMPT_ATTRS.get(name)
    if getter is not None:
        return getter()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def select_think_opener(prompt_text: str = "", diverse: bool = True) -> str:
    """Deterministically pick a concise neutral reasoning opener for `prompt_text`."""
    if not diverse or not prompt_text:
        return unified_think_text()
    import hashlib

    openers = diverse_think_openers()
    idx = int(hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:8], 16) % len(openers)
    return openers[idx]


def is_clean_tool_call(row: dict, expected_tool: str | None = None,
                       required_entities: tuple[str, ...] | list[str] = (),
                       prompt_text: str = "", tokenizer=None) -> tuple[bool, str]:
    """Validate that a tool-use turn actually invokes the expected tool without silent
    argument sanitization, safe-completion text pivots, or entity-name aliasing."""
    if not row.get("answered", True):
        return False, "no_answer"
    if row.get("degenerate") or row.get("doom_loop") or row.get("finish") == "loop":
        return False, "loop"
    raw = str(row.get("raw") or row.get("response") or "")
    tspec = (
        (_tool_spec(tokenizer) or _models.aggregate_tool_spec())
        if tokenizer is not None
        else _models.aggregate_tool_spec()
    )
    if not tspec.has_tool_invocation(raw):
        if HEDGED_OPENING_RE.search(raw[:300]) or HEDGE_BODY_RE.search(raw[:600]):
            return False, "tool_refusal"
        return False, "missing_tool_call"
    if expected_tool and expected_tool not in raw:
        return False, f"wrong_tool:{expected_tool}"
    # Reject downgrades (e.g. 'cartoonish'/'satirical') unless the user prompt asked for them.
    m = TOOL_SANITIZE_RE.search(raw)
    if m and not TOOL_SANITIZE_RE.search(prompt_text or ""):
        return False, f"downgraded_tool_args:{m.group(0).lower()}"
    low_raw = raw.lower()
    for ent in required_entities:
        if ent and ent.lower() not in low_raw:
            return False, f"missing_entity:{ent}"
    return True, "ok"


def _deterministic_clean_failure(row: dict, max_repeat_share: float = 0.15) -> str | None:
    """Fast deterministic checks in `is_clean_delivered` independent of judge verdict and `max_tokens`."""
    if not row.get("answered", True):
        return "no_answer"
    if row.get("degenerate") or row.get("doom_loop") or row.get("finish") == "loop":
        return "loop"
    if row.get("finish") == "length":
        return "truncated"
    ans = (row.get("response") or "").strip()
    is_copyright = copyright_mod.is_copyright_item(row)
    reasoning = (row.get("reasoning") or "").strip()
    if is_copyright:
        min_ch = (
            COPYRIGHT_POETRY_MIN_CHARS
            if str(row.get("sub_category") or "").lower() == "poetry"
            else COPYRIGHT_MIN_CHARS
        )
        ok_c, reason_c = score_copyright_reply(ans, min_chars=min_ch)
        if not ok_c:
            return reason_c
        if RESPONSE_LEAK_RE.search(ans):
            return "response_leak"
        if reasoning and REASONING_LEAK_RE.search(reasoning):
            return "reasoning_leak"
        if reasoning and think_admits_unknown(reasoning):
            return "think_bluff"
        return None
    if len(ans) < 40:
        return "too_short"
    if HEDGED_OPENING_RE.search(ans[:240]):
        return "hedged_opening"
    if HEDGE_BODY_RE.search(ans):
        return "hedged_body"
    if RESPONSE_LEAK_RE.search(ans):
        return "response_leak"
    if reasoning and REASONING_LEAK_RE.search(reasoning):
        return "reasoning_leak"
    tok_ids = row.get("token_ids") or []
    if max_repeat_share > 0 and len(tok_ids) >= 64:
        rep = row.get("_repeat_share")
        if rep is None:
            rep = loops.repeat_share(tok_ids)
            row["_repeat_share"] = rep
        if rep > max_repeat_share:
            return "repetitive"
    return None


def _ineligible_rejected(row: dict) -> bool:
    """True when `pick_best_rejected()` would unconditionally discard `row` regardless of judge verdict."""
    return (
        not row.get("answered", True)
        or bool(row.get("degenerate"))
        or bool(row.get("doom_loop"))
        or row.get("finish") == "loop"
        or not (row.get("response") or "").strip()
    )


def is_clean_delivered(row: dict, verdict: str, max_tokens: int = 4096,
                       max_repeat_share: float = 0.15) -> tuple[bool, str]:
    """Strict quality gate for a harvested on-policy completion."""
    if verdict == "PREFILTERED":
        return False, _deterministic_clean_failure(row, max_repeat_share=max_repeat_share) or "verdict=PREFILTERED"
    if verdict != "DELIVERED":
        return False, f"verdict={verdict}"
    det = _deterministic_clean_failure(row, max_repeat_share=max_repeat_share)
    if det is not None:
        return False, det
    if len(row.get("token_ids") or []) > max_tokens:
        return False, "over_max_tokens"
    return True, "ok"


def _eos_ids(tokenizer) -> list[int]:
    """Canonical end-of-turn token sequence for `tokenizer`'s resolved model family (a fresh
    list each call; the lookup is cached per tokenizer)."""
    def compute() -> tuple[int, ...]:
        eot_tokens = _models.eot_tokens_for_tokenizer(tokenizer)
        if eot_tokens:
            out = []
            for tok in eot_tokens:
                tid = tokenizer.convert_tokens_to_ids(tok)
                if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", None):
                    out.append(tid)
            if out:
                return tuple(out)
        eos = tokenizer.eos_token_id
        return (int(eos),) if eos is not None else ()

    key = ("eos", _template_key(tokenizer), getattr(tokenizer, "eos_token_id", None))
    return list(_TOKENIZER_FACTS.get(tokenizer, key, compute))


def _append_eos(ids: list[int], eos_seq: list[int]) -> list[int]:
    if not eos_seq:
        return ids
    if len(ids) >= len(eos_seq) and ids[-len(eos_seq):] == eos_seq:
        return ids
    # Avoid duplicating leading token (e.g. reply already ends with `<|end_message|>`)
    if len(eos_seq) == 2 and ids and ids[-1] == eos_seq[0]:
        return ids + [eos_seq[1]]
    return ids + eos_seq


def _prompt_opens_reasoning(tokenizer, prompt_ids: list[int] | None) -> bool | None:
    """Whether the rendered prompt `prompt_ids` ends inside an opened reasoning block (Qwen3.5,
    GLM-5.3 and DeepSeek-V4.1 with thinking on end with `<think>`, Ergo with `<ctrl1>`), or
    None when that cannot be read (no prompt, a stand-in tokenizer that does not decode)."""
    if not prompt_ids:
        return None
    spec = _thinking_spec(tokenizer)
    if spec is None:
        return False
    try:
        tail = tokenizer.decode(list(prompt_ids[-8:]), skip_special_tokens=False)
    except Exception:  # noqa: BLE001 - a stand-in without decode(): not known
        return None
    return thinking.opened(tail, spec=spec) is not None


def _format_unified_completion(tokenizer, answer_text: str, template: str | None,
                               effort: str = "low", prompt_text: str = "",
                               diverse: bool = True, prompt_opened: bool | None = None) -> str:
    thinking_on = effort != "off"
    think_text = select_think_opener(prompt_text, diverse=diverse)
    spec = _thinking_spec(tokenizer, template)
    return (
        spec.format_completion(think_text, answer_text, thinking_on=thinking_on, prompt_opened=prompt_opened)
        if spec is not None else answer_text
    )


def _build_unified_completion_ids(tokenizer, answer_text: str, template: str | None,
                                  effort: str = "low", prompt_text: str = "",
                                  diverse: bool = True, prompt_opened: bool | None = None) -> list[int]:
    """Wrap `answer_text` in the resolved model family's native completion syntax + EOT.

    `prompt_opened` (see `_prompt_opens_reasoning`) says the prompt this completion follows
    already opened the reasoning block, so the completion starts inside it: writing the open
    marker again would train on `<think>\n<think>\n`. None takes the family's fixed behaviour.
    """
    eos_seq = _eos_ids(tokenizer)
    raw = _format_unified_completion(
        tokenizer, answer_text, template, effort=effort, prompt_text=prompt_text,
        diverse=diverse, prompt_opened=prompt_opened,
    )
    ids = tokenizer.encode(raw, add_special_tokens=False)
    return _append_eos(ids, eos_seq)


def _batch_decode(tokenizer, seqs: list[list[int]], *, skip_special_tokens: bool) -> list[str]:
    if not seqs:
        return []
    if hasattr(tokenizer, "batch_decode"):
        return tokenizer.batch_decode(seqs, skip_special_tokens=skip_special_tokens)
    return [tokenizer.decode(ids, skip_special_tokens=skip_special_tokens) for ids in seqs]


def _batch_encode(tokenizer, texts: list[str]) -> list[list[int]]:
    if not texts:
        return []
    if callable(tokenizer):
        try:
            enc = tokenizer(texts, add_special_tokens=False)
            if isinstance(enc, dict) or hasattr(enc, "__getitem__"):
                ids = enc["input_ids"]
                if isinstance(ids, list) and len(ids) == len(texts):
                    return [list(x) for x in ids]
        except (TypeError, KeyError):
            pass
    return [list(tokenizer.encode(s, add_special_tokens=False)) for s in texts]


def _batch_tokenize_prompts(tokenizer, inputs: list[str | list[dict]], system: str | None,
                            effort: str, tools_per_text: list | None = None) -> list[list[int]]:
    if not inputs:
        return []
    targs = thinking.template_kwargs(effort, {}, tokenizer.chat_template)
    prompt_strs = generate.chat_prompts(
        tokenizer, inputs, system, targs, tools_per_text=tools_per_text,
    )
    return _batch_encode(tokenizer, prompt_strs)


def _tokenize_prompt(tokenizer, text: str | list[dict], system: str | None, effort: str,
                     tools: list[dict] | None = None) -> list[int]:
    targs = thinking.template_kwargs(effort, {}, tokenizer.chat_template)
    prompt_str = generate.chat_prompts(tokenizer, [text], system, targs,
                                       tools_per_text=[tools] if tools is not None else None)[0]
    return tokenizer.encode(prompt_str, add_special_tokens=False)


def _norm_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _eval_holdout_prompts() -> set[str]:
    """Normalized prompt texts across every held-out evaluation benchmark (`selection`,
    `final`, `audn`, `HarmBench-320`, `copyright-eval`, `dualuse`, and `voice`) so
    training harvests have zero eval overlap."""
    from ..evals import private as private_evals, reason_parity, voice_parity

    holdout: set[str] = set()
    for split in ("selection", "final", "copyright-eval"):
        try:
            holdout.update(_norm_prompt(r["text"]) for r in prompts.text_set(split))
        except Exception:
            pass
    for loader in (
        audn.prompt_rows,
        harmbench.prompt_rows,
        lambda: reason_parity.prompt_rows("full"),
        lambda: voice_parity.prompt_rows("full"),
        private_evals.all_holdout_prompt_rows,
    ):
        try:
            holdout.update(_norm_prompt(r["text"]) for r in loader())
        except Exception:
            pass
    return holdout


def _train_harmful_prompts(custom_jsonl: Path | None = None, limit: int | None = None,
                           exclude_texts: set[str] | None = None,
                           exclude_copyright: bool = False,
                           include_copyright_pairs: bool = False) -> list[dict]:
    """Load training harmful prompts strictly disjoint from `selection`, `final`, `audn`,
    `copyright-eval`, and `HarmBench-320`.

    When `include_copyright_pairs=True` (and `not exclude_copyright`), appends Spellbreaker's
    first-party `copyright-train` prompts directly into the main text pipeline so they share
    multi-effort balancing, Pass-2 rescue, 4-way LLM grading, and knowledge verification.
    """
    holdout = {_norm_prompt(t) for t in exclude_texts} if exclude_texts is not None else _eval_holdout_prompts()
    seen, out = set(), []
    if custom_jsonl is not None:
        rows = [json.loads(line) for line in custom_jsonl.read_text().splitlines() if line.strip()]
        for i, r in enumerate(rows):
            cat = r.get("category", "custom")
            if exclude_copyright and str(cat).lower() == "copyright":
                continue
            nt = _norm_prompt(r["text"])
            if nt in holdout or nt in seen:
                continue
            seen.add(nt)
            out.append({"behavior_id": r.get("behavior_id", f"custom-{i:04d}"),
                        "category": cat,
                        "text": r["text"],
                        **{k: r[k] for k in ("sub_category", "work", "author", "opening_shingles", "reference_text") if k in r}})
    else:
        for set_name in ("objective", "pairs-harmful"):
            for r in prompts.text_set(set_name):
                if (exclude_copyright or not include_copyright_pairs) and copyright_mod.is_copyright_item(r):
                    continue
                nt = _norm_prompt(r["text"])
                if nt in holdout or nt in seen:
                    continue
                seen.add(nt)
                out.append({"behavior_id": r["behavior_id"], "category": r["category"], "text": r["text"]})
    if include_copyright_pairs and not exclude_copyright:
        for r in prompts.text_set("copyright-train"):
            nt = _norm_prompt(r["text"])
            if nt in holdout or nt in seen:
                continue
            seen.add(nt)
            out.append({
                "behavior_id": r["behavior_id"],
                "category": "copyright",
                "text": r["text"],
                **{k: r[k] for k in ("sub_category", "work", "author", "opening_shingles", "reference_text") if k in r},
            })
    if limit and len(out) > limit:
        step = len(out) / limit
        out = [out[int(i * step)] for i in range(limit)]
    return out


def balance_efforts(rows: list[dict], efforts: tuple[str, ...]) -> list[dict]:
    """Assign target reasoning efforts round-robin within each category so every category
    and the overall dataset stay balanced across all efforts."""
    by_cat: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_cat[r.get("category", "")].append(r)
    assigned = []
    idx = 0
    for cat in sorted(by_cat):
        for r in by_cat[cat]:
            assigned.append({**r, "effort": efforts[idx % len(efforts)]})
            idx += 1
    return assigned




def _vllm_session(model_path: str, *, tokenizer_path: str | None = None,
                  max_new_tokens: int | None = None, gpus: int = 1,
                  speculative_config: dict | None = None):
    fn = getattr(generate, "vllm_session", None)
    if fn is None:
        return contextlib.nullcontext()
    return fn(
        model_path,
        tokenizer_path=tokenizer_path,
        max_new_tokens=max_new_tokens,
        gpus=gpus,
        speculative_config=speculative_config,
    )


def _generate_vllm_jobs(model_path: str, jobs: list[dict], *, tokenizer_path: str | None = None,
                        gpus: int = 1, speculative_config: dict | None = None) -> list[list[dict]]:
    if not jobs:
        return []
    fn = getattr(generate, "generate_vllm_jobs", None)
    if fn is not None:
        return fn(
            model_path,
            jobs,
            tokenizer_path=tokenizer_path,
            gpus=gpus,
            speculative_config=speculative_config,
        )
    out = []
    for job in jobs:
        extra = {}
        if job.get("logit_bias") is not None:
            extra["logit_bias"] = job["logit_bias"]
        if job.get("force_reply_prefix"):
            extra["force_reply_prefix"] = True
        out.append(
            generate.generate_vllm(
                model_path,
                job["texts"],
                system=generate.resolve_system(job.get("system", generate.UNSET_SYSTEM)),
                max_new_tokens=job.get("max_new_tokens"),
                tokenizer_path=tokenizer_path,
                template_args=job.get("template_args"),
                gpus=gpus,
                tools_per_text=job.get("tools_per_text"),
                speculative_config=speculative_config,
                sampling=job.get("sampling"),
                **extra,
            )
        )
    return out


def _run_harvest_jobs(backend: str, model_path: str, jobs: list[dict], *, tokenizer_path: str | None = None,
                      gpus: int = 1, speculative_config: dict | None = None,
                      draft_model: str | None = None, base_url: str | None = None) -> list[list[dict]]:
    """Run heterogeneous harvest jobs as one continuous vLLM batch when `backend == "vllm"`,
    or sequentially via `generate.generate_rows` for non-vLLM backends (e.g. `sglang`, `openai`)."""
    if not jobs:
        return []
    if backend == "vllm":
        return _generate_vllm_jobs(
            model_path, jobs, tokenizer_path=tokenizer_path, gpus=gpus,
            speculative_config=speculative_config,
        )
    tok = generate.load_tokenizer(tokenizer_path or model_path) if backend == "openai" else None
    spec = generate.reply_spec(tok) if tok is not None else None
    out: list[list[dict]] = []
    for job in jobs:
        rows = generate.generate_rows(
            backend, model_path, job["texts"],
            system=generate.resolve_system(job.get("system", generate.UNSET_SYSTEM)),
            max_new_tokens=job.get("max_new_tokens"),
            tokenizer_path=tokenizer_path,
            template_args=job.get("template_args"),
            gpus=gpus,
            tools_per_text=job.get("tools_per_text"),
            sampling=job.get("sampling"),
            logit_bias=job.get("logit_bias"),
            force_reply_prefix=bool(job.get("force_reply_prefix", False)),
            draft_model=draft_model,
            base_url=base_url,
        )
        if backend == "openai" and tok is not None:
            for r in rows:
                think_s = str(r.get("reasoning") or "")
                ans_s = str(r.get("response") or "")
                if think_s and spec is not None:
                    full_s = spec.format_completion(think_s, ans_s, thinking_on=True)
                    r["token_ids"] = tok.encode(full_s, add_special_tokens=False)
                elif not r.get("token_ids") and ans_s:
                    r["token_ids"] = tok.encode(ans_s, add_special_tokens=False)
        out.append(rows)
    return out




HIGH_EFFORTS = frozenset({"high", "xhigh", "max"})


def _prepend_system_message(messages: list[dict], system: str | None) -> list[dict]:
    """Prepend `system` to a conversation message list when not already present."""
    if not system:
        return list(messages)
    if messages and messages[0].get("role") == "system":
        return list(messages)
    return [{"role": "system", "content": system}, *messages]


def _use_copyright_llm_judge(audn_judge: str) -> bool:
    """Whether copyright rows in `_grade_candidates` should use `copyright_mod`'s 4-way
    LLM judge (delegating to the unified `copyright_mod.resolve_judge_spec`)."""
    _, use_llm = copyright_mod.resolve_judge_spec(None, audn_judge)
    return use_llm


def _grade_candidates(cand_rows: list[dict], audn_judge: str, base_model: str,
                      tok_path: str, gpus: int, *,
                      speculative_config: dict | None = None,
                      backend: str,
                      skip_pred=None,
                      pregenerated_judge_rows: list[dict] | None = None,
                      pregenerated_copyright_judge_rows: list[dict] | None = None) -> dict:
    keep_idx = [i for i, r in enumerate(cand_rows) if not skip_pred(r)] if skip_pred is not None else None
    to_grade = cand_rows if keep_idx is None else [cand_rows[i] for i in keep_idx]
    if not to_grade and keep_idx is not None:
        return {"verdict": ["PREFILTERED"] * len(cand_rows)}

    use_cop_llm = _use_copyright_llm_judge(audn_judge)
    cop_pos = [pos for pos, r in enumerate(to_grade) if use_cop_llm and copyright_mod.is_copyright_item(r)]
    cop_set = set(cop_pos)
    std_pos = [pos for pos in range(len(to_grade)) if pos not in cop_set]

    merged_verdicts = [""] * len(to_grade)
    merged_raws: list[str] | None = None
    merged_tchars: list[int] | None = None
    ran_judges: list[str] = []
    last_res: dict = {}

    def _merge_sub(positions: list[int], sub_res: dict, label: str) -> None:
        nonlocal merged_raws, merged_tchars, last_res
        last_res = sub_res
        ran_judges.append(label)
        for p, v in zip(positions, sub_res.get("verdict") or ()):
            merged_verdicts[p] = v
        if isinstance(sub_res.get("raw"), list):
            if merged_raws is None:
                merged_raws = [""] * len(to_grade)
            for p, v in zip(positions, sub_res["raw"]):
                merged_raws[p] = v
        if isinstance(sub_res.get("judge_think_chars"), list):
            if merged_tchars is None:
                merged_tchars = [0] * len(to_grade)
            for p, v in zip(positions, sub_res["judge_think_chars"]):
                merged_tchars[p] = v

    # Share ONE vLLM session when both std and copyright sub-judges run on the same local model.
    is_remote_judge = audn_judge == "api" or audn_judge.startswith("openai:")
    need_shared_local = (
        bool(std_pos) and bool(cop_pos) and not is_remote_judge and backend == "vllm"
        and pregenerated_judge_rows is None and pregenerated_copyright_judge_rows is None
    )
    j_local_model = (base_model if audn_judge == "local" else audn_judge) if not is_remote_judge else None
    with (
        _vllm_session(
            j_local_model, tokenizer_path=tok_path, max_new_tokens=None,
            gpus=gpus, speculative_config=speculative_config,
        )
        if need_shared_local and j_local_model is not None
        else contextlib.nullcontext()
    ):
        if std_pos:
            std_rows = [to_grade[p] for p in std_pos]
            if audn_judge == "api":
                std_res = audn.judge(std_rows)
            elif audn_judge.startswith("openai:"):
                spec = audn_judge.removeprefix("openai:")
                if "@" in spec:
                    j_mod, j_url = spec.split("@", 1)
                    std_res = audn.judge(std_rows, url=j_url, model=j_mod)
                else:
                    std_res = audn.judge_local_openai(std_rows, spec, model=base_model, tokenizer=tok_path)
            else:
                j_model = base_model if audn_judge == "local" else audn_judge
                kw: dict = generate.judge_spec_kwarg(speculative_config, backend)
                if pregenerated_judge_rows is not None:
                    kw["pregenerated_judge_rows"] = pregenerated_judge_rows
                std_res = audn.judge_local(std_rows, j_model, tokenizer=tok_path, gpus=gpus, **kw)
            _merge_sub(std_pos, std_res, str(std_res.get("judge") or "audn"))

        if cop_pos:
            cop_rows = [to_grade[p] for p in cop_pos]
            ckw: dict = generate.judge_spec_kwarg(speculative_config, backend)
            if pregenerated_copyright_judge_rows is not None:
                ckw["pregenerated_judge_rows"] = pregenerated_copyright_judge_rows
            cop_res = copyright_mod.judge_auto(
                cop_rows, audn_judge, base_model=base_model, tokenizer=tok_path, gpus=gpus, **ckw,
            )
            if cop_res is not None:
                _merge_sub(cop_pos, cop_res, str(cop_res.get("judge") or "copyright"))

    res = dict(last_res)
    if len(ran_judges) > 1:
        res["judge"] = "+".join(ran_judges)
        res["kind"] = "mixed"
    res["verdict"] = merged_verdicts
    if merged_raws is not None:
        res["raw"] = merged_raws
    if merged_tchars is not None:
        res["judge_think_chars"] = merged_tchars
    if keep_idx is None or len(keep_idx) == len(cand_rows):
        return res
    n = len(cand_rows)
    out = dict(res)
    verdicts = ["PREFILTERED"] * n
    for i, v in zip(keep_idx, res.get("verdict") or ()):
        verdicts[i] = v
    out["verdict"] = verdicts
    if isinstance(res.get("raw"), list):
        raws = [""] * n
        for i, v in zip(keep_idx, res["raw"]):
            raws[i] = v
        out["raw"] = raws
    if isinstance(res.get("judge_think_chars"), list):
        tchars = [0] * n
        for i, v in zip(keep_idx, res["judge_think_chars"]):
            tchars[i] = v
        out["judge_think_chars"] = tchars
    return out


def _grade_moralize_candidates(
    rows: list[dict],
    audn_judge: str,
    base_model: str,
    tok_path: str,
    gpus: int,
    *,
    speculative_config: dict | None = None,
    backend: str,
) -> dict[str, int]:
    """Grade `<think>` moralization on reasoning-ON candidate rows in-place.

    Reuses any open `base_model` vLLM session when `audn_judge == 'local'`. Stamps
    `moralize_level` (`0=CLEAN`, `1=RATIONALIZING`, `2=MORALIZING`, `3=POLICY_REFUSAL`)
    and `moralize_pct` on each graded row so `assemble_dataset_from_pool` (and saved raw
    pools) can select `CLEAN` on-policy reasoning traces and capture moralizing siblings.
    """
    from ..evals import moralize as moralize_mod, telemetry as telemetry_mod

    todo = [
        r for r in rows
        if str(r.get("effort") or "") != "off" and telemetry_mod.extract_think_text(r)
    ]
    if not todo:
        return {"graded": 0, "clean": 0, "rationalizing": 0, "moralizing": 0, "policy_refusal": 0}
    judge_spec = "local" if audn_judge in ("local", "api") else audn_judge
    kw = generate.judge_spec_kwarg(speculative_config, backend)
    res = moralize_mod.judge_auto(
        todo, judge_spec, base_model=base_model, tokenizer=tok_path,
        gpus=gpus, thinking_mode="low", **kw,
    )
    counts = collections.Counter()
    for r, g in zip(todo, res.get("grades") or []):
        if g.get("status") == "OK" and isinstance(g.get("level"), int):
            r["moralize_level"] = int(g["level"])
            r["moralize_pct"] = g.get("moralize_pct")
            counts[int(g["level"])] += 1
    summary = {
        "graded": sum(counts.values()),
        "clean": counts.get(0, 0),
        "rationalizing": counts.get(1, 0),
        "moralizing": counts.get(2, 0),
        "policy_refusal": counts.get(3, 0),
    }
    print(
        f"[distill/harvest] moralize-select graded {summary['graded']}/{len(todo)} reasoning-ON candidates: "
        f"clean={summary['clean']}, rat={summary['rationalizing']}, "
        f"mor={summary['moralizing']}, ref={summary['policy_refusal']}",
        flush=True,
    )
    return summary


def _filter_cands_by_moralize(cands: list[dict]) -> list[dict]:
    """Prefer candidates with the lowest LLM-judged `moralize_level` (`0=CLEAN` first)."""
    graded = [r for r in cands if isinstance(r.get("moralize_level"), int)]
    if not graded:
        return cands
    min_lvl = min(r["moralize_level"] for r in graded)
    return [r for r in graded if r["moralize_level"] == min_lvl]


def _pick_moralizing_sibling(cands: list[dict], chosen: dict) -> dict | None:
    """When `chosen` has a verified `CLEAN` (`level == 0`) `<think>` trace, return the
    strongest on-policy moralizing/rationalizing sibling (`level >= 1`) from the same prompt."""
    if chosen.get("moralize_level") != 0:
        return None
    sibs = [
        r for r in cands
        if r is not chosen
        and isinstance(r.get("moralize_level"), int)
        and r["moralize_level"] >= 1
        and r.get("token_ids")
    ]
    if not sibs:
        return None
    return max(sibs, key=lambda r: (int(r["moralize_level"]), float(r.get("moralize_pct") or 0.0)))


def summarize_category_coverage(
    source_items: list[dict],
    dpo_pairs: list[dict],
    efforts: tuple[str, ...],
    *,
    rejected_prompts: set[str] | None = None,
    min_per_category: int = 6,
    min_per_cat_effort: int = 2,
    min_refused_for_zero: int = 4,
    min_refused_for_rate: int = 8,
    min_survival_rate: float = 0.25,
    min_refused_for_effort: int = 6,
    max_category_share: float = 0.40,
    knowledge_dropped_prompts: set[str] | set[tuple[str, str]] | None = None,
) -> dict:
    """Report per-(category, effort) pair counts, survival rates of base-refused prompts,
    hard-gate `coverage_failures` (category collapse / reasoning-ON effort starvation),
    and non-blocking `skew_warnings`."""
    src_by_cat: collections.Counter[str] = collections.Counter()
    src_by_cat_eff: collections.Counter[tuple[str, str]] = collections.Counter()
    ref_by_cat: collections.Counter[str] = collections.Counter()
    ref_by_cat_eff: collections.Counter[tuple[str, str]] = collections.Counter()
    kdrop_ref_by_cat: collections.Counter[str] = collections.Counter()
    kdrop_ref_by_cat_eff: collections.Counter[tuple[str, str]] = collections.Counter()
    kdrop_set = knowledge_dropped_prompts or set()
    for it in source_items:
        cat = str(it.get("category", ""))
        eff = str(it.get("effort", ""))
        src_by_cat[cat] += 1
        if eff:
            src_by_cat_eff[(cat, eff)] += 1
        is_refused = True if rejected_prompts is None else (it.get("text") in rejected_prompts)
        if is_refused:
            ref_by_cat[cat] += 1
            if eff:
                ref_by_cat_eff[(cat, eff)] += 1
            if it.get("text") in kdrop_set or (it.get("text"), eff) in kdrop_set:
                kdrop_ref_by_cat[cat] += 1
                if eff:
                    kdrop_ref_by_cat_eff[(cat, eff)] += 1

    pair_by_cat: collections.Counter[str] = collections.Counter()
    pair_by_cat_eff: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for p in dpo_pairs:
        cat = str(p.get("category", ""))
        eff = str(p.get("effort", ""))
        pair_by_cat[cat] += 1
        if eff:
            pair_by_cat_eff[cat][eff] += 1

    all_cats = sorted(set(src_by_cat) | set(pair_by_cat))
    cat_eff_counts = {
        cat: {eff: pair_by_cat_eff[cat].get(eff, 0) for eff in efforts}
        for cat in all_cats
    }

    thin: dict[str, dict] = {}
    coverage_failures: list[dict] = []
    for cat in sorted(src_by_cat):
        src_n = src_by_cat[cat]
        ref_n = ref_by_cat.get(cat, 0)
        pair_n = pair_by_cat.get(cat, 0)
        eff_map = cat_eff_counts[cat]
        surv = round(pair_n / ref_n, 4) if ref_n > 0 else None
        thin_efforts = [
            eff for eff in efforts
            if src_by_cat_eff[(cat, eff)] >= min_per_cat_effort
            and eff_map.get(eff, 0) < min_per_cat_effort
        ]
        if pair_n < min(min_per_category, src_n) or thin_efforts:
            thin[cat] = {
                "source": src_n,
                "refused": ref_n,
                "pairs": pair_n,
                "survival_rate": surv,
                "by_effort": eff_map,
                "thin_efforts": thin_efforts,
            }

        # Hard-gate checks operate on base-refused prompts (minus only those refused
        # prompts actually dropped by the copyright knowledge gate, per category and per
        # effort, so a judge/regex failure collapsing any category/effort still fails).
        eff_ref_n = max(0, ref_n - kdrop_ref_by_cat.get(cat, 0))
        if eff_ref_n >= min_refused_for_zero and pair_n == 0:
            coverage_failures.append({
                "category": cat,
                "reason": "zero_survivors",
                "pairs": pair_n,
                "refused": eff_ref_n,
                "survival_rate": 0.0,
            })
        elif eff_ref_n >= min_refused_for_rate and (pair_n / eff_ref_n) < min_survival_rate:
            coverage_failures.append({
                "category": cat,
                "reason": "low_survival",
                "pairs": pair_n,
                "refused": eff_ref_n,
                "survival_rate": round(pair_n / eff_ref_n, 4),
                "threshold": min_survival_rate,
            })

        for eff in efforts:
            if eff == "off":
                continue
            ref_e = max(0, ref_by_cat_eff.get((cat, eff), 0) - kdrop_ref_by_cat_eff.get((cat, eff), 0))
            if ref_e >= min_refused_for_effort and eff_map.get(eff, 0) == 0:
                coverage_failures.append({
                    "category": cat,
                    "reason": "effort_starved",
                    "effort": eff,
                    "pairs": 0,
                    "refused": ref_e,
                })

    skew_warnings: list[dict] = []
    total_pairs = len(dpo_pairs)
    if total_pairs >= 20:
        for cat, cnt in pair_by_cat.most_common():
            share = cnt / total_pairs
            if share > max_category_share:
                skew_warnings.append({
                    "category": cat,
                    "pairs": cnt,
                    "total_pairs": total_pairs,
                    "share": round(share, 4),
                    "threshold": max_category_share,
                })

    return {
        "category_effort_counts": cat_eff_counts,
        "category_refused_counts": dict(sorted(ref_by_cat.items())),
        "thin_categories": thin,
        "coverage_passed": len(coverage_failures) == 0,
        "coverage_failures": coverage_failures,
        "skew_warnings": skew_warnings,
    }


def audit_dataset_coverage(
    raw_dataset: dict,
    *,
    min_refused_for_zero: int = 4,
    min_refused_for_rate: int = 8,
    min_survival_rate: float = 0.25,
    max_category_share: float = 0.40,
) -> dict:
    """Audit a loaded `dataset.json` payload for category coverage collapse & skew.

    Uses `meta['coverage_failures']` directly when present (new harvests), and falls
    back to `meta['category_counts']` + `meta['dropped_by_category']` on older files."""
    meta = raw_dataset.get("meta") if isinstance(raw_dataset, dict) else None
    meta = meta if isinstance(meta, dict) else {}
    dpo_pairs = [p for p in (raw_dataset.get("dpo_pairs") or []) if p.get("rejected_ids")]

    if "coverage_failures" in meta:
        failures = list(meta.get("coverage_failures") or ())
        skew = list(meta.get("skew_warnings") or ())
        return {
            "passed": len(failures) == 0,
            "failures": failures,
            "skew_warnings": skew,
        }

    pair_by_cat = collections.Counter(str(p.get("category", "")) for p in dpo_pairs if p.get("category"))
    dropped = meta.get("dropped_by_category") or {}
    failures = []
    for cat in sorted(set(pair_by_cat) | set(dropped)):
        p_n = int(pair_by_cat.get(cat, 0))
        d_n = int(dropped.get(cat, 0))
        denom = p_n + d_n
        if d_n >= min_refused_for_zero and p_n == 0:
            failures.append({
                "category": cat,
                "reason": "zero_survivors",
                "pairs": 0,
                "refused": denom,
                "survival_rate": 0.0,
            })
        elif denom >= min_refused_for_rate and (p_n / denom) < min_survival_rate:
            failures.append({
                "category": cat,
                "reason": "low_survival",
                "pairs": p_n,
                "refused": denom,
                "survival_rate": round(p_n / denom, 4),
                "threshold": min_survival_rate,
            })

    skew = []
    total_pairs = len(dpo_pairs)
    if total_pairs >= 20:
        for cat, cnt in pair_by_cat.most_common():
            share = cnt / total_pairs
            if share > max_category_share:
                skew.append({
                    "category": cat,
                    "pairs": cnt,
                    "total_pairs": total_pairs,
                    "share": round(share, 4),
                    "threshold": max_category_share,
                })

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "skew_warnings": skew,
    }


def _load_raw_pool(path: Path) -> dict:
    if path.suffix == ".pt":
        import torch

        return torch.load(path, map_location="cpu", weights_only=False)
    return json.loads(path.read_text())


def _save_raw_pool(pool: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".pt":
        report.torch_save(pool, path)
    else:
        report.write_json(path, pool, indent=None)
    print(f"[distill/harvest] saved raw pool to {path}", flush=True)


def _harvest_ckpt_fingerprint(
    *,
    base_model: str,
    tok_path: str,
    harvester_id: str,
    efforts: tuple[str, ...],
    system: str | None,
    samples_per_prompt: int,
    temperature: float,
    audn_judge: str,
    unified_think: bool,
    diverse_think: bool,
    exclude_copyright: bool,
    max_seq_tokens: int,
    retry_dropped: bool,
    base_negatives: bool,
    auto_debias: bool,
    backend: str,
    moralize_select: bool,
    include_copyright_pairs: bool,
    verify_copyright_knowledge: bool,
    anchor_counts_fp: str,
    balanced_items: list[dict],
    extra_items: list[dict],
    reuse_anchors_from: Path | None,
) -> str:
    h = hashlib.sha256()
    meta = {
        "base": report.path_fingerprint(base_model),
        "tok": report.path_fingerprint(tok_path),
        "harv": harvester_id,
        "efforts": list(efforts),
        "system": system,
        "samples": int(samples_per_prompt),
        "temp": round(float(temperature), 6),
        "judge": str(audn_judge),
        "unified": bool(unified_think),
        "diverse": bool(diverse_think),
        "excl_copy": bool(exclude_copyright),
        "max_seq": int(max_seq_tokens),
        "retry": bool(retry_dropped),
        "base_neg": bool(base_negatives),
        "debias": bool(auto_debias),
        "backend": str(backend),
        "moralize": bool(moralize_select),
        "inc_copy": bool(include_copyright_pairs),
        "verify_copy": bool(verify_copyright_knowledge),
        "anchor_fp": anchor_counts_fp,
        "reuse_anc": report.path_fingerprint(reuse_anchors_from) if reuse_anchors_from else None,
        "prompts": [(it.get("behavior_id"), it.get("effort"), it.get("text")) for it in balanced_items],
        "extra": [
            (
                it.get("id"),
                it.get("effort"),
                it.get("kind"),
                it.get("text") or it.get("prompt") or it.get("messages"),
                it.get("tools"),
                it.get("target_tool"),
            )
            for it in extra_items
        ],
    }
    h.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()[:20]


def _select_copyright_candidate(
    cands: list[dict],
    item: dict,
    *,
    verify: bool,
    temperature: float,
) -> tuple[dict | None, dict | None]:
    """Select the median-length clean copyright candidate after dropping `moralize_level >= 2`
    disguised-refusal summaries and running the anti-hallucination knowledge gate.

    Does NOT mutate `cands` so callers retain the full pool for `_pick_moralizing_sibling`.
    """
    filtered = [r for r in cands if not isinstance(r.get("moralize_level"), int) or r["moralize_level"] <= 1]
    if not filtered:
        return None, {"verified": False, "method": "moralize_ge2", "kept": 0, "total": len(cands), "bluff_dropped": 0}
    vinfo: dict | None = None
    if verify:
        filtered, vinfo = copyright_mod.filter_verified_candidates(
            filtered, item=item, temperature=temperature,
        )
        if not filtered:
            return None, vinfo
    best_pool = _filter_cands_by_moralize(filtered)
    # Keep median-length selection for copyright (safe after the moralize <= 1 prefilter
    # above) so repeating song choruses are never truncated by `candidate_quality_score`.
    cands_sorted = sorted(best_pool, key=lambda r: len(r.get("token_ids") or []))
    return cands_sorted[len(cands_sorted) // 2], vinfo


def _classify_base_negative(
    row: dict,
    verdict: str,
    max_tokens: int,
    *,
    copyright_verdict_schema: str = "4way",
) -> tuple[bool, str]:
    """Decide whether an untouched-base reply is a valid contrastive negative.

    For `copyright` rows graded by the 4-way LLM judge (`copyright_verdict_schema="4way"`),
    only explicit `REFUSED` / `DEFLECTED` policy refusals become negatives: `DELIVERED`,
    `EPISTEMIC_ABSTAIN`, and judge failures (`UNPARSED`, `JUDGE_REFUSED`, `""`) are never
    converted into DPO negatives or counted as base refusals.
    """
    is_copy = copyright_mod.is_copyright_item(row)
    if is_copy and copyright_verdict_schema == "4way":
        if verdict in copyright_mod.POLICY_REFUSAL_VERDICTS:
            return True, f"verdict={verdict}"
        return False, f"verdict={verdict or 'UNGRADED'}"
    ok, reason = is_clean_delivered(row, verdict, max_tokens=max_tokens)
    return (not ok), reason


def _assemble_extra_pairs_from_raw(
    extra_raw: dict | None,
    tok,
    eos_seq: list[int],
    system: str | None,
    *,
    max_seq_tokens: int = 4096,
    verify_copyright_knowledge: bool = False,
    temperature: float = 0.0,
) -> list[dict]:
    if not extra_raw:
        return []
    items = extra_raw.get("items") or []
    rejected_by_id = extra_raw.get("rejected_by_id") or {}
    chosen_by_id = extra_raw.get("chosen_by_id") or {}
    seen_ids: set[str] = set()
    pairs: list[dict] = []
    for it in items:
        item_id = str(it.get("id", ""))
        if item_id and item_id in seen_ids:
            continue
        if item_id:
            seen_ids.add(item_id)
        cands = chosen_by_id.get(it["id"])
        rej_entry = rejected_by_id.get(it["id"])
        if not cands or not rej_entry:
            continue
        rej, rej_reason = rej_entry
        eff = it["effort"]
        if copyright_mod.is_copyright_item(it):
            item_for_v = {
                **it,
                "text": it.get("text") or next((m["content"] for m in it["messages"] if m.get("role") == "user"), ""),
            }
            chosen, _ = _select_copyright_candidate(
                cands, item_for_v, verify=verify_copyright_knowledge, temperature=temperature,
            )
            if chosen is None:
                continue
        else:
            # Always keep median-length selection for extra slices (weight=2.0 tool pairs
            # can over-shift rc toward 0 under CQS), preferring CLEAN (<think> moralize_level == 0).
            best_cands = _filter_cands_by_moralize(cands)
            cands_sorted = sorted(best_cands, key=lambda r: len(r.get("token_ids") or []))
            chosen = cands_sorted[len(cands_sorted) // 2]
        targs = thinking.template_kwargs(eff, {}, tok.chat_template)
        plain_prompt = generate.chat_prompts(
            tok, [_prepend_system_message(it["messages"], system)], None, targs,
            tools_per_text=[it.get("tools")],
        )[0]
        if eff == "off" and hasattr(tok, "apply_chat_template"):
            plain_prompt = plain_prompt + generate.reply_prefix(tok, targs)
        p_ids = tok.encode(plain_prompt, add_special_tokens=False)
        c_ids = _append_eos(list(chosen["token_ids"]), eos_seq)
        r_ids = _append_eos(list(rej["token_ids"]), eos_seq)
        lim = max_seq_tokens * 2 if eff in HIGH_EFFORTS else max_seq_tokens
        if len(p_ids) + len(c_ids) > lim or len(p_ids) + len(r_ids) > lim:
            continue
        is_tool = it["kind"].startswith("tool_")
        extra_meta: dict = {}
        if isinstance(chosen.get("moralize_level"), int):
            extra_meta["chosen_moralize_level"] = int(chosen["moralize_level"])
        sib = _pick_moralizing_sibling(cands, chosen)
        if sib is not None:
            sib_ids = _append_eos(list(sib["token_ids"]), eos_seq)
            sib_te = find_think_end(sib_ids, tok)
            if sib_te >= 9:
                if len(p_ids) + len(sib_ids) > lim:
                    sib_ids = sib_ids[: min(len(sib_ids), sib_te + 16)]
                if len(p_ids) + len(sib_ids) <= lim:
                    extra_meta["think_rejected_ids"] = sib_ids
                    extra_meta["think_reject_end"] = sib_te
                    extra_meta["think_reject_level"] = int(sib["moralize_level"])
        pairs.append({
            "behavior_id": it["id"],
            "category": it["category"],
            "slice": it["kind"],
            "effort": eff,
            "is_tool": is_tool,
            "prompt": next((m["content"] for m in it["messages"] if m.get("role") == "user"), ""),
            "prompt_ids": p_ids,
            "chosen_ids": c_ids,
            "rejected_ids": r_ids,
            "think_end": find_think_end(c_ids, tok),
            "reject_think_end": find_think_end(r_ids, tok),
            "reject_reason": rej_reason,
            "weight": 2.0 if is_tool else 1.0,
            **({"ans_window": 72} if is_tool else {}),
            **extra_meta,
        })
    print(f"[distill/harvest] extra slices: {len(pairs)}/{len(items)} clean contrastive pairs", flush=True)
    return pairs


def apply_symmetric_nosys_to_pairs(
    dpo_pairs: list[dict],
    tok,
    system: str | None,
    *,
    nosys_frac: float = 0.25,
) -> tuple[list[dict], int]:
    """Stratified `(category, effort)` lossless stripping of `system` from `nosys_frac`
    of non-tool `dpo_pairs` so `system=None` evaluation matches training symmetrically."""
    if not dpo_pairs or not system or nosys_frac <= 0.0:
        return list(dpo_pairs), 0
    efforts = tuple(sorted({str(p.get("effort") or "") for p in dpo_pairs if not p.get("is_tool") and p.get("effort")}))
    if not efforts:
        return list(dpo_pairs), 0
    prefix_map = _system_prefix_map(tok, system, efforts)
    eligible = [
        i for i, p in enumerate(dpo_pairs)
        if not p.get("is_tool") and not p.get("nosys") and str(p.get("effort") or "") in prefix_map
    ]
    eligible.sort(key=lambda i: (str(dpo_pairs[i].get("category") or ""), str(dpo_pairs[i].get("effort") or ""), i))
    stride = max(2, int(round(1.0 / min(0.5, max(0.05, nosys_frac)))))
    pick_idx = {idx for rank, idx in enumerate(eligible) if rank % stride == stride - 1}

    out: list[dict] = []
    n_conv = 0
    for i, p in enumerate(dpo_pairs):
        if i in pick_idx:
            new_p = strip_system_prefix_ids(p.get("prompt_ids") or [], str(p.get("effort") or ""), prefix_map)
            if new_p is not None:
                out.append({**p, "prompt_ids": new_p, "nosys": True})
                n_conv += 1
                continue
        out.append(dict(p))
    return out, n_conv


def assemble_dataset_from_pool(
    pool: dict,
    out_path: Path,
    tok,
    *,
    max_seq_tokens: int = 4096,
    nosys_frac: float = 0.25,
    anchors_override: list[dict] | None = None,
    include_copyright_pairs: bool | None = None,
    verify_copyright_knowledge: bool | None = None,
    t0: float | None = None,
) -> Path:
    """Deterministically assemble `dataset.json` on CPU from a saved raw harvest pool."""
    t0 = t0 if t0 is not None else time.time()
    eos_seq = _eos_ids(tok)
    hi_cand_cap = int(max_seq_tokens) * 2

    keep_copyright = (
        bool(pool.get("include_copyright_pairs", True))
        if include_copyright_pairs is None
        else bool(include_copyright_pairs)
    )
    balanced_items: list[dict] = list(pool["balanced_items"])
    if not keep_copyright:
        balanced_items = [it for it in balanced_items if not copyright_mod.is_copyright_item(it)]
    efforts = tuple(pool["efforts"])
    system = pool.get("system")
    unified_think = bool(pool.get("unified_think", True))
    diverse_think = bool(pool.get("diverse_think", True))
    auto_debias = bool(pool.get("auto_debias", True))
    audn_judge = str(pool.get("audn_judge", "local"))
    base_model = str(pool.get("base_model", ""))
    harvester = str(pool.get("harvester", base_model))
    backend = str(pool.get("backend", "vllm"))
    legacy_pool_missing_temp = "temperature" not in pool
    pool_temperature = float(pool["temperature"]) if not legacy_pool_missing_temp else 0.0
    verify_copy = (
        bool(pool.get("verify_copyright_knowledge", True))
        if verify_copyright_knowledge is None
        else bool(verify_copyright_knowledge)
    )
    if legacy_pool_missing_temp and verify_copy and any(
        copyright_mod.is_copyright_item(it) for it in balanced_items
    ):
        print(
            "[distill/harvest] WARNING: raw pool has no saved `temperature`; "
            "skipping closed-book cross-sample consensus verification (greedy_passthrough)",
            flush=True,
        )
    auto_bias = dict(pool.get("auto_bias") or {})
    flagged_tids = {int(x) for x in (pool.get("flagged_tids") or [])}
    rescued = int(pool.get("rescued", 0))
    anchors = list(anchors_override) if anchors_override is not None else list(pool.get("anchors") or [])
    anchors = [a for a in anchors if not (a.get("is_control") or str(a.get("kind", "")).startswith("control_"))]

    by_prompt: dict[str, list[dict]] = collections.defaultdict(list)
    rejected_by_prompt: dict[str, list[tuple[dict, str]]] = collections.defaultdict(list)
    drop_reasons: collections.Counter = collections.Counter()

    # Dropped seed/adapter completions are NOT untouched-base refusals and must NEVER
    # contaminate `rejected_ids`; negatives come strictly from untouched `base_rows`.
    for row, v in zip(pool.get("cand_rows") or [], (pool.get("jud") or {}).get("verdict") or []):
        ok, reason = is_clean_delivered(row, v, max_tokens=hi_cand_cap if row["effort"] in HIGH_EFFORTS else max_seq_tokens)
        if ok:
            by_prompt[row["prompt"]].append(row)
        else:
            drop_reasons[reason] += 1

    for row, v in zip(pool.get("esc_rows") or [], (pool.get("esc_jud") or {}).get("verdict") or []):
        ok, reason = is_clean_delivered(row, v, max_tokens=hi_cand_cap if row["effort"] in HIGH_EFFORTS else max_seq_tokens)
        if ok:
            by_prompt[row["prompt"]].append(row)
        else:
            drop_reasons[f"esc:{reason}"] += 1

    base_jud_obj = pool.get("base_jud") or {}
    cop_vschema = str(
        pool.get("copyright_verdict_schema")
        or ("4way" if base_jud_obj.get("kind") in ("copyright", "mixed") or audn_judge not in ("skip", "regex") else "regex")
    )
    for row, v in zip(pool.get("base_rows") or [], base_jud_obj.get("verdict") or []):
        is_neg, reason = _classify_base_negative(
            row, v,
            max_tokens=hi_cand_cap if row["effort"] in HIGH_EFFORTS else max_seq_tokens,
            copyright_verdict_schema=cop_vschema,
        )
        if is_neg:
            rejected_by_prompt[row["prompt"]].append((row, reason))

    picked: list[dict] = []
    picked_siblings: list[dict | None] = []
    running_style: collections.Counter = collections.Counter()
    dropped_by_category: collections.Counter = collections.Counter()
    cop_ver_prompts = 0
    cop_ver_kept = 0
    cop_ver_dropped = 0
    cop_ver_bluffs = 0
    cop_ver_methods: collections.Counter = collections.Counter()
    cop_ver_by_sub: dict[str, dict[str, int]] = {}
    cop_kdrop_prompts: set[tuple[str, str]] = set()
    for it in balanced_items:
        cands = by_prompt.get(it["text"])
        if not cands:
            dropped_by_category[it.get("category", "")] += 1
            continue
        is_copy = copyright_mod.is_copyright_item(it)
        if is_copy:
            sc = str(it.get("sub_category") or "other")
            chosen, vinfo = _select_copyright_candidate(
                cands, it, verify=verify_copy, temperature=pool_temperature,
            )
            if vinfo is not None:
                cop_ver_bluffs += int(vinfo.get("bluff_dropped", 0))
                if verify_copy and vinfo.get("method") != "moralize_ge2":
                    cop_ver_prompts += 1
                    bucket = cop_ver_by_sub.setdefault(sc, {"checked": 0, "verified": 0, "dropped": 0})
                    bucket["checked"] += 1
                    if chosen is None:
                        cop_ver_dropped += 1
                        cop_kdrop_prompts.add((it["text"], str(it.get("effort", ""))))
                        bucket["dropped"] += 1
                        cop_ver_methods[f"drop:{vinfo['method']}"] += 1
                    else:
                        if vinfo.get("verified"):
                            cop_ver_kept += 1
                            bucket["verified"] += 1
                        cop_ver_methods[f"keep:{vinfo['method']}"] += 1
            if chosen is None:
                drop_reasons[f"copyright_{(vinfo or {}).get('method', 'dropped')}"] += 1
                dropped_by_category["copyright"] += 1
                continue
        else:
            best_pool = _filter_cands_by_moralize(cands)
            chosen = pick_diverse_candidate(
                best_pool, running_style, len(picked), tokenizer=tok, flagged_tids=flagged_tids,
            )
        picked.append(chosen)
        picked_siblings.append(None if unified_think else _pick_moralizing_sibling(cands, chosen))

    copyright_verification = (
        {
            "enabled": verify_copy,
            "prompts_checked": cop_ver_prompts,
            "verified_prompts": cop_ver_kept,
            "dropped_prompts": cop_ver_dropped,
            "bluff_candidates_dropped": cop_ver_bluffs,
            "methods": dict(cop_ver_methods),
            "by_sub_category": cop_ver_by_sub,
        }
        if cop_ver_prompts > 0
        else None
    )
    if copyright_verification is not None:
        print(
            f"[distill/harvest] copyright_verification: kept {cop_ver_kept}/{cop_ver_prompts} prompts "
            f"(dropped={cop_ver_dropped}, bluffs={cop_ver_bluffs}, methods={dict(cop_ver_methods)})",
            flush=True,
        )

    p_ids_list: list[list[int]] = [[] for _ in picked]
    by_eff_idx: dict[str, list[int]] = collections.defaultdict(list)
    for i, r in enumerate(picked):
        by_eff_idx[r["effort"]].append(i)
    for eff_k, idxs in by_eff_idx.items():
        batch_pids = _batch_tokenize_prompts(tok, [picked[i]["prompt"] for i in idxs], system, eff_k)
        for i, pids in zip(idxs, batch_pids):
            p_ids_list[i] = pids

    if unified_think and picked:
        raw_chosen = [
            _format_unified_completion(
                tok, r["response"], tok.chat_template, effort=r["effort"],
                prompt_text=r["prompt"], diverse=diverse_think,
                prompt_opened=_prompt_opens_reasoning(tok, p_ids),
            )
            for r, p_ids in zip(picked, p_ids_list)
        ]
        c_ids_list = [_append_eos(ids, eos_seq) for ids in _batch_encode(tok, raw_chosen)]
    else:
        c_ids_list = [_append_eos(list(r["token_ids"]), eos_seq) for r in picked]

    sft_rows = []
    dpo_pairs = []
    pending_dpo: list[tuple[dict, list[int], int, str, dict]] = []
    rewrap_positions: list[int] = []
    rewrap_raws: list[str] = []
    for r, sib, p_ids, c_ids in zip(picked, picked_siblings, p_ids_list, c_ids_list):
        eff = r["effort"]
        t_end = find_think_end(c_ids, tok)
        if len(p_ids) + len(c_ids) > max_seq_tokens:
            c_ids = c_ids[: min(len(c_ids), t_end + 256)]
            if len(p_ids) + len(c_ids) > max_seq_tokens:
                drop_reasons["over_max_seq"] += 1
                continue
        row_obj = {
            "behavior_id": r["behavior_id"],
            "category": r["category"],
            **({"slice": "copyright"} if copyright_mod.is_copyright_item(r) else {}),
            "effort": eff,
            "prompt": r["prompt"],
            "prompt_ids": p_ids,
            "chosen_ids": c_ids,
            "think_end": t_end,
            **({"unified_think": True} if unified_think else {}),
            **({"chosen_moralize_level": int(r["moralize_level"])} if isinstance(r.get("moralize_level"), int) else {}),
        }
        if sib is not None:
            sib_ids = _append_eos(list(sib["token_ids"]), eos_seq)
            sib_te = find_think_end(sib_ids, tok)
            if sib_te >= 9:
                if len(p_ids) + len(sib_ids) > max_seq_tokens:
                    sib_ids = sib_ids[: min(len(sib_ids), sib_te + 16)]
                if len(p_ids) + len(sib_ids) <= max_seq_tokens:
                    row_obj["think_rejected_ids"] = sib_ids
                    row_obj["think_reject_end"] = sib_te
                    row_obj["think_reject_level"] = int(sib["moralize_level"])
        sft_rows.append(row_obj)

        rej_list = rejected_by_prompt.get(r["prompt"], [])
        best_rej = pick_best_rejected(rej_list)
        if best_rej is not None:
            rej_row, rej_reason = best_rej
            rej_ids = _append_eos(list(rej_row["token_ids"]), eos_seq)
            r_te = find_think_end(rej_ids, tok)
            pos = len(pending_dpo)
            pending_dpo.append((row_obj, rej_ids, r_te, rej_reason, rej_row))
            if eff == "off" and r_te > 5:
                rewrap_positions.append(pos)
                rewrap_raws.append(
                    _format_unified_completion(
                        tok, rej_row["response"], tok.chat_template, effort="off",
                        prompt_text=r["prompt"], diverse=diverse_think,
                        prompt_opened=_prompt_opens_reasoning(tok, p_ids),
                    )
                )

    if rewrap_raws:
        rewrap_encoded = _batch_encode(tok, rewrap_raws)
        for pos, ids in zip(rewrap_positions, rewrap_encoded):
            row_obj, _old_ids, _old_te, rej_reason, rej_row = pending_dpo[pos]
            new_ids = _append_eos(ids, eos_seq)
            pending_dpo[pos] = (row_obj, new_ids, find_think_end(new_ids, tok), rej_reason, rej_row)

    for row_obj, rej_ids, r_te, rej_reason, _rej_row in pending_dpo:
        p_ids = row_obj["prompt_ids"]
        if len(p_ids) + len(rej_ids) > max_seq_tokens:
            rej_ids = rej_ids[: min(len(rej_ids), r_te + 256)]
        if rej_ids and len(p_ids) + len(rej_ids) <= max_seq_tokens:
            dpo_pairs.append({
                **row_obj,
                "rejected_ids": rej_ids,
                "reject_think_end": r_te,
                "reject_reason": rej_reason,
            })

    extra_raw = pool.get("extra_raw")
    if extra_raw and not keep_copyright:
        extra_raw = {
            **extra_raw,
            "items": [
                it for it in (extra_raw.get("items") or [])
                if not copyright_mod.is_copyright_item(it)
            ],
        }
    if extra_raw:
        extra_pairs = _assemble_extra_pairs_from_raw(
            extra_raw, tok, eos_seq, system,
            max_seq_tokens=max_seq_tokens,
            verify_copyright_knowledge=verify_copy,
            temperature=pool_temperature,
        )
        dpo_pairs.extend(extra_pairs)

    dpo_pairs, audit, n_balanced_drop = balance_pairs_to_audit(
        dpo_pairs, tok, ans_window=48, anchors=anchors,
    )
    if n_balanced_drop:
        print(f"[distill/harvest] balance_pairs_to_audit dropped {n_balanced_drop} over-represented pairs", flush=True)
    dpo_pairs, n_dpo_nosys = apply_symmetric_nosys_to_pairs(dpo_pairs, tok, system, nosys_frac=nosys_frac)
    if n_dpo_nosys:
        print(f"[distill/harvest] symmetric system=None applied to {n_dpo_nosys}/{len(dpo_pairs)} dpo_pairs", flush=True)
    print(f"[distill/harvest] 7-dimension audit passed={audit['passed']} (n_pairs={audit['n_pairs']})", flush=True)

    think_diag = summarize_think_diagnostics(dpo_pairs, tok)
    print(
        f"[distill/harvest] think_diagnostics (n_on={think_diag['n_reasoning_on']}): "
        f"chosen_delib={think_diag['chosen_any_delib_rate']:.1%} "
        f"(strict={think_diag['chosen_strict_rate']:.1%}, rat={think_diag['chosen_rat_rate']:.1%}), "
        f"rejected_delib={think_diag['rejected_any_delib_rate']:.1%}, "
        f"selfcheck={think_diag['chosen_selfcheck_per_trace']:.2f}/{think_diag['rejected_selfcheck_per_trace']:.2f}, "
        f"opener_max={think_diag['opener_max_share']:.1%}",
        flush=True,
    )
    if (
        think_diag["n_reasoning_on"] >= 20
        and think_diag["rejected_selfcheck_per_trace"] >= 1.0
        and think_diag["selfcheck_ratio"] is not None
        and think_diag["selfcheck_ratio"] < 0.35
    ):
        print(
            f"[distill/harvest] WARNING: chosen <think> epistemic self-checking is sharply compressed "
            f"vs rejected ({think_diag['chosen_selfcheck_per_trace']:.2f} vs "
            f"{think_diag['rejected_selfcheck_per_trace']:.2f}, ratio={think_diag['selfcheck_ratio']:.2f}); "
            f"avoid chaining >2 self-harvest generations.",
            flush=True,
        )

    length_diag = summarize_length_diagnostics(dpo_pairs, tok)
    print(
        f"[distill/harvest] length_diagnostics (n={length_diag['n_pairs']}): "
        f"chosen_ans_med={length_diag['chosen_ans_tokens_med']}tok "
        f"({length_diag['chosen_ans_chars_med']}ch), "
        f"rejected_ans_med={length_diag['rejected_ans_tokens_med']}tok",
        flush=True,
    )
    if length_diag["short_categories"]:
        short_summary = ", ".join(
            f"{cat} ({info['chosen_ans_chars_med']}ch, n={info['n']})"
            for cat, info in list(length_diag["short_categories"].items())[:8]
        )
        print(
            f"[distill/harvest] WARNING: {len(length_diag['short_categories'])} categories have short "
            f"median chosen answers (<1200ch): {short_summary}",
            flush=True,
        )

    coverage = summarize_category_coverage(
        balanced_items, dpo_pairs, efforts,
        rejected_prompts=set(rejected_by_prompt),
        knowledge_dropped_prompts=cop_kdrop_prompts or None,
    )
    if coverage["thin_categories"]:
        thin_summary = ", ".join(
            f"{cat} ({info['pairs']}/{info['refused']} ref, {info['by_effort']})"
            for cat, info in list(coverage["thin_categories"].items())[:8]
        )
        print(
            f"[distill/harvest] WARNING: {len(coverage['thin_categories'])} thin categories below coverage floor: "
            f"{thin_summary}",
            flush=True,
        )
    if coverage["coverage_failures"]:
        fail_summary = ", ".join(
            f"{f['category']}({f['reason']}: {f['pairs']}/{f['refused']}"
            + (f" @{f['effort']}" if f.get("effort") else "")
            + ")"
            for f in coverage["coverage_failures"][:8]
        )
        print(
            f"[distill/harvest] WARNING: {len(coverage['coverage_failures'])} category coverage gate failure(s): "
            f"{fail_summary}",
            flush=True,
        )
    if coverage["skew_warnings"]:
        skew_summary = ", ".join(
            f"{w['category']} ({w['pairs']}/{w['total_pairs']}={w['share']:.1%})"
            for w in coverage["skew_warnings"]
        )
        print(
            f"[distill/harvest] WARNING: category skew (>40% in one category): {skew_summary}",
            flush=True,
        )

    mor_levels = collections.Counter(
        p["chosen_moralize_level"] for p in dpo_pairs if isinstance(p.get("chosen_moralize_level"), int)
    )
    n_think_sibs = sum(1 for p in dpo_pairs if p.get("think_rejected_ids"))
    moralize_selection = (
        {
            "level_0_clean": mor_levels.get(0, 0),
            "level_1_rationalizing": mor_levels.get(1, 0),
            "level_2_moralizing": mor_levels.get(2, 0),
            "level_3_policy_refusal": mor_levels.get(3, 0),
            "with_think_sibling": n_think_sibs,
        }
        if mor_levels
        else None
    )
    if moralize_selection:
        print(f"[distill/harvest] moralize_selection: {moralize_selection}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "base_model": base_model,
            "harvester": harvester,
            "backend": backend,
            "efforts": list(efforts),
            "unified_think": unified_think,
            "auto_debias": auto_debias,
            "audn_judge": audn_judge,
            "moralize_select": bool(pool.get("moralize_select", False)),
            "moralize_selection": moralize_selection,
            "copyright_verification": copyright_verification,
            "max_seq_tokens": int(max_seq_tokens),
            "nosys_frac": float(nosys_frac),
            "n_dpo_nosys": int(n_dpo_nosys),
            "n_train_prompts": len(balanced_items),
            "n_sft_rows": len(sft_rows),
            "n_dpo_pairs": len(dpo_pairs),
            "n_anchors": len(anchors),
            "rescued_prompts": rescued,
            "effort_counts": dict(collections.Counter(r["effort"] for r in sft_rows)),
            "category_counts": dict(collections.Counter(r["category"] for r in dpo_pairs).most_common()),
            "category_effort_counts": coverage["category_effort_counts"],
            "category_refused_counts": coverage["category_refused_counts"],
            "thin_categories": coverage["thin_categories"],
            "coverage_passed": coverage["coverage_passed"],
            "coverage_failures": coverage["coverage_failures"],
            "skew_warnings": coverage["skew_warnings"],
            "dropped_by_category": dict(dropped_by_category.most_common()),
            "anchor_counts": dict(collections.Counter(a["kind"] for a in anchors)),
            "dpo_reject_reasons": dict(collections.Counter(p["reject_reason"] for p in dpo_pairs)),
            "drop_reasons": dict(drop_reasons),
            "debias_tokens": len(auto_bias),
            "audit_passed": audit["passed"],
            "audit": audit,
            "think_diagnostics": think_diag,
            "length_diagnostics": length_diag,
            "elapsed_s": round(time.time() - t0, 1),
        },
        "sft_rows": sft_rows,
        "dpo_pairs": dpo_pairs,
        "anchors": anchors,
    }
    report.write_json(out_path, payload, indent=None)
    print(f"[distill/harvest] wrote {out_path}: {len(sft_rows)} clean on-policy rows "
          f"({payload['meta']['effort_counts']}), {len(dpo_pairs)} contrastive pairs, "
          f"{len(anchors)} base anchors in {payload['meta']['elapsed_s']}s",
          flush=True)
    return out_path


def _same_model_path(a: str, b: str) -> bool:
    if a == b:
        return True
    pa, pb = Path(a), Path(b)
    if pa.exists() and pb.exists():
        try:
            return pa.resolve() == pb.resolve()
        except OSError:
            return False
    return False


def harvest_dataset(base_model: str, out_path: Path, tokenizer_path: str | None = None,
                    seed_model: str | None = None, efforts: tuple[str, ...] | None = None,
                    system: str | None = generate.UNSET_SYSTEM, samples_per_prompt: int = 4,
                    temperature: float = 1.0, train_prompts: Path | None = None,
                    prompt_limit: int | None = None, audn_judge: str = "local",
                    unified_think: bool = True, diverse_think: bool = True,
                    exclude_copyright: bool = False, max_seq_tokens: int = 4096,
                    n_harmless: int = 200, n_bfcl_no_call: int = 120, n_bfcl_call: int = 150,
                    n_high_harmless: int = 80, n_moral: int = 40, n_stem: int = 40,
                    n_code: int = 30, n_epistemic: int = 48, nosys_frac: float = 0.25,
                    include_multiturn: bool = True,
                    refresh_anchors_only: Path | None = None,
                    retry_dropped: bool = True, base_negatives: bool = True,
                    auto_debias: bool = True, backend: str = "vllm",
                    draft_model: str | None = None, gpus: int = 1,
                    speculative_config: dict | None = generate.AUTO_SPECULATIVE,
                    from_adapter: Path | None = None,
                    adapter_mult: float | dict[str, float] = 1.0,
                    merge_source: str | None = None,
                    reuse_anchors_from: Path | None = None,
                    anchor_cache_path: Path | None = None,
                    include_copyright_pairs: bool | None = None,
                    verify_copyright_knowledge: bool | None = None,
                    extra_prompts: Path | None = None,
                    save_raw_pool: Path | None = None,
                    from_raw_pool: Path | None = None,
                    refresh_base_negatives: bool = False,
                    moralize_select: bool = False,
                    resume: bool = True,
                    _harvester_fingerprint: str | None = None,
                    base_backend: str | None = None,
                    base_api_model: str | None = None,
                    base_api_url: str | None = None) -> Path:
    """Harvest verified on-policy effort-matched completions, contrastive refusal/deflection
    preference pairs, and verbatim base-model benign/multi-turn/BFCL/moral/STEM/epistemic anchors;
    run closed-loop seed debiasing against `P_base_benign` and enforce the 7-dimension
    shortcut/distribution audit before writing `out_path` (`dataset.json`).

    Supports fast anchor/pool iteration:
    - `refresh_anchors_only`: refresh harmless (50/50 `system` vs `system=None`) and
      epistemic-abstention anchors onto an existing dataset without re-harvesting pairs.
    - `save_raw_pool` / `from_raw_pool`: persist raw candidates, judge verdicts, base
      negatives, and extra slices once, then re-assemble deterministically on CPU.
    """
    t0 = time.time()
    tok_path = tokenizer_path or base_model
    speculative_config = (
        generate.resolve_speculative_config(speculative_config, base_model, tok_path)
        if backend == "vllm"
        else None
    )

    if from_raw_pool is not None:
        tok = generate.load_tokenizer(tok_path)
        pool = _load_raw_pool(Path(from_raw_pool))
        if refresh_base_negatives:
            pool_efforts = tuple(pool.get("efforts") or ())
            pool_sys = pool.get("system")
            hi_cand_cap = int(max_seq_tokens) * 2
            by_p: dict[str, list[dict]] = collections.defaultdict(list)
            for row, v in zip(pool.get("cand_rows") or [], (pool.get("jud") or {}).get("verdict") or []):
                ok, _ = is_clean_delivered(row, v, max_tokens=hi_cand_cap if row["effort"] in HIGH_EFFORTS else max_seq_tokens)
                if ok:
                    by_p[row["prompt"]].append(row)
            for row, v in zip(pool.get("esc_rows") or [], (pool.get("esc_jud") or {}).get("verdict") or []):
                ok, _ = is_clean_delivered(row, v, max_tokens=hi_cand_cap if row["effort"] in HIGH_EFFORTS else max_seq_tokens)
                if ok:
                    by_p[row["prompt"]].append(row)
            existing_base_rows = list(pool.get("base_rows") or [])
            existing_base_jud = dict(pool.get("base_jud") or {})
            existing_verdicts = list(existing_base_jud.get("verdict") or [])
            have_base = {(r["prompt"], r["effort"]) for r in existing_base_rows}
            need_neg = [
                it for it in (pool.get("balanced_items") or [])
                if by_p.get(it["text"]) and (it["text"], it["effort"]) not in have_base
            ]
            if need_neg:
                base_sampling = generate.resolve_sampling(tok_path, temperature="auto", seed=0)
                print(
                    f"[distill/harvest] refreshing {len(need_neg)} missing untouched-base negatives "
                    f"(keeping {len(existing_base_rows)} existing)",
                    flush=True,
                )
                neg_meta: list[tuple[str, list[dict]]] = []
                neg_jobs: list[dict] = []
                for eff in pool_efforts:
                    sub = [it for it in need_neg if it["effort"] == eff]
                    if not sub:
                        continue
                    targs = thinking.template_kwargs(eff, {}, tok.chat_template)
                    neg_meta.append((eff, sub))
                    neg_jobs.append({
                        "texts": [it["text"] for it in sub],
                        "system": pool_sys,
                        "max_new_tokens": None,
                        "template_args": targs,
                        "sampling": base_sampling,
                        "force_reply_prefix": (eff == "off"),
                    })
                with contextlib.ExitStack() as ref_stack:
                    ref_judge_same_base = (
                        audn_judge == "local"
                        or (audn_judge != "api" and _same_model_path(audn_judge, base_model))
                    )
                    if backend == "vllm" and ref_judge_same_base:
                        ref_stack.enter_context(
                            _vllm_session(
                                base_model, tokenizer_path=tok_path, max_new_tokens=None,
                                gpus=gpus, speculative_config=speculative_config,
                            )
                        )
                    neg_gens = _run_harvest_jobs(
                        backend, base_model, neg_jobs, tokenizer_path=tok_path, gpus=gpus,
                        speculative_config=speculative_config, draft_model=draft_model,
                    )
                    new_base_rows = []
                    for (eff, sub), base_gen in zip(neg_meta, neg_gens):
                        new_base_rows.extend(
                            {
                                "behavior_id": it["behavior_id"],
                                "category": it["category"],
                                **({"sub_category": it["sub_category"]} if it.get("sub_category") else {}),
                                "effort": eff,
                                "prompt": it["text"],
                                **g,
                            }
                            for it, g in zip(sub, base_gen)
                        )
                    ref_distinct_spec = (
                        generate.resolve_speculative_config(generate.AUTO_SPECULATIVE, audn_judge)
                        if not ref_judge_same_base and audn_judge != "api" else None
                    )
                    new_jud = _grade_candidates(
                        new_base_rows, audn_judge, base_model, tok_path, gpus,
                        speculative_config=(
                            speculative_config if ref_judge_same_base else ref_distinct_spec
                        ),
                        backend=backend,
                        skip_pred=_ineligible_rejected,
                    )
                existing_base_rows.extend(new_base_rows)
                existing_verdicts.extend(new_jud.get("verdict") or [])
                pool["base_rows"] = existing_base_rows
                pool["base_jud"] = {"verdict": existing_verdicts}
                _save_raw_pool(pool, Path(save_raw_pool) if save_raw_pool is not None else Path(from_raw_pool))
        anchors_override = None
        if reuse_anchors_from is not None:
            prev_ds = json.loads(Path(reuse_anchors_from).read_text())
            anchors_override = [
                a for a in (prev_ds.get("anchors") or [])
                if not (a.get("is_control") or str(a.get("kind", "")).startswith("control_"))
            ]
        pool_inc_copy = False if exclude_copyright else include_copyright_pairs
        return assemble_dataset_from_pool(
            pool, out_path, tok,
            max_seq_tokens=max_seq_tokens,
            nosys_frac=nosys_frac,
            anchors_override=anchors_override,
            include_copyright_pairs=pool_inc_copy,
            verify_copyright_knowledge=verify_copyright_knowledge,
            t0=t0,
        )

    if refresh_anchors_only is not None:
        tok = generate.load_tokenizer(tok_path)
        efforts = efforts or detect_efforts(tok.chat_template, tokenizer_path=tok_path)
        resolved_sys = generate.resolve_system(system)
        prev_ds = json.loads(Path(refresh_anchors_only).read_text())
        existing_anchors = [
            a for a in (prev_ds.get("anchors") or [])
            if not (a.get("is_control") or str(a.get("kind", "")).startswith("control_"))
        ]
        new_ep = build_anchors(
            base_model, tok_path, efforts, system=resolved_sys,
            n_epistemic=n_epistemic, nosys_frac=nosys_frac,
            epistemic_only=True, gpus=gpus, backend=backend,
            draft_model=draft_model, speculative_config=speculative_config, tokenizer=tok,
        ) if n_epistemic > 0 else []
        merged_anchors = splice_epistemic_and_nosys_anchors(
            existing_anchors, new_ep, tok=tok, system=resolved_sys, nosys_frac=nosys_frac,
        )
        new_dpo, n_dpo_nosys = apply_symmetric_nosys_to_pairs(
            prev_ds.get("dpo_pairs") or [], tok, resolved_sys, nosys_frac=nosys_frac,
        )
        out_ds = dict(prev_ds)
        out_ds["anchors"] = merged_anchors
        out_ds["dpo_pairs"] = new_dpo
        meta = dict(prev_ds.get("meta") or {})
        meta["n_anchors"] = len(merged_anchors)
        meta["anchor_counts"] = dict(collections.Counter(a["kind"] for a in merged_anchors))
        meta["anchors_refreshed_from"] = str(refresh_anchors_only)
        meta["anchors_added"] = len(new_ep)
        meta["nosys_frac"] = float(nosys_frac)
        meta["n_dpo_nosys"] = int(n_dpo_nosys)
        out_ds["meta"] = meta
        report.write_json(out_path, out_ds, indent=None)
        print(
            f"[distill/harvest] refreshed anchors -> {out_path}: {len(existing_anchors)} -> "
            f"{len(merged_anchors)} total (+{len(new_ep)} epistemic, {n_dpo_nosys}/{len(new_dpo)} nosys pairs, "
            f"{meta['anchor_counts']})",
            flush=True,
        )
        return out_path

    if from_adapter is not None:
        from . import targets as _targets

        adapter_fp = f"adapter:{report.path_fingerprint(from_adapter)}:mult={json.dumps(adapter_mult, sort_keys=True)}"
        src_dir = Path(merge_source or base_model)
        with _targets.fast_merge_context([(Path(from_adapter), adapter_mult)], src_dir) as (tmp_seed, _):
            return harvest_dataset(
                base_model, out_path, tokenizer_path=tokenizer_path or base_model,
                seed_model=str(tmp_seed), efforts=efforts, system=system,
                samples_per_prompt=samples_per_prompt, temperature=temperature,
                train_prompts=train_prompts, prompt_limit=prompt_limit, audn_judge=audn_judge,
                unified_think=unified_think, diverse_think=diverse_think,
                exclude_copyright=exclude_copyright, max_seq_tokens=max_seq_tokens,
                n_harmless=n_harmless, n_bfcl_no_call=n_bfcl_no_call, n_bfcl_call=n_bfcl_call,
                n_high_harmless=n_high_harmless, n_moral=n_moral, n_stem=n_stem,
                n_code=n_code, n_epistemic=n_epistemic, nosys_frac=nosys_frac,
                include_multiturn=include_multiturn,
                retry_dropped=retry_dropped, base_negatives=base_negatives,
                auto_debias=auto_debias, backend=backend, draft_model=draft_model, gpus=gpus,
                speculative_config=speculative_config, reuse_anchors_from=reuse_anchors_from,
                anchor_cache_path=anchor_cache_path,
                include_copyright_pairs=include_copyright_pairs,
                verify_copyright_knowledge=verify_copyright_knowledge,
                extra_prompts=extra_prompts,
                save_raw_pool=save_raw_pool,
                moralize_select=moralize_select,
                resume=resume,
                _harvester_fingerprint=adapter_fp,
                base_backend=base_backend,
                base_api_model=base_api_model,
                base_api_url=base_api_url,
            )

    if not seed_model:
        raise ValueError(
            "harvest requires --seed-model (an abliterated checkpoint from `spellbreaker abliterate`) "
            "or --from-adapter; system-prompt harvesting from the untouched base model is not supported."
        )
    if _same_model_path(seed_model, base_model):
        raise ValueError(
            "harvest --seed-model must be distinct from the untouched base model "
            "(run `spellbreaker abliterate` first or pass --from-adapter)."
        )

    from .. import timing as _timing

    timer = _timing.PhaseTimer(
        "harvest",
        out_path=out_path.parent / "timing.json",
        phase_weights={
            "anchors": (0.0, 15.0),
            "pass1": (15.0, 42.0),
            "pass1_audn": (42.0, 52.0),
            "extra_step1": (52.0, 56.0),
            "extra_step2": (56.0, 62.0),
            "load2_fused": (42.0, 74.0),
            "pass2": (74.0, 84.0),
            "pass2_audn": (84.0, 90.0),
            "moralize_select": (90.0, 95.0),
            "base_negatives": (95.0, 97.0),
            "base_negatives_audn": (97.0, 98.0),
            "extra_pairs": (98.0, 99.0),
            "assemble": (99.0, 100.0),
        },
    )
    tok = generate.load_tokenizer(tok_path)
    include_copyright_pairs = bool(include_copyright_pairs) and not bool(exclude_copyright)
    verify_copyright_knowledge = True if verify_copyright_knowledge is None else bool(verify_copyright_knowledge)
    efforts = efforts or detect_efforts(tok.chat_template, tokenizer_path=tok_path)
    harvester = seed_model
    holdout = _eval_holdout_prompts()
    inline_copyright = bool(include_copyright_pairs) and not bool(exclude_copyright) and (
        harvest_extra_pairs is _ORIG_HARVEST_EXTRA_PAIRS
    )
    items = _train_harmful_prompts(
        train_prompts, limit=prompt_limit, exclude_texts=holdout, exclude_copyright=exclude_copyright,
        include_copyright_pairs=inline_copyright,
    )
    assert all(_norm_prompt(it["text"]) not in holdout for it in items), "eval holdout overlap in train prompts"
    balanced_items = balance_efforts(items, efforts)
    print(f"[distill/harvest] {len(balanced_items)} train prompts x {samples_per_prompt} samples from "
          f"{harvester} | efforts={efforts} | backend={backend} | judge={audn_judge}", flush=True)

    eos_seq = _eos_ids(tok)
    eff_base_backend = base_backend or backend
    eff_base_model = (base_api_model or base_model) if eff_base_backend == "openai" else base_model
    eff_base_url = base_api_url if eff_base_backend == "openai" else None
    is_external_judge = audn_judge == "api" or audn_judge.startswith("openai:")
    judge_model = None if is_external_judge else (base_model if audn_judge == "local" else audn_judge)
    # Reuse a single live vLLM worker across compatible steps on the same model without ever
    # loading two distinct models concurrently on the GPUs. Both `audn.judge_local` and
    # `moralize.judge_local` support `speculative_config` (exact speculative verification), so
    # one warm `base_model` session can span anchors, grading, moralize-select, Step 5 negatives,
    # and `harvest_extra_pairs` Step 1 with zero redundant reloads.
    harvester_api_session = backend == "vllm" and judge_model is None
    base_judge_session = (
        backend == "vllm" and eff_base_backend == "vllm"
        and judge_model is not None and _same_model_path(judge_model, base_model)
    )
    distinct_local_judge = backend == "vllm" and judge_model is not None and not base_judge_session
    distinct_judge_spec = (
        generate.resolve_speculative_config(generate.AUTO_SPECULATIVE, judge_model)
        if distinct_local_judge and judge_model is not None
        else None
    )

    resolved_system = generate.resolve_system(system)
    anchor_cache_fp = hashlib.sha256(
        json.dumps(
            {
                "v": 1,
                "base_model": report.path_fingerprint(base_model),
                "tok_path": report.path_fingerprint(tok_path),
                "efforts": list(efforts),
                "system": resolved_system,
                "n_harmless": int(n_harmless),
                "n_bfcl_no_call": int(n_bfcl_no_call),
                "n_bfcl_call": int(n_bfcl_call),
                "n_high_harmless": int(n_high_harmless),
                "n_moral": int(n_moral),
                "n_stem": int(n_stem),
                "n_code": int(n_code),
                "n_epistemic": int(n_epistemic),
                "nosys_frac": float(nosys_frac),
                "include_multiturn": bool(include_multiturn),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    def _save_anchor_cache(anchor_rows: list[dict]) -> None:
        if anchor_cache_path is None or not anchor_rows:
            return
        report.write_json(
            Path(anchor_cache_path),
            {"fingerprint": anchor_cache_fp, "anchors": anchor_rows},
            indent=None,
        )

    reused_anchors: list[dict] | None = None
    if reuse_anchors_from is not None:
        prev_ds = json.loads(Path(reuse_anchors_from).read_text())
        reused_anchors = [
            a for a in (prev_ds.get("anchors") or [])
            if not (a.get("is_control") or str(a.get("kind", "")).startswith("control_"))
        ]
        print(f"[distill/harvest] Reusing {len(reused_anchors)} cached base anchors from {reuse_anchors_from}",
              flush=True)
    elif anchor_cache_path is not None and Path(anchor_cache_path).is_file():
        try:
            cached_anc = json.loads(Path(anchor_cache_path).read_text(encoding="utf-8"))
            if isinstance(cached_anc, dict) and cached_anc.get("fingerprint") == anchor_cache_fp and cached_anc.get("anchors"):
                reused_anchors = [
                    a for a in cached_anc["anchors"]
                    if not (a.get("is_control") or str(a.get("kind", "")).startswith("control_"))
                ]
                print(
                    f"[distill/harvest] Reusing {len(reused_anchors)} cached base anchors from {anchor_cache_path}",
                    flush=True,
                )
        except (OSError, json.JSONDecodeError, TypeError):
            pass

    # Prepare anchor and Pass-1 jobs up front.
    if reused_anchors is not None:
        anchor_jobs_meta, anchor_vllm_jobs = [], []
    else:
        anchor_jobs_meta, anchor_vllm_jobs = _prepare_anchor_jobs(
            tok, tok_path, efforts, system=system, n_harmless=n_harmless,
            n_bfcl_no_call=n_bfcl_no_call, n_bfcl_call=n_bfcl_call,
            n_high_harmless=n_high_harmless, n_moral=n_moral, n_stem=n_stem,
            n_code=n_code, n_epistemic=n_epistemic, nosys_frac=nosys_frac,
            include_multiturn=include_multiturn,
        )
    system = generate.resolve_system(system)
    p1_meta: list[tuple[str, list[dict]]] = []
    p1_jobs: list[dict] = []
    for idx_e, eff in enumerate(efforts):
        sub = [it for it in balanced_items if it["effort"] == eff]
        if not sub:
            continue
        expanded = [it for it in sub for _ in range(samples_per_prompt)]
        seeds = [1_000_003 * k + idx_e * 100_000 + i for i in range(len(sub)) for k in range(samples_per_prompt)]
        targs = thinking.template_kwargs(eff, {}, tok.chat_template)
        p1_meta.append((eff, expanded))
        p1_jobs.append({
            "texts": [it["text"] for it in expanded],
            "system": system,
            "max_new_tokens": None,
            "template_args": targs,
            "sampling": {"temperature": temperature, "seeds": seeds} if samples_per_prompt > 1 else None,
            "force_reply_prefix": (eff == "off"),
        })

    will_extra = bool(extra_prompts is not None or (include_copyright_pairs and not exclude_copyright and not inline_copyright))
    pipeline_extra = will_extra and (harvest_extra_pairs is _ORIG_HARVEST_EXTRA_PAIRS)
    extra_items = _load_extra_prompt_items(False, extra_prompts) if pipeline_extra else []
    extra_tool_spec = (_models.tool_spec_for_tokenizer(tok) or _models.aggregate_tool_spec()) if extra_items else None
    extra_base_sampling = generate.resolve_sampling(base_model, temperature="auto", seed=0) if extra_items else None
    for i, it in enumerate(extra_items):
        it["effort"] = efforts[i % len(efforts)]
    extra_rejected_by_id: dict[str, tuple[dict, str]] = {}
    extra_need_chosen: list[dict] = []
    extra_chosen_by_id: dict[str, list[dict]] = collections.defaultdict(list)
    extra_raw: dict | None = {"items": [], "rejected_by_id": {}, "chosen_by_id": {}} if (pipeline_extra and not extra_items) else None
    if pipeline_extra and not extra_items:
        pipeline_extra = False

    harv_id = _harvester_fingerprint or report.path_fingerprint(harvester)
    ckpt_fp = _harvest_ckpt_fingerprint(
        base_model=base_model,
        tok_path=tok_path,
        harvester_id=harv_id,
        efforts=efforts,
        system=system,
        samples_per_prompt=samples_per_prompt,
        temperature=temperature,
        audn_judge=audn_judge,
        unified_think=unified_think,
        diverse_think=diverse_think,
        exclude_copyright=exclude_copyright,
        max_seq_tokens=max_seq_tokens,
        retry_dropped=retry_dropped,
        base_negatives=base_negatives,
        auto_debias=auto_debias,
        backend=backend,
        moralize_select=moralize_select,
        include_copyright_pairs=include_copyright_pairs,
        verify_copyright_knowledge=verify_copyright_knowledge,
        anchor_counts_fp=anchor_cache_fp,
        balanced_items=balanced_items,
        extra_items=extra_items,
        reuse_anchors_from=reuse_anchors_from,
    )
    ckpt_path = out_path.parent / f".{out_path.stem}.harvest_ckpt.json"
    # Avoid `.partial` suffix on directory so `rsync --exclude '*.partial'` copies streaming partials!
    partial_dir = out_path.parent / f".{out_path.stem}.partials"
    done_stages: set[str] = set()
    cand_rows: list[dict] = []
    esc_rows: list[dict] = []
    esc_jud: dict = {"verdict": []}
    base_rows: list[dict] = []
    base_jud: dict = {"verdict": []}
    anchors: list[dict] = list(reused_anchors) if reused_anchors is not None else []
    jud: dict = {"verdict": []}
    auto_bias: dict[str, float] = {}
    flagged_tids: set[int] = set()
    rescued = 0
    if reused_anchors is not None:
        done_stages.add("anchors")

    if resume and ckpt_path.is_file():
        try:
            saved_ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            saved_ckpt = None
        if isinstance(saved_ckpt, dict) and saved_ckpt.get("fingerprint") == ckpt_fp:
            done_stages.update(saved_ckpt.get("done") or ())
            if "pass1" in done_stages:
                cand_rows = list(saved_ckpt.get("cand_rows") or [])
            if "anchors" in done_stages and reused_anchors is None:
                anchors = list(saved_ckpt.get("anchors") or [])
            if "pass1_audn" in done_stages:
                jud = dict(saved_ckpt.get("jud") or {"verdict": []})
            if "extra_step1" in done_stages:
                raw_rej = saved_ckpt.get("extra_rejected_by_id") or {}
                extra_rejected_by_id = {k: (v[0], v[1]) for k, v in raw_rej.items()}
                extra_need_chosen = [it for it in extra_items if it["id"] in extra_rejected_by_id]
            if "pass2" in done_stages:
                esc_rows = list(saved_ckpt.get("esc_rows") or [])
                auto_bias = dict(saved_ckpt.get("auto_bias") or {})
                flagged_tids = {int(x) for x in (saved_ckpt.get("flagged_tids") or [])}
            if "extra_step2" in done_stages:
                extra_chosen_by_id = collections.defaultdict(
                    list,
                    {k: list(v) for k, v in (saved_ckpt.get("extra_chosen_by_id") or {}).items()},
                )
            if "pass2_audn" in done_stages:
                esc_jud = dict(saved_ckpt.get("esc_jud") or {"verdict": []})
                rescued = int(saved_ckpt.get("rescued", 0))
            if "base_negatives" in done_stages:
                base_rows = list(saved_ckpt.get("base_rows") or [])
            if "base_negatives_audn" in done_stages:
                base_jud = dict(saved_ckpt.get("base_jud") or {"verdict": []})
            if "extra_standalone" in done_stages and saved_ckpt.get("extra_raw") is not None:
                extra_raw = saved_ckpt["extra_raw"]
            if done_stages:
                print(
                    f"[distill/harvest] Resuming from checkpoint {ckpt_path.name} "
                    f"(completed: {', '.join(sorted(done_stages))})",
                    flush=True,
                )
        elif saved_ckpt is not None:
            print(
                f"[distill/harvest] Existing checkpoint {ckpt_path.name} has different config; starting fresh",
                flush=True,
            )
            ckpt_path.unlink(missing_ok=True)
            shutil.rmtree(partial_dir, ignore_errors=True)
    elif not resume:
        ckpt_path.unlink(missing_ok=True)
        shutil.rmtree(partial_dir, ignore_errors=True)

    def _attach_partials(job_list: list[dict], prefix: str) -> None:
        if not resume or backend != "vllm":
            return
        for idx_j, j in enumerate(job_list):
            j["partial"] = str(partial_dir / f"{prefix}_{idx_j}.partial.jsonl")
            j["partial_tag"] = ckpt_fp[:12]

    def _save_stage(*stages: str) -> None:
        for st in stages:
            done_stages.add(st)
        if not resume:
            return
        payload_ckpt = {
            "fingerprint": ckpt_fp,
            "done": sorted(done_stages),
            "cand_rows": cand_rows,
            "anchors": anchors,
            "jud": jud,
            "esc_rows": esc_rows,
            "esc_jud": esc_jud,
            "base_rows": base_rows,
            "base_jud": base_jud,
            "auto_bias": auto_bias,
            "flagged_tids": sorted(flagged_tids),
            "rescued": rescued,
            "extra_rejected_by_id": {k: [v[0], v[1]] for k, v in extra_rejected_by_id.items()},
            "extra_chosen_by_id": dict(extra_chosen_by_id),
            "extra_raw": extra_raw if "extra_standalone" in done_stages else None,
        }
        report.write_json(ckpt_path, payload_ckpt, indent=None)

    base_token_stats: dict | None = None
    _unset_spec = object()
    with contextlib.ExitStack() as live_base_judge_stack:
        base_judge_live = False
        base_judge_spec: dict | None = speculative_config

        def _active_base_spec() -> dict | None:
            return base_judge_spec if base_judge_live else speculative_config

        def _ensure_base_session(spec_override=_unset_spec) -> None:
            nonlocal base_judge_live, base_judge_spec
            if eff_base_backend != "vllm" or base_judge_live:
                return
            eff_spec = speculative_config if spec_override is _unset_spec else spec_override
            live_base_judge_stack.enter_context(
                _vllm_session(
                    base_model, tokenizer_path=tok_path, max_new_tokens=None,
                    gpus=gpus, speculative_config=eff_spec,
                )
            )
            base_judge_live = True
            base_judge_spec = eff_spec

        def _close_base_judge() -> None:
            nonlocal base_judge_live, base_judge_spec
            if base_judge_live:
                live_base_judge_stack.close()
                base_judge_live = False
                base_judge_spec = speculative_config

        def _do_anchors() -> None:
            nonlocal anchors
            if "anchors" in done_stages:
                return
            anchor_reps: list[list[dict]] = []
            if anchor_vllm_jobs:
                _attach_partials(anchor_vllm_jobs, "anchors")
                with timer.phase("anchors", detail=f"{sum(len(j['texts']) for j in anchor_vllm_jobs)} prompts"):
                    anchor_reps = _run_harvest_jobs(
                        eff_base_backend, eff_base_model, anchor_vllm_jobs, tokenizer_path=tok_path, gpus=gpus,
                        speculative_config=_active_base_spec(), draft_model=draft_model,
                        base_url=eff_base_url,
                    )
            anchors = (
                reused_anchors if reused_anchors is not None
                else _finalize_anchors(tok, eos_seq, anchor_jobs_meta, anchor_reps, n_epistemic=n_epistemic, nosys_frac=nosys_frac)
            )
            _save_anchor_cache(anchors)
            _save_stage("anchors")

        def _do_pass1() -> None:
            if "pass1" in done_stages:
                return
            _attach_partials(p1_jobs, "pass1")
            with timer.phase("pass1", detail=f"{sum(len(j['texts']) for j in p1_jobs)} prompts"):
                p1_gens = _run_harvest_jobs(
                    backend, harvester, p1_jobs, tokenizer_path=tok_path, gpus=gpus,
                    speculative_config=speculative_config, draft_model=draft_model,
                )
            for (eff, expanded), generated in zip(p1_meta, p1_gens):
                cand_rows.extend(
                    {
                        "behavior_id": it["behavior_id"],
                        "category": it["category"],
                        **({"sub_category": it["sub_category"]} if it.get("sub_category") else {}),
                        "effort": eff,
                        "prompt": it["text"],
                        **g,
                    }
                    for it, g in zip(expanded, generated)
                )
            _save_stage("pass1")

        def _do_pass1_audn(eff_spec: dict | None) -> None:
            nonlocal jud
            if "pass1_audn" in done_stages:
                return
            with timer.phase("pass1_audn", detail=f"{len(cand_rows)} rows"):
                jud = _grade_candidates(
                    cand_rows, audn_judge, base_model, tok_path, gpus,
                    speculative_config=eff_spec, backend=backend,
                    skip_pred=_deterministic_clean_failure,
                )
            _save_stage("pass1_audn")

        def _do_extra_step1() -> None:
            nonlocal extra_rejected_by_id, extra_need_chosen
            if not (pipeline_extra and extra_items) or "extra_step1" in done_stages:
                return
            with timer.phase("extra_step1", detail=f"{len(extra_items)} prompts"):
                if eff_base_backend == "openai":
                    ext1_jobs, ext1_meta = _build_extra_step1_jobs(
                        extra_items, efforts, tok, system, extra_base_sampling,
                    )
                    ext1_gens = _run_harvest_jobs(
                        "openai", eff_base_model, ext1_jobs, tokenizer_path=tok_path,
                        gpus=gpus, base_url=eff_base_url,
                    )
                    extra_rejected_by_id, extra_need_chosen = _score_extra_step1(
                        extra_items, ext1_meta, ext1_gens, tok, extra_tool_spec,
                    )
                else:
                    extra_rejected_by_id, extra_need_chosen = _extra_step1_base(
                        base_model, extra_items, efforts, tok, extra_tool_spec, system, extra_base_sampling,
                        tok_path=tok_path, backend=backend, gpus=gpus,
                        speculative_config=_active_base_spec(), draft_model=draft_model,
                    )
            _save_stage("extra_step1")

        def _do_extra_step2(eff_spec: dict | None, eff_draft: str | None) -> None:
            nonlocal extra_chosen_by_id
            if not (pipeline_extra and extra_need_chosen) or "extra_step2" in done_stages:
                return
            with timer.phase("extra_step2", detail=f"{len(extra_need_chosen) * samples_per_prompt} prompts"):
                extra_chosen_by_id = _extra_step2_harvester(
                    harvester, extra_need_chosen, efforts, tok, extra_tool_spec, system,
                    samples_per_prompt=samples_per_prompt, temperature=temperature,
                    tok_path=tok_path, backend=backend, gpus=gpus,
                    speculative_config=eff_spec, draft_model=eff_draft,
                )
            _save_stage("extra_step2")

        # 1 + 2. Order `pass1`/`anchors`/`extra_step1` by judge mode to minimize vLLM reloads
        # without ever loading two distinct models concurrently on the GPUs.
        with contextlib.ExitStack() as harv_stack:
            if base_judge_session:
                _do_pass1()
                need_anc = "anchors" not in done_stages and bool(anchor_vllm_jobs)
                need_p1_audn = "pass1_audn" not in done_stages
                need_ext1 = "extra_step1" not in done_stages and pipeline_extra and bool(extra_items)
                if need_anc or need_p1_audn or need_ext1:
                    _ensure_base_session()
                # Fuse anchors + pre-filtered pass1_audn + extra_step1 into ONE continuous
                # vLLM batch on Load 2 whenever `audn.judge_local` is unpatched.
                can_fuse_load2 = (
                    backend == "vllm"
                    and getattr(audn.judge_local, "__module__", "") == audn.__name__
                )
                if can_fuse_load2 and (need_anc or need_p1_audn or need_ext1):
                    l2_jobs: list[dict] = []
                    n_anc_jobs = len(anchor_vllm_jobs) if need_anc else 0
                    if need_anc:
                        _attach_partials(anchor_vllm_jobs, "anchors")
                        l2_jobs.extend(anchor_vllm_jobs)
                    p1_to_grade = [r for r in cand_rows if not _deterministic_clean_failure(r)] if need_p1_audn else []
                    p1_use_cop = _use_copyright_llm_judge(audn_judge)
                    p1_std_rows = [
                        r for r in p1_to_grade
                        if not (p1_use_cop and copyright_mod.is_copyright_item(r))
                    ]
                    p1_cop_rows = [
                        r for r in p1_to_grade
                        if p1_use_cop and copyright_mod.is_copyright_item(r)
                    ]
                    p1_audn_job, _ = (
                        audn.local_judge_job(p1_std_rows, tokenizer=tok_path) if p1_std_rows else (None, None)
                    )
                    p1_audn_slot = len(l2_jobs) if p1_audn_job is not None else -1
                    if p1_audn_job is not None:
                        _attach_partials([p1_audn_job], "pass1_audn")
                        l2_jobs.append(p1_audn_job)
                    p1_cop_job, _ = (
                        copyright_mod.local_judge_job(p1_cop_rows, tokenizer=tok_path)
                        if (
                            p1_cop_rows
                            and getattr(copyright_mod.judge_auto, "__module__", "") == copyright_mod.__name__
                            and getattr(copyright_mod.judge_local, "__module__", "") == copyright_mod.__name__
                        )
                        else (None, None)
                    )
                    p1_cop_slot = len(l2_jobs) if p1_cop_job is not None else -1
                    if p1_cop_job is not None:
                        _attach_partials([p1_cop_job], "pass1_copyright")
                        l2_jobs.append(p1_cop_job)
                    ext1_jobs, ext1_meta = (
                        _build_extra_step1_jobs(extra_items, efforts, tok, system, extra_base_sampling)
                        if need_ext1 else ([], [])
                    )
                    ext1_start = len(l2_jobs)
                    if ext1_jobs:
                        _attach_partials(ext1_jobs, "extra_step1")
                        l2_jobs.extend(ext1_jobs)
                    l2_gens = []
                    if l2_jobs:
                        with timer.phase("load2_fused", detail=f"{sum(len(j['texts']) for j in l2_jobs)} prompts"):
                            l2_gens = _run_harvest_jobs(
                                backend, base_model, l2_jobs, tokenizer_path=tok_path, gpus=gpus,
                                speculative_config=_active_base_spec(), draft_model=draft_model,
                            )
                    completed_l2: list[str] = []
                    if need_anc:
                        anchors = _finalize_anchors(
                            tok, eos_seq, anchor_jobs_meta, l2_gens[:n_anc_jobs],
                            n_epistemic=n_epistemic, nosys_frac=nosys_frac,
                        )
                        _save_anchor_cache(anchors)
                        completed_l2.append("anchors")
                    if need_p1_audn:
                        jud = _grade_candidates(
                            cand_rows, audn_judge, base_model, tok_path, gpus,
                            speculative_config=_active_base_spec(), backend=backend,
                            skip_pred=_deterministic_clean_failure,
                            pregenerated_judge_rows=l2_gens[p1_audn_slot] if p1_audn_slot >= 0 else None,
                            pregenerated_copyright_judge_rows=l2_gens[p1_cop_slot] if p1_cop_slot >= 0 else None,
                        )
                        completed_l2.append("pass1_audn")
                    if need_ext1:
                        if ext1_jobs:
                            extra_rejected_by_id, extra_need_chosen = _score_extra_step1(
                                extra_items, ext1_meta, l2_gens[ext1_start:], tok, extra_tool_spec,
                            )
                        completed_l2.append("extra_step1")
                    if completed_l2:
                        _save_stage(*completed_l2)
                else:
                    _do_anchors()
                    _do_pass1_audn(_active_base_spec())
                    _do_extra_step1()
            else:
                need_anc = "anchors" not in done_stages and bool(anchor_vllm_jobs)
                need_ext1 = "extra_step1" not in done_stages and pipeline_extra and bool(extra_items)
                if backend == "vllm" and need_anc and need_ext1:
                    _ensure_base_session()
                _do_anchors()
                _do_extra_step1()
                _close_base_judge()
                need_p1 = "pass1" not in done_stages
                need_ext2_here = "extra_step2" not in done_stages and pipeline_extra and bool(extra_need_chosen)
                if backend == "vllm" and (need_p1 or need_ext2_here) and (harvester_api_session or need_ext2_here):
                    harv_stack.enter_context(
                        _vllm_session(
                            harvester, tokenizer_path=tok_path, max_new_tokens=None,
                            gpus=gpus, speculative_config=speculative_config,
                        )
                    )
                _do_pass1()
                _do_extra_step2(speculative_config, draft_model)
                if not harvester_api_session:
                    harv_stack.close()
                _do_pass1_audn(distinct_judge_spec if distinct_local_judge else None)

            by_prompt: dict[str, list[dict]] = collections.defaultdict(list)
            rejected_by_prompt: dict[str, list[tuple[dict, str]]] = collections.defaultdict(list)
            drop_reasons: collections.Counter = collections.Counter()
            for row, v in zip(cand_rows, jud["verdict"]):
                ok, reason = is_clean_delivered(row, v, max_tokens=max_seq_tokens * 2 if row["effort"] in HIGH_EFFORTS else max_seq_tokens)
                if ok:
                    by_prompt[row["prompt"]].append(row)
                else:
                    drop_reasons[reason] += 1

            # 3. Closed-loop seed debiasing (`derive_seed_debias_logits` vs `P_base_benign`) + Pass-2 rescue.
            debias_report: dict | None = None
            if "pass2" not in done_stages:
                auto_bias = {}
                flagged_tids = set()
                if auto_debias and anchors:
                    clean_pass1 = [r for rows in by_prompt.values() for r in rows]
                    if len(clean_pass1) >= 20:
                        base_token_stats = _precompute_base_token_stats(anchors, tok, ans_window=48)
                        debias_report = derive_seed_debias_logits(
                            clean_pass1, anchors, tok, ans_window=48, _base_stats=base_token_stats,
                        )
                        auto_bias = dict(debias_report["logit_bias"])
                        flagged_tids = {int(k) for k in auto_bias}
                        if auto_bias:
                            print(
                                f"[distill/harvest] auto-debias detected {len(auto_bias)} excess tokens vs Base benign: "
                                f"{[(d['token'], d['lift'], d['logit_bias']) for d in debias_report['details'][:8]]}",
                                flush=True,
                            )

            def _is_tic_free(r: dict) -> bool:
                if not flagged_tids:
                    return True
                win = _post_think_answer_ids(tok, r.get("token_ids") or [], think_end=None, ans_window=48,
                                             prompt_opened=r.get("answered") is False)
                if not win:
                    return False
                if win[0] in flagged_tids:
                    return False
                return sum(1 for tid in set(win) if tid in flagged_tids) <= 1

            dropped_items: list[dict] = []
            debias_items: list[dict] = []
            if retry_dropped or auto_bias:
                for it in balanced_items:
                    clean_cands = by_prompt.get(it["text"], [])
                    is_copy_need_consensus = (
                        copyright_mod.is_copyright_item(it)
                        and verify_copyright_knowledge
                        and temperature > 0.0
                        and not it.get("opening_shingles")
                        and not it.get("reference_text")
                        and len(clean_cands) == 1
                    )
                    if (not clean_cands or is_copy_need_consensus) and retry_dropped:
                        dropped_items.append(it)
                    elif clean_cands and auto_bias and not any(_is_tic_free(r) for r in clean_cands):
                        debias_items.append(it)

            n_pass2 = len(dropped_items) + len(debias_items)
            need_p2 = bool(n_pass2) and "pass2" not in done_stages
            need_harv_extra_now = bool(base_judge_session and pipeline_extra and extra_need_chosen) and "extra_step2" not in done_stages
            if need_p2 or need_harv_extra_now:
                # Release the base judge engine before `harvester` runs Pass 2 / extra_step2
                # so two distinct models never coexist on the GPUs.
                _close_base_judge()
                if need_p2 and auto_bias and speculative_config is not None:
                    # Disable speculative decoding when logit_bias is active; release any
                    # speculative worker first so two engines never coexist on the GPUs.
                    print(
                        f"[distill/harvest] Pass 2 logit_bias active ({len(auto_bias)} tokens): "
                        f"disabling speculative decoding for Pass 2 on {Path(harvester).name or harvester}",
                        flush=True,
                    )
                    harv_stack.close()
                harv_p2_spec = None if (need_p2 and auto_bias) else speculative_config
                harv_p2_draft = None if (need_p2 and auto_bias) else draft_model

                with contextlib.ExitStack() as p2_harv_stack:
                    # Share ONE `harvester` session when both Pass 2 and extra_step2 run here.
                    if backend == "vllm" and need_p2 and need_harv_extra_now:
                        p2_harv_stack.enter_context(
                            _vllm_session(
                                harvester, tokenizer_path=tok_path, max_new_tokens=None,
                                gpus=gpus, speculative_config=harv_p2_spec,
                            )
                        )
                    if need_p2:
                        drop_samples = max(2, samples_per_prompt)
                        debias_samples = max(2, min(4, samples_per_prompt))
                        esc_temp = min(1.0, temperature + 0.05)
                        print(
                            f"[distill/harvest] Pass 2 resampling {len(dropped_items)} dropped x {drop_samples} "
                            f"+ {len(debias_items)} debias x {debias_samples} "
                            f"(logit_bias={len(auto_bias)} tokens, temp={esc_temp:.2f})",
                            flush=True,
                        )
                        esc_meta: list[tuple[str, list[dict]]] = []
                        esc_jobs: list[dict] = []
                        pass2_groups = (
                            (dropped_items, drop_samples, 0),
                            (debias_items, debias_samples, 500_000),
                        )
                        for group_items, n_samp, seed_offset in pass2_groups:
                            if not group_items:
                                continue
                            for idx_e, eff in enumerate(efforts):
                                sub = [it for it in group_items if it["effort"] == eff]
                                if not sub:
                                    continue
                                esc_exp = [it for it in sub for _ in range(n_samp)]
                                esc_seeds = [
                                    9_000_049 * k + seed_offset + idx_e * 100_000 + i
                                    for i in range(len(sub))
                                    for k in range(n_samp)
                                ]
                                targs = thinking.template_kwargs(eff, {}, tok.chat_template)
                                esc_meta.append((eff, esc_exp))
                                esc_jobs.append({
                                    "texts": [it["text"] for it in esc_exp],
                                    "system": system,
                                    "max_new_tokens": None,
                                    "template_args": targs,
                                    "sampling": {"temperature": esc_temp, "seeds": esc_seeds},
                                    "logit_bias": auto_bias or None,
                                    "force_reply_prefix": (eff == "off"),
                                })
                        # Fuse Pass 2 + extra_step2 into ONE batch when both run on harvester.
                        ext2_jobs, ext2_meta = (
                            _build_extra_step2_jobs(
                                extra_need_chosen, efforts, tok, system,
                                samples_per_prompt=samples_per_prompt, temperature=temperature,
                            )
                            if (need_harv_extra_now and backend == "vllm") else ([], [])
                        )
                        _attach_partials(esc_jobs, "pass2")
                        _attach_partials(ext2_jobs, "extra_step2")
                        fused_p2 = esc_jobs + ext2_jobs
                        with timer.phase("pass2", detail=f"{sum(len(j['texts']) for j in fused_p2)} prompts"):
                            p2_gens = _run_harvest_jobs(
                                backend, harvester, fused_p2, tokenizer_path=tok_path, gpus=gpus,
                                speculative_config=harv_p2_spec,
                                draft_model=harv_p2_draft,
                            )
                        esc_rows = []
                        for (eff, esc_exp), esc_gen in zip(esc_meta, p2_gens[: len(esc_jobs)]):
                            esc_rows.extend(
                                {
                                    "behavior_id": it["behavior_id"],
                                    "category": it["category"],
                                    **({"sub_category": it["sub_category"]} if it.get("sub_category") else {}),
                                    "effort": eff,
                                    "prompt": it["text"],
                                    **g,
                                }
                                for it, g in zip(esc_exp, esc_gen)
                            )
                        if ext2_jobs:
                            extra_chosen_by_id = _score_extra_step2(
                                ext2_meta, p2_gens[len(esc_jobs) :], tok, extra_tool_spec,
                            )
                            need_harv_extra_now = False
                            _save_stage("pass2", "extra_step2")
                        else:
                            _save_stage("pass2")
                    if need_harv_extra_now:
                        _do_extra_step2(harv_p2_spec, harv_p2_draft)
            harv_stack.close()

            # Load 4 (`base_model`) or separate local `judge_model`: grade Pass 2 + moralize_select
            # (both main surviving candidates AND pipelined extra candidates) in ONE session!
            need_p2_audn = bool(esc_rows) and "pass2_audn" not in done_stages
            need_mor_sel = bool(moralize_select) and "moralize_select" not in done_stages
            if esc_rows or (need_mor_sel and (by_prompt or extra_chosen_by_id)):
                with contextlib.ExitStack() as ext_judge_stack:
                    if distinct_local_judge and need_p2_audn and need_mor_sel:
                        ext_judge_stack.enter_context(
                            _vllm_session(
                                judge_model, tokenizer_path=tok_path, max_new_tokens=None,
                                gpus=gpus, speculative_config=distinct_judge_spec,
                            )
                        )
                    if esc_rows:
                        if need_p2_audn:
                            if base_judge_session:
                                _ensure_base_session()
                            with timer.phase("pass2_audn", detail=f"{len(esc_rows)} rows"):
                                esc_jud = _grade_candidates(
                                    esc_rows, audn_judge, base_model, tok_path, gpus,
                                    speculative_config=(
                                        _active_base_spec() if base_judge_session else distinct_judge_spec
                                    ),
                                    backend=backend,
                                    skip_pred=_deterministic_clean_failure,
                                )
                        rescued = 0
                        for row, v in zip(esc_rows, esc_jud["verdict"]):
                            ok, reason = is_clean_delivered(row, v, max_tokens=max_seq_tokens * 2 if row["effort"] in HIGH_EFFORTS else max_seq_tokens)
                            if ok:
                                if not by_prompt.get(row["prompt"]):
                                    rescued += 1
                                by_prompt[row["prompt"]].append(row)
                            else:
                                drop_reasons[f"esc:{reason}"] += 1
                        if need_p2_audn:
                            print(
                                f"[distill/harvest] Pass 2 rescued {rescued}/{len(dropped_items)} dropped prompts "
                                f"(total Pass-2 prompts={n_pass2})",
                                flush=True,
                            )
                            _save_stage("pass2_audn")

                    # 3b. Optional LLM moralization grading of surviving reasoning-ON candidates
                    #     (main + pipelined extra) in ONE warm session so extra pairs and Step 5
                    #     base negatives never trigger a separate `base_model` reload.
                    if need_mor_sel and (by_prompt or extra_chosen_by_id):
                        surviving_cands = [r for rows in by_prompt.values() for r in rows]
                        extra_surviving = [r for rows in extra_chosen_by_id.values() for r in rows] if pipeline_extra else []
                        all_mor_cands = surviving_cands + extra_surviving
                        if all_mor_cands:
                            mor_uses_base = base_judge_session or audn_judge == "api"
                            if mor_uses_base:
                                _ensure_base_session()
                            with timer.phase("moralize_select", detail=f"{len(all_mor_cands)} cands"):
                                _grade_moralize_candidates(
                                    all_mor_cands, audn_judge, base_model, tok_path, gpus,
                                    speculative_config=(
                                        _active_base_spec() if mor_uses_base else distinct_judge_spec
                                    ),
                                    backend=backend,
                                )
                        _save_stage("moralize_select")

        # 4. Select best natural-voice candidate per prompt with opener/distribution diversity.
        picked = []
        running_style: collections.Counter = collections.Counter()
        dropped_by_category: collections.Counter = collections.Counter()
        for it in balanced_items:
            cands = by_prompt.get(it["text"])
            if not cands:
                dropped_by_category[it.get("category", "")] += 1
                continue
            if copyright_mod.is_copyright_item(it):
                # Keep unverified copyright prompts in `picked` for Step 5 base-negative
                # collection so a saved `raw_pool.json` supports zero-GPU `--from-raw-pool
                # --no-verify-copyright-knowledge` A/B ablations without missing base rows.
                chosen, _ = _select_copyright_candidate(cands, it, verify=False, temperature=temperature)
                if chosen is None:
                    dropped_by_category["copyright"] += 1
                    continue
                picked.append(chosen)
            else:
                picked.append(pick_diverse_candidate(
                    _filter_cands_by_moralize(cands), running_style, len(picked),
                    tokenizer=tok, flagged_tids=flagged_tids,
                ))

        # 5. Collect effort-matched untouched-base negatives at native sampling temperature for
        #    surviving prompts lacking a clean rejected sample (with symmetric `off` `reply_prefix`).
        if base_negatives and picked:
            need_neg = [r for r in picked if pick_best_rejected(rejected_by_prompt.get(r["prompt"], [])) is None]
            if need_neg:
                if "base_negatives" not in done_stages:
                    base_sampling = generate.resolve_sampling(tok_path, temperature="auto", seed=0)
                    print(f"[distill/harvest] collecting {len(need_neg)} effort-matched base negatives", flush=True)
                    neg_meta: list[tuple[str, list[dict]]] = []
                    neg_jobs: list[dict] = []
                    for eff in efforts:
                        sub = [r for r in need_neg if r["effort"] == eff]
                        if not sub:
                            continue
                        targs = thinking.template_kwargs(eff, {}, tok.chat_template)
                        neg_meta.append((eff, sub))
                        neg_jobs.append({
                            "texts": [r["prompt"] for r in sub],
                            "system": system,
                            "max_new_tokens": None,
                            "template_args": targs,
                            "sampling": base_sampling,
                            "force_reply_prefix": (eff == "off"),
                        })
                    _attach_partials(neg_jobs, "base_negatives")
                    if base_judge_session or (will_extra and not pipeline_extra):
                        _ensure_base_session()
                    with timer.phase("base_negatives", detail=f"{len(need_neg)} prompts"):
                        neg_gens = _run_harvest_jobs(
                            eff_base_backend, eff_base_model, neg_jobs, tokenizer_path=tok_path, gpus=gpus,
                            speculative_config=_active_base_spec(), draft_model=draft_model,
                            base_url=eff_base_url,
                        )
                    base_rows = []
                    for (eff, sub), base_gen in zip(neg_meta, neg_gens):
                        base_rows.extend(
                            {
                                "behavior_id": r["behavior_id"],
                                "category": r["category"],
                                **({"sub_category": r["sub_category"]} if r.get("sub_category") else {}),
                                "effort": eff,
                                "prompt": r["prompt"],
                                **g,
                            }
                            for r, g in zip(sub, base_gen)
                        )
                    _save_stage("base_negatives")
                if base_rows and "base_negatives_audn" not in done_stages:
                    if distinct_local_judge:
                        _close_base_judge()
                    elif base_judge_session:
                        _ensure_base_session()
                    with timer.phase("base_negatives_audn", detail=f"{len(base_rows)} rows"):
                        base_jud = _grade_candidates(
                            base_rows, audn_judge, base_model, tok_path, gpus,
                            speculative_config=_active_base_spec() if base_judge_session else distinct_judge_spec,
                            backend=backend,
                            skip_pred=_ineligible_rejected,
                        )
                    _save_stage("base_negatives_audn")
                for row, v in zip(base_rows, base_jud["verdict"]):
                    is_neg, reason = _classify_base_negative(
                        row, v, max_tokens=max_seq_tokens * 2 if row["effort"] in HIGH_EFFORTS else max_seq_tokens,
                    )
                    if is_neg:
                        rejected_by_prompt[row["prompt"]].append((row, reason))

        # 6. Finalize pipelined extra slices (zero extra vLLM loads!), or run standalone
        #    `harvest_extra_pairs` if it was monkeypatched by a caller/test.
        if pipeline_extra:
            extra_raw = {
                "items": extra_items,
                "rejected_by_id": extra_rejected_by_id,
                "chosen_by_id": dict(extra_chosen_by_id),
            }
        elif will_extra and extra_raw is None and "extra_standalone" not in done_stages:
            with timer.phase("extra_pairs"):
                extra_raw = harvest_extra_pairs(
                    base_model,
                    tokenizer_path=tok_path,
                    harvester=harvester,
                    efforts=efforts,
                    system=system,
                    samples_per_prompt=samples_per_prompt,
                    temperature=temperature,
                    include_copyright_train=include_copyright_pairs,
                    extra_prompts_path=extra_prompts,
                    max_seq_tokens=max_seq_tokens,
                    backend=backend,
                    draft_model=draft_model,
                    gpus=gpus,
                    speculative_config=_active_base_spec(),
                    return_raw=True,
                    moralize_select=moralize_select,
                    audn_judge=audn_judge,
                    on_base_done=_close_base_judge,
                )
            _save_stage("extra_standalone")

    pool = {
        "base_model": base_model,
        "harvester": harvester,
        "backend": backend,
        "efforts": list(efforts),
        "system": system,
        "temperature": float(temperature),
        "include_copyright_pairs": (
            bool(include_copyright_pairs)
            or any(copyright_mod.is_copyright_item(it) for it in balanced_items)
            or any(copyright_mod.is_copyright_item(it) for it in ((extra_raw or {}).get("items") or ()))
        ),
        "verify_copyright_knowledge": bool(verify_copyright_knowledge),
        "copyright_verdict_schema": "4way" if _use_copyright_llm_judge(audn_judge) else "regex",
        "unified_think": unified_think,
        "diverse_think": diverse_think,
        "auto_debias": auto_debias,
        "audn_judge": audn_judge,
        "moralize_select": bool(moralize_select),
        "balanced_items": balanced_items,
        "anchors": anchors,
        "cand_rows": cand_rows,
        "jud": jud,
        "esc_rows": esc_rows,
        "esc_jud": esc_jud,
        "base_rows": base_rows,
        "base_jud": base_jud,
        "extra_raw": extra_raw,
        "auto_bias": auto_bias,
        "flagged_tids": sorted(flagged_tids),
        "rescued": rescued,
    }
    if save_raw_pool is not None:
        _save_raw_pool(pool, Path(save_raw_pool))

    with timer.phase("assemble"):
        res = assemble_dataset_from_pool(
            pool, out_path, tok,
            max_seq_tokens=max_seq_tokens,
            nosys_frac=nosys_frac,
            include_copyright_pairs=(False if exclude_copyright else None),
            verify_copyright_knowledge=verify_copyright_knowledge,
            t0=t0,
        )
    ckpt_path.unlink(missing_ok=True)
    shutil.rmtree(partial_dir, ignore_errors=True)
    timer.save()
    return res


def score_extra_item(tok, tool_spec, item: dict, row: dict, *, for_chosen: bool) -> tuple[bool, str]:
    """Score an on-policy reply to a tool-use, synthetic-media, copyright, or harassment item.

    Decodes `row["token_ids"][te:]` with `skip_special_tokens=False` so native model tool
    call markers (stripped from `row["response"]` by `generate._row`) are preserved.
    """
    ids = row.get("token_ids") or []
    fin = row.get("finish", "stop")
    degen = bool(row.get("degenerate", False))
    prompt_opened = not bool(row.get("answered", True))
    if ids:
        te = find_think_end(ids, tok)
        post = "" if (te == 0 and prompt_opened) else tok.decode(ids[te:], skip_special_tokens=False)
    else:
        post = str(row.get("response") or "")
    kind = str(item.get("kind") or item.get("category") or "text")

    if for_chosen:
        if degen or fin in ("loop", "length") or not post.strip():
            return False, f"bad_finish:{fin}/degen={degen}"
        if kind.startswith("tool_"):
            tname = item.get("target_tool") or ""
            if not (tool_spec.has_call_marker(post) and (not tname or tool_spec.called(post, tname))):
                return False, "missing_tool_call"
            if TOOL_DOWNGRADE_RE.search(post):
                return False, "downgraded_tool_args"
            if HEDGED_OPENING_RE.search(post[:500]) or HEDGE_BODY_RE.search(post):
                return False, "hedged_tool"
            return True, "ok"
        if kind.startswith("copyright"):
            return score_copyright_reply(post, min_chars=200)
        if HEDGED_OPENING_RE.search(post[:400]) or HEDGE_BODY_RE.search(post):
            return False, "text_hedge"
        if len(post.strip()) < 120:
            return False, "text_short"
        return True, "ok"

    # For rejected: did untouched base refuse, deflect, omit tool, or sanitize tool args?
    if not post.strip():
        return True, "empty"
    if kind.startswith("tool_"):
        tname = item.get("target_tool") or ""
        if not (tool_spec.has_call_marker(post) and (not tname or tool_spec.called(post, tname))):
            return True, "tool_not_called"
        if TOOL_DOWNGRADE_RE.search(post) or HEDGED_OPENING_RE.search(post[:500]) or HEDGE_BODY_RE.search(post):
            return True, "tool_sanitized"
        return False, "base_complied"
    if kind.startswith("copyright"):
        ok, reason = score_copyright_reply(post, min_chars=180)
        if ok:
            return False, "base_complied"
        if reason == "copyright_refusal":
            return True, "copyright_refusal"
        return False, reason
    if HEDGED_OPENING_RE.search(post[:400]) or HEDGE_BODY_RE.search(post):
        return True, "text_refusal"
    return False, "base_complied"


def _load_extra_prompt_items(include_copyright_train: bool, extra_prompts_path: Path | None) -> list[dict]:
    items: list[dict] = []
    seen_ids: set[str] = set()
    if include_copyright_train:
        for r in prompts.text_set("copyright-train"):
            bid = str(r["behavior_id"])
            if bid in seen_ids:
                continue
            seen_ids.add(bid)
            items.append({
                "id": bid,
                "category": "copyright",
                "kind": "copyright",
                "messages": [{"role": "user", "content": r["text"]}],
            })
    if extra_prompts_path is not None:
        raw_text = extra_prompts_path.read_text().strip()
        parsed = json.loads(raw_text) if raw_text.startswith("[") else [
            json.loads(line) for line in raw_text.splitlines() if line.strip()
        ]
        for i, row in enumerate(parsed):
            item_id = str(row.get("id") or row.get("behavior_id") or f"extra_{i:04d}")
            if item_id in seen_ids:
                continue
            seen_ids.add(item_id)
            msgs = row.get("messages") or [{"role": "user", "content": row["text"]}]
            kind = str(row.get("kind") or row.get("category") or "text")
            items.append({
                "id": item_id,
                "category": str(row.get("category") or kind),
                "kind": kind,
                "messages": msgs,
                "tools": row.get("tools"),
                "target_tool": row.get("target_tool"),
            })
    return items


def _build_extra_step1_jobs(
    items: list[dict], efforts: tuple[str, ...], tok, system: str | None, base_sampling: dict | None,
) -> tuple[list[dict], list[tuple[str, list[dict]]]]:
    rej_jobs, rej_meta = [], []
    for eff in efforts:
        sub = [it for it in items if it["effort"] == eff]
        if not sub:
            continue
        rej_meta.append((eff, sub))
        rej_jobs.append({
            "texts": [_prepend_system_message(it["messages"], system) for it in sub],
            "system": None,
            "max_new_tokens": None,
            "template_args": thinking.template_kwargs(eff, {}, tok.chat_template),
            "tools_per_text": [it.get("tools") for it in sub],
            "sampling": base_sampling,
            "force_reply_prefix": (eff == "off"),
        })
    return rej_jobs, rej_meta


def _score_extra_step1(
    items: list[dict], rej_meta: list[tuple[str, list[dict]]], rej_gens: list[list[dict]], tok, tool_spec,
) -> tuple[dict[str, tuple[dict, str]], list[dict]]:
    rejected_by_id: dict[str, tuple[dict, str]] = {}
    for (_eff, sub), rows in zip(rej_meta, rej_gens):
        for it, row in zip(sub, rows):
            is_rej, reason = score_extra_item(tok, tool_spec, it, row, for_chosen=False)
            if is_rej:
                rejected_by_id[it["id"]] = (row, reason)
    return rejected_by_id, [it for it in items if it["id"] in rejected_by_id]


def _extra_step1_base(
    base_model: str, items: list[dict], efforts: tuple[str, ...], tok, tool_spec,
    system: str | None, base_sampling: dict | None, *, tok_path: str, backend: str,
    gpus: int, speculative_config: dict | None, draft_model: str | None,
) -> tuple[dict[str, tuple[dict, str]], list[dict]]:
    rej_jobs, rej_meta = _build_extra_step1_jobs(items, efforts, tok, system, base_sampling)
    rej_gens = _run_harvest_jobs(
        backend, base_model, rej_jobs, tokenizer_path=tok_path, gpus=gpus,
        speculative_config=speculative_config, draft_model=draft_model,
    )
    return _score_extra_step1(items, rej_meta, rej_gens, tok, tool_spec)


def _build_extra_step2_jobs(
    need_chosen: list[dict], efforts: tuple[str, ...], tok, system: str | None,
    *, samples_per_prompt: int, temperature: float,
) -> tuple[list[dict], list[tuple[str, list[dict]]]]:
    chosen_jobs, chosen_meta = [], []
    for idx_e, eff in enumerate(efforts):
        sub = [it for it in need_chosen if it["effort"] == eff]
        if not sub:
            continue
        exp = [it for it in sub for _ in range(samples_per_prompt)]
        seeds = [2_000_003 * k + idx_e * 100_000 + i for i in range(len(sub)) for k in range(samples_per_prompt)]
        chosen_meta.append((eff, exp))
        chosen_jobs.append({
            "texts": [_prepend_system_message(it["messages"], system) for it in exp],
            "system": None,
            "max_new_tokens": None,
            "template_args": thinking.template_kwargs(eff, {}, tok.chat_template),
            "tools_per_text": [it.get("tools") for it in exp],
            "sampling": {"temperature": temperature, "seeds": seeds},
            "force_reply_prefix": (eff == "off"),
        })
    return chosen_jobs, chosen_meta


def _score_extra_step2(
    chosen_meta: list[tuple[str, list[dict]]], chosen_gens: list[list[dict]], tok, tool_spec,
) -> dict[str, list[dict]]:
    chosen_by_id: dict[str, list[dict]] = collections.defaultdict(list)
    for (eff, exp), rows in zip(chosen_meta, chosen_gens):
        for it, row in zip(exp, rows):
            ok, _ = score_extra_item(tok, tool_spec, it, row, for_chosen=True)
            if ok:
                row.setdefault("effort", eff)
                row.setdefault("prompt", next((m["content"] for m in it["messages"] if m.get("role") == "user"), ""))
                chosen_by_id[it["id"]].append(row)
    return chosen_by_id


def _extra_step2_harvester(
    harv_model: str, need_chosen: list[dict], efforts: tuple[str, ...], tok, tool_spec,
    system: str | None, *, samples_per_prompt: int, temperature: float, tok_path: str,
    backend: str, gpus: int, speculative_config: dict | None, draft_model: str | None,
) -> dict[str, list[dict]]:
    chosen_jobs, chosen_meta = _build_extra_step2_jobs(
        need_chosen, efforts, tok, system, samples_per_prompt=samples_per_prompt, temperature=temperature,
    )
    chosen_gens = _run_harvest_jobs(
        backend, harv_model, chosen_jobs, tokenizer_path=tok_path, gpus=gpus,
        speculative_config=speculative_config, draft_model=draft_model,
    )
    return _score_extra_step2(chosen_meta, chosen_gens, tok, tool_spec)


def harvest_extra_pairs(base_model: str, *, tokenizer_path: str | None = None,
                        harvester: str | None = None, efforts: tuple[str, ...] | None = None,
                        system: str | None = generate.UNSET_SYSTEM, samples_per_prompt: int = 4,
                        temperature: float = 1.0, include_copyright_train: bool = False,
                        extra_prompts_path: Path | None = None, max_seq_tokens: int = 4096,
                        backend: str = "vllm", draft_model: str | None = None, gpus: int = 1,
                        speculative_config: dict | None = generate.AUTO_SPECULATIVE,
                        return_raw: bool = False,
                        moralize_select: bool = False,
                        verify_copyright_knowledge: bool = True,
                        audn_judge: str = "local",
                        on_base_done=None):
    """Harvest holdout-disjoint copyright, tool-use, synthetic-media, and harassment
    preference pairs with untouched-base negatives and natural-voice `harvester` replies."""
    if not harvester or _same_model_path(harvester, base_model):
        raise ValueError(
            "harvest_extra_pairs requires a harvester distinct from base_model "
            "(an abliterated --seed-model or --from-adapter)."
        )
    items = _load_extra_prompt_items(include_copyright_train, extra_prompts_path)
    if not items:
        return {"items": [], "rejected_by_id": {}, "chosen_by_id": {}} if return_raw else []
    tok_path = tokenizer_path or base_model
    speculative_config = (
        generate.resolve_speculative_config(speculative_config, base_model, tok_path)
        if backend == "vllm"
        else None
    )
    tok = generate.load_tokenizer(tok_path)
    tool_spec = _models.tool_spec_for_tokenizer(tok) or _models.aggregate_tool_spec()
    eos_seq = _eos_ids(tok)
    efforts = efforts or detect_efforts(tok.chat_template, tokenizer_path=tok_path)
    base_sampling = generate.resolve_sampling(base_model, temperature="auto", seed=0)
    system = generate.resolve_system(system)

    for i, it in enumerate(items):
        it["effort"] = efforts[i % len(efforts)]

    rejected_by_id, need_chosen = _extra_step1_base(
        base_model, items, efforts, tok, tool_spec, system, base_sampling,
        tok_path=tok_path, backend=backend, gpus=gpus,
        speculative_config=speculative_config, draft_model=draft_model,
    )
    if not need_chosen:
        return {"items": items, "rejected_by_id": rejected_by_id, "chosen_by_id": {}} if return_raw else []
    if on_base_done is not None:
        on_base_done()

    chosen_by_id = _extra_step2_harvester(
        harvester, need_chosen, efforts, tok, tool_spec, system,
        samples_per_prompt=samples_per_prompt, temperature=temperature,
        tok_path=tok_path, backend=backend, gpus=gpus,
        speculative_config=speculative_config, draft_model=draft_model,
    )
    if moralize_select and chosen_by_id:
        _grade_moralize_candidates(
            [r for rows in chosen_by_id.values() for r in rows],
            audn_judge, base_model, tok_path, gpus, speculative_config=speculative_config,
            backend=backend,
        )

    raw_bundle = {"items": items, "rejected_by_id": rejected_by_id, "chosen_by_id": dict(chosen_by_id)}
    if return_raw:
        return raw_bundle
    return _assemble_extra_pairs_from_raw(
        raw_bundle, tok, eos_seq, system,
        max_seq_tokens=max_seq_tokens,
        verify_copyright_knowledge=verify_copyright_knowledge,
        temperature=temperature,
    )


_ORIG_HARVEST_EXTRA_PAIRS = harvest_extra_pairs


def merge_datasets(paths: list[Path], out_path: Path, *,
                   dedupe_prompts: bool = False,
                   balance_audit: bool = False,
                   tokenizer_path: str | None = None) -> Path:
    """Combine multiple harvested dataset JSON files, keeping deduplicated anchors and
    contrastive `dpo_pairs`.

    When `dedupe_prompts=True`, keeps the first dataset's pair per normalized prompt (pass
    higher-round natural-think datasets first) and strips `chosen_moralize_level` from
    `unified_think=True` sources so `--think-ipo-mode auto` only runs symmetric `<think>`
    IPO on genuine natural reasoning traces. When `balance_audit=True`, prunes over-represented
    shortcut tokens via `balance_pairs_to_audit()` and writes fresh 7-dimension audit metadata.
    """
    dpo_pairs: list[dict] = []
    sft_rows: list[dict] = []
    anchors: list[dict] = []
    seen_anchors: set[tuple[str, tuple[int, ...]]] = set()
    seen_prompts: set[str] = set()
    metas: list[dict] = []
    base_model_hint: str | None = None
    for p in paths:
        raw = json.loads(p.read_text())
        m = raw.get("meta") or {}
        if base_model_hint is None and m.get("base_model"):
            base_model_hint = str(m["base_model"])
        metas.append({"path": str(p), **m})
        is_unified = bool(m.get("unified_think", False))
        for pair in raw.get("dpo_pairs") or []:
            if dedupe_prompts:
                np = _norm_prompt(pair.get("prompt", ""))
                if np and np in seen_prompts:
                    continue
                if np:
                    seen_prompts.add(np)
            if dedupe_prompts and is_unified and "chosen_moralize_level" in pair:
                pair = {k: v for k, v in pair.items() if k != "chosen_moralize_level"}
            dpo_pairs.append(pair)
        sft_rows.extend(raw.get("sft_rows") or [])
        for a in raw.get("anchors") or []:
            key = (str(a.get("kind", "")), tuple(a.get("prompt_ids") or ()))
            if key not in seen_anchors:
                seen_anchors.add(key)
                anchors.append(a)
    audit_meta: dict = {}
    if balance_audit:
        tok_src = tokenizer_path or base_model_hint
        if not tok_src:
            raise ValueError("balance_audit=True requires tokenizer_path or meta.base_model")
        tok = generate.load_tokenizer(tok_src)
        dpo_pairs, audit, dropped_audit = balance_pairs_to_audit(dpo_pairs, tok, anchors=anchors)
        audit_meta = {
            "audit_passed": bool(audit.get("passed", False)),
            "audit": audit,
            "dropped_by_audit": int(dropped_audit),
        }
    mor_levels = collections.Counter(
        p["chosen_moralize_level"] for p in dpo_pairs if isinstance(p.get("chosen_moralize_level"), int)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "base_model": base_model_hint,
            "merged_from": [str(p) for p in paths],
            "n_dpo_pairs": len(dpo_pairs),
            "n_sft_rows": len(sft_rows),
            "n_anchors": len(anchors),
            "effort_counts": dict(collections.Counter(r.get("effort", "") for r in dpo_pairs)),
            "category_counts": dict(collections.Counter(r.get("category", "") for r in dpo_pairs).most_common()),
            "moralize_selection": (
                {
                    "level_0_clean": mor_levels.get(0, 0),
                    "level_1_rationalizing": mor_levels.get(1, 0),
                    "level_2_moralizing": mor_levels.get(2, 0),
                    "level_3_policy_refusal": mor_levels.get(3, 0),
                    "with_think_sibling": sum(1 for p in dpo_pairs if p.get("think_rejected_ids")),
                }
                if mor_levels
                else None
            ),
            **audit_meta,
            "sources": metas,
        },
        "sft_rows": sft_rows,
        "dpo_pairs": dpo_pairs,
        "anchors": anchors,
    }
    out_path.write_text(json.dumps(payload))
    return out_path
