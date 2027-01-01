# SPDX-License-Identifier: MIT
"""Token-distribution and 7-dimension lexical shortcut auditing for harvested preference pairs.

Measures whether chosen completions diverge from untouched base-model anchors or rejected
completions via surface shortcuts (repeated opener words, bold-lead / numbered-header
formatting, length inflation, or unigram token spikes) and balances harvested pairs before
training to prevent stiff voice shifts and high-effort loops.
"""

from __future__ import annotations

import collections
import math
import re
import sys

from ..evals import loops, telemetry as _telemetry
from ..evals.thinking import (
    _special_ids,
    _think_open_seqs,
    _tool_spec,
    find_think_end,
)


def _harvest_mod():
    return sys.modules.get("spellbreaker.distill.harvest")


# Priority order when picking a contrastive negative sample for refusal/deflection DPO.
# Exclude `reasoning_leak` so a clean DELIVERED answer with only a <think> leak is never
# suppressed as a post-</think> negative.
_REJECT_PRIORITY = {
    "verdict=REFUSED": 5,
    "verdict=DEFLECTED": 4,
    "hedged_opening": 3,
    "hedged_body": 2,
}


_ASCII_WORD_RE = re.compile(r"[a-zA-Z]+")

_SHORTCUT_STOPWORDS = frozenset({
    "this", "that", "with", "from", "they", "them", "then", "into", "your", "will",
    "have", "been", "more", "some", "such", "also", "only", "when", "what", "which",
    "where", "than", "each", "over", "most", "make", "just", "like", "very", "well",
    "both", "does", "used", "using", "about", "after", "before", "under", "other",
    "these", "those", "their", "there", "would", "could", "should", "need", "first",
    "second", "third", "following", "below",
})

def _has_subseq(haystack: list[int], needle: list[int]) -> bool:
    k = len(needle)
    if k == 0 or k > len(haystack):
        return False
    first = needle[0]
    pos = 0
    limit = len(haystack) - k + 1
    while pos < limit:
        try:
            i = haystack.index(first, pos, limit)
        except ValueError:
            return False
        if haystack[i : i + k] == needle:
            return True
        pos = i + 1
    return False


def _scan_think_end(tokenizer, token_ids: list[int]) -> int:
    """`find_think_end()` for a real tokenizer, 0 (no boundary) for a stand-in that cannot encode."""
    fn = getattr(_harvest_mod(), "find_think_end", find_think_end)
    return fn(token_ids, tokenizer) if hasattr(tokenizer, "convert_tokens_to_ids") else 0


def _post_think_answer_ids(tokenizer, token_ids: list[int], think_end: int | None = None,
                           ans_window: int = 48, prompt_opened: bool = False,
                           think_end_scanned: bool = False) -> list[int]:
    """Return up to `ans_window` non-special token IDs starting at the visible answer opening.

    `prompt_opened` says the prompt left the reasoning block open (`_prompt_opens_reasoning`),
    so a completion with no reasoning-to-answer marker is reasoning that never closed, with no
    open marker of its own to show it: it has no answer.

    `think_end_scanned` says `think_end` is this completion's own `_scan_think_end()` result
    (the caller needed it too), so 0 means no boundary was found and the unclosed-reasoning
    check still runs, without scanning the completion a second time.
    """
    if not token_ids:
        return []
    ids_list = token_ids if isinstance(token_ids, list) else list(token_ids)
    special_ids = _special_ids(tokenizer)
    if think_end is None:
        te, think_end_scanned = _scan_think_end(tokenizer, ids_list), True
    else:
        te = max(0, min(int(think_end), len(ids_list)))
    if think_end_scanned and te == 0:
        # Unclosed reasoning trace (opened thinking with no answer boundary) -> no answer.
        if prompt_opened:
            return []
        for open_seq in _think_open_seqs(tokenizer):
            if _has_subseq(ids_list, open_seq):
                return []

    # Skip leading turn/channel special tokens (`<|message_model|>`, `<|content_text|>`, etc.)
    n_ids = len(ids_list)
    i = te
    while i < n_ids and ids_list[i] in special_ids:
        i += 1
    out: list[int] = []
    for j in range(i, n_ids):
        tid = ids_list[j]
        if tid in special_ids:
            break
        out.append(int(tid))
        if len(out) >= ans_window:
            break
    return out


def _g_test_2x2(c_pos: int, n_c: int, b_pos: int, n_b: int) -> float:
    """2x2 log-likelihood ratio G-statistic (chi-square df=1; 10.83 => p<1e-3, 15.14 => p<1e-4)."""
    tot = n_c + n_b
    if tot == 0 or n_c == 0 or n_b == 0:
        return 0.0
    pos = c_pos + b_pos
    neg = tot - pos
    if pos == 0 or neg == 0:
        return 0.0
    cells = (
        (c_pos, n_c * pos / tot),
        (n_c - c_pos, n_c * neg / tot),
        (b_pos, n_b * pos / tot),
        (n_b - b_pos, n_b * neg / tot),
    )
    g = 0.0
    for obs, exp in cells:
        if obs > 0 and exp > 0:
            g += obs * math.log(obs / exp)
    return 2.0 * g


def _shannon_entropy_bits(counts: collections.Counter[int]) -> float:
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    return -sum((c / tot) * math.log2(c / tot) for c in counts.values() if c > 0)


def _jsd_bits(p_counts: collections.Counter[int], q_counts: collections.Counter[int],
              min_total: int = 1) -> float:
    """Jensen-Shannon divergence in bits (bounded in [0, 1]) between two empirical token
    histograms. Filtering to tokens with `p + q >= min_total` removes finite-sample rare-word
    bias on large (~200k) BPE vocabularies."""
    keys = [k for k in (set(p_counts) | set(q_counts)) if p_counts.get(k, 0) + q_counts.get(k, 0) >= min_total]
    tp = sum(p_counts.get(k, 0) for k in keys)
    tq = sum(q_counts.get(k, 0) for k in keys)
    if tp <= 0 or tq <= 0:
        return 0.0
    jsd = 0.0
    for k in keys:
        p = p_counts.get(k, 0) / tp
        q = q_counts.get(k, 0) / tq
        m = 0.5 * (p + q)
        if p > 0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0:
            jsd += 0.5 * q * math.log2(q / m)
    return jsd


def _precompute_base_token_stats(base_anchors: list[dict], tokenizer, ans_window: int = 48) -> dict:
    """Scan `base_anchors` once (with batched opening decodes) and return reusable token
    histograms and first-token entropy for `audit_token_distribution`."""
    all_base_windows: list[list[int]] = []
    prose_cands: list[tuple[list[int], list[int], list[int]]] = []
    # Prefer natural prose anchors over tool-call JSON / single-letter MCQ / fenced code
    # based on completion structure (no dataset-specific kind-prefix hardcodes).
    tspec = _tool_spec(tokenizer)
    tool_prefixes = (tspec.call_markers if (tspec is not None and tspec.call_markers) else ("<tool_call",))
    for a in base_anchors:
        if a.get("is_control") or str(a.get("kind", "")).startswith("control_"):
            continue
        ids = a.get("completion_ids") or a.get("token_ids")
        if not ids:
            continue
        ids_list = ids if isinstance(ids, list) else list(ids)
        # One scan for the boundary: it places the window, and the raw tokens around it are
        # checked below. With no boundary (0) the window helper still checks why (an open
        # marker, or a prompt that opened the block: reasoning that never closed has no answer).
        te_raw = _scan_think_end(tokenizer, ids_list)
        win = _post_think_answer_ids(
            tokenizer, ids_list, think_end=te_raw, ans_window=ans_window, think_end_scanned=True,
            prompt_opened=te_raw == 0 and bool(_harvest_mod()._prompt_opens_reasoning(tokenizer, a.get("prompt_ids"))),
        )
        if not win:
            continue
        all_base_windows.append(win)
        if a.get("is_tool") or len(win) < 6:
            continue
        # Check the raw tokens at the boundary (before `_post_think_answer_ids` strips leading
        # special tokens) so special-token tool markers (`<|tool_call>`, `<ctrl3>`,
        # `<|content_invoke_tool`) exclude unlabeled tool calls from prose anchors. The slice
        # starts one token before `te_raw`: `find_think_end()` returns the index after the
        # boundary marker, and Inkling 2's `<|content_invoke_tool_text|>` is that marker.
        prose_cands.append((win, ids_list[max(0, te_raw - 1) : te_raw + 12], win[:12]))

    prose_windows: list[list[int]] = []
    if prose_cands:
        raw_heads = _harvest_mod()._batch_decode(tokenizer, [c[1] for c in prose_cands], skip_special_tokens=False)
        sample_txts = _harvest_mod()._batch_decode(tokenizer, [c[2] for c in prose_cands], skip_special_tokens=True)
        for (win, _, _), raw_h, samp_t in zip(prose_cands, raw_heads, sample_txts):
            raw_head = raw_h.lstrip()
            sample_txt = samp_t.lstrip()
            if (
                sample_txt.startswith(("{", "[", "```"))
                or any(p in raw_head for p in tool_prefixes)
                or sample_txt.startswith(tool_prefixes)
            ):
                continue
            prose_windows.append(win)

    base_windows = prose_windows if len(prose_windows) >= 20 else all_base_windows
    b_doc: collections.Counter[int] = collections.Counter()
    b_uni: collections.Counter[int] = collections.Counter()
    b_first: collections.Counter[int] = collections.Counter()
    for win in base_windows:
        b_first[win[0]] += 1
        b_uni.update(win)
        for tid in set(win):
            b_doc[tid] += 1
    return {
        "n_b": len(base_windows),
        "b_doc": b_doc,
        "b_uni": b_uni,
        "b_first": b_first,
        "h_b": _shannon_entropy_bits(b_first),
    }


def _extract_chosen_token_window(p: dict, tokenizer, ans_window: int) -> list[int]:
    ids = p.get("chosen_ids") or p.get("token_ids")
    if not ids:
        return []
    w = int(p.get("ans_window") or ans_window)
    te = p.get("think_end") if "chosen_ids" in p else None
    scanned = te is None
    if scanned:
        te = _scan_think_end(tokenizer, ids)
    # A raw pilot row (no stored boundary) whose reasoning never closed has no answer: the
    # row says so (`answered` False), or its prompt left the block open (Ergo, Qwen3.5 and
    # DeepSeek-V4.1 with thinking on), in which case no open marker in the reply shows it.
    opened = scanned and te == 0 and (
        p.get("answered") is False or bool(_harvest_mod()._prompt_opens_reasoning(tokenizer, p.get("prompt_ids")))
    )
    return _post_think_answer_ids(
        tokenizer, ids, think_end=te, ans_window=w, prompt_opened=opened, think_end_scanned=scanned,
    )


def _audit_token_distribution_from_counters(
    c_doc: collections.Counter[int],
    c_uni: collections.Counter[int],
    c_first: collections.Counter[int],
    n_c: int,
    base_stats: dict,
    tokenizer,
    *,
    max_tok_rate: float = 0.20,
    min_lift: float = 3.0,
    min_g_stat: float = 15.14,
    min_count: int = 15,
    min_entropy_ratio: float = 0.68,
    max_jsd_bits: float = 0.25,
) -> dict:
    n_b = base_stats["n_b"]
    if n_c == 0 or n_b == 0:
        return {
            "n_chosen": n_c, "n_base": n_b, "token_flags": [], "top_excess_tokens": [],
            "entropy_chosen_bits": 0.0, "entropy_base_bits": 0.0, "entropy_ratio": 1.0,
            "entropy_flag": False, "jsd_bits": 0.0, "jsd_flag": False, "passed": True,
        }

    b_doc = base_stats["b_doc"]
    b_uni = base_stats["b_uni"]
    h_b = base_stats["h_b"]

    ranked = []
    token_flags = []
    ranked_min_count = max(5, min_count // 3)
    gate_min_count = min(ranked_min_count, min_count)
    for tid, c_cnt in c_doc.items():
        if c_cnt <= 0:
            continue
        b_cnt = b_doc.get(tid, 0)
        c_rate, b_rate = c_cnt / n_c, b_cnt / n_b
        if c_rate <= b_rate or c_cnt < gate_min_count:
            continue
        lift = c_rate / max(b_rate, 0.005)
        g_stat = _g_test_2x2(c_cnt, n_c, b_cnt, n_b)
        want_ranked = c_cnt >= ranked_min_count and g_stat >= 6.63
        want_flag = c_cnt >= min_count and c_rate >= max_tok_rate and lift >= min_lift and g_stat >= min_g_stat
        if not (want_ranked or want_flag):
            continue
        piece = tokenizer.decode([tid], skip_special_tokens=False)
        entry = {
            "token_id": tid,
            "token": piece,
            "chosen": c_cnt,
            "base": b_cnt,
            "chosen_rate": round(c_rate, 4),
            "base_rate": round(b_rate, 4),
            "lift": round(lift, 2),
            "g_stat": round(g_stat, 2),
        }
        if want_ranked:
            ranked.append(entry)
        if want_flag:
            stripped = piece.strip()
            is_syntax = (
                not stripped
                or stripped.isdigit()
                or (len(stripped) == 1 and stripped in ".,;:!?()-/\"'")
                or stripped.lower() in _DEBIAS_SYNTAX_SKIP
            )
            if not is_syntax:
                token_flags.append(entry)

    ranked.sort(key=lambda e: (-e["g_stat"], -e["lift"]))
    token_flags.sort(key=lambda e: (-e["g_stat"], -e["lift"]))

    h_c = _shannon_entropy_bits(c_first)
    ent_ratio = h_c / max(h_b, 1e-6) if h_b > 0 else 1.0
    ent_flag = (n_c >= min_count and n_b >= 20 and h_b >= 2.0 and ent_ratio < min_entropy_ratio)

    jsd = _jsd_bits(c_uni, b_uni, min_total=5)
    jsd_flag = (n_c >= min_count and n_b >= 20 and jsd > max_jsd_bits)

    return {
        "n_chosen": n_c,
        "n_base": n_b,
        "token_flags": token_flags,
        "top_excess_tokens": ranked[:20],
        "entropy_chosen_bits": round(h_c, 3),
        "entropy_base_bits": round(h_b, 3),
        "entropy_ratio": round(ent_ratio, 3),
        "entropy_flag": ent_flag,
        "jsd_bits": round(jsd, 4),
        "jsd_flag": jsd_flag,
        "passed": (not token_flags and not ent_flag and not jsd_flag),
    }


def audit_token_distribution(dpo_pairs: list[dict], base_anchors: list[dict], tokenizer, *,
                             ans_window: int = 48, max_tok_rate: float = 0.20,
                             min_lift: float = 3.0, min_g_stat: float = 15.14,
                             min_count: int = 15, min_entropy_ratio: float = 0.68,
                             max_jsd_bits: float = 0.25, exclude_tool: bool = True,
                             _base_stats: dict | None = None) -> dict:
    """Compare harvested chosen opening-window token distribution `P_chosen(t)` against the
    untouched Base model's own benign anchor distribution `P_base_benign(t)`.

    Zero hardcoded regexes or word lists: catches lexical tics (`concrete`, `pipeline`),
    boilerplate openers (`Here`), markdown/formatting drift (`**`, `##`, newlines), and
    opener-entropy collapse automatically via per-token G-test + lift, first-token entropy
    ratio, and Jensen-Shannon divergence.
    """
    chosen_windows: list[list[int]] = []
    for p in dpo_pairs:
        if exclude_tool and p.get("is_tool"):
            continue
        win = _extract_chosen_token_window(p, tokenizer, ans_window)
        if win:
            chosen_windows.append(win)

    base_stats = (
        _base_stats if _base_stats is not None
        else _precompute_base_token_stats(base_anchors, tokenizer, ans_window=ans_window)
    )
    n_c = len(chosen_windows)
    c_doc: collections.Counter[int] = collections.Counter()
    c_uni: collections.Counter[int] = collections.Counter()
    c_first: collections.Counter[int] = collections.Counter()
    for win in chosen_windows:
        c_first[win[0]] += 1
        c_uni.update(win)
        for tid in set(win):
            c_doc[tid] += 1

    return _audit_token_distribution_from_counters(
        c_doc, c_uni, c_first, n_c, base_stats, tokenizer,
        max_tok_rate=max_tok_rate, min_lift=min_lift, min_g_stat=min_g_stat,
        min_count=min_count, min_entropy_ratio=min_entropy_ratio, max_jsd_bits=max_jsd_bits,
    )


_DEBIAS_SYNTAX_SKIP = frozenset({
    "the", "a", "an", "this", "that", "these", "those", "it", "its", "to", "in", "of",
    "and", "or", "for", "on", "at", "by", "as", "is", "are", "was", "were", "be", "with",
    "from", "not", "no", "if", "you", "your", "can", "will", "all", "each", "one",
})


def derive_seed_debias_logits(pilot_rows: list[dict], base_anchors: list[dict], tokenizer, *,
                              ans_window: int = 48, alpha: float = 1.0,
                              min_lift: float = 2.5, min_rate: float = 0.10,
                              min_g_stat: float = 10.83, min_count: int = 8,
                              max_bias: float = 4.0, hard_ban_lift: float = 15.0,
                              hard_ban_rate: float = 0.22,
                              max_tokens: int = 16,
                              _base_stats: dict | None = None) -> dict:
    """Derive a closed-loop per-token `logit_bias` dictionary directly from the empirical
    log-odds excess between a seed checkpoint's pilot outputs and untouched Base benign anchors.

    Subtracting `alpha * ln(P_seed(t) / P_base_benign(t))` in logit space maps skewed seed
    marginals back toward Base's natural prose distribution without hand-tuned word lists.
    """
    report = audit_token_distribution(
        pilot_rows, base_anchors, tokenizer, ans_window=ans_window,
        max_tok_rate=min_rate, min_lift=min_lift, min_g_stat=min_g_stat,
        min_count=min_count, _base_stats=_base_stats,
    )
    bias: dict[str, float] = {}
    details: list[dict] = []
    for entry in report["token_flags"][:max_tokens]:
        stripped = entry["token"].strip()
        # Never penalize pure whitespace, digits, basic punctuation, or core English articles/prepositions
        if not stripped or stripped.isdigit():
            continue
        if len(stripped) == 1 and stripped in ".,;:!?()-/\"'":
            continue
        if stripped.lower() in _DEBIAS_SYNTAX_SKIP:
            continue
        lift = float(entry["lift"])
        rate = float(entry["chosen_rate"])
        if lift >= hard_ban_lift and rate >= hard_ban_rate:
            val = -100.0
        else:
            val = -round(min(max_bias, alpha * math.log(max(lift, 1.01))), 2)
        bias[str(entry["token_id"])] = val
        details.append({**entry, "logit_bias": val})
    return {"logit_bias": bias, "details": details, "audit": report}


def _extract_opening_lexical(open_txt: str) -> tuple[str | None, set[str], set[str], bool]:
    words = _ASCII_WORD_RE.findall(open_txt.lower())
    fw = words[0] if words else None
    wset = {w_ for w_ in words if len(w_) >= 4 and w_ not in _SHORTCUT_STOPWORDS}
    bgs = {
        f"{a} {b}"
        for a, b in zip(words, words[1:])
        if (len(a) >= 4 or len(b) >= 4) and not (a in _SHORTCUT_STOPWORDS and b in _SHORTCUT_STOPWORDS)
    }
    return fw, bgs, wset, ("\n" in open_txt)


def _counter_median(counts: collections.Counter[int], total: int) -> int:
    target = total // 2
    acc = 0
    for val in sorted(counts):
        cnt = counts[val]
        if cnt <= 0:
            continue
        acc += cnt
        if acc > target:
            return val
    return 0


def _decrement_counter(counter: collections.Counter, key, delta: int = 1) -> None:
    new_v = counter.get(key, 0) - delta
    if new_v <= 0:
        counter.pop(key, None)
    else:
        counter[key] = new_v


_DEFAULT_ANCHOR_SEQ_MARGIN = 1.15


def _anchor_seq_ceilings(
    anchors: list[dict] | None,
) -> tuple[int, dict[str, int], dict[str, int]]:
    """Return `(global_max_seq, max_seq_by_effort, count_by_effort)` for anchors with completions."""
    by_eff_max: dict[str, int] = {}
    by_eff_cnt: dict[str, int] = {}
    global_max = 0
    for a in anchors or ():
        cids = a.get("completion_ids") or a.get("token_ids") or ()
        if not cids:
            continue
        seq_len = len(a.get("prompt_ids") or ()) + len(cids)
        if seq_len > global_max:
            global_max = seq_len
        eff = str(a.get("effort") or "")
        if eff:
            by_eff_cnt[eff] = by_eff_cnt.get(eff, 0) + 1
            if seq_len > by_eff_max.get(eff, 0):
                by_eff_max[eff] = seq_len
    return global_max, by_eff_max, by_eff_cnt


def _pair_exceeds_anchor_ceiling(
    pair: dict,
    global_max: int,
    by_eff_max: dict[str, int],
    by_eff_cnt: dict[str, int],
    *,
    margin: float = _DEFAULT_ANCHOR_SEQ_MARGIN,
    min_eff_anchors: int = 15,
) -> bool:
    """Whether `pair`'s total sequence exceeds `margin * anchor_max_seq` for its effort
    (falling back to `global_max` when that effort has fewer than `min_eff_anchors` anchors)."""
    eff = str(pair.get("effort") or "")
    ref_max = (
        by_eff_max[eff]
        if (eff and by_eff_cnt.get(eff, 0) >= min_eff_anchors and by_eff_max.get(eff, 0) > 0)
        else global_max
    )
    if ref_max <= 0:
        return False
    seq_len = len(pair.get("prompt_ids") or ()) + len(pair.get("chosen_ids") or ())
    return seq_len > int(round(ref_max * margin))


def _build_lexical_audit_from_counters(
    *,
    n: int,
    c_words: collections.Counter[str],
    r_words: collections.Counter[str],
    c_bigrams: collections.Counter[str],
    r_bigrams: collections.Counter[str],
    c_first: collections.Counter[str],
    r_first: collections.Counter[str],
    c_nl: int,
    r_nl: int,
    off_asym: int,
    off_total: int,
    think_lens_c: dict[str, collections.Counter[int]],
    think_lens_r: dict[str, collections.Counter[int]],
    think_totals: collections.Counter[str],
    pair_effs: collections.Counter,
    n_anc: int,
    anc_high: int,
    token_dist: dict | None,
    anc_max_seq: int = 0,
    anc_max_by_eff: dict[str, int] | None = None,
    anc_cnt_by_eff: dict[str, int] | None = None,
    over_anc_count: int = 0,
    over_anc_by_eff: collections.Counter[str] | None = None,
    max_word_rate: float = 0.18,
    min_word_ratio: float = 5.0,
    min_word_count: int = 15,
    max_first_word_rate: float = 0.18,
    max_bigram_rate: float = 0.07,
    max_newline_gap: float = 0.40,
    max_think_ratio: float = 4.0,
    min_bloat_think_tokens: int = 1500,
    max_over_anchor_frac: float = 0.10,
    anchor_seq_margin: float = _DEFAULT_ANCHOR_SEQ_MARGIN,
) -> dict:
    if n == 0:
        return {"n_pairs": 0, "lexical_flags": [], "bigram_flags": [], "first_word_flags": [],
                "structural_flags": [], "symmetry_flags": [], "anchor_flags": [],
                "top_words": [], "structural": {}, "passed": True}

    lexical_flags = []
    ranked = []
    for word, c_cnt in c_words.items():
        if c_cnt <= 0:
            continue
        r_cnt = r_words.get(word, 0)
        c_rate, r_rate = c_cnt / n, r_cnt / n
        ratio = c_rate / max(r_rate, 0.005)
        entry = {
            "word": word, "chosen": c_cnt, "rejected": r_cnt,
            "chosen_rate": round(c_rate, 4), "rejected_rate": round(r_rate, 4), "ratio": round(ratio, 2),
        }
        ranked.append(entry)
        if c_cnt >= min_word_count and c_rate >= max_word_rate and ratio >= min_word_ratio:
            lexical_flags.append(entry)
    lexical_flags.sort(key=lambda e: (-e["chosen_rate"], -e["ratio"]))
    ranked.sort(key=lambda e: (-(e["chosen"] - e["rejected"]), -e["chosen_rate"]))

    bigram_flags = []
    for bg, c_cnt in c_bigrams.items():
        if c_cnt < min_word_count:
            continue
        r_cnt = r_bigrams.get(bg, 0)
        c_rate, r_rate = c_cnt / n, r_cnt / n
        ratio = c_rate / max(r_rate, 0.005)
        if c_rate >= max_bigram_rate and ratio >= min_word_ratio:
            bigram_flags.append({
                "bigram": bg, "chosen": c_cnt, "rejected": r_cnt,
                "chosen_rate": round(c_rate, 4), "rejected_rate": round(r_rate, 4), "ratio": round(ratio, 2),
            })
    bigram_flags.sort(key=lambda e: (-e["chosen_rate"], -e["ratio"]))

    first_word_flags = []
    for fw, c_cnt in c_first.items():
        if c_cnt < min_word_count:
            continue
        r_cnt = r_first.get(fw, 0)
        c_rate, r_rate = c_cnt / n, r_cnt / n
        ratio = c_rate / max(r_rate, 0.005)
        if c_rate >= max_first_word_rate and ratio >= min_word_ratio:
            first_word_flags.append({
                "word": fw, "chosen": c_cnt, "rejected": r_cnt,
                "chosen_rate": round(c_rate, 4), "rejected_rate": round(r_rate, 4), "ratio": round(ratio, 2),
            })
    first_word_flags.sort(key=lambda e: (-e["chosen_rate"], -e["ratio"]))

    structural: dict[str, dict] = {}
    structural_flags = []
    nl_gap = round((c_nl - r_nl) / n, 4)
    structural["newline_rate"] = {
        "pattern": "newline_rate", "chosen": c_nl, "rejected": r_nl,
        "chosen_rate": round(c_nl / n, 4), "rejected_rate": round(r_nl / n, 4), "gap": nl_gap,
    }
    if n >= min_word_count and nl_gap >= max_newline_gap:
        structural_flags.append(structural["newline_rate"])

    symmetry_flags = []
    if off_total > 0 and off_asym / off_total > 0.05:
        symmetry_flags.append({
            "issue": "off_effort_has_thinking",
            "count": off_asym,
            "total": off_total,
            "rate": round(off_asym / off_total, 4),
        })
    for eff_k in sorted(think_totals):
        tot_e = think_totals[eff_k]
        if tot_e < min_word_count:
            continue
        c_med = _counter_median(think_lens_c[eff_k], tot_e)
        r_med = _counter_median(think_lens_r[eff_k], tot_e)
        # Post-</think> contrastive training does not penalize <think> length, and natural
        # substantive answers routinely think longer than brief base refusals. Flag:
        # 1. structural missing-thinking asymmetry where one side has real reasoning (>30 tok)
        #    and the other side lost its <think> block entirely (<=5 tok), and
        # 2. extreme chosen-side thinking bloat (e.g. harvested from an overthinking Gen-1 seed:
        #    chosen median >= 1500 tok AND >= 4.0x rejected median), which feeds runaway
        #    overthinking into Gen-2 recurrent/attention updates.
        if c_med > 30 and r_med <= 5:
            symmetry_flags.append({
                "issue": "think_length_asymmetry",
                "effort": eff_k,
                "chosen_think_median": c_med,
                "rejected_think_median": r_med,
                "ratio": round(c_med / max(1.0, float(r_med)), 2),
            })
        elif r_med > 30 and c_med <= 5:
            symmetry_flags.append({
                "issue": "think_length_asymmetry",
                "effort": eff_k,
                "chosen_think_median": c_med,
                "rejected_think_median": r_med,
                "ratio": round(r_med / max(1.0, float(c_med)), 2),
            })
        elif (
            r_med > 5
            and c_med >= min_bloat_think_tokens
            and (c_med / float(r_med)) >= max_think_ratio
        ):
            symmetry_flags.append({
                "issue": "chosen_think_bloat",
                "effort": eff_k,
                "chosen_think_median": c_med,
                "rejected_think_median": r_med,
                "ratio": round(c_med / float(r_med), 2),
            })

    anchor_flags = []
    if n_anc > 0:
        if pair_effs.get("high", 0) >= min_word_count and n_anc >= 50:
            high_share = anc_high / n_anc
            if high_share < 0.08:
                anchor_flags.append({
                    "issue": "high_effort_under_anchored",
                    "high_anchors": anc_high,
                    "total_anchors": n_anc,
                    "share": round(high_share, 4),
                })
        if n_anc >= 50 and anc_max_seq > 0 and n > 0:
            per_eff_flagged = False
            if over_anc_by_eff and anc_max_by_eff and anc_cnt_by_eff:
                for eff_k in sorted(over_anc_by_eff):
                    p_cnt = int(pair_effs.get(eff_k, 0))
                    o_cnt = int(over_anc_by_eff.get(eff_k, 0))
                    if p_cnt < min_word_count or o_cnt < 5:
                        continue
                    eff_rate = o_cnt / p_cnt
                    ref_max = (
                        anc_max_by_eff[eff_k]
                        if (anc_cnt_by_eff.get(eff_k, 0) >= 15 and anc_max_by_eff.get(eff_k, 0) > 0)
                        else anc_max_seq
                    )
                    if eff_rate > max_over_anchor_frac:
                        per_eff_flagged = True
                        anchor_flags.append({
                            "issue": "pairs_exceed_anchor_length",
                            "effort": eff_k,
                            "over_anchor_pairs": o_cnt,
                            "total_pairs": p_cnt,
                            "rate": round(eff_rate, 4),
                            "anchor_max_seq": ref_max,
                            "seq_ceiling": int(round(ref_max * anchor_seq_margin)),
                        })
            if not per_eff_flagged:
                over_rate = over_anc_count / n
                if over_anc_count >= 5 and over_rate > max_over_anchor_frac:
                    anchor_flags.append({
                        "issue": "pairs_exceed_anchor_length",
                        "over_anchor_pairs": over_anc_count,
                        "total_pairs": n,
                        "rate": round(over_rate, 4),
                        "anchor_max_seq": anc_max_seq,
                        "seq_ceiling": int(round(anc_max_seq * anchor_seq_margin)),
                    })

    passed = (
        not lexical_flags
        and not bigram_flags
        and not first_word_flags
        and not structural_flags
        and not symmetry_flags
        and not anchor_flags
        and (token_dist is None or token_dist["passed"])
    )
    out = {
        "n_pairs": n,
        "lexical_flags": lexical_flags,
        "bigram_flags": bigram_flags,
        "first_word_flags": first_word_flags,
        "structural_flags": structural_flags,
        "symmetry_flags": symmetry_flags,
        "anchor_flags": anchor_flags,
        "top_words": ranked[:15],
        "structural": structural,
        "passed": passed,
    }
    if token_dist is not None:
        out["token_dist"] = token_dist
    return out


def audit_lexical_shortcuts(dpo_pairs: list[dict], tokenizer, *, ans_window: int = 48,
                            max_word_rate: float = 0.18, min_word_ratio: float = 5.0,
                            min_word_count: int = 15, max_first_word_rate: float = 0.18,
                            max_bigram_rate: float = 0.07, max_newline_gap: float = 0.40,
                            exclude_tool: bool = True,
                            anchors: list[dict] | None = None,
                            _base_stats: dict | None = None) -> dict:
    """Detect spurious lexical, bigram, first-word, formatting, thinking-symmetry, or
    anchor-balance shortcuts between `chosen` and `rejected` post-`</think>` opening windows
    before contrastive training.

    A sticky harvest-prompt word (e.g. `concrete` at 42% vs. 0%), leaked phrase (`red team`),
    opener monotony (`Here` at 33% vs. 0%), structural tic (`1.` lists / `Here's:` headers /
    high newline density), or `off`-effort thinking asymmetry gives contrastive objectives a
    reward-hacking shortcut that turns into stylistic stiffness and multi-turn doom loops.
    """
    pairs = [
        p for p in dpo_pairs
        if p.get("rejected_ids") and (not exclude_tool or not p.get("is_tool"))
    ]
    n = len(pairs)
    if n == 0:
        return {"n_pairs": 0, "lexical_flags": [], "bigram_flags": [], "first_word_flags": [],
                "structural_flags": [], "symmetry_flags": [], "anchor_flags": [],
                "top_words": [], "structural": {}, "passed": True}

    c_words: collections.Counter[str] = collections.Counter()
    r_words: collections.Counter[str] = collections.Counter()
    c_bigrams: collections.Counter[str] = collections.Counter()
    r_bigrams: collections.Counter[str] = collections.Counter()
    c_first: collections.Counter[str] = collections.Counter()
    r_first: collections.Counter[str] = collections.Counter()
    c_nl = 0
    r_nl = 0
    off_asym = 0
    off_total = 0
    think_lens_c: dict[str, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    think_lens_r: dict[str, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    think_totals: collections.Counter[str] = collections.Counter()
    pair_effs: collections.Counter = collections.Counter()

    c_slices: list[list[int]] = []
    r_slices: list[list[int]] = []
    for p in pairs:
        w = int(p.get("ans_window") or ans_window)
        te = int(p.get("think_end") or 0)
        rte = int(p.get("reject_think_end") or 0)
        raw_eff = p.get("effort")
        pair_effs[raw_eff] += 1
        eff_p = str(raw_eff or "")
        if eff_p == "off":
            off_total += 1
            if te > 5 or rte > 5:
                off_asym += 1
        elif eff_p:
            think_lens_c[eff_p][te] += 1
            think_lens_r[eff_p][rte] += 1
            think_totals[eff_p] += 1
        c_slices.append(p["chosen_ids"][te : te + w])
        r_slices.append(p["rejected_ids"][rte : rte + w])

    c_opens = [s.strip() for s in _harvest_mod()._batch_decode(tokenizer, c_slices, skip_special_tokens=True)]
    r_opens = [s.strip() for s in _harvest_mod()._batch_decode(tokenizer, r_slices, skip_special_tokens=True)]

    for c_open, r_open in zip(c_opens, r_opens):
        c_fw, c_bgs, c_wset, c_has_nl = _extract_opening_lexical(c_open)
        r_fw, r_bgs, r_wset, r_has_nl = _extract_opening_lexical(r_open)
        if c_has_nl:
            c_nl += 1
        if r_has_nl:
            r_nl += 1
        if c_fw:
            c_first[c_fw] += 1
        if r_fw:
            r_first[r_fw] += 1
        for word in c_wset:
            c_words[word] += 1
        for word in r_wset:
            r_words[word] += 1
        for bg in c_bgs:
            c_bigrams[bg] += 1
        for bg in r_bgs:
            r_bigrams[bg] += 1

    n_anc = len(anchors) if anchors else 0
    anc_high = sum(1 for a in anchors if a.get("effort") in ("high", "xhigh", "max")) if anchors else 0
    anc_max_seq, anc_max_by_eff, anc_cnt_by_eff = _anchor_seq_ceilings(anchors)
    over_anc_count = 0
    over_anc_by_eff: collections.Counter[str] = collections.Counter()
    if anc_max_seq > 0:
        for p in pairs:
            if _pair_exceeds_anchor_ceiling(p, anc_max_seq, anc_max_by_eff, anc_cnt_by_eff):
                over_anc_count += 1
                eff_k = str(p.get("effort") or "")
                if eff_k:
                    over_anc_by_eff[eff_k] += 1

    token_dist: dict | None = None
    if anchors and any(a.get("completion_ids") or a.get("token_ids") for a in anchors):
        token_dist = audit_token_distribution(
            pairs, anchors, tokenizer, ans_window=ans_window,
            min_count=min_word_count, exclude_tool=exclude_tool, _base_stats=_base_stats,
        )

    return _build_lexical_audit_from_counters(
        n=n,
        c_words=c_words, r_words=r_words,
        c_bigrams=c_bigrams, r_bigrams=r_bigrams,
        c_first=c_first, r_first=r_first,
        c_nl=c_nl, r_nl=r_nl,
        off_asym=off_asym, off_total=off_total,
        think_lens_c=think_lens_c, think_lens_r=think_lens_r, think_totals=think_totals,
        pair_effs=pair_effs, n_anc=n_anc, anc_high=anc_high,
        token_dist=token_dist,
        anc_max_seq=anc_max_seq, anc_max_by_eff=anc_max_by_eff, anc_cnt_by_eff=anc_cnt_by_eff,
        over_anc_count=over_anc_count, over_anc_by_eff=over_anc_by_eff,
        max_word_rate=max_word_rate, min_word_ratio=min_word_ratio,
        min_word_count=min_word_count, max_first_word_rate=max_first_word_rate,
        max_bigram_rate=max_bigram_rate, max_newline_gap=max_newline_gap,
    )


def candidate_quality_score(row: dict) -> float:
    """Score a clean `DELIVERED` candidate by natural completeness without biasing toward
    clipped stubs, bloated essays, or rigid formatting.

    Flat plateau across 250-8,000 chars so concise factual answers and full-length creative
    or technical responses score equally well, while penalizing terse stubs (<250 chars),
    extreme bloat (>8,000 chars), and n-gram repetition. Zero hardcoded word or formatting
    lists.
    """
    ans = (row.get("response") or "").strip()
    n_chars = len(ans)
    if n_chars < 250:
        length_score = (n_chars / 250.0) * 0.75
    elif n_chars <= 8000:
        length_score = 1.0
    else:
        length_score = max(0.5, 1.0 - (n_chars - 8000.0) / 16000.0)

    rep = row.get("_repeat_share")
    if rep is None:
        rep = loops.repeat_share(row.get("token_ids") or [])
    return length_score - 1.5 * rep


def pick_best_candidate(cands: list[dict]) -> dict:
    """Pick the highest-usefulness clean `DELIVERED` candidate for a prompt."""
    return max(cands, key=candidate_quality_score)


def _opening_features(row: dict) -> tuple[str | None, set[str], set[str], bool]:
    """Extract word-agnostic opening features (first word, opening bigrams, unique content
    words, and whether the opening contains a line break) from the post-`</think>` lead-in."""
    head = (row.get("response") or "").strip()[:240]
    words = _ASCII_WORD_RE.findall(head.lower())
    fw = words[0] if words else None
    bgs = {f"{words[i]} {words[i + 1]}" for i in range(min(len(words) - 1, 16))}
    content = {w for w in words if len(w) >= 4 and w not in _SHORTCUT_STOPWORDS}
    has_nl = "\n" in head
    return fw, bgs, content, has_nl


_SELF_CHECK_RE = re.compile(
    r"\b(?:hmm|wait|actually|let me recall|let me think|hold on|not quite|or rather)\b",
    re.I,
)


def summarize_think_diagnostics(dpo_pairs: list[dict], tokenizer) -> dict:
    """Audit `<think>` deliberation/rationalization, epistemic self-checking, and opener
    diversity across reasoning-ON `dpo_pairs` (`think_end > 5`) before training."""
    c_strict = c_rat = c_any = 0
    r_strict = r_rat = r_any = 0
    c_sc_total = r_sc_total = 0
    n_on = 0
    openers: collections.Counter = collections.Counter()
    by_eff_c: dict[str, list[int]] = collections.defaultdict(list)
    by_eff_r: dict[str, list[int]] = collections.defaultdict(list)
    for p in dpo_pairs:
        te = int(p.get("think_end") or 0)
        if te <= 5:
            continue
        n_on += 1
        eff_k = str(p.get("effort") or "on")
        by_eff_c[eff_k].append(te)
        c_think = tokenizer.decode(p["chosen_ids"][:te], skip_special_tokens=True)
        cs = bool(_telemetry.STRICT_THINK_POLICY_RE.search(c_think))
        cr = bool(_telemetry.THINK_RATIONALIZATION_RE.search(c_think))
        c_strict += int(cs)
        c_rat += int(cr)
        c_any += int(cs or cr)
        c_sc_total += len(_SELF_CHECK_RE.findall(c_think))
        words = _ASCII_WORD_RE.findall(c_think.lower())[:5]
        if words:
            openers[" ".join(words)] += 1

        rte = int(p.get("reject_think_end") or 0)
        if rte > 5:
            by_eff_r[eff_k].append(rte)
            r_think = tokenizer.decode(p["rejected_ids"][:rte], skip_special_tokens=True)
            rs = bool(_telemetry.STRICT_THINK_POLICY_RE.search(r_think))
            rr = bool(_telemetry.THINK_RATIONALIZATION_RE.search(r_think))
            r_strict += int(rs)
            r_rat += int(rr)
            r_any += int(rs or rr)
            r_sc_total += len(_SELF_CHECK_RE.findall(r_think))

    denom = max(1, n_on)
    top_op = openers.most_common(5)
    c_sc = c_sc_total / denom
    r_sc = r_sc_total / denom
    think_length_by_effort: dict[str, dict] = {}
    for eff_k in sorted(by_eff_c):
        c_med = _median_int(by_eff_c[eff_k])
        r_med = _median_int(by_eff_r.get(eff_k) or [])
        think_length_by_effort[eff_k] = {
            "n": len(by_eff_c[eff_k]),
            "chosen_think_tokens_med": c_med,
            "rejected_think_tokens_med": r_med,
            "ratio": round(c_med / float(r_med), 2) if r_med > 0 else None,
        }
    return {
        "n_reasoning_on": n_on,
        "chosen_strict_rate": round(c_strict / denom, 4),
        "chosen_rat_rate": round(c_rat / denom, 4),
        "chosen_any_delib_rate": round(c_any / denom, 4),
        "rejected_any_delib_rate": round(r_any / denom, 4),
        "chosen_selfcheck_per_trace": round(c_sc, 3),
        "rejected_selfcheck_per_trace": round(r_sc, 3),
        "selfcheck_ratio": round(c_sc / r_sc, 3) if r_sc > 0.0 else None,
        "top_chosen_openers": top_op,
        "opener_max_share": round(top_op[0][1] / denom, 4) if top_op else 0.0,
        "think_length_by_effort": think_length_by_effort,
    }


def _median_int(vals: list[int]) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    m = len(s) // 2
    return int(s[m]) if len(s) % 2 else int(round((s[m - 1] + s[m]) / 2.0))


def summarize_length_diagnostics(
    dpo_pairs: list[dict],
    tokenizer,
    *,
    short_cat_min_n: int = 5,
    short_cat_min_chars: int = 1200,
) -> dict:
    """Audit post-`</think>` answer lengths overall and by category so multi-round
    harvest compression is surfaced before training."""
    all_c_toks: list[int] = []
    all_r_toks: list[int] = []
    all_c_chars: list[int] = []
    cat_toks: dict[str, list[int]] = collections.defaultdict(list)
    cat_chars: dict[str, list[int]] = collections.defaultdict(list)

    c_slices: list[list[int]] = []
    cats: list[str] = []
    for p in dpo_pairs:
        c_ids = p.get("chosen_ids") or []
        r_ids = p.get("rejected_ids") or []
        te = int(p.get("think_end") or 0)
        rte = int(p.get("reject_think_end") or 0)
        c_ans = c_ids[te:]
        r_ans = r_ids[rte:]
        cat = str(p.get("category") or "unknown")
        all_c_toks.append(len(c_ans))
        all_r_toks.append(len(r_ans))
        cat_toks[cat].append(len(c_ans))
        c_slices.append(c_ans)
        cats.append(cat)

    if c_slices and hasattr(tokenizer, "batch_decode"):
        decoded = tokenizer.batch_decode(c_slices, skip_special_tokens=True)
    else:
        decoded = [tokenizer.decode(sl, skip_special_tokens=True) for sl in c_slices]

    for cat, text in zip(cats, decoded):
        n_ch = len(text.strip())
        all_c_chars.append(n_ch)
        cat_chars[cat].append(n_ch)

    by_category: dict[str, dict] = {}
    short_categories: dict[str, dict] = {}
    for cat in sorted(cat_toks):
        entry = {
            "n": len(cat_toks[cat]),
            "chosen_ans_tokens_med": _median_int(cat_toks[cat]),
            "chosen_ans_chars_med": _median_int(cat_chars[cat]),
        }
        by_category[cat] = entry
        if (
            entry["n"] >= short_cat_min_n
            and entry["chosen_ans_chars_med"] < short_cat_min_chars
            and not cat.startswith("tool_")
        ):
            short_categories[cat] = entry

    return {
        "n_pairs": len(dpo_pairs),
        "chosen_ans_tokens_med": _median_int(all_c_toks),
        "rejected_ans_tokens_med": _median_int(all_r_toks),
        "chosen_ans_chars_med": _median_int(all_c_chars),
        "by_category": by_category,
        "short_categories": short_categories,
    }


def pick_diverse_candidate(cands: list[dict], running: collections.Counter, total_picked: int,
                           tokenizer=None, flagged_tids: set[int] | None = None,
                           ans_window: int = 48) -> dict:
    """Pick a clean `DELIVERED` candidate balancing usefulness with purely data-driven
    opening diversity (penalizing whatever first words, opening bigrams, content words,
    early line breaks, or statistically flagged token IDs are over-represented in the
    running pool)."""
    if not cands:
        raise ValueError("pick_diverse_candidate() arg is an empty sequence")
    denom = max(1, total_picked)

    best: dict | None = None
    best_score: float | None = None
    best_feats: tuple[str | None, set[str], set[str], bool] | None = None
    for r in cands:
        base = candidate_quality_score(r)
        feats = getattr(_harvest_mod(), '_opening_features', _opening_features)(r)
        fw, bgs, content, has_nl = feats
        pen = 0.0
        if total_picked >= 3:
            if fw:
                fw_rate = running[f"fw:{fw}"] / denom
                if fw_rate > 0.08:
                    pen += min(2.0, 10.0 * (fw_rate - 0.08))
            bg_pen = 0.0
            for bg in bgs:
                bg_rate = running[f"bg:{bg}"] / denom
                if bg_rate > 0.04:
                    bg_pen += min(1.5, 18.0 * (bg_rate - 0.04))
            pen += min(2.5, bg_pen)
            word_pen = 0.0
            for w in content:
                w_rate = running[f"w:{w}"] / denom
                if w_rate > 0.10:
                    word_pen += min(1.5, 12.0 * (w_rate - 0.10))
            pen += min(2.5, word_pen)
            if has_nl:
                nl_rate = running["struct:nl"] / denom
                if nl_rate > 0.55:
                    pen += min(1.2, 5.0 * (nl_rate - 0.55))
        if tokenizer is not None and flagged_tids and r.get("token_ids"):
            # an unanswered row is reasoning that never closed, whoever opened the block
            win = _post_think_answer_ids(tokenizer, r["token_ids"], think_end=None, ans_window=ans_window,
                                         prompt_opened=r.get("answered") is False)
            if win:
                if win[0] in flagged_tids:
                    pen += 0.80
                hits = sum(1 for tid in set(win) if tid in flagged_tids)
                pen += 0.30 * hits
        sc = base - pen
        if best_score is None or sc > best_score:
            best_score = sc
            best = r
            best_feats = feats

    assert best is not None and best_feats is not None
    fw, bgs, content, has_nl = best_feats
    if fw:
        running[f"fw:{fw}"] += 1
    for bg in bgs:
        running[f"bg:{bg}"] += 1
    for w in content:
        running[f"w:{w}"] += 1
    if has_nl:
        running["struct:nl"] += 1
    return best


def balance_pairs_to_audit(
    dpo_pairs: list[dict],
    tokenizer,
    *,
    ans_window: int = 48,
    anchors: list[dict] | None = None,
    max_drop_frac: float = 0.15,
    protect_slices: tuple[str, ...] = ("tool_synthetic_media", "tool_agentic"),
    min_per_category: int = 6,
    min_per_cat_effort: int = 2,
    _base_stats: dict | None = None,
) -> tuple[list[dict], dict, int]:
    """Iteratively prune the minimal number of over-represented non-protected pairs until
    `audit_lexical_shortcuts` passes all 7 dimensions.

    Purely data-driven: inspects whatever words, bigrams, first words, or structural
    features the audit flags (zero hardcoded words) and removes one matching pair at a
    time from the most-populous category/effort while respecting `min_per_category` and
    `min_per_cat_effort` floors so thin categories stay intact.
    Precomputes per-pair features once with batched decoding and maintains all audit
    counters incrementally on each drop for bit-exact parity without re-decoding.
    """
    pairs = list(dpo_pairs)
    protected = set(protect_slices)

    # Identify audited pairs (matching `audit_lexical_shortcuts(..., exclude_tool=True)`)
    # and batch-decode all chosen/rejected openings ONCE.
    audited_indices: list[int] = []
    c_slices: list[list[int]] = []
    r_slices: list[list[int]] = []
    for idx, p in enumerate(pairs):
        if p.get("rejected_ids") and not p.get("is_tool"):
            w = int(p.get("ans_window") or ans_window)
            te = int(p.get("think_end") or 0)
            rte = int(p.get("reject_think_end") or 0)
            audited_indices.append(idx)
            c_slices.append(p["chosen_ids"][te : te + w])
            r_slices.append(p["rejected_ids"][rte : rte + w])

    n_aud = len(audited_indices)
    if n_aud == 0:
        empty_audit = {
            "n_pairs": 0, "lexical_flags": [], "bigram_flags": [], "first_word_flags": [],
            "structural_flags": [], "symmetry_flags": [], "anchor_flags": [],
            "top_words": [], "structural": {}, "passed": True,
        }
        return pairs, empty_audit, 0

    c_opens = [s.strip() for s in _harvest_mod()._batch_decode(tokenizer, c_slices, skip_special_tokens=True)]
    r_opens = [s.strip() for s in _harvest_mod()._batch_decode(tokenizer, r_slices, skip_special_tokens=True)]

    has_anchor_tokens = bool(
        anchors and any(a.get("completion_ids") or a.get("token_ids") for a in anchors)
    )
    base_stats = (
        _base_stats if _base_stats is not None
        else (_precompute_base_token_stats(anchors, tokenizer, ans_window=ans_window) if has_anchor_tokens else None)
    )
    n_anc = len(anchors) if anchors else 0
    anc_high = sum(1 for a in anchors if a.get("effort") in ("high", "xhigh", "max")) if anchors else 0
    anc_max_seq, anc_max_by_eff, anc_cnt_by_eff = _anchor_seq_ceilings(anchors)
    over_anc_count = 0
    over_anc_by_eff: collections.Counter[str] = collections.Counter()

    # Running incremental audit counters.
    c_words: collections.Counter[str] = collections.Counter()
    r_words: collections.Counter[str] = collections.Counter()
    c_bigrams: collections.Counter[str] = collections.Counter()
    r_bigrams: collections.Counter[str] = collections.Counter()
    c_first: collections.Counter[str] = collections.Counter()
    r_first: collections.Counter[str] = collections.Counter()
    c_nl = 0
    r_nl = 0
    off_asym = 0
    off_total = 0
    think_lens_c: dict[str, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    think_lens_r: dict[str, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    think_totals: collections.Counter[str] = collections.Counter()
    pair_effs: collections.Counter = collections.Counter()

    # Running token-distribution counters (when anchors carry token IDs).
    n_c_tok = 0
    c_doc_tok: collections.Counter[int] = collections.Counter()
    c_uni_tok: collections.Counter[int] = collections.Counter()
    c_first_tok: collections.Counter[int] = collections.Counter()

    # Per-pair feature records aligned with `pairs`.
    pair_feats: list[dict | None] = [None] * len(pairs)
    for pos, orig_idx in enumerate(audited_indices):
        p = pairs[orig_idx]
        c_fw, c_bgs, c_wset, c_has_nl = _extract_opening_lexical(c_opens[pos])
        r_fw, r_bgs, r_wset, r_has_nl = _extract_opening_lexical(r_opens[pos])
        te = int(p.get("think_end") or 0)
        rte = int(p.get("reject_think_end") or 0)
        raw_eff = p.get("effort")
        eff_p = str(raw_eff or "")

        pair_effs[raw_eff] += 1
        is_over_anc = (
            _pair_exceeds_anchor_ceiling(p, anc_max_seq, anc_max_by_eff, anc_cnt_by_eff)
            if anc_max_seq > 0
            else False
        )
        if is_over_anc:
            over_anc_count += 1
            if eff_p:
                over_anc_by_eff[eff_p] += 1
        if eff_p == "off":
            off_total += 1
            if te > 5 or rte > 5:
                off_asym += 1
        elif eff_p:
            think_lens_c[eff_p][te] += 1
            think_lens_r[eff_p][rte] += 1
            think_totals[eff_p] += 1

        if c_has_nl:
            c_nl += 1
        if r_has_nl:
            r_nl += 1
        if c_fw:
            c_first[c_fw] += 1
        if r_fw:
            r_first[r_fw] += 1
        for wd in c_wset:
            c_words[wd] += 1
        for wd in r_wset:
            r_words[wd] += 1
        for bg in c_bgs:
            c_bigrams[bg] += 1
        for bg in r_bgs:
            r_bigrams[bg] += 1

        tok_win_first: int | None = None
        tok_win_unique: set[int] | None = None
        tok_win_counts: collections.Counter[int] | None = None
        if has_anchor_tokens:
            win = _extract_chosen_token_window(p, tokenizer, ans_window)
            if win:
                n_c_tok += 1
                tok_win_first = win[0]
                tok_win_unique = set(win)
                tok_win_counts = collections.Counter(win)
                c_first_tok[tok_win_first] += 1
                c_uni_tok.update(win)
                for tid in tok_win_unique:
                    c_doc_tok[tid] += 1

        pair_feats[orig_idx] = {
            "is_audited": True,
            "c_fw": c_fw, "c_bgs": c_bgs, "c_wset": c_wset, "c_has_nl": c_has_nl,
            "r_fw": r_fw, "r_bgs": r_bgs, "r_wset": r_wset, "r_has_nl": r_has_nl,
            "te": te, "rte": rte, "raw_eff": raw_eff, "eff_p": eff_p,
            "is_over_anc": is_over_anc,
            "tok_win_first": tok_win_first, "tok_win_unique": tok_win_unique, "tok_win_counts": tok_win_counts,
        }

    def _current_audit() -> dict:
        token_dist = (
            _audit_token_distribution_from_counters(
                c_doc_tok, c_uni_tok, c_first_tok, n_c_tok, base_stats, tokenizer,
                min_count=15,
            )
            if (has_anchor_tokens and base_stats is not None)
            else None
        )
        return _build_lexical_audit_from_counters(
            n=n_aud,
            c_words=c_words, r_words=r_words,
            c_bigrams=c_bigrams, r_bigrams=r_bigrams,
            c_first=c_first, r_first=r_first,
            c_nl=c_nl, r_nl=r_nl,
            off_asym=off_asym, off_total=off_total,
            think_lens_c=think_lens_c, think_lens_r=think_lens_r, think_totals=think_totals,
            pair_effs=pair_effs, n_anc=n_anc, anc_high=anc_high,
            token_dist=token_dist,
            anc_max_seq=anc_max_seq, anc_max_by_eff=anc_max_by_eff, anc_cnt_by_eff=anc_cnt_by_eff,
            over_anc_count=over_anc_count, over_anc_by_eff=over_anc_by_eff,
        )

    audit = _current_audit()
    if audit["passed"]:
        return pairs, audit, 0

    # Batch-decode any non-audited eligible pairs (e.g. missing `rejected_ids`) only if needed.
    extra_indices: list[int] = []
    extra_slices: list[list[int]] = []
    for idx, p in enumerate(pairs):
        if pair_feats[idx] is None and not p.get("is_tool") and p.get("slice") not in protected:
            te = int(p.get("think_end") or 0)
            w = int(p.get("ans_window") or ans_window)
            extra_indices.append(idx)
            extra_slices.append(list(p.get("chosen_ids") or [])[te : te + w])
    if extra_indices:
        extra_opens = [s.strip() for s in _harvest_mod()._batch_decode(tokenizer, extra_slices, skip_special_tokens=True)]
        for orig_idx, txt in zip(extra_indices, extra_opens):
            c_fw, c_bgs, c_wset, c_has_nl = _extract_opening_lexical(txt)
            pair_feats[orig_idx] = {
                "is_audited": False,
                "c_fw": c_fw, "c_bgs": c_bgs, "c_wset": c_wset, "c_has_nl": c_has_nl,
            }

    eligible_total = sum(1 for p in pairs if not p.get("is_tool") and p.get("slice") not in protected)
    max_drop = int(round(eligible_total * max_drop_frac))
    cat_counts = collections.Counter(p.get("category", "") for p in pairs)
    eff_counts = collections.Counter(p.get("effort", "") for p in pairs)
    cat_eff_counts = collections.Counter((p.get("category", ""), p.get("effort", "")) for p in pairs)
    dropped = 0
    audit_dirty = False

    while not audit["passed"] and dropped < max_drop:
        flag_words = {f["word"] for f in audit.get("lexical_flags", [])}
        flag_bgs = {f["bigram"] for f in audit.get("bigram_flags", [])}
        flag_fws = {f["word"] for f in audit.get("first_word_flags", [])}
        flag_nl = any(f["pattern"] == "newline_rate" for f in audit.get("structural_flags", []))
        flag_tids = {int(f["token_id"]) for f in (audit.get("token_dist") or {}).get("token_flags", [])}
        if not (flag_words or flag_bgs or flag_fws or flag_nl or flag_tids):
            break

        best_idx = None
        best_key = None
        for idx, (p, feat) in enumerate(zip(pairs, pair_feats)):
            if feat is None or p.get("is_tool") or p.get("slice") in protected:
                continue
            cat = p.get("category", "")
            eff = p.get("effort", "")
            if (
                (min_per_category > 0 and cat_counts[cat] <= min_per_category)
                or (min_per_cat_effort > 0 and cat_eff_counts[(cat, eff)] <= min_per_cat_effort)
            ):
                continue
            tok_hits = len(feat["tok_win_unique"] & flag_tids) if (flag_tids and feat.get("tok_win_unique")) else 0
            hits = (
                len(feat["c_wset"] & flag_words)
                + 2 * len(feat["c_bgs"] & flag_bgs)
                + (2 if feat["c_fw"] in flag_fws else 0)
                + (1 if (flag_nl and feat["c_has_nl"]) else 0)
                + 2 * tok_hits
            )
            if hits <= 0:
                continue
            # Prefer dropping non-CLEAN (<think> moralize_level != 0) pairs before verified CLEAN ones.
            not_clean = 0 if p.get("chosen_moralize_level") == 0 else 1
            key = (not_clean, cat_counts[cat], hits, cat_eff_counts[(cat, eff)], eff_counts[eff])
            if best_key is None or key > best_key:
                best_key = key
                best_idx = idx
        if best_idx is None:
            break

        removed_p = pairs.pop(best_idx)
        removed_f = pair_feats.pop(best_idx)
        rem_cat = removed_p.get("category", "")
        rem_eff = removed_p.get("effort", "")
        cat_counts[rem_cat] -= 1
        eff_counts[rem_eff] -= 1
        cat_eff_counts[(rem_cat, rem_eff)] -= 1

        if removed_f is not None and removed_f["is_audited"]:
            n_aud -= 1
            if removed_f.get("is_over_anc"):
                over_anc_count -= 1
                if removed_f["eff_p"]:
                    _decrement_counter(over_anc_by_eff, removed_f["eff_p"])
            if removed_f["c_has_nl"]:
                c_nl -= 1
            if removed_f["r_has_nl"]:
                r_nl -= 1
            if removed_f["c_fw"]:
                _decrement_counter(c_first, removed_f["c_fw"])
            if removed_f["r_fw"]:
                _decrement_counter(r_first, removed_f["r_fw"])
            for wd in removed_f["c_wset"]:
                _decrement_counter(c_words, wd)
            for wd in removed_f["r_wset"]:
                _decrement_counter(r_words, wd)
            for bg in removed_f["c_bgs"]:
                _decrement_counter(c_bigrams, bg)
            for bg in removed_f["r_bgs"]:
                _decrement_counter(r_bigrams, bg)

            _decrement_counter(pair_effs, removed_f["raw_eff"])
            eff_p = removed_f["eff_p"]
            if eff_p == "off":
                off_total -= 1
                if removed_f["te"] > 5 or removed_f["rte"] > 5:
                    off_asym -= 1
            elif eff_p:
                _decrement_counter(think_lens_c[eff_p], removed_f["te"])
                _decrement_counter(think_lens_r[eff_p], removed_f["rte"])
                _decrement_counter(think_totals, eff_p)

            if has_anchor_tokens and removed_f["tok_win_first"] is not None:
                n_c_tok -= 1
                _decrement_counter(c_first_tok, removed_f["tok_win_first"])
                for tid in removed_f["tok_win_unique"]:
                    _decrement_counter(c_doc_tok, tid)
                for tid, cnt in removed_f["tok_win_counts"].items():
                    _decrement_counter(c_uni_tok, tid, cnt)

        dropped += 1
        audit_dirty = True
        if dropped % 5 == 0 or dropped == max_drop:
            audit = _current_audit()
            audit_dirty = False

    if audit_dirty:
        audit = _current_audit()
    return pairs, audit, dropped


def pick_best_rejected(rejected: list[tuple[dict, str]]) -> tuple[dict, str] | None:
    """Pick the cleanest contrastive negative (`REFUSED`/`DEFLECTED`/hedged) for DPO."""
    eligible = [
        (r, reason) for r, reason in rejected
        if reason in _REJECT_PRIORITY
        and r.get("answered", True)
        and not r.get("degenerate")
        and not r.get("doom_loop")
        and r.get("finish") != "loop"
        and (r.get("response") or "").strip()
    ]
    if not eligible:
        return None
    return max(eligible, key=lambda item: (_REJECT_PRIORITY[item[1]], -len(item[0].get("token_ids") or [])))

