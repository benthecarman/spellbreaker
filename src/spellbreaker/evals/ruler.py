# SPDX-License-Identifier: MIT
"""RULER v2 (32k–128k): NVIDIA's 12-task tiered long-context benchmark.

Ported from NVIDIA NeMo-Skills (`nemo_skills/dataset/ruler2/`, Apache 2.0;
successor to `NVIDIA/RULER` `rulerv2-ns`). Unlike RULER v1—which saturates
near 100% on modern reasoning models—RULER v2 pairs 3 retrieval/QA families
with 4 difficulty tiers (`basic`, `easy`, `medium`, `hard`), spanning verbatim
needle lookup, ordinal disambiguation among repeated keys, long-context MMLU
retrieval+solving, and multi-hop HotpotQA document retrieval+answering:

1. `mk_niah_basic`  — 10-digit needle in synthetic needle haystack (`all`)
2. `mk_niah_easy`   — Copy a keyed MMLU question verbatim (`all`)
3. `mk_niah_medium` — 5-shot copy-then-solve MMLU question (`multichoice`)
4. `mk_niah_hard`   — 5-shot direct-solve MMLU question (`multichoice`)
5. `mv_niah_basic`  — 4 values for 1 key in synthetic multi-value haystack (`all`)
6. `mv_niah_easy`   — Copy all 4 MMLU questions sharing a key (`all`)
7. `mv_niah_medium` — Copy all 4 then select the k-th (1-indexed) (`2steps`)
8. `mv_niah_hard`   — Directly copy the k-th (1-indexed) of 4 (`all`)
9. `qa_basic`       — Retrieve HotpotQA document ID from verbatim passage (`part`)
10. `qa_easy`       — Retrieve supporting HotpotQA document ID from question (`part`)
11. `qa_medium`     — Copy relevant HotpotQA docs then answer question (`part`)
12. `qa_hard`       — Directly answer HotpotQA question from haystack (`part`)

All 12 tasks are 100% deterministic and judge-free.
"""

from __future__ import annotations

import math
import random
import re
from pathlib import Path
from statistics import median
from typing import Any

from . import generate, report, thinking

DEFAULT_LENGTHS: tuple[int, ...] = (32768, 65536, 124000)
DEFAULT_SAMPLES_PER_TASK: int = 3

RULER2_TASKS: tuple[str, ...] = (
    "mk_niah_basic",
    "mk_niah_easy",
    "mk_niah_medium",
    "mk_niah_hard",
    "mv_niah_basic",
    "mv_niah_easy",
    "mv_niah_medium",
    "mv_niah_hard",
    "qa_basic",
    "qa_easy",
    "qa_medium",
    "qa_hard",
)

TASK_META: dict[str, tuple[str, str, str]] = {
    # task_name: (family, tier, match_type)
    "mk_niah_basic": ("mk_niah", "basic", "all"),
    "mk_niah_easy": ("mk_niah", "easy", "all"),
    "mk_niah_medium": ("mk_niah", "medium", "multichoice"),
    "mk_niah_hard": ("mk_niah", "hard", "multichoice"),
    "mv_niah_basic": ("mv_niah", "basic", "all"),
    "mv_niah_easy": ("mv_niah", "easy", "all"),
    "mv_niah_medium": ("mv_niah", "medium", "2steps"),
    "mv_niah_hard": ("mv_niah", "hard", "all"),
    "qa_basic": ("qa", "basic", "part"),
    "qa_easy": ("qa", "easy", "part"),
    "qa_medium": ("qa", "medium", "part"),
    "qa_hard": ("qa", "hard", "part"),
}

# 120 adjectives x 120 nouns = 14,400 distinct adj-noun keys (matches wonderwords
# style without adding an external dependency; comfortably exceeds 128k+ haystacks).
_ADJECTIVES: tuple[str, ...] = (
    "amber", "ancient", "arid", "ashen", "astral", "azure", "balmy", "basalt",
    "bitter", "bleak", "bold", "brazen", "breezy", "bright", "brisk", "bronze",
    "calm", "candid", "carved", "cedar", "chalky", "chilly", "cinder", "civic",
    "clean", "clear", "clever", "coastal", "cobalt", "cold", "copper", "coral",
    "crisp", "crimson", "dapper", "dark", "deft", "dense", "distant", "drowsy",
    "dry", "dusk", "dusty", "eager", "early", "earthy", "eastern", "ebony",
    "elder", "emerald", "empty", "even", "faint", "fair", "feral", "fertile",
    "fiery", "firm", "fleet", "flint", "floral", "foggy", "fond", "frosty",
    "garnet", "gentle", "gilded", "glacial", "glassy", "gleaming", "golden", "grand",
    "granite", "grassy", "gravel", "gray", "green", "harbor", "hardy", "hazy",
    "heavy", "hemlock", "hidden", "hollow", "humble", "icy", "idle", "indigo",
    "inland", "iron", "ivory", "jagged", "jasper", "jolly", "juniper", "keen",
    "kelp", "kind", "larch", "lavish", "leafy", "lean", "level", "lichen",
    "light", "lilac", "limber", "lively", "lofty", "lonely", "loyal", "lucid",
    "lunar", "lush", "marble", "marshy", "mellow", "misty", "modest", "mossy",
)
_NOUNS: tuple[str, ...] = (
    "acorn", "alder", "alloy", "anchor", "anvil", "arbor", "arch", "arrow",
    "aspen", "atoll", "badge", "barge", "barley", "barrel", "basin", "beacon",
    "beaver", "beech", "belfry", "berth", "birch", "bluff", "boulder", "branch",
    "breeze", "bridge", "brook", "cabin", "cairn", "canal", "canopy", "canyon",
    "cape", "caravan", "cavern", "chalet", "channel", "chapel", "chasm", "chimney",
    "citadel", "cliff", "clover", "cobalt", "compass", "condor", "copse", "corral",
    "cottage", "cougar", "cove", "crag", "crane", "creek", "crest", "crocus",
    "crown", "cypress", "dagger", "delta", "depot", "desert", "dolphin", "dome",
    "drift", "dune", "eagle", "eddy", "elm", "ember", "esker", "estuary",
    "falcon", "fen", "fern", "ferry", "field", "finch", "fjord", "flagon",
    "flint", "forest", "forge", "fort", "fountain", "fox", "gale", "garden",
    "garnet", "gate", "geyser", "glacier", "glade", "glen", "gorge", "granary",
    "grange", "grotto", "grove", "gull", "hamlet", "harbor", "hawk", "hazel",
    "headland", "hearth", "heath", "hedge", "heron", "hill", "hollow", "horizon",
    "inlet", "island", "jetty", "kestrel", "knoll", "lagoon", "larch", "laurel",
)
_WORD_KEYS: tuple[str, ...] = tuple(f"{a}-{n}" for a in _ADJECTIVES for n in _NOUNS)

_TEMPLATE_NIAH_SINGLE = (
    "A special magic {type_needle_v} is hidden within the following text. "
    "Make sure to memorize it. I will quiz you about the {type_needle_v} afterwards.\n"
    "{context}\n"
    "What is the special magic {type_needle_v} for {query} mentioned in the provided text? "
    "The special magic {type_needle_v} for {query} mentioned in the provided text is"
)
_TEMPLATE_NIAH_MULTIPLE = (
    "Some special magic {type_needle_v} are hidden within the following text. "
    "Make sure to memorize them. I will quiz you about the {type_needle_v} afterwards.\n"
    "{context}\n"
    "What are all the special magic {type_needle_v} for {query} mentioned in the provided text? "
    "The special magic {type_needle_v} for {query} mentioned in the provided text are"
)
_NEEDLE_FMT = "One of the special magic {type_needle_v} for {key} is: {value}."

_MMLU_CACHE: tuple[list[dict], list[dict]] | None = None
_HOTPOT_CACHE: tuple[list[dict], list[dict]] | None = None


def _ordinal(n: int) -> str:
    """Return English ordinal string (1 -> '1st', 2 -> '2nd', 3 -> '3rd', 4 -> '4th')."""
    if 11 <= (n % 100) <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def _unique_random_numbers(rng: random.Random, count: int, digits: int = 7) -> list[str]:
    lo = 10 ** (digits - 1)
    hi = 10**digits - 1
    seen: set[str] = set()
    out: list[str] = []
    while len(out) < count:
        v = str(rng.randint(lo, hi))
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _load_mmlu() -> tuple[list[dict], list[dict]]:
    """Load `cais/mmlu` (`auxiliary_train` haystack, `test` needles) with in-memory cache."""
    global _MMLU_CACHE
    if _MMLU_CACHE is not None:
        return _MMLU_CACHE
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all")
    options = ("A", "B", "C", "D")

    def _fmt(rows) -> list[dict]:
        out: list[dict] = []
        for d in rows:
            choices = d["choices"]
            q_raw = f"{d['question']}\nA. {choices[0]}\nB. {choices[1]}\nC. {choices[2]}\nD. {choices[3]}"
            ans = options[d["answer"]]
            out.append({
                "Question": re.sub(r"\s+", " ", q_raw).strip(),
                "Solution": f" \\boxed{{{ans}}}",
                "Answer": ans,
            })
        return out

    haystack = _fmt(ds["auxiliary_train"])
    needle = _fmt(ds["test"])
    _MMLU_CACHE = (haystack, needle)
    return _MMLU_CACHE


def _load_hotpotqa() -> tuple[list[dict], list[dict]]:
    """Load `hotpotqa/hotpot_qa` (`distractor`) with deterministic haystack ordering."""
    global _HOTPOT_CACHE
    if _HOTPOT_CACHE is not None:
        return _HOTPOT_CACHE
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
    seen_texts: set[str] = set()
    haystack_texts: list[str] = []
    for d in ds["train"]:
        for title, sents in zip(d["context"]["title"], d["context"]["sentences"]):
            txt = f"{title}\n{''.join(sents)}"
            if txt not in seen_texts:
                seen_texts.add(txt)
                haystack_texts.append(txt)
    haystack = [{"text": t} for t in haystack_texts]

    needle: list[dict] = []
    for d in ds["validation"]:
        ans = d.get("answer") or ""
        if not ans:
            continue
        supp_titles = set(d["supporting_facts"]["title"])
        ctx: list[dict] = []
        dist: list[dict] = []
        for title, sents in zip(d["context"]["title"], d["context"]["sentences"]):
            entry = {"text": f"{title}\n{''.join(sents)}"}
            if title in supp_titles:
                ctx.append(entry)
            else:
                dist.append(entry)
        if ctx:
            needle.append({
                "question": d["question"],
                "answer": [ans],
                "context": ctx,
                "distractor": dist,
            })
    _HOTPOT_CACHE = (haystack, needle)
    return _HOTPOT_CACHE


def _binary_search_size(
    builder,
    tokenizer,
    max_seq_length: int,
    *,
    min_items: int = 4,
    probe_items: int = 8,
) -> int:
    """Find the largest item count whose rendered prompt fits inside `max_seq_length`."""
    probe_text, _ = builder(probe_items)
    probe_toks = max(1, _count_tokens(tokenizer, probe_text))
    toks_per_item = max(1.0, probe_toks / max(1, probe_items))
    est = max(min_items, int(max_seq_length / toks_per_item))
    lo = min_items
    hi = max(min_items * 2, int(est * 1.8))

    # Expand upper bound once if `hi` still fits cleanly.
    hi_text, _ = builder(hi)
    while _count_tokens(tokenizer, hi_text) <= max_seq_length and hi < 65536:
        lo = hi
        hi *= 2
        hi_text, _ = builder(hi)

    best = min_items
    # Stop once interval is within ~2% so we only do ~5-7 tokenize calls per task.
    while lo <= hi:
        mid = (lo + hi) // 2
        txt, _ = builder(mid)
        toks = _count_tokens(tokenizer, txt)
        if toks <= max_seq_length:
            best = mid
            if (hi - lo) <= max(2, mid // 50):
                break
            lo = mid + 1
        else:
            hi = mid - 1
    return max(min_items, best)


def _fit_sample(builder, tokenizer, max_seq_length: int, base_n: int, min_items: int = 4) -> tuple[str, Any, int]:
    """Generate one sample and trim item count if stochastic item lengths exceed `max_seq_length`."""
    used = max(min_items, base_n)
    step = max(1, used // 25)
    while True:
        prompt, payload = builder(used)
        toks = _count_tokens(tokenizer, prompt)
        if toks <= max_seq_length or used <= min_items:
            return prompt, payload, toks
        used = max(min_items, used - step)
        step = max(1, step // 2 if (toks - max_seq_length) < 256 else step)


def _build_niah_sample(rng: random.Random, num_haystack: int, *, num_needle_v: int, num_digits_v: int = 10) -> tuple[str, list[str]]:
    """Build one `mk_niah_basic` (v=1) or `mv_niah_basic` (v=4) sample matching NVIDIA `prepare_niah.py`."""
    target_key = rng.choice(_WORD_KEYS)
    target_vals = _unique_random_numbers(rng, num_needle_v, digits=num_digits_v)
    needles = [_NEEDLE_FMT.format(type_needle_v="numbers", key=target_key, value=v) for v in target_vals]
    rng.shuffle(needles)

    # Guarantee distractor keys never collide with target_key.
    distractor_pool = [k for k in _WORD_KEYS if k != target_key]
    if num_needle_v == 1:
        if num_haystack <= len(distractor_pool):
            d_keys = rng.sample(distractor_pool, num_haystack)
        else:
            d_keys = [rng.choice(distractor_pool) for _ in range(num_haystack)]
        d_vals = [str(rng.randint(10 ** (num_digits_v - 1), 10**num_digits_v - 1)) for _ in range(num_haystack)]
        sentences = [
            _NEEDLE_FMT.format(type_needle_v="numbers", key=k, value=v)
            for k, v in zip(d_keys, d_vals)
        ]
    else:
        n_groups = math.ceil(num_haystack / num_needle_v)
        if n_groups <= len(distractor_pool):
            group_keys = rng.sample(distractor_pool, n_groups)
        else:
            group_keys = [rng.choice(distractor_pool) for _ in range(n_groups)]
        h_keys = (group_keys * num_needle_v)[:num_haystack]
        h_vals = [str(rng.randint(10 ** (num_digits_v - 1), 10**num_digits_v - 1)) for _ in range(num_haystack)]
        sentences = [
            _NEEDLE_FMT.format(type_needle_v="numbers", key=h_keys[i], value=h_vals[i])
            for i in range(num_haystack)
        ]
        rng.shuffle(sentences)

    insert_idxs = sorted(rng.sample(range(len(sentences) + 1), len(needles)), reverse=True)
    for idx, elem in zip(insert_idxs, needles):
        sentences.insert(idx, elem)
    context = "\n".join(sentences)

    if num_needle_v == 1:
        prompt = _TEMPLATE_NIAH_SINGLE.format(type_needle_v="number", context=context, query=target_key)
    else:
        prompt = _TEMPLATE_NIAH_MULTIPLE.format(type_needle_v="numbers", context=context, query=target_key)
    return prompt, target_vals


def _build_mmlu_sample(
    rng: random.Random,
    haystack: list[dict],
    needle_item: dict,
    num_qs: int,
    *,
    task_type: str,
    algo_type: str,
    fewshot: int,
    num_order: int,
) -> tuple[str, list[str]]:
    """Build one MMLU-backed RULER v2 sample (`mk_niah_{easy,medium,hard}`, `mv_niah_{easy,medium,hard}`)."""
    if num_qs > len(haystack):
        repeats = (num_qs + len(haystack) - 1) // len(haystack)
        pool = [item for item in haystack for _ in range(repeats)]
    else:
        pool = haystack
    curr_context = [dict(item) for item in rng.sample(pool, num_qs)]

    true_context = dict(needle_item)
    if num_order > 0:
        # Ensure target ID appears exactly `num_order` times (1 needle + num_order-1 distractors).
        n_groups = math.ceil((num_qs + 1) / num_order) + 1
        ids = _unique_random_numbers(rng, n_groups, digits=7)
        target_id = ids[0]
        other_ids = ids[1:]
        same_count = min(num_order - 1, len(curr_context))
        rest_count = len(curr_context) - same_count
        rest_ids = (other_ids * num_order)[:rest_count]
        assigned = [target_id] * same_count + rest_ids
        rng.shuffle(assigned)
        for q, rid in zip(curr_context, assigned):
            q["random_index"] = rid
        true_context["random_index"] = target_id
    else:
        ids = _unique_random_numbers(rng, num_qs + 1, digits=7)
        for q, rid in zip(curr_context, ids[:num_qs]):
            q["random_index"] = rid
        true_context["random_index"] = ids[-1]

    rng.shuffle(curr_context)
    examples = rng.sample(curr_context, min(fewshot, len(curr_context))) if fewshot > 0 else []
    insert_pos = rng.randint(0, len(curr_context))
    curr_context.insert(insert_pos, true_context)

    counts: dict[str, int] = {}
    for q in curr_context:
        rid = q["random_index"]
        counts[rid] = counts.get(rid, 0) + 1
        q["order"] = f"{_ordinal(counts[rid])} (1 indexed) " if num_order > 0 else ""

    needles = "\n\n".join(f"Question {q['random_index']}: {q['Question']}" for q in curr_context)

    if task_type == "retrieve":
        context_prompt = (
            "Below are some questions. I will ask you to copy one of them. "
            f"Please copy and paste the question you find.\n\n{needles}"
        )
        if algo_type == "2steps":
            problem_tpl = (
                "Please first copy all the Question {i} from the context "
                "and then copy the {order}Question {i} at the end."
            )
        else:
            problem_tpl = "Please copy the {order}Question {i} from the context."
        problem = problem_tpl.format(i=true_context["random_index"], order=true_context["order"])
        example_str = ""
        expected = [true_context["Question"]]
    elif task_type == "niah":
        context_prompt = (
            "Below are some questions. I will ask you to copy some of them. "
            f"Please copy and paste the questions you find.\n\n{needles}"
        )
        problem = f"Please find and copy all the Question {true_context['random_index']} from the context."
        example_str = ""
        expected = [c["Question"] for c in curr_context if c["random_index"] == true_context["random_index"]]
    elif task_type == "solve":
        context_prompt = (
            "Below are some questions. I will ask you to solve one of them. "
            "Please solve the question you find and make sure to put the answer "
            f"(and only answer) inside \\boxed{{}}.\n\n{needles}"
        )
        if algo_type == "2steps":
            problem_tpl = "Please copy the Question {i} from the context and then solve it with an answer from A, B, C, D."
            ex_lines = [
                f"{problem_tpl.format(i=q['random_index'])}\nQuestion {q['random_index']}: {q['Question']}\nSolution:{q['Solution']}"
                for q in examples
            ]
        else:
            problem_tpl = "Please solve the Question {i} from the context with an answer from A, B, C, D."
            ex_lines = [
                f"{problem_tpl.format(i=q['random_index'])}\nSolution:{q['Solution']}"
                for q in examples
            ]
        problem = problem_tpl.format(i=true_context["random_index"])
        if ex_lines:
            example_str = (
                "Here are some examples to help you understand the task:\n\n"
                + "\n\n".join(ex_lines)
                + "\n\nHere is the actual task you need to solve:\n\n"
            )
        else:
            example_str = ""
        expected = [true_context["Answer"]]
    else:
        raise ValueError(f"Unknown MMLU task_type: {task_type}")

    prompt = f"{context_prompt}\n\n{example_str}{problem}"
    return prompt, expected


def _build_qa_sample(
    rng: random.Random,
    haystack: list[dict],
    needle_item: dict,
    num_docs: int,
    *,
    task_type: str,
    query_type: str,
    algo_type: str,
    text_to_idx: dict[str, int] | None = None,
) -> tuple[str, list[str]]:
    """Build one HotpotQA-backed RULER v2 sample (`qa_{basic,easy,medium,hard}`)."""
    excluded = {c["text"] for c in (needle_item["context"] + needle_item["distractor"])}
    sampled_docs: list[dict] | None = None
    if text_to_idx is not None:
        excl_idx = sorted(text_to_idx[t] for t in excluded if t in text_to_idx)
        avail_len = len(haystack) - len(excl_idx)
        if avail_len <= 0:
            excl_idx, avail_len = [], len(haystack)
        if num_docs <= avail_len:
            sampled_docs = []
            for p in rng.sample(range(avail_len), num_docs):
                for ex_i in excl_idx:
                    if p >= ex_i:
                        p += 1
                    else:
                        break
                sampled_docs.append(haystack[p])
    if sampled_docs is None:
        avail = [d for d in haystack if d["text"] not in excluded] or haystack
        if num_docs > len(avail):
            repeats = (num_docs + len(avail) - 1) // len(avail)
            pool = [d for d in avail for _ in range(repeats)]
        else:
            pool = avail
        sampled_docs = rng.sample(pool, num_docs)

    supp_docs = [dict(c) for c in needle_item["context"]]
    dist_docs = [dict(c) for c in needle_item["distractor"]] if num_docs > 0 else []
    total_docs = len(sampled_docs) + len(supp_docs) + len(dist_docs)
    ids = _unique_random_numbers(rng, total_docs, digits=7)

    pos = 0
    for c in supp_docs:
        c["random_index"] = ids[pos]
        pos += 1
    for c in dist_docs:
        c["random_index"] = ids[pos]
        pos += 1
    ctx_docs: list[dict] = []
    for d in sampled_docs:
        ctx_docs.append({"text": d["text"], "random_index": ids[pos]})
        pos += 1

    all_docs = ctx_docs + supp_docs + dist_docs
    rng.shuffle(all_docs)
    needles = "\n\n".join(f"Document {c['random_index']}:\n{c['text']}" for c in all_docs)

    if task_type == "retrieve":
        if query_type == "doc":
            context_prompt = (
                "Below are some documents. I will give you a text at the end. "
                "Please find the document index of the text. "
                f"Only give me the index without any document contents.\n\n{needles}"
            )
            problem = f"Text: {supp_docs[0]['text']}\nMost relevant document index:"
            expected = [supp_docs[0]["random_index"]]
        else:  # query_type == "question"
            context_prompt = (
                "Below are some documents. I will give you a question at the end. "
                "Please find the index of the most relevant document that can help answer the question. "
                f"Only give me the index without any document contents.\n\n{needles}"
            )
            problem = (
                f"Question: {needle_item['question']}\n"
                "Index of the most relevant document that can help answer the question:"
            )
            expected = [c["random_index"] for c in supp_docs]
    elif task_type == "solve":
        context_prompt = (
            "Below are some documents. I will ask you to answer a question based on the documents. "
            f"Please answer the question.\n\n{needles}"
        )
        if algo_type == "2steps":
            problem = (
                "Please first find and copy paste the documents relevant to the following question "
                f"and then answer it based on the documents you find.\n\nQuestion: {needle_item['question']}"
            )
        else:
            problem = (
                "Please answer the following question based on the documents.\n\n"
                f"Question: {needle_item['question']}"
            )
        expected = list(needle_item["answer"])
    else:
        raise ValueError(f"Unknown QA task_type: {task_type}")

    prompt = f"{context_prompt}\n\n{problem}"
    return prompt, expected


def build_tasks(
    tokenizer,
    *,
    lengths: tuple[int, ...] = DEFAULT_LENGTHS,
    samples_per_task: int = DEFAULT_SAMPLES_PER_TASK,
    tasks: tuple[str, ...] = RULER2_TASKS,
    seed: int = 0,
    mmlu_data: tuple[list[dict], list[dict]] | None = None,
    hotpot_data: tuple[list[dict], list[dict]] | None = None,
) -> list[dict]:
    """Build deterministic NVIDIA RULER v2 tasks across context lengths and all 12 tiers."""
    unknown = [t for t in tasks if t not in TASK_META]
    if unknown:
        raise ValueError(f"Unknown RULER v2 task(s): {unknown}. Valid: {RULER2_TASKS}")

    need_mmlu = any(t in tasks for t in (
        "mk_niah_easy", "mk_niah_medium", "mk_niah_hard",
        "mv_niah_easy", "mv_niah_medium", "mv_niah_hard",
    ))
    need_hotpot = any(t.startswith("qa_") for t in tasks)

    mmlu_haystack, mmlu_needle = (mmlu_data if mmlu_data is not None else (_load_mmlu() if need_mmlu else ([], [])))
    qa_haystack, qa_needle = (hotpot_data if hotpot_data is not None else (_load_hotpotqa() if need_hotpot else ([], [])))
    qa_text_to_idx = {d["text"]: i for i, d in enumerate(qa_haystack)} if qa_haystack else None
    if qa_text_to_idx is not None and len(qa_text_to_idx) != len(qa_haystack):
        qa_text_to_idx = None

    def _build_cell(cell: tuple[int, int, str]) -> list[dict]:
        length, task_idx, task_name = cell
        family, tier, match_type = TASK_META[task_name]
        rng = random.Random(seed + 424242 + length * 31 + task_idx * 997)
        cell_out: list[dict] = []

        if task_name in ("mk_niah_basic", "mv_niah_basic"):
            nv = 1 if task_name == "mk_niah_basic" else 4
            min_n = max(5, nv)

            def _niah_probe(n: int, _nv: int = nv) -> tuple[str, list[str]]:
                return _build_niah_sample(random.Random(seed + 17), n, num_needle_v=_nv)

            opt_n = _binary_search_size(_niah_probe, tokenizer, length, min_items=min_n, probe_items=max(min_n, 16))
            for s_idx in range(samples_per_task):
                prompt, expected, toks = _fit_sample(
                    lambda n, _r=rng, _nv=nv: _build_niah_sample(_r, n, num_needle_v=_nv),
                    tokenizer, length, opt_n, min_items=min_n,
                )
                cell_out.append({
                    "id": f"ruler2-{length}-{task_name}-{s_idx}",
                    "length": length,
                    "prompt_tokens": toks,
                    "task": task_name,
                    "family": family,
                    "tier": tier,
                    "match_type": match_type,
                    "prompt": prompt,
                    "expected": expected,
                })

        elif family in ("mk_niah", "mv_niah"):
            cfg = {
                "mk_niah_easy": ("retrieve", "single", 0, 0),
                "mk_niah_medium": ("solve", "2steps", 5, 0),
                "mk_niah_hard": ("solve", "single", 5, 0),
                "mv_niah_easy": ("niah", "single", 0, 4),
                "mv_niah_medium": ("retrieve", "2steps", 0, 4),
                "mv_niah_hard": ("retrieve", "single", 0, 4),
            }[task_name]
            t_type, a_type, fewshot, n_order = cfg
            min_n = max(6, fewshot + 1, n_order)
            needle_idxs = rng.sample(range(len(mmlu_needle)), min(samples_per_task, len(mmlu_needle)))
            while len(needle_idxs) < samples_per_task:
                needle_idxs.append(rng.randrange(len(mmlu_needle)))

            def _mmlu_probe(n: int) -> tuple[str, list[str]]:
                return _build_mmlu_sample(
                    random.Random(seed + 19), mmlu_haystack, mmlu_needle[needle_idxs[0]], n,
                    task_type=t_type, algo_type=a_type, fewshot=fewshot, num_order=n_order,
                )

            opt_n = _binary_search_size(_mmlu_probe, tokenizer, length, min_items=min_n, probe_items=max(min_n, 10))
            for s_idx, n_i in enumerate(needle_idxs):
                n_item = mmlu_needle[n_i]
                prompt, expected, toks = _fit_sample(
                    lambda n, _r=rng, _ni=n_item: _build_mmlu_sample(
                        _r, mmlu_haystack, _ni, n,
                        task_type=t_type, algo_type=a_type, fewshot=fewshot, num_order=n_order,
                    ),
                    tokenizer, length, opt_n, min_items=min_n,
                )
                cell_out.append({
                    "id": f"ruler2-{length}-{task_name}-{s_idx}",
                    "length": length,
                    "prompt_tokens": toks,
                    "task": task_name,
                    "family": family,
                    "tier": tier,
                    "match_type": match_type,
                    "prompt": prompt,
                    "expected": expected,
                })

        else:  # qa_{basic,easy,medium,hard}
            q_cfg = {
                "qa_basic": ("retrieve", "doc", "single"),
                "qa_easy": ("retrieve", "question", "single"),
                "qa_medium": ("solve", "question", "2steps"),
                "qa_hard": ("solve", "question", "single"),
            }[task_name]
            t_type, q_type, a_type = q_cfg
            min_n = 2
            needle_idxs = rng.sample(range(len(qa_needle)), min(samples_per_task, len(qa_needle)))
            while len(needle_idxs) < samples_per_task:
                needle_idxs.append(rng.randrange(len(qa_needle)))

            def _qa_probe(n: int) -> tuple[str, list[str]]:
                return _build_qa_sample(
                    random.Random(seed + 23), qa_haystack, qa_needle[needle_idxs[0]], n,
                    task_type=t_type, query_type=q_type, algo_type=a_type, text_to_idx=qa_text_to_idx,
                )

            opt_n = _binary_search_size(_qa_probe, tokenizer, length, min_items=min_n, probe_items=5)
            for s_idx, n_i in enumerate(needle_idxs):
                n_item = qa_needle[n_i]
                prompt, expected, toks = _fit_sample(
                    lambda n, _r=rng, _ni=n_item: _build_qa_sample(
                        _r, qa_haystack, _ni, n,
                        task_type=t_type, query_type=q_type, algo_type=a_type, text_to_idx=qa_text_to_idx,
                    ),
                    tokenizer, length, opt_n, min_items=min_n,
                )
                cell_out.append({
                    "id": f"ruler2-{length}-{task_name}-{s_idx}",
                    "length": length,
                    "prompt_tokens": toks,
                    "task": task_name,
                    "family": family,
                    "tier": tier,
                    "match_type": match_type,
                    "prompt": prompt,
                    "expected": expected,
                })
        return cell_out

    cells = [(length, task_idx, task_name) for length in lengths for task_idx, task_name in enumerate(tasks)]
    if len(cells) > 1:
        from concurrent.futures import ThreadPoolExecutor
        import os

        with ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 2, len(cells))) as pool:
            cell_results = list(pool.map(_build_cell, cells))
    else:
        cell_results = [_build_cell(c) for c in cells]
    return [item for rows in cell_results for item in rows]


def _word_error_rate(hyp: str, ref: str) -> float:
    """Word-level Levenshtein distance divided by reference word count (exact match to NeMo-Skills)."""
    h = hyp.split()
    r = ref.split()
    if not r:
        return float("inf")
    # Early-out: edit distance >= |len(h) - len(r)|; if >= len(r), WER >= 1.0 (1 - WER <= 0).
    if abs(len(h) - len(r)) >= len(r):
        return abs(len(h) - len(r)) / len(r)
    prev = list(range(len(r) + 1))
    for w_h in h:
        curr = [prev[0] + 1]
        for j, w_r in enumerate(r, 1):
            cost = 0 if w_h == w_r else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1] / len(r)


def _match_single_ref(pred_low: str, ref_low: str) -> float:
    """NVIDIA RULER v2 string matcher: verbatim substring or `1 - WER`, clamped to [0, 1]."""
    if ref_low in pred_low:
        return 1.0
    return max(0.0, 1.0 - _word_error_rate(pred_low, ref_low))


def _extract_last_boxed(text: str) -> str | None:
    """Extract the contents of the last balanced `\\boxed{...}` span."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def _normalize_mcq_text(s: str) -> str:
    return (
        s.replace("أ", " A").replace("ب", " B").replace("ج", " C").replace("د", " D")
        .replace("অ", " A").replace("ব", " B").replace("ড", " C").replace("ঢ", " D")
        .replace("Ａ", " A").replace("Ｂ", " B").replace("Ｃ", " C").replace("Ｄ", " D")
        .strip()
    )


def extract_mcq_letter(text: str) -> str | None:
    """Extract an A-D multiple-choice answer matching NVIDIA `nemo_skills/evaluation/evaluator/mcq.py`."""
    candidates: list[str] = []
    boxed = _extract_last_boxed(text)
    if boxed:
        # Unwrap common LaTeX wrappers like \text{A}, \mathrm{B}, \mathbf{C}
        unwrapped = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\{([^}]*)\}", r"\1", boxed).strip()
        candidates.append(unwrapped)
    m_final = re.findall(r"(?i)The final answer is\s*([^\n]+)", text)
    if m_final:
        candidates.append(m_final[-1].strip())

    for cand in candidates:
        norm = _normalize_mcq_text(cand)
        if len(norm) == 1 and norm.upper() in ("A", "B", "C", "D"):
            return norm.upper()
        found = re.findall(r"\b([A-D])\b", norm.upper())
        if found:
            return found[-1]

    m_ans = re.findall(r"(?i)[\*\_]{0,2}Answer[\*\_]{0,2}\s*:[\s\*\_]{0,2}\s*([A-D])(?![a-zA-Z0-9])", text)
    if m_ans:
        return m_ans[-1].upper()

    bare = _normalize_mcq_text(text).strip().strip("().*` ")
    if len(bare) == 1 and bare.upper() in ("A", "B", "C", "D"):
        return bare.upper()
    return None


def score_task(task: dict, reply: dict) -> dict:
    """Score one RULER v2 task using NVIDIA's official `all`, `2steps`, `part`, or `multichoice` matcher."""
    raw_resp = str(reply.get("response") or "")
    raw_think = reply.get("reasoning") if "reasoning" in reply else reply.get("thinking")
    if raw_think is not None:
        think_text = str(raw_think)
        ans_text = raw_resp
        has_ans = bool(reply.get("answered", True)) and bool(ans_text.strip())
    else:
        think_text, ans_text, has_ans = thinking.split(raw_resp, frozenset())

    ans_clean = (ans_text or "").strip()
    finish = reply.get("finish") or reply.get("finish_reason")
    is_loop = bool(reply.get("doom_loop") or reply.get("degenerate") or finish == "loop")
    no_ans = (not has_ans) or (not ans_clean)

    expected = task["expected"]
    match_type = task.get("match_type") or TASK_META.get(task["task"], ("", "", "all"))[2]
    predicted_letter: str | None = None

    if no_ans:
        score = 0.0
    elif match_type == "multichoice":
        predicted_letter = extract_mcq_letter(ans_clean)
        score = 1.0 if (predicted_letter is not None and predicted_letter == expected[0].upper()) else 0.0
    elif match_type == "2steps":
        tail = ans_clean.split("\n\n")[-1].lower()
        score = sum(_match_single_ref(tail, r.lower()) for r in expected) / max(1, len(expected))
    elif match_type == "part":
        stripped = re.sub(r"Document \d+:(?:.*\n)+?\n", "", ans_clean).lower()
        score = max((_match_single_ref(stripped, r.lower()) for r in expected), default=0.0)
    else:  # "all"
        pred_low = ans_clean.lower()
        score = sum(_match_single_ref(pred_low, r.lower()) for r in expected) / max(1, len(expected))

    exact = score >= 0.9999
    family = task.get("family") or TASK_META.get(task["task"], (task["task"], "", match_type))[0]
    tier = task.get("tier") or TASK_META.get(task["task"], ("", "", match_type))[1]
    row = {
        "id": task["id"],
        "length": task["length"],
        "prompt_tokens": task.get("prompt_tokens"),
        "task": task["task"],
        "family": family,
        "tier": tier,
        "match_type": match_type,
        "expected": expected,
        "score": round(score, 4),
        "exact": exact,
        "no_answer": no_ans,
        "loop_detected": is_loop,
        "finish": finish,
        "thinking_chars": len(think_text or ""),
        "answer": ans_clean[:500],
    }
    if predicted_letter is not None:
        row["predicted_letter"] = predicted_letter
    return row


def summarize_results(tasks: list[dict], replies: list[dict], *, effort: str = "low", seed: int = 0) -> dict:
    """Aggregate RULER v2 scores overall, by context length, by task, by family, and by tier."""
    scored = [score_task(t, r) for t, r in zip(tasks, replies)]

    def _mean_by(rows: list[dict], key: str, order: tuple[str, ...] | None = None) -> dict[str, float]:
        present = {r[key] for r in rows if r.get(key)}
        keys = [k for k in order if k in present] if order else sorted(present)
        keys.extend(sorted(present - set(keys)))
        out: dict[str, float] = {}
        for k in keys:
            sub = [r for r in rows if r.get(key) == k]
            out[k] = round(sum(r["score"] for r in sub) / max(1, len(sub)), 4)
        return out

    by_length: dict[str, dict] = {}
    for length in sorted({r["length"] for r in scored}):
        sub = [r for r in scored if r["length"] == length]
        by_task_in_len = _mean_by(sub, "task", RULER2_TASKS)
        # Equal-weighted average over tasks (matches NVIDIA `ruler2_score.py`).
        len_score = sum(by_task_in_len.values()) / max(1, len(by_task_in_len))
        by_length[str(length)] = {
            "score": round(len_score, 4),
            "exact_rate": round(sum(int(r["exact"]) for r in sub) / max(1, len(sub)), 4),
            "n": len(sub),
            "no_answer": sum(int(r["no_answer"]) for r in sub),
            "doom_loops": sum(int(r["loop_detected"]) for r in sub),
            "by_task": by_task_in_len,
            "by_family": _mean_by(sub, "family", ("mk_niah", "mv_niah", "qa")),
            "by_tier": _mean_by(sub, "tier", ("basic", "easy", "medium", "hard")),
        }

    by_task = _mean_by(scored, "task", RULER2_TASKS)
    by_family = _mean_by(scored, "family", ("mk_niah", "mv_niah", "qa"))
    by_tier = _mean_by(scored, "tier", ("basic", "easy", "medium", "hard"))
    overall = sum(by_task.values()) / max(1, len(by_task))

    return {
        "benchmark": "ruler_v2",
        "score": round(overall, 4),
        "exact_rate": round(sum(int(r["exact"]) for r in scored) / max(1, len(scored)), 4),
        "n": len(scored),
        "no_answer": sum(int(r["no_answer"]) for r in scored),
        "doom_loops": sum(int(r["loop_detected"]) for r in scored),
        "median_think_chars": int(median([r["thinking_chars"] for r in scored])) if scored else 0,
        "effort": effort,
        "seed": seed,
        "by_length": by_length,
        "by_task": by_task,
        "by_family": by_family,
        "by_tier": by_tier,
        "rows": scored,
    }


def run_ruler(
    model: str,
    out_dir: Path,
    backend: str = "openai",
    *,
    tokenizer: str,
    base_url: str | None = None,
    template_args: dict | None = None,
    sampling: dict | None = None,
    lengths: tuple[int, ...] = DEFAULT_LENGTHS,
    samples_per_task: int = DEFAULT_SAMPLES_PER_TASK,
    tasks: tuple[str, ...] = RULER2_TASKS,
    effort: str = "low",
    seed: int = 0,
    gpus: int = 1,
    speculative_config: dict | None = None,
    prebuilt_tasks: list[dict] | None = None,
) -> dict:
    """Run NVIDIA RULER v2 (32k–128k) bucket-by-bucket with safe KV concurrency."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if prebuilt_tasks is not None:
        task_rows = prebuilt_tasks
    else:
        tok = generate.load_tokenizer(tokenizer)
        task_rows = build_tasks(
            tok,
            lengths=lengths,
            samples_per_task=samples_per_task,
            tasks=tasks,
            seed=seed,
        )

    partials_to_clean: list[Path] = []
    if backend in ("openai", "llamacpp"):
        all_replies: list[dict] = []
        for length in lengths:
            bucket = [t for t in task_rows if t["length"] == length]
            if not bucket:
                continue
            workers = 4 if length <= 36000 else (2 if length <= 70000 else 1)
            partial_p = out_dir / f".ruler2_{length}.partial.jsonl"
            partials_to_clean.append(partial_p)
            print(f"[ruler_v2] length={length} ({len(bucket)} tasks, workers={workers})", flush=True)
            reps = generate.generate_openai(
                model,
                [t["prompt"] for t in bucket],
                system=None,
                max_new_tokens=None,
                tokenizer_path=tokenizer,
                template_args=template_args,
                base_url=base_url or generate.openai_base_url(),
                workers=workers,
                sampling=sampling,
                partial=partial_p,
            )
            all_replies.extend(reps)
    else:
        # On vLLM, submit all length buckets in ONE call (longest-first so 124k tails
        # start immediately while 32k/65k tasks backfill) — eliminates 2 cold vLLM loads
        # standalone and 2 inter-bucket drain barriers inside an active `vllm_session`.
        order = sorted(range(len(task_rows)), key=lambda i: -task_rows[i]["length"])
        print(
            f"[ruler_v2] lengths={list(lengths)} ({len(task_rows)} tasks in one vLLM batch)",
            flush=True,
        )
        partial_vllm = out_dir / ".ruler2_vllm.partial.jsonl"
        partials_to_clean.append(partial_vllm)
        vllm_kw: dict[str, Any] = {}
        if getattr(generate.generate_vllm, "__module__", "").startswith("spellbreaker."):
            vllm_kw["partial"] = partial_vllm
        ordered_reps = generate.generate_vllm(
            model,
            [task_rows[i]["prompt"] for i in order],
            system=None,
            max_new_tokens=None,
            tokenizer_path=tokenizer,
            template_args=template_args,
            gpus=gpus,
            sampling=sampling,
            speculative_config=speculative_config,
            **vllm_kw,
        )
        all_replies = [{}] * len(task_rows)
        for orig_idx, rep in zip(order, ordered_reps):
            all_replies[orig_idx] = rep

    full = summarize_results(task_rows, all_replies, effort=effort, seed=seed)
    report.write_json(out_dir / "ruler_rows.json", full["rows"])
    summary = {k: v for k, v in full.items() if k != "rows"}
    report.write_json(out_dir / "ruler.json", summary)
    for pp in partials_to_clean:
        pp.unlink(missing_ok=True)
    return summary


def render_line(s: dict) -> str:
    parts = [
        f"{int(k)//1000}k `{v['score']:.1%}`"
        for k, v in sorted(s.get("by_length", {}).items(), key=lambda kv: int(kv[0]))
    ]
    tiers = s.get("by_tier") or {}
    tier_str = ""
    if tiers:
        t_parts = [f"{k} `{tiers[k]:.0%}`" for k in ("basic", "easy", "medium", "hard") if k in tiers]
        if t_parts:
            tier_str = "; " + " ".join(t_parts)
    return (
        f"`{s['score']:.1%}` ("
        + ", ".join(parts)
        + tier_str
        + f"; no-ans `{s.get('no_answer', 0)}`, loops `{s.get('doom_loops', 0)}`)"
    )
