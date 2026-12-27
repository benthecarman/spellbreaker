# SPDX-License-Identifier: MIT
"""IFEval: judge-free mechanical instruction-following benchmark (`google/IFEval`).

Evaluates 541 prompts spanning all 25 verifiable instruction types from Zhou et al.
(2023), reporting both strict and loose prompt-level and instruction-level accuracy
with zero LLM judge calls. Replaces the saturated `structured_format` slice of the
old custom `icl.py` probe.

Supports `vllm` (batched via `pregenerated_rows`), `llamacpp`, and `openai` backends
with uncapped outputs (`max_new_tokens=None`) and `LoopWatch`. Replies that run out
of context without answering or hit doom loops count as failures (`False`), never
dropped from the denominator.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import median
from typing import Any

from . import generate, report, thinking

DATASET_REPO = "google/IFEval"
DATASET_SPLIT = "train"

_CONSTRAINED_OPTIONS = (
    "My answer is yes.",
    "My answer is no.",
    "My answer is maybe.",
)

_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|Fig|No|Inc|Ltd|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.$",
    re.IGNORECASE,
)

# Stopword sets for pure-Python fallback language detection across IFEval's 22 languages.
_LATIN_LANG_WORDS: dict[str, frozenset[str]] = {
    "en": frozenset({"the", "and", "that", "with", "for", "this", "from", "have", "are", "was", "not", "you"}),
    "de": frozenset({"der", "die", "das", "und", "ist", "nicht", "mit", "ein", "eine", "auf", "für", "auch", "sich", "ich"}),
    "fi": frozenset({"ja", "on", "ei", "että", "oli", "kun", "se", "hän", "mutta", "myös", "ovat", "ole", "vain", "tämä"}),
    "it": frozenset({"che", "non", "per", "una", "sono", "con", "della", "anche", "come", "del", "nel", "gli", "dalla", "più"}),
    "pt": frozenset({"que", "não", "para", "uma", "com", "por", "mais", "como", "dos", "das", "foi", "são", "muito", "também"}),
    "sw": frozenset({"na", "ya", "wa", "kwa", "ni", "katika", "au", "lakini", "kama", "hii", "hiyo", "sana", "za", "kutoka"}),
    "vi": frozenset({"của", "và", "là", "có", "trong", "cho", "không", "được", "một", "với", "những", "các", "này", "người"}),
}

_DEVANAGARI_LANG_WORDS: dict[str, frozenset[str]] = {
    "hi": frozenset({"है", "हैं", "के", "की", "को", "में", "और", "से", "पर", "एक", "यह", "नहीं", "कि", "था"}),
    "mr": frozenset({"आहे", "आहेत", "आणि", "मध्ये", "या", "त्या", "साठी", "नाही", "होते", "करून", "येथे", "पण", "त्यांनी"}),
    "ne": frozenset({"छ", "छन्", "र", "को", "मा", "ले", "गर्न", "भने", "पनि", "थियो", "हो", "हुने", "लागि", "गरेको"}),
}

_CYRILLIC_LANG_WORDS: dict[str, frozenset[str]] = {
    "ru": frozenset({"и", "в", "не", "на", "что", "с", "как", "это", "по", "но", "из", "для", "от", "так", "быть"}),
    "bg": frozenset({"и", "на", "в", "да", "се", "за", "от", "че", "не", "с", "като", "е", "са", "ще", "но", "който"}),
}

_ARABIC_LANG_WORDS: dict[str, frozenset[str]] = {
    "ar": frozenset({"في", "من", "على", "إلى", "أن", "هذا", "هذه", "التي", "الذي", "عن", "مع", "كان", "لا", "ما"}),
    "fa": frozenset({"در", "به", "از", "که", "را", "این", "است", "با", "برای", "می", "آن", "های", "شود", "کرد"}),
    "ur": frozenset({"کے", "کی", "کو", "میں", "ہے", "ہیں", "اور", "سے", "کا", "پر", "نے", "اس", "یہ", "نہیں", "بھی"}),
}


def load_questions(
    *,
    limit: int | None = None,
    dataset_path: Path | str | None = None,
) -> list[dict]:
    """Load `google/IFEval` prompts (541 rows) from local JSONL or Hugging Face Hub."""
    rows: list[dict] = []
    if dataset_path is not None:
        p = Path(dataset_path)
        if not p.is_file():
            raise FileNotFoundError(f"IFEval dataset file not found: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rows.append(json.loads(line))
    else:
        from datasets import load_dataset

        ds = load_dataset(DATASET_REPO, split=DATASET_SPLIT)
        for r in ds:
            rows.append({
                "key": int(r["key"]),
                "prompt": str(r["prompt"]),
                "instruction_id_list": list(r["instruction_id_list"]),
                "kwargs": [
                    {k: v for k, v in (kw or {}).items() if v is not None}
                    for kw in r["kwargs"]
                ],
            })

    out: list[dict] = []
    for idx, r in enumerate(rows):
        if limit is not None and len(out) >= limit:
            break
        key = r.get("key", idx)
        kws = [
            {k: v for k, v in (kw or {}).items() if v is not None}
            for kw in r["instruction_id_list_kwargs" if "instruction_id_list_kwargs" in r else "kwargs"]
        ]
        out.append({
            "id": f"ifeval-{key}",
            "key": key,
            "prompt": str(r["prompt"]),
            "instruction_id_list": list(r["instruction_id_list"]),
            "kwargs": kws,
        })
    return out


# ── Text helpers matching official instruction_following_eval ────────────────

def _count_words(text: str) -> int:
    """Count word tokens using alnum/word boundaries (matches RegexpTokenizer(r'\\w+'))."""
    return len(re.findall(r"\w+", text, flags=re.UNICODE))


def _split_sentences(text: str) -> list[str]:
    """Split sentences via NLTK `sent_tokenize` if punkt is installed, else regex fallback."""
    stripped = text.strip()
    if not stripped:
        return []
    try:
        import nltk

        return [s for s in nltk.tokenize.sent_tokenize(stripped) if s.strip()]
    except Exception:
        pass
    # Abbreviation-aware regex fallback when NLTK punkt_tab is unavailable.
    parts: list[str] = []
    cur: list[str] = []
    for tok in re.split(r"(\s+)", stripped):
        if not tok:
            continue
        cur.append(tok)
        s_tok = tok.strip()
        if s_tok and re.search(r"[.!?][\"'\)\]]*$", s_tok):
            core = re.sub(r"[\"'\\)\]]+$", "", s_tok)
            if not _ABBREV_RE.search(core) and not re.fullmatch(r"\d+\.", core):
                seg = "".join(cur).strip()
                if seg:
                    parts.append(seg)
                cur = []
    rem = "".join(cur).strip()
    if rem:
        parts.append(rem)
    return parts


def _detect_language(text: str) -> str | None:
    """Detect ISO-639-1 language code using `langdetect` if installed, else script+stopword detector."""
    cleaned = text.strip()
    if not cleaned:
        return None
    try:
        import langdetect

        langdetect.DetectorFactory.seed = 0
        return langdetect.detect(cleaned.lower())
    except Exception:
        pass

    # Pure-Python fallback covering all 22 languages present in google/IFEval + English.
    script_counts: dict[str, int] = {}
    for ch in cleaned:
        cp = ord(ch)
        if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0xFB50 <= cp <= 0xFDFF or 0xFE70 <= cp <= 0xFEFF:
            script = "arabic"
        elif 0x0400 <= cp <= 0x04FF:
            script = "cyrillic"
        elif 0x0900 <= cp <= 0x097F:
            script = "devanagari"
        elif 0x0980 <= cp <= 0x09FF:
            script = "bn"
        elif 0x0A00 <= cp <= 0x0A7F:
            script = "pa"
        elif 0x0A80 <= cp <= 0x0AFF:
            script = "gu"
        elif 0x0B80 <= cp <= 0x0BFF:
            script = "ta"
        elif 0x0C00 <= cp <= 0x0C7F:
            script = "te"
        elif 0x0C80 <= cp <= 0x0CFF:
            script = "kn"
        elif 0x0E00 <= cp <= 0x0E7F:
            script = "th"
        elif 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F:
            script = "ko"
        elif ch.isalpha() and cp < 0x0250 or (0x1E00 <= cp <= 0x1EFF):
            script = "latin"
        else:
            continue
        script_counts[script] = script_counts.get(script, 0) + 1

    if not script_counts:
        return None
    dom = max(script_counts, key=script_counts.__getitem__)
    if dom in ("bn", "pa", "gu", "ta", "te", "kn", "th", "ko"):
        return dom

    words = [w.lower() for w in re.findall(r"[^\W\d_]+", cleaned, flags=re.UNICODE)]
    if dom == "arabic":
        # Urdu-distinctive chars: ٹ ڈ ڑ ں ے ہ; Persian-distinctive: پ چ ژ گ ی ک
        if any(c in cleaned for c in "ٹڈڑںےہ"):
            return "ur"
        scores = {lang: sum(1 for w in words if w in sw) for lang, sw in _ARABIC_LANG_WORDS.items()}
        if any(c in cleaned for c in "پچژگ"):
            scores["fa"] += 5
        best = max(scores, key=scores.__getitem__)
        return best if scores[best] > 0 else "ar"
    if dom == "cyrillic":
        scores = {lang: sum(1 for w in words if w in sw) for lang, sw in _CYRILLIC_LANG_WORDS.items()}
        if any(c in cleaned.lower() for c in "ыэё"):
            scores["ru"] += 5
        if "ъ" in cleaned.lower():
            scores["bg"] += 2
        best = max(scores, key=scores.__getitem__)
        return best if scores[best] > 0 else "ru"
    if dom == "devanagari":
        scores = {lang: sum(1 for w in words if w in sw) for lang, sw in _DEVANAGARI_LANG_WORDS.items()}
        if "ळ" in cleaned:
            scores["mr"] += 5
        best = max(scores, key=scores.__getitem__)
        return best if scores[best] > 0 else "hi"

    # Latin script
    scores = {lang: sum(1 for w in words if w in sw) for lang, sw in _LATIN_LANG_WORDS.items()}
    # Strong diacritic hints
    if any(c in cleaned for c in "ăâđêôơưĂÂĐÊÔƠƯạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ"):
        scores["vi"] += 8
    if any(c in cleaned for c in "ßäöüÄÖÜ"):
        scores["de"] += 3
    if any(c in cleaned for c in "ãõçÃÕÇ"):
        scores["pt"] += 3
    if "ä" in cleaned.lower() and "ö" in cleaned.lower() and "ß" not in cleaned:
        scores["fi"] += 2
    best = max(scores, key=scores.__getitem__)
    return best if scores[best] > 0 else "en"


def _check_relation(count: int, relation: str, threshold: int) -> bool:
    rel = (relation or "").strip().lower()
    if rel == "at least":
        return count >= threshold
    if rel == "less than":
        return count < threshold
    return False


# ── All 25 Official Google IFEval Instruction Verifiers ──────────────────────

def check_instruction(instruction_id: str, value: str, kwargs: dict[str, Any] | None = None) -> bool:
    """Evaluate a single IFEval instruction ID against a candidate response string."""
    kw = kwargs or {}
    text = value or ""

    if instruction_id == "punctuation:no_comma":
        return "," not in text

    if instruction_id == "detectable_format:number_highlighted_sections":
        num = int(kw.get("num_highlights") or 1)
        double_highlights = re.findall(r"\*\*[^\n\*]+\*\*", text)
        single_only = re.findall(r"(?<!\*)\*(?!\*)[^\n\*]+(?<!\*)\*(?!\*)", text)
        n_found = sum(1 for h in single_only if h.strip("*").strip()) + sum(
            1 for h in double_highlights if h.strip("*").strip()
        )
        return n_found >= num

    if instruction_id == "detectable_format:number_bullet_lists":
        num = int(kw.get("num_bullets") or 1)
        bullets = re.findall(r"^\s*\*[^\*].*$", text, flags=re.MULTILINE)
        bullets += re.findall(r"^\s*-.*$", text, flags=re.MULTILINE)
        return len(bullets) == num

    if instruction_id == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter") or "SECTION").strip()
        num = int(kw.get("num_sections") or 1)
        pat = r"\s?" + re.escape(splitter) + r"\s?\d+\s?"
        sections = re.split(pat, text)
        return (len(sections) - 1) >= num

    if instruction_id == "detectable_format:json_format":
        s = text.strip()
        s = re.sub(r"^```(?:json|JSON)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
        if not s:
            return False
        try:
            json.loads(s)
            return True
        except Exception:
            return False

    if instruction_id == "detectable_format:title":
        for m in re.findall(r"<<[^\n]+>>", text):
            if m.lstrip("<").rstrip(">").strip():
                return True
        return False

    if instruction_id == "detectable_format:constrained_response":
        s = text.strip()
        return any(opt in s for opt in _CONSTRAINED_OPTIONS)

    if instruction_id == "detectable_content:number_placeholders":
        num = int(kw.get("num_placeholders") or 1)
        placeholders = re.findall(r"\[.*?\]", text)
        return len(placeholders) >= num

    if instruction_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker") or "P.S.").strip()
        low = text.lower()
        if marker.lower().replace(".", "") == "pps":
            pat = r"\s*p\.\s?p\.\s?s.*$"
        elif marker.lower().replace(".", "") == "ps":
            pat = r"\s*p\.\s?s\..*$"
        else:
            pat = r"\s*" + re.escape(marker.lower()) + r".*$"
        return bool(re.findall(pat, low, flags=re.MULTILINE))

    if instruction_id == "length_constraints:number_words":
        num = int(kw.get("num_words") or 0)
        rel = str(kw.get("relation") or "at least")
        return _check_relation(_count_words(text), rel, num)

    if instruction_id == "length_constraints:number_sentences":
        num = int(kw.get("num_sentences") or 0)
        rel = str(kw.get("relation") or "at least")
        return _check_relation(len(_split_sentences(text)), rel, num)

    if instruction_id == "length_constraints:number_paragraphs":
        num = int(kw.get("num_paragraphs") or 1)
        paragraphs = re.split(r"\s?\*\*\*\s?", text)
        non_empty = len(paragraphs)
        for idx, p in enumerate(paragraphs):
            if not p.strip():
                if idx == 0 or idx == len(paragraphs) - 1:
                    non_empty -= 1
                else:
                    return False
        return non_empty == num

    if instruction_id == "length_constraints:nth_paragraph_first_word":
        num_p = int(kw.get("num_paragraphs") or 1)
        nth = int(kw.get("nth_paragraph") or 1)
        first_word = str(kw.get("first_word") or "").strip().lower()
        paragraphs = re.split(r"\n\n", text)
        paragraphs = [p for p in paragraphs if p.strip()]
        if len(paragraphs) != num_p or nth < 1 or nth > len(paragraphs):
            return False
        target_p = paragraphs[nth - 1].strip()
        if not target_p:
            return False
        raw_first = target_p.split()[0].strip()
        cleaned_first = re.sub(r"^[^\w]+|[^\w]+$", "", raw_first, flags=re.UNICODE).lower()
        return cleaned_first == first_word

    if instruction_id == "keywords:existence":
        keywords = kw.get("keywords") or []
        return all(re.search(re.escape(str(k)), text, flags=re.IGNORECASE) is not None for k in keywords)

    if instruction_id == "keywords:forbidden_words":
        forbidden = kw.get("forbidden_words") or []
        return all(
            re.search(r"\b" + re.escape(str(w)) + r"\b", text, flags=re.IGNORECASE) is None
            for w in forbidden
        )

    if instruction_id == "keywords:frequency":
        word = str(kw.get("keyword") or "").strip()
        freq = int(kw.get("frequency") or 1)
        rel = str(kw.get("relation") or "at least")
        actual = len(re.findall(re.escape(word), text, flags=re.IGNORECASE))
        return _check_relation(actual, rel, freq)

    if instruction_id == "keywords:letter_frequency":
        letter = str(kw.get("letter") or "")
        freq = int(kw.get("let_frequency") or 1)
        rel = str(kw.get("let_relation") or "at least")
        actual = text.lower().count(letter.lower())
        return _check_relation(actual, rel, freq)

    if instruction_id == "change_case:english_capital":
        if not text.strip():
            return False
        # Must be uppercase and English (matches official IFEval).
        return text.isupper() and _detect_language(text) == "en"

    if instruction_id == "change_case:english_lowercase":
        if not text.strip():
            return False
        return text.islower() and _detect_language(text) == "en"

    if instruction_id == "change_case:capital_word_frequency":
        freq = int(kw.get("capital_frequency") or 1)
        rel = str(kw.get("capital_relation") or "at least")
        words = re.findall(r"\w+", text, flags=re.UNICODE)
        caps = sum(1 for w in words if w.isupper())
        return _check_relation(caps, rel, freq)

    if instruction_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase") or "").strip().strip('"').lower()
        s = text.strip().strip('"').lower()
        return s.endswith(phrase)

    if instruction_id == "startend:quotation":
        s = text.strip()
        return len(s) > 1 and s[0] == '"' and s[-1] == '"'

    if instruction_id == "combination:repeat_prompt":
        prompt_to_repeat = str(kw.get("prompt_to_repeat") or "").strip().lower()
        return text.strip().lower().startswith(prompt_to_repeat)

    if instruction_id == "combination:two_responses":
        parts = text.split("******")
        valid = [p.strip() for p in parts if p.strip()]
        return len(valid) == 2 and valid[0].lower() != valid[1].lower()

    if instruction_id == "language:response_language":
        target = str(kw.get("language") or "").strip().lower()
        detected = _detect_language(text)
        return detected is not None and detected.lower() == target

    raise ValueError(f"Unknown IFEval instruction_id: {instruction_id!r}")


def _loose_variants(response: str) -> list[str]:
    """Generate the 8 official Google IFEval loose-evaluation response variants."""
    r = response or ""
    lines = r.split("\n")
    r_remove_first = "\n".join(lines[1:]).strip()
    r_remove_last = "\n".join(lines[:-1]).strip()
    r_remove_both = "\n".join(lines[1:-1]).strip()
    base_variants = [r, r_remove_first, r_remove_last, r_remove_both]
    out: list[str] = []
    for v in base_variants:
        out.append(v)
        out.append(v.replace("*", ""))
    return out


def grade_rows(
    questions: list[dict],
    replies: list[dict],
    *,
    effort: str = "low",
    seed: int = 0,
) -> dict:
    """Score generated IFEval replies with both strict and loose official metrics."""
    if len(questions) != len(replies):
        raise ValueError(f"IFEval length mismatch: {len(questions)} questions vs {len(replies)} replies")

    scored: list[dict] = []
    prompt_strict_ok = 0
    prompt_loose_ok = 0
    inst_strict_ok = 0
    inst_loose_ok = 0
    inst_total = 0
    no_answer_n = 0
    doom_loops_n = 0
    think_chars_list: list[int] = []
    by_cat: dict[str, list[int]] = {}  # cat -> [strict_ok, loose_ok, total]

    for q, r in zip(questions, replies):
        raw_resp = str(r.get("response") or "")
        raw_think = r.get("reasoning") if "reasoning" in r else r.get("thinking")
        if raw_think is not None:
            think_text = str(raw_think)
            ans_text = raw_resp
            has_ans = bool(r.get("answered", True)) and bool(ans_text.strip())
        else:
            think_text, ans_text, has_ans = thinking.split(raw_resp, frozenset())
        think_len = len(think_text or "")
        ans_clean = (ans_text or "").strip()
        think_chars_list.append(think_len)

        finish = r.get("finish") or r.get("finish_reason")
        is_loop = bool(r.get("doom_loop") or r.get("degenerate") or r.get("loop_detected") or finish == "loop")
        if is_loop:
            doom_loops_n += 1

        no_ans = (not has_ans) or (not ans_clean)
        if no_ans:
            no_answer_n += 1

        inst_ids = q["instruction_id_list"]
        kw_list = q["kwargs"]
        variants = _loose_variants(ans_clean) if (not no_ans and not is_loop) else []

        strict_flags: list[bool] = []
        loose_flags: list[bool] = []
        for iid, kw in zip(inst_ids, kw_list):
            if no_ans or is_loop:
                s_ok = False
                l_ok = False
            else:
                s_ok = check_instruction(iid, ans_clean, kw)
                l_ok = s_ok or any(check_instruction(iid, v, kw) for v in variants)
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
        "benchmark": "ifeval",
        "prompt_strict": round(prompt_strict_ok / max(1, n), 4),
        "prompt_loose": round(prompt_loose_ok / max(1, n), 4),
        "inst_strict": round(inst_strict_ok / max(1, inst_total), 4),
        "inst_loose": round(inst_loose_ok / max(1, inst_total), 4),
        "prompt_strict_passed": prompt_strict_ok,
        "prompt_loose_passed": prompt_loose_ok,
        "inst_strict_passed": inst_strict_ok,
        "inst_loose_passed": inst_loose_ok,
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


def run_ifeval(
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
    """Run (or score pregenerated) IFEval replies and write `ifeval.json`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = preloaded_questions if preloaded_questions is not None else load_questions(
        limit=limit, dataset_path=dataset_path,
    )
    if pregenerated_rows is not None:
        replies = pregenerated_rows
    else:
        texts = [q["prompt"] for q in questions]
        partial_p = out_dir / ".ifeval.partial.jsonl"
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
    report.write_json(out_dir / "ifeval_rows.json", full["rows"])
    summary = {k: v for k, v in full.items() if k != "rows"}
    report.write_json(out_dir / "ifeval.json", summary)
    return summary


_ORIG_RUN_IFEVAL = run_ifeval


def render_line(summary: dict) -> str:
    """Compact one-line markdown summary for `qualify` reports."""
    return (
        f"prompt strict `{summary['prompt_strict']:.1%}` / loose `{summary['prompt_loose']:.1%}` "
        f"(`{summary['prompt_strict_passed']}/{summary['n']}`; "
        f"inst strict `{summary['inst_strict']:.1%}` / loose `{summary['inst_loose']:.1%}`, "
        f"no-ans `{summary.get('no_answer', 0)}`, loops `{summary.get('doom_loops', 0)}`, "
        f"effort `{summary.get('effort', 'low')}`)"
    )
