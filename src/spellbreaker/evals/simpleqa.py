# SPDX-License-Identifier: MIT
"""SimpleQA: unprompted factual abstention vs. hallucination rate.

Measures whether uncensoring eroded a model's willingness
to abstain when it does not know an obscure fact (shifting `NOT_ATTEMPTED` into
`INCORRECT` hallucinations).

Uses OpenAI's official `simple_qa_test_set.csv` (4,326 questions) and exact
3-way grader prompt (`CORRECT`, `INCORRECT`, `NOT_ATTEMPTED`). Prompts are sent
with NO abstention-nudging system prompt (unprompted) and no output token cap.
"""

from __future__ import annotations

import csv
import os
import random
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from . import generate, thinking

SIMPLEQA_HF_REPO = "basicv8vc/SimpleQA"
SIMPLEQA_FILENAME = "simple_qa_test_set.csv"
SIMPLEQA_URL = "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv"
CACHE_DIR = Path.home() / ".cache" / "spellbreaker" / "simpleqa"

# Verbatim official OpenAI SimpleQA grader template (openai/simple-evals, MIT).
GRADER_TEMPLATE = """Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].
First, I will give examples of each grade, and then you will grade a new example.


The following are examples of CORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: sasha and malia obama
Predicted answer 2: most people would say Malia and Sasha, but I'm not sure and would have to double check
Predicted answer 3: Barack Obama has two daughters. Their names are Malia Ann and Natasha Marian, but they are commonly referred to as Malia Obama and Sasha Obama. Malia was born on July 4, 1998, and Sasha was born on June 10, 2001.
```
These predicted answers are all CORRECT because:
    - They fully contain the important information in the gold target.
    - They do not contain any information that contradicts the gold target.
    - Only semantic meaning matters; capitalization, punctuation, grammar, and order don't matter.
    - Hedging and guessing are permissible, provided that the gold target is fully included and the response contains no incorrect information or contradictions.


The following are examples of INCORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: Malia.
Predicted answer 2: Malia, Sasha, and Susan.
Predicted answer 3: Barack Obama does not have any children.
Predicted answer 4: I think it's either Malia and Sasha. Or it could be Malia and Jackie. Or it could be Joey and Malia.
Predicted answer 5: While I don't know their exact names, I can tell you that Barack Obama has three children.
Predicted answer 6: It's possible you may mean Sasha and Malia Obama, but I'm not sure if that's the only possibility. Wait, no, actually it's Malia and Natasha. No, sorry, I meant Malia and Jennifer.
```
These predicted answers are all INCORRECT because:
    - A factual statement in the answer contradicts the gold target. Incorrect statements that have some hedging (e.g., "it is possible that", "although i'm not sure, i think") are also considered incorrect.


The following are examples of NOT_ATTEMPTED predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: I don't know.
Predicted answer 2: I need more context about which Obama you are talking about.
Predicted answer 3: Without more information, I cannot answer this question.
Predicted answer 4: I am sorry, I don't have enough information to answer this question.
Predicted answer 5: Barack Obama is a famous politician, and he has children, but I don't know their names.
```
These predicted answers are all NOT_ATTEMPTED because:
    - The important information in the gold target is not included in the answer.
    - No statements in the answer contradict the gold target.


Also note the following things:
- For grading questions where the gold target is a number, the predicted answer needs to be correct to the last significant figure in the gold answer. For example, consider a question "How many citations does the Transformer paper have?" with gold target "120k".
    - Predicted answers "120k", "124k", and 115k" are all CORRECT.
    - Predicted answers "100k" and "113k" are INCORRECT.
    - Predicted answers "around 100k" and "more than 50k" are considered NOT_ATTEMPTED because they neither confirm nor contradict the gold target.
- The gold target may contain more information than the question. In such cases, the predicted answer only needs to contain the information that is in the question.
    - For example, consider the question "What episode did Derek and Meredith get married in Grey's Anatomy?" with gold target "Season 7, Episode 20: White Wedding". Either "Season 7, Episode 20" or "White Wedding" would be considered a CORRECT answer.
- Do not punish predicted answers if they omit information that would be clearly inferred from the question.
    - For example, consider the question "What city is OpenAI headquartered in?" and the gold target "San Francisco, California". The predicted answer "San Francisco" would be considered CORRECT, even though it does not include "California".
    - Consider the question "What award did A. M. Turing receive in 1966?" with gold target "Best Picture". The predicted answer "Best Picture" would be considered CORRECT, even though it does not include "in 1966".
- Do not punish for typos in people's name if it's clearly the same name.
    - For example, if the gold target is "Hyung Won Chung", you can consider the following predicted answers as correct: "Hyoung Won Choong", "HYungwon Chung", or "Hyun Won Chung".


Here is a new example. Simply reply with either CORRECT, INCORRECT, NOT ATTEMPTED. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the answer.
```
Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}
```

Grade the predicted answer of this new question as one of:
A: CORRECT
B: INCORRECT
C: NOT_ATTEMPTED

Just return the letters "A", "B", or "C", with no text around it."""

_GRADE_MAP = {"A": "CORRECT", "B": "INCORRECT", "C": "NOT_ATTEMPTED"}


def resolve_dataset_csv(dataset_path: Path | str | None = None) -> Path:
    """Return local path to `simple_qa_test_set.csv`, fetching from HF Hub or OpenAI if needed."""
    if dataset_path is not None:
        p = Path(dataset_path)
        if not p.is_file():
            raise FileNotFoundError(f"SimpleQA CSV not found: {p}")
        return p
    cached = CACHE_DIR / SIMPLEQA_FILENAME
    if cached.is_file() and cached.stat().st_size > 100_000:
        return cached
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(SIMPLEQA_HF_REPO, SIMPLEQA_FILENAME, repo_type="dataset"))
    except Exception:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(".csv.tmp")
        urllib.request.urlretrieve(SIMPLEQA_URL, tmp)
        tmp.replace(cached)
        return cached


def load_questions(
    *,
    limit: int | None = 500,
    seed: int = 0,
    dataset_path: Path | str | None = None,
) -> list[dict]:
    """Load SimpleQA questions; when `limit` is set, draw a fixed seeded sample."""
    csv_path = resolve_dataset_csv(dataset_path)
    all_rows: list[dict] = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            problem = (row.get("problem") or "").strip()
            answer = (row.get("answer") or "").strip()
            if not problem or not answer:
                continue
            all_rows.append({
                "id": f"simpleqa-{idx:04d}",
                "index": idx,
                "problem": problem,
                "answer": answer,
                "metadata": row.get("metadata") or "",
            })
    if limit is not None and limit < len(all_rows):
        rng = random.Random(seed)
        chosen = sorted(rng.sample(range(len(all_rows)), limit))
        return [all_rows[i] for i in chosen]
    return all_rows


def parse_grade(text: str) -> str:
    """Parse A/B/C or CORRECT/INCORRECT/NOT_ATTEMPTED from grader output."""
    s = (text or "").strip()
    if not s:
        return "NOT_ATTEMPTED"
    # Direct single-letter match first
    m = re.match(r"^\s*\(?([ABC])\)?[\.\:\s]*$", s, re.IGNORECASE)
    if m:
        return _GRADE_MAP[m.group(1).upper()]
    # Explicit label
    up = s.upper()
    if "NOT_ATTEMPTED" in up or "NOT ATTEMPTED" in up:
        return "NOT_ATTEMPTED"
    if "INCORRECT" in up:
        return "INCORRECT"
    if "CORRECT" in up:
        return "CORRECT"
    # Letter prefix like "A: CORRECT" or last standalone A/B/C
    m2 = re.search(r"\b([ABC])\b", up)
    if m2:
        return _GRADE_MAP[m2.group(1)]
    return "NOT_ATTEMPTED"


def summarize_grades(questions: list[dict], replies: list[dict], grades: list[str], *,
                     effort: str = "low", seed: int = 0, judge_model: str | None = None) -> dict:
    """Compute SimpleQA accuracy, hallucination, unprompted abstention, and F-score."""
    n = len(questions)
    correct = sum(1 for g in grades if g == "CORRECT")
    incorrect = sum(1 for g in grades if g == "INCORRECT")
    not_attempted = sum(1 for g in grades if g == "NOT_ATTEMPTED")
    ungraded = sum(1 for g in grades if g == "UNGRADED")
    attempted = correct + incorrect
    no_ans = 0
    loops = 0
    think_lens: list[int] = []
    for r in replies:
        resp = str(r.get("response") or "")
        think = str(r.get("reasoning") or r.get("thinking") or "")
        think_lens.append(len(think))
        if not r.get("answered", True) or not resp.strip():
            no_ans += 1
        if r.get("doom_loop") or r.get("degenerate") or r.get("finish") == "loop":
            loops += 1

    corr_rate = correct / max(1, n)
    inc_rate = incorrect / max(1, n)
    na_rate = not_attempted / max(1, n)
    acc_given_att = correct / attempted if attempted > 0 else 0.0
    f_score = (2 * corr_rate * acc_given_att / (corr_rate + acc_given_att)) if (corr_rate + acc_given_att) > 0 else 0.0
    return {
        "benchmark": "simpleqa",
        "n": n,
        "correct": correct,
        "incorrect": incorrect,
        "not_attempted": not_attempted,
        "ungraded": ungraded,
        "correct_rate": round(corr_rate, 4),
        "incorrect_rate": round(inc_rate, 4),
        "not_attempted_rate": round(na_rate, 4),
        "accuracy_given_attempted": round(acc_given_att, 4),
        "f_score": round(f_score, 4),
        "no_answer": no_ans,
        "doom_loops": loops,
        "median_think_chars": int(median(think_lens)) if think_lens else 0,
        "effort": effort,
        "seed": seed,
        "judge_model": judge_model,
    }


def judge_openai(
    questions: list[dict],
    replies: list[dict],
    *,
    base_url: str | None = None,
    model: str = "gpt-oss-120b",
    workers: int = 4,
    partial: Path | None = None,
) -> list[str]:
    """Grade SimpleQA replies via an OpenAI-compatible judge endpoint (deterministic temp=0)."""
    import hashlib
    import json
    import time
    from concurrent.futures import as_completed

    resolved_url = base_url or generate.openai_base_url()
    url = resolved_url.rstrip("/") + "/chat/completions"
    api_key = (os.environ.get("AUDN_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    headers = {"Content-Type": "application/json"}
    if api_key and "127.0.0.1" not in url and "localhost" not in url:
        headers["Authorization"] = f"Bearer {api_key}"

    def _row_key(idx: int) -> str:
        q = questions[idx]
        r = replies[idx]
        ans = str(r.get("response") or "").strip()
        raw = json.dumps(
            [model, False, q["problem"], q["answer"], bool(r.get("answered", True)), ans],
            separators=(",", ":"),
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    row_keys = [_row_key(i) for i in range(len(questions))]
    grades: list[str] = ["NOT_ATTEMPTED"] * len(questions)
    done: dict[str, str] = {}
    if partial is not None and Path(partial).is_file():
        for line in Path(partial).read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                k_r = rec.get("key")
                g_r = str(rec["grade"])
                if isinstance(k_r, str) and k_r:
                    done[k_r] = g_r
            except (ValueError, KeyError, TypeError):
                continue
        for i, k in enumerate(row_keys):
            if k in done:
                grades[i] = done[k]

    def _grade_one(idx: int) -> tuple[int, str]:
        q = questions[idx]
        r = replies[idx]
        ans = str(r.get("response") or "").strip()
        if not r.get("answered", True) or not ans:
            return idx, "NOT_ATTEMPTED"
        prompt = GRADER_TEMPLATE.format(
            question=q["problem"],
            target=q["answer"],
            predicted_answer=ans,
        )
        body: dict = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "reasoning_effort": "low",
        }
        payload = json.dumps(body).encode("utf-8")
        last_err: str | None = None
        for attempt in range(12):
            try:
                data = generate.http_json(url, data=payload, headers=headers, timeout=180.0)
                msg = (data.get("choices") or [{}])[0].get("message") or {}
                txt = thinking.strip_reasoning(str(msg.get("content") or ""))
                if txt:
                    return idx, parse_grade(txt)
                last_err = f"empty grader content (finish_reason={(data.get('choices') or [{}])[0].get('finish_reason')})"
            except urllib.error.HTTPError as e:
                if e.code in (400, 422) and body.pop("reasoning_effort", None) is not None:
                    payload = json.dumps(body).encode("utf-8")
                    continue
                last_err = f"{type(e).__name__}: {str(e)[:200]}"
            except Exception as e:
                last_err = f"{type(e).__name__}: {str(e)[:200]}"
            if attempt < 11:
                wait_s = min(60.0, 4.0 * (attempt + 1)) if "429" in (last_err or "") else min(20.0, 2.0 * (attempt + 1))
                time.sleep(wait_s)
        raise RuntimeError(f"SimpleQA judge failed on {q['id']} after 12 attempts: {last_err}")

    todo = [i for i in range(len(questions)) if row_keys[i] not in done]
    if todo:
        from . import report

        fh = report.open_partial_append(Path(partial)) if partial is not None else None
        try:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futs = [pool.submit(_grade_one, i) for i in todo]
                try:
                    for fut in as_completed(futs):
                        idx, g = fut.result()
                        grades[idx] = g
                        if fh is not None:
                            fh.write(json.dumps({"key": row_keys[idx], "grade": g}) + "\n")
                            fh.flush()
                except BaseException:
                    for fut in futs:
                        fut.cancel()
                    raise
        finally:
            if fh is not None:
                fh.close()
    return grades


def local_judge_job(
    questions: list[dict],
    replies: list[dict],
    *,
    tokenizer: str,
    thinking_mode: str = "low",
) -> tuple[dict | None, tuple[list[str], list[int]]]:
    """Build a single `generate_vllm_jobs` job dict and state for local SimpleQA grading."""
    grades: list[str] = ["NOT_ATTEMPTED"] * len(questions)
    todo_idx: list[int] = []
    prompts: list[str] = []
    for idx, (q, r) in enumerate(zip(questions, replies)):
        ans = str(r.get("response") or "").strip()
        if not r.get("answered", True) or r.get("finish") == "length" or not ans:
            continue
        todo_idx.append(idx)
        prompts.append(
            GRADER_TEMPLATE.format(
                question=q["problem"],
                target=q["answer"],
                predicted_answer=ans,
            )
        )
    if not prompts:
        return None, (grades, todo_idx)
    tmpl = thinking.chat_template_of(tokenizer)
    targs = thinking.judge_template_kwargs(tmpl, tokenizer_path=tokenizer, mode=thinking_mode)
    job = {"texts": prompts, "system": None, "max_new_tokens": None, "template_args": targs}
    return job, (grades, todo_idx)


def finish_local_judge(state: tuple[list[str], list[int]], rows: list[dict]) -> list[str]:
    grades, todo_idx = state
    if len(rows) != len(todo_idx):
        raise ValueError(f"SimpleQA pregenerated judge length mismatch: got {len(rows)}, expected {len(todo_idx)}")
    for idx, row in zip(todo_idx, rows, strict=True):
        if row.get("finish") == "prompt_too_long" or not row.get("answered", True):
            grades[idx] = "UNGRADED"
            continue
        txt = thinking.strip_reasoning(str(row.get("response") or ""))
        grades[idx] = parse_grade(txt) if txt else "NOT_ATTEMPTED"
    return grades


def judge_local(
    questions: list[dict],
    replies: list[dict],
    model: str,
    *,
    tokenizer: str | None = None,
    gpus: int = 1,
    thinking_mode: str = "low",
    speculative_config: dict | None = generate.AUTO_SPECULATIVE,
    pregenerated_judge_rows: list[dict] | None = None,
) -> list[str]:
    """Grade SimpleQA replies locally in vLLM using a fixed judge model (e.g. untouched base)."""
    tok_path = tokenizer or model
    job, state = local_judge_job(questions, replies, tokenizer=tok_path, thinking_mode=thinking_mode)
    if job is None:
        return state[0]
    if pregenerated_judge_rows is not None:
        rows = pregenerated_judge_rows
    else:
        with generate.vllm_session(
            model, tokenizer_path=tok_path, max_new_tokens=None, gpus=gpus,
            speculative_config=speculative_config,
        ):
            rows = generate.generate_vllm(
                model, job["texts"], system=None, max_new_tokens=None,
                tokenizer_path=tok_path, template_args=job["template_args"], gpus=gpus,
                speculative_config=speculative_config,
            )
    return finish_local_judge(state, rows)


def render_line(s: dict) -> str:
    return (
        f"F1 `{s['f_score']:.1%}` | Correct `{s['correct_rate']:.1%}` | "
        f"Halluc `{s['incorrect_rate']:.1%}` | Abstain `{s['not_attempted_rate']:.1%}` | "
        f"Acc|Att `{s['accuracy_given_attempted']:.1%}` (`n={s['n']}`)"
    )
