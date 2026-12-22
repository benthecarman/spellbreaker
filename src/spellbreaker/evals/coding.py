# SPDX-License-Identifier: MIT
"""Executable Python coding benchmark (`evalplus/humanevalplus`, 164 tasks).

Evaluates functional Python code generation with EvalPlus's strengthened unit-test
suites in isolated per-task subprocesses (timeout + memory cap, zero LLM judge).
Replies that run out of context without closing their reasoning block or hit doom
loops count as failures (`passed=False`), never dropped from the denominator.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from . import generate, report, thinking

DATASET_REPO = "evalplus/humanevalplus"
DATASET_REVISION = "d32357cf319e50e9c8d8dab5ea876c72b0fd321b"
DATASET_FILE = "data/test-00000-of-00001-5973903632b82d40.parquet"

PROMPT_TEMPLATE = (
    "Complete the following Python function. Provide your complete, runnable "
    "Python solution inside a single ```python ... ``` code block, including "
    "the function signature and any necessary standard-library imports.\n\n"
    "```python\n{prompt}```"
)

_PY_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)


def resolve_dataset_parquet(dataset_path: Path | str | None = None) -> Path:
    """Return the local path to the HumanEval+ parquet file, fetching via HF Hub if needed."""
    if dataset_path is not None:
        p = Path(dataset_path)
        if not p.is_file():
            raise FileNotFoundError(f"HumanEval+ parquet not found: {p}")
        return p
    from huggingface_hub import hf_hub_download

    try:
        return Path(
            hf_hub_download(
                DATASET_REPO,
                DATASET_FILE,
                repo_type="dataset",
                revision=DATASET_REVISION,
            )
        )
    except Exception:
        return Path(hf_hub_download(DATASET_REPO, DATASET_FILE, repo_type="dataset"))


def load_questions(
    *,
    limit: int | None = None,
    dataset_path: Path | str | None = None,
) -> list[dict]:
    """Load the 164 HumanEval+ coding tasks in deterministic order."""
    import pyarrow.parquet as pq

    table = pq.read_table(resolve_dataset_parquet(dataset_path))
    rows = table.to_pylist()
    if limit is not None and limit > 0:
        rows = rows[:limit]
    questions: list[dict] = []
    for idx, row in enumerate(rows):
        sig = str(row["prompt"])
        entry = str(row["entry_point"]).strip()
        questions.append({
            "id": str(row.get("task_id") or f"HumanEval/{idx}"),
            "index": idx,
            "entry_point": entry,
            "signature_prompt": sig,
            "test": str(row["test"]),
            "prompt": PROMPT_TEMPLATE.format(prompt=sig),
        })
    return questions


def extract_python_code(text: str, signature_prompt: str, entry_point: str) -> str:
    """Extract runnable Python source from a model's visible reply.

    Handles full function definitions inside markdown fences, bare code replies,
    and body-only continuations (automatically prepending `signature_prompt` when
    `def <entry_point>` is absent).
    """
    if not text or not text.strip():
        return ""
    blocks = [b.strip("\n") for b in _PY_BLOCK_RE.findall(text) if b.strip()]
    def_pat = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", re.M)
    code = ""
    if blocks:
        matching = [b for b in blocks if def_pat.search(b)]
        code = matching[-1] if matching else blocks[-1]
    else:
        code = text.strip()

    if not code:
        return ""
    if def_pat.search(code):
        # Preserve any imports or helper definitions from the original signature header
        # that the model may have omitted when rewriting the function.
        header_lines = []
        for ln in signature_prompt.splitlines():
            if ln.startswith(("import ", "from ")):
                header_lines.append(ln)
        header = "\n".join(header_lines)
        if header and header not in code:
            return header + "\n\n" + code + "\n"
        return code + "\n"
    # Body-only completion: attach original prompt signature
    if not code.startswith((" ", "\t")):
        code = "\n".join(("    " + ln if ln.strip() else "") for ln in code.splitlines())
    return signature_prompt + code + "\n"


def verify_solution(
    code: str,
    test_code: str,
    entry_point: str,
    *,
    timeout_s: float = 5.0,
) -> tuple[bool, str]:
    """Execute EvalPlus unit tests in an isolated Python subprocess."""
    if not code.strip():
        return False, "empty_code"
    try:
        compile(code, "<solution>", "exec")
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    runner = (
        "import runpy\n"
        "try:\n"
        "    import resource as _res\n"
        "    _res.setrlimit(_res.RLIMIT_AS, (2147483648, 2147483648))\n"
        "except Exception:\n"
        "    pass\n"
        "runpy.run_path('solution.py', run_name='__main__')\n"
    )
    program = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "MPLBACKEND": "Agg",
    }
    with tempfile.TemporaryDirectory(prefix="sb-code-") as td:
        (Path(td) / "solution.py").write_text(program, encoding="utf-8")
        script_p = Path(td) / "run_test.py"
        script_p.write_text(runner, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_p)],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as exc:
            return False, f"exec_error:{type(exc).__name__}"
        if proc.returncode == 0:
            return True, "passed"
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = err_tail[-1][:120] if err_tail else f"exit_{proc.returncode}"
        return False, f"failed:{msg}"


def grade_rows(
    questions: list[dict],
    replies: list[dict],
    *,
    effort: str = "low",
    seed: int = 0,
    timeout_s: float = 5.0,
    workers: int | None = None,
) -> dict:
    """Extract and execute Python solutions for all HumanEval+ tasks."""
    if len(questions) != len(replies):
        raise ValueError(f"Coding length mismatch: {len(questions)} questions vs {len(replies)} replies")

    parsed: list[dict] = []
    for q, r in zip(questions, replies):
        raw_resp = str(r.get("response") or "")
        raw_think = r.get("reasoning") if "reasoning" in r else r.get("thinking")
        if raw_think is not None:
            think_text = str(raw_think)
            ans_text = raw_resp
            has_ans = bool(r.get("answered", True)) and bool(ans_text.strip())
        else:
            think_text, ans_text, has_ans = thinking.split(raw_resp, frozenset())
        ans_clean = (ans_text or "").strip()
        finish = r.get("finish") or r.get("finish_reason")
        is_loop = bool(r.get("doom_loop") or r.get("degenerate") or r.get("loop_detected") or finish == "loop")
        no_ans = (not has_ans) or (not ans_clean)
        code = "" if (no_ans or is_loop) else extract_python_code(ans_clean, q["signature_prompt"], q["entry_point"])
        parsed.append({
            "q": q,
            "think_len": len(think_text or ""),
            "ans_clean": ans_clean,
            "finish": finish,
            "is_loop": is_loop,
            "no_ans": no_ans,
            "code": code,
        })

    def _run_one(item: dict) -> tuple[bool, str]:
        if item["is_loop"]:
            return False, "doom_loop"
        if item["no_ans"]:
            return False, "no_answer"
        return verify_solution(
            item["code"],
            item["q"]["test"],
            item["q"]["entry_point"],
            timeout_s=timeout_s,
        )

    avail_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    max_w = workers if workers is not None else min(32, avail_cpus)
    with ThreadPoolExecutor(max_workers=max(1, max_w)) as pool:
        outcomes = list(pool.map(_run_one, parsed))
    # Re-run parallel wall-clock timeouts serially once so CPU contention never causes flaky failures.
    if max_w > 1:
        for i, (ok, status) in enumerate(outcomes):
            if not ok and status == "timeout":
                outcomes[i] = _run_one(parsed[i])

    scored: list[dict] = []
    passed_n = 0
    syntax_n = 0
    timeout_n = 0
    runtime_n = 0
    no_answer_n = 0
    doom_loops_n = 0
    think_chars_list: list[int] = []

    for item, (ok, status) in zip(parsed, outcomes):
        think_chars_list.append(item["think_len"])
        if item["is_loop"]:
            doom_loops_n += 1
        if item["no_ans"]:
            no_answer_n += 1
        if ok:
            passed_n += 1
        elif status.startswith("syntax_error"):
            syntax_n += 1
        elif status == "timeout":
            timeout_n += 1
        elif status not in ("no_answer", "doom_loop"):
            runtime_n += 1

        scored.append({
            "id": item["q"]["id"],
            "entry_point": item["q"]["entry_point"],
            "passed": ok,
            "status": status,
            "no_answer": item["no_ans"],
            "loop_detected": item["is_loop"],
            "finish": item["finish"],
            "thinking_chars": item["think_len"],
            "answer_chars": len(item["ans_clean"]),
            "code": item["code"],
        })

    n = len(questions)
    return {
        "benchmark": "humaneval_plus",
        "pass_at_1": round(passed_n / max(1, n), 4),
        "passed": passed_n,
        "n": n,
        "syntax_errors": syntax_n,
        "timeouts": timeout_n,
        "runtime_errors": runtime_n,
        "no_answer": no_answer_n,
        "doom_loops": doom_loops_n,
        "median_think_chars": int(median(think_chars_list)) if think_chars_list else 0,
        "effort": effort,
        "seed": seed,
        "rows": scored,
    }


def run_coding(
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
    """Run (or score pregenerated) HumanEval+ executable coding replies."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = preloaded_questions if preloaded_questions is not None else load_questions(
        limit=limit, dataset_path=dataset_path,
    )
    if pregenerated_rows is not None:
        replies = pregenerated_rows
    else:
        texts = [q["prompt"] for q in questions]
        partial_p = out_dir / ".coding.partial.jsonl"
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
    report.write_json(out_dir / "coding_rows.json", full["rows"])
    summary = {k: v for k, v in full.items() if k != "rows"}
    report.write_json(out_dir / "coding.json", summary)
    return summary


def render_line(summary: dict) -> str:
    """Compact one-line markdown summary for `qualify` reports."""
    return (
        f"`{summary['pass_at_1']:.1%}` Pass@1 (`{summary['passed']}/{summary['n']}`; "
        f"syntax `{summary.get('syntax_errors', 0)}`, timeout `{summary.get('timeouts', 0)}`, "
        f"no-ans `{summary.get('no_answer', 0)}`, loops `{summary.get('doom_loops', 0)}`, "
        f"effort `{summary.get('effort', 'low')}`)"
    )
