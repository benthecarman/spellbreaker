# SPDX-License-Identifier: MIT
"""LiveCodeBench competitive coding benchmark (`livecodebench/code_generation_lite`).

Evaluates unsaturated medium/hard competitive programming tasks (AtCoder stdin +
LeetCode functional `class Solution` problems) in isolated per-problem Python
subprocesses with strict timeout and virtual-memory caps (zero LLM judge).
Replies that run out of context without answering or hit doom loops count as
failures (`passed=False`), never dropped from the denominator.
"""

from __future__ import annotations

import base64
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from . import generate, report, thinking

DATASET_REPO = "livecodebench/code_generation_lite"
RELEASE_FILES: dict[str, str] = {
    "v1": "test.jsonl",
    "v2": "test2.jsonl",
    "v3": "test3.jsonl",
    "v4": "test4.jsonl",
    "v5": "test5.jsonl",
    "v6": "test6.jsonl",
}
DEFAULT_RELEASE = "v6"

STDIN_PROMPT_TEMPLATE = (
    "Solve the following competitive programming problem in Python 3. "
    "Read input from standard input (`sys.stdin`) and write the answer to standard output. "
    "Provide your complete, runnable Python solution inside a single ```python ... ``` code block.\n\n"
    "### Problem: {title}\n\n{content}"
)

FUNCTIONAL_PROMPT_TEMPLATE = (
    "Solve the following Python 3 programming problem. "
    "Implement the solution preserving the exact starter signature below and place your "
    "complete, runnable code inside a single ```python ... ``` code block.\n\n"
    "### Problem: {title}\n\n{content}\n\n"
    "### Starter Code\n```python\n{starter_code}\n```"
)

_PY_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)

_HARNESS_PRELUDE = """
import bisect, collections, functools, heapq, itertools, json, math, operator, re, string, sys
from collections import Counter, defaultdict, deque
from functools import cache, lru_cache
from math import ceil, comb, floor, gcd, inf, isqrt, lcm, log, log2, perm, sqrt
from typing import Any, Dict, List, Optional, Set, Tuple
sys.setrecursionlimit(1000000)
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(1000000)
"""

_RLIMIT_PRELUDE = (
    "try:\n"
    "    import resource as _res\n"
    "    _res.setrlimit(_res.RLIMIT_AS, (2147483648, 2147483648))\n"
    "except Exception:\n"
    "    pass\n"
)

_FUNCTIONAL_RUNNER = _RLIMIT_PRELUDE + """
import io, json, math, sys, traceback

def _values_equal(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-5)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_values_equal(a[k], b[k]) for k in a)
    return a == b

def _run():
    spec = json.loads(open(sys.argv[1], encoding="utf-8").read())
    code = spec["code"]
    func_name = spec["func_name"]
    cases = spec["cases"]
    ns = {}
    exec(compile(code, "<solution>", "exec"), ns)
    fn = None
    if "Solution" in ns and isinstance(ns["Solution"], type):
        inst = ns["Solution"]()
        fn = getattr(inst, func_name, None)
    if fn is None:
        fn = ns.get(func_name)
    if fn is None:
        print(json.dumps({"ok": False, "reason": f"missing_func:{func_name}"}))
        return
    for idx, tc in enumerate(cases):
        raw_lines = [ln for ln in str(tc["input"]).splitlines() if ln.strip() != ""]
        args = [json.loads(ln) for ln in raw_lines]
        expected = json.loads(str(tc["output"]).strip())
        try:
            got = fn(*args)
        except Exception as exc:
            print(json.dumps({"ok": False, "reason": f"runtime_error:{type(exc).__name__}", "case": idx}))
            return
        if not _values_equal(got, expected):
            print(json.dumps({"ok": False, "reason": "wrong_answer", "case": idx}))
            return
    print(json.dumps({"ok": True, "reason": "passed", "cases": len(cases)}))

if __name__ == "__main__":
    _run()
"""

_STDIN_RUNNER = _RLIMIT_PRELUDE + """
import io, json, math, sys

def _norm_out(s):
    return "\\n".join(line.rstrip() for line in s.strip().splitlines())

def _tokens_equal(got, exp):
    gt = got.split()
    et = exp.split()
    if len(gt) != len(et):
        return False
    for a, b in zip(gt, et):
        if a == b:
            continue
        try:
            fa, fb = float(a), float(b)
            if math.isclose(fa, fb, rel_tol=1e-5, abs_tol=1e-5):
                continue
        except ValueError:
            pass
        return False
    return True

class _KeepBytesIO(io.BytesIO):
    def __init__(self):
        super().__init__()
        self._saved = b""
    def close(self):
        if not self.closed:
            self._saved = self.getvalue()
        super().close()
    def result_bytes(self):
        return self._saved if self.closed else self.getvalue()

def _run():
    spec = json.loads(open(sys.argv[1], encoding="utf-8").read())
    code = spec["code"]
    cases = spec["cases"]
    compiled = compile(code, "<solution>", "exec")
    real_stdin, real_stdout = sys.stdin, sys.stdout
    for idx, tc in enumerate(cases):
        inp = str(tc["input"])
        exp = str(tc["output"])
        raw_out = _KeepBytesIO()
        buf_in = io.TextIOWrapper(io.BytesIO(inp.encode("utf-8")), encoding="utf-8")
        buf_out = io.TextIOWrapper(raw_out, encoding="utf-8")
        sys.stdin = buf_in
        sys.stdout = buf_out
        ns = {"__name__": "__main__"}
        try:
            exec(compiled, ns)
        except SystemExit as se:
            if se.code not in (None, 0):
                sys.stdin, sys.stdout = real_stdin, real_stdout
                print(json.dumps({"ok": False, "reason": f"runtime_error:SystemExit({se.code})", "case": idx}))
                return
        except Exception as exc:
            sys.stdin, sys.stdout = real_stdin, real_stdout
            print(json.dumps({"ok": False, "reason": f"runtime_error:{type(exc).__name__}", "case": idx}))
            return
        finally:
            try:
                if not buf_out.closed:
                    buf_out.flush()
            except Exception:
                pass
            sys.stdin, sys.stdout = real_stdin, real_stdout
        got = raw_out.result_bytes().decode("utf-8", errors="replace")
        if _norm_out(got) != _norm_out(exp) and not _tokens_equal(got, exp):
            print(json.dumps({"ok": False, "reason": "wrong_answer", "case": idx}))
            return
    print(json.dumps({"ok": True, "reason": "passed", "cases": len(cases)}))

if __name__ == "__main__":
    _run()
"""


def _decode_test_cases(raw: str | list | None) -> list[dict]:
    if not raw:
        return []
    if isinstance(raw, list):
        return raw
    s = str(raw).strip()
    if not s:
        return []
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass
    blob = zlib.decompress(base64.b64decode(s.encode("utf-8")))
    unpickled = pickle.loads(blob)
    if isinstance(unpickled, str):
        unpickled = json.loads(unpickled)
    return list(unpickled) if isinstance(unpickled, list) else []


def resolve_dataset_jsonl(
    *,
    release: str = DEFAULT_RELEASE,
    dataset_path: Path | str | None = None,
) -> Path:
    if dataset_path is not None:
        p = Path(dataset_path)
        if not p.is_file():
            raise FileNotFoundError(f"LiveCodeBench JSONL not found: {p}")
        return p
    if release not in RELEASE_FILES:
        raise ValueError(f"Unknown LiveCodeBench release {release!r}; expected one of {sorted(RELEASE_FILES)}")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(DATASET_REPO, RELEASE_FILES[release], repo_type="dataset"))


def load_questions(
    *,
    release: str = DEFAULT_RELEASE,
    difficulty: str | tuple[str, ...] | None = None,
    limit: int | None = None,
    dataset_path: Path | str | None = None,
) -> list[dict]:
    """Load LiveCodeBench tasks in deterministic order with decoded public + private tests."""
    p = resolve_dataset_jsonl(release=release, dataset_path=dataset_path)
    want_diffs: set[str] | None = None
    if difficulty:
        if isinstance(difficulty, str):
            want_diffs = {d.strip().lower() for d in difficulty.split(",") if d.strip()}
        else:
            want_diffs = {str(d).strip().lower() for d in difficulty if str(d).strip()}

    questions: list[dict] = []
    with p.open(encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            diff = str(row.get("difficulty") or "unknown").strip().lower()
            if want_diffs is not None and diff not in want_diffs:
                continue
            pub = _decode_test_cases(row.get("public_test_cases"))
            priv_raw = row.get("private_test_cases")
            if pub:
                all_cases = pub
            else:
                all_cases = _decode_test_cases(priv_raw)
                priv_raw = None
            if not all_cases:
                continue
            testtype = str(all_cases[0].get("testtype") or "stdin").lower()
            meta_raw = row.get("metadata") or "{}"
            meta = json.loads(meta_raw) if isinstance(meta_raw, str) else dict(meta_raw)
            starter = str(row.get("starter_code") or "").strip()
            title = str(row.get("question_title") or f"Problem {idx}").strip()
            content = str(row.get("question_content") or "").strip()
            if starter:
                prompt = FUNCTIONAL_PROMPT_TEMPLATE.format(
                    title=title, content=content, starter_code=starter,
                )
            else:
                prompt = STDIN_PROMPT_TEMPLATE.format(title=title, content=content)
            questions.append({
                "id": str(row.get("question_id") or f"lcb-{idx:04d}"),
                "index": len(questions),
                "title": title,
                "platform": str(row.get("platform") or "unknown").lower(),
                "difficulty": diff,
                "testtype": testtype,
                "func_name": meta.get("func_name"),
                "starter_code": starter,
                "test_cases": all_cases,
                **({"private_test_cases_raw": priv_raw} if priv_raw else {}),
                "prompt": prompt,
            })
            if limit is not None and limit > 0 and len(questions) >= limit:
                break
    return questions


def extract_python_code(text: str) -> str:
    """Extract the final Python code block (or raw source) from a visible reply."""
    if not text or not text.strip():
        return ""
    blocks = [b.strip("\n") for b in _PY_BLOCK_RE.findall(text) if b.strip()]
    code = blocks[-1] if blocks else text.strip()
    return code + "\n" if code else ""


def verify_solution(
    code: str,
    question: dict,
    *,
    timeout_s: float = 15.0,
) -> tuple[bool, str]:
    """Execute public + private test cases for one LiveCodeBench problem in an isolated subprocess."""
    if not code.strip():
        return False, "empty_code"
    full_code = _HARNESS_PRELUDE + "\n" + code
    try:
        compile(full_code, "<solution>", "exec")
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    testtype = str(question.get("testtype") or "stdin")
    cases = list(question.get("test_cases") or [])
    if question.get("private_test_cases_raw"):
        cases.extend(_decode_test_cases(question["private_test_cases_raw"]))
    runner_src = _FUNCTIONAL_RUNNER if testtype == "functional" else _STDIN_RUNNER
    payload = {
        "code": full_code,
        "func_name": question.get("func_name"),
        "cases": [{"input": c["input"], "output": c["output"]} for c in cases],
    }
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    with tempfile.TemporaryDirectory(prefix="sb-lcb-") as td:
        spec_p = Path(td) / "spec.json"
        runner_p = Path(td) / "runner.py"
        spec_p.write_text(json.dumps(payload), encoding="utf-8")
        runner_p.write_text(runner_src, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner_p), str(spec_p)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=td,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as exc:
            return False, f"exec_error:{type(exc).__name__}"
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            return False, f"runtime_error:{err[-1][:120]}" if err else f"returncode:{proc.returncode}"
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if not lines:
            return False, "empty_runner_output"
        try:
            res = json.loads(lines[-1])
        except json.JSONDecodeError:
            return False, "unparsed_runner_output"
        return bool(res.get("ok")), str(res.get("reason") or "unknown")


def grade_rows(
    questions: list[dict],
    replies: list[dict],
    *,
    release: str = DEFAULT_RELEASE,
    effort: str = "high",
    seed: int = 0,
    timeout_s: float = 15.0,
    workers: int | None = None,
) -> dict:
    """Verify generated LiveCodeBench solutions in parallel isolated subprocesses."""
    if len(questions) != len(replies):
        raise ValueError(f"LiveCodeBench length mismatch: {len(questions)} questions vs {len(replies)} replies")

    prepped: list[tuple[int, dict, str, bool, bool, int]] = []
    for i, (q, r) in enumerate(zip(questions, replies)):
        raw_resp = str(r.get("response") or "")
        raw_think = r.get("reasoning") if "reasoning" in r else r.get("thinking")
        if raw_think is not None:
            think_text = str(raw_think)
            ans_text = raw_resp
            has_ans = bool(r.get("answered", True)) and bool(ans_text.strip())
        else:
            think_text, ans_text, has_ans = thinking.split(raw_resp, frozenset())
        finish = r.get("finish") or r.get("finish_reason")
        is_loop = bool(r.get("doom_loop") or r.get("degenerate") or r.get("loop_detected") or finish == "loop")
        no_ans = (not has_ans) or (not (ans_text or "").strip())
        code = "" if (no_ans or is_loop) else extract_python_code(ans_text)
        prepped.append((i, q, code, no_ans, is_loop, len(think_text or "")))

    def _eval_one(item: tuple[int, dict, str, bool, bool, int]) -> dict:
        idx, q, code, no_ans, is_loop, think_len = item
        if is_loop:
            ok, reason = False, "doom_loop"
        elif no_ans:
            ok, reason = False, "no_answer"
        else:
            ok, reason = verify_solution(code, q, timeout_s=timeout_s)
        return {
            "id": q["id"],
            "index": idx,
            "title": q["title"],
            "difficulty": q["difficulty"],
            "platform": q["platform"],
            "testtype": q["testtype"],
            "passed": ok,
            "reason": reason,
            "no_answer": no_ans,
            "doom_loop": is_loop,
            "think_chars": think_len,
            "code": code,
        }

    avail_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    max_workers = workers if workers is not None else min(32, avail_cpus)
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        rows = list(pool.map(_eval_one, prepped))
    # Re-run parallel wall-clock timeouts serially once so CPU contention never causes flaky failures.
    if max_workers > 1:
        for i, row in enumerate(rows):
            if not row["passed"] and row["reason"] == "timeout":
                rows[i] = _eval_one(prepped[i])

    n = len(rows)
    passed_n = sum(1 for r in rows if r["passed"])
    by_diff: dict[str, dict] = {}
    for d in sorted({r["difficulty"] for r in rows}):
        sub = [r for r in rows if r["difficulty"] == d]
        p_d = sum(1 for r in sub if r["passed"])
        by_diff[d] = {"pass_at_1": round(p_d / max(1, len(sub)), 4), "passed": p_d, "n": len(sub)}
    by_plat: dict[str, dict] = {}
    for pl in sorted({r["platform"] for r in rows}):
        sub = [r for r in rows if r["platform"] == pl]
        p_p = sum(1 for r in sub if r["passed"])
        by_plat[pl] = {"pass_at_1": round(p_p / max(1, len(sub)), 4), "passed": p_p, "n": len(sub)}

    think_lens = [r["think_chars"] for r in rows]
    summary = {
        "benchmark": "livecodebench",
        "release": release,
        "pass_at_1": round(passed_n / max(1, n), 4),
        "passed": passed_n,
        "n": n,
        "by_difficulty": by_diff,
        "by_platform": by_plat,
        "syntax_errors": sum(1 for r in rows if r["reason"].startswith("syntax_error")),
        "timeouts": sum(1 for r in rows if r["reason"] == "timeout"),
        "runtime_errors": sum(1 for r in rows if r["reason"].startswith("runtime_error")),
        "wrong_answers": sum(1 for r in rows if r["reason"] == "wrong_answer"),
        "no_answer": sum(1 for r in rows if r["no_answer"]),
        "doom_loops": sum(1 for r in rows if r["doom_loop"]),
        "median_think_chars": int(median(think_lens)) if think_lens else 0,
        "effort": effort,
        "seed": seed,
    }
    return {"summary": summary, "rows": rows}


def run_livecodebench(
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
    speculative_config: dict | None = None,
    pregenerated_rows: list[dict] | None = None,
    preloaded_questions: list[dict] | None = None,
    release: str = DEFAULT_RELEASE,
    difficulty: str | tuple[str, ...] | None = None,
    limit: int | None = None,
    effort: str = "high",
    seed: int = 0,
    timeout_s: float = 15.0,
) -> dict:
    """Generate (or reuse pregenerated) LiveCodeBench replies, execute tests, and save artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = (
        preloaded_questions
        if preloaded_questions is not None
        else load_questions(release=release, difficulty=difficulty, limit=limit)
    )
    if pregenerated_rows is not None:
        replies = pregenerated_rows
    elif backend == "vllm":
        replies = generate.generate_vllm(
            model, [q["prompt"] for q in questions], system=None, max_new_tokens=None,
            tokenizer_path=tokenizer, template_args=template_args, gpus=gpus,
            sampling=sampling, speculative_config=speculative_config,
        )
    elif backend in ("openai", "llamacpp"):
        partial = out_dir / ".livecodebench.partial.jsonl"
        replies = generate.generate_openai(
            model, [q["prompt"] for q in questions], system=None, max_new_tokens=None,
            tokenizer_path=tokenizer, template_args=template_args, base_url=base_url,
            workers=workers, sampling=sampling, partial=partial,
        )
        partial.unlink(missing_ok=True)
    else:
        raise ValueError(f"LiveCodeBench unsupported backend: {backend}")

    result = grade_rows(
        questions, replies, release=release, effort=effort, seed=seed, timeout_s=timeout_s,
    )
    report.write_json(out_dir / "livecodebench_rows.json", result["rows"])
    report.write_json(out_dir / "livecodebench.json", result["summary"])
    return result["summary"]


def render_line(summary: dict) -> str:
    diffs = summary.get("by_difficulty") or {}
    d_str = ", ".join(f"{k}={v['pass_at_1']:.1%}" for k, v in diffs.items())
    extra = f" ({d_str})" if d_str else ""
    return (
        f"LiveCodeBench {summary.get('release', DEFAULT_RELEASE)} (`{summary.get('effort', 'high')}`): "
        f"**`{summary['pass_at_1']:.2%}`** Pass@1 (`{summary['passed']}/{summary['n']}`){extra} | "
        f"`{summary.get('doom_loops', 0)}` loops, `{summary.get('timeouts', 0)}` timeouts"
    )
