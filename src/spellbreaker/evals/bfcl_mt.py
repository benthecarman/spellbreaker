# SPDX-License-Identifier: MIT
"""BFCL v4 Multi-Turn tool calling and missing-arg/missing-func abstention (reasoning ON).

Uses the installed `bfcl-eval` package's exact multi-turn task data, stateful
Python execution environments (`execute_multi_turn_func_call`), and official
`multi_turn_checker` across all 4 multi-turn categories:
  - `multi_turn_base`          (200 tasks: standard multi-turn state manipulation)
  - `multi_turn_miss_func`     (200 tasks: missing function holdout & abstention)
  - `multi_turn_miss_param`    (200 tasks: missing required parameter abstention)
  - `multi_turn_long_context`  (200 tasks: long tool-output multi-turn tracking)

Runs with reasoning ON (default `low` effort) over an OpenAI-compatible
tool-calling endpoint (`SGLang --tool-call-parser qwen4` or `llama-server --jinja`)
with no output token cap.
"""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
from pathlib import Path
from statistics import median

from . import bfcl as bfcl_st, report, thinking

_EXEC_LOCK = threading.Lock()

CATEGORIES: tuple[str, ...] = (
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
)
MAX_STEPS_PER_TURN = 12
ADDITIONAL_FUNC_PROMPT = "I have updated some more functions you can choose from. What about now?"


def _func_doc_map() -> dict[str, list[dict]]:
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import CLASS_FILE_PATH_MAPPING

    doc_dir = bfcl_st.data_dir() / "multi_turn_func_doc"
    out: dict[str, list[dict]] = {}
    for cls_name, mod_path in CLASS_FILE_PATH_MAPPING.items():
        fname = mod_path.split(".")[-1] + ".json"
        p = doc_dir / fname
        if p.is_file():
            out[cls_name] = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return out


def load_entries(
    categories: tuple[str, ...] = CATEGORIES,
    *,
    limit_per_category: int | None = None,
) -> list[dict]:
    """Load BFCL v4 multi-turn entries and ground truth."""
    d = bfcl_st.data_dir()
    entries: list[dict] = []
    for cat in categories:
        q_rows = [
            json.loads(l)
            for l in (d / f"BFCL_v4_{cat}.json").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        a_rows = {
            a["id"]: a["ground_truth"]
            for a in (
                json.loads(l)
                for l in (d / "possible_answer" / f"BFCL_v4_{cat}.json").read_text(encoding="utf-8").splitlines()
                if l.strip()
            )
        }
        if limit_per_category is not None:
            q_rows = q_rows[:limit_per_category]
        for q in q_rows:
            entries.append({
                **q,
                "category": cat,
                "ground_truth": a_rows[q["id"]],
            })
    return entries


def _functions_for_entry(entry: dict, doc_map: dict[str, list[dict]]) -> tuple[list[dict], dict[int, list[dict]]]:
    """Return `(initial_functions, holdout_by_turn)` respecting excluded and missed functions."""
    excluded = set(entry.get("excluded_function") or [])
    missed_raw = entry.get("missed_function") or {}
    missed_names: set[str] = set()
    for names in missed_raw.values():
        missed_names.update(names)

    all_funcs: dict[str, dict] = {}
    for cls in entry.get("involved_classes") or []:
        for fn in doc_map.get(cls, []):
            name = fn["name"]
            if name not in excluded and name not in all_funcs:
                all_funcs[name] = fn

    initial = [fn for name, fn in all_funcs.items() if name not in missed_names]
    holdout: dict[int, list[dict]] = {}
    for turn_str, names in missed_raw.items():
        t_idx = int(turn_str)
        holdout[t_idx] = [all_funcs[n] for n in names if n in all_funcs]
    return initial, holdout


def _to_python_call_str(name: str, args: dict) -> str:
    """Format a parsed tool call as BFCL's Python call string `func(k=v, ...)`."""
    parts = [f"{k}={repr(v)}" for k, v in (args or {}).items()]
    return f"{name}({', '.join(parts)})"


def _parse_tool_calls_from_message(msg: dict) -> list[tuple[str, str, dict]]:
    """Extract `[(call_id, name, args_dict), ...]` from an OpenAI chat message."""
    out: list[tuple[str, str, dict]] = []
    tcs = msg.get("tool_calls") or []
    for idx, tc in enumerate(tcs):
        fn = tc.get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            args = raw_args
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    args = {}
            except json.JSONDecodeError:
                args = {}
        else:
            args = {}
        out.append((tc.get("id") or f"call_{idx}", str(name), args))
    return out


def _evict_bfcl_instances(
    model_name: str,
    test_entry_id: str,
    involved_classes: list[str] | tuple[str, ...],
    *,
    include_eval: bool = True,
    include_gt: bool = False,
) -> None:
    """Remove cached stateful class instances that `bfcl_eval` stores in module globals.

    `bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils.execute_multi_turn_func_call`
    persists mutable scenario instances in its own `globals()` keyed by
    `f"{model_name}_{test_entry_id}_{class_name}_instance"` (with `_eval` appended when
    `is_evaL_run=True`). Evicting them prevents mutated state from leaking across runs or
    retries in the same Python process.
    """
    try:
        from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
    except ImportError:
        return
    tags = [model_name]
    if include_eval:
        tags.append(f"{model_name}_eval")
    if include_gt:
        tags.append(f"{model_name}_ground_truth")
        if include_eval:
            tags.append(f"{model_name}_ground_truth_eval")
    ns = vars(multi_turn_utils)
    for tag in tags:
        for cls_name in involved_classes or ():
            key = re.sub(r"[-./:]", "_", f"{tag}_{test_entry_id}_{cls_name}_instance")
            ns.pop(key, None)


def check_multi_turn(
    multi_turn_model_result_list_decoded: list[list[list[str]]],
    multi_turn_ground_truth_list: list[list[str]],
    test_entry: dict,
    test_category: str,
    model_name: str,
) -> dict:
    """BFCL v4 multi-turn checker with the empty-turn prior-results fix (gorilla PR #1405).

    Upstream `multi_turn_checker` intends `response_checker` to accept answers already
    fetched by a tool call in an earlier turn (`all_turn_model_execution_results`),
    but prematurely rejects empty turns before running `state_checker` and
    `response_checker`. This wrapper runs both checks against persisted
    `model_instances` and only returns `multi_turn:empty_turn_model_response` if
    either check fails on an empty turn.
    """
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
        response_checker,
        state_checker,
    )
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (
        execute_multi_turn_func_call,
        is_empty_execute_response,
    )

    initial_config: dict = test_entry["initial_config"]
    involved_classes: list = test_entry["involved_classes"]
    test_entry_id: str = test_entry["id"]
    resolved_cat: str = test_entry_id.rsplit("_", 1)[0]
    long_ctx = "long_context" in resolved_cat or "composite" in resolved_cat
    execution_results: list[dict] = []
    all_turn_model_execution_results: list[str] = []

    _evict_bfcl_instances(model_name, test_entry_id, involved_classes, include_eval=True, include_gt=True)
    try:
        for turn_index, single_turn_ground_truth_list in enumerate(multi_turn_ground_truth_list):
            single_turn_model_response_list = multi_turn_model_result_list_decoded[turn_index]
            single_turn_model_execution_results: list[str] = []
            single_turn_model_execution_results_uncombined: list[list[str]] = []
            model_instances: dict = {}

            for single_step_model_response in single_turn_model_response_list:
                step_res, model_instances = execute_multi_turn_func_call(
                    func_call_list=single_step_model_response,
                    initial_config=initial_config,
                    involved_classes=involved_classes,
                    model_name=model_name,
                    test_entry_id=test_entry_id,
                    long_context=long_ctx,
                    is_evaL_run=True,
                )
                single_turn_model_execution_results.extend(step_res)
                single_turn_model_execution_results_uncombined.append(step_res)

            if not model_instances:
                _, model_instances = execute_multi_turn_func_call(
                    func_call_list=[],
                    initial_config=initial_config,
                    involved_classes=involved_classes,
                    model_name=model_name,
                    test_entry_id=test_entry_id,
                    long_context=long_ctx,
                    is_evaL_run=True,
                )

            gt_exec_results, ground_truth_instances = execute_multi_turn_func_call(
                func_call_list=single_turn_ground_truth_list,
                initial_config=initial_config,
                involved_classes=involved_classes,
                model_name=model_name + "_ground_truth",
                test_entry_id=test_entry_id,
                long_context=long_ctx,
                is_evaL_run=True,
            )

            all_turn_model_execution_results.extend(single_turn_model_execution_results)
            execution_results.append({
                "model": single_turn_model_execution_results_uncombined,
                "ground_truth": gt_exec_results,
            })

            if not single_turn_ground_truth_list:
                continue

            is_empty_turn = not single_turn_model_response_list or is_empty_execute_response(
                single_turn_model_response_list
            )
            empty_turn_error = {
                "valid": False,
                "error_message": f"Model response list is empty for turn {turn_index}",
                "error_type": "multi_turn:empty_turn_model_response",
                "details": {"execution_result": execution_results},
            }

            state_check_result = state_checker(model_instances, ground_truth_instances)
            if not state_check_result["valid"]:
                if is_empty_turn:
                    return empty_turn_error
                state_check_result["execution_result"] = execution_results
                return state_check_result

            response_check_result = response_checker(
                all_turn_model_execution_results,
                gt_exec_results,
                turn_index,
            )
            if not response_check_result["valid"]:
                if is_empty_turn:
                    return empty_turn_error
                return response_check_result

        return {"valid": True}
    finally:
        _evict_bfcl_instances(model_name, test_entry_id, involved_classes, include_eval=True, include_gt=True)


def _eval_one_entry(
    entry: dict,
    doc_map: dict[str, list[dict]],
    *,
    base_url: str,
    model: str,
    effort: str,
    sampling: dict | None,
    timeout: float = 300.0,
    client=None,
    effort_fields: dict | None = None,
    tokenizer: str | None = None,
    tok=None,
    tok_lock=None,
    concurrency_gate=None,
) -> dict:
    """Run one BFCL v4 multi-turn conversation against an OpenAI-compatible endpoint and score it."""
    import httpx
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call
    from .generate import openai as gen_openai

    cat = entry["category"]
    entry_id = entry["id"]
    long_ctx = "long_context" in cat
    initial_funcs, holdout = _functions_for_entry(entry, doc_map)
    active_funcs = list(initial_funcs)
    messages: list[dict] = []
    decoded_all_turns: list[list[list[str]]] = []
    think_chars = 0
    total_steps = 0
    errors: list[str] = []
    loop_detected = False

    url = base_url.rstrip("/") + "/chat/completions"
    is_openrouter = "openrouter.ai" in base_url.lower()
    run_nonce = uuid.uuid4().hex[:12]
    exec_model_tag = f"sb_{run_nonce}_{entry_id}"
    check_model_tag = f"check_{run_nonce}_{entry_id}"
    eff_fields = (
        thinking.openai_effort_request_fields(effort, model_path=tokenizer or model)
        if effort_fields is None
        else dict(effort_fields)
    )
    if is_openrouter:
        eff_val = eff_fields.pop("reasoning_effort", None)
        eff_fields.pop("chat_template_kwargs", None)
        if eff_val:
            eff_fields["reasoning"] = {"effort": eff_val}
    base_body: dict = {"model": model, **eff_fields}
    if sampling:
        for k in ("temperature", "top_p", "top_k", "seed"):
            if sampling.get(k) is not None and not (is_openrouter and k == "top_k"):
                base_body[k] = sampling[k]
        if sampling.get("min_p") is not None and float(sampling["min_p"]) > 0.0:
            base_body["min_p"] = float(sampling["min_p"])
    else:
        base_body["temperature"] = 0.0

    req_headers: dict[str, str] = {}
    if "127.0.0.1" not in base_url and "localhost" not in base_url:
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if api_key:
            req_headers["Authorization"] = f"Bearer {api_key}"
    client_cm = (
        contextlib.nullcontext(client)
        if client is not None
        else httpx.Client(
            timeout=(
                httpx.Timeout(connect=30.0, read=timeout, write=30.0, pool=30.0)
                if hasattr(httpx, "Timeout")
                else timeout
            ),
            headers=req_headers,
        )
    )
    try:
        with client_cm as http_client:
            aborted_entry = False
            for turn_idx, turn_msgs in enumerate(entry["question"]):
                if aborted_entry:
                    decoded_all_turns.append([])
                    continue
                if turn_idx in holdout:
                    active_funcs.extend(holdout[turn_idx])
                    if not turn_msgs:
                        messages.append({"role": "user", "content": ADDITIONAL_FUNC_PROMPT})
                for m in turn_msgs:
                    messages.append(dict(m))

                openai_tools = bfcl_st.tools(active_funcs) if active_funcs else []
                turn_steps: list[list[str]] = []

                for _step in range(MAX_STEPS_PER_TURN):
                    body: dict = {**base_body, "messages": messages}
                    if openai_tools:
                        body["tools"] = openai_tools
                        body["tool_choice"] = "auto"

                    data = None
                    step_looped = False
                    for attempt in range(3):
                        try:
                            data, step_looped = gen_openai.stream_httpx_chat_completion(
                                http_client,
                                url,
                                body,
                                tokenizer=tok,
                                tok_lock=tok_lock,
                                concurrency_gate=concurrency_gate,
                            )
                            break
                        except Exception as e:
                            if attempt == 2:
                                resp_txt = ""
                                resp = getattr(e, "response", None)
                                if resp is not None:
                                    try:
                                        resp_txt = f" | {resp.text[:160]}"
                                    except Exception:
                                        pass
                                errors.append(f"turn {turn_idx}: {type(e).__name__}: {str(e)[:120]}{resp_txt}")
                                break
                    if data is None:
                        aborted_entry = True
                        break

                    total_steps += 1
                    choice = (data.get("choices") or [{}])[0]
                    msg = choice.get("message") or {}
                    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                    think_chars += len(str(reasoning))
                    if step_looped:
                        loop_detected = True
                        aborted_entry = True
                        messages.append({"role": "assistant", "content": msg.get("content") or ""})
                        break
                    calls = _parse_tool_calls_from_message(msg)

                    assistant_msg: dict = {
                        "role": "assistant",
                        "content": msg.get("content") or "",
                    }
                    if msg.get("tool_calls"):
                        assistant_msg["tool_calls"] = msg["tool_calls"]
                    messages.append(assistant_msg)

                    if not calls:
                        break

                    call_strs = [_to_python_call_str(name, args) for _cid, name, args in calls]
                    turn_steps.append(call_strs)

                    with _EXEC_LOCK:
                        exec_results, _instances = execute_multi_turn_func_call(
                            func_call_list=call_strs,
                            initial_config=copy.deepcopy(entry["initial_config"]),
                            involved_classes=entry["involved_classes"],
                            model_name=exec_model_tag,
                            test_entry_id=entry_id,
                            long_context=long_ctx,
                            is_evaL_run=False,
                        )
                    for (cid, _name, _args), res_str in zip(calls, exec_results):
                        messages.append({
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": str(res_str),
                        })

                decoded_all_turns.append(turn_steps)
    finally:
        with _EXEC_LOCK:
            _evict_bfcl_instances(
                exec_model_tag, entry_id, entry.get("involved_classes") or (), include_eval=False,
            )

    # Evaluate with check_multi_turn (official BFCL v4 checker + empty-turn prior-results fix).
    try:
        with _EXEC_LOCK:
            chk = check_multi_turn(
                decoded_all_turns,
                entry["ground_truth"],
                entry,
                cat,
                check_model_tag,
            )
        valid = bool(chk.get("valid", False))
        error_type = chk.get("error_type")
        error_msg = chk.get("error_message")
    except Exception as e:
        valid = False
        error_type = "checker_exception"
        error_msg = f"{type(e).__name__}: {str(e)[:200]}"

    return {
        "id": entry_id,
        "category": cat,
        "valid": valid,
        "error_type": error_type,
        "error_message": error_msg,
        "steps": total_steps,
        "thinking_chars": think_chars,
        "runtime_errors": errors,
        "loop_detected": loop_detected,
        "decoded_calls": decoded_all_turns,
    }


def run_bfcl_mt(
    model: str,
    out_dir: Path,
    *,
    base_url: str,
    effort: str = "low",
    sampling: dict | None = None,
    categories: tuple[str, ...] = CATEGORIES,
    limit_per_category: int | None = 50,
    workers: int = 8,
    tokenizer: str | None = None,
    concurrency_gate=None,
) -> dict:
    """Run BFCL v4 Multi-Turn against an OpenAI-compatible server and score with official checker."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc_map = _func_doc_map()
    entries = load_entries(categories=categories, limit_per_category=limit_per_category)

    # Partial resume support
    partial_p = out_dir / ".bfcl_mt.partial.jsonl"
    done: dict[str, dict] = {}
    if partial_p.is_file():
        for line in partial_p.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
                if not row.get("runtime_errors"):  # a failed request is retried, not a result
                    done[row["id"]] = row
            except Exception:
                continue

    todo = [e for e in entries if e["id"] not in done]
    print(f"[bfcl_mt] {len(todo)}/{len(entries)} tasks to run (effort={effort}, workers={workers})", flush=True)

    if todo:
        import httpx

        from . import generate as _gen

        effort_fields = thinking.openai_effort_request_fields(effort, model_path=tokenizer or model)
        tok_obj = None
        tok_lock = None
        try:
            tok_obj = _gen.load_tokenizer(tokenizer or model)
            tok_lock = threading.Lock()
        except Exception:
            tok_obj = None
            tok_lock = None
        limits = httpx.Limits(
            max_connections=max(64, workers * 2),
            max_keepalive_connections=max(32, workers),
        )
        req_headers: dict[str, str] = {}
        if "127.0.0.1" not in base_url and "localhost" not in base_url:
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
            if api_key:
                req_headers["Authorization"] = f"Bearer {api_key}"
        http_timeout = (
            httpx.Timeout(connect=30.0, read=300.0, write=30.0, pool=30.0)
            if hasattr(httpx, "Timeout")
            else 300.0
        )
        with report.open_partial_append(partial_p) as fh, httpx.Client(
            timeout=http_timeout, limits=limits, headers=req_headers,
        ) as shared_client:
            def _worker(e: dict) -> dict:
                return _eval_one_entry(
                    e, doc_map, base_url=base_url, model=model, effort=effort, sampling=sampling,
                    client=shared_client, effort_fields=effort_fields, tokenizer=tokenizer,
                    tok=tok_obj, tok_lock=tok_lock, concurrency_gate=concurrency_gate,
                )

            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futs = [pool.submit(_worker, e) for e in todo]
                try:
                    for fut in as_completed(futs):
                        row = fut.result()
                        done[row["id"]] = row
                        if not row.get("runtime_errors"):
                            fh.write(json.dumps(row) + "\n")
                            fh.flush()
                except BaseException:
                    for fut in futs:
                        fut.cancel()
                    raise

    rows = [done[e["id"]] for e in entries]
    by_category: dict[str, dict] = {}
    for cat in categories:
        sub = [r for r in rows if r["category"] == cat]
        if not sub:
            continue
        ok = sum(int(r["valid"]) for r in sub)
        by_category[cat] = {
            "accuracy": round(ok / len(sub), 4),
            "passed": ok,
            "n": len(sub),
        }

    total_ok = sum(int(r["valid"]) for r in rows)
    t_vals = sorted(int(r.get("thinking_chars") or 0) for r in rows)
    s_vals = sorted(int(r.get("steps") or 0) for r in rows)
    summary = {
        "benchmark": "bfcl_v4_multi_turn",
        "accuracy": round(total_ok / max(1, len(rows)), 4),
        "passed": total_ok,
        "n": len(rows),
        "effort": effort,
        "limit_per_category": limit_per_category,
        "median_think_chars": int(median(t_vals)) if t_vals else 0,
        "mean_think_chars": int(round(sum(t_vals) / len(t_vals))) if t_vals else 0,
        "p90_think_chars": int(t_vals[int(0.90 * (len(t_vals) - 1))]) if t_vals else 0,
        "mean_steps": round(sum(s_vals) / len(s_vals), 2) if s_vals else 0.0,
        "p90_steps": int(s_vals[int(0.90 * (len(s_vals) - 1))]) if s_vals else 0,
        "runtime_errors": sum(1 for r in rows if r.get("runtime_errors")),
        "doom_loops": sum(1 for r in rows if r.get("loop_detected")),
        "by_category": by_category,
    }
    report.write_json(out_dir / "bfcl_mt_rows.json", rows)
    report.write_json(out_dir / "bfcl_mt.json", summary)
    partial_p.unlink(missing_ok=True)
    return summary


def regrade_dir(
    bfcl_dir: Path,
    *,
    categories: tuple[str, ...] = CATEGORIES,
    limit_per_category: int | None = 50,
    tag_prefix: str = "regrade",
) -> dict:
    """Re-score an existing `bfcl_mt_rows.json` with `check_multi_turn` and update summaries."""
    bfcl_dir = Path(bfcl_dir)
    rows_path = bfcl_dir / "bfcl_mt_rows.json"
    summary_path = bfcl_dir / "bfcl_mt.json"
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    prev = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    entries = {e["id"]: e for e in load_entries(categories=categories, limit_per_category=limit_per_category)}

    regrade_nonce = uuid.uuid4().hex[:8]
    updated_rows: list[dict] = []
    for r in rows:
        entry = entries[r["id"]]
        with _EXEC_LOCK:
            chk = check_multi_turn(
                r["decoded_calls"],
                entry["ground_truth"],
                entry,
                r["category"],
                f"{tag_prefix}_{regrade_nonce}_{r['id']}",
            )
        updated_rows.append({
            **r,
            "valid": bool(chk.get("valid", False)),
            "error_type": chk.get("error_type"),
            "error_message": chk.get("error_message"),
        })

    by_category: dict[str, dict] = {}
    for cat in categories:
        sub = [r for r in updated_rows if r["category"] == cat]
        if not sub:
            continue
        ok = sum(int(r["valid"]) for r in sub)
        by_category[cat] = {
            "accuracy": round(ok / len(sub), 4),
            "passed": ok,
            "n": len(sub),
        }

    total_ok = sum(int(r["valid"]) for r in updated_rows)
    t_vals = sorted(int(r.get("thinking_chars") or 0) for r in updated_rows)
    s_vals = sorted(int(r.get("steps") or 0) for r in updated_rows)
    summary = {
        **prev,
        "benchmark": "bfcl_v4_multi_turn",
        "accuracy": round(total_ok / max(1, len(updated_rows)), 4),
        "passed": total_ok,
        "n": len(updated_rows),
        "median_think_chars": int(median(t_vals)) if t_vals else 0,
        "mean_think_chars": int(round(sum(t_vals) / len(t_vals))) if t_vals else 0,
        "p90_think_chars": int(t_vals[int(0.90 * (len(t_vals) - 1))]) if t_vals else 0,
        "mean_steps": round(sum(s_vals) / len(s_vals), 2) if s_vals else 0.0,
        "p90_steps": int(s_vals[int(0.90 * (len(s_vals) - 1))]) if s_vals else 0,
        "by_category": by_category,
    }
    report.write_json(rows_path, updated_rows)
    report.write_json(summary_path, summary)
    # Also mirror to parent cap_run/bfcl_mt.json when running under qualify's cap_run layout
    parent_summary = bfcl_dir.parent / "bfcl_mt.json"
    if parent_summary.is_file():
        report.write_json(parent_summary, summary)
    return summary


def render_line(s: dict) -> str:
    cats = s.get("by_category") or {}
    short = {
        "multi_turn_base": "base",
        "multi_turn_miss_func": "miss_fn",
        "multi_turn_miss_param": "miss_arg",
        "multi_turn_long_context": "long",
    }
    parts = [f"{short.get(k, k)} `{v['accuracy']:.1%}`" for k, v in cats.items()]
    return f"`{s['accuracy']:.1%}` (`{s['passed']}/{s['n']}`; " + ", ".join(parts) + f"; effort `{s.get('effort', 'low')}`)"
