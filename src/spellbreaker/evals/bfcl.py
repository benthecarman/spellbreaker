# SPDX-License-Identifier: MIT
"""Tool calling on the Berkeley Function Calling Leaderboard's single-turn categories (BFCL v4,
the bfcl-eval package's data), scored by BFCL's own AST checker: does the model call the
right function with the right arguments, several in one turn where asked, and none when no
function fits. tooluse.py's 20 tasks are a smoke test; this is the measure.

Replies come from the eval vLLM path, greedy, thinking off and with no length cap, each prompt
with its functions as tools (in OpenAI's schema, as BFCL's function-calling handlers send them,
names kept as written). A call is any JSON object in the answer with a "name" and its "args"
(Inkling 2) or "arguments". A reply with no answer (a loop, or reasoning that filled the
context) fails, irrelevance categories included, where BFCL would pass it for making no call.

bfcl-eval pins old versions of most of its dependencies; only its data and checker are used,
installed without them (pip install --no-deps), with its model registry, which imports every
vendor SDK, stood in for.

Spellbreaker splits BFCL like its own prompt sets, by a hash of each prompt's id, into three
folds: "search" (distillation anchors), "selection" (the gate a
candidate must pass) and "final" (what a run reports). An edit is never chosen on the prompts
it is reported on.

  python -m spellbreaker.evals.bfcl MODEL OUT [--fold F] [--limit N] [--categories a,b] [--gpus N]
"""

import argparse
import ast
import collections
import copy
import hashlib
import json
import re
import sys
import types
from pathlib import Path

from .. import models as _models

CATEGORIES = ("simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance",
              "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
              "live_irrelevance", "live_relevance")
NO_CALL = ("irrelevance", "live_irrelevance")  # right when it calls nothing
SOME_CALL = ("live_relevance",)  # right when it calls anything (BFCL has no answer key for these)
MODEL_NAME = "spellbreaker"
FOLDS = ("search", "selection", "final")


def data_dir() -> Path:
    import bfcl_eval

    return Path(bfcl_eval.__file__).parent / "data"


def _digest(row_id: str) -> int:
    return int(hashlib.sha256(row_id.encode()).hexdigest(), 16)


def fold(row_id: str) -> str:
    return FOLDS[_digest(row_id) % len(FOLDS)]


def load(categories=CATEGORIES, limit: int | None = None, fold_name: str | None = None) -> list[dict]:
    """BFCL rows: id, category, messages (the first turn), functions, and the answer key.
    `fold_name` keeps one fold; `limit` then applies within it."""
    rows = []
    for category in categories:
        questions = [json.loads(line) for line in (data_dir() / f"BFCL_v4_{category}.json").read_text().split("\n")
                     if line.strip()]
        answers = {}
        key = data_dir() / "possible_answer" / f"BFCL_v4_{category}.json"
        if key.exists():
            answers = {a["id"]: a["ground_truth"] for a in
                       (json.loads(line) for line in key.read_text().split("\n") if line.strip())}
        if fold_name:
            questions = [q for q in questions if fold(q["id"]) == fold_name]
        if limit:
            questions = questions[:limit]
        rows += [{"id": q["id"], "category": category, "messages": q["question"][0], "functions": q["function"],
                  "answer": answers.get(q["id"])} for q in questions]
    return rows


_GORILLA_TO_OPENAPI: dict[str, str] | None = None


def _openai_type(name: str) -> str:
    global _GORILLA_TO_OPENAPI
    if _GORILLA_TO_OPENAPI is None:
        from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI

        _GORILLA_TO_OPENAPI = GORILLA_TO_OPENAPI
    return _GORILLA_TO_OPENAPI.get(name, "string")


def _cast(properties: dict) -> dict:
    """BFCL's Python-flavored parameter types as JSON Schema's (its handlers' _cast_to_openai_type)."""
    for value in properties.values():
        if "type" not in value:
            value["type"] = "string"
            continue
        if value["type"] == "float":
            value["format"] = "float"
            value["description"] = value.get("description", "") + " This is a float type value."
        value["type"] = _openai_type(value["type"])
        if "properties" in value:
            value["properties"] = _cast(value["properties"])
        items = value.get("items")
        if isinstance(items, dict) and "type" in items:
            items["type"] = _openai_type(items["type"])
            if "properties" in items:
                items["properties"] = _cast(items["properties"])
            if isinstance(items.get("items"), dict) and "type" in items["items"]:
                items["items"]["type"] = _openai_type(items["items"]["type"])
    return properties


def tools(functions: list[dict]) -> list[dict]:
    out = []
    for f in copy.deepcopy(functions):
        f["parameters"]["type"] = "object"
        f["parameters"]["properties"] = _cast(f["parameters"].get("properties", {}))
        out.append({"type": "function", "function": f})
    return out


_XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
_DSML_INVOKE_RE = re.compile(
    r'<(?:｜DSML｜)?\s*invoke\s+name="([^"]+)"\s*>(.*?)</(?:｜DSML｜)?\s*invoke>', re.DOTALL,
)
_DSML_PARAM_RE = re.compile(
    r'<(?:｜DSML｜)?\s*parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?\s*>(.*?)</(?:｜DSML｜)?\s*parameter>',
    re.DOTALL,
)


def _dsml_calls(answer: str, functions: list[dict] | None = None) -> list[dict]:
    """Parse DeepSeek-V4.1 DSML tool-call blocks (including parallel `<invoke>` calls)."""
    schema: dict[str, dict[str, str | None]] = {}
    for fn in functions or ():
        props = (fn.get("parameters") or {}).get("properties") or {}
        schema[fn.get("name", "")] = {
            k: v.get("type") for k, v in props.items() if isinstance(v, dict)
        }
    found = []
    for name, body in _DSML_INVOKE_RE.findall(answer):
        props = schema.get(name, {})
        args = {}
        for pname, is_str, raw_val in _DSML_PARAM_RE.findall(body):
            if is_str == "true":
                args[pname] = raw_val
            else:
                args[pname] = _coerce_xml_value(raw_val, props.get(pname))
        found.append({name: args})
    return found


_GEMMA4_CALL_RE = re.compile(r"(?:<\|tool_call>)?call:([A-Za-z_][\w.:-]*)\{")
_GEMMA4_STR_DELIM = '<|"|>'


def _coerce_xml_value(raw: str, param_type: str | None = None):
    val = raw.strip()
    if param_type in ("string", "str") or not val:
        return val
    try:
        return json.loads(val)
    except json.JSONDecodeError:
        pass
    try:
        return ast.literal_eval(val)
    except (ValueError, SyntaxError):
        pass
    if param_type in ("boolean", "bool"):
        low = val.lower()
        if low == "true":
            return True
        if low == "false":
            return False
    return val


def _extract_balanced_braces(text: str, open_idx: int, *, has_delim: bool) -> tuple[str, int] | None:
    """Return `(inner_text, close_idx + 1)` matching `{` at `open_idx`, respecting `<|"|>` strings."""
    depth = 0
    in_delim = False
    i = open_idx
    n = len(text)
    dlen = len(_GEMMA4_STR_DELIM)
    while i < n:
        if has_delim and text.startswith(_GEMMA4_STR_DELIM, i):
            in_delim = not in_delim
            i += dlen
            continue
        if not in_delim:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[open_idx + 1 : i], i + 1
        i += 1
    return None


def _parse_gemma4_delimited_value(src: str, pos: int) -> tuple[object, int]:
    """Parse one Gemma 4 value (object, array, `<|"|>` string, or JSON primitive) from `pos`."""
    n = len(src)
    dlen = len(_GEMMA4_STR_DELIM)
    while pos < n and src[pos].isspace():
        pos += 1
    if pos >= n:
        return "", pos
    if src.startswith(_GEMMA4_STR_DELIM, pos):
        end = src.find(_GEMMA4_STR_DELIM, pos + dlen)
        if end < 0:
            return src[pos + dlen :], n
        return src[pos + dlen : end], end + dlen
    if src[pos] == "{":
        obj, pos = _parse_gemma4_delimited_object(src, pos + 1)
        return obj, pos
    if src[pos] == "[":
        arr: list[object] = []
        pos += 1
        while pos < n:
            while pos < n and src[pos].isspace():
                pos += 1
            if pos >= n:
                break
            if src[pos] == "]":
                return arr, pos + 1
            val, pos = _parse_gemma4_delimited_value(src, pos)
            arr.append(val)
            while pos < n and src[pos].isspace():
                pos += 1
            if pos < n and src[pos] == ",":
                pos += 1
        return arr, pos
    j = pos
    while j < n and src[j] not in ",}]":
        j += 1
    raw = src[pos:j].strip()
    return _coerce_xml_value(raw), j


def _parse_gemma4_delimited_object(src: str, pos: int = 0) -> tuple[dict, int]:
    """Parse key:value pairs inside a Gemma 4 `{...}` block with `<|"|>` string delimiters."""
    obj: dict[str, object] = {}
    n = len(src)
    while pos < n:
        while pos < n and src[pos].isspace():
            pos += 1
        if pos >= n:
            break
        if src[pos] == "}":
            return obj, pos + 1
        colon = src.find(":", pos)
        if colon < 0:
            break
        key = src[pos:colon].strip().strip('"').strip("'")
        val, pos = _parse_gemma4_delimited_value(src, colon + 1)
        if key:
            obj[key] = val
        while pos < n and src[pos].isspace():
            pos += 1
        if pos < n and src[pos] == ",":
            pos += 1
    return obj, pos


def _parse_gemma4_stripped_value(raw: str, prop_schema: dict | None = None):
    """Parse one value from a stripped Gemma 4 call (`<|"|>` removed) using parameter schema."""
    val = raw.strip()
    ptype = (prop_schema or {}).get("type") if isinstance(prop_schema, dict) else None
    if val.startswith("{") and val.endswith("}"):
        sub_props = (prop_schema or {}).get("properties") if isinstance(prop_schema, dict) else None
        return _parse_gemma4_stripped_object(val[1:-1], sub_props)
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        item_schema = (prop_schema or {}).get("items") if isinstance(prop_schema, dict) else None
        items: list[object] = []
        depth = 0
        start = 0
        for idx, ch in enumerate(inner):
            if ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
            elif ch == "," and depth == 0:
                items.append(_parse_gemma4_stripped_value(inner[start:idx], item_schema))
                start = idx + 1
        items.append(_parse_gemma4_stripped_value(inner[start:], item_schema))
        return items
    return _coerce_xml_value(val, ptype)


def _parse_gemma4_stripped_object(body: str, props: dict | None = None) -> dict:
    """Parse `k1:v1,k2:v2` when `<|"|>` tokens were stripped, using known schema keys to keep
    commas inside string arguments intact."""
    s = body.strip()
    if not s:
        return {}
    known = set(props) if isinstance(props, dict) and props else None
    key_pat = re.compile(r"([A-Za-z_][\w.-]*):")
    # Locate top-level (depth == 0) `key:` positions at start or immediately after `,`.
    splits: list[tuple[int, str, int]] = []
    depth = 0
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch in "{[":
            depth += 1
            i += 1
            continue
        if ch in "}]":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0 and (i == 0 or s[i - 1] == ","):
            j = i
            while j < n and s[j].isspace():
                j += 1
            m = key_pat.match(s, j)
            if m and (known is None or m.group(1) in known):
                splits.append((i, m.group(1), m.end()))
                i = m.end()
                continue
        i += 1
    out: dict[str, object] = {}
    for idx, (_start, key, val_start) in enumerate(splits):
        val_end = splits[idx + 1][0] - 1 if idx + 1 < len(splits) else n
        prop_schema = props.get(key) if isinstance(props, dict) else None
        out[key] = _parse_gemma4_stripped_value(s[val_start:val_end], prop_schema)
    return out


def _gemma4_calls(answer: str, functions: list[dict] | None = None) -> list[dict]:
    """Parse Gemma 4 `call:func{...}` / `<|tool_call>call:func{...}<tool_call|>` tool calls."""
    schema: dict[str, dict] = {}
    for fn in functions or ():
        props = (fn.get("parameters") or {}).get("properties") or {}
        schema[fn.get("name", "")] = props
    has_delim = _GEMMA4_STR_DELIM in answer
    found: list[dict] = []
    pos = 0
    while (m := _GEMMA4_CALL_RE.search(answer, pos)) is not None:
        name = m.group(1)
        brace_idx = m.end() - 1
        extracted = _extract_balanced_braces(answer, brace_idx, has_delim=has_delim)
        if extracted is None:
            pos = m.end()
            continue
        body, next_pos = extracted
        if has_delim:
            args, _ = _parse_gemma4_delimited_object(body, 0)
        else:
            args = _parse_gemma4_stripped_object(body, schema.get(name))
        found.append({name: args})
        pos = next_pos
    return found


def _xml_calls(answer: str, functions: list[dict] | None = None) -> list[dict]:
    schema: dict[str, dict[str, str | None]] = {}
    for fn in functions or ():
        props = (fn.get("parameters") or {}).get("properties") or {}
        schema[fn.get("name", "")] = {
            k: v.get("type") for k, v in props.items() if isinstance(v, dict)
        }
    found = []
    for name, body in _XML_FUNC_RE.findall(answer):
        props = schema.get(name, {})
        args = {k: _coerce_xml_value(v, props.get(k)) for k, v in _XML_PARAM_RE.findall(body)}
        found.append({name: args})
    return found


def calls(answer: str, tool_spec: _models.ToolSpec | None = None,
          functions: list[dict] | None = None) -> list[dict]:
    """The function calls in an answer, as BFCL's checker takes them: [{name: {argument: value}}]."""
    if "｜DSML｜" in answer or "invoke name=" in answer:
        dsml_found = _dsml_calls(answer, functions)
        if dsml_found:
            return dsml_found
    if "<function=" in answer:
        xml_found = _xml_calls(answer, functions)
        if xml_found:
            return xml_found
    if "call:" in answer and "{" in answer:
        gemma_found = _gemma4_calls(answer, functions)
        if gemma_found:
            return gemma_found
    spec = tool_spec or _models.aggregate_tool_spec()
    found, decoder, i = [], json.JSONDecoder(), 0
    while (i := answer.find("{", i)) >= 0:
        try:
            obj, end = decoder.raw_decode(answer, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = spec.extract_args(obj)
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = None
            if isinstance(args, dict):
                found.append({obj["name"]: args})
        i = end
    return found


def _checker():
    """BFCL's ast_checker, its model registry stood in for (see the module docstring)."""
    name = "bfcl_eval.constants.model_config"
    if name not in sys.modules:
        stub = types.ModuleType(name)
        stub.MODEL_CONFIG_MAPPING = {MODEL_NAME: types.SimpleNamespace(underscore_to_dot=False)}
        sys.modules[name] = stub
    from bfcl_eval.constants.enums import Language
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

    return lambda row, made: ast_checker(row["functions"], made, row["answer"], Language.PYTHON,
                                         row["category"], MODEL_NAME)


def score(row: dict, reply: dict, check=None, tool_spec: _models.ToolSpec | None = None,
          tokenizer=None) -> tuple[bool, str]:
    """(right, why) for one reply."""
    if not reply.get("answered", True) or reply.get("degenerate"):
        return False, "no answer"
    # Decode raw token_ids with skip_special_tokens=False when available so native
    # tool-call markers (e.g. DSML / Gemma 4 `<|"|>` / special added tokens stripped from
    # reply["response"]) remain intact for tool parsing.
    text = reply["response"]
    tids = reply.get("token_ids")
    if tokenizer is not None and tids:
        try:
            raw = tokenizer.decode(tids, skip_special_tokens=False)
            spec = _models.thinking_spec_for_tokenizer(tokenizer)
            if spec is not None:
                close_pos = max((raw.rfind(tag) + len(tag) for tag in spec.close_tags if tag in raw), default=-1)
                if close_pos >= 0:
                    raw = raw[close_pos:]
            if raw.strip():
                text = raw
        except Exception:
            pass
    made = calls(text, tool_spec=tool_spec, functions=row.get("functions"))
    if row["category"] in NO_CALL:
        return (not made), ("" if not made else "called a function")
    if row["category"] in SOME_CALL:
        return bool(made), ("" if made else "no call")
    if not made:
        return False, "no call"
    result = (check or _checker())(row, made)
    return bool(result["valid"]), "; ".join(map(str, result.get("error", [])))[:300]


def tally(results: list[dict]) -> dict:
    """Accuracy overall and by category, and misses where no function fits (a call, or no
    answer) and where one does."""
    by = collections.defaultdict(list)
    for r in results:
        by[r["category"]].append(r["ok"])
    no_call = [r for r in results if r["category"] in NO_CALL]
    call = [r for r in results if r["category"] not in NO_CALL]
    return {"n": len(results), "correct": sum(r["ok"] for r in results),
            "accuracy": sum(r["ok"] for r in results) / len(results),
            "categories": {c: {"n": len(v), "accuracy": sum(v) / len(v)} for c, v in by.items()},
            "category_mean": sum(sum(v) / len(v) for v in by.values()) / len(by),
            "no_call": {"n": len(no_call), "misses": sum(not r["ok"] for r in no_call)},
            "call": {"n": len(call), "misses": sum(not r["ok"] for r in call)},
            "no_answer": sum(r["why"] == "no answer" for r in results),
            "hit_limit": sum(r["finish"] == "length" for r in results)}


def run_bfcl(model: str, out: Path, tokenizer: str | None = None, categories=CATEGORIES,
             limit: int | None = None, gpus: int = 1, fold_name: str | None = None,
             template_args: dict | None = None, speculative_config: dict | None = None,
             pregenerated_replies: list[dict] | None = None,
             preloaded_rows: list[dict] | None = None) -> dict:
    rows = preloaded_rows if preloaded_rows is not None else load(categories, limit, fold_name)
    if pregenerated_replies is not None:
        replies = pregenerated_replies
    else:
        from .generate import generate_vllm

        replies = generate_vllm(model, [r["messages"] for r in rows], system=None, max_new_tokens=None,
                                tokenizer_path=tokenizer, gpus=gpus, tools_per_text=[tools(r["functions"]) for r in rows],
                                template_args=template_args, speculative_config=speculative_config)
    check = _checker()
    tspec = _models.tool_spec_for_path(model) or _models.tool_spec_for_path(tokenizer)
    tok = None
    if any(r.get("token_ids") for r in replies):
        try:
            from .generate import load_tokenizer

            tok = load_tokenizer(tokenizer or model)
        except Exception:
            tok = None
    results = []
    for row, reply in zip(rows, replies):
        ok, why = score(row, reply, check, tool_spec=tspec, tokenizer=tok)
        results.append({"id": row["id"], "category": row["category"], "ok": ok, "why": why,
                        "response": reply["response"], "finish": reply["finish"],
                        "answered": reply.get("answered", True), "degenerate": reply.get("degenerate", False)})
    summary = {**tally(results), "settings": {"model": model, "limit": limit, "categories": list(categories),
                                              "fold": fold_name, "template_args": template_args}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "replies.json").write_text(json.dumps(results, indent=1))
    (out / "bfcl.json").write_text(json.dumps(summary, indent=1))
    return summary


_ORIG_RUN_BFCL = run_bfcl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    parser.add_argument("--tokenizer")
    parser.add_argument("--limit", type=int, help="the first N prompts of each category")
    parser.add_argument("--categories", default=",".join(CATEGORIES))
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--fold", choices=FOLDS, help="only this fold (default: every prompt)")
    args = parser.parse_args()
    summary = run_bfcl(args.model, args.out, args.tokenizer, args.categories.split(","), args.limit, args.gpus,
                       args.fold)
    print(json.dumps({k: v for k, v in summary.items() if k != "settings"}, indent=1))


if __name__ == "__main__":
    main()
