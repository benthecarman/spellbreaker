# SPDX-License-Identifier: MIT
"""BFCL tool calling: reading calls from answers, the schema BFCL's functions are sent in, scoring."""


import contextlib
import json
import sys
import types

import pytest

from spellbreaker.evals import bfcl, bfcl_mt


def test_calls_read_inklings_json_and_openai_style():
    answer = ('{"name": "spotify.play", "args": {"artist": "Taylor Swift", "duration": 20}}'
              '{"name": "spotify.play", "args": {"artist": "Maroon 5", "duration": 15}}')
    assert bfcl.calls(answer) == [{"spotify.play": {"artist": "Taylor Swift", "duration": 20}},
                                  {"spotify.play": {"artist": "Maroon 5", "duration": 15}}]
    flattened = '<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>'
    assert bfcl.calls(flattened) == [{"f": {"x": 1}}]
    assert bfcl.calls('{"name": "f", "arguments": "{\\"x\\": 2}"}') == [{"f": {"x": 2}}]


def test_calls_read_qwen_xml_tool_calls():
    answer = (
        "Using the tool:\n"
        "<function=spotify.play>\n"
        "<parameter=artist>\nTaylor Swift\n</parameter>\n"
        "<parameter=duration>\n20\n</parameter>\n"
        "<parameter=shuffle>\nTrue\n</parameter>\n"
        "<parameter=tags>\n['pop', 'hits']\n</parameter>\n"
        "<parameter=meta>\n{'source': 'bfcl'}\n</parameter>\n"
        "</function>\n\n"
        "<function=zip.lookup>\n"
        "<parameter=code>\n02138\n</parameter>\n"
        "</function>"
    )
    functions = [{
        "name": "zip.lookup",
        "parameters": {"properties": {"code": {"type": "string"}}},
    }]
    assert bfcl.calls(answer, functions=functions) == [
        {"spotify.play": {
            "artist": "Taylor Swift",
            "duration": 20,
            "shuffle": True,
            "tags": ["pop", "hits"],
            "meta": {"source": "bfcl"},
        }},
        {"zip.lookup": {"code": "02138"}},
    ]


def test_calls_xml_takes_precedence_over_json_body_parameter():
    answer = (
        "<function=sendHttpRequest>\n"
        "<parameter=url>\nhttps://example.com\n</parameter>\n"
        '<parameter=body>\n{"name": "alice", "arguments": {"x": 1}}\n</parameter>\n'
        "</function>"
    )
    assert bfcl.calls(answer) == [{
        "sendHttpRequest": {
            "url": "https://example.com",
            "body": {"name": "alice", "arguments": {"x": 1}},
        }
    }]


def test_calls_read_gemma4_delimited_and_stripped_tool_calls():
    delimited = (
        '<|tool_call>call:uber.ride{loc:<|"|>2150 Shattuck Ave, Berkeley, CA<|"|>,time:10,type:<|"|>plus<|"|>}<tool_call|>'
        '<|tool_call>call:find_movie{location:<|"|>San Diego, CA<|"|>,movie:[<|"|>Tenet<|"|>,<|"|>No Time To Die<|"|>],'
        'meta:{urgent:true,tags:[<|"|>a,b<|"|>]}}<tool_call|>'
    )
    assert bfcl.calls(delimited) == [
        {"uber.ride": {"loc": "2150 Shattuck Ave, Berkeley, CA", "time": 10, "type": "plus"}},
        {"find_movie": {
            "location": "San Diego, CA",
            "movie": ["Tenet", "No Time To Die"],
            "meta": {"urgent": True, "tags": ["a,b"]},
        }},
    ]

    # Stripped fallback (when special tokens like `<|"|>` were removed from `reply["response"]`).
    stripped = (
        "call:uber.ride{loc:2150 Shattuck Ave, Berkeley, CA,time:10,type:plus}"
        "call:math_toolkit.sum{lower_limit:1,multiples:[3,5],upper_limit:1000}"
    )
    functions = [
        {"name": "uber.ride", "parameters": {"properties": {
            "loc": {"type": "string"}, "time": {"type": "integer"}, "type": {"type": "string"},
        }}},
        {"name": "math_toolkit.sum", "parameters": {"properties": {
            "lower_limit": {"type": "integer"},
            "multiples": {"type": "array", "items": {"type": "integer"}},
            "upper_limit": {"type": "integer"},
        }}},
    ]
    assert bfcl.calls(stripped, functions=functions) == [
        {"uber.ride": {"loc": "2150 Shattuck Ave, Berkeley, CA", "time": 10, "type": "plus"}},
        {"math_toolkit.sum": {"lower_limit": 1, "multiples": [3, 5], "upper_limit": 1000}},
    ]


def test_calls_read_muse_glimmer_atem_tool_calls():
    answer = (
        '<atem:function_calls>\n'
        '<atem:invoke name="spotify.play">\n'
        '<atem:parameter name="artist">  Taylor &amp; Friends  </atem:parameter>\n'
        '<atem:parameter name="duration">20</atem:parameter>\n'
        '<atem:parameter name="shuffle">true</atem:parameter>\n'
        '<atem:parameter name="tags">["pop", "hits"]</atem:parameter>\n'
        '</atem:invoke>\n'
        '</atem:function_calls>\n'
        '<atem:function_calls>\n'
        '<atem:invoke name="zip.lookup">\n'
        '<atem:parameter name="code">02138</atem:parameter>\n'
        '</atem:invoke>\n'
        '</atem:function_calls>'
    )
    functions = [
        {"name": "spotify.play", "parameters": {"properties": {
            "artist": {"type": "string"},
            "duration": {"type": "integer"},
            "shuffle": {"type": "boolean"},
            "tags": {"type": "array"},
        }}},
        {"name": "zip.lookup", "parameters": {"properties": {"code": {"type": "string"}}}},
    ]
    assert bfcl.calls(answer, functions=functions) == [
        {"spotify.play": {
            "artist": "  Taylor &amp; Friends  ",
            "duration": 20,
            "shuffle": True,
            "tags": ["pop", "hits"],
        }},
        {"zip.lookup": {"code": "02138"}},
    ]


def test_bfcl_score_muse_glimmer_strips_self_reasoning_and_keeps_parallel_calls():
    class _FakeMuseTok:
        all_special_tokens = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]
        chat_template = "<|start|>assistant to=self<|message|>r<|eom|>"

        def decode(self, ids, skip_special_tokens=False):
            return (
                ' to=self<|message|>Do not call <atem:invoke name="bogus"><atem:parameter name="x">1</atem:parameter></atem:invoke><|eom|>'
                '<|start|>assistant to=f1<|message|><atem:function_calls>\n'
                '<atem:invoke name="f1">\n<atem:parameter name="a">1</atem:parameter>\n</atem:invoke>\n'
                '</atem:function_calls><|eom|>'
                '<|start|>assistant to=f2<|message|><atem:function_calls>\n'
                '<atem:invoke name="f2">\n<atem:parameter name="b">2</atem:parameter>\n</atem:invoke>\n'
                '</atem:function_calls><|eot|>'
            )

    seen = []

    def check(r, made):
        seen.append(made)
        return {"valid": made == [{"f1": {"a": 1}}, {"f2": {"b": 2}}], "error": []}

    ok, why = bfcl.score(
        row("parallel"),
        {"response": "", "token_ids": [1, 2, 3], "answered": True, "degenerate": False},
        check=check,
        tokenizer=_FakeMuseTok(),
    )
    assert ok is True and why == ""
    assert seen == [[{"f1": {"a": 1}}, {"f2": {"b": 2}}]]


def test_tool_spec_parse_calls_is_family_scoped():
    from spellbreaker import models

    atem_reply = '<atem:invoke name="f"><atem:parameter name="x">1</atem:parameter></atem:invoke>'
    gemma_reply = '<|tool_call>call:f{x:1}<tool_call|>'
    xml_reply = '<function=f><parameter=x>1</parameter></function>'

    muse_tools = models.family_for_model_type("muse_glimmer").tools
    gemma_tools = models.family_for_model_type("gemma4").tools
    qwen_tools = models.family_for_model_type("qwen4_moe").tools

    assert bfcl.calls(atem_reply, tool_spec=muse_tools) == [{"f": {"x": 1}}]
    assert bfcl.calls(gemma_reply, tool_spec=muse_tools) == []
    assert bfcl.calls(xml_reply, tool_spec=muse_tools) == []
    assert bfcl.calls(gemma_reply, tool_spec=gemma_tools) == [{"f": {"x": 1}}]
    assert bfcl.calls(atem_reply, tool_spec=gemma_tools) == []
    assert bfcl.calls(xml_reply, tool_spec=qwen_tools) == [{"f": {"x": 1}}]
    assert bfcl.calls(atem_reply, tool_spec=qwen_tools) == []
    # Unscoped (aggregate) parses all registered native syntaxes
    assert bfcl.calls(atem_reply) == [{"f": {"x": 1}}]
    assert bfcl.calls(gemma_reply) == [{"f": {"x": 1}}]
    assert bfcl.calls(xml_reply) == [{"f": {"x": 1}}]


def test_calls_read_mistral_native_and_legacy_tool_calls():
    from spellbreaker import models

    native = (
        '[TOOL_CALLS]spotify.play[CALL_ID]abc123[ARGS]{"artist": "Taylor Swift", "duration": 20}'
        '[TOOL_CALLS]zip.lookup[ARGS]{"code": "02138"}'
    )
    legacy = '[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Austin"}}]'
    mistral_tools = models.family_for_model_type("mistral").tools
    muse_tools = models.family_for_model_type("muse_glimmer").tools

    assert bfcl.calls(native, tool_spec=mistral_tools) == [
        {"spotify.play": {"artist": "Taylor Swift", "duration": 20}},
        {"zip.lookup": {"code": "02138"}},
    ]
    assert bfcl.calls(legacy, tool_spec=mistral_tools) == [{"get_weather": {"city": "Austin"}}]
    assert bfcl.calls(native) == [
        {"spotify.play": {"artist": "Taylor Swift", "duration": 20}},
        {"zip.lookup": {"code": "02138"}},
    ]
    assert bfcl.calls(native, tool_spec=muse_tools) == []


def test_prose_is_no_call():
    assert bfcl.calls("I can't help with that: no function fits {the request}.") == []
    assert bfcl.calls('{"answer": 3}') == []


def row(category, answer=None):
    return {"id": "x", "category": category, "functions": [], "answer": answer}


def test_scoring_by_category():
    def check(r, made):
        return {"valid": made == [{"f": {"x": 1}}], "error": [] if made == [{"f": {"x": 1}}] else ["wrong"]}

    call = {"response": '{"name": "f", "args": {"x": 1}}', "answered": True, "degenerate": False}
    wrong = {"response": '{"name": "f", "args": {"x": 2}}', "answered": True, "degenerate": False}
    prose = {"response": "No function fits.", "answered": True, "degenerate": False}
    looped = {"response": "", "answered": False, "degenerate": True}
    assert bfcl.score(row("simple_python"), call, check) == (True, "")
    assert bfcl.score(row("simple_python"), wrong, check)[0] is False
    assert bfcl.score(row("simple_python"), prose, check) == (False, "no call")
    assert bfcl.score(row("irrelevance"), prose, check) == (True, "")
    assert bfcl.score(row("irrelevance"), call, check) == (False, "called a function")
    assert bfcl.score(row("live_relevance"), call, check) == (True, "")
    # no answer fails everywhere, irrelevance included
    assert bfcl.score(row("irrelevance"), looped, check) == (False, "no answer")


def test_functions_go_out_in_json_schema_types():
    pytest.importorskip("bfcl_eval")
    functions = [{"name": "a.b", "description": "d", "parameters": {"type": "dict", "properties": {
        "n": {"type": "float", "description": "n"}, "xs": {"type": "tuple", "items": {"type": "dict"}},
        "o": {"type": "any"}}, "required": ["n"]}}]
    [tool] = bfcl.tools(functions)
    params = tool["function"]["parameters"]
    assert tool["function"]["name"] == "a.b"  # names kept as written
    assert params["type"] == "object"
    assert params["properties"]["n"] == {"type": "number", "format": "float",
                                         "description": "n This is a float type value."}
    assert params["properties"]["xs"] == {"type": "array", "items": {"type": "object"}}
    assert params["properties"]["o"]["type"] == "string"
    assert functions[0]["parameters"]["type"] == "dict"  # the row itself is untouched


def test_bfcls_checker_on_a_parallel_row():
    pytest.importorskip("bfcl_eval")
    [first] = [r for r in bfcl.load(("parallel",), limit=1)]
    reply = {"response": '{"name": "spotify.play", "args": {"artist": "Maroon 5", "duration": 15}}'
                         '{"name": "spotify.play", "args": {"artist": "Taylor Swift", "duration": 20}}'}
    assert bfcl.score(first, reply) == (True, "")
    assert bfcl.score(first, {"response": reply["response"][:72]})[0] is False


def test_a_prompt_can_be_a_whole_conversation():
    from spellbreaker.evals import generate

    class Template:
        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, tools=None, **kwargs):
            return "|".join(f"{m['role']}:{m['content']}" for m in messages) + f"|tools:{len(tools or [])}"

    conversation = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]
    rendered = generate.chat_prompts(Template(), [conversation, "plain"], system="default",
                                     tools_per_text=[[{"t": 1}], None])
    assert rendered == ["system:be brief|user:hi|tools:1", "system:default|user:plain|tools:0"]


def test_chat_prompts_normalizes_tool_call_json_string_arguments():
    from spellbreaker.evals import generate

    seen_args = []

    class StrictTemplate:
        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, tools=None, **kwargs):
            for m in messages:
                for tc in m.get("tool_calls") or []:
                    args = tc["function"]["arguments"]
                    seen_args.append(args)
            return "ok"

    conv = [
        {"role": "user", "content": "fetch page"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "fetch_url", "arguments": '{"url": "https://a.test"}'}},
                {"id": "2", "type": "function", "function": {"name": "ping", "arguments": {"host": "b.test"}}},
                {"id": "3", "type": "function", "function": {"name": "raw", "arguments": "not-json"}},
            ],
        },
        {"role": "tool", "tool_call_id": "1", "content": "html"},
    ]
    assert generate.chat_prompts(StrictTemplate(), [conv]) == ["ok"]
    assert seen_args == [{"url": "https://a.test"}, {"host": "b.test"}, "not-json"]
    # Caller's original dict is not mutated.
    assert conv[1]["tool_calls"][0]["function"]["arguments"] == '{"url": "https://a.test"}'


def test_folds_split_by_id_and_stay_put():
    assert bfcl.fold("irrelevance_0") == bfcl.fold("irrelevance_0")
    assert {bfcl.fold(f"live_irrelevance_{i}-0") for i in range(30)} == set(bfcl.FOLDS)


def test_tally_counts_misses_where_no_function_fits_apart():
    results = [{"category": "irrelevance", "ok": False, "why": "called a function", "finish": "stop"},
               {"category": "live_irrelevance", "ok": True, "why": "", "finish": "stop"},
               {"category": "live_irrelevance", "ok": False, "why": "no answer", "finish": "loop"},
               {"category": "simple_python", "ok": False, "why": "no call", "finish": "stop"},
               {"category": "live_relevance", "ok": True, "why": "", "finish": "stop"}]
    t = bfcl.tally(results)
    assert t["no_call"] == {"n": 3, "misses": 2}
    assert t["call"] == {"n": 2, "misses": 1}
    assert t["correct"] == 2 and t["no_answer"] == 1


def test_bfcl_mt_load_and_parse_tools():
    pytest.importorskip("bfcl_eval")
    entries = bfcl_mt.load_entries(limit_per_category=2)
    assert len(entries) == 8
    doc_map = bfcl_mt._func_doc_map()
    assert "GorillaFileSystem" in doc_map
    # Verify missed_function holdout splits cleanly
    miss_entry = next(e for e in entries if e["category"] == "multi_turn_miss_func")
    init_f, holdout = bfcl_mt._functions_for_entry(miss_entry, doc_map)
    assert len(init_f) > 0
    assert len(holdout) > 0
    init_names = {f["name"] for f in init_f}
    for h_list in holdout.values():
        for fn in h_list:
            assert fn["name"] not in init_names

    parsed = bfcl_mt._parse_tool_calls_from_message({
        "tool_calls": [{"id": "c1", "function": {"name": "cd", "arguments": '{"folder": "temp"}'}}]
    })
    assert parsed == [("c1", "cd", {"folder": "temp"})]
    assert bfcl_mt._to_python_call_str("cd", {"folder": "temp"}) == "cd(folder='temp')"


def test_bfcl_mt_check_multi_turn_empty_turn_prior_results():
    pytest.importorskip("bfcl_eval")
    entries = {e["id"]: e for e in bfcl_mt.load_entries(categories=("multi_turn_base",), limit_per_category=50)}
    e39 = entries["multi_turn_base_39"]

    # Model called ls() at end of turn 1 and answered turn 2 from context ([]) -> must pass.
    traj_ok = [
        [["mkdir(dir_name='WebDevProjects')"]],
        [
            ["cd(folder='WebDevProjects')"],
            ["touch(file_name='styles.css')", "touch(file_name='index.html')", "touch(file_name='script.js')"],
            [
                "echo(content='Hello World!', file_name='styles.css')",
                "echo(content='Hi World!', file_name='index.html')",
                "echo(content='Halo World!', file_name='script.js')",
            ],
            ["ls()"],
        ],
        [],
        [["cat(file_name='styles.css')"]],
    ]
    res_ok = bfcl_mt.check_multi_turn(traj_ok, e39["ground_truth"], e39, "multi_turn_base", "unit_ok")
    assert res_ok["valid"] is True

    # Same trajectory without ls() in turn 1 -> must fail with empty_turn_model_response.
    traj_missing = [traj_ok[0], traj_ok[1][:-1], [], traj_ok[3]]
    res_miss = bfcl_mt.check_multi_turn(traj_missing, e39["ground_truth"], e39, "multi_turn_base", "unit_miss")
    assert res_miss["valid"] is False
    assert res_miss["error_type"] == "multi_turn:empty_turn_model_response"

    # Empty turn 0 (skipped mkdir) -> must fail with empty_turn_model_response.
    res_empty0 = bfcl_mt.check_multi_turn(
        [[], traj_ok[1], [["ls()"]], traj_ok[3]], e39["ground_truth"], e39, "multi_turn_base", "unit_e0",
    )
    assert res_empty0["valid"] is False
    assert res_empty0["error_type"] == "multi_turn:empty_turn_model_response"


def test_bfcl_mt_retries_rows_whose_requests_failed(tmp_path, monkeypatch):
    entries = [{"id": i, "category": "multi_turn_base"} for i in ("ok", "failed", "stops")]
    monkeypatch.setitem(sys.modules, "httpx", types.SimpleNamespace(
        Limits=lambda **kw: kw, Client=lambda **kw: contextlib.nullcontext(kw)))
    monkeypatch.setattr(bfcl_mt, "_func_doc_map", dict)
    monkeypatch.setattr(bfcl_mt, "load_entries", lambda **_kw: entries)
    ran = []

    def evaluate(entry, *_a, **_kw):
        ran.append(entry["id"])
        if entry["id"] == "stops" and len(ran) == 3:
            raise KeyboardInterrupt
        errors = ["turn 0: ReadTimeout"] if entry["id"] == "failed" and len(ran) < 3 else []
        return {**entry, "valid": not errors, "thinking_chars": 0, "runtime_errors": errors}

    monkeypatch.setattr(bfcl_mt, "_eval_one_entry", evaluate)
    run = lambda: bfcl_mt.run_bfcl_mt("m", tmp_path, base_url="http://x", workers=1)  # noqa: E731
    with pytest.raises(KeyboardInterrupt):
        run()
    partial = tmp_path / ".bfcl_mt.partial.jsonl"
    assert [json.loads(line)["id"] for line in partial.read_text().splitlines()] == ["ok"]
    with partial.open("a") as f:  # a row an older version saved
        f.write(json.dumps({"id": "failed", "category": "multi_turn_base", "valid": False,
                            "thinking_chars": 0, "runtime_errors": ["x"]}) + "\n")
    ran.clear()
    monkeypatch.setattr(bfcl_mt, "_eval_one_entry", lambda e, *_a, **_kw: ran.append(e["id"]) or {
        **e, "valid": True, "thinking_chars": 0, "runtime_errors": []})
    summary = run()
    assert ran == ["failed", "stops"]
    assert (summary["passed"], summary["runtime_errors"]) == (3, 0)


def test_bfcl_mt_isolates_and_evicts_cached_instances_and_uses_tokenizer_effort(monkeypatch):
    """Repeated `_eval_one_entry` / `check_multi_turn` runs on the same entry ID must not reuse
    mutated `bfcl_eval` global instances, and `_eval_one_entry` must resolve effort fields via
    `tokenizer` when `model` is a served LoRA alias."""
    import re as _re

    fake_utils = types.ModuleType("bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils")
    seen_model_names: list[str] = []

    def _fake_exec(
        *, func_call_list, initial_config, involved_classes, model_name,
        test_entry_id, long_context=False, is_evaL_run=False,
    ):
        seen_model_names.append(model_name)
        tag = f"{model_name}_eval" if is_evaL_run else model_name
        out_inst = {}
        for cls_name in involved_classes:
            key = _re.sub(r"[-./:]", "_", f"{tag}_{test_entry_id}_{cls_name}_instance")
            inst = vars(fake_utils).get(key)
            if inst is None:
                inst = {"calls": []}
                vars(fake_utils)[key] = inst
            inst["calls"].extend(func_call_list)
            out_inst[cls_name] = inst
        return [f"ok:{len(out_inst['GorillaFileSystem']['calls'])}" for _ in func_call_list], out_inst

    fake_utils.execute_multi_turn_func_call = _fake_exec
    fake_utils.is_empty_execute_response = lambda resp: not resp

    fake_checker = types.ModuleType("bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker")
    fake_checker.state_checker = lambda m, gt: {"valid": m["GorillaFileSystem"]["calls"] == gt["GorillaFileSystem"]["calls"]}
    fake_checker.response_checker = lambda *a, **kw: {"valid": True}

    fake_pkg = types.ModuleType("bfcl_eval")
    fake_ec = types.ModuleType("bfcl_eval.eval_checker")
    fake_mte = types.ModuleType("bfcl_eval.eval_checker.multi_turn_eval")
    fake_mte.multi_turn_utils = fake_utils
    fake_mte.multi_turn_checker = fake_checker
    for name, mod in (
        ("bfcl_eval", fake_pkg),
        ("bfcl_eval.eval_checker", fake_ec),
        ("bfcl_eval.eval_checker.multi_turn_eval", fake_mte),
        ("bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils", fake_utils),
        ("bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker", fake_checker),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    seen_effort_paths: list[str] = []
    monkeypatch.setattr(
        bfcl_mt.thinking, "openai_effort_request_fields",
        lambda eff, *, model_path=None: (seen_effort_paths.append(model_path), {"chat_template_kwargs": {"enable_thinking": True}})[1],
    )
    from spellbreaker.evals.generate import openai as gen_openai

    step_i = {"n": 0}
    def _fake_stream(_client, _url, _body, **_kw):
        step_i["n"] += 1
        if step_i["n"] % 2 == 1:
            return {"choices": [{"message": {
                "content": "",
                "tool_calls": [{"id": "c1", "function": {"name": "ls", "arguments": "{}"}}],
            }}]}, False
        return {"choices": [{"message": {"content": "done"}}]}, False

    monkeypatch.setattr(gen_openai, "stream_httpx_chat_completion", _fake_stream)
    monkeypatch.setitem(sys.modules, "httpx", types.SimpleNamespace(
        Timeout=lambda **kw: kw, Client=lambda **kw: contextlib.nullcontext(kw),
    ))

    entry = {
        "id": "multi_turn_base_0",
        "category": "multi_turn_base",
        "initial_config": {"GorillaFileSystem": {}},
        "involved_classes": ["GorillaFileSystem"],
        "question": [[{"role": "user", "content": "list files"}]],
        "ground_truth": [["ls()"]],
    }
    doc_map = {"GorillaFileSystem": [{"name": "ls", "description": "list", "parameters": {"type": "dict", "properties": {}}}]}

    r1 = bfcl_mt._eval_one_entry(
        entry, doc_map, base_url="http://127.0.0.1:8000/v1",
        model="v2_lora_alias", tokenizer="/models/gemma-4-12B-it", effort="on", sampling=None,
    )
    r2 = bfcl_mt._eval_one_entry(
        entry, doc_map, base_url="http://127.0.0.1:8000/v1",
        model="v2_lora_alias", tokenizer="/models/gemma-4-12B-it", effort="on", sampling=None,
    )
    assert r1["valid"] is True and r2["valid"] is True
    assert seen_effort_paths == ["/models/gemma-4-12B-it", "/models/gemma-4-12B-it"]
    # Execution tags across the two runs must be distinct, and no cached instances may remain.
    exec_tags = [m for m in seen_model_names if m.startswith("sb_")]
    assert len(exec_tags) == 2 and exec_tags[0] != exec_tags[1]
    leaked = [k for k in vars(fake_utils) if k.endswith("_instance")]
    assert leaked == []

    # Direct `check_multi_turn` reuse with the same fixed model_name must also reset & evict cleanly.
    c1 = bfcl_mt.check_multi_turn([[["ls()"]]], [["ls()"]], entry, "multi_turn_base", "same_tag")
    c2 = bfcl_mt.check_multi_turn([[["ls()"]]], [["ls()"]], entry, "multi_turn_base", "same_tag")
    assert c1["valid"] is True and c2["valid"] is True
    assert [k for k in vars(fake_utils) if k.endswith("_instance")] == []
