# SPDX-License-Identifier: MIT
"""BFCL tool calling: reading calls from answers, the schema BFCL's functions are sent in, scoring."""


import pytest

from spellbreaker.evals import bfcl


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


def test_run_bfcl_forwards_speculative_config(tmp_path, monkeypatch):
    from spellbreaker.evals import generate

    seen = []
    monkeypatch.setattr(bfcl, "load", lambda *a, **k: [
        {"id": "irr_1", "category": "irrelevance", "messages": [{"role": "user", "content": "hi"}],
         "functions": [], "answer": None},
    ])
    monkeypatch.setattr(bfcl, "_checker", lambda: (lambda row, made: {"valid": True, "error": []}))
    monkeypatch.setattr(generate, "generate_vllm", lambda model, texts, **kw: (seen.append(kw), [
        {"response": "No tool needed.", "finish": "stop", "answered": True, "degenerate": False}
    ])[1])
    spec = {"method": "dspark", "num_speculative_tokens": 7}
    bfcl.run_bfcl("m", tmp_path / "bfcl", speculative_config=spec)
    assert len(seen) == 1 and seen[0]["speculative_config"] == spec
