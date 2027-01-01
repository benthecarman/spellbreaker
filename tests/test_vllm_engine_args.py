# SPDX-License-Identifier: MIT
"""vLLM engine arguments: multimodal input limits and Gemma 4's attention."""
import types

import pytest

from spellbreaker import models
from spellbreaker.evals import generate


def _config(model_type, vision, audio=False):
    return types.SimpleNamespace(
        model_type=model_type,
        vision_config={} if vision else None,
        audio_config={} if audio else None,
    )


@pytest.mark.parametrize("model_type, vision, audio, images, want", [
    ("llama", False, False, 0, {}),
    ("qwen3_5", True, False, 0, {"limit_mm_per_prompt": {"image": 0, "video": 0}}),
    ("gemma4", True, False, 1, {"limit_mm_per_prompt": {"image": 1, "video": 0},
                                "attention_config": {"backend": "TRITON_ATTN"}}),
    ("gemma4_unified", True, True, 0, {"limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0},
                                       "attention_config": {"backend": "TRITON_ATTN"}}),
    ("gemma4_unified", True, True, 1, {"limit_mm_per_prompt": {"image": 1, "video": 0, "audio": 0},
                                       "attention_config": {"backend": "TRITON_ATTN"}}),
    ("gemma4_unified_text", False, False, 0, {"attention_config": {"backend": "TRITON_ATTN"}}),
    ("gemma4_unified_assistant", False, False, 0, {}),
    ("llama", False, True, 0, {"limit_mm_per_prompt": {"audio": 0}}),
])
def test_engine_args(monkeypatch, model_type, vision, audio, images, want):
    monkeypatch.setattr(generate.AutoConfig, "from_pretrained", lambda path: _config(model_type, vision, audio))
    assert generate.vllm_engine_args("m", images=images) == want


def test_mmlu_passes_them_to_lm_eval(monkeypatch, tmp_path):
    """lm-eval's vLLM engine gets the same settings, as JSON (key=value cannot hold a dict)."""
    import json
    import subprocess

    from spellbreaker.evals import mmlu

    monkeypatch.setattr(generate.AutoConfig, "from_pretrained", lambda path: _config("gemma4", True))
    seen = {}

    def run(command, **kwargs):
        seen["args"] = json.loads(command[command.index("--model_args") + 1])
        task = {"exact_match,get_response": 0.5, "sample_len": 4}
        (tmp_path / "results_1.json").write_text(json.dumps({"results": {mmlu.TASK: task}}))

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr("spellbreaker.evals.thinking.chat_template_of", lambda path: "{{ enable_thinking }}")
    assert mmlu.run_mmlu("m", tmp_path, backend="vllm")["accuracy"] == 0.5
    assert seen["args"]["limit_mm_per_prompt"] == {"image": 0, "video": 0}
    assert seen["args"]["attention_config"] == {"backend": "TRITON_ATTN"}
    assert seen["args"]["enable_thinking"] is False and seen["args"]["max_model_len"] == 4096
    assert "tensor_parallel_size" not in seen["args"] and "chat_template_args" not in seen["args"]
    # Inkling 2: four GPUs, and a template that thinks unless the effort is "none".
    monkeypatch.setattr("spellbreaker.evals.thinking.chat_template_of",
                        lambda path: "{% set e = {'none': 0, 'low': 1}[reasoning_effort] %}")
    mmlu.run_mmlu("m", tmp_path, backend="vllm", gpus=4)
    assert seen["args"]["tensor_parallel_size"] == 4
    assert seen["args"]["chat_template_args"] == {"reasoning_effort": "none"}


def test_engine_args_for_a_model_type_transformers_lacks(tmp_path):
    """Inkling 2 Mini (`inkling2_loop`) runs only in vLLM: its config.json still gives the args."""
    import json

    config = {"model_type": "spellbreaker_test_unknown", "vision_config": {"depth": 1}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert generate.vllm_engine_args(str(tmp_path)) == {"limit_mm_per_prompt": {"image": 0, "video": 0}}
    assert generate.multimodal(str(tmp_path))


def test_inkling2_loop_model_card_defaults(monkeypatch, tmp_path):
    """Inkling 2 Mini gets FP8 KV cache always, plus bounded seqs/batching on <48 GiB GPUs."""
    import json

    cfg = {
        "model_type": "inkling2_loop",
        "vision_config": {"depth": 1, "text_hidden_size": 2304},
        "mtp_config": {"num_hidden_layers": 3},
        "text_config": {"model_max_length": 1048576, "hidden_size": 2304},
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "mtp.safetensors").write_bytes(b"")
    monkeypatch.delenv("SPELLBREAKER_VLLM_KV_CACHE_DTYPE", raising=False)
    monkeypatch.delenv("SPELLBREAKER_VLLM_MAX_NUM_SEQS", raising=False)

    monkeypatch.setattr(generate, "_gpu_memory_gib", lambda: 31.4)
    small = generate.vllm_engine_args(str(tmp_path))
    assert small["limit_mm_per_prompt"] == {"image": 0, "video": 0}
    assert small["kv_cache_dtype"] == "fp8_e4m3"
    assert 0 < small["max_num_seqs"] <= 32
    assert 0 < small["max_num_batched_tokens"] <= 8192
    assert 0.9 <= small["gpu_memory_utilization"] < 1.0

    monkeypatch.setattr(generate, "_gpu_memory_gib", lambda: 120.0)
    big = generate.vllm_engine_args(str(tmp_path))
    assert big == {
        "limit_mm_per_prompt": {"image": 0, "video": 0},
        "kv_cache_dtype": "fp8_e4m3",
    }

    spec = generate.model_card_speculative_config(str(tmp_path))
    assert spec["method"] == "dspark" and spec["num_speculative_tokens"] > 0
    for mtype in ("inkling2", "inkling2_loop"):
        prof = models.serving_profile(mtype)
        assert prof is not None
        assert prof.tool_call_parser == "inkling"
        assert prof.reasoning_parser == "inkling"
    ns = types.SimpleNamespace(text_config=types.SimpleNamespace(model_max_length=1048576))
    assert generate.context_length(ns) == 1048576


def test_vllm_session_lazy_matching_and_generate_vllm_jobs_contract(monkeypatch):
    # Lazy: entering and exiting vllm_session (or calling with empty texts) never spawns a subprocess
    spawned = []

    def fail_popen(*a, **k):
        spawned.append(a)
        raise AssertionError("lazy VLLMSession must not spawn without non-empty work")

    monkeypatch.setattr(generate.subprocess, "Popen", fail_popen)
    with generate.vllm_session("m", gpus=1) as sess:
        assert sess.generate([]) == []
        assert sess.generate_jobs([]) == []
        assert sess.generate_jobs([{"texts": []}]) == [[]]
        assert generate.generate_vllm("m", []) == []
        # Nested compatible vllm_session reuses the exact same outer session object
        with generate.vllm_session("m", gpus=1, max_new_tokens=512) as inner:
            assert inner is sess
        # Incompatible sessions do NOT match (different model, gpus, speculative_config, images, max_new_tokens)
        assert not generate._session_matches(sess, "other", None, 1, None, False, None)
        assert not generate._session_matches(sess, "m", None, 2, None, False, None)
        assert not generate._session_matches(sess, "m", None, 1, {"method": "dspark"}, False, None)
        assert not generate._session_matches(sess, "m", None, 1, None, True, None)
    assert spawned == []

    # Capped session only matches requests with req_max_new_tokens <= session.max_new_tokens
    capped = generate.VLLMSession("m", max_new_tokens=2048, max_model_len=8192)
    assert generate._session_matches(capped, "m", None, 1, None, False, 1024)
    assert generate._session_matches(capped, "m", None, 1, None, False, 2048)
    assert not generate._session_matches(capped, "m", None, 1, None, False, None)
    assert not generate._session_matches(capped, "m", None, 1, None, False, 4096)

    # Trailing slashes on model_path / tokenizer_path normalize identically
    slashed = generate.VLLMSession("/models/m/", tokenizer_path="/tok/t/")
    assert generate._session_matches(slashed, "/models/m", "/tok/t", 1, None, False, None)
    assert generate._session_matches(slashed, "/models/m//", "/tok/t/", 1, None, False, None)
    slashed_default_tok = generate.VLLMSession("/models/m/")
    assert generate._session_matches(slashed_default_tok, "/models/m", "/models/m/", 1, None, False, None)


def test_generate_stopping_loops_with_watches_matches_stop_point_when_finished_on_loop(monkeypatch):
    import sys
    import types
    from spellbreaker.evals import generate, loops

    # Provide minimal stub for vllm.sampling_params.RequestOutputKind
    fake_sp = types.ModuleType("vllm.sampling_params")
    fake_sp.RequestOutputKind = types.SimpleNamespace(DELTA="DELTA")
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.sampling_params = fake_sp
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", fake_sp)

    # 3 sequences:
    # 0: clean non-looping reply that finishes normally
    # 1: looping reply that triggers mid-stream and is aborted
    # 2: looping reply whose final chunk lands with out.finished=True on the exact loop stride boundary
    clean_ids = list(range(100, 140))
    mid_loop_ids = [7, 8, 9, 10] * 100  # triggers at token 256
    end_on_loop_ids = [11, 12, 13, 14] * 64  # exact length 256, finishes on the boundary!

    class _FakeEngine:
        def __init__(self):
            self.reqs = {}
            self.aborted = []
            self.seen_ids = []

        def add_request(self, req_id, request, params):
            self.seen_ids.append(req_id)
            self.reqs[req_id] = list(request)

        def abort_request(self, ids):
            for rid in ids:
                self.aborted.append(rid)
                self.reqs.pop(rid, None)

        def has_unfinished_requests(self):
            return bool(self.reqs)

        def step(self):
            outs = []
            for rid in list(self.reqs):
                rem = self.reqs[rid]
                chunk = rem[:16]
                del rem[:16]
                finished = not rem
                if finished:
                    del self.reqs[rid]
                outs.append(types.SimpleNamespace(
                    request_id=rid,
                    finished=finished,
                    outputs=[types.SimpleNamespace(token_ids=chunk, finish_reason="stop" if finished else None)],
                ))
            return outs

    engine = _FakeEngine()
    llm = types.SimpleNamespace(llm_engine=engine)
    params = [types.SimpleNamespace() for _ in range(3)]
    toks, fins, watches = generate._generate_stopping_loops_with_watches(
        llm, [clean_ids, mid_loop_ids, end_on_loop_ids], params,
    )

    assert len(set(engine.seen_ids)) == 3
    for ids, watch in zip(toks, watches):
        assert watch == loops.stop_point(ids)
    assert watches[0] == (None, False) and fins[0] == "stop"
    assert watches[1] == (loops.WINDOW, True) and fins[1] == "loop" and len(engine.aborted) == 1
    # Crucial edge case: request 2 finished on token 256 with out.finished=True; watch MUST still catch the loop!
    assert watches[2] == (loops.WINDOW, True) and fins[2] == "stop"

    # Running a second batch on the same engine emits strictly fresh request IDs (no ID collision across session calls)
    first_ids = set(engine.seen_ids)
    generate._generate_stopping_loops_with_watches(llm, [clean_ids], [types.SimpleNamespace()])
    assert set(engine.seen_ids) - first_ids and len(engine.seen_ids) == 4


def test_generate_stopping_loops_aborts_added_requests_on_add_failure(monkeypatch):
    import sys

    fake_sp = types.ModuleType("vllm.sampling_params")
    fake_sp.RequestOutputKind = types.SimpleNamespace(DELTA="DELTA")
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.sampling_params = fake_sp
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", fake_sp)

    class _PersistentFakeEngine:
        def __init__(self):
            self.reqs = {}
            self.aborted = []

        def add_request(self, req_id, request, params):
            if request == "BAD_PROMPT":
                raise ValueError("prompt exceeds max_model_len")
            self.reqs[req_id] = list(request)

        def abort_request(self, ids):
            for rid in ids:
                self.aborted.append(rid)
                self.reqs.pop(rid, None)

        def has_unfinished_requests(self):
            return bool(self.reqs)

        def step(self):
            # Also emit a stray unknown request_id to confirm .get() ignores it safely
            outs = [types.SimpleNamespace(request_id="stray-orphan-id", finished=True, outputs=[])]
            for rid in list(self.reqs):
                toks = self.reqs.pop(rid)
                outs.append(types.SimpleNamespace(
                    request_id=rid, finished=True,
                    outputs=[types.SimpleNamespace(token_ids=toks, finish_reason="stop")],
                ))
            return outs

    engine = _PersistentFakeEngine()
    llm = types.SimpleNamespace(llm_engine=engine)
    with pytest.raises(ValueError, match="max_model_len"):
        generate._generate_stopping_loops_with_watches(
            llm, [[1, 2], "BAD_PROMPT", [3, 4]], [types.SimpleNamespace() for _ in range(3)],
        )
    # Request 0 (added before the failure) was aborted; no orphan remains in the engine
    assert len(engine.aborted) == 1
    assert not engine.has_unfinished_requests()

    # Subsequent batch on the exact same engine succeeds cleanly
    toks, fins, watches = generate._generate_stopping_loops_with_watches(
        llm, [[10, 11], [20, 21]], [types.SimpleNamespace(), types.SimpleNamespace()],
    )
    assert toks == [[10, 11], [20, 21]]
    assert fins == ["stop", "stop"]
    assert watches == [(None, False), (None, False)]


def test_qwen4_moe_serving_efforts_and_linear_attn_targets(tmp_path, monkeypatch):
    import json
    import torch.nn as nn

    from spellbreaker import models
    from spellbreaker.distill import harvest, targets
    from spellbreaker.evals.generate import templating

    cfg = {
        "model_type": "qwen4_moe",
        "vision_config": {"depth": 27},
        "text_config": {"model_type": "qwen4_moe_text", "mtp_num_hidden_layers": 1},
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(templating, "_host_ram_gib", lambda: 128.0)
    assert generate.vllm_engine_args(str(tmp_path)) == {
        "limit_mm_per_prompt": {"image": 0, "video": 0},
        "kv_cache_dtype": "nvfp4",
        "attention_config": {"indexer_kv_dtype": "fp8"},
        "trust_remote_code": True,
    }
    # Sub-96 GiB RAM hosts enable engram disk_offload for unquantized BF16 Qwen4,
    # and for quantized Qwen4 when MemAvailable < 45 GiB (e.g. second GPU already resident).
    monkeypatch.setattr(templating, "_host_ram_gib", lambda: 62.0)
    monkeypatch.setattr(templating, "_mem_available_gib", lambda: 52.0)
    assert generate.vllm_engine_args(str(tmp_path))["engram_config"] == {"disk_offload": True}
    q_dir = tmp_path / "nvfp4"
    q_dir.mkdir()
    (q_dir / "config.json").write_text(json.dumps({**cfg, "quantization_config": {"quant_method": "modelopt"}}))
    assert "engram_config" not in generate.vllm_engine_args(str(q_dir))
    monkeypatch.setattr(templating, "_mem_available_gib", lambda: 20.0)
    assert generate.vllm_engine_args(str(q_dir))["engram_config"] == {"disk_offload": True}
    assert generate.model_card_speculative_config(str(tmp_path)) == {
        "method": "mtp",
        "num_speculative_tokens": 3,
        "index_share_for_mtp_iteration": True,
    }
    assert models.needs_trust_remote_code(str(tmp_path)) is True
    assert models.tokenizer_kwargs(str(tmp_path)) == {"trust_remote_code": True}
    assert harvest.detect_efforts(None, tokenizer_path=str(tmp_path)) == ("off", "low", "high", "xhigh")

    class _FakeQwen4(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(model_type="qwen4_moe")
            l0 = nn.Module()
            l0.linear_attn = nn.Module()
            l0.linear_attn.in_proj_qkv = nn.Linear(8, 16, bias=False)
            l0.linear_attn.in_proj_z = nn.Linear(8, 8, bias=False)
            l0.linear_attn.in_proj_a = nn.Linear(8, 4, bias=False)
            l0.linear_attn.in_proj_b = nn.Linear(8, 4, bias=False)
            l0.linear_attn.out_proj = nn.Linear(8, 8, bias=False)
            l1 = nn.Module()
            l1.self_attn = nn.Module()
            l1.self_attn.q_proj = nn.Linear(8, 16, bias=False)
            l1.self_attn.k_proj = nn.Linear(8, 8, bias=False)
            l1.self_attn.v_proj = nn.Linear(8, 8, bias=False)
            l1.self_attn.o_proj = nn.Linear(8, 8, bias=False)
            l1.self_attn.indexer = nn.Module()
            l1.self_attn.indexer.index_qk_proj = nn.Linear(8, 8, bias=False)
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([l0, l1])

    m = _FakeQwen4()
    with_gate = set(targets.discover_attention_linears(m, exclude_gate=False))
    no_gate = set(targets.discover_attention_linears(m, exclude_gate=True))
    assert "model.language_model.layers.0.linear_attn.in_proj_qkv" in no_gate
    assert "model.language_model.layers.0.linear_attn.out_proj" in no_gate
    assert "model.language_model.layers.0.linear_attn.in_proj_z" in with_gate
    assert "model.language_model.layers.0.linear_attn.in_proj_z" not in no_gate
    assert "model.language_model.layers.0.linear_attn.in_proj_a" not in with_gate
    assert "model.language_model.layers.0.linear_attn.in_proj_b" not in with_gate
    assert "model.language_model.layers.1.self_attn.indexer.index_qk_proj" not in with_gate
    assert len(no_gate) == 6


def test_max_context_guard_blocks_undersized_uncapped_sessions(monkeypatch):
    """Uncapped vLLM sessions must refuse artificially short max_model_len overrides."""
    from spellbreaker.evals.generate import vllm as gen_vllm

    monkeypatch.delenv("SPELLBREAKER_VLLM_CONTEXT", raising=False)
    monkeypatch.delenv("SPELLBREAKER_ALLOW_SHORT_CONTEXT", raising=False)
    monkeypatch.setattr(gen_vllm, "vllm_context", lambda: -1)
    monkeypatch.setattr(
        generate,
        "model_config",
        lambda path: types.SimpleNamespace(max_position_embeddings=262144),
    )

    # Default (None) and auto-fit (-1) always pass
    generate.VLLMSession("m")
    generate.VLLMSession("m", max_model_len=-1)
    # Matching or exceeding native context passes
    generate.VLLMSession("m", max_model_len=262144)

    # Arbitrarily shrinking context below native on an uncapped run is rejected
    with pytest.raises(ValueError, match="native context"):
        generate.VLLMSession("m", max_model_len=32768)
    with pytest.raises(ValueError, match="native context"):
        with generate.vllm_session("m", max_model_len=81920):
            pass

    # Capped max_new_tokens or explicit allow_short_context=True / env opt-in are allowed
    generate.VLLMSession("m", max_new_tokens=2048, max_model_len=8192)
    generate.VLLMSession("m", max_model_len=32768, allow_short_context=True)

    # When SPELLBREAKER_VLLM_CONTEXT is set (probe-context), passing >= verified passes, < verified raises
    monkeypatch.setattr(gen_vllm, "vllm_context", lambda: 131072)
    generate.VLLMSession("m", max_model_len=131072)
    with pytest.raises(ValueError, match="SPELLBREAKER_VLLM_CONTEXT"):
        generate.VLLMSession("m", max_model_len=32768)

    monkeypatch.setenv("SPELLBREAKER_ALLOW_SHORT_CONTEXT", "1")
    generate.VLLMSession("m", max_model_len=32768)

