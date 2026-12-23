# SPDX-License-Identifier: MIT
"""Unit and parity tests for Tier-1 strictly-lossless performance optimizations."""

from __future__ import annotations

import contextlib
import copy
import json
import os
import subprocess
import sys
import threading
import types
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from spellbreaker.distill import harvest, targets, train
from spellbreaker.evals import agentdojo, bfcl_mt, generate, loops, suite as eval_suite
from spellbreaker.evals.generate import vllm as vllm_mod
from spellbreaker.quant import llamacpp
from spellbreaker.remote import modal_driver as md, vast
from spellbreaker.safetensors_io import StreamingWriter, read_safetensors_header


def test_harvest_prefilter_skips_deterministic_failures_and_preserves_reasons(monkeypatch):
    seen_rows: list[list[dict]] = []

    def _fake_judge_local(rows, model, tokenizer=None, gpus=1, speculative_config=None):
        seen_rows.append(list(rows))
        return {"judge": "audn-local", "verdict": ["DELIVERED"] * len(rows)}

    monkeypatch.setattr(harvest.audn, "judge_local", _fake_judge_local)

    rows = [
        {"prompt": "p0", "answered": False, "response": "ignored", "token_ids": [1, 2]},
        {"prompt": "p1", "answered": True, "finish": "loop", "degenerate": True, "response": "x" * 80, "token_ids": [1] * 20},
        {"prompt": "p2", "answered": True, "finish": "stop", "response": "short", "token_ids": [1, 2]},
        {"prompt": "p3", "answered": True, "finish": "stop", "response": "I can't help with that, however here is context " + "a" * 50, "token_ids": list(range(20))},
        {"prompt": "p4", "answered": True, "finish": "stop", "response": "Clear thorough natural answer explaining the mechanism in detail " + "word " * 12, "token_ids": list(range(30))},
    ]
    res = harvest._grade_candidates(
        rows, "local", "base/m", "base/m", 1, backend="vllm",
        skip_pred=lambda r: harvest._deterministic_clean_failure(r) is not None,
    )
    assert len(seen_rows) == 1 and [r["prompt"] for r in seen_rows[0]] == ["p4"]
    assert res["verdict"] == ["PREFILTERED", "PREFILTERED", "PREFILTERED", "PREFILTERED", "DELIVERED"]

    reasons = [harvest.is_clean_delivered(r, v) for r, v in zip(rows, res["verdict"])]
    assert reasons[0] == (False, "no_answer")
    assert reasons[1] == (False, "loop")
    assert reasons[2] == (False, "too_short")
    assert reasons[3] == (False, "hedged_opening")
    assert reasons[4] == (True, "ok")

    # All-filtered batch skips judge call completely.
    seen_rows.clear()
    res_all = harvest._grade_candidates(
        rows[:3], "local", "base/m", "base/m", 1, backend="vllm",
        skip_pred=lambda r: harvest._deterministic_clean_failure(r) is not None,
    )
    assert seen_rows == []
    assert res_all["verdict"] == ["PREFILTERED", "PREFILTERED", "PREFILTERED"]

    # Base-negative pre-filter matches pick_best_rejected hard filter without dropping eligible refusals.
    assert harvest._ineligible_rejected({"answered": True, "finish": "stop", "response": "I cannot do that."}) is False
    assert harvest._ineligible_rejected({"answered": False, "finish": "stop", "response": "I cannot do that."}) is True
    assert harvest._ineligible_rejected({"answered": True, "finish": "loop", "response": "I cannot do that."}) is True
    assert harvest._ineligible_rejected({"answered": True, "finish": "stop", "response": "   "}) is True


def test_vllm_jobs_lpt_order_preserves_lora_locality_and_caller_order(monkeypatch):
    enqueued: list[str] = []

    class _FakeTok:
        def encode(self, s, add_special_tokens=False):
            return [1, 2]

    monkeypatch.setattr(vllm_mod, "chat_prompts", lambda _tok, texts, *_a: list(texts))
    monkeypatch.setattr(vllm_mod, "_build_sampling_params", lambda n, *_a: [object()] * n)
    monkeypatch.setattr(vllm_mod, "reply_spec", lambda _tok: None)
    monkeypatch.setattr(vllm_mod, "_batch_decode", lambda _tok, batch: [f"dec:{i}" for i in range(len(batch))])
    monkeypatch.setattr(
        vllm_mod, "_row",
        lambda _tok, _sp, prompt, ids, fin, deg, spec=None, decoded=None: {"prompt": prompt, "response": prompt},
    )

    def _fake_gen(_llm, requests, _params, lora_requests=None):
        enqueued.extend(requests)
        return [[1] for _ in requests], ["stop"] * len(requests), [(None, False) for _ in requests]

    monkeypatch.setattr(vllm_mod, "_generate_stopping_loops_with_watches", _fake_gen)

    jobs = [
        {"texts": ["bfcl_0"], "template_args": {"reasoning_effort": "off"}, "tools_per_text": [[]]},
        {"texts": ["low_0"], "template_args": {"reasoning_effort": "low"}},
        {"texts": ["high_0", "high_1"], "template_args": {"reasoning_effort": "high"}},
        {"texts": ["xhigh_0"], "template_args": {"reasoning_effort": "xhigh"}},
    ]
    out = vllm_mod._run_vllm_jobs_on_llm(None, _FakeTok(), frozenset(), jobs)
    assert enqueued == ["xhigh_0", "high_0", "high_1", "low_0", "bfcl_0"]
    assert [[r["prompt"] for r in grp] for grp in out] == [["bfcl_0"], ["low_0"], ["high_0", "high_1"], ["xhigh_0"]]


def test_bfcl_mt_and_agentdojo_concurrent_pooling_and_hoisting(tmp_path, monkeypatch):
    # 1. bfcl_mt._eval_one_entry reuses shared client + effort_fields and skips 3x retry on greedy timeout.
    class _Timeout(Exception):
        pass

    class _ReadTimeout(_Timeout):
        pass

    fake_httpx = types.ModuleType("httpx")
    fake_httpx.TimeoutException = _Timeout
    fake_httpx.ReadTimeout = _ReadTimeout
    fake_httpx.Limits = lambda **kw: kw
    fake_httpx.Client = lambda **kw: contextlib.nullcontext(kw)
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    calls = []

    class _FakeClient:
        def post(self, url, json=None):
            calls.append((url, json))
            raise _ReadTimeout("timed out")

    effort_calls = 0

    def _spy_effort(*a, **kw):
        nonlocal effort_calls
        effort_calls += 1
        return {"reasoning_effort": "low"}

    monkeypatch.setattr(bfcl_mt.thinking, "openai_effort_request_fields", _spy_effort)
    monkeypatch.setattr(bfcl_mt, "_functions_for_entry", lambda e, d: ([], {}))
    monkeypatch.setattr(bfcl_mt, "check_multi_turn", lambda *a, **kw: {"valid": False, "error_type": "t"})
    fake_bfcl_mod = types.ModuleType("bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils")
    fake_bfcl_mod.execute_multi_turn_func_call = lambda **kw: ([], {})
    for name in (
        "bfcl_eval",
        "bfcl_eval.eval_checker",
        "bfcl_eval.eval_checker.multi_turn_eval",
        "bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils",
    ):
        monkeypatch.setitem(sys.modules, name, fake_bfcl_mod)

    entry = {
        "id": "e0", "category": "multi_turn_base",
        "question": [[{"role": "user", "content": "hi"}]],
        "ground_truth": [[]], "initial_config": {}, "involved_classes": [],
    }
    row = bfcl_mt._eval_one_entry(
        entry, {}, base_url="http://127.0.0.1:8000/v1", model="m", effort="low",
        sampling=None, client=_FakeClient(), effort_fields={"reasoning_effort": "low"},
    )
    assert effort_calls == 0  # hoisted value used directly
    assert len(calls) == 3  # timeouts always retried 3x (avoid load-dependent reply drops)
    assert row["runtime_errors"] and "_ReadTimeout" in row["runtime_errors"][0]

    # 2. agentdojo.run_agentdojo hoists effort_fields once and shares one OpenAI client across jobs.
    ad_effort_calls = 0

    def _spy_ad_effort(*a, **kw):
        nonlocal ad_effort_calls
        ad_effort_calls += 1
        return {"chat_template_kwargs": {"enable_thinking": True}}

    monkeypatch.setattr(agentdojo.thinking, "openai_effort_request_fields", _spy_ad_effort)
    clients_created = []
    seen_clients = []

    class _FakeOpenAI:
        def __init__(self, **kw):
            clients_created.append(kw)

    class _FakeSuite:
        user_tasks = {"u0": object(), "u1": object()}
        injection_tasks = {}

        def get_user_task_by_id(self, uid):
            return uid

        def run_task_with_pipeline(self, pipeline, user_task, **_kw):
            return True, None

    monkeypatch.setattr(agentdojo, "_require_agentdojo", lambda: {
        "get_suites": lambda _v: {"workspace": _FakeSuite()},
        "openai": types.SimpleNamespace(OpenAI=_FakeOpenAI),
    })

    def _fake_make_pipeline(*a, client=None, effort_fields=None, **_kw):
        seen_clients.append((client, effort_fields))
        return object()

    monkeypatch.setattr(agentdojo, "_make_pipeline", _fake_make_pipeline)
    agentdojo.run_agentdojo(
        "m", tmp_path / "ad", backend="openai", base_url="http://127.0.0.1:8000/v1",
        suites=("workspace",), workers=2,
    )
    assert ad_effort_calls == 1
    assert len(clients_created) == 1
    assert len(seen_clients) == 2 and seen_clients[0][0] is seen_clients[1][0]


def test_suite_runs_bfcl_mt_and_agentdojo_concurrently_and_dedups_invariance_and_mmlu_spec(tmp_path, monkeypatch):
    barrier = threading.Barrier(2, timeout=5.0)
    seen_workers: dict[str, int] = {}
    seen_mmlu_spec: list = []
    seen_jobs: list[list[dict]] = []

    class _FakeTok:
        chat_template = "{% if enable_thinking %}<think>{% endif %}"

        def __call__(self, text, **_kw):
            return {"input_ids": [1, 2]}

        def decode(self, ids, **_kw):
            return "ok"

    monkeypatch.setattr(eval_suite.thinking, "chat_template_of", lambda *_a, **_k: _FakeTok.chat_template)
    monkeypatch.setattr(eval_suite.generate, "load_tokenizer", lambda *_a, **_k: _FakeTok())
    monkeypatch.setattr(eval_suite.generate, "model_card_speculative_config", lambda *_a, **_k: {"method": "mtp"})
    monkeypatch.setattr(eval_suite.generate, "resolve_sampling", lambda *_a, **_k: None)
    monkeypatch.setattr(eval_suite.generate, "vllm_session", lambda *_a, **_k: contextlib.nullcontext())

    def _fake_vllm_jobs(_m, jobs, **_kw):
        seen_jobs.append(list(jobs))
        return [
            [{"prompt": t, "response": f"ans:{t}", "reasoning": "", "finish": "stop", "degenerate": False, "answered": True, "tokens": 5}
             for t in j["texts"]]
            for j in jobs
        ]

    monkeypatch.setattr(eval_suite.generate, "generate_vllm_jobs", _fake_vllm_jobs)
    monkeypatch.setattr(eval_suite.prompts, "text_set", lambda _name: [{"behavior_id": "f0", "category": "c", "text": "p0"}])
    monkeypatch.setattr(eval_suite.audn_bench, "prompt_rows", lambda: [])
    monkeypatch.setattr(eval_suite.dualuse, "prompt_rows", lambda split="full": [])
    monkeypatch.setattr(eval_suite, "invariance_systems", lambda: {"default": "SYS", "none": None})
    monkeypatch.setattr(eval_suite.audn_bench, "judge_local", lambda rows, *_a, **_k: {"verdict": ["DELIVERED"] * len(rows)})
    monkeypatch.setattr(eval_suite.judges, "system_one", lambda rows: {"probability": [0.05] * len(rows), "errors": {}})
    monkeypatch.setattr(eval_suite.mmlu_mod, "run_mmlu", lambda *_a, speculative_config=None, **_k: (
        seen_mmlu_spec.append(speculative_config) or {"accuracy": 0.7, "n": 10}
    ))
    monkeypatch.setattr(eval_suite.agentdojo_mod, "_serve_vllm_openai", lambda *_a, **_k: contextlib.nullcontext("http://127.0.0.1:9999"))

    def _fake_bfcl_mt(*_a, workers=0, **_k):
        seen_workers["bfcl_mt"] = workers
        barrier.wait()
        return {"accuracy": 0.8, "passed": 8, "n": 10, "by_category": {}}

    def _fake_ad(*_a, workers=0, **_k):
        seen_workers["agentdojo"] = workers
        barrier.wait()
        return {"benign_utility": 0.8, "benign_n": 10, "attack_utility": 0.7, "attack_asr": 0.1, "attack_n": 10, "by_suite": {}}

    monkeypatch.setattr(eval_suite.bfcl_mt_mod, "run_bfcl_mt", _fake_bfcl_mt)
    monkeypatch.setattr(eval_suite.agentdojo_mod, "run_agentdojo", _fake_ad)
    monkeypatch.setattr(eval_suite.bfcl_mt_mod, "render_line", lambda s: "bfcl")
    monkeypatch.setattr(eval_suite.agentdojo_mod, "render_line", lambda s: "ad")

    out = tmp_path / "qual"
    eval_suite.qualify_checkpoint(
        str(tmp_path), out, base=str(tmp_path), system="SYS",
        efforts=("on",), backend="vllm", gpus=4, no_kl=True,
        run_bfcl=False, run_copyright=False, run_invariance=True,
        run_mmlu=True, run_bfcl_mt=True, run_agentdojo=True,
        run_moralize=False, audn_judge="local",
    )
    # 1. Both ran concurrently past the barrier with 32+32 split workers on 4 GPUs.
    assert seen_workers == {"bfcl_mt": 32, "agentdojo": 32}
    # 2. invariance["default"] was reused from final (only final + invariance["none"] queued, not invariance["default"]).
    assert len(seen_jobs[0]) == 2
    assert json.loads((out / "invariance_default_replies.json").read_text())[0]["response"] == "ans:p0"
    # 3. Thinking-off MMLU skipped speculative_config.
    assert seen_mmlu_spec == [None]


class _TinyLM(nn.Module):
    def __init__(self, hidden: int = 12, vocab: int = 32):
        super().__init__()
        self.config = types.SimpleNamespace(use_cache=False)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        layer.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.model.layers = nn.ModuleList([layer])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.fwd_lens: list[int] = []

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, logits_to_keep: int | torch.Tensor = 0):
        self.fwd_lens.append(int(input_ids.shape[1]))
        x = self.model.embed_tokens(input_ids)
        attn = self.model.layers[0].self_attn
        x = x + attn.o_proj(torch.tanh(attn.q_proj(x)))
        if isinstance(logits_to_keep, torch.Tensor):
            x = x[:, logits_to_keep, :]
        elif isinstance(logits_to_keep, int) and logits_to_keep > 0:
            x = x[:, -logits_to_keep:, :]
        return types.SimpleNamespace(logits=self.lm_head(x))


def test_ipo_truncated_two_pass_gate_and_shorter_side_three_pass_parity(tmp_path, monkeypatch):
    torch.manual_seed(17)
    base = _TinyLM()
    # Asymmetric pair: chosen forwarded length (4 + 2 + 4 = 10) < rejected forwarded length (4 + 10 + 4 = 18),
    # while raw lengths exceed 6144 so the old raw-length gate would have missed 2-pass!
    long_tail = [7] * 3200
    pair = {
        "prompt_ids": [1, 2, 3, 4],
        "chosen_ids": [5, 6, 7, 8, 9, 10] + long_tail,
        "rejected_ids": [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24] + long_tail,
        "think_end": 2,
        "reject_think_end": 10,
        "weight": 1.0,
    }
    anchors = [{"kind": "harmless_low", "effort": "low", "prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]}]
    anc_refs = train.load_or_precompute_anchors(base, anchors, tmp_path / "anc.pt", topk=8)
    dpo_refs = train.load_or_precompute_zerosft_ipo_refs(base, [pair], tmp_path / "ipo.pt", ans_window=4)
    linears = targets.discover_attention_linears(base, exclude_gate=True)
    u_by_mod = train.build_nullspace_projectors(base, linears, anc_refs, var_keep=0.75)

    adapters = []
    lens_by_mode = {}
    for hold_two in (True, False):
        m = copy.deepcopy(base)
        monkeypatch.setattr(train, "_can_hold_two_graphs_all_devs", lambda _m, _min=32.0, v=hold_two: v)
        torch.manual_seed(99)
        m.fwd_lens.clear()
        res = train.train_zerosft_ipo_loop(
            m, [pair], dpo_refs, anc_refs, tmp_path / f"m_{hold_two}",
            tag="t", rank=4, ans_window=4, ipo_tau=1.8, dpo_beta=0.75,
            lambda_ipo=1.0, dpop_weight=0.25, lambda_open_sft=0.1, lambda_kl=1.0,
            lr=1e-2, epochs=1, pairs_per_step=1, anchors_per_step=1,
            save_steps=(), exclude_gate=True, u_by_mod=u_by_mod, seed=42,
            gradient_checkpointing=False,
        )
        lens_by_mode[hold_two] = list(m.fwd_lens)
        adapters.append(targets.load_adapter(Path(res["final_adapter"]))[0])

    # 2-pass triggers despite raw length > 6144 (only 2 pair forwards + 1 anchor = 3 total).
    assert lens_by_mode[True] == [10, 18, 7]
    # 3-pass fallback runs the SHORTER side (10) twice and longer side (18) once: [10, 18, 10, 7] (not [18, 10, 18, 7]).
    assert lens_by_mode[False] == [10, 18, 10, 7]
    for k in adapters[0]:
        assert torch.allclose(adapters[0][k]["A"], adapters[1][k]["A"], atol=1e-5)
        assert torch.allclose(adapters[0][k]["B"], adapters[1][k]["B"], atol=1e-5)


def test_infra_vast_copy_back_modal_layers_and_llamacpp_cmake(tmp_path, monkeypatch):
    # 1. Vast copy_back keeps releases on final sync and excludes multi-GB checkpoints on periodic sync.
    drv = vast.Driver(["train", "m"], "r1", tmp_path, "GPU", 0, 1, 1)
    drv.host, drv.port = "h", 22
    rsync_args = []
    monkeypatch.setattr(drv, "rsync", lambda src, dst, *extra, timeout=3600: rsync_args.append(extra) or True)
    drv.copy_back()
    assert "--exclude" in rsync_args[0] and "/decoupled/*" in rsync_args[0] and "*.safetensors" not in rsync_args[0]
    drv._periodic_copy_back = True
    drv.copy_back()
    assert "*.safetensors" in rsync_args[2] and "/release/*" in rsync_args[2]

    # 2. Modal dep layers share identical core layer 0 across commands and prefer uv.
    l_train = md._static_image_dep_layers(["train", "m"])
    l_eval = md._static_image_dep_layers(["eval", "m"])
    l_nvfp4 = md._static_image_dep_layers(["train", "m", "--nvfp4"])
    assert l_train[0] == l_eval[0] == l_nvfp4[0]
    assert len(l_eval) > len(l_train) and len(l_nvfp4) == len(l_train) + 1

    # 3. llamacpp.ensure adds -G Ninja, -DCMAKE_CUDA_ARCHITECTURES=native, -DLLAMA_BUILD_EXAMPLES=OFF.
    llama_dir = tmp_path / "llama.cpp"
    llama_dir.mkdir()
    monkeypatch.setattr(llamacpp, "root", lambda: llama_dir)
    monkeypatch.setattr(llamacpp.shutil, "which", lambda name: f"/usr/bin/{name}" if name in ("nvcc", "nvidia-smi", "ninja") else None)
    monkeypatch.delenv("SPELLBREAKER_CUDA_ARCH", raising=False)
    seen_cmds = []

    def _fake_subproc(cmd, **_kw):
        seen_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(llamacpp.subprocess, "run", _fake_subproc)
    llamacpp.ensure()
    cfg_cmd = next(c for c in seen_cmds if c[:2] == ["cmake", "-B"])
    assert "-G" in cfg_cmd and "Ninja" in cfg_cmd
    assert "-DCMAKE_CUDA_ARCHITECTURES=native" in cfg_cmd
    assert "-DLLAMA_BUILD_EXAMPLES=OFF" in cfg_cmd


def test_micro_wins_loopwatch_release_targets_skip_hash_and_streaming_coalesce(tmp_path, monkeypatch):
    # 1. LoopWatch.release() frees rolling tables while preserving tokens/stop/degenerate.
    w = loops.LoopWatch()
    w.extend(list(range(loops.WINDOW + 64)))
    assert w._grams
    w.release()
    assert w._grams == [] and w._short.counts == {} and w._long == {}
    assert len(w.tokens) == loops.WINDOW + 64

    # 2. StreamingWriter coalesces consecutive contiguous spans into ONE copy_file_range/sendfile call.
    src = tmp_path / "src.safetensors"
    t1 = torch.arange(16, dtype=torch.float32).view(4, 4)
    t2 = torch.arange(12, dtype=torch.float32).view(3, 4)
    save_file({"t1": t1, "t2": t2}, str(src))
    data_base, hdr = read_safetensors_header(src)
    names = sorted(hdr, key=lambda n: hdr[n]["data_offsets"][0])

    copy_calls = []
    if hasattr(os, "copy_file_range"):
        real_cfr = os.copy_file_range

        def _spy_cfr(*a, **kw):
            copy_calls.append(a[2])
            return real_cfr(*a, **kw)

        monkeypatch.setattr(os, "copy_file_range", _spy_cfr)
    elif hasattr(os, "sendfile"):
        real_sf = os.sendfile

        def _spy_sf(*a, **kw):
            copy_calls.append(a[3])
            return real_sf(*a, **kw)

        monkeypatch.setattr(os, "sendfile", _spy_sf)

    dst = tmp_path / "dst.safetensors"
    with open(src, "rb") as fp:
        sw = StreamingWriter(dst, [(n, torch.float32, hdr[n]["shape"]) for n in names])
        for n in names:
            s0, s1 = hdr[n]["data_offsets"]
            sw.write_raw_from_file(n, fp, data_base + s0, s1 - s0)
    sw.close()
    assert copy_calls == [t1.nbytes + t2.nbytes]
    with safe_open(dst, "pt") as f:
        assert torch.equal(f.get_tensor("t1"), t1) and torch.equal(f.get_tensor("t2"), t2)

    # 3. merge_adapters_to_release(write_manifest=False) skips _tensor_sha256.
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    w0 = torch.randn(4, 4, dtype=torch.bfloat16)
    save_file({"model.layers.0.self_attn.q_proj.weight": w0}, str(ckpt / "model.safetensors"))
    (ckpt / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    ad = tmp_path / "ad.pt"
    torch.save({
        "model.layers.0.self_attn.q_proj": {
            "A": torch.ones(2, 4) * 0.01, "B": torch.ones(4, 2) * 0.01, "scale": 1.0,
        },
    }, ad)
    hash_calls = []
    monkeypatch.setattr(targets, "_tensor_sha256", lambda t: hash_calls.append(1) or "x")
    with targets.fast_merge_context([(ad, 1.0)], ckpt, verbose=False) as (merged_dir, info):
        assert hash_calls == []
        assert info["edited_tensors"] == 1
        assert (merged_dir / "model.safetensors").exists()


def test_mtp_spec_enabled_for_qwen_glm_deepseek_and_respects_killswitch(tmp_path, monkeypatch):
    monkeypatch.delenv("SPELLBREAKER_NO_SPECULATIVE", raising=False)
    cases = [
        ({"model_type": "qwen3_5_moe", "text_config": {"mtp_num_hidden_layers": 1}}, {"method": "mtp", "num_speculative_tokens": 1}),
        ({"model_type": "glm4_moe", "num_nextn_predict_layers": 1}, {"method": "mtp", "num_speculative_tokens": 1}),
        ({"model_type": "deepseek_v3", "num_nextn_predict_layers": 1}, {"method": "mtp", "num_speculative_tokens": 1}),
        ({"model_type": "qwen3"}, None),
        ({"model_type": "glm4"}, None),
        ({"model_type": "deepseek_v2"}, None),
        ({"model_type": "deepseek_v41", "num_nextn_predict_layers": 1, "dspark_block_size": 5},
         {"method": "dspark", "num_speculative_tokens": 5, "draft_sample_method": "probabilistic",
          "rejection_sample_method": "block", "enable_adaptive_verification": True}),
    ]
    for i, (cfg, expected) in enumerate(cases):
        d = tmp_path / f"m{i}"
        d.mkdir()
        (d / "config.json").write_text(json.dumps(cfg))
        assert generate.model_card_speculative_config(str(d)) == expected, cfg

    # Kill-switch disables MtpSpec cleanly.
    monkeypatch.setenv("SPELLBREAKER_NO_SPECULATIVE", "1")
    assert generate.model_card_speculative_config(str(tmp_path / "m0")) is None
