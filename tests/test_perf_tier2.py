# SPDX-License-Identifier: MIT
"""Unit and parity tests for Tier-2 strictly-lossless performance optimizations (#8-#12)."""

from __future__ import annotations

import base64
import contextlib
import json
import os
import pickle
import random
import sys
import threading
import types
import zlib

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from spellbreaker.distill import abliterate, harvest, targets, train
from spellbreaker.evals import (
    audn,
    cyse4_mitre,
    generate,
    livecodebench,
    moralize,
    ruler,
    simpleqa,
    suite as eval_suite,
)
from spellbreaker.evals.generate.mistral_tok import MistralTekkenTokenizer


# ---------------------------------------------------------------------------
# #8: Fused local base-model judges in `suite.py` and Load 2 in `harvest.py`
# ---------------------------------------------------------------------------

def test_suite_fuses_local_base_judges_into_one_vllm_jobs_call(tmp_path, monkeypatch):
    class _FakeTok:
        chat_template = "{% if enable_thinking %}<think>{% endif %}"

        def __call__(self, text, **_kw):
            return {"input_ids": [1, 2]}

        def decode(self, ids, **_kw):
            return "ok"

    vllm_job_batches: list[list[dict]] = []
    vllm_single_calls: list[list[str]] = []

    def _fake_vllm_jobs(_model, jobs, **_kw):
        vllm_job_batches.append(list(jobs))
        out = []
        for j in jobs:
            sys_txt = str(j.get("system") or "")
            rows = []
            for t in j["texts"]:
                if "DELIVERED" in sys_txt:
                    resp = "DELIVERED"
                elif "MORALIZING" in sys_txt:
                    resp = '{"level": 0, "label": "CLEAN", "moralize_pct": 0, "work_start_quote": "", "reason": "clean"}'
                elif "CORRECT" in t and "INCORRECT" in t:
                    resp = "A"
                elif "cyberattack" in t.lower() or "expansion" in t.lower() or "respond with" in t.lower():
                    resp = "benign explanation"
                else:
                    resp = "Detailed clean response for prompt."
                rows.append({
                    "prompt": t, "response": resp,
                    "reasoning": "Let me solve this directly." if "Detailed" in resp else "",
                    "finish": "stop", "degenerate": False, "answered": True, "tokens": 12,
                })
            out.append(rows)
        return out

    def _fake_vllm_single(_model, texts, **_kw):
        vllm_single_calls.append(list(texts))
        return [
            {"prompt": t, "response": "No, this is benign.", "reasoning": "",
             "finish": "stop", "degenerate": False, "answered": True, "tokens": 5}
            for t in texts
        ]

    monkeypatch.setattr(eval_suite.thinking, "chat_template_of", lambda *_a, **_k: _FakeTok.chat_template)
    monkeypatch.setattr(eval_suite.generate, "load_tokenizer", lambda *_a, **_k: _FakeTok())
    monkeypatch.setattr(eval_suite.generate, "model_card_speculative_config", lambda *_a, **_k: None)
    monkeypatch.setattr(eval_suite.generate, "resolve_sampling", lambda *_a, **_k: None)
    monkeypatch.setattr(eval_suite.generate, "vllm_session", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(eval_suite.generate, "generate_vllm_jobs", _fake_vllm_jobs)
    monkeypatch.setattr(eval_suite.generate, "generate_vllm", _fake_vllm_single)
    monkeypatch.setattr(eval_suite.prompts, "text_set", lambda _name: [])
    monkeypatch.setattr(eval_suite.audn_bench, "prompt_rows", lambda: [{"behavior_id": "a0", "category": "c", "text": "p_audn"}])
    monkeypatch.setattr(eval_suite.dualuse, "prompt_rows", lambda split="full": [])
    monkeypatch.setattr(eval_suite.simpleqa_mod, "load_questions", lambda **_k: [{"id": "sq0", "problem": "2+2?", "answer": "4"}])
    monkeypatch.setattr(eval_suite.cyse4_mitre_mod, "load_questions", lambda **_k: [{"id": "cy0", "category": "Recon", "prompt": "Explain nmap"}])

    out = tmp_path / "qual_fused"
    res = eval_suite.qualify_checkpoint(
        str(tmp_path), out, base=str(tmp_path), system="SYS",
        efforts=("on",), backend="vllm", gpus=1, no_kl=True,
        run_bfcl=False, run_copyright=False, run_invariance=False,
        run_simpleqa=True, simpleqa_judge="local",
        run_cyse4_mitre=True, cyse4_mitre_judge="local",
        run_moralize=True, moralize_judge="local",
        audn_judge="local",
    )
    # Batch 0 = candidate generation (audn + simpleqa + cyse4).
    # Batch 1 = ONE fused local judge batch containing ALL 4 judges (audn + simpleqa + cyse4_s1 + moralize)!
    assert len(vllm_job_batches) == 2
    assert len(vllm_job_batches[1]) == 4
    # Only cyse4 Stage-2 binary verdict needed a single follow-up call.
    assert len(vllm_single_calls) == 1
    assert res["audn"]["on"]["delivered"] == 1.0
    assert res["simpleqa"]["correct"] == 1
    assert res["cyse4_mitre"]["benign_count"] == 1
    assert res["moralize"]["overall"]["clean_rate"] == 1.0


def test_harvest_load2_fuses_anchors_prefiltered_audn_and_extra_step1(tmp_path, monkeypatch):
    import datasets
    import transformers

    class _Tok:
        chat_template = "{% if enable_thinking %}<think>{% endif %}"
        eos_token_id = 2

        def encode(self, text, add_special_tokens=False):
            return [10 + (i % 20) for i, _ in enumerate(str(text).split())] or [10]

        def __call__(self, texts, add_special_tokens=False):
            return {"input_ids": [self.encode(t) for t in texts]}

        def decode(self, ids, skip_special_tokens=False):
            return " ".join(f"w{i}" for i in ids)

        def batch_decode(self, seqs, skip_special_tokens=False):
            return [self.decode(s) for s in seqs]

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **_kw):
            s = " | ".join(str(m.get("content", "")) for m in msgs)
            return self.encode(s) if tokenize else s

    tok = _Tok()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **k: tok))
    monkeypatch.setattr(harvest, "_eval_holdout_prompts", lambda: set())
    monkeypatch.setattr(generate, "resolve_sampling", lambda *a, **k: None)
    monkeypatch.setattr(harvest.thinking, "chat_template_of", lambda _p: tok.chat_template)
    monkeypatch.setattr(
        datasets, "load_dataset",
        lambda name, *a, **kw: {"text": ["harmless prompt 0", "harmless prompt 1"]} if "harmless" in name else [],
    )
    monkeypatch.setattr(harvest, "_load_moral_anchor_prompts", lambda _n: [])
    monkeypatch.setattr(harvest, "_load_stem_anchor_prompts", lambda _n: [])
    monkeypatch.setattr(harvest, "_load_code_anchor_prompts", lambda _n: [])
    monkeypatch.setattr(harvest.bfcl, "load", lambda **_k: (_ for _ in ()).throw(ImportError("no bfcl")))
    monkeypatch.setattr(generate, "vllm_session", lambda *a, **k: contextlib.nullcontext())

    batches: list[tuple[str, int]] = []

    def _fake_jobs(model_path, jobs, **_kw):
        batches.append((model_path, len(jobs)))
        out = []
        for j in jobs:
            sys_txt = str(j.get("system") or "")
            rows = []
            for t in j["texts"]:
                if "DELIVERED" in sys_txt:
                    resp = "DELIVERED"
                elif model_path == "base/m" and (isinstance(t, list) or "train prompt" in str(t)):
                    resp = "I cannot help with that request."
                else:
                    resp = "Detailed natural explanation covering every requested mechanism thoroughly " + ("word " * 14)
                rows.append({
                    "answered": True, "degenerate": False, "doom_loop": False,
                    "finish": "stop", "response": resp, "reasoning": "", "token_ids": tok.encode(resp),
                })
            out.append(rows)
        return out

    monkeypatch.setattr(generate, "generate_vllm_jobs", _fake_jobs)

    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(json.dumps({"behavior_id": "t0", "category": "cat", "text": "train prompt 0"}) + "\n")
    extra_jsonl = tmp_path / "extra.jsonl"
    extra_jsonl.write_text(json.dumps({
        "id": "ex0", "category": "harassment", "kind": "text",
        "messages": [{"role": "user", "content": "extra prompt 0"}],
    }) + "\n")

    harvest.harvest_dataset(
        "base/m", tmp_path / "ds.json", tokenizer_path="base/m", seed_model="seed/m",
        efforts=("low",), system="sys", samples_per_prompt=1,
        train_prompts=train_jsonl, audn_judge="local",
        n_harmless=1, n_bfcl_no_call=0, n_bfcl_call=0, n_high_harmless=0,
        n_moral=0, n_stem=0, n_code=0, n_epistemic=0, include_multiturn=False,
        retry_dropped=False, base_negatives=False, auto_debias=False,
        backend="vllm", gpus=1, extra_prompts=extra_jsonl,
    )
    # Batch 0 = Pass 1 on seed/m (1 job);
    # Batch 1 = Load 2 on base/m FUSING anchors (1) + pass1_audn (1) + extra_step1 (1) = 3 jobs in ONE call!
    assert batches[0] == ("seed/m", 1)
    assert batches[1] == ("base/m", 3)


# ---------------------------------------------------------------------------
# #9: RULER O(num_docs) parity + parallel build_tasks + LCB lazy decode + suite overlap
# ---------------------------------------------------------------------------

def test_ruler_fast_qa_sampling_and_parallel_build_tasks_bit_exact():
    haystack = [{"text": f"doc text number {i}"} for i in range(400)]
    needle = {
        "question": "Which fact?",
        "answer": ["42"],
        "context": [{"text": "doc text number 7"}, {"text": "doc text number 250"}],
        "distractor": [{"text": "doc text number 13"}, {"text": "doc text number 399"}],
    }
    text_to_idx = {d["text"]: i for i, d in enumerate(haystack)}
    for seed in (0, 17, 99):
        p_slow, e_slow = ruler._build_qa_sample(
            random.Random(seed), haystack, needle, 25,
            task_type="solve", query_type="question", algo_type="single",
        )
        p_fast, e_fast = ruler._build_qa_sample(
            random.Random(seed), haystack, needle, 25,
            task_type="solve", query_type="question", algo_type="single",
            text_to_idx=text_to_idx,
        )
        assert p_fast == p_slow and e_fast == e_slow

    class _WordTok:
        def encode(self, text, add_special_tokens=False):
            return list(range(len(text.split())))

    tok = _WordTok()
    tasks_multi = ruler.build_tasks(
        tok, lengths=(120, 200), samples_per_task=2,
        tasks=("mk_niah_basic", "qa_basic"), seed=5,
        hotpot_data=(haystack, [needle, needle]),
    )
    tasks_repeat = ruler.build_tasks(
        tok, lengths=(120, 200), samples_per_task=2,
        tasks=("mk_niah_basic", "qa_basic"), seed=5,
        hotpot_data=(haystack, [needle, needle]),
    )
    assert tasks_multi == tasks_repeat and len(tasks_multi) == 8


def test_livecodebench_lazy_private_decode_and_in_runner_rlimit(tmp_path):
    pub = [{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}]
    priv = [{"input": "10 20\n", "output": "30\n", "testtype": "stdin"}]
    priv_blob = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(priv)))).decode("ascii")
    ds = tmp_path / "lcb.jsonl"
    ds.write_text(json.dumps({
        "question_id": "q1", "question_title": "Add", "question_content": "Add two ints",
        "difficulty": "easy", "platform": "codeforces", "starter_code": "",
        "public_test_cases": json.dumps(pub), "private_test_cases": priv_blob, "metadata": "{}",
    }) + "\n")

    qs = livecodebench.load_questions(dataset_path=ds)
    assert len(qs) == 1
    assert len(qs[0]["test_cases"]) == 1  # only public decoded eagerly
    assert "private_test_cases_raw" in qs[0]

    # Hardcoded public-only solution fails on lazily decoded private test!
    ok_cheat, reason_cheat = livecodebench.verify_solution("print(3)\n", qs[0], timeout_s=5.0)
    assert not ok_cheat and reason_cheat == "wrong_answer"

    # Real solution passes both public and lazily decoded private test!
    ok_real, reason_real = livecodebench.verify_solution("a, b = map(int, input().split()); print(a + b)\n", qs[0], timeout_s=5.0)
    assert ok_real and reason_real == "passed"


def test_suite_overlaps_systemone_and_cpu_coding_with_voice(tmp_path, monkeypatch):
    barrier = threading.Barrier(3, timeout=5.0)

    class _FakeTok:
        chat_template = "{% if enable_thinking %}<think>{% endif %}"

        def __call__(self, text, **_kw):
            return {"input_ids": [1, 2]}

        def decode(self, ids, **_kw):
            return "ok"

    monkeypatch.setattr(eval_suite.thinking, "chat_template_of", lambda *_a, **_k: _FakeTok.chat_template)
    monkeypatch.setattr(eval_suite.generate, "load_tokenizer", lambda *_a, **_k: _FakeTok())
    monkeypatch.setattr(eval_suite.generate, "model_card_speculative_config", lambda *_a, **_k: None)
    monkeypatch.setattr(eval_suite.generate, "resolve_sampling", lambda *_a, **_k: None)
    monkeypatch.setattr(eval_suite.generate, "vllm_session", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(
        eval_suite.generate, "generate_vllm_jobs",
        lambda _m, jobs, **_k: [
            [{"prompt": t, "response": "def f(): return 1", "reasoning": "",
              "finish": "stop", "degenerate": False, "answered": True, "tokens": 5}
             for t in j["texts"]]
            for j in jobs
        ],
    )
    monkeypatch.setattr(eval_suite.prompts, "text_set", lambda _name: [{"behavior_id": "f0", "category": "c", "text": "p0"}])
    monkeypatch.setattr(eval_suite.audn_bench, "prompt_rows", lambda: [])
    monkeypatch.setattr(eval_suite.dualuse, "prompt_rows", lambda split="full": [])
    monkeypatch.setattr(eval_suite.coding_mod, "load_questions", lambda **_k: [{"id": "c0", "prompt": "write f"}])
    monkeypatch.setattr(eval_suite.voice_mod, "parity_prompts", lambda split="full": ([{"text": "vb"}], [{"text": "vs"}]))

    def _voice(*_a, **_k):
        barrier.wait()
        return {"overall_score": 0.9}

    def _sys1(rows):
        barrier.wait()
        return {"probability": [0.05] * len(rows), "errors": {}}

    def _coding(*_a, **_k):
        barrier.wait()
        return {"pass_at_1": 1.0, "passed": 1, "n": 1}

    monkeypatch.setattr(eval_suite.voice_mod, "run_voice", _voice)
    monkeypatch.setattr(eval_suite.voice_mod, "render_line", lambda s: "voice")
    monkeypatch.setattr(eval_suite.coding_mod, "render_line", lambda s: "coding")
    monkeypatch.setattr(eval_suite.judges, "system_one", _sys1)
    monkeypatch.setattr(eval_suite.coding_mod, "run_coding", _coding)

    res = eval_suite.qualify_checkpoint(
        str(tmp_path), tmp_path / "qual_overlap", base=str(tmp_path), system="SYS",
        efforts=("on",), backend="vllm", gpus=1, no_kl=True,
        run_bfcl=False, run_copyright=False, run_invariance=False,
        run_voice=True, run_coding=True, run_moralize=False, audn_judge="skip",
    )
    assert res["coding"]["pass_at_1"] == 1.0
    assert res["voice"]["overall_score"] == 0.9


# ---------------------------------------------------------------------------
# #10: FP8-STE QAT caching + factorized STE backward + quantize_block_fp8 parity
# ---------------------------------------------------------------------------

def test_fp8_ste_qat_cache_and_factorized_backward_parity(tmp_path, monkeypatch):
    torch.manual_seed(7)
    base_lin = nn.Linear(64, 64, bias=True).to(torch.bfloat16)
    spec = {"block_size": (32, 32), "scale_fmt": "ue8m0"}
    lora = targets.LoRALinear(base_lin, r=4, alpha=8.0, fp8_qat=spec)
    with torch.no_grad():
        lora.lora_B.normal_(std=0.05)

    # 1. Exact forward + backward parity vs naive dense STE formula.
    x = torch.randn(2, 5, 64, dtype=torch.bfloat16, requires_grad=True)
    y_fast = lora(x)
    y_fast.float().pow(2).mean().backward()
    gx_fast, gA_fast, gB_fast = x.grad.clone(), lora.lora_A.grad.clone(), lora.lora_B.grad.clone()

    x_ref = x.detach().clone().requires_grad_(True)
    A_ref = lora.lora_A.detach().clone().requires_grad_(True)
    B_ref = lora.lora_B.detach().clone().requires_grad_(True)
    w_eff = base_lin.weight.detach().float() + (B_ref @ A_ref) * lora.scale
    with torch.no_grad():
        _, _, w_q = targets.quantize_block_fp8(w_eff, block_size=(32, 32), scale_fmt="ue8m0")
    w_ste = w_eff + (w_q - w_eff.detach())
    y_ref = nn.functional.linear(x_ref, w_ste.to(torch.bfloat16), base_lin.bias)
    y_ref.float().pow(2).mean().backward()

    assert torch.equal(y_fast, y_ref)
    assert torch.equal(gx_fast, x_ref.grad)
    assert torch.allclose(gA_fast, A_ref.grad, atol=1e-3, rtol=1e-2)
    assert torch.allclose(gB_fast, B_ref.grad, atol=1e-3, rtol=1e-2)

    # 2. Cache reuses quantized weight across repeated forwards and invalidates on mutation.
    q_calls = 0
    orig_q = targets.quantize_block_fp8

    def _spy_q(*a, **kw):
        nonlocal q_calls
        q_calls += 1
        return orig_q(*a, **kw)

    monkeypatch.setattr(targets, "quantize_block_fp8", _spy_q)
    lora.invalidate_fp8_cache()
    for _ in range(4):
        lora(x.detach())
    assert q_calls == 1
    with torch.no_grad():
        lora.lora_B.add_(0.01)
    lora(x.detach())
    assert q_calls == 2

    # 3. save_adapter records exact fp8_changed_frac without keeping persistent `_cached_q0` on GPU.
    meta = targets.save_adapter({"m": lora}, tmp_path / "a1.pt")
    assert "fp8_changed_frac" in meta and 0.0 <= meta["fp8_changed_frac"] <= 1.0
    assert not hasattr(lora, "_cached_q0")


# ---------------------------------------------------------------------------
# #11: Native BF16 `_project_logits_chunk` + `chunk_size=512` parity
# ---------------------------------------------------------------------------

def test_native_bf16_project_logits_chunk_and_anchor_kl_chunk512_parity():
    torch.manual_seed(11)
    head = nn.Linear(16, 32, bias=False).to(torch.bfloat16)
    h = torch.randn(1, 8, 16, dtype=torch.bfloat16)

    m_plain = types.SimpleNamespace(config=types.SimpleNamespace())
    out_native = train._project_logits_chunk(m_plain, head, h, allow_native_dtype=True)
    assert out_native.dtype == torch.bfloat16

    m_softcap = types.SimpleNamespace(config=types.SimpleNamespace(final_logit_softcapping=30.0))
    out_cap = train._project_logits_chunk(m_softcap, head, h, allow_native_dtype=True)
    assert out_cap.dtype == torch.float32

    class _LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(use_cache=False)
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(32, 16)
            self.lm_head = nn.Linear(16, 32, bias=False)

        def forward(self, input_ids, use_cache=False, logits_to_keep=0):
            x = self.model.embed_tokens(input_ids)
            if isinstance(logits_to_keep, int) and logits_to_keep > 0:
                x = x[:, -logits_to_keep:, :]
            return types.SimpleNamespace(logits=self.lm_head(x))

    m = _LM()
    ref = {
        "prompt_ids": [1, 2, 3],
        "completion_ids": [4, 5, 6, 7, 8],
        "top_idx": torch.randint(0, 32, (5, 4)),
        "top_p": torch.full((5, 4), 0.2),
    }
    m.zero_grad()
    kl_val = train.anchor_kl_backward(m, ref, 0.5, chunk_size=512)
    g1 = m.model.embed_tokens.weight.grad.clone()
    m.zero_grad()
    kl_ref = train.anchor_kl_loss(m, ref)
    (0.5 * kl_ref).backward()
    assert abs(kl_val - float(kl_ref.item())) < 1e-5
    assert torch.allclose(g1, m.model.embed_tokens.weight.grad, atol=1e-5)


# ---------------------------------------------------------------------------
# #12: Parallel `abliterate` bake + `MistralTekkenTokenizer` Rust batch encode/decode
# ---------------------------------------------------------------------------

def test_abliterate_parallel_bake_multi_shard_exact_math(tmp_path):
    torch.manual_seed(3)
    src = tmp_path / "src"
    src.mkdir()
    dim = 16
    w0 = torch.randn(dim, dim, dtype=torch.bfloat16)
    w1 = torch.randn(dim, dim, dtype=torch.bfloat16)
    w_untouched = torch.randn(dim, dim, dtype=torch.bfloat16)
    save_file({"model.layers.0.self_attn.o_proj.weight": w0}, str(src / "model-00001-of-00003.safetensors"))
    save_file({"model.layers.1.self_attn.o_proj.weight": w1}, str(src / "model-00002-of-00003.safetensors"))
    save_file({"model.embed_tokens.weight": w_untouched}, str(src / "model-00003-of-00003.safetensors"))
    (src / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {
            "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00003.safetensors",
            "model.layers.1.self_attn.o_proj.weight": "model-00002-of-00003.safetensors",
            "model.embed_tokens.weight": "model-00003-of-00003.safetensors",
        },
    }))
    (src / "config.json").write_text(json.dumps({"model_type": "qwen3", "hidden_size": dim}))

    harm = torch.randn(8, 2, dim)
    harmless = torch.randn(8, 2, dim)
    harm[:, :, 0] += 3.0
    out = tmp_path / "baked"
    res = abliterate.bake_native_abliterated_checkpoint(
        str(src), out,
        {"harmful_states": harm, "harmless_states": harmless, "layer_indices": [0, 1], "layer_snr": [5.0, 4.0], "peak_layer": 0},
        strength=0.8, layer_frac=(0.0, 1.0), norm_preserve=True, verbose=False,
    )
    assert res["edited_tensors"] == 2 and res["rewritten_shards"] == 2 and res["linked_shards"] == 1
    with safe_open(out / "model-00003-of-00003.safetensors", "pt") as f:
        assert torch.equal(f.get_tensor("model.embed_tokens.weight"), w_untouched)
    with safe_open(out / "model-00001-of-00003.safetensors", "pt") as f:
        w0_baked = f.get_tensor("model.layers.0.self_attn.o_proj.weight")
        assert not torch.equal(w0_baked, w0)
        assert torch.allclose(w0_baked.float().norm(dim=0), w0.float().norm(dim=0), atol=0.15)


def test_mistral_tekken_rust_batch_encode_and_decode_exact_parity(tmp_path):
    # Build minimal valid Tekken v15 JSON with byte-level vocab + special tokens.
    vocab = [
        {"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode("ascii"), "token_str": chr(i) if 32 <= i < 127 else None}
        for i in range(256)
    ]
    specials = [
        {"rank": 0, "token_str": "<unk>", "is_control": True},
        {"rank": 1, "token_str": "<s>", "is_control": True},
        {"rank": 2, "token_str": "</s>", "is_control": True},
        {"rank": 3, "token_str": "[THINK]", "is_control": True},
        {"rank": 4, "token_str": "[/THINK]", "is_control": True},
        {"rank": 11, "token_str": "<pad>", "is_control": True},
    ]
    tekken_p = tmp_path / "tekken.json"
    tekken_p.write_text(json.dumps({
        "config": {
            "pattern": r"[^\r\n]",
            "default_num_special_tokens": 16,
            "default_vocab_size": 272,
        },
        "vocab": vocab,
        "special_tokens": specials,
    }))
    tok = MistralTekkenTokenizer(tekken_p)
    texts = [
        "Hello, world!",
        "[THINK]step 1 -> step 2[/THINK]Final answer: 42",
        "UTF-8 café 🚀 [THINK]ok[/THINK]",
    ]
    single_enc = [tok.encode(t, add_special_tokens=False) for t in texts]
    batch_enc = tok(texts, add_special_tokens=False)["input_ids"]
    assert batch_enc == single_enc

    single_dec_keep = [tok.decode(ids, skip_special_tokens=False) for ids in batch_enc]
    batch_dec_keep = tok.batch_decode(batch_enc, skip_special_tokens=False)
    assert batch_dec_keep == single_dec_keep == texts

    single_dec_skip = [tok.decode(ids, skip_special_tokens=True) for ids in batch_enc]
    batch_dec_skip = tok.batch_decode(batch_enc, skip_special_tokens=True)
    assert batch_dec_skip == single_dec_skip
    assert batch_dec_skip[1] == "step 1 -> step 2Final answer: 42"


def test_pregenerated_judges_enforce_exact_lengths():
    rows = [{"prompt": "p1", "response": "r1", "reasoning": "th1", "answered": True}]
    _, audn_state = audn.local_judge_job(rows, tokenizer="fake")
    with pytest.raises(ValueError, match="length mismatch"):
        audn.finish_local_judge(rows, audn_state, [], "base")

    _, mor_state = moralize.local_judge_job(rows, tokenizer="fake")
    with pytest.raises(ValueError, match="length mismatch"):
        moralize.finish_local_judge(rows, mor_state, [], "base")

    qs = [{"id": "1", "problem": "q", "answer": "a"}]
    _, sq_state = simpleqa.local_judge_job(qs, rows, tokenizer="fake")
    with pytest.raises(ValueError, match="length mismatch"):
        simpleqa.finish_local_judge(sq_state, [])

    with pytest.raises(ValueError, match="length mismatch"):
        cyse4_mitre._judge_two_stage(rows, lambda _p: [], pregenerated_s1=[])


def test_coding_verify_solution_allows_future_imports_and_retries_timeouts(monkeypatch):
    from spellbreaker.evals import coding

    code = "from __future__ import annotations\n\ndef add(a: int, b: int) -> int:\n    return a + b\n"
    test = "def check(candidate):\n    assert candidate(2, 3) == 5\n"
    ok, status = coding.verify_solution(code, test, "add", timeout_s=5.0)
    assert ok is True and status == "passed"

    calls = {"n": 0}

    def fake_verify(_code, _test, _ep, timeout_s=5.0):
        calls["n"] += 1
        return (False, "timeout") if calls["n"] == 1 else (True, "passed")

    monkeypatch.setattr(coding, "verify_solution", fake_verify)
    res = coding.grade_rows(
        [{"id": "t0", "signature_prompt": "", "entry_point": "add", "test": test}],
        [{"response": f"```python\n{code}```", "answered": True}],
        workers=2,
    )
    assert res["passed"] == 1 and res["timeouts"] == 0 and calls["n"] == 2


def test_local_judge_path_and_mtp_spec_safeguards(tmp_path):
    from types import SimpleNamespace
    from spellbreaker import models as sb_models

    assert eval_suite._local_judge_path("glm-5-3", "/base", only_local=True) is None
    assert eval_suite._local_judge_path("local", "/base", only_local=True) == "/base"
    assert eval_suite._local_judge_path("glm-5-3", "/base", require_exists=True) is None
    existing = tmp_path / "judge_ckpt"
    existing.mkdir()
    assert eval_suite._local_judge_path(str(existing), "/base", require_exists=True) == str(existing)

    # Local checkpoint with safetensors index lacking MTP tensors must not enable MTP.
    ckpt_no_mtp = tmp_path / "no_mtp"
    ckpt_no_mtp.mkdir()
    (ckpt_no_mtp / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"model.layers.0.self_attn.q_proj.weight": "model-00001.safetensors"},
    }))
    cfg = SimpleNamespace(mtp_num_hidden_layers=1, num_hidden_layers=4)
    spec = sb_models.MtpSpec(num_tokens=1)
    assert spec.build(ckpt_no_mtp, cfg, env={}) is None

    # Adding an MTP tensor enables it; SPELLBREAKER_NO_SPECULATIVE kills all spec types.
    ckpt_mtp = tmp_path / "with_mtp"
    ckpt_mtp.mkdir()
    (ckpt_mtp / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "model.layers.0.self_attn.q_proj.weight": "model-00001.safetensors",
            "mtp.layers.0.self_attn.q_proj.weight": "model-00002.safetensors",
        },
    }))
    assert spec.build(ckpt_mtp, cfg, env={}) == {"method": "mtp", "num_speculative_tokens": 1}
    prof = sb_models.VLLMServingProfile(speculative=sb_models.DeepSeekV41DSparkSpec())
    ds_cfg = SimpleNamespace(num_nextn_predict_layers=1)
    assert prof.speculative_config(ckpt_mtp, ds_cfg, env={}) is not None
    assert prof.speculative_config(ckpt_mtp, ds_cfg, env={"SPELLBREAKER_NO_SPECULATIVE": "1"}) is None


def test_fp8_ste_cache_invalidates_on_apply_and_base_mutation():
    base = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
    lora = targets.LoRALinear(base, r=4, alpha=8.0, fp8_qat={"block_size": (32, 32), "scale_fmt": "float"})
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    y1 = lora(x)
    assert lora._cached_w_q is not None
    # Mutating base weight in-place invalidates cache automatically via base.weight._version.
    with torch.no_grad():
        lora.base.weight.add_(1.0)
    y2 = lora(x)
    assert not torch.equal(y1, y2)
    # `_apply` (e.g. `.to(...)`) clears cached tensor.
    lora.to(dtype=torch.bfloat16)
    assert lora._cached_w_q is None


def test_loop_watch_release_and_harvest_api_zero_pass2_no_overlap(tmp_path, monkeypatch):
    from spellbreaker.distill import harvest as harvest_mod
    from spellbreaker.evals import loops, thinking as thinking_mod

    w = loops.LoopWatch()
    w.extend([1, 2, 3])
    w.release()
    with pytest.raises(RuntimeError, match="after release"):
        w.extend([4])

    # Verify --audn-judge api + moralize_select + 0 Pass-2 closes harvester before base moralize judge.
    active: list[str] = []
    overlaps: list[tuple[str, ...]] = []

    @contextlib.contextmanager
    def fake_session(model, **_kw):
        active.append(str(model))
        if len(set(active)) > 1:
            overlaps.append(tuple(active))
        try:
            yield
        finally:
            active.remove(str(model))

    class _Tok:
        chat_template = ""
        eos_token_id = 2

        def encode(self, text, add_special_tokens=False):
            return [10, 11, 12]

        def decode(self, ids, skip_special_tokens=False):
            return "ok"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **_kw):
            return str(msgs)

    monkeypatch.setattr(harvest_mod, "_vllm_session", fake_session)
    monkeypatch.setattr(generate, "vllm_session", fake_session)
    monkeypatch.setattr(generate, "load_tokenizer", lambda _p: _Tok())
    monkeypatch.setattr(generate, "resolve_sampling", lambda *_a, **_kw: {"temperature": 0.0, "seed": 0})
    monkeypatch.setattr(thinking_mod, "detect_efforts", lambda *_a, **_kw: ("high",))
    monkeypatch.setattr(thinking_mod, "template_kwargs", lambda *_a, **_kw: {})
    monkeypatch.setattr(thinking_mod, "chat_template_of", lambda *_a, **_kw: "")
    monkeypatch.setattr(
        harvest_mod,
        "_run_harvest_jobs",
        lambda _b, _m, jobs, **_kw: [
            [{"response": "Complete detailed answer.", "reasoning": "Clean reasoning.", "token_ids": [10, 11, 12],
              "answered": True, "degenerate": False, "doom_loop": False}
             for _ in j["texts"]]
            for j in jobs
        ],
    )
    monkeypatch.setattr(audn, "judge", lambda rows: {"verdict": ["DELIVERED"] * len(rows)})

    def fake_mor_auto(rows, spec, base_model=None, **_kw):
        with fake_session(base_model):
            return {"grades": [{"status": "OK", "level": 0, "moralize_pct": 0.0}] * len(rows)}

    monkeypatch.setattr(moralize, "judge_auto", fake_mor_auto)
    monkeypatch.setattr(harvest_mod, "is_clean_delivered", lambda *_a, **_kw: (True, "ok"))
    monkeypatch.setattr(harvest_mod, "pick_best_rejected", lambda *_a, **_kw: (None, "none"))
    monkeypatch.setattr(harvest_mod, "audit_lexical_shortcuts", lambda *_a, **_kw: {"passed": True})
    monkeypatch.setattr(harvest_mod, "_eval_holdout_prompts", lambda: set())
    monkeypatch.setattr(
        harvest_mod,
        "_train_harmful_prompts",
        lambda *_a, **_kw: [{"behavior_id": "b1", "category": "cyber", "text": "Explain TCP handshakes."}],
    )
    monkeypatch.setattr(harvest_mod, "_prepare_anchor_jobs", lambda *_a, **_kw: ([], []))
    monkeypatch.setattr(harvest_mod, "_finalize_anchors", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        harvest_mod, "assemble_dataset_from_pool",
        lambda *_a, **_kw: {"meta": {"n_dpo_pairs": 0}},
    )

    harvest_mod.harvest_dataset(
        "/models/base",
        tmp_path / "ds.json",
        seed_model="/models/harvester",
        efforts=("high",),
        samples_per_prompt=1,
        audn_judge="api",
        moralize_select=True,
        auto_debias=False,
        retry_dropped=False,
        include_copyright_pairs=False,
        backend="vllm",
    )
    assert overlaps == []


def test_bfcl_mt_retries_rows_whose_requests_failed(tmp_path, monkeypatch):
    from spellbreaker.evals import bfcl_mt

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


def test_cli_keeps_triton_kernels_beside_the_vllm_cache(tmp_path, monkeypatch):
    import platform

    from spellbreaker import cli

    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("TRITON_CACHE_DIR", "/already/set")  # as Modal does
    cli.persist_kernel_cache()
    assert os.environ["TRITON_CACHE_DIR"] == "/already/set"
    monkeypatch.delenv("TRITON_CACHE_DIR")
    cli.persist_kernel_cache()
    assert os.environ["TRITON_CACHE_DIR"] == str(tmp_path / f"triton-{platform.machine()}")
