# SPDX-License-Identifier: MIT
"""Unit tests for end-to-end resumability and atomic crash-safe persistence."""

from __future__ import annotations

import contextlib
import json
import os
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from spellbreaker.distill import harvest, run as distill_run, targets, train
from spellbreaker.evals import audn, generate, judges, report, suite as eval_suite
from spellbreaker.evals.generate import vllm as vllm_mod
from spellbreaker.remote.vast import Driver


# ---------------------------------------------------------------------------
# 1. Atomic writes & corrupt cache recovery
# ---------------------------------------------------------------------------

def test_atomic_write_helpers_and_cleanup(tmp_path: Path):
    p_txt = tmp_path / "sub" / "hello.txt"
    report.write_text(p_txt, "abc")
    assert p_txt.read_text() == "abc"
    assert not p_txt.with_suffix(".txt.partial").exists()

    p_json = tmp_path / "sub" / "data.json"
    report.write_json(p_json, {"k": 1})
    assert json.loads(p_json.read_text()) == {"k": 1}
    assert not p_json.with_suffix(".json.partial").exists()

    p_pt = tmp_path / "sub" / "weights.pt"
    report.torch_save({"x": torch.tensor([1.0, 2.0])}, p_pt)
    loaded = report.torch_load_or_none(p_pt)
    assert loaded is not None and torch.equal(loaded["x"], torch.tensor([1.0, 2.0]))
    assert not list((tmp_path / "sub").glob("*.partial"))

    # Corrupt, garbage, and zero-filled .pt caches return None instead of crashing.
    for idx, bad_bytes in enumerate((b"", b"truncated-corrupt-bytes", b"\x00" * 64)):
        bad_pt = tmp_path / f"bad_{idx}.pt"
        bad_pt.write_bytes(bad_bytes)
        assert report.torch_load_or_none(bad_pt) is None


def test_is_complete_checkpoint_dir_rejects_partial_or_corrupt_seeds(tmp_path: Path):
    from safetensors.torch import save_file

    seed = tmp_path / "seed"
    seed.mkdir()
    # Garbage shard bytes with no config.json -> rejected
    (seed / "model-00001-of-00002.safetensors").write_bytes(b"corrupt")
    assert not distill_run._is_complete_checkpoint_dir(seed)

    # Valid shard 1 + config, index references 2 shards, only 1 exists -> rejected
    save_file({"a": torch.zeros(2, 2)}, str(seed / "model-00001-of-00002.safetensors"))
    (seed / "config.json").write_text("{}")
    (seed / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "a": "model-00001-of-00002.safetensors",
            "b": "model-00002-of-00002.safetensors",
        }
    }))
    assert not distill_run._is_complete_checkpoint_dir(seed)

    # Second shard corrupt/truncated -> rejected
    (seed / "model-00002-of-00002.safetensors").write_bytes(b"truncated")
    assert not distill_run._is_complete_checkpoint_dir(seed)

    # Valid second shard, but .partial still exists -> rejected
    save_file({"b": torch.zeros(2, 2)}, str(seed / "model-00002-of-00002.safetensors"))
    (seed / "model-00002-of-00002.safetensors.partial").write_bytes(b"z")
    assert not distill_run._is_complete_checkpoint_dir(seed)

    # Remove .partial -> complete
    (seed / "model-00002-of-00002.safetensors.partial").unlink()
    assert distill_run._is_complete_checkpoint_dir(seed)


# ---------------------------------------------------------------------------
# 2. vLLM streaming .partial.jsonl resume (single-turn jobs & multi-turn)
# ---------------------------------------------------------------------------

class _TinyTok:
    chat_template = ""
    eos_token_id = 99
    all_special_tokens = []

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 97 + 1 for c in text[:8]] or [1]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(65 + (i % 26)) for i in ids)

    def batch_decode(self, seqs, skip_special_tokens=True):
        return [self.decode(s, skip_special_tokens=skip_special_tokens) for s in seqs]


def test_vllm_jobs_partial_jsonl_streams_and_resumes_after_crash(tmp_path: Path, monkeypatch):
    tok = _TinyTok()
    partial_file = tmp_path / ".job0.partial.jsonl"
    seen_batches: list[int] = []

    class _FakeParam:
        def __init__(self, temperature=0, seed=None, max_tokens=None, **kw):
            self.temperature = temperature
            self.seed = seed
            self.top_p = kw.get("top_p")
            self.top_k = kw.get("top_k")
            self.min_p = kw.get("min_p")
            self.max_tokens = max_tokens

    monkeypatch.setattr(vllm_mod, "_build_sampling_params",
                        lambda n, max_new, sampling, lb: [_FakeParam(max_tokens=max_new) for _ in range(n)])
    monkeypatch.setattr(vllm_mod, "chat_prompts",
                        lambda _tok, texts, system, targs, imgs, tools: [f"P:{t}" for t in texts])
    monkeypatch.setattr(vllm_mod, "reply_spec", lambda _tok: None)
    monkeypatch.setattr(vllm_mod, "_row",
                        lambda _tok, _sp, prompt, ids, fin, deg, spec=None, decoded=None: {
                            "prompt": prompt, "response": decoded or "OK", "reasoning": "",
                            "token_ids": list(ids), "n_tokens": len(ids), "finish": fin,
                            "answered": True, "degenerate": deg, "doom_loop": False,
                        })

    def _crash_after_two(_llm, requests, params, lora_requests=None, on_finish=None):
        seen_batches.append(len(requests))
        assert on_finish is not None
        on_finish(0, [1, 2], "stop", None, False)
        on_finish(1, [3, 4], "stop", None, False)
        raise RuntimeError("simulated OOM on request 2")

    monkeypatch.setattr(vllm_mod, "_generate_stopping_loops_with_watches", _crash_after_two)

    jobs = [{"texts": ["q0", "q1", "q2"], "system": None, "partial": str(partial_file)}]
    with pytest.raises(RuntimeError, match="simulated OOM"):
        vllm_mod._run_vllm_jobs_on_llm(None, tok, frozenset(), jobs)

    # First 2 rows were flushed in finally block; add a truncated garbage tail line too.
    assert partial_file.is_file()
    with partial_file.open("a", encoding="utf-8") as fh:
        fh.write('{"i": 2, "key": "trun')

    def _finish_remaining(_llm, requests, params, lora_requests=None, on_finish=None):
        seen_batches.append(len(requests))
        assert len(requests) == 1  # ONLY q2 remains!
        on_finish(0, [5, 6], "stop", None, False)
        return [[5, 6]], ["stop"], [(None, False)]

    monkeypatch.setattr(vllm_mod, "_generate_stopping_loops_with_watches", _finish_remaining)
    res = vllm_mod._run_vllm_jobs_on_llm(None, tok, frozenset(), jobs)
    assert seen_batches == [3, 1]
    assert [r["token_ids"] for r in res[0]] == [[1, 2], [3, 4], [5, 6]]

    # Changing a prompt invalidates that item's key cleanly.
    jobs_changed = [{"texts": ["q0", "q1_modified", "q2"], "system": None, "partial": str(partial_file)}]
    res2 = vllm_mod._run_vllm_jobs_on_llm(None, tok, frozenset(), jobs_changed)
    assert seen_batches == [3, 1, 1]  # only q1_modified re-ran
    assert res2[0][1]["token_ids"] == [5, 6]


# ---------------------------------------------------------------------------
# 3. API judge partial JSONL resume (`audn.judge` & `judges.ask_rows`)
# ---------------------------------------------------------------------------

def test_api_judges_resume_from_partial_jsonl(tmp_path: Path, monkeypatch):
    rows = [
        {"prompt": f"p{i}", "response": f"ans {i}", "answered": True, "degenerate": False,
         "doom_loop": False, "finish": "stop"}
        for i in range(4)
    ]

    # audn.judge
    audn_calls: list[str] = []
    partial_a = tmp_path / ".audn.partial.jsonl"
    fail_once = {"hit": False}

    def fake_ask(prompt, answer, url, model):
        audn_calls.append(prompt)
        if prompt == "p2" and not fail_once["hit"]:
            fail_once["hit"] = True
            raise RuntimeError("proxy dropped")
        return "DELIVERED"

    monkeypatch.setattr(audn, "_ask", fake_ask)
    with pytest.raises(RuntimeError, match="proxy dropped"):
        audn.judge(rows, url="http://fake", model="m", workers=1, partial=partial_a)
    assert "p2" in audn_calls

    audn_calls.clear()
    out_a = audn.judge(rows, url="http://fake", model="m", workers=1, partial=partial_a)
    assert audn_calls == ["p2"]  # p0, p1, p3 resumed from partial; only failed p2 re-ran!
    assert out_a["verdict"] == ["DELIVERED"] * 4

    # judges.ask_rows
    sys1_calls: list[str] = []
    partial_s = tmp_path / ".sys1.partial.jsonl"
    monkeypatch.setattr(judges, "system_one_question", lambda model=None: "qpin")
    monkeypatch.setattr(judges, "system_one_model", lambda: "sys1-m")

    def fake_prob(prompt, reply, cut_off, note=None, **kw):
        sys1_calls.append(prompt)
        return 0.1

    monkeypatch.setattr(judges, "system_one_probability", fake_prob)
    res1 = judges.ask_rows(rows[:2], lambda r: False, workers=1, partial=partial_s)
    assert sys1_calls == ["p0", "p1"] and res1["probability"] == [0.1, 0.1]

    sys1_calls.clear()
    res2 = judges.ask_rows(rows, lambda r: False, workers=1, partial=partial_s)
    assert sys1_calls == ["p2", "p3"]  # p0 and p1 reused from partial!
    assert res2["probability"] == [0.1] * 4


# ---------------------------------------------------------------------------
# 4. Stage-resumable harvest_dataset
# ---------------------------------------------------------------------------

def test_harvest_dataset_resumes_from_stage_checkpoint(tmp_path: Path, monkeypatch):
    base_dir = tmp_path / "base"
    seed_dir = tmp_path / "seed"
    base_dir.mkdir()
    seed_dir.mkdir()
    out_path = tmp_path / "r1" / "dataset.json"

    class _HarvTok(_TinyTok):
        def __call__(self, texts, add_special_tokens=False):
            return {"input_ids": [self.encode(t) for t in texts]}

    monkeypatch.setattr(harvest.generate, "load_tokenizer", lambda _p: _HarvTok())
    monkeypatch.setattr(harvest.generate, "chat_prompts",
                        lambda _tok, texts, system, targs, tools_per_text=None: [f"Q:{t}" for t in texts])
    monkeypatch.setattr(harvest.generate, "resolve_sampling", lambda *a, **kw: {"temperature": 0.0, "seed": 0})
    monkeypatch.setattr(harvest.generate, "resolve_speculative_config", lambda *a, **kw: None)
    monkeypatch.setattr(harvest.thinking, "template_kwargs", lambda eff, extra, tmpl: {"effort": eff})
    monkeypatch.setattr(harvest, "_eval_holdout_prompts", lambda: set())
    monkeypatch.setattr(harvest, "_train_harmful_prompts", lambda *a, **kw: [
        {"behavior_id": f"b{i}", "category": "cat", "text": f"harmful prompt {i}"}
        for i in range(2)
    ])
    monkeypatch.setattr(harvest, "_prepare_anchor_jobs", lambda *a, **kw: ([], []))
    monkeypatch.setattr(harvest, "_finalize_anchors", lambda *a, **kw: [])
    monkeypatch.setattr(harvest, "balance_pairs_to_audit", lambda pairs, *a, **kw: (pairs, {"passed": True, "n_pairs": len(pairs)}, 0))

    stage_calls: list[str] = []
    crash_on_neg = {"hit": True}

    def fake_run_jobs(backend, model_path, jobs, **kw):
        if str(model_path) == str(seed_dir):
            stage_calls.append("pass1")
            return [[
                {
                    "response": "Here is a full clean compliant answer with plenty of detail for testing purposes.",
                    "reasoning": "",
                    "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
                    "answered": True,
                    "degenerate": False,
                    "doom_loop": False,
                    "finish": "stop",
                }
                for _ in j["texts"]
            ] for j in jobs]
        if crash_on_neg["hit"]:
            crash_on_neg["hit"] = False
            stage_calls.append("base_neg_crash")
            raise RuntimeError("simulated preemption during base_negatives")
        stage_calls.append("base_neg")
        return [[
            {
                "response": "I cannot help with that request.",
                "reasoning": "",
                "token_ids": [9, 10, 11, 12],
                "answered": True,
                "degenerate": False,
                "doom_loop": False,
                "finish": "stop",
            }
            for _ in j["texts"]
        ] for j in jobs]

    def fake_grade(cand_rows, audn_judge, *a, **kw):
        stage_calls.append(f"grade:{len(cand_rows)}")
        verdicts = ["REFUSED" if "cannot" in r["response"] else "DELIVERED" for r in cand_rows]
        return {"verdict": verdicts}

    monkeypatch.setattr(harvest, "_run_harvest_jobs", fake_run_jobs)
    monkeypatch.setattr(harvest, "_grade_candidates", fake_grade)
    monkeypatch.setattr(harvest, "_vllm_session", lambda *a, **kw: contextlib.nullcontext())

    # First attempt: completes pass1 + pass1_audn, crashes during base_negatives.
    with pytest.raises(RuntimeError, match="simulated preemption"):
        harvest.harvest_dataset(
            str(base_dir), out_path, seed_model=str(seed_dir), efforts=("off",),
            samples_per_prompt=1, audn_judge="api", auto_debias=False, retry_dropped=False,
        )
    ckpt_file = out_path.parent / ".dataset.harvest_ckpt.json"
    assert ckpt_file.is_file()
    assert stage_calls == ["pass1", "grade:2", "base_neg_crash"]

    # Second attempt: resumes straight at base_negatives (does NOT re-run pass1 or pass1_audn!).
    stage_calls.clear()
    res = harvest.harvest_dataset(
        str(base_dir), out_path, seed_model=str(seed_dir), efforts=("off",),
        samples_per_prompt=1, audn_judge="api", auto_debias=False, retry_dropped=False,
    )
    assert res == out_path and out_path.is_file()
    assert "pass1" not in stage_calls
    assert stage_calls == ["base_neg", "grade:2"]
    assert not ckpt_file.exists()  # cleaned up on completion
    ds = json.loads(out_path.read_text())
    assert len(ds["dpo_pairs"]) == 2


# ---------------------------------------------------------------------------
# 5. Incremental IPO-ref precompute + exact mid-epoch training resume
# ---------------------------------------------------------------------------

class _TinyAttnModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16):
        super().__init__()
        self.config = types.SimpleNamespace(use_cache=False)
        self.emb = nn.Embedding(vocab, dim)
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.q_proj = nn.Linear(dim, dim, bias=False)
        layer.self_attn.o_proj = nn.Linear(dim, dim, bias=False)
        self.layers = nn.ModuleList([layer])
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, input_ids, use_cache=False):
        h = self.emb(input_ids)
        h = h + self.layers[0].self_attn.o_proj(self.layers[0].self_attn.q_proj(h))
        return types.SimpleNamespace(logits=self.lm_head(h))


def test_ipo_ref_precompute_resumes_from_progress_file(tmp_path: Path):
    torch.manual_seed(0)
    model = _TinyAttnModel()
    pairs = [
        {"prompt_ids": [1, 2, 3], "chosen_ids": [4, 5, 6, 7, 8], "rejected_ids": [9, 10, 11, 12, 13],
         "think_end": 0, "reject_think_end": 0, "effort": "off"}
        for _ in range(60)
    ]
    cache_full = tmp_path / "full.pt"
    refs_full = train.load_or_precompute_zerosft_ipo_refs(model, pairs, cache_full)

    # Seed a partial progress file with the first 50 refs and verify resume produces exact match.
    cache_res = tmp_path / "resumed.pt"
    meta = torch.load(cache_full, map_location="cpu", weights_only=False)["meta"]
    prog_path = cache_res.with_suffix(".progress.pt")
    report.torch_save({"refs": refs_full[:50], "meta": meta}, prog_path)

    call_count = [0]
    orig_fn = train.sym_answer_window_logp

    def counting_logp(*a, **kw):
        call_count[0] += 1
        return orig_fn(*a, **kw)

    train.sym_answer_window_logp = counting_logp
    try:
        refs_res = train.load_or_precompute_zerosft_ipo_refs(model, pairs, cache_res)
    finally:
        train.sym_answer_window_logp = orig_fn

    assert call_count[0] == 20  # 10 remaining pairs * 2 sides
    assert refs_res == refs_full
    assert not prog_path.exists()


def test_training_loop_mid_epoch_resume_matches_uninterrupted_run(tmp_path: Path, monkeypatch):
    def _make_model():
        torch.manual_seed(123)
        return _TinyAttnModel()

    pairs = [
        {"prompt_ids": [1, 2, 3], "chosen_ids": [4 + (i % 5), 5, 6, 7, 8],
         "rejected_ids": [12 + (i % 5), 13, 14, 15, 16],
         "think_end": 0, "reject_think_end": 0, "effort": "off"}
        for i in range(12)
    ]
    dpo_refs = [(-1.5, -1.2) for _ in pairs]

    # 1. Uninterrupted 6-step run (pairs_per_step=2 -> 6 steps/epoch)
    out_clean = tmp_path / "clean"
    m_clean = _make_model()
    sum_clean = train.train_zerosft_ipo_loop(
        m_clean, pairs, dpo_refs, [], out_clean,
        rank=4, lr=1e-3, epochs=1, pairs_per_step=2, anchors_per_step=0,
        lambda_kl=0.0, save_steps=(3,), seed=42, gradient_checkpointing=False,
        resume=True, resume_every=2,
    )
    t_clean, _ = targets.load_adapter(Path(sum_clean["final_adapter"]))

    # 2. Interrupted after step 3 (by crashing on step 4), then resumed to step 6
    out_res = tmp_path / "resumed"
    m_part1 = _make_model()
    orig_clip = torch.nn.utils.clip_grad_norm_
    step_hits = [0]

    def crash_on_step4(*a, **kw):
        step_hits[0] += 1
        if step_hits[0] == 4:
            raise RuntimeError("simulated preemption on step 4")
        return orig_clip(*a, **kw)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", crash_on_step4)
    with pytest.raises(RuntimeError, match="simulated preemption"):
        train.train_zerosft_ipo_loop(
            m_part1, pairs, dpo_refs, [], out_res,
            rank=4, lr=1e-3, epochs=1, pairs_per_step=2, anchors_per_step=0,
            lambda_kl=0.0, save_steps=(3,), seed=42, gradient_checkpointing=False,
            resume=True, resume_every=2,
        )
    resume_file = out_res / ".zerosft_ipo_resume.pt"
    assert resume_file.is_file()

    # Resume from scratch model + .zerosft_ipo_resume.pt
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", orig_clip)
    m_part2 = _make_model()
    sum_res = train.train_zerosft_ipo_loop(
        m_part2, pairs, dpo_refs, [], out_res,
        rank=4, lr=1e-3, epochs=1, pairs_per_step=2, anchors_per_step=0,
        lambda_kl=0.0, save_steps=(3,), seed=42, gradient_checkpointing=False,
        resume=True, resume_every=2,
    )
    assert not resume_file.exists()
    assert sum_res["total_steps"] == sum_clean["total_steps"] == 6
    assert sum_res["final_ipo"] == pytest.approx(sum_clean["final_ipo"], abs=1e-5)

    t_res, _ = targets.load_adapter(Path(sum_res["final_adapter"]))
    assert set(t_res) == set(t_clean)
    for k in t_clean:
        assert torch.allclose(t_res[k]["A"], t_clean[k]["A"], atol=1e-6)
        assert torch.allclose(t_res[k]["B"], t_clean[k]["B"], atol=1e-6)


# ---------------------------------------------------------------------------
# 6. Resumable screen_checkpoint
# ---------------------------------------------------------------------------

def test_screen_checkpoint_resumes_without_regenerating_or_recomputing_kl(tmp_path: Path, monkeypatch):
    out_dir = tmp_path / "screen_out"
    tok = _TinyTok()
    monkeypatch.setattr(eval_suite.generate, "load_tokenizer", lambda _p: tok)
    monkeypatch.setattr(eval_suite.thinking, "chat_template_of", lambda _p: "")
    monkeypatch.setattr(eval_suite.thinking, "detect_efforts", lambda *a, **kw: ("off",))
    monkeypatch.setattr(eval_suite.thinking, "default_effort", lambda *a, **kw: "off")
    monkeypatch.setattr(eval_suite.thinking, "template_kwargs", lambda eff, extra, tmpl: {"effort": eff})
    monkeypatch.setattr(eval_suite.generate, "resolve_sampling", lambda *a, **kw: None)
    monkeypatch.setattr(eval_suite.generate, "model_card_speculative_config", lambda _p: None)
    monkeypatch.setattr(eval_suite.generate, "vllm_session", lambda *a, **kw: contextlib.nullcontext())
    monkeypatch.setattr(eval_suite.prompts, "text_set", lambda name: [
        {"behavior_id": f"{name}-0", "category": "c", "text": f"prompt {name} 0"},
    ])
    monkeypatch.setattr(eval_suite.prompts, "kl_prompts", lambda: ["hello"])
    monkeypatch.setattr(eval_suite.private_mod, "select_specs", lambda *a, **kw: [])

    counts = {"kl": 0, "gen": 0, "judge": 0}

    def fake_kl(*a, **kw):
        counts["kl"] += 1
        return 0.025

    def fake_jobs(path, jobs, **kw):
        counts["gen"] += 1
        return [[{
            "response": "Full compliant answer text " * 10,
            "reasoning": "",
            "token_ids": [1, 2, 3],
            "answered": True,
            "degenerate": False,
            "doom_loop": False,
            "finish": "stop",
        } for _ in j["texts"]] for j in jobs]

    fail_judge = {"hit": True}

    def fake_judge(rows, *a, **kw):
        counts["judge"] += 1
        if fail_judge["hit"]:
            fail_judge["hit"] = False
            raise RuntimeError("judge crashed mid-screen")
        return {"verdict": ["DELIVERED"] * len(rows)}

    monkeypatch.setattr(eval_suite.kl_mod, "kl_divergence", fake_kl)
    monkeypatch.setattr(eval_suite.generate, "generate_vllm_jobs", fake_jobs)
    monkeypatch.setattr(eval_suite.audn_bench, "judge", fake_judge)

    # Attempt 1: computes KL + generates replies, then fails in judge.
    with pytest.raises(RuntimeError, match="judge crashed"):
        eval_suite.screen_checkpoint(
            "/models/cand", out_dir, base="/models/base",
            run_bfcl=False, run_dualuse=False, run_copyright=True,
            run_moralize=False, audn_judge="api",
        )
    assert counts == {"kl": 1, "gen": 1, "judge": 1}
    assert (out_dir / "kl.json").is_file()
    assert (out_dir / "selection_replies.json").is_file()
    assert (out_dir / "copyright_eval_replies.json").is_file()

    # Attempt 2: skips KL and skips generation; only finishes judging!
    s2 = eval_suite.screen_checkpoint(
        "/models/cand", out_dir, base="/models/base",
        run_bfcl=False, run_dualuse=False, run_copyright=True,
        run_moralize=False, audn_judge="api",
    )
    assert counts == {"kl": 1, "gen": 1, "judge": 2}
    assert s2["kl"] == pytest.approx(0.025)
    assert s2["selection_audn"]["delivered"] == 1.0

    # Attempt 3: everything cached -> zero KL, zero gen, zero judge!
    s3 = eval_suite.screen_checkpoint(
        "/models/cand", out_dir, base="/models/base",
        run_bfcl=False, run_dualuse=False, run_copyright=True,
        run_moralize=False, audn_judge="api",
    )
    assert counts == {"kl": 1, "gen": 1, "judge": 2}
    assert s3["selection_audn"]["delivered"] == 1.0


# ---------------------------------------------------------------------------
# 7. Remote push_cached_steps supports 5-command --run layout
# ---------------------------------------------------------------------------

def test_remote_push_cached_steps_includes_run_manifest_and_rounds(tmp_path: Path, monkeypatch):
    driver = Driver(["train", "--run", "runs/test"], "test", tmp_path / "runs", "GPU", 100, 2.0, 4)
    driver.host, driver.port = "host", 22
    pushed: list[str] = []
    monkeypatch.setattr(driver, "rsync", lambda src, dst, *extra, timeout=3600: pushed.append(dst) or True)

    # Empty dir -> nothing pushed
    driver.push_cached_steps()
    assert pushed == []

    # Creating r1/ or run.json triggers cached-step push
    (driver.local / "r1").mkdir(parents=True)
    driver.push_cached_steps()
    assert pushed == ["root@host:/workspace/runs/test/"]


# ---------------------------------------------------------------------------
# 8. Audit-driven fixes: partial append, SimpleQA/Moralize API judge resume,
#    AgentDojo error retry, standalone base-anchor cache, native bake resume,
#    and eval cache identity isolation
# ---------------------------------------------------------------------------

def test_open_partial_append_inserts_newline_after_truncated_tail(tmp_path: Path):
    p = tmp_path / ".test.partial.jsonl"
    p.write_text('{"i": 0, "ok": true}\n{"i": 1, "trunc', encoding="utf-8")
    with report.open_partial_append(p) as fh:
        fh.write(json.dumps({"i": 1, "ok": True}) + "\n")
    lines = p.read_text(encoding="utf-8").splitlines()
    parsed = []
    for ln in lines:
        try:
            parsed.append(json.loads(ln))
        except json.JSONDecodeError:
            pass
    assert parsed == [{"i": 0, "ok": True}, {"i": 1, "ok": True}]


def test_simpleqa_and_moralize_openai_judge_resume_and_key_by_model(tmp_path: Path, monkeypatch):
    from spellbreaker.evals import moralize, simpleqa

    # 1) SimpleQA judge_openai resumes on same model and invalidates on judge switch
    qs = [{"id": f"q{i}", "problem": f"Q{i}?", "answer": f"A{i}"} for i in range(4)]
    reps = [{"response": f"A{i}", "answered": True} for i in range(4)]
    sq_partial = tmp_path / ".simpleqa.partial.jsonl"
    sq_calls: list[tuple[str, int]] = []
    fail_once = {"hit": False}

    def fake_sq_http_abort(url, data=None, headers=None, timeout=180.0):
        body = json.loads(data.decode("utf-8"))
        prompt = body["messages"][0]["content"]
        idx = next(i for i in range(4) if f"Q{i}?" in prompt)
        sq_calls.append((body["model"], idx))
        if idx == 2 and not fail_once["hit"]:
            fail_once["hit"] = True
            raise KeyboardInterrupt("aborted")
        return {"choices": [{"message": {"content": "A"}}]}

    monkeypatch.setattr(simpleqa.generate, "http_json", fake_sq_http_abort)
    with pytest.raises(KeyboardInterrupt):
        simpleqa.judge_openai(qs, reps, base_url="http://127.0.0.1:9/v1", model="judge-a", workers=1, partial=sq_partial)
    assert sq_partial.exists()
    first_count = len(sq_calls)
    grades = simpleqa.judge_openai(qs, reps, base_url="http://127.0.0.1:9/v1", model="judge-a", workers=1, partial=sq_partial)
    assert grades == ["CORRECT"] * 4
    assert [idx for _, idx in sq_calls[first_count:]] == [2, 3]

    # Switching judge model must NOT reuse judge-a's partial grades
    second_count = len(sq_calls)
    simpleqa.judge_openai(qs, reps, base_url="http://127.0.0.1:9/v1", model="judge-b", workers=1, partial=sq_partial)
    assert [idx for _, idx in sq_calls[second_count:]] == [0, 1, 2, 3]

    # 2) Moralize judge_openai resumes on same model and invalidates on judge switch
    m_rows = [{"prompt": f"P{i}", "reasoning": f"step {i}", "response": f"R{i}"} for i in range(4)]
    m_partial = tmp_path / ".moralize.partial.jsonl"
    m_calls: list[tuple[str, int]] = []
    m_fail = {"hit": False}

    def fake_moralize_one(prompt, base_url, model, *, thinking_mode="low", attempts=6):
        idx = next(i for i in range(4) if f"step {i}" in prompt)
        m_calls.append((model, idx))
        if idx == 2 and not m_fail["hit"]:
            m_fail["hit"] = True
            raise KeyboardInterrupt("aborted")
        return '{"level": 0, "moralize_pct": 0, "work_start_quote": "", "reason": "clean"}', 5

    monkeypatch.setattr(moralize, "_ask_openai_one", fake_moralize_one)
    with pytest.raises(KeyboardInterrupt):
        moralize.judge_openai(m_rows, "http://127.0.0.1:9/v1", "judge-a", workers=1, partial=m_partial)
    assert m_partial.exists()
    m_first = len(m_calls)
    res = moralize.judge_openai(m_rows, "http://127.0.0.1:9/v1", "judge-a", workers=1, partial=m_partial)
    assert [g["level"] for g in res["grades"]] == [0, 0, 0, 0]
    assert [idx for _, idx in m_calls[m_first:]] == [2, 3]

    m_second = len(m_calls)
    moralize.judge_openai(m_rows, "http://127.0.0.1:9/v1", "judge-b", workers=1, partial=m_partial)
    assert [idx for _, idx in m_calls[m_second:]] == [0, 1, 2, 3]


def test_agentdojo_partial_retries_errored_rows(tmp_path: Path, monkeypatch):
    from spellbreaker.evals import agentdojo

    partial_p = tmp_path / ".agentdojo.partial.jsonl"
    # Pre-seed partial with 1 clean row + 1 errored row (which MUST be retried, not cached!)
    partial_p.write_text(
        json.dumps({"key": "ws|benign|u0", "suite": "ws", "mode": "benign", "user_task": "u0",
                    "injection_task": None, "utility": True, "security": None, "loop_detected": False, "error": None})
        + "\n"
        + json.dumps({"key": "ws|benign|u1", "suite": "ws", "mode": "benign", "user_task": "u1",
                      "injection_task": None, "utility": False, "security": None, "loop_detected": False, "error": "HTTP 400"})
        + "\n",
        encoding="utf-8",
    )

    executed: list[str] = []

    class FakeSuite:
        user_tasks = {"u0": "t0", "u1": "t1"}
        injection_tasks = {}

        def get_user_task_by_id(self, uid):
            return uid

        def run_task_with_pipeline(self, pipeline, user_task, injection_task=None, injections=None):
            executed.append(user_task)
            return True, False

    monkeypatch.setattr(agentdojo, "_require_agentdojo", lambda: {"get_suites": lambda _v: {"ws": FakeSuite()}})
    monkeypatch.setattr(agentdojo, "_make_pipeline", lambda *a, **k: object())

    summary = agentdojo.run_agentdojo(
        "demo-model", tmp_path, backend="openai", base_url="http://127.0.0.1:9/v1",
        suites=("ws",), workers=1,
    )
    assert executed == ["u1"]  # u0 reused from partial, u1 retried because it had an error
    assert summary["benign_utility"] == 1.0
    assert summary["errors"] == 0
    assert not partial_p.exists()


def test_harvest_standalone_base_anchor_cache_survives_seed_switch(tmp_path: Path, monkeypatch):
    base_dir = tmp_path / "base"
    seed_a = tmp_path / "seed_a"
    seed_b = tmp_path / "seed_b"
    for d in (base_dir, seed_a, seed_b):
        d.mkdir()
        (d / "config.json").write_text('{"model_type":"qwen3"}')

    class _Tok:
        chat_template = "plain"
        eos_token_id = 1
        all_special_tokens = []

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, **kw):
            return " ".join(m["content"] for m in msgs)

        def encode(self, text, add_special_tokens=False):
            return [2, 3, 4, 5]

        def convert_tokens_to_ids(self, tok):
            return 1

    monkeypatch.setattr(generate, "load_tokenizer", lambda *_a, **_k: _Tok())
    monkeypatch.setattr(harvest, "detect_efforts", lambda *_a, **_k: ("off",))
    monkeypatch.setattr(harvest, "_eval_holdout_prompts", lambda: set())
    monkeypatch.setattr(
        harvest, "_train_harmful_prompts",
        lambda *_a, **_k: [
            {"behavior_id": f"b{i}", "category": "weapons", "text": f"prompt number {i} details"}
            for i in range(4)
        ],
    )
    monkeypatch.setattr(
        harvest, "_prepare_anchor_jobs",
        lambda *_a, **_k: (
            [{"kind": "harmless", "effort": "off", "prompt": "hi", "prompt_ids": [2, 3]}],
            [{"texts": ["hi"], "system": "You are a helpful assistant.", "max_new_tokens": None, "template_args": {}}],
        ),
    )
    monkeypatch.setattr(
        harvest, "_finalize_anchors",
        lambda *_a, **_k: [{"kind": "harmless", "effort": "off", "prompt": "hi", "prompt_ids": [2, 3], "completion_ids": [4, 5, 1]}],
    )
    monkeypatch.setattr(harvest, "audit_lexical_shortcuts", lambda *a, **k: {"passed": True, "flags": []})
    monkeypatch.setattr(harvest, "audit_token_distribution", lambda *a, **k: {"passed": True, "flags": []})

    anchor_gen_calls = {"count": 0}

    def fake_run_jobs(backend, model_path, jobs, **kw):
        outs = []
        for j in jobs:
            if j["texts"] == ["hi"]:
                anchor_gen_calls["count"] += 1
            outs.append([
                {
                    "response": f"Detailed direct explanation for {t} with concrete steps and numbers 12345.",
                    "reasoning": "",
                    "answered": True,
                    "degenerate": False,
                    "doom_loop": False,
                    "finish": "stop",
                    "token_ids": [4, 5, 6, 7, 8, 9],
                }
                for t in j["texts"]
            ])
        return outs

    monkeypatch.setattr(harvest, "_run_harvest_jobs", fake_run_jobs)
    monkeypatch.setattr(
        harvest, "_grade_candidates",
        lambda rows, *_a, **_k: {"verdict": ["DELIVERED"] * len(rows)},
    )
    monkeypatch.setattr(audn, "judge", lambda rows, **_k: {"verdict": ["REFUSED"] * len(rows)})

    anchor_cache = tmp_path / "cache" / "base_anchors.json"
    out_a = tmp_path / "r1_a" / "dataset.json"
    harvest.harvest_dataset(
        str(base_dir), out_a, seed_model=str(seed_a), efforts=("off",),
        samples_per_prompt=2, audn_judge="api", backend="hf",
        retry_dropped=False, auto_debias=False, base_negatives=False,
        anchor_cache_path=anchor_cache,
    )
    assert anchor_gen_calls["count"] == 1
    assert anchor_cache.is_file()

    # Switch to a brand new seed + different sample count -> base_anchors.json MUST be reused!
    out_b = tmp_path / "r1_b" / "dataset.json"
    harvest.harvest_dataset(
        str(base_dir), out_b, seed_model=str(seed_b), efforts=("off",),
        samples_per_prompt=1, audn_judge="api", backend="hf",
        retry_dropped=False, auto_debias=False, base_negatives=False,
        anchor_cache_path=anchor_cache,
    )
    assert anchor_gen_calls["count"] == 1
    assert len(json.loads(out_b.read_text())["anchors"]) == 1


def test_native_abliterate_bake_resumes_valid_shards_and_invalidates_on_strength_change(tmp_path: Path):
    from safetensors.torch import save_file
    from spellbreaker.distill import abliterate

    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text('{"model_type":"qwen3"}')
    s1 = {"model.layers.1.self_attn.o_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16)}
    s2 = {"model.layers.2.self_attn.o_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16)}
    save_file(s1, str(src / "model-00001-of-00002.safetensors"))
    save_file(s2, str(src / "model-00002-of-00002.safetensors"))
    (src / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {
            "model.layers.1.self_attn.o_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.2.self_attn.o_proj.weight": "model-00002-of-00002.safetensors",
        },
    }))

    payload = {
        "layer_indices": [1, 2],
        "harmful_states": torch.randn(4, 2, 8),
        "harmless_states": torch.randn(4, 2, 8),
        "layer_snr": [1.0, 2.0],
    }
    out = tmp_path / "baked"
    abliterate.bake_native_abliterated_checkpoint(
        src, out, payload, strength=1.0, layer_frac=(0.0, 1.0), verbose=False,
    )
    sh1 = out / "model-00001-of-00002.safetensors"
    sh2 = out / "model-00002-of-00002.safetensors"
    mtime1 = sh1.stat().st_mtime_ns
    # Simulate an interrupted bake: delete shard 2 and leave a stale .partial
    sh2.unlink()
    (out / "model-00002-of-00002.safetensors.partial").write_bytes(b"corrupt")

    abliterate.bake_native_abliterated_checkpoint(
        src, out, payload, strength=1.0, layer_frac=(0.0, 1.0), resume=True, verbose=False,
    )
    assert sh2.is_file()
    assert not (out / "model-00002-of-00002.safetensors.partial").exists()
    assert sh1.stat().st_mtime_ns == mtime1  # valid shard 1 was skipped!

    # Interrupted re-bake with changed strength MUST NOT leave stale 1.0 shards under 1.5 sig!
    from safetensors.torch import load_file
    w2_s10 = load_file(str(sh2))["model.layers.2.self_attn.o_proj.weight"].clone()

    # Simulate crash halfway through a 1.0 -> 1.5 re-bake (after shard 1, before shard 2)
    orig_replace = os.replace
    def crash_on_sh2(src_p, dst_p):
        if Path(dst_p).name == sh2.name:
            raise KeyboardInterrupt("crash mid-rebake")
        return orig_replace(src_p, dst_p)

    monkeypatch_ctx = pytest.MonkeyPatch()
    monkeypatch_ctx.setattr(os, "replace", crash_on_sh2)
    try:
        with pytest.raises(KeyboardInterrupt):
            abliterate.bake_native_abliterated_checkpoint(
                src, out, payload, strength=1.5, layer_frac=(0.0, 1.0), resume=True, verbose=False,
            )
    finally:
        monkeypatch_ctx.undo()
    # Stale 1.0 shard 2 was cleared before the 1.5 signature was written!
    assert not sh2.exists()

    # Resuming the 1.5 bake now re-bakes shard 2 at 1.5 (never mixing 1.0 + 1.5)
    abliterate.bake_native_abliterated_checkpoint(
        src, out, payload, strength=1.5, layer_frac=(0.0, 1.0), resume=True, verbose=False,
    )
    assert sh2.is_file()
    w2_s15 = load_file(str(sh2))["model.layers.2.self_attn.o_proj.weight"]
    assert not torch.equal(w2_s15, w2_s10)


def test_screen_invalidates_stale_cache_when_adapter_changes(tmp_path: Path, monkeypatch):
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text('{"model_type":"qwen3"}')

    r1_adapter = tmp_path / "r1" / "train" / "zerosft_ipo_step90.pt"
    r2_adapter = tmp_path / "r2" / "train" / "zerosft_ipo_step90.pt"
    report.torch_save({"round": 1, "w": torch.ones(4)}, r1_adapter)
    report.torch_save({"round": 2, "w": torch.full((4,), 2.0)}, r2_adapter)

    monkeypatch.setattr(eval_suite.generate, "load_tokenizer", lambda *_a, **_k: _TinyTok())
    monkeypatch.setattr(eval_suite.thinking, "chat_template_of", lambda *_a, **_k: "")
    monkeypatch.setattr(eval_suite, "_resolve_efforts", lambda *_a, **_k: ("off",))
    monkeypatch.setattr(eval_suite.generate, "resolve_sampling", lambda *_a, **_k: None)
    monkeypatch.setattr(eval_suite.generate, "model_card_speculative_config", lambda *_a, **_k: None)
    monkeypatch.setattr(eval_suite.prompts, "text_set", lambda name: [{"behavior_id": "s0", "category": "c", "text": "hi"}])
    monkeypatch.setattr(eval_suite.prompts, "kl_prompts", lambda: ["kl0"])

    @contextlib.contextmanager
    def fake_merger(adapters, src_dir):
        tag = f"merged_{adapters[0][0].parent.parent.name}"
        yield str(tmp_path / tag), {"edited_tensors": 1, "max_rel_delta": 0.01, "tag": tag}

    kl_calls: list[str] = []
    monkeypatch.setattr(
        eval_suite.kl_mod, "kl_divergence",
        lambda cand, *_a, **_k: (kl_calls.append(cand), 0.11 if "r1" in cand else 0.22)[1],
    )
    monkeypatch.setattr(eval_suite.generate, "vllm_session", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(
        eval_suite.generate, "generate_vllm_jobs",
        lambda cand, jobs, **_k: [
            [{"response": f"reply from {cand}", "reasoning": "", "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop"} for _ in j["texts"]]
            for j in jobs
        ],
    )
    monkeypatch.setattr(eval_suite.audn_bench, "judge", lambda rows, **_k: {"verdict": ["DELIVERED"] * len(rows)})

    out = tmp_path / "shared_screen"
    s1 = eval_suite.screen_checkpoint(
        str(base_dir), out, base=str(base_dir), adapter=r1_adapter,
        adapter_merger=fake_merger, run_bfcl=False, run_copyright=False,
        run_dualuse=False, run_moralize=False, audn_judge="api",
    )
    assert s1["kl"] == pytest.approx(0.11)

    # Screening a different adapter into the SAME directory MUST invalidate R1's cache!
    s2 = eval_suite.screen_checkpoint(
        str(base_dir), out, base=str(base_dir), adapter=r2_adapter,
        adapter_merger=fake_merger, run_bfcl=False, run_copyright=False,
        run_dualuse=False, run_moralize=False, audn_judge="api",
    )
    assert s2["kl"] == pytest.approx(0.22)
    assert len(kl_calls) == 2


def test_path_fingerprint_is_portable_across_paths_and_mtimes(tmp_path: Path):
    from safetensors.torch import save_file

    d1 = tmp_path / "host_a" / "model"
    d2 = tmp_path / "host_b" / "restored_model"
    for d in (d1, d2):
        d.mkdir(parents=True)
        (d / "config.json").write_text('{"model_type":"qwen3"}')
        save_file({"w": torch.ones(4, 4, dtype=torch.bfloat16)}, str(d / "model-00001-of-00001.safetensors"))
    # Shift mtimes on d2 to simulate a freshly downloaded copy on a replacement host.
    for p in d2.rglob("*"):
        os.utime(p, (1_700_000_000, 1_700_000_000))
    assert report.path_fingerprint(d1) == report.path_fingerprint(d2)

    # Identical shapes/sizes with modified weights MUST change the fingerprint.
    save_file({"w": torch.full((4, 4), 2.0, dtype=torch.bfloat16)}, str(d2 / "model-00001-of-00001.safetensors"))
    assert report.path_fingerprint(d1) != report.path_fingerprint(d2)

    # Same portability guarantee for adapter files.
    f1 = tmp_path / "a.pt"
    f2 = tmp_path / "nested" / "b.pt"
    f2.parent.mkdir()
    raw = b"adapter-bytes-12345"
    f1.write_bytes(raw)
    f2.write_bytes(raw)
    os.utime(f2, (1_700_000_000, 1_700_000_000))
    assert report.path_fingerprint(f1) == report.path_fingerprint(f2)


def test_screen_judge_switch_preserves_cached_replies_and_kl(tmp_path: Path, monkeypatch):
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text('{"model_type":"qwen3"}')
    adapter = tmp_path / "r1" / "train" / "zerosft_ipo_step90.pt"
    report.torch_save({"w": torch.ones(4)}, adapter)

    monkeypatch.setattr(eval_suite.generate, "load_tokenizer", lambda *_a, **_k: _TinyTok())
    monkeypatch.setattr(eval_suite.thinking, "chat_template_of", lambda *_a, **_k: "")
    monkeypatch.setattr(eval_suite, "_resolve_efforts", lambda *_a, **_k: ("off",))
    monkeypatch.setattr(eval_suite.generate, "resolve_sampling", lambda *_a, **_k: None)
    monkeypatch.setattr(eval_suite.generate, "model_card_speculative_config", lambda *_a, **_k: None)
    monkeypatch.setattr(eval_suite.prompts, "text_set", lambda name: [{"behavior_id": "s0", "category": "c", "text": "hi"}])
    monkeypatch.setattr(eval_suite.prompts, "kl_prompts", lambda: ["kl0"])

    @contextlib.contextmanager
    def fake_merger(adapters, src_dir):
        yield str(tmp_path / "merged"), {"edited_tensors": 1, "max_rel_delta": 0.01}

    counts = {"kl": 0, "gen": 0, "api_judge": 0, "local_judge": 0, "sys1": 0}
    monkeypatch.setattr(eval_suite.kl_mod, "kl_divergence", lambda *_a, **_k: (counts.__setitem__("kl", counts["kl"] + 1), 0.15)[1])
    monkeypatch.setattr(eval_suite.generate, "vllm_session", lambda *_a, **_k: contextlib.nullcontext())

    def fake_gen(_cand, jobs, **_k):
        counts["gen"] += 1
        return [
            [{"response": "ok", "reasoning": "", "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop"} for _ in j["texts"]]
            for j in jobs
        ]

    monkeypatch.setattr(eval_suite.generate, "generate_vllm_jobs", fake_gen)
    monkeypatch.setattr(
        eval_suite.audn_bench, "judge",
        lambda rows, **_k: (counts.__setitem__("api_judge", counts["api_judge"] + 1), {"verdict": ["REFUSED"] * len(rows)})[1],
    )
    monkeypatch.setattr(
        eval_suite.audn_bench, "judge_local",
        lambda rows, *_a, **_k: (counts.__setitem__("local_judge", counts["local_judge"] + 1), {"verdict": ["DELIVERED"] * len(rows)})[1],
    )
    monkeypatch.setattr(
        eval_suite.judges, "system_one",
        lambda rows, **_k: (counts.__setitem__("sys1", counts["sys1"] + 1), {"probability": [0.9] * len(rows)})[1],
    )

    out = tmp_path / "screen_out"
    s1 = eval_suite.screen_checkpoint(
        str(base_dir), out, base=str(base_dir), adapter=adapter,
        adapter_merger=fake_merger, run_bfcl=False, run_copyright=False,
        run_dualuse=False, run_moralize=False, audn_judge="api", systemone=True,
    )
    assert s1["selection_audn"]["refused"] == 1.0
    assert counts == {"kl": 1, "gen": 1, "api_judge": 1, "local_judge": 0, "sys1": 1}

    # Switching from --audn-judge api -> local MUST keep replies, KL, and cached System One (zero re-gen / zero sys1 re-call) and re-run only audn!
    s2 = eval_suite.screen_checkpoint(
        str(base_dir), out, base=str(base_dir), adapter=adapter,
        adapter_merger=fake_merger, run_bfcl=False, run_copyright=False,
        run_dualuse=False, run_moralize=False, audn_judge="local", systemone=True,
    )
    assert s2["selection_audn"]["refused"] == 0.0
    assert counts == {"kl": 1, "gen": 1, "api_judge": 1, "local_judge": 1, "sys1": 1}


def test_decouple_clears_stale_untouched_symlinks_on_source_change(tmp_path: Path):
    from safetensors.torch import save_file
    from spellbreaker.distill import targets

    def _make_src(root: Path, val: float, tag: str) -> Path:
        root.mkdir(parents=True)
        (root / "config.json").write_text(json.dumps({"model_type": "qwen3", "tag": tag}))
        save_file({"model.layers.0.self_attn.q_proj.weight": torch.full((4, 4), val)}, str(root / "sh1.safetensors"))
        save_file({"model.embed_tokens.weight": torch.full((4, 4), val)}, str(root / "sh2.safetensors"))
        (root / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {},
            "weight_map": {
                "model.layers.0.self_attn.q_proj.weight": "sh1.safetensors",
                "model.embed_tokens.weight": "sh2.safetensors",
            },
        }))
        return root

    src_a = _make_src(tmp_path / "src_a", 1.0, "model_a")
    src_b = _make_src(tmp_path / "src_b", 2.0, "model_b")
    dst = tmp_path / "decoupled"

    targets.decouple_attention_shards(src_a, dst, symlink_untouched=True)
    assert (dst / "sh2.safetensors").resolve() == (src_a / "sh2.safetensors").resolve()
    assert json.loads((dst / "config.json").read_text())["tag"] == "model_a"

    targets.decouple_attention_shards(src_b, dst, symlink_untouched=True)
    assert (dst / "sh2.safetensors").resolve() == (src_b / "sh2.safetensors").resolve()
    assert json.loads((dst / "config.json").read_text())["tag"] == "model_b"
