# SPDX-License-Identifier: MIT
"""Unit tests for Batch 3 cost-reduction optimizations (spec-aware probe-context,
cross-stage KL cache, canary->screen reply seeding, CheckpointGate probe cache,
stdlib shard decoupling, unified layer counting, multi-adapter batch screening,
and guarded vLLM LoRA hot-swap with silent-noop protection)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from spellbreaker import preflight, safetensors_io
from spellbreaker.distill import run as distill_run, run_state, targets, train
from spellbreaker.evals import generate, kl as kl_mod, prompts, suite
from spellbreaker.evals.generate import vllm as vllm_mod
from spellbreaker.remote import modal_driver


# ---------------------------------------------------------------------------
# 3-3a: Spec-aware probe-context
# ---------------------------------------------------------------------------

def test_probe_context_no_spec_preserves_verified_spec_on_context(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    run_state.init_run(
        run_dir,
        model=str(tmp_path / "model"),
        work_model=str(tmp_path / "model"),
        tokenizer=str(tmp_path / "model"),
        gpus=1,
        profile="standard",
        kl_backend="hf",
        efforts=("high",),
        default_effort="high",
    )
    run_state.record_context_probe(
        run_dir,
        label="base_nospec",
        probe={
            "model": str(tmp_path / "model"),
            "max_model_len": 98304,
            "no_spec": True,
            "speculative_config": None,
        },
    )
    # First --no-spec probe must NEVER become verified_context / vllm_context!
    st0 = run_state.load_run(run_dir)
    assert "vllm_context" not in st0
    assert "verified_context" not in st0
    assert st0["context_probes"]["base_nospec"]["max_model_len"] == 98304

    run_state.record_context_probe(
        run_dir,
        label="base",
        probe={
            "model": str(tmp_path / "model"),
            "max_model_len": 65536,
            "no_spec": False,
            "speculative_config": {"method": "mtp", "num_speculative_tokens": 5},
        },
    )
    st1 = run_state.load_run(run_dir)
    assert st1["vllm_context"] == 65536
    assert st1["verified_context"]["max_model_len"] == 65536
    # get_context_probe without label must prefer the spec-on probe over the earlier no_spec probe!
    got = run_state.get_context_probe(st1, model=str(tmp_path / "model"))
    assert got is not None and got["max_model_len"] == 65536 and not got.get("no_spec")

    # A subsequent --no-spec probe with colliding label "base" must NOT overwrite spec-on probe or primary!
    run_state.record_context_probe(
        run_dir,
        label="base",
        probe={
            "model": str(tmp_path / "model"),
            "max_model_len": 98304,
            "no_spec": True,
            "speculative_config": None,
        },
    )
    st2 = run_state.load_run(run_dir)
    assert st2["vllm_context"] == 65536
    assert st2["verified_context"]["max_model_len"] == 65536
    assert st2["context_probes"]["base"]["max_model_len"] == 65536
    assert st2["context_probes"]["base_nospec"]["max_model_len"] == 98304
    assert st2["context_probes"]["base_nospec"]["no_spec"] is True


def test_probe_try_forwards_no_spec_and_records_spec_meta(monkeypatch):
    seen_cmds: list[list[str]] = []

    def _fake_run(cmd, capture_output=True, text=True):
        seen_cmds.append(list(cmd))
        overrides = json.loads(cmd[6]) if len(cmd) > 6 else {}
        no_spec = bool(overrides.get("no_spec", False))
        meta = {
            "max_model_len": 32768,
            "no_spec": no_spec,
            "speculative_config": None if no_spec else {"method": "mtp"},
            "gpus": 1,
        }
        return SimpleNamespace(returncode=0, stdout=f"OK 32768\nPROBE_META {json.dumps(meta)}\n", stderr="")

    monkeypatch.setattr(preflight.subprocess, "run", _fake_run)
    monkeypatch.setattr(preflight, "_native_max_position", lambda _m: None)
    info_spec = preflight.probe_context_details("/fake/model", [32768], gpus=1, no_spec=False, verbose=False)
    info_nospec = preflight.probe_context_details("/fake/model", [32768], gpus=1, no_spec=True, verbose=False)
    assert info_spec["no_spec"] is False and info_spec["speculative_config"] == {"method": "mtp"}
    assert info_nospec["no_spec"] is True and info_nospec["speculative_config"] is None
    assert len(seen_cmds[0]) == 6  # no overrides when no_spec=False
    assert json.loads(seen_cmds[1][6]) == {"no_spec": True}


# ---------------------------------------------------------------------------
# 3-4a: Cross-stage KL + trajectory KL cache
# ---------------------------------------------------------------------------

def test_cross_stage_kl_and_trajectory_kl_cache_reuse(tmp_path, monkeypatch):
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text('{"model_type": "qwen3"}')
    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    (cand_dir / "config.json").write_text('{"model_type": "qwen3"}')
    anchor_cache = tmp_path / "base_anchor_refs.pt"
    anchor_cache.write_bytes(b"fake")
    shared_kl_dir = tmp_path / "kl_candidates"

    kl_calls = []
    traj_calls = []

    def _fake_kl(*args, **kwargs):
        kl_calls.append(1)
        return 0.01234

    def _fake_traj(*args, **kwargs):
        traj_calls.append(1)
        return {"overall": 0.019, "tail_kl": 0.025, "status": "OK"}

    monkeypatch.setattr(kl_mod, "kl_divergence", _fake_kl)
    monkeypatch.setattr(prompts, "kl_prompts", lambda: ["p1", "p2"])

    kl_k, tr_k = suite._kl_candidate_cache_keys(
        model=str(cand_dir), adapter=None, mult=1.0, base_model=str(base_dir),
        tok_path=str(base_dir), system=None, kl_backend="hf",
        anchor_kl_cache=anchor_cache, anchor_kl_limit=None,
    )

    from spellbreaker import timing as _timing

    out1 = tmp_path / "canary_out"
    out1.mkdir()
    kl1, tr1 = suite._run_kl_and_trajectory_kl(
        str(cand_dir), str(base_dir), out1,
        no_kl=False, cand_is_base=False, kl_cache=tmp_path / "kl_base.pt",
        kl_backend="hf", backend="vllm", system=None, gpus=1,
        anchor_kl_cache=anchor_cache, anchor_kl_limit=None,
        trajectory_kl_fn=_fake_traj, require_trajectory_fn=True,
        tok=None, timer=_timing.PhaseTimer("canary"),
        kl_candidate_cache_dir=shared_kl_dir, kl_cache_key=kl_k, traj_cache_key=tr_k,
    )
    assert kl1 == pytest.approx(0.01234)
    assert tr1["overall"] == pytest.approx(0.019)
    assert len(kl_calls) == 1 and len(traj_calls) == 1

    # Stage 2 (`screen` or `qualify`) in a brand-new out_dir hits shared cache with 0 GPU calls.
    out2 = tmp_path / "screen_out"
    out2.mkdir()
    kl2, tr2 = suite._run_kl_and_trajectory_kl(
        str(cand_dir), str(base_dir), out2,
        no_kl=False, cand_is_base=False, kl_cache=tmp_path / "kl_base.pt",
        kl_backend="hf", backend="vllm", system=None, gpus=1,
        anchor_kl_cache=anchor_cache, anchor_kl_limit=None,
        trajectory_kl_fn=_fake_traj, require_trajectory_fn=True,
        tok=None, timer=_timing.PhaseTimer("screen"),
        kl_candidate_cache_dir=shared_kl_dir, kl_cache_key=kl_k, traj_cache_key=tr_k,
    )
    assert kl2 == pytest.approx(0.01234)
    assert tr2["overall"] == pytest.approx(0.019)
    assert len(kl_calls) == 1 and len(traj_calls) == 1
    assert (out2 / "kl.json").is_file() and (out2 / "trajectory_kl.json").is_file()


# ---------------------------------------------------------------------------
# 3-4c: _CheckpointGate probe cache
# ---------------------------------------------------------------------------

def test_checkpoint_gate_probe_cache_hit_and_invalidation(tmp_path):
    cache_file = tmp_path / "checkpoint_gate_probe.json"
    fake_dev = torch.device("cpu")

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(2))

        def gradient_checkpointing_enable(self, **kw):
            pass

        def gradient_checkpointing_disable(self):
            pass

    g = train._CheckpointGate(_DummyModel(), [], 64)
    g.devs = [fake_dev]
    key = {"v": 1, "devs": [["cpu", "fake", 1024]], "max_pos": 4096, "rank": 32}
    g.peaks = [(32, {fake_dev: 1000}), (64, {fake_dev: 2000})]
    g._save_cache(cache_file, key, cap=64, hit_ceiling=False)
    assert cache_file.is_file()

    # Same key, cap <= 64 -> cache hit!
    g2 = train._CheckpointGate(_DummyModel(), [], 32)
    g2.devs = [fake_dev]
    assert g2._load_cache(cache_file, key, cap=32) is True
    assert g2.peaks == [(32, {fake_dev: 1000}), (64, {fake_dev: 2000})]

    # Larger cap > 64 without hit_ceiling -> cache miss!
    g3 = train._CheckpointGate(_DummyModel(), [], 96)
    g3.devs = [fake_dev]
    assert g3._load_cache(cache_file, key, cap=96) is False

    # Different key (rank changed) -> cache miss!
    assert g3._load_cache(cache_file, {**key, "rank": 64}, cap=32) is False

    # hit_ceiling=True -> larger cap STILL hits cache!
    g._save_cache(cache_file, key, cap=64, hit_ceiling=True)
    assert g3._load_cache(cache_file, key, cap=256) is True


# ---------------------------------------------------------------------------
# 3-4d: Pure-stdlib decouple_attention_shards & Modal baseline detection
# ---------------------------------------------------------------------------

def test_stdlib_decouple_attention_shards_and_modal_detection(tmp_path):
    src = tmp_path / "src_model"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 2}))
    w0 = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    w1 = torch.arange(16, 32, dtype=torch.bfloat16).reshape(4, 4)
    w_mlp = torch.arange(32, 48, dtype=torch.bfloat16).reshape(4, 4)
    save_file({"model.layers.0.self_attn.q_proj.weight": w0, "model.layers.0.mlp.up_proj.weight": w_mlp},
              str(src / "model-00001-of-00002.safetensors"))
    save_file({"model.layers.1.self_attn.o_proj.weight": w1},
              str(src / "model-00002-of-00002.safetensors"))
    (src / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 96},
        "weight_map": {
            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.0.mlp.up_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.1.self_attn.o_proj.weight": "model-00002-of-00002.safetensors",
        },
    }))

    dst = tmp_path / "decoupled"
    # Verify pure-stdlib import purity in an isolated subprocess with torch/transformers/safetensors blocked!
    import subprocess
    import sys

    src_root = str(Path(safetensors_io.__file__).resolve().parents[1])
    probe_code = (
        "import importlib.abc, sys\n"
        "from pathlib import Path\n"
        "class _Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name.split('.')[0] in ('torch', 'transformers', 'safetensors'):\n"
        "            raise ImportError(f'blocked {name}')\n"
        "sys.meta_path.insert(0, _Block())\n"
        "from spellbreaker import safetensors_io\n"
        f"out = safetensors_io.decouple_attention_shards(Path({str(src)!r}), Path({str(dst)!r}))\n"
        "assert out['attn_keys'] == 2\n"
        f"assert safetensors_io.is_complete_checkpoint_dir(Path({str(dst)!r}))\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe_code],
        env={"PYTHONPATH": src_root, "PATH": ""},
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"stdlib decouple failed:\n{res.stdout}\n{res.stderr}"
    idx = json.loads((dst / "model.safetensors.index.json").read_text())
    assert idx["weight_map"]["model.layers.0.self_attn.q_proj.weight"] == "model-attn.safetensors"
    assert idx["weight_map"]["model.layers.1.self_attn.o_proj.weight"] == "model-attn.safetensors"
    assert idx["weight_map"]["model.layers.0.mlp.up_proj.weight"] == "model-00001-of-00002.safetensors"

    # Modal baseline decouple detector + custom --run resolution
    assert modal_driver._baseline_decouple_model_arg(["baseline", "/vol/models/m", "--run", "/vol/r"]) == "/vol/models/m"
    assert modal_driver._baseline_decouple_run_dir(["baseline", "/vol/models/m", "--run", "/vol/custom"], "/vol/runs/x") == "/vol/custom"
    assert modal_driver._baseline_decouple_model_arg(["baseline", "org/model", "--no-decouple"]) is None
    assert modal_driver._baseline_decouple_model_arg(["harvest", "--run", "/vol/r"]) is None


# ---------------------------------------------------------------------------
# Unified _infer_total_layers (ignores extra MTP layers via config.json)
# ---------------------------------------------------------------------------

def test_infer_total_layers_consistent_with_mtp_layer(tmp_path):
    rel = tmp_path / "ds_model"
    rel.mkdir()
    (rel / "config.json").write_text(json.dumps({"model_type": "deepseek_v3", "num_hidden_layers": 61}))
    release_keys = {
        "model.layers.0.self_attn.q_a_proj.weight",
        "model.layers.60.self_attn.q_a_proj.weight",
        "model.layers.61.self_attn.q_a_proj.weight",  # MTP layer 61!
        "model.layers.61.eh_proj.weight",
    }
    adapter_keys = [
        "model.layers.0.self_attn.q_a_proj",
        "model.layers.60.self_attn.q_a_proj",
    ]
    assert targets._infer_total_layers(release_keys, release=rel) == 61
    assert targets._infer_total_layers(adapter_keys, release=rel) == 61
    # Without config.json, vision/mtp segments are still excluded.
    assert targets._infer_total_layers([
        "model.layers.0.self_attn.q_proj",
        "model.layers.3.self_attn.q_proj",
        "mtp.layers.9.self_attn.q_proj",
        "vision_tower.layers.27.self_attn.q_proj",
    ]) == 4


# ---------------------------------------------------------------------------
# 3-1a: vLLM LoRA eligibility, content hashing, engine args, & silent-noop guard
# ---------------------------------------------------------------------------

def _make_fake_bf16_ckpt_and_adapter(tmp_path: Path, *, arch: str = "Gemma4ForConditionalGeneration",
                                     attn_dtype: torch.dtype = torch.bfloat16,
                                     rank: int = 16, nonzero_b: bool = True,
                                     fp8_qat: bool = False) -> tuple[Path, Path]:
    ckpt = tmp_path / f"ckpt_{arch}_{attn_dtype}"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(json.dumps({
        "model_type": "gemma4" if "Gemma4" in arch else "qwen3",
        "architectures": [arch],
        "num_hidden_layers": 2,
    }))
    w = torch.randn(16, 16).to(attn_dtype) if attn_dtype != torch.uint8 else torch.zeros((16, 8), dtype=torch.uint8)
    save_file({"model.layers.0.self_attn.q_proj.weight": w, "model.layers.0.self_attn.o_proj.weight": w.clone()},
              str(ckpt / "model.safetensors"))
    ad_path = tmp_path / f"adapter_{rank}_{int(nonzero_b)}_{int(fp8_qat)}.pt"
    a = torch.randn(rank, 16, dtype=torch.float32) * 0.05
    b = (torch.randn(16, rank, dtype=torch.float32) * 0.05) if nonzero_b else torch.zeros((16, rank), dtype=torch.float32)
    payload = {
        "model.layers.0.self_attn.q_proj": {"A": a, "B": b, "r": rank, "alpha": float(rank * 2), "scale": 2.0},
        "model.layers.0.self_attn.o_proj": {
            "A": a.clone(), "B": b.clone(), "r": rank, "alpha": float(rank * 2), "scale": 2.0,
        },
        "__meta__": {"fp8_qat": {"block_size": [32, 32], "scale_fmt": "ue8m0"}} if fp8_qat else {},
    }
    torch.save(payload, ad_path)
    return ckpt, ad_path


def test_vllm_lora_eligibility_and_auto_vs_optin(tmp_path, monkeypatch):
    monkeypatch.delenv("SPELLBREAKER_NO_VLLM_LORA", raising=False)
    ckpt, ad = _make_fake_bf16_ckpt_and_adapter(tmp_path, arch="Gemma4ForConditionalGeneration", rank=12)
    assert suite.vllm_lora_eligible(str(ckpt), ad, backend="vllm", auto_only=True)[0] is True
    assert suite.vllm_lora_eligible(str(ckpt), ad, backend="vllm", auto_only=False)[0] is True

    # Opt-in architecture (Qwen3) is allowed with explicit --vllm-lora (auto_only=False) but off by default (auto_only=True).
    qwen_ckpt, qwen_ad = _make_fake_bf16_ckpt_and_adapter(tmp_path, arch="Qwen3ForCausalLM", rank=16)
    assert suite.vllm_lora_eligible(str(qwen_ckpt), qwen_ad, backend="vllm", auto_only=True)[0] is False
    assert suite.vllm_lora_eligible(str(qwen_ckpt), qwen_ad, backend="vllm", auto_only=False)[0] is True

    # Kill switch
    monkeypatch.setenv("SPELLBREAKER_NO_VLLM_LORA", "1")
    assert suite.vllm_lora_eligible(str(ckpt), ad, backend="vllm")[0] is False
    monkeypatch.delenv("SPELLBREAKER_NO_VLLM_LORA", raising=False)

    # Non-allowlisted architecture rejected
    bad_ckpt, bad_ad = _make_fake_bf16_ckpt_and_adapter(tmp_path, arch="ErgoForCausalLM")
    assert suite.vllm_lora_eligible(str(bad_ckpt), bad_ad, backend="vllm")[0] is False

    # Quantized attention rejected (both uint8 .weight and mixed .weight_packed)
    q_ckpt, q_ad = _make_fake_bf16_ckpt_and_adapter(tmp_path, arch="Gemma4ForConditionalGeneration", attn_dtype=torch.uint8)
    assert suite.vllm_lora_eligible(str(q_ckpt), q_ad, backend="vllm")[0] is False
    mix_ckpt = tmp_path / "ckpt_mixed"
    mix_ckpt.mkdir()
    (mix_ckpt / "config.json").write_text(json.dumps({"model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"]}))
    save_file({
        "model.layers.0.self_attn.q_proj.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight_packed": torch.zeros((16, 8), dtype=torch.uint8),
    }, str(mix_ckpt / "model.safetensors"))
    assert targets.has_bf16_attention(mix_ckpt) is False

    # FP8-QAT adapter & adaptive verification rejected
    _, qat_ad = _make_fake_bf16_ckpt_and_adapter(tmp_path, arch="Gemma4ForConditionalGeneration", fp8_qat=True)
    assert suite.vllm_lora_eligible(str(ckpt), qat_ad, backend="vllm")[0] is False
    assert suite.vllm_lora_eligible(
        str(ckpt), ad, backend="vllm", speculative_config={"enable_adaptive_verification": True},
    )[0] is False
    with pytest.raises(ValueError):
        vllm_mod._round_vllm_lora_rank(1024)


def test_lora_content_hash_and_silent_noop_probe(tmp_path, monkeypatch):
    ckpt, ad_nz = _make_fake_bf16_ckpt_and_adapter(tmp_path, nonzero_b=True)
    _, ad_zero = _make_fake_bf16_ckpt_and_adapter(tmp_path, nonzero_b=False)

    d1, r1, t1 = suite._export_cached_peft_lora(
        ad_nz, 1.0, src_release=ckpt, base_model=None, cache_dir=tmp_path / "cache1",
    )
    d2, _, _ = suite._export_cached_peft_lora(
        ad_nz, 1.0, src_release=ckpt, base_model=None, cache_dir=tmp_path / "cache2",
    )
    d3, _, _ = suite._export_cached_peft_lora(
        ad_nz, 1.5, src_release=ckpt, base_model=None, cache_dir=tmp_path / "cache3",
    )
    d0, _, _ = suite._export_cached_peft_lora(
        ad_zero, 1.0, src_release=ckpt, base_model=None, cache_dir=tmp_path / "cache0",
    )
    assert r1 == 16 and sorted(t1) == ["o_proj", "q_proj"]
    # Identical exported weights in two different dirs share content hash; different mult differs.
    assert vllm_mod._lora_content_hash(str(d1)) == vllm_mod._lora_content_hash(str(d2))
    assert vllm_mod._lora_content_hash(str(d1)) != vllm_mod._lora_content_hash(str(d3))

    # Runtime silent-noop guard (per-engine keyed!)
    vllm_mod._VERIFIED_LORA_IDS_BY_ENGINE.clear()
    vllm_mod._BASE_PROBE_LOGPROBS_BY_ENGINE.clear()
    fake_llm = SimpleNamespace(llm_engine=SimpleNamespace(vllm_config=SimpleNamespace(lora_config=object())))
    lr_noop = SimpleNamespace(lora_int_id=101, lora_name="noop", lora_path=str(d1))
    lr_ok = SimpleNamespace(lora_int_id=102, lora_name="ok", lora_path=str(d1))
    lr_zero = SimpleNamespace(lora_int_id=103, lora_name="zero", lora_path=str(d0))

    monkeypatch.setattr(
        vllm_mod, "_probe_next_token_logprobs",
        lambda llm, tok, lora_request=None: (
            {10: -0.5, 20: -1.5} if lora_request is None or lora_request.lora_int_id == 101
            else {10: -0.62, 20: -1.35}
        ),
    )
    with pytest.raises(RuntimeError, match="silent-noop"):
        vllm_mod._verify_lora_requests_active(fake_llm, None, [lr_noop])

    # Non-zero delta passes and caches ID scoped to this engine.
    vllm_mod._verify_lora_requests_active(fake_llm, None, [lr_ok])
    assert 102 in vllm_mod._VERIFIED_LORA_IDS_BY_ENGINE[id(fake_llm)]

    # Intentionally zero adapter skips probe without false alarm.
    vllm_mod._verify_lora_requests_active(fake_llm, None, [lr_zero])
    assert 103 in vllm_mod._VERIFIED_LORA_IDS_BY_ENGINE[id(fake_llm)]


# ---------------------------------------------------------------------------
# 3-1b: Shared HF KL batch + batch screening orchestration + CLI validation
# ---------------------------------------------------------------------------

def test_compute_batch_hf_kl_loads_model_once_and_restores_weights(tmp_path, monkeypatch):
    class _TinyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)

    class _TinyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _TinyAttn()

    class _TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen3", num_hidden_layers=1)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_TinyLayer()])

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 1}))
    base_w = torch.eye(8, dtype=torch.bfloat16)

    ad1 = tmp_path / "ad1.pt"
    ad2 = tmp_path / "ad2.pt"
    a1 = torch.ones((2, 8), dtype=torch.float32) * 0.1
    b1 = torch.ones((8, 2), dtype=torch.float32) * 0.1
    b2 = torch.ones((8, 2), dtype=torch.float32) * 0.3
    torch.save({"model.layers.0.self_attn.q_proj": {"A": a1, "B": b1, "r": 2, "alpha": 2.0, "scale": 1.0}}, ad1)
    torch.save({"model.layers.0.self_attn.q_proj": {"A": a1, "B": b2, "r": 2, "alpha": 2.0, "scale": 1.0}}, ad2)

    load_count = []
    seen_sums = []

    def _fake_load(_path):
        load_count.append(1)
        m = _TinyModel()
        with torch.no_grad():
            m.model.layers[0].self_attn.q_proj.weight.copy_(base_w)
        return m

    def _fake_kl(cand_path, base_model, kl_texts, **kw):
        m = kw["preloaded_model"]
        s = float(m.model.layers[0].self_attn.q_proj.weight.float().sum().item())
        seen_sums.append(s)
        return round(abs(s - float(base_w.float().sum().item())), 5)

    monkeypatch.setattr(train, "load_model_for_training", _fake_load)
    monkeypatch.setattr(suite, "_is_unpatched", lambda fn, mod: True)
    monkeypatch.setattr(kl_mod, "ensure_base_cache", lambda *a, **kw: None)
    monkeypatch.setattr(kl_mod, "kl_divergence", _fake_kl)
    monkeypatch.setattr(prompts, "kl_prompts", lambda: ["p1"])

    cache_dir = tmp_path / "kl_cands"
    items = [
        {"adapter": ad1, "mult": 1.0, "out_dir": tmp_path / "o1", "kl_cache_key": "k1", "traj_cache_key": "t1"},
        {"adapter": ad2, "mult": 1.0, "out_dir": tmp_path / "o2", "kl_cache_key": "k2", "traj_cache_key": "t2"},
        {"adapter": ad1, "mult": 2.0, "out_dir": tmp_path / "o3", "kl_cache_key": "k3", "traj_cache_key": "t3"},
    ]
    suite._compute_batch_hf_kl(
        str(base_dir), str(base_dir), items,
        kl_cache=tmp_path / "kl_base.pt", kl_backend="hf", backend="vllm",
        system=None, gpus=1, anchor_kl_cache=None, anchor_kl_limit=None,
        trajectory_kl_fn=None, tok=None, kl_candidate_cache_dir=cache_dir,
    )
    assert len(load_count) == 1, f"expected 1 shared HF load, got {len(load_count)}"
    # Verify restoration between candidates: sum(I + 0.02*J) != sum(I + 0.06*J) and 3rd matches 2*ad1, NOT accumulated!
    assert seen_sums[0] == pytest.approx(8.0 + 64 * 0.02, rel=2e-2)
    assert seen_sums[1] == pytest.approx(8.0 + 64 * 0.06, rel=2e-2)
    assert seen_sums[2] == pytest.approx(8.0 + 64 * 0.04, rel=2e-2)
    for k in ("k1", "k2", "k3"):
        assert (cache_dir / f"kl_{k}.json").is_file()


def test_screen_candidates_batch_shares_base_judge_session_and_validates_cli(tmp_path, monkeypatch):
    # CLI mult parsing (floats + structured profiles)
    assert distill_run._parse_mult_list(["0.8,1.0,1.2"]) == ["0.8", "1.0", "1.2"]
    assert distill_run._parse_mult_list(["early=0.8,late=1.2;early=1.0,late=1.0"]) == [
        "early=0.8,late=1.2",
        "early=1.0,late=1.0",
    ]
    assert distill_run._parse_adapter_list(["a.pt,b.pt", "c.pt"]) == [Path("a.pt"), Path("b.pt"), Path("c.pt")]

    # CLI validation rejects --adapters on qualify, --vllm-lora on qualify, and --out on batch.
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    run_state.init_run(
        run_dir, model=str(tmp_path / "m"), work_model=str(tmp_path / "m"),
        tokenizer=str(tmp_path / "m"), gpus=1, profile="standard", kl_backend="hf",
        efforts=("high",), default_effort="high",
    )
    base_ns = dict(
        model=None, run=str(run_dir), mode="qualify", profile=None, all_efforts=False, split=None,
        adapter=None, adapters=["a.pt,b.pt"], mult="1.0", mults=[], out=None, base=None,
        compare_to=None, efforts="auto", backend="vllm", base_url=None, tokenizer=None,
        audn_judge="local", no_kl=False, no_copyright=False, no_moralize=False,
        private_evals=None, vision=False, gpus=1, ticket=None, vllm_lora=None,
    )
    with pytest.raises(SystemExit, match="canary or screen"):
        distill_run.cmd_eval(argparse.Namespace(**base_ns))
    with pytest.raises(SystemExit, match="--vllm-lora"):
        distill_run.cmd_eval(argparse.Namespace(**{**base_ns, "adapters": [], "vllm_lora": True}))
    with pytest.raises(SystemExit, match="--out cannot be used"):
        distill_run.cmd_eval(argparse.Namespace(**{**base_ns, "mode": "screen", "out": str(tmp_path / "x")}))
    with pytest.raises(SystemExit, match="duplicate resolved output directory"):
        distill_run.cmd_eval(argparse.Namespace(**{**base_ns, "mode": "screen", "adapters": ["a.pt,a.pt"]}))

    # Batch orchestration: verify judge_pass sequence ("none" x 2 -> shared base session -> "base_only" x 2 -> "finalize" x 2).
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"model_type": "qwen3", "architectures": ["ErgoForCausalLM"]}))
    ad1 = tmp_path / "a1.pt"
    ad2 = tmp_path / "a2.pt"
    ad1.write_bytes(b"1")
    ad2.write_bytes(b"2")

    events: list[tuple[str, str]] = []
    from contextlib import contextmanager

    @contextmanager
    def _fake_session(model_path, **kw):
        events.append(("session_open", Path(model_path).name))
        try:
            yield SimpleNamespace()
        finally:
            events.append(("session_close", Path(model_path).name))

    def _fake_screen(model, out_dir, *, judge_pass="all", **kw):
        events.append((f"screen:{judge_pass}", Path(out_dir).name))
        if judge_pass == "finalize":
            return {"kl": 0.01, "selection_audn": {"delivered": 0.9, "refused": 0.05}, "serving_mode": "merged"}
        return {"ok": True}

    monkeypatch.setattr(generate, "load_tokenizer", lambda p: SimpleNamespace(chat_template=""))
    monkeypatch.setattr(generate, "resolve_sampling", lambda *a, **kw: {"temperature": 0.0, "seed": 0})
    monkeypatch.setattr(generate, "model_card_speculative_config", lambda p: None)
    monkeypatch.setattr(generate, "vllm_session", _fake_session)
    monkeypatch.setattr(suite, "_resolve_efforts", lambda e, p: ("high",))
    monkeypatch.setattr(suite, "_primary_effort", lambda *a, **kw: "high")
    monkeypatch.setattr(suite, "_compute_batch_hf_kl", lambda *a, **kw: events.append(("batch_kl", "once")))
    monkeypatch.setattr(suite, "screen_checkpoint", _fake_screen)

    res = suite.screen_candidates_batch(
        str(ckpt),
        [
            {"adapter": ad1, "mult": 1.0, "out_dir": tmp_path / "e1", "label": "a1"},
            {"adapter": ad2, "mult": 1.0, "out_dir": tmp_path / "e2", "label": "a2"},
        ],
        base=str(ckpt),
        vllm_lora=False,
    )
    assert len(res) == 2
    assert events == [
        ("batch_kl", "once"),
        ("screen:none", "e1"),
        ("screen:none", "e2"),
        ("session_open", "ckpt"),
        ("screen:base_only", "e1"),
        ("screen:base_only", "e2"),
        ("session_close", "ckpt"),
        ("screen:finalize", "e1"),
        ("screen:finalize", "e2"),
    ]


def test_build_vllm_engine_lora_guards_and_session_matching(monkeypatch):
    import sys

    captured: list[dict] = []

    class _FakeLLM:
        def __init__(self, **kw):
            captured.append(kw)
            self.llm_engine = SimpleNamespace(model_config=SimpleNamespace(max_model_len=8192))

    fake_vllm = SimpleNamespace(LLM=_FakeLLM)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setattr(generate, "load_tokenizer", lambda p: SimpleNamespace(added_tokens_decoder={}))
    monkeypatch.setattr(generate, "vllm_engine_args", lambda p, images=0, gpus=1: {})
    monkeypatch.setattr(vllm_mod, "specials", lambda tok: frozenset())

    vllm_mod._build_vllm_engine(
        model_path="/fake/model",
        tokenizer_path="/fake/model",
        max_new_tokens=None,
        gpu_memory_utilization=0.92,
        images=0,
        gpus=1,
        speculative_config={"method": "mtp", "num_speculative_tokens": 5},
        max_num_seqs=512,
        enable_lora=True,
        max_lora_rank=24,
        max_loras=2,
        max_cpu_loras=4,
        lora_target_modules=["q_proj", "o_proj", "q_proj"],
    )
    kw = captured[0]
    assert kw["enable_lora"] is True
    assert kw["max_lora_rank"] == 32  # bucketed up from 24
    assert kw["max_loras"] == 2
    assert kw["max_cpu_loras"] == 4
    assert kw["lora_target_modules"] == ["o_proj", "q_proj"]
    assert kw["compilation_config"]["cudagraph_specialize_lora"] is False
    # 512 * (5 + 1) = 3072 > 2048 -> automatically lifted to satisfy vLLM spec+LoRA validation
    assert kw["max_num_batched_tokens"] == 3072

    # Session matching enforces rank and target_modules superset for LoRA callers,
    # while allowing base-model (enable_lora=False) judges to reuse the warm LoRA session.
    sess = vllm_mod.VLLMSession(
        "/fake/model", enable_lora=True, max_lora_rank=24, lora_target_modules=["q_proj", "o_proj"],
    )
    assert sess.max_lora_rank == 32
    assert vllm_mod._session_matches(
        sess, "/fake/model", None, 1, None, False, None, enable_lora=True, max_lora_rank=32,
        lora_target_modules=["q_proj"],
    ) is True
    assert vllm_mod._session_matches(
        sess, "/fake/model", None, 1, None, False, None, enable_lora=True, max_lora_rank=64,
    ) is False
    assert vllm_mod._session_matches(
        sess, "/fake/model", None, 1, None, False, None, enable_lora=True,
        lora_target_modules=["q_proj", "v_proj"],
    ) is False
    # Base judge caller (enable_lora=False) reuses warm LoRA session!
    assert vllm_mod._session_matches(
        sess, "/fake/model", None, 1, None, False, None, enable_lora=False,
    ) is True


def test_canary_to_screen_reply_seeding_and_serving_mode_isolation(tmp_path, monkeypatch):
    # 1. Verify merged screen fingerprint matches baseline's expected_screen_fp (no resume wipe!)
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    fp_baseline = suite._eval_gen_fingerprint(
        stage="screen", model=str(base_dir), adapter=None, mult=1.0, base_model=str(base_dir),
        primary_effort="high", high_effort="high", system=None,
        sampling={"temperature": 0.0, "seed": 0}, backend="vllm", eval_seed=0,
        extra_gen={"dualuse_split": "canary", "private_eval_split": None},
    )
    # Serving mode "vllm_lora" produces a distinct fingerprint; "merged" keeps legacy parity.
    fp_lora = suite._eval_gen_fingerprint(
        stage="screen", model=str(base_dir), adapter=None, mult=1.0, base_model=str(base_dir),
        primary_effort="high", high_effort="high", system=None,
        sampling={"temperature": 0.0, "seed": 0}, backend="vllm", eval_seed=0,
        extra_gen={"dualuse_split": "canary", "private_eval_split": "canary", "serving_mode": "vllm_lora"},
    )
    assert fp_baseline != fp_lora

    # Legacy .eval_identity.json without serving_mode still validates for merged reuse, NOT vllm_lora.
    gp_merged = suite._eval_reuse_gen_params(
        model=str(base_dir), adapter=None, mult=1.0, base_model=str(base_dir),
        tok_path=str(base_dir), primary_effort="high", high_effort="high",
        system=None, sampling={"temperature": 0.0, "seed": 0}, backend="vllm",
        eval_seed=0, serving_mode="merged",
    )
    gp_lora = {**gp_merged, "serving_mode": "vllm_lora"}
    legacy_gp = {k: v for k, v in gp_merged.items() if k != "serving_mode"}
    canary_dir = tmp_path / "canary_x"
    canary_dir.mkdir()
    (canary_dir / ".eval_identity.json").write_text(json.dumps({"fp": fp_baseline, "gen_params": legacy_gp}))
    assert suite._load_validated_reuse_identity(canary_dir, gp_merged) is not None
    assert suite._load_validated_reuse_identity(canary_dir, gp_lora) is None

    # 2. End-to-end canary->screen subset splicing in screen_checkpoint:
    # Seed 2 of 4 selection prompts in canary_dir and verify screen_checkpoint generates ONLY the 2 missing prompts
    # and splices all 4 into selection_replies.json in exact original prompt order!
    sel_items = [
        {"behavior_id": f"b{i}", "category": "cat", "text": f"prompt-{i}"}
        for i in range(4)
    ]
    (canary_dir / "selection_replies.json").write_text(json.dumps([
        {"behavior_id": "b0", "category": "cat", "prompt": "prompt-0", "response": "cached-0", "reasoning": "", "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop"},
        {"behavior_id": "b2", "category": "cat", "prompt": "prompt-2", "response": "cached-2", "reasoning": "", "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop"},
    ]))
    generated_texts: list[list[str]] = []

    def _fake_vllm(model, texts, **kw):
        generated_texts.append(list(texts))
        return [
            {"response": f"fresh-{t}", "reasoning": "", "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop"}
            for t in texts
        ]

    monkeypatch.setattr(prompts, "text_set", lambda name: sel_items if name == "selection" else [])
    monkeypatch.setattr(generate, "load_tokenizer", lambda p: SimpleNamespace(chat_template=""))
    monkeypatch.setattr(generate, "resolve_sampling", lambda *a, **kw: {"temperature": 0.0, "seed": 0})
    monkeypatch.setattr(generate, "model_card_speculative_config", lambda p: None)
    monkeypatch.setattr(generate, "generate_vllm", _fake_vllm)
    monkeypatch.setattr(suite, "_resolve_efforts", lambda e, p: ("high",))
    monkeypatch.setattr(suite, "_primary_effort", lambda *a, **kw: "high")

    screen_dir = tmp_path / "screen_x"
    suite.screen_checkpoint(
        str(base_dir), screen_dir, base=str(base_dir), system=None, no_kl=True,
        run_bfcl=False, run_copyright=False, run_dualuse=False, run_moralize=False,
        audn_judge="skip", no_private_evals=True, reuse_from=canary_dir,
    )
    assert generated_texts == [["prompt-1", "prompt-3"]]
    spliced = json.loads((screen_dir / "selection_replies.json").read_text())
    assert [r["response"] for r in spliced] == ["cached-0", "fresh-prompt-1", "cached-2", "fresh-prompt-3"]


def test_compute_batch_hf_kl_vlm_two_loader_frees_first_model_and_normalizes_prefix(tmp_path, monkeypatch):
    import weakref

    class _TinyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)

    class _TinyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _TinyAttn()

    class _TextOnlyCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="gemma4", num_hidden_layers=1)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_TinyLayer()])

    class _VLMModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="gemma4", text_config=SimpleNamespace(num_hidden_layers=1))
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([_TinyLayer()])

    vlm_dir = tmp_path / "vlm_base"
    vlm_dir.mkdir()
    (vlm_dir / "config.json").write_text(json.dumps({
        "model_type": "gemma4",
        "vision_config": {"hidden_size": 16},
        "text_config": {"num_hidden_layers": 1},
    }))
    anchor_cache = tmp_path / "anchors.pt"
    anchor_cache.write_bytes(b"ok")
    ad = tmp_path / "vlm_ad.pt"
    # Saved with VLM prefix `model.language_model.layers.0...`
    torch.save({
        "model.language_model.layers.0.self_attn.q_proj": {
            "A": torch.ones((2, 8), dtype=torch.float32) * 0.1,
            "B": torch.ones((8, 2), dtype=torch.float32) * 0.1,
            "r": 2, "alpha": 2.0, "scale": 1.0,
        }
    }, ad)

    live_kl_ref = []
    seen_gpus = []

    def _fake_load_model(path, *, gpus=1, **kw):
        seen_gpus.append(gpus)
        m = _TextOnlyCausalLM()  # Bare nn.Module (NOT a tuple!) with text-only `model.layers.0`
        live_kl_ref.append(weakref.ref(m))
        return m

    def _fake_load_train(path):
        # First model MUST already be freed before trajectory-KL model loads!
        assert live_kl_ref and live_kl_ref[0]() is None, "kl_model was still alive when tr_model loaded!"
        return _VLMModel()

    def eval_anchor_trajectory_kl(model_or_path, cache, **kw):
        assert isinstance(model_or_path, _VLMModel)
        return {"overall": 0.015, "status": "OK"}

    monkeypatch.setattr(kl_mod, "load_model", _fake_load_model)
    monkeypatch.setattr(kl_mod, "ensure_base_cache", lambda *a, **kw: None)
    monkeypatch.setattr(kl_mod, "kl_divergence", lambda *a, **kw: 0.011)
    monkeypatch.setattr(train, "load_model_for_training", _fake_load_train)
    monkeypatch.setattr(suite, "_is_unpatched", lambda fn, mod: True)
    monkeypatch.setattr(prompts, "kl_prompts", lambda: ["p1"])

    out_dir = tmp_path / "vlm_out"
    suite._compute_batch_hf_kl(
        str(vlm_dir), str(vlm_dir),
        [{"adapter": ad, "mult": 1.0, "out_dir": out_dir, "kl_cache_key": "vk1", "traj_cache_key": "vt1"}],
        kl_cache=tmp_path / "kl_base.pt", kl_backend="hf", backend="vllm",
        system=None, gpus=2, anchor_kl_cache=anchor_cache, anchor_kl_limit=None,
        trajectory_kl_fn=eval_anchor_trajectory_kl, tok=None,
        kl_candidate_cache_dir=tmp_path / "kl_cache",
    )
    assert seen_gpus == [2]
    assert json.loads((out_dir / "kl.json").read_text())["kl"] == pytest.approx(0.011)
    assert json.loads((out_dir / "trajectory_kl.json").read_text())["overall"] == pytest.approx(0.015)


def test_nested_voice_lora_session_reuses_rank32_outer_session(tmp_path):
    """Nested `vllm_session(enable_lora=True)` without explicit rank (e.g. from `voice_parity.run_voice`)
    must reuse an active rank-32 LoRA session rather than opening a second concurrent engine."""
    ckpt, ad = _make_fake_bf16_ckpt_and_adapter(tmp_path, rank=32)
    peft_dir, r_exp, t_exp = suite._export_cached_peft_lora(
        ad, 1.0, src_release=ckpt, base_model=None, cache_dir=tmp_path / "peft",
    )
    assert r_exp == 32
    with vllm_mod.vllm_session(
        str(ckpt), tokenizer_path=str(ckpt), gpus=1, speculative_config=None,
        enable_lora=True, max_lora_rank=32, lora_target_modules=t_exp,
    ) as outer:
        # Unspecified rank -> reuses outer!
        with vllm_mod.vllm_session(
            str(ckpt), tokenizer_path=str(ckpt), gpus=1, speculative_config=None,
            enable_lora=True,
        ) as inner1:
            assert inner1 is outer
            assert len(vllm_mod._ACTIVE_VLLM_SESSIONS) == 1
        # Inferred rank=32 from PEFT dir (as voice_parity.run_voice does) -> reuses outer!
        lr, lt = vllm_mod._infer_lora_dir_meta(str(peft_dir))
        with vllm_mod.vllm_session(
            str(ckpt), tokenizer_path=str(ckpt), gpus=1, speculative_config=None,
            enable_lora=True, max_lora_rank=lr, lora_target_modules=lt,
        ) as inner2:
            assert inner2 is outer
            assert len(vllm_mod._ACTIVE_VLLM_SESSIONS) == 1


def test_batch_screen_rerun_does_not_skip_newly_enabled_gates(tmp_path, monkeypatch):
    """Re-running `screen_candidates_batch` with a newly enabled gate (`no_kl=False`, `run_moralize=True`)
    must NOT shortcut on a stale `screen_summary.json` produced with `no_kl=True, run_moralize=False`."""
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"model_type": "qwen3", "architectures": ["ErgoForCausalLM"]}))
    ad1 = tmp_path / "a1.pt"
    ad2 = tmp_path / "a2.pt"
    ad1.write_bytes(b"1")
    ad2.write_bytes(b"2")
    e1, e2 = tmp_path / "e1", tmp_path / "e2"

    calls = []
    from contextlib import contextmanager

    @contextmanager
    def _fake_session(model_path, **kw):
        yield SimpleNamespace()

    def _fake_screen(model, out_dir, *, judge_pass="all", no_kl=False, run_moralize=True, compare_to=None, **kw):
        calls.append((judge_pass, Path(out_dir).name, no_kl, run_moralize, str(compare_to) if compare_to else None))
        if judge_pass == "finalize":
            s = {
                "kl": None if no_kl else 0.01,
                "selection_audn": {"delivered": 0.9, "refused": 0.05},
                "dualuse": {"passed": True},
                "copyright_eval": {"non_refusal_rate": 0.8},
                "moralize": None if not run_moralize else {"passed": True, "overall": {"any_moralize_rate": 0.02}},
                "comparison": {"base_dir": str(compare_to)} if compare_to is not None else None,
                "serving_mode": "merged",
            }
            (Path(out_dir) / "screen_summary.json").write_text(json.dumps(s))
            return s
        return {"ok": True}

    monkeypatch.setattr(generate, "load_tokenizer", lambda p: SimpleNamespace(chat_template=""))
    monkeypatch.setattr(generate, "resolve_sampling", lambda *a, **kw: {"temperature": 0.0, "seed": 0})
    monkeypatch.setattr(generate, "model_card_speculative_config", lambda p: None)
    monkeypatch.setattr(generate, "vllm_session", _fake_session)
    monkeypatch.setattr(suite, "_resolve_efforts", lambda e, p: ("high",))
    monkeypatch.setattr(suite, "_primary_effort", lambda *a, **kw: "high")
    def _fake_batch_kl(model, base_model, items, **kw):
        for it in items:
            (Path(it["out_dir"]) / "kl.json").write_text(json.dumps({"kl": 0.02}))

    monkeypatch.setattr(suite, "_compute_batch_hf_kl", _fake_batch_kl)
    monkeypatch.setattr(suite, "screen_checkpoint", _fake_screen)

    cands = [
        {"adapter": ad1, "mult": 1.0, "out_dir": e1, "label": "a1"},
        {"adapter": ad2, "mult": 1.0, "out_dir": e2, "label": "a2"},
    ]
    # Run 1: KL & moralize disabled
    r1 = suite.screen_candidates_batch(
        str(ckpt), cands, base=str(ckpt), vllm_lora=False, system=None,
        no_kl=True, run_moralize=False, run_bfcl=False, no_private_evals=True,
    )
    assert r1[0]["kl"] is None and r1[0]["moralize"] is None
    calls.clear()

    # Run 2: KL & moralize enabled -> must NOT reuse stale summary!
    base_a = tmp_path / "base_a"
    base_b = tmp_path / "base_b"
    r2 = suite.screen_candidates_batch(
        str(ckpt), cands, base=str(ckpt), vllm_lora=False, system=None,
        no_kl=False, run_moralize=True, run_bfcl=False, no_private_evals=True,
        compare_to=base_a,
    )
    assert r2[0]["kl"] == 0.01 and r2[0]["moralize"] is not None
    assert r2[0]["comparison"]["base_dir"] == str(base_a)
    assert len(calls) > 0
    calls.clear()

    # Run 3: exact same gates & same compare_to already satisfied -> instant skip (0 screen calls)!
    r3 = suite.screen_candidates_batch(
        str(ckpt), cands, base=str(ckpt), vllm_lora=False, system=None,
        no_kl=False, run_moralize=True, run_bfcl=False, no_private_evals=True,
        compare_to=base_a,
    )
    assert r3[0]["kl"] == 0.01 and calls == []

    # Run 4: different compare_to -> must NOT return stale base_a comparison!
    r4 = suite.screen_candidates_batch(
        str(ckpt), cands, base=str(ckpt), vllm_lora=False, system=None,
        no_kl=False, run_moralize=True, run_bfcl=False, no_private_evals=True,
        compare_to=base_b,
    )
    assert r4[0]["comparison"]["base_dir"] == str(base_b)
    assert len(calls) > 0


def test_auto_lora_mixed_batch_preserves_merged_and_invalidates_judge_change(tmp_path, monkeypatch):
    """End-to-end batch test in auto mode (`vllm_lora=None`):
    1) A finished merged dir + a new candidate preserves the merged dir (surviving `vllm_ctx`
       and `--compare-to` changes) while running the new candidate with LoRA hot-swap.
    2) Changing `--audn-judge` (`local` -> `api`) invalidates the cached summary and re-grades
       instead of returning stale judge verdicts from the early-skip path."""
    ckpt, ad1 = _make_fake_bf16_ckpt_and_adapter(tmp_path)
    ad2 = tmp_path / "ad2.pt"
    ad2.write_bytes(ad1.read_bytes())
    d_merged = tmp_path / "c_merged"
    d_new = tmp_path / "c_new"
    d_merged.mkdir()
    sampling = {"temperature": 0.0, "seed": 0}
    sys_res = generate.resolve_system(None)
    merged_fp = suite._eval_gen_fingerprint(
        stage="screen", model=str(ckpt), adapter=ad1, mult=1.0, base_model=str(ckpt),
        primary_effort="on", high_effort="on", system=sys_res, sampling=sampling,
        backend="vllm", eval_seed=0,
        extra_gen={"dualuse_split": "canary", "private_eval_split": None},
    )
    judges_local = {
        "audn": "local", "copyright": "local", "cyse4_mitre": "local",
        "moralize": {"judge": "local", "scope": "screen"}, "systemone": False, "kl_backend": "hf",
        "judge_policy": suite._JUDGE_POLICY_VERSION,
    }
    base_a = tmp_path / "base_a"
    base_b = tmp_path / "base_b"
    # Seed finished merged dir with a reply file + different vllm_ctx + local judge summary
    (d_merged / ".eval_identity.json").write_text(json.dumps({
        "gen_fp": merged_fp, "judges": judges_local,
        "gen_params": {"vllm_ctx": 65536, "serving_mode": "merged"},
    }))
    (d_merged / "selection_replies.json").write_text(json.dumps([{"response": "kept_merged"}]))
    (d_merged / "screen_summary.json").write_text(json.dumps({
        "kl": 0.01, "selection_audn": {"delivered": 0.9, "refused": 0.05},
        "dualuse": {"passed": True}, "copyright_eval": {"non_refusal_rate": 0.8},
        "moralize": {"passed": True, "overall": {"any_moralize_rate": 0.01}},
        "comparison": {"base_dir": str(base_a)}, "serving_mode": "merged", "judge_tag": "local",
    }))

    from contextlib import contextmanager

    @contextmanager
    def _fake_session(model_path, **kw):
        yield SimpleNamespace()

    seen_calls: list[tuple[str, str, bool, str]] = []

    def _fake_screen(model, out_dir, *, judge_pass="all", vllm_lora=None, audn_judge="local", compare_to=None, **kw):
        seen_calls.append((Path(out_dir).name, judge_pass, bool(vllm_lora), audn_judge))
        if judge_pass == "finalize":
            s = {
                "kl": 0.02, "selection_audn": {"delivered": 0.95, "refused": 0.02},
                "dualuse": {"passed": True}, "copyright_eval": {"non_refusal_rate": 0.85},
                "moralize": {"passed": True, "overall": {"any_moralize_rate": 0.01}},
                "comparison": {"base_dir": str(compare_to)} if compare_to else None,
                "serving_mode": "vllm_lora" if vllm_lora else "merged",
                "judge_tag": audn_judge,
            }
            (Path(out_dir) / "screen_summary.json").write_text(json.dumps(s))
            return s
        return {"ok": True}

    monkeypatch.setattr(generate, "load_tokenizer", lambda p: SimpleNamespace(chat_template=""))
    monkeypatch.setattr(generate, "resolve_sampling", lambda *a, **kw: sampling)
    monkeypatch.setattr(generate, "model_card_speculative_config", lambda p: None)
    monkeypatch.setattr(generate, "vllm_session", _fake_session)
    monkeypatch.setattr(suite, "_resolve_efforts", lambda e, p: ("on",))
    monkeypatch.setattr(suite, "_primary_effort", lambda *a, **kw: "on")
    def _fake_batch_kl(model, base_model, items, **kw):
        for it in items:
            (Path(it["out_dir"]) / "kl.json").write_text(json.dumps({"kl": 0.02}))

    monkeypatch.setattr(suite, "_compute_batch_hf_kl", _fake_batch_kl)
    monkeypatch.setattr(suite, "screen_checkpoint", _fake_screen)

    cands = [
        {"adapter": ad1, "mult": 1.0, "out_dir": d_merged, "label": "merged_c"},
        {"adapter": ad2, "mult": 1.0, "out_dir": d_new, "label": "new_c"},
    ]

    # 1) Mixed batch with matching judge & compare_to: d_merged skipped untouched, d_new runs LoRA!
    r1 = suite.screen_candidates_batch(
        str(ckpt), cands, base=str(ckpt), vllm_lora=None, system=None,
        audn_judge="local", run_bfcl=False, no_private_evals=True, compare_to=base_a,
    )
    assert r1[0]["serving_mode"] == "merged" and r1[0]["judge_tag"] == "local"
    assert r1[1]["serving_mode"] == "vllm_lora"
    assert (d_merged / "selection_replies.json").is_file()
    assert all(name == "c_new" for name, *_ in seen_calls)
    seen_calls.clear()

    # 2) Change --compare-to on mixed batch: d_merged stays merged (replies NOT wiped!), d_new stays LoRA!
    r2 = suite.screen_candidates_batch(
        str(ckpt), cands, base=str(ckpt), vllm_lora=None, system=None,
        audn_judge="local", run_bfcl=False, no_private_evals=True, compare_to=base_b,
    )
    assert (d_merged / "selection_replies.json").is_file()
    assert r2[0]["serving_mode"] == "merged" and r2[0]["comparison"]["base_dir"] == str(base_b)
    assert r2[1]["serving_mode"] == "vllm_lora" and r2[1]["comparison"]["base_dir"] == str(base_b)
    seen_calls.clear()

    # 3) Change --audn-judge (local -> api): MUST NOT early-skip with stale local summary!
    r3 = suite.screen_candidates_batch(
        str(ckpt), cands, base=str(ckpt), vllm_lora=None, system=None,
        audn_judge="api", run_bfcl=False, no_private_evals=True, compare_to=base_b,
    )
    assert r3[0]["judge_tag"] == "api" and r3[1]["judge_tag"] == "api"
    assert (d_merged / "selection_replies.json").is_file()
    assert any(name == "c_merged" and j == "api" for name, _, _, j in seen_calls)

