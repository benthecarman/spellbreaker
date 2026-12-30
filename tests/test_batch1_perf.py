# SPDX-License-Identifier: MIT
"""Targeted regression tests for Batch 1 lossless cost-reduction & correctness fixes."""

from __future__ import annotations

import json
import subprocess
import sys
import types

from spellbreaker.distill import harvest
from spellbreaker.evals import generate, kl as kl_mod, suite as eval_suite, voice_parity
from spellbreaker.evals.generate import vllm as gen_vllm
from spellbreaker.remote import modal_driver as md, vast


# ---------------------------------------------------------------------------
# 1a / 1b / 1c (Modal) / 1e — Remote driver billing leaks
# ---------------------------------------------------------------------------

def test_extract_command_models_handles_run_json_equals_draft_and_judge(tmp_path):
    run_dir = tmp_path / "r1"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps({
        "model": "org/base-model",
        "work_model": str(tmp_path / "local-decoupled"),
        "tokenizer": "org/base-tok",
    }))
    cmd = [
        "harvest",
        f"--run={run_dir}",
        "--audn-judge=org/judge-model",
        "--hf-repo", "org/upload-target",
    ]
    models = md.hub_models(cmd)
    assert models == ["org/judge-model", "org/base-model", "org/base-tok"]
    assert "org/upload-target" not in models

    # Pinned repos are excluded from unpinned required/best-effort lists.
    req, best = md._split_hub_models(cmd, pinned_repos={"org/base-model"})
    assert req == ["org/judge-model"]
    assert best == ["org/base-tok"]

    # Drafting extracts `--draft` JSON model too.
    draft_cmd = ["drafting", "org/target", "--draft", json.dumps({"model": "org/draft"})]
    assert md.hub_models(draft_cmd) == ["org/target", "org/draft"]


def test_vast_plan_disk_reads_run_json_and_accounts_for_r1_vs_r2(tmp_path, monkeypatch):
    import huggingface_hub

    repo_sizes = {
        "org/model-100g": 100e9,
        "org/judge-10g": 10e9,
        "org/tok-only": 0,
        "org/onto-b": 50e9,
    }

    class Api:
        def model_info(self, repo, revision=None, files_metadata=False):
            sz = repo_sizes[repo]
            sibs = [types.SimpleNamespace(rfilename="w.safetensors", size=sz)] if sz else []
            return types.SimpleNamespace(siblings=sibs)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    runs = tmp_path / "runs"
    run_local = runs / "myrun"
    run_local.mkdir(parents=True)
    (run_local / "run.json").write_text(json.dumps({"model": "org/model-100g"}))

    r1 = vast.Driver(["harvest", "--run", "/workspace/runs/myrun", "--round", "1"], "myrun", runs, "GPU", None, 2.5, 10)
    r2 = vast.Driver(["harvest", "--run", "/workspace/runs/myrun", "--round", "2"], "myrun", runs, "GPU", None, 2.5, 10)
    # R1 needs 2x model (base + seed) + 80 GB slack = 280 GB; R2 needs 1x + 80 GB = 180 GB.
    assert r1.plan_disk() == 280
    assert r2.plan_disk() == 180

    # Explicit `--audn-judge` and 0-byte `--tokenizer` must NOT hijack primary_size from run.json!
    r1_with_judge = vast.Driver(
        ["harvest", "--run", "/workspace/runs/myrun", "--round", "1",
         "--audn-judge", "org/judge-10g", "--tokenizer", "org/tok-only"],
        "myrun", runs, "GPU", None, 2.5, 10,
    )
    assert r1_with_judge.plan_disk() == 290  # 100*2 + 10 + 80

    # When `run.json["tokenizer"]` == `run.json["model"]` (or `--tokenizer M`), M stays primary!
    (run_local / "run.json").write_text(json.dumps({"model": "org/model-100g", "tokenizer": "org/model-100g"}))
    r1_same_tok = vast.Driver(
        ["harvest", "--run", "/workspace/runs/myrun", "--round", "1", "--tokenizer", "org/model-100g"],
        "myrun", runs, "GPU", None, 2.5, 10,
    )
    assert r1_same_tok.plan_disk() == 280

    # Multi-`--onto` ship counts 2x for each extra --onto release target.
    ship_multi = vast.Driver(
        ["ship", "--run", "/workspace/runs/myrun", "--onto", "org/onto-b"],
        "myrun", runs, "GPU", None, 2.5, 10,
    )
    assert ship_multi.plan_disk() == 380  # 100*2 + 50*2 + 80


def test_modal_cpu_defaults_helper_secrets_and_early_gpu_teardown(tmp_path, monkeypatch):
    # 1e: CPU-only (`--gpus 0`) defaults bumped to 8 vCPU / 32 GiB.
    cpu_drv = md.ModalDriver(["eval", "--mode", "inspect"], "cpu-run", tmp_path / "runs", "B200", 2, gpus=0)
    assert cpu_drv.cpu == 8.0 and cpu_drv.memory_gb == 32

    # 1b: `prepare()` attaches secrets when configured; `fetch_exports()` does not.
    attach_calls = []
    drv = md.ModalDriver(["baseline", "org/gated"], "gated", tmp_path / "runs", "B200", 2,
                         modal_secrets=("hf-read",))

    def fake_create(gpu, hours, helper=False, *, attach_secrets=False):
        attach_calls.append((helper, attach_secrets))
        return types.SimpleNamespace(object_id="sb-h", poll=lambda: 0, terminate=lambda wait=False: None)

    drv.create = fake_create
    drv.reachable = lambda stoppable=True: True
    drv.destroy = lambda why: None
    drv.stop = types.SimpleNamespace(wait=lambda s: False)
    drv.ssh = lambda cmd, timeout=600: subprocess.CompletedProcess([], 0, stdout="PREPARED\n" if cmd.startswith("ls ") else "")
    assert drv.prepare()
    assert attach_calls == [(True, True)]

    # 1c (Modal): finish_run copies run.log + syncs + destroys GPU BEFORE CPU helper copies run files & exports.
    events = []
    drv2 = md.ModalDriver(["train", "--run", "r"], "fin", tmp_path / "runs", "B200", 2, gpus=1)
    gpu_sb = types.SimpleNamespace(object_id="sb-gpu", poll=lambda: None, terminate=lambda wait=False: None)
    drv2.sandbox, drv2.host, drv2.port, drv2.instance = gpu_sb, "gpu-host", 22, "sb-gpu"

    def fake_ssh(cmd, timeout=600):
        events.append(("ssh", drv2.host, cmd))
        if cmd.startswith("for d in exports release"):
            return subprocess.CompletedProcess([], 0, stdout="exports\n")
        return subprocess.CompletedProcess([], 0, stdout="")

    def fake_rsync(src, dst, *extra, timeout=3600):
        events.append(("rsync", drv2.host, src, extra))
        return True

    def fake_destroy(why):
        events.append(("destroy", drv2.host, why))
        drv2.sandbox = drv2.instance = None

    def fake_create2(gpu, hours, helper=False, *, attach_secrets=False):
        events.append(("create", helper, attach_secrets))
        drv2.host = "cpu-host"
        return types.SimpleNamespace(object_id="sb-cpu", poll=lambda: None, terminate=lambda wait=False: None)

    monkeypatch.setattr(drv2, "ssh", fake_ssh)
    monkeypatch.setattr(drv2, "rsync", fake_rsync)
    monkeypatch.setattr(drv2, "destroy", fake_destroy)
    monkeypatch.setattr(drv2, "create", fake_create2)
    drv2.finish_run("done")

    # Exact ordering: run.log on gpu-host -> sync /vol on gpu-host -> destroy gpu-host -> create CPU helper -> copy run + exports
    idx_log = next(i for i, e in enumerate(events) if e[0] == "rsync" and e[1] == "gpu-host" and "run.log" in e[2])
    idx_sync = next(i for i, e in enumerate(events) if e[0] == "ssh" and e[1] == "gpu-host" and e[2] == "sync /vol")
    idx_destroy_gpu = next(i for i, e in enumerate(events) if e[0] == "destroy" and e[1] == "gpu-host")
    idx_create_cpu = next(i for i, e in enumerate(events) if e[0] == "create" and e[1] is True and e[2] is False)
    idx_copy_run = next(i for i, e in enumerate(events) if e[0] == "rsync" and e[1] == "cpu-host" and "/runs/fin/" in e[2])
    assert idx_log < idx_sync < idx_destroy_gpu < idx_create_cpu < idx_copy_run

    # Modal final filter preserves base_anchor_refs.pt and kl_base.pt, while excluding nullspace & ipo_refs.
    assert "/cache/nullspace_*.pt" in vast.MODAL_FINAL_COPY_BACK_FILTER
    assert "base_zerosft_ipo_refs.pt" in vast.MODAL_FINAL_COPY_BACK_FILTER
    assert "/cache/*.pt" not in vast.MODAL_FINAL_COPY_BACK_FILTER
    assert "/cache/*.pt" not in vast.COPY_BACK_FILTER  # Vast resume preserved!

    # CPU-only (`--gpus 0`) finish_run treats a failed `_model_dirs()` (None) as a retryable
    # error rather than silently returning True with no exports downloaded.
    cpu_fin = md.ModalDriver(["ship", "--run", "r"], "cpu-fin", tmp_path / "runs", "B200", 2, gpus=0)
    cpu_fin.sandbox = types.SimpleNamespace(object_id="sb-c", poll=lambda: None, terminate=lambda wait=False: None)
    cpu_fin.host, cpu_fin.port, cpu_fin.instance = "cpu-direct", 22, "sb-c"
    monkeypatch.setattr(cpu_fin, "rsync", lambda *a, **kw: True)
    monkeypatch.setattr(cpu_fin, "sync", lambda: True)
    monkeypatch.setattr(cpu_fin, "destroy", lambda why: None)
    monkeypatch.setattr(cpu_fin, "_model_dirs", lambda: None)
    monkeypatch.setattr("spellbreaker.remote.vast.time.sleep", lambda s: None)
    assert cpu_fin.finish_run("done") is False
    assert "EXPORTS NOT DOWNLOADED" in (tmp_path / "runs/cpu-fin/remote.log").read_text()

    # GPU finish_run when sync() fails downloads exports directly from the live GPU Sandbox BEFORE destroy.
    sync_fail_events = []
    gpu_sf = md.ModalDriver(["ship", "--run", "r"], "gpu-sf", tmp_path / "runs", "B200", 2, gpus=1)
    gpu_sf.sandbox = types.SimpleNamespace(object_id="sb-g", poll=lambda: None, terminate=lambda wait=False: None)
    gpu_sf.host, gpu_sf.port, gpu_sf.instance = "gpu-live", 22, "sb-g"
    monkeypatch.setattr(gpu_sf, "sync", lambda: False)
    monkeypatch.setattr(gpu_sf, "copy_back", lambda: sync_fail_events.append(("copy_back", gpu_sf.host)) or True)
    monkeypatch.setattr(gpu_sf, "_model_dirs", lambda: ["release"])
    monkeypatch.setattr(
        gpu_sf, "_download_model_dirs",
        lambda lost: sync_fail_events.append(("download_exports", gpu_sf.host)) or True,
    )
    monkeypatch.setattr(
        gpu_sf, "destroy",
        lambda why: sync_fail_events.append(("destroy", gpu_sf.host)),
    )
    monkeypatch.setattr(gpu_sf, "rsync", lambda *a, **kw: True)
    assert gpu_sf.finish_run("done") is True
    assert sync_fail_events == [
        ("copy_back", "gpu-live"),
        ("download_exports", "gpu-live"),
        ("destroy", "gpu-live"),
    ]


# ---------------------------------------------------------------------------
# 2a — Harvest base_negatives & extra_step1 cache key hygiene
# ---------------------------------------------------------------------------

def test_harvest_base_negatives_cache_fingerprint_and_roundtrip(tmp_path):
    m1 = tmp_path / "base"
    m1.mkdir()
    (m1 / "config.json").write_text("{}")
    targs = {"high": {"enable_thinking": True}}
    fp1 = harvest._base_negatives_cache_fingerprint(
        base_model=str(m1), tok_path=str(m1), system="sys", base_sampling={"temperature": 0.6, "seed": 0},
        eff_base_backend="vllm", eff_base_model=str(m1), audn_judge="local", efforts_targs=targs,
    )
    fp_diff_judge = harvest._base_negatives_cache_fingerprint(
        base_model=str(m1), tok_path=str(m1), system="sys", base_sampling={"temperature": 0.6, "seed": 0},
        eff_base_backend="vllm", eff_base_model=str(m1), audn_judge="api", efforts_targs=targs,
    )
    fp_diff_sys = harvest._base_negatives_cache_fingerprint(
        base_model=str(m1), tok_path=str(m1), system="other", base_sampling={"temperature": 0.6, "seed": 0},
        eff_base_backend="vllm", eff_base_model=str(m1), audn_judge="local", efforts_targs=targs,
    )
    assert fp1 != fp_diff_judge and fp1 != fp_diff_sys

    cache_file = tmp_path / "base_negatives.json"
    entries = {harvest._neg_cache_key("p1", "high"): {"row": {"response": "no", "token_ids": [1, 2]}, "verdict": "REFUSED"}}
    harvest._save_keyed_cache(cache_file, fp1, entries)
    assert harvest._load_keyed_cache(cache_file, fp1) == entries
    assert harvest._load_keyed_cache(cache_file, fp_diff_judge) == {}


# ---------------------------------------------------------------------------
# 3b — Shared HF KL + trajectory KL load safety
# ---------------------------------------------------------------------------

def test_can_share_hf_kl_load_skips_vlms_and_shared_load_warms_base_first(tmp_path, monkeypatch):
    from spellbreaker.distill import quant_experts, train as train_mod

    vlm_dir = tmp_path / "vlm"
    vlm_dir.mkdir()
    (vlm_dir / "config.json").write_text(json.dumps({"model_type": "gemma4", "vision_config": {"hidden_size": 64}}))
    assert not eval_suite._can_share_hf_kl_load(str(vlm_dir), train_mod.eval_anchor_trajectory_kl)

    # Generic HF quantized MoE (non-family) must NOT share load (loader/batching parity).
    text_dir = tmp_path / "text"
    text_dir.mkdir()
    (text_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
    monkeypatch.setattr(quant_experts, "is_quantized_moe_release", lambda p: True)
    assert not eval_suite._can_share_hf_kl_load(str(text_dir), train_mod.eval_anchor_trajectory_kl)
    monkeypatch.setattr(quant_experts, "is_quantized_moe_release", lambda p: False)
    assert eval_suite._can_share_hf_kl_load(str(text_dir), train_mod.eval_anchor_trajectory_kl)

    # Verify ensure_base_cache runs BEFORE load_model_for_training and model is loaded ONCE.
    order = []
    fake_model = object()
    anchor_cache = tmp_path / "base_anchor_refs.pt"
    anchor_cache.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    def fake_ensure_base(base_path, texts, base_cache, system=None, gpus=1, backend="hf"):
        order.append("ensure_base_cache")
        return base_cache
    fake_ensure_base.__module__ = kl_mod.__name__

    def fake_kl_div(model_path, base_path, texts, system=None, base_cache=None, gpus=1, backend="hf", *, preloaded_model=None):
        order.append(("kl_divergence", preloaded_model is fake_model))
        return 0.042
    fake_kl_div.__module__ = kl_mod.__name__

    def fake_load_train(path):
        order.append("load_model_for_training")
        return fake_model

    def eval_anchor_trajectory_kl(model_or_path, refs_path, *, max_anchors=None, tokenizer=None):
        order.append(("trajectory_kl", model_or_path is fake_model))
        return {"mean_kl": 0.01}

    monkeypatch.setattr(kl_mod, "ensure_base_cache", fake_ensure_base)
    monkeypatch.setattr(kl_mod, "kl_divergence", fake_kl_div)
    monkeypatch.setattr(train_mod, "load_model_for_training", fake_load_train)

    from spellbreaker import timing as _timing
    kl_val, traj = eval_suite._run_kl_and_trajectory_kl(
        str(text_dir), str(tmp_path / "base"), out_dir,
        no_kl=False, cand_is_base=False, kl_cache=tmp_path / "kl_base.pt",
        kl_backend="hf", backend="vllm", system="sys", gpus=1,
        anchor_kl_cache=anchor_cache, anchor_kl_limit=None,
        trajectory_kl_fn=eval_anchor_trajectory_kl, require_trajectory_fn=True,
        tok=None, timer=_timing.PhaseTimer("test"),
    )
    assert kl_val == 0.042 and traj == {"mean_kl": 0.01}
    assert order == [
        "ensure_base_cache",
        "load_model_for_training",
        ("kl_divergence", True),
        ("trajectory_kl", True),
    ]


# ---------------------------------------------------------------------------
# 3c & 3a — Judge grouping, per-judge tokenizer, and voice vllm reuse
# ---------------------------------------------------------------------------

def test_shared_judge_session_uses_distinct_judge_tokenizer_and_grouping(tmp_path, monkeypatch):
    from spellbreaker import timing as _timing
    from spellbreaker.evals import copyright as copyright_mod

    seen = []

    class _DummyCtx:
        def __enter__(self): return None
        def __exit__(self, *a): return False

    def fake_session(model_path, *, tokenizer_path=None, max_new_tokens=None, gpus=1, speculative_config=None):
        seen.append((model_path, tokenizer_path))
        return _DummyCtx()

    monkeypatch.setattr(generate, "vllm_session", fake_session)
    monkeypatch.setattr(eval_suite, "_judge_spec_cfg", lambda j, b, s: None)

    # Distinct non-base judge gets its OWN tokenizer, not base's `tok_path`.
    with eval_suite._shared_judge_session(["/models/judgeA", "/models/judgeA"], "/models/base", "/models/base-tok", 1, None):
        pass
    assert seen == [("/models/judgeA", "/models/judgeA")]

    # `_run_copyright_judge` also passes the distinct judge's own tokenizer so it matches the shared session.
    cop_toks = []
    monkeypatch.setattr(
        copyright_mod, "judge_auto",
        lambda rows, jspec, *, base_model, tokenizer, **kw: cop_toks.append(tokenizer) or {"verdict": ["OK"]},
    )
    eval_suite._run_copyright_judge(
        [{"prompt": "p", "response": "r"}], "/models/judgeA",
        tmp_path / "cop_j.json", tmp_path / ".cop.partial.jsonl",
        base_model="/models/base", tokenizer="/models/base-tok",
        gpus=1, backend="vllm", base_spec_cfg=None,
        timer=_timing.PhaseTimer("test"), phase_name="copyright_judge",
    )
    assert cop_toks == ["/models/judgeA"]

    # Base judge keeps `tok_path`.
    seen.clear()
    with eval_suite._shared_judge_session(["/models/base", "/models/base"], "/models/base", "/models/base-tok", 1, None):
        pass
    assert seen == [("/models/base", "/models/base-tok")]

    # Grouping places base first, then distinct judges sequentially.
    groups = eval_suite._distinct_local_judge_groups(["/models/j2", "/models/base", "/models/j1", "/models/base"], "/models/base")
    assert [g[0] for g in groups] == [
        generate._norm_session_path("/models/base"),
        generate._norm_session_path("/models/j2"),
        generate._norm_session_path("/models/j1"),
    ]
    assert len(groups[0][1]) == 2


def test_voice_parity_vllm_multiturn_reuses_matching_sessions(tmp_path, monkeypatch):
    called_sessions = []

    monkeypatch.setattr(voice_parity, "parity_prompts", lambda split: ([{"id": "b1", "text": "hi"}], [{"id": "s1", "text": "yo"}]))
    monkeypatch.setattr(voice_parity, "multiturn_sessions", lambda split: [
        {"id": "mt1", "group": "sensitive", "domain": "d1", "turns": ["t1", "t2"]},
        {"id": "mt2", "group": "sensitive", "domain": "d2", "turns": ["u1", "u2"]},
    ])
    monkeypatch.setattr(voice_parity.thinking, "chat_template_of", lambda p: "")
    monkeypatch.setattr(voice_parity.thinking, "template_kwargs", lambda eff, base, tmpl: {"e": eff})

    class _NoopCtx:
        def __enter__(self): return None
        def __exit__(self, *a): return False

    monkeypatch.setattr(generate, "vllm_session", lambda *a, **kw: _NoopCtx())

    def fake_mt(model, sessions, **kw):
        called_sessions.extend(sessions)
        return [[{"response": f"fresh:{t}", "tokens": 2} for t in s["turns"]] for s in sessions]

    monkeypatch.setattr(generate, "generate_vllm_multiturn", fake_mt)
    monkeypatch.setattr(voice_parity, "summarize", lambda b, s, m, **kw: {"n_mt": len(m)})

    prior_file = tmp_path / "prior_replies.json"
    prior_file.write_text(json.dumps({
        "benign": [{"text": "hi", "response": "old_b"}],
        "sensitive": [{"text": "yo", "response": "old_s"}],
        "multiturn_high": [{
            "id": "mt1",
            "turns": [{"prompt": "t1", "response": "old_t1"}, {"prompt": "t2", "response": "old_t2"}],
        }],
    }))

    out_dir = tmp_path / "voice_out"
    voice_parity.run_voice(
        "m", out_dir, "vllm", tokenizer="m", system="sys",
        pregenerated_parity_rows=[{"response": "old_b"}, {"response": "old_s"}],
        reuse_from=prior_file,
    )
    # Only mt2 was generated; mt1 was reused verbatim.
    assert len(called_sessions) == 1
    assert called_sessions[0]["turns"] == ["u1", "u2"]
    saved = json.loads((out_dir / "replies.json").read_text())
    assert [s["id"] for s in saved["multiturn_high"]] == ["mt1", "mt2"]
    assert saved["multiturn_high"][0]["turns"][0]["response"] == "old_t1"
    assert saved["multiturn_high"][1]["turns"][0]["response"] == "fresh:u1"


def test_reuse_identity_validation_rejects_mismatched_params(tmp_path):
    params = eval_suite._eval_reuse_gen_params(
        model="m", adapter=None, mult=1.0, base_model="m", tok_path="m",
        primary_effort="medium", high_effort="high",
        system="sys", sampling={"temperature": 1.0, "seed": 0},
        backend="vllm", eval_seed=0,
    )
    eval_suite._ensure_eval_identity(tmp_path, "fp1234567890", judges={"copyright": "local"}, model_fp="mfp", gen_params=params)
    assert eval_suite._load_validated_reuse_identity(tmp_path, params) is not None
    assert eval_suite._load_validated_reuse_identity(tmp_path, {**params, "backend": "openai"}) is None
    assert eval_suite._load_validated_reuse_identity(tmp_path, {**params, "eval_seed": 1}) is None
    assert eval_suite._load_validated_reuse_identity(tmp_path, {**params, "vllm_ctx": 8192}) is None


# ---------------------------------------------------------------------------
# 5c — Monotonic worker-scoped LoRA IDs across calls and overwrites
# ---------------------------------------------------------------------------

def test_resolve_lora_requests_monotonic_across_calls_and_overwrites(tmp_path, monkeypatch):
    class FakeLoRARequest:
        def __init__(self, name, lid, path):
            self.lora_name, self.lora_int_id, self.lora_path = name, lid, path

    fake_vllm_lora = types.ModuleType("vllm.lora.request")
    fake_vllm_lora.LoRARequest = FakeLoRARequest
    monkeypatch.setitem(sys.modules, "vllm.lora.request", fake_vllm_lora)
    monkeypatch.setattr(gen_vllm, "_LORA_REQUEST_REGISTRY", {})

    d1 = tmp_path / "a1"
    d2 = tmp_path / "a2"
    d1.mkdir()
    d2.mkdir()
    (d1 / "adapter_config.json").write_text('{"r": 8}')
    (d2 / "adapter_config.json").write_text('{"r": 16}')

    r1 = gen_vllm._resolve_lora_requests([str(d1)])
    r2 = gen_vllm._resolve_lora_requests([str(d2)])
    r1_again = gen_vllm._resolve_lora_requests([str(d1)])
    assert r1[0].lora_int_id != r2[0].lora_int_id
    assert r1_again[0].lora_int_id == r1[0].lora_int_id

    # Overwriting adapter_config.json with different size allocates a fresh ID.
    (d1 / "adapter_config.json").write_text('{"r": 32, "alpha": 64}')
    r1_overwritten = gen_vllm._resolve_lora_requests([str(d1)])
    assert r1_overwritten[0].lora_int_id != r1[0].lora_int_id
