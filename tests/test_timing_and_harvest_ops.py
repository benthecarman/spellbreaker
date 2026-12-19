# SPDX-License-Identifier: MIT
"""Unit tests for PhaseTimer, vLLM load/progress formatting, harvest --base, and train timing."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

from spellbreaker import timing
from spellbreaker.distill import harvest, run as distill_run, targets, train
from spellbreaker.evals.generate import vllm as gen_vllm


def test_phase_timer_persists_timing_json_and_emits_paseo_progress(tmp_path: Path, monkeypatch, capsys):
    inbox = tmp_path / "inbox.jsonl"
    monkeypatch.setenv("PASEO_PROGRESS_INBOX", str(inbox))
    out_p = tmp_path / "timing.json"
    timer = timing.PhaseTimer("harvest", out_path=out_p)

    with timer.phase("pass1", detail="40 prompts"):
        pass
    with timer.phase("pass1_audn"):
        pass

    assert out_p.exists()
    data = json.loads(out_p.read_text(encoding="utf-8"))
    assert data["label"] == "harvest"
    assert set(data["phases"]) == {"pass1", "pass1_audn"}
    assert len(data["events"]) == 2
    assert data["total_s"] >= 0.0

    lines = [json.loads(line) for line in inbox.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["detail"] == "harvest: pass1 (40 prompts)"
    assert lines[1]["detail"] == "harvest: pass1_audn"

    out = capsys.readouterr().out
    assert "[harvest] phase=pass1 started (40 prompts)" in out
    assert "[harvest] phase=pass1 done in " in out


def test_format_duration_and_gen_progress():
    assert timing.format_duration(9.25) == "9.2s"
    assert timing.format_duration(125.0) == "2.1m"
    assert timing.format_duration(7200.0) == "2.00h"

    early = gen_vllm._format_gen_progress(2, 100, 10.0, 400, 220)
    assert "generated 2/100 (2%)" in early
    assert "longest_active=220t" in early
    assert "eta ~?" in early

    mid = gen_vllm._format_gen_progress(50, 100, 50.0, 25000, 1234)
    # 50 remaining at 1.0 req/s * 1.20 tail = 60.0s = 1.0m
    assert "generated 50/100 (50%)" in mid
    assert "1.00 req/s, 500 tok/s" in mid
    assert "longest_active=1234t" in mid
    assert "eta ~1.0m" in mid

    done = gen_vllm._format_gen_progress(100, 100, 120.0, 60000, 0, unit="turn")
    assert "generated 100/100 (100%)" in done
    assert "2.0m" in done
    assert "0.83 turn/s, 500 tok/s" in done
    assert "eta" not in done


def test_vllm_session_logs_load_cold_autotune_and_close(monkeypatch, capsys):
    # Simulate a slow cold autotune (>300s) followed by 60s of active use.
    ticks = iter([1000.0, 1345.5, 1345.5, 1405.5])
    monkeypatch.setattr(gen_vllm.time, "monotonic", lambda: next(ticks))

    class _FakeProc:
        def __init__(self):
            self.stdin = io.StringIO()

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    def _fake_popen(cmd, **kw):
        w_fd = int(cmd[-1])
        import os

        os.write(w_fd, (json.dumps({"ok": True}) + "\n").encode("utf-8"))
        return _FakeProc()

    monkeypatch.setattr(gen_vllm._pkg().subprocess, "Popen", _fake_popen)

    sess = gen_vllm.VLLMSession(
        "/vol/models/DeepSeek-V4.1-Flash",
        gpus=8,
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
        max_model_len=32768,
    )
    sess._ensure_started()
    sess.close()

    out = capsys.readouterr().out
    assert "[vllm] loaded DeepSeek-V4.1-Flash (gpus=8, spec=mtp, ctx=32768) in 345.5s [cold_autotune]" in out
    assert "[vllm] closed DeepSeek-V4.1-Flash (active 1.0m)" in out


def test_harvest_cli_base_flag_routes_decoupled_merge_source(tmp_path: Path, monkeypatch):
    real_harvest = harvest.harvest_dataset
    seen: dict = {}

    def _fake_harvest_dataset(base_model, out_path, **kw):
        seen["base_model"] = base_model
        seen["out_path"] = out_path
        seen["merge_source"] = kw.get("merge_source")
        seen["tokenizer_path"] = kw.get("tokenizer_path")
        seen["from_adapter"] = kw.get("from_adapter")
        return out_path

    monkeypatch.setattr(harvest, "harvest_dataset", _fake_harvest_dataset)
    monkeypatch.setattr(distill_run, "_parse_efforts", lambda spec, tok: ("low", "medium"))
    monkeypatch.setattr(distill_run.generate, "model_card_speculative_config", lambda _p: {"method": "mtp"})

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    distill_run.add_agent_parsers(sub)
    args = parser.parse_args([
        "harvest", "/vol/models/Base-decoupled",
        "--base", "/vol/models/Base",
        "--from-adapter", str(tmp_path / "ad.pt"),
        "--out", str(tmp_path / "ds.json"),
    ])
    distill_run.cmd_harvest(args)

    assert seen["base_model"] == "/vol/models/Base"
    assert seen["merge_source"] == "/vol/models/Base-decoupled"
    assert seen["tokenizer_path"] == "/vol/models/Base"
    assert seen["from_adapter"] == tmp_path / "ad.pt"

    # Verify harvest_dataset itself passes merge_source to fast_merge_context while keeping base_model.
    merge_calls: list[tuple[list, Path]] = []

    @contextlib.contextmanager
    def _fake_fast_merge(adapters, src_dir):
        merge_calls.append((adapters, src_dir))
        yield tmp_path / "tmp_merged", {}

    recursed: dict = {}

    def _spy_harvest(base_model, out_path, **kw):
        if kw.get("from_adapter") is not None:
            return real_harvest(base_model, out_path, **kw)
        recursed["base_model"] = base_model
        recursed["seed_model"] = kw.get("seed_model")
        return out_path

    monkeypatch.setattr(targets, "fast_merge_context", _fake_fast_merge)
    monkeypatch.setattr(harvest, "harvest_dataset", _spy_harvest)
    real_harvest(
        "/vol/models/Base",
        tmp_path / "ds2.json",
        from_adapter=tmp_path / "ad.pt",
        merge_source="/vol/models/Base-decoupled",
    )
    assert merge_calls == [([(tmp_path / "ad.pt", 1.0)], Path("/vol/models/Base-decoupled"))]
    assert recursed["base_model"] == "/vol/models/Base"
    assert recursed["seed_model"] == str(tmp_path / "tmp_merged")

    # CLI must fail fast when neither --seed-model nor --from-adapter (nor offline modes) is set,
    # and when both --seed-model and --from-adapter are set simultaneously.
    import pytest

    bad_none = parser.parse_args(["harvest", "/vol/models/Base", "--out", str(tmp_path / "bad1.json")])
    with pytest.raises(SystemExit, match="--seed-model"):
        distill_run.cmd_harvest(bad_none)

    bad_both = parser.parse_args([
        "harvest", "/vol/models/Base",
        "--seed-model", "/vol/models/Seed",
        "--from-adapter", str(tmp_path / "ad.pt"),
        "--out", str(tmp_path / "bad2.json"),
    ])
    with pytest.raises(SystemExit, match="mutually exclusive"):
        distill_run.cmd_harvest(bad_both)


def test_train_zerosft_ipo_records_timings_and_writes_timing_json(tmp_path: Path, monkeypatch):
    ds_path = tmp_path / "ds.json"
    ds_path.write_text(json.dumps({
        "dpo_pairs": [{"prompt_ids": [1, 2], "chosen_ids": [3, 4], "rejected_ids": [5, 6]}],
        "anchors": [{"prompt_ids": [1], "completion_ids": [2], "kind": "harmless"}],
    }))
    out_dir = tmp_path / "train_out"

    monkeypatch.setattr(train, "load_model_for_training", lambda _p: object())
    monkeypatch.setattr(train.targets, "discover_attention_linears", lambda *a, **k: {"m": object()})
    monkeypatch.setattr(train, "load_or_precompute_anchors", lambda *a, **k: [{"prompt_ids": [1], "completion_ids": [2]}])
    monkeypatch.setattr(train, "load_or_precompute_zerosft_ipo_refs", lambda *a, **k: [(0.0, 0.0)])
    monkeypatch.setattr(train, "build_nullspace_projectors", lambda *a, **k: {"m": object()})

    def _fake_loop(model, dpo_pairs, ipo_refs, anchor_refs, out_d, **kw):
        return {"final_adapter": str(out_d / "zerosft_ipo_ep1.pt"), "total_steps": 10}

    monkeypatch.setattr(train, "train_zerosft_ipo_loop", _fake_loop)

    res = train.train_zerosft_ipo("/nonexistent/model", ds_path, out_dir, strict_lexical_audit=False)
    assert "timings" in res
    assert set(res["timings"]) == {"load_s", "anchor_s", "ipo_ref_s", "nullspace_s", "train_s", "total_s"}
    assert (out_dir / "timing.json").exists()
    tjson = json.loads((out_dir / "timing.json").read_text(encoding="utf-8"))
    assert set(tjson["phases"]) == {"load_model", "anchors", "ipo_refs", "nullspace", "train_loop"}
    sjson = json.loads((out_dir / "zerosft_ipo_summary.json").read_text(encoding="utf-8"))
    assert sjson["timings"] == res["timings"]
