# SPDX-License-Identifier: MIT
"""Unit tests for run-wide timing analytics, bottleneck detection, and `spellbreaker profile`."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from spellbreaker import analytics, timing
from spellbreaker.distill import run as distill_run


def test_progress_scope_binds_analytics_and_propagates_to_worker_ctx(tmp_path):
    run_dir = tmp_path / "run_a"
    run_dir.mkdir()
    pfile = run_dir / ".progress" / "train.json"
    mfile = run_dir / "progress.json"

    with timing.progress_scope("train", progress_file=pfile, mirror_file=mfile) as scope:
        assert timing.active_analytics_file() == run_dir / "analytics.jsonl"
        ctx = timing.capture_progress_context()
        assert ctx["SPELLBREAKER_ANALYTICS_FILE"] == str(run_dir / "analytics.jsonl")
        t = timing.PhaseTimer("train", out_path=run_dir / "timing.json")
        with t.phase("load_model", detail="test") as pm:
            pm["n_tensors"] = 42
        scope.set_summary(detail="train done")

    assert timing.active_analytics_file() is None
    lines = [json.loads(line) for line in (run_dir / "analytics.jsonl").read_text().splitlines() if line.strip()]
    kinds = [ev["kind"] for ev in lines]
    assert "phase" in kinds
    assert "stage_summary" in kinds
    ph = next(ev for ev in lines if ev["kind"] == "phase")
    assert ph["phase"] == "load_model"
    assert ph["metrics"]["n_tensors"] == 42
    tjson = json.loads((run_dir / "timing.json").read_text())
    assert "unaccounted_s" in tjson and "tracked_s" in tjson

    # Worker subprocess helper restores env cleanly
    with timing.apply_progress_context(ctx):
        assert timing.active_analytics_file() == run_dir / "analytics.jsonl"
    assert os.environ.get("SPELLBREAKER_ANALYTICS_FILE") is None


def test_analytics_detects_all_bottleneck_classes_and_computes_tail_drain(tmp_path):
    run_dir = tmp_path / "run_hotspots"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps({"model": "/models/Test-30B"}))
    af = run_dir / "analytics.jsonl"

    # 1) Dominant phase + stage with unaccounted gap
    timing.emit_analytics_event(
        "phase",
        {"label": "qualify", "phase": "voice", "elapsed_s": 1200.0, "cum_s": 1200.0, "succeeded": True},
        stage="qualify",
        analytics_file=af,
    )
    timing.emit_analytics_event(
        "stage_summary",
        {"stage": "qualify", "elapsed_s": 1600.0, "succeeded": True},
        stage="qualify",
        analytics_file=af,
    )

    # 2) Cold autotune + redundant reload of same model in same stage
    with timing.progress_scope("qualify", analytics_file=af):
        timing.record_vllm_load("/models/Test-30B", 340.0, gpus=1, ctx=32768, spec_enabled=True, enable_lora=False)
        timing.record_vllm_load("/models/Test-30B", 45.0, gpus=1, ctx=32768, spec_enabled=False, enable_lora=True, max_lora_rank=32)

        # 3) Straggler tail: 9 fast requests finish by 20s, 1 straggler drags batch to 220s!
        fins = [5.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 19.0, 20.0, 220.0]
        toks = [100, 120, 140, 150, 160, 170, 180, 190, 200, 12000]
        timing.record_vllm_gen(
            "unified",
            n_total=10,
            n_resumed=0,
            n_generated=10,
            elapsed_s=220.0,
            out_tokens=sum(toks),
            loops=1,
            length_hits=0,
            lora_adapters=2,
            latencies_s=fins,
            finish_offsets_s=fins,
            token_counts=toks,
            label="call1",
        )

        # 4) Train breakdown
        timing.record_train_breakdown(
            tag="r2",
            total_steps=60,
            steps_run=60,
            total_s=180.0,
            step_times_s=[2.8, 3.0, 3.1, 3.5],
            ipo_s=110.0,
            anchor_kl_s=55.0,
            opt_proj_s=10.0,
            ckpt_save_s=5.0,
            total_tokens=90000,
            peak_vram_gb=27.4,
            ckpt_gate_skipped=45,
            ckpt_gate_enabled=15,
        )

    # 5) Remote GPU overhead (boot/sync/download > 20% of GPU-billed time)
    timing.record_remote_phase("modal", "prepare", 180.0, gpu_billed=False, analytics_file=af)
    timing.record_remote_phase("modal", "setup", 120.0, gpu_billed=True, hourly_rate=4.0, analytics_file=af)
    timing.record_remote_phase("modal", "gpu_command", 300.0, gpu_billed=True, hourly_rate=4.0, analytics_file=af)
    timing.record_remote_phase("modal", "volume_sync", 60.0, gpu_billed=True, hourly_rate=4.0, analytics_file=af)

    rep = analytics.analyze_run(run_dir, hourly_rate=4.0)
    codes = {h["code"] for h in rep["hotspots"]}
    assert "dominant_phase" in codes
    assert "cold_autotune" in codes
    assert "redundant_vllm_reload" in codes
    assert "straggler_tail" in codes
    assert "unaccounted_gap" in codes
    assert "remote_gpu_overhead" in codes

    assert rep["vllm"]["load_count"] == 2
    assert rep["vllm"]["cold_autotune_count"] == 1
    assert rep["vllm"]["total_tail_drain_s"] == pytest.approx(200.0, abs=1.0)
    assert rep["vllm"]["tail_drain_pct"] == pytest.approx(90.9, abs=1.0)
    assert rep["train_breakdowns"][0]["peak_vram_gb"] == 27.4
    assert rep["est_cost_usd"] is not None and rep["est_cost_usd"] > 0

    rendered = analytics.format_profile_report(rep)
    assert "Hotspots & flags:" in rendered
    assert "vLLM telemetry:" in rendered
    assert "Training step breakdowns" in rendered
    assert "Remote overhead:" in rendered
    snip = analytics.format_status_timing_snippet(run_dir)
    assert snip is not None and "Timing:" in snip and "tail_drain=" in snip


def test_analytics_legacy_timing_json_fallback_and_compare(tmp_path, capsys):
    run_before = tmp_path / "before"
    run_after = tmp_path / "after"
    (run_before / "r1").mkdir(parents=True)
    (run_before / "evals" / "s1").mkdir(parents=True)
    (run_after / "r1").mkdir(parents=True)
    (run_after / "evals" / "s1").mkdir(parents=True)

    # Legacy timing.json only (no analytics.jsonl)
    (run_before / "r1" / "timing.json").write_text(json.dumps({
        "label": "harvest", "total_s": 1000.0,
        "phases": {"seed_gen": 700.0, "base_negatives": 250.0},
    }))
    (run_before / "evals" / "s1" / "timing.json").write_text(json.dumps({
        "label": "screen", "total_s": 600.0,
        "phases": {"kl": 120.0, "generate": 380.0, "audn_judge": 100.0},
    }))

    (run_after / "r1" / "timing.json").write_text(json.dumps({
        "label": "harvest", "total_s": 650.0,
        "phases": {"seed_gen": 600.0, "base_negatives": 30.0},
    }))
    (run_after / "evals" / "s1" / "timing.json").write_text(json.dumps({
        "label": "screen", "total_s": 350.0,
        "phases": {"kl": 20.0, "generate": 260.0, "audn_judge": 70.0},
    }))

    rep_b = analytics.analyze_run(run_before)
    assert rep_b["source"] == "timing.json"
    assert rep_b["total_wall_s"] == pytest.approx(1600.0)

    cmp_data = analytics.compare_runs(run_before, run_after, hourly_rate=3.6)
    assert cmp_data["before_total_s"] == pytest.approx(1600.0)
    assert cmp_data["after_total_s"] == pytest.approx(1000.0)
    assert cmp_data["delta_s"] == pytest.approx(-600.0)
    assert cmp_data["speedup"] == pytest.approx(1.6)
    assert cmp_data["cost_delta_usd"] == pytest.approx(-0.6)

    # Exercise CLI `cmd_profile` in both single and compare modes (text + JSON)
    distill_run.cmd_profile(SimpleNamespace(run=str(run_after), compare=run_before, hourly_rate=3.6, top=10, json=False))
    out = capsys.readouterr().out
    assert "Compare:" in out and "1.60x" in out

    distill_run.cmd_profile(SimpleNamespace(run=str(run_after), compare=None, hourly_rate=None, top=5, json=True))
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["total_wall_s"] == pytest.approx(1000.0)


def test_nested_timers_do_not_double_count_and_multi_pid_reloads_not_flagged(tmp_path):
    """Nested `PhaseTimer`s (e.g. baseline->qualify, batch_screen->screen) must not double-count
    stage time or hide `unaccounted_gap`, and separate PIDs must not trigger `redundant_vllm_reload`."""
    run_dir = tmp_path / "run_nested"
    run_dir.mkdir()
    af = run_dir / "analytics.jsonl"

    # Real nested PhaseTimer emission checks depth & has_children flags
    with timing.progress_scope("baseline", analytics_file=af):
        outer = timing.PhaseTimer("baseline")
        inner = timing.PhaseTimer("qualify")
        with outer.phase("base_qualify"):
            with inner.phase("generate"):
                pass
    emitted = [json.loads(ln) for ln in af.read_text().splitlines() if ln.strip()]
    p_inner = next(e for e in emitted if e.get("phase") == "generate")
    p_outer = next(e for e in emitted if e.get("phase") == "base_qualify")
    assert p_outer["depth"] == 0 and p_outer["has_children"] is True
    assert p_inner["depth"] == 1 and p_inner["has_children"] is False

    # Synthetic 1000s stage with 810s outer wrapper + 800s inner leaf -> true unaccounted is 190s!
    af.write_text("")
    timing.emit_analytics_event(
        "phase",
        {"label": "qualify", "phase": "generate", "depth": 1, "has_children": False, "elapsed_s": 800.0, "succeeded": True},
        stage="baseline", analytics_file=af,
    )
    timing.emit_analytics_event(
        "phase",
        {"label": "baseline", "phase": "base_qualify", "depth": 0, "has_children": True, "elapsed_s": 810.0, "succeeded": True},
        stage="baseline", analytics_file=af,
    )
    timing.emit_analytics_event(
        "stage_summary",
        {"stage": "baseline", "depth": 0, "elapsed_s": 1000.0, "succeeded": True},
        stage="baseline", analytics_file=af,
    )
    # 3 separate CLI invocations (distinct PIDs) loading same model -> must NOT flag redundant reload
    for pid in (101, 102, 103):
        with af.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "ts": "2026-12-31T00:00:00Z", "kind": "vllm_load", "pid": pid,
                "stage": "screen", "model_name": "Base-12B", "elapsed_s": 40.0,
            }) + "\n")

    rep = analytics.analyze_run(run_dir)
    assert rep["total_wall_s"] == pytest.approx(1000.0)
    assert rep["stages"][0]["unaccounted_s"] == pytest.approx(190.0)
    assert len(rep["top_phases"]) == 1 and rep["top_phases"][0]["phase"] == "generate"
    assert rep["top_phases"][0]["share_pct"] == pytest.approx(80.0)
    codes = {h["code"] for h in rep["hotspots"]}
    assert "unaccounted_gap" in codes
    assert "redundant_vllm_reload" not in codes


def test_remote_analytics_isolated_from_rsync_and_corrupt_telemetry_safe(tmp_path):
    """Remote driver events live in `remote_analytics.jsonl` (excluded from `RUN_FILTER`),
    relative `out_path` deduplicates copied-back remote `timing.json` without double-counting,
    unbilled phases carry zero cost, historical `r1/timing.json` survives `r2` events, and
    corrupt bytes/null/Infinity values never crash `analyze_run` or `format_status_timing_snippet`."""
    from spellbreaker.remote import vast

    assert "/remote_analytics.jsonl" in vast.RUN_FILTER

    # Verify PhaseTimer emits relative `out_path` when inside active analytics dir
    remote_sim = tmp_path / "workspace_runs_x"
    (remote_sim / "r2").mkdir(parents=True)
    with timing.progress_scope("harvest_r2", analytics_file=remote_sim / "analytics.jsonl"):
        rt = timing.PhaseTimer("harvest", out_path=remote_sim / "r2" / "timing.json")
        with rt.phase("gen"):
            pass
    emitted_r2 = [json.loads(ln) for ln in (remote_sim / "analytics.jsonl").read_text().splitlines() if ln.strip()]
    assert next(e for e in emitted_r2 if e["kind"] == "phase")["out_path"] == "r2/timing.json"

    # Simulate local copy-back into a DIFFERENT path (`run_remote`) alongside legacy `r1/timing.json`
    run_dir = tmp_path / "run_remote"
    (run_dir / "r1").mkdir(parents=True)
    (run_dir / "r2").mkdir(parents=True)
    (run_dir / "r1" / "timing.json").write_text(json.dumps({
        "label": "harvest", "total_s": 500.0, "phases": {"seed_gen": 450.0, "bad_val": None},
    }))
    (run_dir / "r2" / "timing.json").write_text(json.dumps({"label": "harvest", "total_s": 200.0, "phases": {"gen": 200.0}}))

    # Write copied-back job analytics (using relative `r2/timing.json`) + corrupt bytes + Infinity
    af = run_dir / "analytics.jsonl"
    timing.emit_analytics_event(
        "phase",
        {"label": "harvest", "phase": "gen", "depth": 0, "has_children": False,
         "out_path": "r2/timing.json", "elapsed_s": 200.0, "succeeded": True},
        stage="harvest_r2", analytics_file=af,
    )
    # 0-phase stage_summary should report full stage as unaccounted_s
    timing.emit_analytics_event(
        "stage_summary",
        {"stage": "empty_stage", "depth": 0, "elapsed_s": 100.0, "succeeded": True},
        stage="empty_stage", analytics_file=af,
    )
    with af.open("ab") as fh:
        fh.write(b"\xff\xfe not-utf8-line\n")
        fh.write(b'{"kind":"phase","phase":"corrupt","elapsed_s":"not_a_num","depth":1e999}\n')

    # Write host-side remote_analytics.jsonl (unbilled rent + billed gpu_command)
    raf = run_dir / "remote_analytics.jsonl"
    timing.record_remote_phase("vast", "rent", 120.0, gpu_billed=False, hourly_rate=3.6, analytics_file=raf)
    timing.record_remote_phase("vast", "gpu_command", 3600.0, gpu_billed=True, hourly_rate=3.6, analytics_file=raf)

    rep = analytics.analyze_run(run_dir)
    # r1 legacy (500s) + r2 relative-deduped (200s) + empty_stage (100s) = 800s (no 2x on r2!)
    assert rep["total_wall_s"] == pytest.approx(800.0)
    empty_st = next(s for s in rep["stages"] if s["stage"] == "empty_stage")
    assert empty_st["unaccounted_s"] == pytest.approx(100.0)
    # Unbilled rent has zero cost; exact GPU cost is $3.60 (not multiplied by local wall!)
    assert rep["remote"]["recorded_cost_usd"] == pytest.approx(3.6)
    assert rep["est_cost_usd"] == pytest.approx(3.6)
    # Status snippet never crashes on corrupt telemetry
    snip = analytics.format_status_timing_snippet(run_dir)
    assert snip is not None and "Timing:" in snip
