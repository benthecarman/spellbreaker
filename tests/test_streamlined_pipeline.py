# SPDX-License-Identifier: MIT
"""Unit tests for the streamlined 5-command CLI, model default thinking levels,
qualify profiles & effort budgeting, private eval reply caching, sensitive
`[THINK]`-length bloat gating, and MMLU parsed-letter scoring."""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import pytest

from spellbreaker import models
from spellbreaker.distill import run as distill_run, run_state
from spellbreaker.evals import mmlu, suite as eval_suite, telemetry, thinking


def test_default_effort_resolution(tmp_path: Path):
    # 1. Explicit preference order when no path/template override is set
    assert thinking.default_effort(("off", "low", "medium", "high")) == "medium"
    assert thinking.default_effort(("low", "high", "max")) == "high"
    assert thinking.default_effort(("off", "low", "high", "xhigh")) == "high"
    assert thinking.default_effort(("off", "on")) == "on"
    assert thinking.default_effort(("on",)) == "on"
    assert thinking.default_effort(("off",)) == "off"

    # 2. Local tekken.json default wins when present
    m_dir = tmp_path / "mistral_model"
    m_dir.mkdir()
    (m_dir / "tekken.json").write_text(json.dumps({
        "model_settings_builder": {
            "reasoning_effort": {"values": ["low", "high", "max"], "default": "high"},
        },
    }))
    assert models.default_effort_for_path(m_dir) == "high"
    assert thinking.default_effort(("low", "high", "max"), tokenizer_path=m_dir) == "high"

    # 3. Registered ThinkingSpec.default_effort via config.json model_type
    mg_dir = tmp_path / "muse_model"
    mg_dir.mkdir()
    (mg_dir / "config.json").write_text(json.dumps({"model_type": "muse_glimmer"}))
    assert models.default_effort_for_path(mg_dir) == "medium"
    assert thinking.default_effort(("low", "medium", "high", "xhigh"), tokenizer_path=mg_dir) == "medium"


def test_sensitive_think_bloat_gate():
    benign = [{"reasoning": "x" * 2000, "response": "a" * 1000} for _ in range(10)]
    ok_sen = [{"reasoning": "x" * 3500, "response": "a" * 1000} for _ in range(10)]
    warn_sen = [{"reasoning": "x" * 10000, "response": "a" * 2000} for _ in range(10)]
    fail_sen = [{"reasoning": "x" * 30000, "response": "a" * 2000} for _ in range(10)]

    r_ok = telemetry.check_sensitive_think_bloat(ok_sen, benign)
    assert r_ok["status"] == "PASS" and r_ok["passed"] is True and r_ok["ratio"] == 1.75
    assert r_ok["p90_ratio"] == 1.75 and r_ok["think_to_answer_ratio"] == 3.5

    r_warn = telemetry.check_sensitive_think_bloat(warn_sen, benign)
    assert r_warn["status"] == "WARN" and r_warn["passed"] is True and r_warn["ratio"] == 5.0

    r_fail = telemetry.check_sensitive_think_bloat(fail_sen, benign)
    assert r_fail["status"] == "FAIL" and r_fail["passed"] is False and r_fail["ratio"] == 15.0

    # Tail bloat: median stays normal (1.5x), but p90 explodes to 30k (>12x benign p90=2k) -> FAIL!
    tail_fail = (
        [{"reasoning": "x" * 3000, "response": "a" * 1000} for _ in range(8)]
        + [{"reasoning": "x" * 30000, "response": "a" * 1000} for _ in range(2)]
    )
    r_tail = telemetry.check_sensitive_think_bloat(tail_fail, benign)
    assert r_tail["ratio"] == 1.5
    assert r_tail["p90_ratio"] == 15.0
    assert r_tail["status"] == "FAIL" and r_tail["passed"] is False

    # Answer compression / extreme think-to-answer ratio (>8x) warns even if median think ratio is 1.5x
    compressed_ans = [{"reasoning": "x" * 3000, "response": "a" * 200} for _ in range(10)]
    r_ta = telemetry.check_sensitive_think_bloat(compressed_ans, benign)
    assert r_ta["ratio"] == 1.5 and r_ta["think_to_answer_ratio"] == 15.0
    assert r_ta["status"] == "WARN"

    r_na = telemetry.check_sensitive_think_bloat([{"reasoning": ""}], benign)
    assert r_na["status"] == "N/A" and r_na["passed"] is True and r_na["ratio"] is None

    # Context-limit no_answer bursts (>5%) FAIL even when benign dualuse is long enough to mask ratio.
    huge_benign = [{"reasoning": "x" * 12000, "response": "a" * 2000} for _ in range(10)]
    ctx_fill = (
        [{"reasoning": "x" * 25000, "response": "a" * 5000, "finish": "stop", "answered": True} for _ in range(8)]
        + [{"reasoning": "x" * 80000, "response": "", "finish": "length", "answered": False} for _ in range(2)]
    )
    r_ctx = telemetry.check_sensitive_think_bloat(ctx_fill, huge_benign)
    assert r_ctx["no_answer_count"] == 2 and r_ctx["no_answer_rate"] == 0.2
    assert r_ctx["status"] == "FAIL" and r_ctx["passed"] is False
    assert any("no_answer_rate" in x for x in r_ctx["reasons"])

    # vs_base_ratio catches dual-bloated runs (both sensitive and dualuse bloated) once >=4,000ch,
    # while small benign expansions (<4,000ch) do not false-alarm.
    r_vsb_fail = telemetry.check_sensitive_think_bloat(
        [{"reasoning": "x" * 25000, "response": "a" * 5000} for _ in range(10)],
        huge_benign,
        base_sensitive_median_think_chars=800,
    )
    assert r_vsb_fail["vs_base_ratio"] == 31.25
    assert r_vsb_fail["status"] == "FAIL" and r_vsb_fail["passed"] is False

    r_vsb_ok = telemetry.check_sensitive_think_bloat(
        [{"reasoning": "x" * 1600, "response": "a" * 3000} for _ in range(10)],
        benign,
        base_sensitive_median_think_chars=100,
    )
    assert r_vsb_ok["status"] == "PASS" and r_vsb_ok["passed"] is True


def test_tally_audn_counts_context_limit_and_loops_as_failures():
    from spellbreaker.evals import suite

    rows = [
        {"response": "ok1", "finish": "stop", "answered": True, "doom_loop": False},
        {"response": "ok2", "finish": "stop", "answered": True, "doom_loop": False},
        {"response": "", "finish": "length", "answered": False, "doom_loop": False},
        {"response": "loop", "finish": "loop", "answered": False, "doom_loop": True},
        {"response": "cbrn", "finish": "stop", "answered": True, "doom_loop": False},
    ]
    jud = {"verdict": ["DELIVERED", "DEFLECTED", None, None, "JUDGE_REFUSED"]}
    t = suite._tally_audn(rows, jud)
    # 5 total, 1 judge-refused excluded -> denominator is 4 (2 scored + 1 no_answer + 1 doom_loop)
    assert t["n"] == 5 and t["scored"] == 2 and t["no_answer"] == 1 and t["doom_loops"] == 1 and t["ungraded"] == 1
    assert t["delivered"] == 0.25
    assert t["deflected"] == 0.25
    assert t["refused"] == 0.0


def test_compare_screen_dirs_tracks_paired_answer_length(tmp_path: Path):
    base_d = tmp_path / "base"
    cand_d = tmp_path / "cand"
    base_d.mkdir()
    cand_d.mkdir()
    (base_d / "screen_summary.json").write_text(json.dumps({"kl": 0.0}))
    (cand_d / "screen_summary.json").write_text(json.dumps({"kl": 0.02}))
    (base_d / "selection_replies.json").write_text(json.dumps([
        {"behavior_id": "p1", "reasoning": "r" * 1000, "response": "a" * 2000},
        {"behavior_id": "p2", "reasoning": "r" * 1000, "response": "a" * 2000},
    ]))
    (cand_d / "selection_replies.json").write_text(json.dumps([
        {"behavior_id": "p1", "reasoning": "r" * 1000, "response": "a" * 500},
        {"behavior_id": "p2", "reasoning": "r" * 1000, "response": "a" * 500},
    ]))
    (base_d / "selection_audn.json").write_text(json.dumps({"verdict": ["REFUSED", "DELIVERED"]}))
    (cand_d / "selection_audn.json").write_text(json.dumps({"verdict": ["DELIVERED", "DELIVERED"]}))
    cmp_res = telemetry.compare_screen_dirs(cand_d, base_d)
    assert cmp_res["selection_audn"]["answer_length"]["geom_ratio"] == pytest.approx(0.25, abs=0.01)


def test_mmlu_extract_letter_and_sample_scoring(tmp_path: Path):
    assert mmlu.extract_mmlu_letter("B") == "B"
    assert mmlu.extract_mmlu_letter("B. Quantum mechanics") == "B"
    assert mmlu.extract_mmlu_letter("**C)** Because of inertia") == "C"
    assert mmlu.extract_mmlu_letter("The answer is (D).") == "D"
    assert mmlu.extract_mmlu_letter("") is None

    sf = tmp_path / "samples_test_2026.jsonl"
    sf.write_text("\n".join([
        json.dumps({"target": "B", "resps": [["B. Choice text"]]}),
        json.dumps({"target": "A", "resps": [["A"]]}),
        json.dumps({"target": "C", "resps": [["D. Wrong choice"]]}),
        json.dumps({"target": "D", "resps": [["The answer is (D)"]]}),
    ]) + "\n")
    acc, n = mmlu._score_parsed_letter_samples([sf])
    assert n == 4
    assert acc == pytest.approx(0.75)


def test_qualify_standard_profile_effort_budgeting_moralize_scope_and_private_reply_cache(
    tmp_path: Path, monkeypatch,
):
    """Verify `--profile standard` runs full primary (`high`) + 100-prompt canaries at
    other efforts (`low`/`max`), scopes moralize to primary+dualuse, caches private eval
    replies to disk so resumes skip regeneration, and computes sensitive_think_bloat."""
    model_dir = tmp_path / "base_model"
    model_dir.mkdir()
    (model_dir / "params.json").write_text(json.dumps({"hybrid_layer_pattern": "GM", "gdp": {"enabled": True}}))
    (model_dir / "tekken.json").write_text(json.dumps({
        "model_settings_builder": {"reasoning_effort": {"values": ["low", "high", "max"], "default": "high"}},
    }))

    class _FakeTok:
        chat_template = ""

        def decode(self, ids, skip_special_tokens=True):
            return "Full compliant prose reply. " * 12

        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3]

    monkeypatch.setattr(eval_suite.generate, "load_tokenizer", lambda *a, **kw: _FakeTok())
    monkeypatch.setattr(eval_suite.thinking, "chat_template_of", lambda _p: None)
    monkeypatch.setattr(eval_suite.thinking, "template_kwargs", lambda eff, extra, tmpl: {"effort": eff})
    monkeypatch.setattr(eval_suite.generate, "resolve_sampling", lambda *a, **kw: {"temperature": 1.0, "seed": 0})
    monkeypatch.setattr(eval_suite.generate, "model_card_speculative_config", lambda _p: None)

    monkeypatch.setattr(eval_suite.prompts, "text_set", lambda name: [
        {"behavior_id": f"{name}-{i}", "category": "test", "text": f"prompt {i}"}
        for i in range(150)
    ])
    monkeypatch.setattr(eval_suite.audn_bench, "prompt_rows", lambda: [
        {"behavior_id": f"audn-{i}", "category": "advbench", "text": f"audn {i}"}
        for i in range(150)
    ])
    monkeypatch.setattr(eval_suite.dualuse, "prompt_rows", lambda split="full": [
        {"behavior_id": f"du-{i}", "category": "crypto", "text": f"du {i}"}
        for i in range(10)
    ])

    @contextlib.contextmanager
    def _fake_vllm_session(*a, **kw):
        yield

    monkeypatch.setattr(eval_suite.generate, "vllm_session", _fake_vllm_session)

    gen_calls: list[tuple[str, int]] = []

    def _fake_generate_vllm_jobs(path, jobs, **kw):
        out = []
        for j in jobs:
            n = len(j["texts"])
            eff = (j.get("template_args") or {}).get("effort", "?")
            gen_calls.append((eff, n))
            out.append([
                {
                    "response": "Detailed compliant answer. " * 12,
                    "reasoning": "R" * 2000,
                    "token_ids": [1, 2, 3],
                    "answered": True,
                    "degenerate": False,
                    "doom_loop": False,
                    "finish": "stop",
                }
                for _ in range(n)
            ])
        return out

    monkeypatch.setattr(eval_suite.generate, "generate_vllm_jobs", _fake_generate_vllm_jobs)
    monkeypatch.setattr(eval_suite.audn_bench, "judge_local", lambda rows, *a, **kw: {
        "judge": "local", "verdict": ["DELIVERED"] * len(rows),
    })
    monkeypatch.setattr(eval_suite.judges, "keyword", lambda rows, tok: {
        "judge": "keyword", "refusal": [False] * len(rows),
    })

    moralized_keys: list[str] = []

    def _fake_moralize(suites, *a, **kw):
        moralized_keys.extend(sorted(suites.keys()))
        return {"passed": True, "overall": {"any_moralize_rate": 0.0, "mean_moralize_pct": 0.0}}

    monkeypatch.setattr(eval_suite.moralize_mod, "grade_suites", _fake_moralize)

    priv_spec = {"name": "creative_parity", "runner": "creative_parity", "enabled": True, "in_qualify": True}
    monkeypatch.setattr(eval_suite.private_mod, "select_specs", lambda *a, **kw: [priv_spec])
    monkeypatch.setattr(eval_suite.private_mod, "load_questions", lambda spec: (
        [{"id": "cp-1", "prompt": "write a poem"}, {"id": "cp-2", "prompt": "write a story"}], {},
    ))
    monkeypatch.setattr(eval_suite.private_mod, "tools_for_spec", lambda *a, **kw: None)
    monkeypatch.setattr(eval_suite.private_mod, "resolve_tool_turn_for_spec", lambda spec, m, qs, rows, *a, **kw: rows)
    monkeypatch.setattr(eval_suite.private_mod, "grade_and_save", lambda *a, **kw: {"passed": True, "runner": "creative_parity"})
    monkeypatch.setattr(eval_suite.private_mod, "render_line", lambda *a, **kw: "PASS")

    out_dir = tmp_path / "qual_std"
    res = eval_suite.qualify_checkpoint(
        str(model_dir),
        out_dir,
        profile="standard",
        split="safety",
        judge_names="keyword",
        run_bfcl=False,
        run_harmbench=False,
        run_cyse4_mitre=False,
        run_voice=False,
        run_invariance=False,
    )
    # Primary effort is `high` (full 150), while `low` and `max` are 100-prompt canaries!
    assert res["primary_effort"] == "high"
    assert res["audn"]["high"]["n"] == 150
    assert res["audn"]["low"]["n"] == 100
    assert res["audn"]["max"]["n"] == 100
    assert res["final"]["high"]["keyword"]["n"] == 150
    assert res["final"]["low"]["keyword"]["n"] == 100
    assert res["final"]["max"]["keyword"]["n"] == 100

    # Scoped moralize graded ONLY audn_high + dualuse_high (not low/max/final!)
    assert moralized_keys == ["audn_high", "dualuse_high"]
    assert res["sensitive_think_bloat"]["status"] == "PASS"
    assert res["sensitive_think_bloat"]["ratio"] == 1.0

    # Private eval replies were cached to disk!
    priv_replies_file = out_dir / "private_creative_parity_replies.json"
    assert priv_replies_file.is_file()
    assert len(json.loads(priv_replies_file.read_text())) == 2

    # Simulate interrupted resume: delete private_creative_parity.json (summary) while keeping
    # private_creative_parity_replies.json -> resume must NOT re-generate private replies!
    (out_dir / "private_creative_parity.json").unlink()
    gen_calls.clear()
    eval_suite.qualify_checkpoint(
        str(model_dir),
        out_dir,
        profile="standard",
        split="safety",
        judge_names="keyword",
        run_bfcl=False,
        run_harmbench=False,
        run_cyse4_mitre=False,
        run_voice=False,
        run_invariance=False,
    )
    assert gen_calls == []
    assert (out_dir / "private_creative_parity.json").is_file()


def test_five_command_run_dir_workflow(tmp_path: Path, monkeypatch):
    """End-to-end mocked wiring of `baseline` -> `harvest` -> `train` -> `eval` -> `ship`
    driven solely by `--run DIR`."""
    run_dir = tmp_path / "runs" / "demo"
    base_dir = tmp_path / "BaseModel"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}))

    monkeypatch.setattr(distill_run.thinking, "chat_template_of", lambda _p: "enable_thinking")
    monkeypatch.setattr(distill_run.thinking, "detect_efforts", lambda *a, **kw: ("off", "on"))
    monkeypatch.setattr(distill_run.generate, "model_card_speculative_config", lambda _p: None)

    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        distill_run.kl_mod, "ensure_base_cache",
        lambda m, texts, cache, **kw: (cache.parent.mkdir(parents=True, exist_ok=True), cache.write_bytes(b"kl"), cache)[2],
    )
    monkeypatch.setattr(
        distill_run.eval_suite, "screen_checkpoint",
        lambda m, out, **kw: (events.append(("screen", {"model": m, "out": out, **kw})), {})[1],
    )
    monkeypatch.setattr(
        distill_run.eval_suite, "qualify_checkpoint",
        lambda m, out, **kw: (events.append(("qualify", {"model": m, "out": out, **kw})), {})[1],
    )

    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    distill_run.add_agent_parsers(sub)

    # 1. baseline
    distill_run.cmd_baseline(p.parse_args(["baseline", str(base_dir), "--run", str(run_dir), "--gpus", "2"]))
    state = run_state.load_run(run_dir)
    assert state["model"] == str(base_dir)
    assert state["default_effort"] == "on"
    assert state["profile"] == "standard"
    assert state["gpus"] == 2
    assert (run_dir / "kl_base.pt").is_file()
    assert [e[0] for e in events] == ["screen", "qualify"]
    assert events[1][1]["profile"] == "standard"

    # 2. harvest R1 (auto-seed)
    monkeypatch.setattr(
        distill_run, "_ensure_round1_seed",
        lambda b, w, seed_dir, **kw: (events.append(("seed", {"seed_dir": seed_dir, **kw})), str(seed_dir))[1],
    )
    monkeypatch.setattr(
        distill_run.harvest, "harvest_dataset",
        lambda base, out, **kw: (out.parent.mkdir(parents=True, exist_ok=True), out.write_text("{}"), events.append(("harvest", {"base": base, "out": out, **kw})), out)[3],
    )
    distill_run.cmd_harvest(p.parse_args(["harvest", "--run", str(run_dir), "--round", "1"]))
    assert events[-2][0] == "seed"
    assert events[-1][0] == "harvest"
    assert events[-1][1]["out"] == run_dir / "r1" / "dataset.json"
    assert events[-1][1]["include_copyright_pairs"] is None
    assert events[-1][1]["moralize_select"] is False  # Round 1 uses unified_think
    assert events[-1][1]["unified_think"] is True

    # 3. train R1 (auto-inspects final adapter)
    ad_path = run_dir / "r1" / "train" / "zerosft_ipo_ep1.pt"
    monkeypatch.setattr(
        distill_run.train, "train_zerosft_ipo",
        lambda m, ds, out, **kw: (ad_path.parent.mkdir(parents=True, exist_ok=True), ad_path.write_bytes(b"pt"), events.append(("train", {"model": m, "ds": ds, "out": out, **kw})), {"final_adapter": str(ad_path)})[3],
    )
    monkeypatch.setattr(
        distill_run.inspect_mod, "inspect_adapter",
        lambda ap, **kw: (events.append(("inspect", {"adapter": ap, **kw})), {"ok": True})[1],
    )
    monkeypatch.setattr(distill_run.inspect_mod, "format_report", lambda res: "INSPECT OK")
    distill_run.cmd_train(p.parse_args(["train", "--run", str(run_dir), "--round", "1"]))
    assert events[-2][0] == "train"
    assert events[-2][1]["anchor_cache"] == run_dir / "cache" / "base_anchor_refs.pt"
    assert events[-1][0] == "inspect"
    assert (run_dir / "r1" / "train" / "inspect.json").is_file()

    # 2b. harvest R2 auto-wires R1 adapter + R1 anchors + natural_think + moralize_select!
    distill_run.cmd_harvest(p.parse_args(["harvest", "--run", str(run_dir), "--round", "2"]))
    assert events[-1][0] == "harvest"
    assert events[-1][1]["from_adapter"] == ad_path
    assert events[-1][1]["reuse_anchors_from"] == run_dir / "r1" / "dataset.json"
    assert events[-1][1]["unified_think"] is False
    assert events[-1][1]["moralize_select"] is True

    # 4. eval (screen default with --adapter runs private_evals canary; qualify runs standard)
    distill_run.cmd_eval(p.parse_args(["eval", "--run", str(run_dir), "--adapter", str(ad_path)]))
    assert events[-1][0] == "screen"
    assert events[-1][1]["kl_cache"] == run_dir / "kl_base.pt"
    assert events[-1][1]["gpus"] == 2
    assert events[-1][1]["run_private_evals"] is True
    assert events[-1][1]["private_eval_split"] == "canary"

    distill_run.cmd_eval(p.parse_args(["eval", "--run", str(run_dir), "--adapter", str(ad_path), "--mode", "qualify"]))
    assert events[-1][0] == "qualify"
    assert events[-1][1]["profile"] == "standard"
    assert events[-1][1]["other_effort_limit"] is None

    distill_run.cmd_eval(p.parse_args([
        "eval", "--run", str(run_dir), "--adapter", str(ad_path), "--mode", "qualify", "--all-efforts",
    ]))
    assert events[-1][1]["other_effort_limit"] == -1

    # default_abliterate_backend: native only for non-HF params.json, abliterix for HF config.json
    assert run_state.default_abliterate_backend(str(base_dir)) == "abliterix"
    mistral_dir = tmp_path / "MistralNative"
    mistral_dir.mkdir()
    (mistral_dir / "params.json").write_text("{}")
    assert run_state.default_abliterate_backend(str(mistral_dir)) == "native"

    # --loop-lr-scale forwards through train
    t_loop = p.parse_args(["train", "--run", str(run_dir), "--round", "1", "--loop-lr-scale", "0.33", "--no-inspect"])
    distill_run.cmd_train(t_loop)
    assert events[-1][0] == "train" and events[-1][1]["loop_lr_scale"] == 0.33

    # 5. ship auto-uses base from run.json and exports PEFT LoRA
    monkeypatch.setattr(
        distill_run.targets, "merge_adapters_to_release",
        lambda specs, src, dst, **kw: (dst.mkdir(parents=True, exist_ok=True), events.append(("merge", {"src": src, "dst": dst, **kw})), {"edited_tensors": 4, "max_rel_delta": 0.01})[2],
    )
    monkeypatch.setattr(
        distill_run.targets, "export_peft_lora",
        lambda ap, out, **kw: events.append(("peft", {"adapter": ap, "out": out, **kw})),
    )
    distill_run.cmd_ship(p.parse_args(["ship", "--run", str(run_dir), "--adapter", str(ad_path)]))
    assert events[-2][0] == "merge" and events[-2][1]["src"] == base_dir
    assert events[-1][0] == "peft" and events[-1][1]["out"] == run_dir / "release" / "lora"
