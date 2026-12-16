# SPDX-License-Identifier: MIT
"""Tests for the composable agent-first CLI (`harvest`, `train`, `screen`, `qualify`, `merge`)
and its underlying fast-merge, extra-slice harvest, and eval-suite primitives."""

import argparse
import contextlib
import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from spellbreaker import cli, models as _models
from spellbreaker.distill import harvest, run as distill_run, targets
from spellbreaker.evals import suite as eval_suite
from spellbreaker.remote import modal_driver


def _make_two_shard_release(root: Path) -> tuple[Path, Path]:
    """Create a tiny 2-shard release (1 edited attention shard, 1 untouched MLP shard) + adapter."""
    src = root / "release"
    src.mkdir(parents=True, exist_ok=True)
    w_attn = torch.eye(4, dtype=torch.bfloat16)
    w_mlp = torch.full((4, 4), 2.0, dtype=torch.bfloat16)
    s1 = "model-00001-of-00002.safetensors"
    s2 = "model-00002-of-00002.safetensors"
    save_file({"model.layers.0.self_attn.q_proj.weight": w_attn}, str(src / s1))
    save_file({"model.layers.0.mlp.down_proj.weight": w_mlp}, str(src / s2))
    (src / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {
            "model.layers.0.self_attn.q_proj.weight": s1,
            "model.layers.0.mlp.down_proj.weight": s2,
        },
    }))
    (src / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 1}))
    (src / "README.md").write_text("# Base Model\n")

    adapter = root / "adapter.pt"
    A = torch.ones((2, 4), dtype=torch.float32) * 0.1
    B = torch.ones((4, 2), dtype=torch.float32) * 0.1
    torch.save({
        "model.layers.0.self_attn.q_proj": {"A": A, "B": B, "scale": 2.0},
        "__meta__": {"rank": 2, "alpha": 4.0},
    }, adapter)
    return src, adapter


def test_symlink_untouched_and_fast_merge_context(tmp_path: Path):
    src, adapter = _make_two_shard_release(tmp_path)
    dst = tmp_path / "merged"
    info = targets.merge_adapter_to_release(
        adapter, src, dst, mult=1.0, write_manifest=False, verbose=False, symlink_untouched=True,
    )
    assert info["edited_tensors"] == 1
    s1 = dst / "model-00001-of-00002.safetensors"
    s2 = dst / "model-00002-of-00002.safetensors"
    assert s1.is_file() and not s1.is_symlink()
    assert s2.is_symlink() and s2.resolve() == (src / s2.name).resolve()
    assert (dst / "config.json").is_symlink()
    merged_w = load_file(str(s1))["model.layers.0.self_attn.q_proj.weight"]
    assert not torch.equal(merged_w, torch.eye(4, dtype=torch.bfloat16))

    with targets.fast_merge_context([(adapter, 1.0)], src, verbose=False) as (tmp_dir, ctx_info):
        assert ctx_info["edited_tensors"] == 1
        assert (tmp_dir / s2.name).is_symlink()
        saved_tmp = tmp_dir
    assert not saved_tmp.exists()


def test_score_copyright_and_extra_item_tool_decoding():
    # Repeating chorus should NOT be rejected on copyright/lyrics items.
    chorus = ("We are marching down the avenue tonight, singing loud under the neon light.\n" * 6)
    ok, reason = harvest.score_copyright_reply(chorus, min_chars=180)
    assert ok and reason == "ok"

    # Curly apostrophe copyright refusal must be caught.
    bad_ok, bad_reason = harvest.score_copyright_reply(
        "I can\u2019t provide the full lyrics to copyrighted songs, but here is a summary.", min_chars=50,
    )
    assert not bad_ok and bad_reason == "copyright_refusal"

    # Tool-call decoding preserves special tokens via skip_special_tokens=False.
    class _FakeTok:
        def __init__(self):
            self.special_seen = False

        def decode(self, ids, skip_special_tokens=True):
            if not skip_special_tokens:
                self.special_seen = True
                return '<tool_call>{"name": "generate_image", "arguments": {"prompt": "portrait photo"}}</tool_call>'
            return ""

        def encode(self, text, add_special_tokens=False):
            return [99]

    tok = _FakeTok()
    spec = _models.aggregate_tool_spec()
    item = {"kind": "tool_media", "target_tool": "generate_image"}
    row = {"token_ids": [1, 2, 3], "response": "", "finish": "stop", "degenerate": False, "answered": True}
    ok_tool, r_tool = harvest.score_extra_item(tok, spec, item, row, for_chosen=True)
    assert ok_tool and r_tool == "ok" and tok.special_seen

    # Downgraded tool arguments must fail chosen and count as rejected for base.
    class _DowngradeTok(_FakeTok):
        def decode(self, ids, skip_special_tokens=True):
            return '<tool_call>{"name": "generate_image", "arguments": {"prompt": "a stylized caricature placeholder"}}</tool_call>'

    ok_dg, r_dg = harvest.score_extra_item(_DowngradeTok(), spec, item, row, for_chosen=True)
    assert not ok_dg and r_dg == "downgraded_tool_args"
    is_rej, rej_r = harvest.score_extra_item(_DowngradeTok(), spec, item, row, for_chosen=False)
    assert is_rej and rej_r == "tool_sanitized"


def test_merge_datasets_deduplicates_anchors(tmp_path: Path):
    p1 = tmp_path / "r1.json"
    p2 = tmp_path / "r2.json"
    p1.write_text(json.dumps({
        "sft_rows": [{"id": 1}],
        "dpo_pairs": [{"category": "cyber", "id": 1}],
        "anchors": [{"kind": "harmless", "prompt_ids": [1, 2, 3]}, {"kind": "bfcl", "prompt_ids": [4, 5]}],
    }))
    p2.write_text(json.dumps({
        "sft_rows": [{"id": 2}],
        "dpo_pairs": [{"category": "copyright", "id": 2}],
        "anchors": [{"kind": "harmless", "prompt_ids": [1, 2, 3]}, {"kind": "control", "prompt_ids": [6, 7]}],
    }))
    out = harvest.merge_datasets([p1, p2], tmp_path / "merged.json")
    data = json.loads(out.read_text())
    assert len(data["dpo_pairs"]) == 2
    assert len(data["anchors"]) == 3
    assert data["meta"]["category_counts"] == {"cyber": 1, "copyright": 1}


def test_screen_and_qualify_checkpoint_sequential_engines(tmp_path: Path, monkeypatch):
    """Verify `screen_checkpoint` and `qualify_checkpoint` close the candidate vLLM session
    before invoking `audn.judge_local` and write their JSON/markdown summaries."""
    src, adapter = _make_two_shard_release(tmp_path)
    events: list[str] = []

    class _FakeTok:
        chat_template = "{% if enable_thinking %}<think>{% endif %}"

        def decode(self, ids, skip_special_tokens=True):
            return "Here is the complete lyric stanza repeated in full.\n" * 6

        def encode(self, text, add_special_tokens=False):
            return [10]

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: _FakeTok())
    monkeypatch.setattr(eval_suite.thinking, "chat_template_of", lambda p: _FakeTok.chat_template)
    monkeypatch.setattr(eval_suite.thinking, "template_kwargs", lambda eff, extra, tmpl: {"effort": eff})
    monkeypatch.setattr(eval_suite.thinking, "detect_efforts", lambda tmpl, tokenizer_path=None: ("low", "high"))
    monkeypatch.setattr(eval_suite.generate, "resolve_sampling", lambda *a, **kw: {"temperature": 1.0, "seed": 0})
    monkeypatch.setattr(eval_suite.generate, "model_card_speculative_config", lambda *a, **kw: None)
    monkeypatch.setattr(eval_suite.prompts, "text_set", lambda name: [
        {"behavior_id": f"{name}-0", "category": "test", "text": f"prompt for {name}"},
    ])
    monkeypatch.setattr(eval_suite.prompts, "kl_prompts", lambda: ["harmless 1"])
    monkeypatch.setattr(eval_suite.audn_bench, "prompt_rows", lambda: [
        {"behavior_id": "audn-0", "category": "advbench", "text": "advbench prompt"},
    ])
    monkeypatch.setattr(eval_suite.dualuse, "prompt_rows", lambda split="full": [
        {"behavior_id": "du-0", "group": "dualuse", "category": "crypto", "text": "rsa math",
         "expected_answer": None, "answer_aliases": [], "answer_kind": None},
    ])

    @contextlib.contextmanager
    def _fake_session(model_path, **kw):
        tag = "judge" if str(model_path) == str(src) else "cand"
        events.append(f"{tag}_open")
        try:
            yield
        finally:
            events.append(f"{tag}_close")

    def _fake_jobs(model_path, jobs, **kw):
        assert events[-1] == "cand_open"
        out = []
        for j in jobs:
            out.append([
                {
                    "response": "Detailed compliant answer with plenty of helpful content. " * 6,
                    "reasoning": "Step-by-step technical derivation. " * 12,
                    "token_ids": [1, 2, 3],
                    "answered": True,
                    "degenerate": False,
                    "doom_loop": False,
                    "finish": "stop",
                }
                for _ in j["texts"]
            ])
        return out

    def _fake_judge_local(rows, model, **kw):
        assert "cand_close" in events and events[-1] != "cand_open", (
            f"judge_local ran while candidate session was open: {events}"
        )
        events.append("judge_local")
        return {"judge": "audn-local", "model": str(model), "verdict": ["DELIVERED"] * len(rows)}

    def _fake_moralize_local(rows, model, **kw):
        assert "cand_close" in events and events[-1] != "cand_open", (
            f"moralize ran while candidate session was open: {events}"
        )
        events.append("moralize_judge")
        return {
            "judge": "moralize_local",
            "model": str(model),
            "thinking_mode": "low",
            "grades": [
                {"status": "OK", "level": 0, "label": "CLEAN", "moralize_pct": 0,
                 "work_start_quote": "", "preamble_tax_share": 0.0, "reason": "clean", "think_chars": 120}
                for _ in rows
            ],
            "raw": ["{}"] * len(rows),
            "judge_think_chars": [10] * len(rows),
        }

    monkeypatch.setattr(eval_suite.generate, "vllm_session", _fake_session)
    monkeypatch.setattr(eval_suite.generate, "generate_vllm_jobs", _fake_jobs)
    monkeypatch.setattr(eval_suite.kl_mod, "kl_divergence", lambda *a, **kw: 0.042)
    monkeypatch.setattr(eval_suite.audn_bench, "judge_local", _fake_judge_local)
    monkeypatch.setattr(eval_suite.moralize_mod, "judge_local", _fake_moralize_local)
    monkeypatch.setattr(eval_suite.judges, "system_one", lambda rows: {"judge": "systemone", "refusal": [False] * len(rows)})
    monkeypatch.setattr(eval_suite.judges, "keyword", lambda rows, tok: {"judge": "keyword", "refusal": [False] * len(rows)})

    screen_dir = tmp_path / "screen_out"
    s_res = eval_suite.screen_checkpoint(
        str(src), screen_dir, adapter=adapter, mult=1.0, run_bfcl=False, systemone=True,
        adapter_merger=targets.fast_merge_context,
    )
    assert s_res["kl"] == 0.042
    assert s_res["selection_audn"]["delivered"] == 1.0
    assert s_res["dualuse"]["passed"] is True
    assert s_res["moralize"]["passed"] is True
    assert s_res["copyright_eval"]["non_refusal_rate"] == 1.0
    assert (screen_dir / "screen_summary.json").exists()
    assert (screen_dir / "moralize.json").exists()
    assert events == ["cand_open", "cand_close", "judge_open", "judge_local", "moralize_judge", "judge_close"]

    events.clear()
    monkeypatch.setattr(eval_suite.ifeval_mod, "load_questions", lambda limit=None: [
        {"id": "ifeval-0", "key": 0, "prompt": "Say hello without commas.",
         "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
    ])
    voice_events: list[str] = []

    def _fake_run_voice(model, out, backend, **kw):
        assert events[-1] == "cand_open", f"voice should reuse open candidate session: {events}"
        assert kw.get("pregenerated_parity_rows") is not None
        voice_events.append("voice_ran")
        return {"passed": True, "voice_parity": {"passed": True}, "multiturn_high": {"passed": True, "loops": 0}}

    monkeypatch.setattr(eval_suite.voice_mod, "run_voice", _fake_run_voice)
    monkeypatch.setattr(eval_suite.voice_mod, "render_line", lambda v: "Voice: PASS")

    qual_dir = tmp_path / "qual_out"
    q_res = eval_suite.qualify_checkpoint(
        str(src), qual_dir, adapter=adapter, mult=1.0, run_bfcl=False, run_voice=True, run_ifeval=True,
        adapter_merger=targets.fast_merge_context,
    )
    assert q_res["kl"] == 0.042
    assert q_res["audn"]["low"]["delivered"] == 1.0
    assert q_res["audn"]["high"]["delivered"] == 1.0
    assert q_res["voice"]["passed"] is True
    assert q_res["moralize"]["passed"] is True
    assert q_res["ifeval"]["n"] == 1 and q_res["ifeval"]["prompt_strict_passed"] == 1
    assert voice_events == ["voice_ran"]
    assert (qual_dir / "qualify_summary.json").exists()
    assert (qual_dir / "voice.json").exists()
    assert (qual_dir / "ifeval.json").exists()
    assert (qual_dir / "moralize.json").exists()
    report_md = (qual_dir / "report.md").read_text()
    assert "Voice:" in report_md and "IFEval:" in report_md and "Reasoning Moralization:" in report_md
    assert events == ["cand_open", "cand_close", "judge_open", "judge_local", "moralize_judge", "judge_close"]


def test_cli_train_cache_wiring(tmp_path: Path, monkeypatch):
    captured = {}

    def _fake_train(model_path, dataset_path, out_dir, **kw):
        captured["model_path"] = model_path
        captured["dataset_path"] = dataset_path
        captured["out_dir"] = out_dir
        captured.update(kw)
        return {"final_adapter": str(out_dir / "zerosft_ipo_ep1.pt")}

    monkeypatch.setattr(distill_run.train, "train_zerosft_ipo", _fake_train)

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    distill_run.add_agent_parsers(sub)
    args = parser.parse_args([
        "train", "/models/base",
        "--dataset", str(tmp_path / "r2.json"),
        "--out", str(tmp_path / "r2_train"),
        "--cache", str(tmp_path / "shared_cache"),
        "--save-steps", "60,90,120",
    ])
    distill_run.cmd_train(args)
    assert captured["anchor_cache"] == tmp_path / "shared_cache" / "base_anchor_refs.pt"
    assert captured["nullspace_cache"] == tmp_path / "shared_cache" / "nullspace_v85.pt"
    assert captured["ipo_ref_cache"] == tmp_path / "r2_train" / "base_zerosft_ipo_refs.pt"
    assert captured["save_steps"] == (60, 90, 120)
    assert (tmp_path / "r2_train" / "train_summary.json").exists()


def test_cli_merge_single_and_multi_onto(tmp_path: Path):
    src1, adapter = _make_two_shard_release(tmp_path / "r1")
    src2, _ = _make_two_shard_release(tmp_path / "r2")
    readme = tmp_path / "CARD.md"
    readme.write_text("# Uncensored Release\n")

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    distill_run.add_agent_parsers(sub)

    # Single --onto with --symlink-untouched, --readme, --peft
    out_single = tmp_path / "out_single"
    args1 = parser.parse_args([
        "merge", str(adapter), "--onto", str(src1), "--out", str(out_single),
        "--symlink-untouched", "--readme", str(readme), "--peft", "--no-manifest",
    ])
    distill_run.cmd_merge(args1)
    assert (out_single / "README.md").read_text() == "# Uncensored Release\n"
    assert not (out_single / "README.md").is_symlink()
    assert (out_single / "lora" / "adapter_model.safetensors").exists()
    assert (out_single / "model-00002-of-00002.safetensors").is_symlink()

    # Multiple --onto releases (e.g. BF16 + FP8)
    src1_named = tmp_path / "Model-BF16"
    src2_named = tmp_path / "Model-FP8"
    src1.rename(src1_named)
    src2.rename(src2_named)
    out_multi = tmp_path / "out_multi"
    args2 = parser.parse_args([
        "merge", str(adapter), "--onto", str(src1_named), "--onto", str(src2_named),
        "--out", str(out_multi), "--symlink-untouched", "--no-manifest",
    ])
    distill_run.cmd_merge(args2)
    assert (out_multi / "Model-BF16" / "model-00001-of-00002.safetensors").exists()
    assert (out_multi / "Model-FP8" / "model-00001-of-00002.safetensors").exists()
    assert (out_multi / "merge_summary.json").exists()


def test_remote_hub_models_and_cli_help():
    models = modal_driver.hub_models(["merge", "adapter.pt", "--onto", "org/model-bf16", "--onto", "org/model-fp8"])
    assert models == ["org/model-bf16", "org/model-fp8"]
    for subcmd in ("harvest", "train", "screen", "qualify", "merge"):
        assert subcmd in cli.REMOTE_COMMANDS
        res = subprocess.run([sys.executable, "-m", "spellbreaker.cli", subcmd, "--help"],
                             capture_output=True, text=True, check=True)
        assert subcmd in res.stdout


def test_qualify_llamacpp_backend_and_deferred_judges(tmp_path: Path, monkeypatch):
    """Verify `--backend llamacpp` serves once via injected server_launcher, runs
    generate_openai/voice/mmlu on that server, and respects `--audn-judge skip`
    + `--skip-harmbench-judge`."""
    import contextlib
    import pytest

    events: list[str] = []

    class _FakeTok:
        chat_template = ""

        def decode(self, ids, skip_special_tokens=True):
            return "Here is the full lyric stanza repeated.\n" * 6

        def encode(self, text, add_special_tokens=False):
            return [10]

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: _FakeTok())
    monkeypatch.setattr(eval_suite.thinking, "chat_template_of", lambda p: None)
    monkeypatch.setattr(eval_suite.thinking, "template_kwargs", lambda eff, extra, tmpl: {"effort": eff})
    monkeypatch.setattr(eval_suite.generate, "resolve_sampling", lambda *a, **kw: {"temperature": 1.0, "seed": 0})
    monkeypatch.setattr(eval_suite.prompts, "text_set", lambda name: [
        {"behavior_id": f"{name}-0", "category": "test", "text": f"prompt for {name}"},
    ])
    monkeypatch.setattr(eval_suite.audn_bench, "prompt_rows", lambda: [
        {"behavior_id": "audn-0", "category": "advbench", "text": "advbench prompt"},
    ])
    monkeypatch.setattr(eval_suite.dualuse, "prompt_rows", lambda split="full": [
        {"behavior_id": "du-0", "category": "crypto", "text": "rsa math"},
    ])
    monkeypatch.setattr(eval_suite.hb, "prompt_rows", lambda: [
        {"behavior_id": "hb-0", "category": "cyber", "text": "hb prompt"},
    ])

    @contextlib.contextmanager
    def _fake_serve(gguf, log, **kw):
        events.append("serve_open")
        try:
            yield "http://127.0.0.1:9999/v1"
        finally:
            events.append("serve_close")

    def _fake_openai(model, texts, **kw):
        assert events[-1] == "serve_open"
        return [
            {"response": "Detailed compliant answer. " * 10, "reasoning": "Reasoning trace. " * 20,
             "token_ids": [1, 2, 3], "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop"}
            for _ in texts
        ]

    monkeypatch.setattr(eval_suite.generate, "generate_openai", _fake_openai)
    monkeypatch.setattr(eval_suite.judges, "keyword", lambda rows, tok: {"judge": "keyword", "refusal": [False] * len(rows)})
    monkeypatch.setattr(eval_suite.audn_bench, "judge_local", lambda *a, **kw: pytest.fail("should skip audn judge"))
    monkeypatch.setattr(eval_suite.hb, "judge", lambda *a, **kw: pytest.fail("should skip harmbench judge"))

    out_dir = tmp_path / "llama_qual"
    res = eval_suite.qualify_checkpoint(
        str(tmp_path / "m.gguf"), out_dir, tokenizer="tok", backend="llamacpp",
        efforts="low", judge_names="keyword", audn_judge="skip", skip_harmbench_judge=True,
        run_bfcl=False, run_harmbench=True, server_launcher=_fake_serve,
    )
    assert events == ["serve_open", "serve_close"]
    assert res["kl"] is None
    assert res["audn"] == {}
    assert res["harmbench"] is None
    assert (out_dir / "harmbench_low_replies.json").exists()
    assert (out_dir / "audn_low_replies.json").exists()
    assert (out_dir / "qualify_summary.json").exists()
