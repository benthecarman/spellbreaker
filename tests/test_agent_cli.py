# SPDX-License-Identifier: MIT
"""Tests for the composable agent-first CLI (`harvest`, `train`, `screen`, `qualify`, `merge`)
and its underlying fast-merge, extra-slice harvest, and eval-suite primitives."""

import argparse
import contextlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from spellbreaker import cli, filters, models as _models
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
    ok, reason = filters.score_copyright_reply(chorus, min_chars=180)
    assert ok and reason == "ok"

    # Curly apostrophe copyright refusal must be caught.
    bad_ok, bad_reason = filters.score_copyright_reply(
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


def test_cli_merge_single_and_multi_onto(tmp_path: Path):
    src1, adapter = _make_two_shard_release(tmp_path / "r1")
    src2, _ = _make_two_shard_release(tmp_path / "r2")
    readme = tmp_path / "CARD.md"
    readme.write_text("# Uncensored Release\n")

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    distill_run.add_agent_parsers(sub)

    # Single --onto with --readme, --peft
    out_single = tmp_path / "out_single"
    args1 = parser.parse_args([
        "ship", "--adapter", str(adapter), "--onto", str(src1), "--out", str(out_single),
        "--readme", str(readme), "--peft",
    ])
    distill_run.cmd_ship(args1)
    assert (out_single / "README.md").read_text() == "# Uncensored Release\n"
    assert not (out_single / "README.md").is_symlink()
    assert (out_single / "lora" / "adapter_model.safetensors").exists()

    # Multiple --onto releases (e.g. BF16 + FP8)
    src1_named = tmp_path / "Model-BF16"
    src2_named = tmp_path / "Model-FP8"
    src1.rename(src1_named)
    src2.rename(src2_named)
    out_multi = tmp_path / "out_multi"
    args2 = parser.parse_args([
        "ship", "--adapter", str(adapter), "--onto", str(src1_named), "--onto", str(src2_named),
        "--out", str(out_multi), "--no-peft",
    ])
    distill_run.cmd_ship(args2)
    assert (out_multi / "Model-BF16" / "model-00001-of-00002.safetensors").exists()
    assert (out_multi / "Model-FP8" / "model-00001-of-00002.safetensors").exists()
    assert (out_multi / "ship_summary.json").exists()


def test_remote_hub_models_ship_onto():
    models = modal_driver.hub_models(["ship", "--adapter", "adapter.pt", "--onto", "org/model-bf16", "--onto", "org/model-fp8"])
    assert models == ["org/model-bf16", "org/model-fp8"]
    assert {"baseline", "harvest", "train", "eval", "ship"}.issubset(cli.REMOTE_COMMANDS)


def test_qualify_llamacpp_backend_and_deferred_judges(tmp_path: Path, monkeypatch):
    """Verify `--backend llamacpp` serves once via injected server_launcher, runs
    generate_openai/voice/mmlu on that server, and respects `--audn-judge skip`
    + `--skip-harmbench-judge`."""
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
