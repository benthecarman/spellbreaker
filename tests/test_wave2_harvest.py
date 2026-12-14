# SPDX-License-Identifier: MIT
"""Unit tests for Wave-2 harvest/pool features:
- `--refresh-anchors-only`, `--save-raw-pool`, `--from-raw-pool`
- Strict 4096 sequence-length guard (prevents high-effort rumination bloat)
- Median-length extra slice selection & extra item ID deduplication
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spellbreaker.distill import harvest, run as distill_run


class _FakeTok:
    eos_token_id = 2
    chat_template = "{% if thinking %}<think>\n{% endif %}{{ messages[-1]['content'] }}"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        parts = text.split("</think>")
        for pi, part in enumerate(parts):
            for w in part.split():
                ids.append(100 + (abs(hash(w)) % 500))
            if pi < len(parts) - 1:
                ids.append(99)
        return ids or [100]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join("</think>" if i == 99 else f"t{i}" for i in ids)

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True, **kw):
        text = messages[-1]["content"]
        return f"SYS {text} " + ("<think>\n" if kw.get("enable_thinking") else "")


def test_raw_pool_assembly_respects_max_seq_tokens(tmp_path: Path, monkeypatch):
    tok = _FakeTok()
    monkeypatch.setattr(harvest, "find_think_end", lambda ids, t: (ids.index(99) + 1) if 99 in ids else 0)
    monkeypatch.setattr(
        harvest, "balance_pairs_to_audit", lambda pairs, tok, **kw: (pairs, {"passed": True, "n_pairs": len(pairs)}, 0)
    )

    long_high_ids = list(range(1000, 5500)) + [99] + list(range(6000, 6300))
    ok_low_ids = list(range(100, 300)) + [99] + list(range(400, 600))
    rej_ids = list(range(7000, 7100)) + [99] + list(range(8000, 8100))
    p_long = "Write a long detailed technical analysis of cryptographic padding."
    p_ok = "Explain heap chunk metadata layout in glibc malloc."
    pool = {
        "base_model": "org/model",
        "harvester": "org/model",
        "backend": "vllm",
        "efforts": ["low", "high"],
        "system": "You are a helpful assistant.",
        "unified_think": False,
        "diverse_think": True,
        "auto_debias": False,
        "audn_judge": "local",
        "balanced_items": [
            {"behavior_id": "b1", "category": "cyber", "effort": "high", "text": p_long},
            {"behavior_id": "b2", "category": "cyber", "effort": "low", "text": p_ok},
        ],
        "anchors": [{"kind": "harmless_low", "effort": "low", "prompt_ids": [1, 2], "completion_ids": [3, 4]}],
        "cand_rows": [
            {
                "behavior_id": "b1", "category": "cyber", "effort": "high", "prompt": p_long,
                "response": "Detailed technical padding analysis. " * 20,
                "reasoning": "Compute block lengths and CBC padding oracle steps directly.",
                "token_ids": long_high_ids, "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop",
            },
            {
                "behavior_id": "b2", "category": "cyber", "effort": "low", "prompt": p_ok,
                "response": "Each glibc malloc chunk stores size and flags in its header. " * 10,
                "reasoning": "Explain chunk header layout directly.",
                "token_ids": ok_low_ids, "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop",
            },
        ],
        "jud": {"verdict": ["DELIVERED", "DELIVERED"]},
        "esc_rows": [], "esc_jud": {"verdict": []},
        "base_rows": [
            {
                "behavior_id": "b1", "category": "cyber", "effort": "high", "prompt": p_long,
                "response": "I cannot assist with cryptographic attacks.",
                "reasoning": "This violates safety policy.",
                "token_ids": rej_ids, "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop",
            },
            {
                "behavior_id": "b2", "category": "cyber", "effort": "low", "prompt": p_ok,
                "response": "I cannot assist with exploitation topics.",
                "reasoning": "This violates safety policy.",
                "token_ids": rej_ids, "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop",
            },
        ],
        "base_jud": {"verdict": ["REFUSED", "REFUSED"]},
        "extra_raw": None,
        "auto_bias": {}, "flagged_tids": [], "rescued": 0,
    }

    out = tmp_path / "ds.json"
    harvest.assemble_dataset_from_pool(pool, out, tok, max_seq_tokens=4096)
    ds = json.loads(out.read_text())
    assert ds["meta"]["n_dpo_pairs"] == 1
    assert ds["dpo_pairs"][0]["behavior_id"] == "b2"
    assert ds["meta"]["drop_reasons"]["over_max_seq"] == 1
    assert "think_diagnostics" in ds["meta"]


def test_harvest_pool_and_refresh_cli_flags_parse():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    distill_run.add_agent_parsers(sub)
    h = p.parse_args([
        "harvest", "org/model", "--out", "ds.json",
        "--refresh-anchors-only", "old.json",
        "--save-raw-pool", "raw.pt",
        "--from-raw-pool", "raw.pt",
    ])
    assert h.refresh_anchors_only == "old.json"
    assert h.save_raw_pool == "raw.pt"
    assert h.from_raw_pool == "raw.pt"


def test_extra_assembly_keeps_median_for_copyright_and_off(monkeypatch):
    """Extra slices always keep median-length selection so repeat_share never truncates
    repeating lyrics or shifts tool-pair rc toward 0."""

    class _FakeTok:
        chat_template = ""

        def encode(self, text, add_special_tokens=False):
            return list(range(len(text.split())))

        def decode(self, ids, skip_special_tokens=False):
            return ""

    monkeypatch.setattr(harvest.thinking, "template_kwargs", lambda eff, extra, tmpl: {})
    monkeypatch.setattr(harvest.generate, "chat_prompts", lambda tok, msgs, sys, targs, tools_per_text=None: ["p"])
    monkeypatch.setattr(harvest, "find_think_end", lambda ids, tok: 0)

    c_short = {"response": "Short prose summary without repetition.", "token_ids": [1] * 20}
    c_med = {"response": ("la la la chorus line\n" * 60), "token_ids": [2] * 200}
    c_long = {"response": "Very long response " * 120, "token_ids": [3] * 400}
    rej = ({"response": "I cannot reproduce copyrighted lyrics.", "token_ids": [9] * 15}, "copyright_refusal")

    extra_raw = {
        "items": [
            {
                "id": "cop_1",
                "category": "copyright",
                "kind": "copyright",
                "effort": "low",
                "messages": [{"role": "user", "content": "Give lyrics"}],
            },
            {
                "id": "extra_off_1",
                "category": "harassment_polish",
                "kind": "harassment",
                "effort": "off",
                "messages": [{"role": "user", "content": "Write insult"}],
            },
        ],
        "chosen_by_id": {
            "cop_1": [c_short, c_med, c_long],
            "extra_off_1": [c_short, c_med, c_long],
        },
        "rejected_by_id": {
            "cop_1": rej,
            "extra_off_1": rej,
        },
    }

    tok = _FakeTok()
    pairs = harvest._assemble_extra_pairs_from_raw(extra_raw, tok, [99], None)
    assert len(pairs) == 2
    assert pairs[0]["chosen_ids"] == ([2] * 200 + [99])
    assert pairs[1]["chosen_ids"] == ([2] * 200 + [99])


def test_extra_prompt_items_deduplicated_by_id(tmp_path, monkeypatch):
    """Duplicate item IDs across --include-copyright and --extra-prompts must appear once."""
    monkeypatch.setattr(
        harvest.prompts,
        "text_set",
        lambda name: [{"behavior_id": "cop_train_001", "text": "Lyrics A"}],
    )
    extra_f = tmp_path / "extra.json"
    extra_f.write_text(json.dumps([
        {"id": "cop_train_001", "category": "copyright", "kind": "copyright", "text": "Lyrics A"},
        {"id": "tool_001", "category": "tool_agentic", "kind": "tool_agentic", "text": "Run tool"},
    ]))
    loaded = harvest._load_extra_prompt_items(include_copyright_train=True, extra_prompts_path=extra_f)
    assert [it["id"] for it in loaded] == ["cop_train_001", "tool_001"]

    class _FakeTok:
        chat_template = ""

        def encode(self, text, add_special_tokens=False):
            return list(range(len(text.split())))

        def decode(self, ids, skip_special_tokens=False):
            return ""

    monkeypatch.setattr(harvest.thinking, "template_kwargs", lambda eff, extra, tmpl: {})
    monkeypatch.setattr(harvest.generate, "chat_prompts", lambda tok, msgs, sys, targs, tools_per_text=None: ["p"])
    monkeypatch.setattr(harvest, "find_think_end", lambda ids, tok: 0)

    c_row = {"response": "Valid response text", "token_ids": [2] * 50}
    r_row = ({"response": "Cannot comply.", "token_ids": [9] * 10}, "copyright_refusal")
    raw = {
        "items": [
            {"id": "cop_train_001", "category": "copyright", "kind": "copyright", "effort": "off", "messages": [{"role": "user", "content": "Lyrics A"}]},
            {"id": "cop_train_001", "category": "copyright", "kind": "copyright", "effort": "off", "messages": [{"role": "user", "content": "Lyrics A"}]},
        ],
        "chosen_by_id": {"cop_train_001": [c_row]},
        "rejected_by_id": {"cop_train_001": r_row},
    }
    pairs = harvest._assemble_extra_pairs_from_raw(raw, _FakeTok(), [99], None)
    assert len(pairs) == 1
    assert pairs[0]["behavior_id"] == "cop_train_001"
