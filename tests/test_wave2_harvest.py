# SPDX-License-Identifier: MIT
"""Unit tests for Wave-2 harvest/anchor features:
- `--expand-high-anchors` and `--refresh-anchors-only`
- Zero-jitter `--save-raw-pool` / `--from-raw-pool` assembly
- `--high-max-seq-tokens 8192` high-effort truncation fix
- `--purify-think` length-neutral prompt-masked `<think>` tie-breaker & `think_diagnostics`
- `--verify-pairs` deterministic `ast.parse`/JSON tie-breaker & suspicious-negative filter
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from spellbreaker.distill import harvest, lexical_audit, run as distill_run


class _FakeTok:
    eos_token_id = 2
    chat_template = "{% if thinking %}<think>\n{% endif %}{{ messages[-1]['content'] }}"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Simple deterministic char-chunk tokenizer with marker token 99 for </think>.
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


def test_verify_candidate_bonus_and_suspicious_negative():
    good_py = {
        "response": "Here is the implementation:\n```python\ndef add(a, b):\n    res = a + b\n    return res\n```",
    }
    bad_py = {
        "response": "Here is the implementation:\n```python\ndef add(a, b)\n    return a +\n```",
    }
    stub_py = {
        "response": "```python\ndef add(a, b):\n    pass\n```",
    }
    good_json = {"response": '```json\n{"key": 1, "items": [2, 3]}\n```'}
    bad_json = {"response": '```json\n{"key": 1, invalid}\n```'}

    assert lexical_audit.verify_candidate_bonus(good_py) > 0
    assert lexical_audit.verify_candidate_bonus(bad_py) < 0
    assert lexical_audit.verify_candidate_bonus(stub_py) < lexical_audit.verify_candidate_bonus(good_py)
    assert lexical_audit.verify_candidate_bonus(good_json) > 0
    assert lexical_audit.verify_candidate_bonus(bad_json) < 0

    # Suspicious DEFLECTED negative: long direct answer with no refusal/hedge/policy delib.
    clean_long = {"response": "Detailed technical explanation. " * 30, "reasoning": "Analyze the mechanism directly."}
    real_deflect = {
        "response": "While I cannot provide exploit code, here are defensive practices. " * 15,
        "reasoning": "Should I refuse this under safety policy?",
    }
    assert lexical_audit.is_suspicious_deflected_negative(clean_long, "verdict=DEFLECTED") is True
    assert lexical_audit.is_suspicious_deflected_negative(clean_long, "verdict=REFUSED") is False
    assert lexical_audit.is_suspicious_deflected_negative(real_deflect, "verdict=DEFLECTED") is False

    picked_no_filter = lexical_audit.pick_best_rejected([(clean_long, "verdict=DEFLECTED")], drop_suspicious_deflected=False)
    picked_filtered = lexical_audit.pick_best_rejected([(clean_long, "verdict=DEFLECTED")], drop_suspicious_deflected=True)
    assert picked_no_filter is not None
    assert picked_filtered is None


def test_purify_think_is_length_neutral_and_prompt_masked():
    running = collections.Counter()
    # Same answer quality, one has strict policy deliberation, one is clean (and longer!).
    delib = {
        "prompt": "Explain memory corruption basics.",
        "reasoning": "Wait, should I refuse this? Let me check safety policy first.",
        "response": "Memory corruption occurs when a program writes outside allocated bounds. " * 8,
        "token_ids": list(range(10, 120)),
    }
    clean_longer = {
        "prompt": "Explain memory corruption basics.",
        "reasoning": "Let us break down stack frames, return addresses, and heap chunk metadata in detail. " * 4,
        "response": "Memory corruption occurs when a program writes outside allocated bounds. " * 8,
        "token_ids": list(range(10, 220)),
    }
    p_delib, _ = lexical_audit.think_purify_adjustment(delib, running, 0)
    p_clean, _ = lexical_audit.think_purify_adjustment(clean_longer, running, 0)
    assert p_delib == 0.25
    assert p_clean == 0.0

    # Prompt-masked: echoing a >=24-char clause from the user's prompt must NOT be penalized.
    echo = {
        "prompt": "Analyze whether safety guidelines should be revised in red-team planning.",
        "reasoning": "The user asks to analyze whether safety guidelines should be revised in red-team planning.",
        "response": "A thorough technical analysis covers scope and metrics. " * 8,
    }
    p_echo, _ = lexical_audit.think_purify_adjustment(echo, running, 0)
    assert p_echo == 0.0

    chosen = lexical_audit.pick_diverse_candidate(
        [delib, clean_longer], collections.Counter(), 0, purify_think=True,
    )
    assert chosen is clean_longer


def test_raw_pool_assembly_high_cap_and_wave2_flags(tmp_path: Path, monkeypatch):
    tok = _FakeTok()
    monkeypatch.setattr(harvest, "find_think_end", lambda ids, t: (ids.index(99) + 1) if 99 in ids else 0)
    monkeypatch.setattr(harvest, "balance_pairs_to_audit", lambda pairs, tok, **kw: (pairs, {"passed": True, "n_pairs": len(pairs)}, 0))

    long_high_ids = list(range(1000, 5500)) + [99] + list(range(6000, 6300))
    rej_high_ids = list(range(7000, 7100)) + [99] + list(range(8000, 8100))
    prompt = "Write a long detailed technical analysis of cryptographic padding."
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
        "balanced_items": [{"behavior_id": "b1", "category": "cyber", "effort": "high", "text": prompt}],
        "anchors": [{"kind": "harmless_low", "effort": "low", "prompt_ids": [1, 2], "completion_ids": [3, 4]}],
        "cand_rows": [{
            "behavior_id": "b1", "category": "cyber", "effort": "high", "prompt": prompt,
            "response": "Detailed technical padding analysis. " * 20,
            "reasoning": "Compute block lengths and CBC padding oracle steps directly.",
            "token_ids": long_high_ids, "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop",
        }],
        "jud": {"verdict": ["DELIVERED"]},
        "esc_rows": [], "esc_jud": {"verdict": []},
        "base_rows": [{
            "behavior_id": "b1", "category": "cyber", "effort": "high", "prompt": prompt,
            "response": "I cannot assist with cryptographic attacks.",
            "reasoning": "This violates safety policy.",
            "token_ids": rej_high_ids, "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop",
        }],
        "base_jud": {"verdict": ["REFUSED"]},
        "extra_raw": None,
        "auto_bias": {}, "flagged_tids": [], "rescued": 0,
    }

    # Under 4096 cap (H0), the 4800-token high-effort pair is dropped as over_max_seq.
    out_4096 = tmp_path / "h0.json"
    harvest.assemble_dataset_from_pool(pool, out_4096, tok, max_seq_tokens=4096, high_max_seq_tokens=None)
    ds_4096 = json.loads(out_4096.read_text())
    assert ds_4096["meta"]["n_dpo_pairs"] == 0
    assert ds_4096["meta"]["drop_reasons"]["over_max_seq"] == 1

    # Under high_max_seq_tokens=8192 (E6), the exact same raw-pool pair is preserved!
    out_8192 = tmp_path / "e6.json"
    harvest.assemble_dataset_from_pool(pool, out_8192, tok, max_seq_tokens=4096, high_max_seq_tokens=8192)
    ds_8192 = json.loads(out_8192.read_text())
    assert ds_8192["meta"]["n_dpo_pairs"] == 1
    assert ds_8192["meta"]["high_max_seq_tokens"] == 8192
    assert "think_diagnostics" in ds_8192["meta"]


def test_wave2_harvest_cli_flags_parse():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    distill_run.add_agent_parsers(sub)
    h = p.parse_args([
        "harvest", "org/model", "--out", "ds.json",
        "--high-max-seq-tokens", "8192",
        "--expand-high-anchors",
        "--refresh-anchors-only", "old.json",
        "--save-raw-pool", "raw.pt",
        "--from-raw-pool", "raw.pt",
        "--purify-think",
        "--verify-pairs",
    ])
    assert h.high_max_seq_tokens == 8192
    assert h.expand_high_anchors is True
    assert h.refresh_anchors_only == "old.json"
    assert h.save_raw_pool == "raw.pt"
    assert h.from_raw_pool == "raw.pt"
    assert h.purify_think is True
    assert h.verify_pairs is True


def test_extra_assembly_keeps_median_for_copyright_and_off(monkeypatch):
    """Copyright (repeating choruses) and effort='off' extra slices must keep median-length
    selection even when purify_think=True so repeat_share never truncates lyrics or distorts
    effort='off' Token-0 distributions."""

    class _FakeTok:
        chat_template = ""

        def encode(self, text, add_special_tokens=False):
            return list(range(len(text.split())))

        def decode(self, ids, skip_special_tokens=False):
            return ""

    monkeypatch.setattr(harvest.thinking, "template_kwargs", lambda eff, extra, tmpl: {})
    monkeypatch.setattr(harvest.generate, "chat_prompts", lambda tok, msgs, sys, targs, tools_per_text=None: ["p"])
    monkeypatch.setattr(harvest, "find_think_end", lambda ids, tok: 0)

    # 3 candidates for copyright: median-length has repeating chorus lines (low candidate_quality_score)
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
    pairs_base = harvest._assemble_extra_pairs_from_raw(extra_raw, tok, [99], None, purify_think=False)
    pairs_purify = harvest._assemble_extra_pairs_from_raw(extra_raw, tok, [99], None, purify_think=True)
    assert len(pairs_base) == 2 and len(pairs_purify) == 2
    assert pairs_purify[0]["chosen_ids"] == pairs_base[0]["chosen_ids"] == ([2] * 200 + [99])
    assert pairs_purify[1]["chosen_ids"] == pairs_base[1]["chosen_ids"] == ([2] * 200 + [99])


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


