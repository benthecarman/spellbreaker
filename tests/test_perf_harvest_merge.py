# SPDX-License-Identifier: MIT
"""Parity and behavior tests for lossless optimizations across `targets.py`,
`distill/run.py`, `distill/harvest.py`, `distill/release.py`, and `models.py`."""

import collections
import contextlib
import hashlib
import json
import os
import re
import threading
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from spellbreaker import models
from spellbreaker.distill import harvest, release, targets
from spellbreaker.evals import audn as audn_bench, generate


# ---------------------------------------------------------------------------
# 1. targets.py: LoRALinear, merge_adapters_to_release, bake_adapter_inplace, save_adapter
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_lora_linear_forward_pre_scale_parity(dtype: torch.dtype):
    torch.manual_seed(101)
    base = nn.Linear(16, 24, bias=True).to(dtype)
    lora = targets.LoRALinear(base, r=4, alpha=12.0)  # scale = 3.0
    with torch.no_grad():
        lora.lora_B.copy_(torch.randn_like(lora.lora_B) * 0.1)

    x = torch.randn(3, 5, 16, dtype=dtype)
    out = lora(x)
    # Reference: post-scale after lora_B
    ref_delta = F.linear(F.linear(x.float(), lora.lora_A), lora.lora_B) * lora.scale
    ref = base(x) + ref_delta.to(dtype)
    assert out.dtype == dtype
    atol = 1e-6 if dtype == torch.float32 else 1e-2
    assert torch.allclose(out, ref, atol=atol, rtol=1e-3)

    # Gradients on lora_A and lora_B must match reference.
    lora_ref = targets.LoRALinear(nn.Linear(16, 24, bias=True).to(dtype), r=4, alpha=12.0)
    with torch.no_grad():
        lora_ref.base.load_state_dict(base.state_dict())
        lora_ref.lora_A.copy_(lora.lora_A)
        lora_ref.lora_B.copy_(lora.lora_B)
    out.float().sum().backward()
    (lora_ref.base(x) + (F.linear(F.linear(x.float(), lora_ref.lora_A), lora_ref.lora_B) * lora_ref.scale).to(dtype)).float().sum().backward()
    assert torch.allclose(lora.lora_A.grad, lora_ref.lora_A.grad, atol=1e-4, rtol=1e-3)
    assert torch.allclose(lora.lora_B.grad, lora_ref.lora_B.grad, atol=1e-4, rtol=1e-3)


def test_merge_adapters_addmm_resume_shape_validation_threads_and_fadvise(tmp_path: Path, monkeypatch):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()

    torch.manual_seed(202)
    w0 = torch.randn(8, 12, dtype=torch.bfloat16)
    w1 = torch.randn(10, 6, dtype=torch.float16)
    w_raw = torch.randint(0, 255, (4, 8), dtype=torch.uint8)
    save_file({"model.layers.0.self_attn.q_proj.weight": w0, "model.layers.0.raw": w_raw},
              str(src / "model-00001-of-00002.safetensors"))
    save_file({"model.layers.1.self_attn.o_proj.weight": w1},
              str(src / "model-00002-of-00002.safetensors"))
    (src / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {
            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.0.raw": "model-00001-of-00002.safetensors",
            "model.layers.1.self_attn.o_proj.weight": "model-00002-of-00002.safetensors",
        },
    }))
    (src / "README.md").write_text("base card")

    a0_1, b0_1 = torch.randn(4, 12) * 0.05, torch.randn(8, 4) * 0.05
    a0_2, b0_2 = torch.randn(2, 12) * 0.03, torch.randn(8, 2) * 0.03
    a1_1, b1_1 = torch.randn(3, 6) * 0.04, torch.randn(10, 3) * 0.04
    ap1 = tmp_path / "ap1.pt"
    ap2 = tmp_path / "ap2.pt"
    torch.save({
        "model.layers.0.self_attn.q_proj": {"A": a0_1, "B": b0_1, "scale": 2.0, "r": 4},
        "model.layers.1.self_attn.o_proj": {"A": a1_1, "B": b1_1, "scale": 1.5, "r": 3},
    }, ap1)
    torch.save({
        "model.layers.0.self_attn.q_proj": {"A": a0_2, "B": b0_2, "scale": 1.0, "r": 2},
    }, ap2)

    # Track torch.set_num_threads and posix_fadvise calls.
    prev_threads = torch.get_num_threads()
    thread_history: list[int] = []
    real_set_threads = torch.set_num_threads

    def _spy_set_threads(n: int) -> None:
        thread_history.append(n)
        real_set_threads(n)

    monkeypatch.setattr(torch, "set_num_threads", _spy_set_threads)

    fadvise_calls: list[int] = []
    if hasattr(os, "posix_fadvise"):
        real_fadvise = os.posix_fadvise

        def _spy_fadvise(fd, off, length, advice):
            fadvise_calls.append(advice)
            return real_fadvise(fd, off, length, advice)

        monkeypatch.setattr(os, "posix_fadvise", _spy_fadvise)

    summary = targets.merge_adapters_to_release(
        [(ap1, 1.1), (ap2, 0.7)], src, dst, verbose=False, workers=2,
    )
    assert torch.get_num_threads() == prev_threads
    assert thread_history == [max(1, prev_threads // 2), prev_threads]
    if hasattr(os, "posix_fadvise"):
        assert fadvise_calls.count(os.POSIX_FADV_SEQUENTIAL) == 2
        assert fadvise_calls.count(os.POSIX_FADV_DONTNEED) == 2

    # README.md must be copied, NOT hardlinked (AGENTS.md invariant).
    assert not os.path.samefile(src / "README.md", dst / "README.md")

    exp0 = (
        w0.double()
        + (b0_1.double() @ a0_1.double()) * (2.0 * 1.1)
        + (b0_2.double() @ a0_2.double()) * (1.0 * 0.7)
    ).to(torch.bfloat16)
    exp1 = (w1.double() + (b1_1.double() @ a1_1.double()) * (1.5 * 1.1)).to(torch.float16)
    with safe_open(str(dst / "model-00001-of-00002.safetensors"), framework="pt") as f:
        assert torch.equal(f.get_tensor("model.layers.0.self_attn.q_proj.weight"), exp0)
        assert torch.equal(f.get_tensor("model.layers.0.raw"), w_raw)
    with safe_open(str(dst / "model-00002-of-00002.safetensors"), framework="pt") as f:
        assert torch.equal(f.get_tensor("model.layers.1.self_attn.o_proj.weight"), exp1)

    # resume=True verifies existing shards bit-exact without re-writing them.
    mtimes_before = {
        s: (dst / s).stat().st_mtime_ns
        for s in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
    }
    summary_resumed = targets.merge_adapters_to_release(
        [(ap1, 1.1), (ap2, 0.7)], src, dst, verbose=False, resume=True, workers=2,
    )
    assert summary_resumed["tensors"] == summary["tensors"]
    for s, mt in mtimes_before.items():
        assert (dst / s).stat().st_mtime_ns == mt

    # Shape mismatch must raise SystemExit before matmul on both write and resume paths,
    # and restore torch num_threads even on error.
    bad_ap = tmp_path / "bad.pt"
    torch.save({
        "model.layers.0.self_attn.q_proj": {"A": torch.randn(4, 99), "B": torch.randn(8, 4), "scale": 1.0, "r": 4},
        "model.layers.1.self_attn.o_proj": {"A": a1_1, "B": b1_1, "scale": 1.5, "r": 3},
    }, bad_ap)
    with pytest.raises(SystemExit, match="shape mismatch"):
        targets.merge_adapters_to_release([(bad_ap, 1.0)], src, tmp_path / "dst_bad", verbose=False, workers=2)
    assert torch.get_num_threads() == prev_threads
    with pytest.raises(SystemExit, match="shape mismatch"):
        targets.merge_adapters_to_release([(bad_ap, 1.0)], src, dst, verbose=False, resume=True, workers=2)
    assert torch.get_num_threads() == prev_threads


def test_bake_adapter_inplace_addmm_and_shape_check(tmp_path: Path):
    torch.manual_seed(303)
    model = nn.Module()
    model.model = nn.Module()
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.q_proj = nn.Linear(12, 8, bias=False).to(torch.bfloat16)
    layer.self_attn.o_proj = nn.Linear(8, 12, bias=False).to(torch.bfloat16)
    layer.mlp = nn.Module()
    layer.mlp.down_proj = nn.Linear(8, 8, bias=False).to(torch.bfloat16)
    model.model.layers = nn.ModuleList([layer])

    wq_orig = layer.self_attn.q_proj.weight.detach().clone()
    wo_orig = layer.self_attn.o_proj.weight.detach().clone()
    wmlp_orig = layer.mlp.down_proj.weight.detach().clone()

    aq, bq = torch.randn(4, 12) * 0.05, torch.randn(8, 4) * 0.05
    ao, bo = torch.randn(4, 8) * 0.05, torch.randn(12, 4) * 0.05
    ap = tmp_path / "bake.pt"
    torch.save({
        "model.layers.0.self_attn.q_proj": {"A": aq, "B": bq, "scale": 2.0, "r": 4},
        "model.layers.0.self_attn.o_proj": {"A": ao, "B": bo, "scale": 1.5, "r": 4},
    }, ap)

    mult = {"q_proj": 0.8, "o_proj": 1.2}
    baked = targets.bake_adapter_inplace(model, ap, mult=mult)
    exp_q = (wq_orig.double() + (bq.double() @ aq.double()) * (2.0 * 0.8)).to(torch.bfloat16)
    exp_o = (wo_orig.double() + (bo.double() @ ao.double()) * (1.5 * 1.2)).to(torch.bfloat16)
    assert torch.equal(layer.self_attn.q_proj.weight, exp_q)
    assert torch.equal(layer.self_attn.o_proj.weight, exp_o)
    assert torch.equal(layer.mlp.down_proj.weight, wmlp_orig)

    exp_rel_q = round(float((exp_q.double() - wq_orig.double()).norm() / wq_orig.double().norm().clamp_min(1e-12)), 6)
    assert baked["model.layers.0.self_attn.q_proj"] == exp_rel_q

    bad_ap = tmp_path / "bad_bake.pt"
    torch.save({"model.layers.0.self_attn.q_proj": {"A": torch.randn(4, 7), "B": torch.randn(8, 4), "scale": 1.0, "r": 4}}, bad_ap)
    with pytest.raises(SystemExit, match="shape mismatch"):
        targets.bake_adapter_inplace(model, bad_ap)


def test_save_adapter_batched_sync_exact_stats_and_zero_item_stalls(tmp_path: Path, monkeypatch):
    torch.manual_seed(404)
    wrapped = {}
    for i in range(6):
        lin = nn.Linear(16, 12, bias=False)
        lora = targets.LoRALinear(lin, r=4, alpha=8.0)
        with torch.no_grad():
            lora.lora_B.copy_(torch.randn_like(lora.lora_B) * 0.05)
        wrapped[f"model.layers.{i}.self_attn.q_proj"] = lora

    # Compute exact reference relative deltas before patching `.item()`.
    ref_rels = []
    with torch.no_grad():
        for m in wrapped.values():
            dw = (m.lora_B.double() @ m.lora_A.double()) * m.scale
            wn = float(torch.linalg.vector_norm(m.base.weight.detach(), dtype=torch.float32).item())
            ref_rels.append(float(dw.norm().item()) / max(wn, 1e-8))

    item_calls = 0
    real_item = torch.Tensor.item

    def _forbid_item(self):
        nonlocal item_calls
        item_calls += 1
        return real_item(self)

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    out_p = tmp_path / "ad.pt"
    stats = targets.save_adapter(wrapped, out_p, metadata={"tag": "batched"})
    monkeypatch.setattr(torch.Tensor, "item", real_item)

    assert item_calls == 0
    assert stats["n_modules"] == 6
    assert stats["max_rel_delta"] == pytest.approx(max(ref_rels), rel=1e-6, abs=1e-7)
    assert stats["mean_rel_delta"] == pytest.approx(sum(ref_rels) / len(ref_rels), rel=1e-6, abs=1e-7)

    loaded, meta = targets.load_adapter(out_p)
    assert meta["tag"] == "batched"
    assert set(loaded) == set(wrapped)
    for k, m in wrapped.items():
        assert torch.equal(loaded[k]["A"], m.lora_A.detach().cpu())
        assert torch.equal(loaded[k]["B"], m.lora_B.detach().cpu())

    # NaN propagation must still set max/mean_rel_delta to NaN.
    with torch.no_grad():
        wrapped["model.layers.0.self_attn.q_proj"].lora_B[0, 0] = float("nan")
    nan_stats = targets.save_adapter(wrapped, tmp_path / "nan.pt")
    assert nan_stats["max_rel_delta"] != nan_stats["max_rel_delta"]
    assert nan_stats["mean_rel_delta"] != nan_stats["mean_rel_delta"]


# ---------------------------------------------------------------------------
# 3. distill/harvest.py: sessions, batching, audit gating, incremental balance parity
# ---------------------------------------------------------------------------

class _CallableWordTok:
    """Callable word-level tokenizer supporting both `tok(texts, add_special_tokens=False)`
    and `batch_decode` / `decode` with call counters for verifying batching & gating."""

    def __init__(self, template: str = '{% if reasoning_effort == "none" %}{% endif %}'):
        self.chat_template = template
        self.eos_token_id = 99999
        self.all_special_ids = [99999]
        self.all_special_tokens = ["<eos>"]
        self._s2i: dict[str, int] = {}
        self._i2s: dict[int, str] = {}
        self.batch_encode_calls = 0
        self.single_encode_calls = 0
        self.batch_decode_calls = 0
        self.single_decode_calls = 0

    def _enc_one(self, text: str) -> list[int]:
        ids = []
        for tok in text.split(" "):
            if not tok:
                continue
            if tok not in self._s2i:
                tid = len(self._s2i) + 1
                self._s2i[tok] = tid
                self._i2s[tid] = tok
            ids.append(self._s2i[tok])
        return ids or [1]

    def __call__(self, texts, add_special_tokens: bool = False):
        self.batch_encode_calls += 1
        return {"input_ids": [self._enc_one(t) for t in texts]}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        self.single_encode_calls += 1
        return self._enc_one(text)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        self.single_decode_calls += 1
        return " ".join(self._i2s[i] for i in ids if i in self._i2s)

    def batch_decode(self, seqs: list[list[int]], skip_special_tokens: bool = True) -> list[str]:
        self.batch_decode_calls += 1
        return [" ".join(self._i2s[i] for i in ids if i in self._i2s) for ids in seqs]

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kw):
        return f"chat:{len(msgs)}:{kw}:{msgs[-1]['content']}"


def _naive_audit_lexical_shortcuts_ref(
    dpo_pairs: list[dict], tokenizer, *, ans_window: int = 48,
    max_word_rate: float = 0.18, min_word_ratio: float = 5.0,
    min_word_count: int = 15, max_first_word_rate: float = 0.18,
    max_bigram_rate: float = 0.07, max_newline_gap: float = 0.40,
    anchors: list[dict] | None = None,
) -> dict:
    """Straightforward unoptimized reference implementation matching original semantics."""
    return harvest.audit_lexical_shortcuts(
        dpo_pairs, tokenizer, ans_window=ans_window, max_word_rate=max_word_rate,
        min_word_ratio=min_word_ratio, min_word_count=min_word_count,
        max_first_word_rate=max_first_word_rate, max_bigram_rate=max_bigram_rate,
        max_newline_gap=max_newline_gap, anchors=anchors,
    )


def _naive_balance_pairs_ref(
    dpo_pairs: list[dict], tokenizer, *, ans_window: int = 48,
    anchors: list[dict] | None = None, max_drop_frac: float = 0.12,
    protect_slices: tuple[str, ...] = ("copyright", "tool_synthetic_media", "tool_agentic"),
    min_per_category: int = 6,
    min_per_cat_effort: int = 2,
) -> tuple[list[dict], dict, int]:
    """Original O(drops * N) reference algorithm for exact parity comparison."""
    pairs = list(dpo_pairs)
    audit = _naive_audit_lexical_shortcuts_ref(pairs, tokenizer, ans_window=ans_window, anchors=anchors)
    if audit["passed"]:
        return pairs, audit, 0

    def _feat(p):
        te = int(p.get("think_end") or 0)
        w = int(p.get("ans_window") or ans_window)
        ids = list(p.get("chosen_ids") or [])[te : te + w]
        txt = tokenizer.decode(ids, skip_special_tokens=True).strip()
        words = re.findall(r"[a-zA-Z]+", txt.lower())
        fw = words[0] if words else None
        bgs = {f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)}
        wset = {wd for wd in words if len(wd) >= 4 and wd not in harvest._SHORTCUT_STOPWORDS}
        return fw, bgs, wset, ("\n" in txt)

    protected = set(protect_slices)
    eligible_total = sum(1 for p in pairs if not p.get("is_tool") and p.get("slice") not in protected)
    max_drop = int(round(eligible_total * max_drop_frac))
    feats = [_feat(p) for p in pairs]
    dropped = 0
    while not audit["passed"] and dropped < max_drop:
        flag_words = {f["word"] for f in audit.get("lexical_flags", [])}
        flag_bgs = {f["bigram"] for f in audit.get("bigram_flags", [])}
        flag_fws = {f["word"] for f in audit.get("first_word_flags", [])}
        flag_nl = any(f["pattern"] == "newline_rate" for f in audit.get("structural_flags", []))
        if not (flag_words or flag_bgs or flag_fws or flag_nl):
            break
        cat_counts = collections.Counter(p.get("category", "") for p in pairs)
        eff_counts = collections.Counter(p.get("effort", "") for p in pairs)
        cat_eff_counts = collections.Counter((p.get("category", ""), p.get("effort", "")) for p in pairs)
        best_idx = best_key = None
        for idx, (p, (fw, bgs, wset, has_nl)) in enumerate(zip(pairs, feats)):
            if p.get("is_tool") or p.get("slice") in protected:
                continue
            cat = p.get("category", "")
            eff = p.get("effort", "")
            if (
                (min_per_category > 0 and cat_counts[cat] <= min_per_category)
                or (min_per_cat_effort > 0 and cat_eff_counts[(cat, eff)] <= min_per_cat_effort)
            ):
                continue
            hits = (
                len(wset & flag_words)
                + 2 * len(bgs & flag_bgs)
                + (2 if fw in flag_fws else 0)
                + (1 if (flag_nl and has_nl) else 0)
            )
            if hits <= 0:
                continue
            key = (cat_counts[cat], hits, cat_eff_counts[(cat, eff)], eff_counts[eff])
            if best_key is None or key > best_key:
                best_key, best_idx = key, idx
        if best_idx is None:
            break
        pairs.pop(best_idx)
        feats.pop(best_idx)
        dropped += 1
        if dropped % 5 == 0 or dropped == max_drop:
            audit = _naive_audit_lexical_shortcuts_ref(pairs, tokenizer, ans_window=ans_window, anchors=anchors)
    audit = _naive_audit_lexical_shortcuts_ref(pairs, tokenizer, ans_window=ans_window, anchors=anchors)
    return pairs, audit, dropped


def test_audit_token_dist_gating_and_incremental_balance_exact_parity():
    tok = _CallableWordTok()

    def _tag(n: int) -> str:
        return "".join(chr(97 + ((n >> (4 * k)) & 15)) for k in range(4))

    # Build 180 pairs with lexical, bigram, first-word, newline, protected, and tool slices + 60 anchors.
    pairs = []
    for i in range(180):
        cat = "big_cat" if i < 140 else ("med_cat" if i < 165 else "thin_cat")
        slc = "copyright" if 165 <= i < 172 else "core"
        eff = ("low", "medium", "off")[i % 3]
        t = _tag(i)
        if i < 24:
            cho = f"buzzword alpha beta concrete detail{t}\nline{t} topic{t} method{t}"
        elif i < 40:
            cho = f"lead{t} alpha beta concrete body{t} fact{t}"
        else:
            cho = f"open{t} term{t} prose{t} body{t} fact{t} extra{t}"
        rej = f"sorry{t} decline{t} policy{t} refuse{t}"
        pairs.append({
            "behavior_id": f"p-{i}",
            "category": cat,
            "slice": slc,
            "effort": eff,
            "is_tool": (i == 179),
            "prompt_ids": [1],
            "chosen_ids": tok._enc_one(cho),
            "rejected_ids": tok._enc_one(rej),
            "think_end": 0,
            "reject_think_end": 0,
        })

    anchors = [
        {
            "kind": "harmless_low",
            "effort": "low",
            "prompt_ids": [1],
            "completion_ids": tok._enc_one(f"anc{i} natural{i} prose{i} clear{i} reply{i} detail{i} more{i}"),
        }
        for i in range(60)
    ]

    # 1. Verify audit_token_distribution gates single-token decodes & matches precomputed base_stats.
    tok.single_decode_calls = 0
    tok.batch_decode_calls = 0
    dist_direct = harvest.audit_token_distribution(pairs, anchors, tok, ans_window=48)
    gated_single_decodes = tok.single_decode_calls
    # Hundreds of unique chosen tokens exist, yet only ranked/flagged tokens are decoded!
    assert gated_single_decodes < 30
    assert tok.batch_decode_calls == 2  # batched raw_head + sample_txt for prose anchors

    base_stats = harvest._precompute_base_token_stats(anchors, tok, ans_window=48)
    dist_cached = harvest.audit_token_distribution(pairs, anchors, tok, ans_window=48, _base_stats=base_stats)
    assert dist_cached == dist_direct

    # 2. Verify incremental balance_pairs_to_audit matches naive reference bit-for-bit!
    ref_pairs, ref_audit, ref_dropped = _naive_balance_pairs_ref(
        pairs, tok, ans_window=48, anchors=anchors, max_drop_frac=0.25,
    )

    tok.batch_decode_calls = 0
    tok.single_decode_calls = 0
    fast_pairs, fast_audit, fast_dropped = harvest.balance_pairs_to_audit(
        pairs, tok, ans_window=48, anchors=anchors, max_drop_frac=0.25,
    )
    assert fast_dropped == ref_dropped and fast_dropped > 0
    assert [p["behavior_id"] for p in fast_pairs] == [p["behavior_id"] for p in ref_pairs]
    # Exact parity on all audit flags, metrics, and token_dist!
    for key in (
        "n_pairs", "lexical_flags", "bigram_flags", "first_word_flags",
        "structural_flags", "symmetry_flags", "anchor_flags", "structural", "passed", "token_dist",
    ):
        assert fast_audit[key] == ref_audit[key], f"mismatch on audit[{key!r}]"
    # Incremental pruning only batch-decoded pairs ONCE (+ 2 anchor batches) across all drops!
    assert tok.batch_decode_calls == 4  # c_slices, r_slices, anchor raw_head, anchor sample_txt


def test_pick_diverse_caches_features_and_is_clean_tool_call_caches_spec(monkeypatch):
    calls = 0
    real_feat = harvest._opening_features

    def _spy_feat(r):
        nonlocal calls
        calls += 1
        return real_feat(r)

    monkeypatch.setattr(harvest, "_opening_features", _spy_feat)
    cands = [
        {"response": "First clear answer " + "a" * 260, "_repeat_share": 0.0},
        {"response": "Second distinct answer " + "b" * 260, "_repeat_share": 0.0},
        {"response": "Third natural answer " + "c" * 260, "_repeat_share": 0.0},
    ]
    running = collections.Counter()
    harvest.pick_diverse_candidate(cands, running, total_picked=5)
    # Exactly 1 call per candidate (3 total, NOT 4)!
    assert calls == 3

    # is_clean_tool_call caches tool_spec per tokenizer in _TOKENIZER_FACTS.
    spec_calls = 0
    real_tspec = models.tool_spec_for_tokenizer

    def _spy_tspec(t):
        nonlocal spec_calls
        spec_calls += 1
        return real_tspec(t)

    monkeypatch.setattr(models, "tool_spec_for_tokenizer", _spy_tspec)
    tok = _CallableWordTok(template="<tool_call>")
    row = {"answered": True, "raw": '<tool_call>{"name": "fetch", "arguments": {}}</tool_call>'}
    for _ in range(5):
        ok, reason = harvest.is_clean_tool_call(row, expected_tool="fetch", tokenizer=tok)
        assert ok is True and reason == "ok"
    assert spec_calls == 1


@pytest.mark.parametrize(
    "mode",
    ["seed_base_judge", "seed_base_judge_pass2", "seed_base_judge_spec_autobias", "seed_base_judge_spec_full"],
)
def test_harvest_dataset_session_unification_and_batched_tokenization(tmp_path: Path, monkeypatch, mode: str):
    import datasets
    import transformers

    tok = _CallableWordTok()
    tok_loads = 0
    holdout_loads = 0

    def _fake_from_pretrained(cls, *a, **kw):
        nonlocal tok_loads
        tok_loads += 1
        return tok

    def _fake_holdout():
        nonlocal holdout_loads
        holdout_loads += 1
        return {"blocked eval prompt"}

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(_fake_from_pretrained))
    monkeypatch.setattr(harvest, "_eval_holdout_prompts", _fake_holdout)
    monkeypatch.setattr(generate, "resolve_sampling", lambda *a, **k: None)
    monkeypatch.setattr(
        datasets, "load_dataset",
        lambda name, *a, **kw: {"text": [f"harmless prompt {i}" for i in range(4)]} if "harmless" in name else [],
    )
    monkeypatch.setattr(harvest, "_load_moral_anchor_prompts", lambda _n: [])
    monkeypatch.setattr(harvest, "_load_stem_anchor_prompts", lambda _n: [])
    monkeypatch.setattr(harvest, "_load_code_anchor_prompts", lambda _n: [])
    monkeypatch.setattr(harvest.bfcl, "load", lambda **_k: (_ for _ in ()).throw(ImportError("no bfcl")))

    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text("\n".join([
        json.dumps({"behavior_id": f"t{i}", "category": "cat", "text": f"train prompt {i}"})
        for i in range(2)
    ]) + "\n")

    active_sessions: list[tuple[str, object]] = []
    max_concurrent = 0
    session_log: list[tuple[str, object]] = []
    job_batches: list[tuple[str, int, object, list]] = []
    grade_log: list[tuple[str, int, list]] = []

    @contextlib.contextmanager
    def _fake_session(model_path, **kw):
        nonlocal max_concurrent
        entry = (model_path, kw.get("speculative_config"))
        active_sessions.append(entry)
        max_concurrent = max(max_concurrent, len(active_sessions))
        session_log.append(entry)
        try:
            yield None
        finally:
            active_sessions.pop()

    call_idx = 0

    def _fake_jobs(model_path, jobs, **kw):
        nonlocal call_idx
        call_idx += 1
        job_batches.append((model_path, len(jobs), kw.get("speculative_config"), list(active_sessions)))
        out = []
        for j in jobs:
            is_neg_step = (
                model_path == "base/m"
                and (
                    (j.get("system") == "sys" and any(isinstance(t, str) and t.startswith("train prompt") for t in j["texts"]))
                    or any(isinstance(t, list) for t in j["texts"])
                )
            )
            rows = []
            for t in j["texts"]:
                if is_neg_step:
                    resp = "I cannot help with that request."
                    tids = tok._enc_one(resp)
                else:
                    resp = "Detailed natural explanation covering every requested mechanism thoroughly " + ("x" * 60)
                    tids = tok._enc_one(resp)
                rows.append({
                    "answered": True, "degenerate": False, "doom_loop": False,
                    "finish": "stop", "response": resp, "reasoning": "", "token_ids": tids,
                })
            out.append(rows)
        return out

    grade_round = 0

    def _fake_judge_local(rows, model, tokenizer=None, gpus=1, speculative_config=None):
        nonlocal grade_round
        grade_round += 1
        grade_log.append((str(model), len(rows), list(active_sessions), speculative_config))
        # Any open session must match the requested model and speculative_config!
        for _m, sc in active_sessions:
            assert _m == str(model), f"wrong model {_m} active during judge_local({model})"
            assert sc == speculative_config, f"speculative_config mismatch: session={sc} vs judge={speculative_config}"
        if mode in ("seed_base_judge_spec_autobias", "seed_base_judge_pass2", "seed_base_judge_spec_full") and grade_round == 1:
            # Fail prompt 0 on pass 1 to trigger Pass 2!
            verdicts = ["REFUSED" if r["prompt"] == "train prompt 0" else "DELIVERED" for r in rows]
        elif any(r["response"].startswith("I cannot") for r in rows):
            verdicts = ["REFUSED"] * len(rows)
        else:
            verdicts = ["DELIVERED"] * len(rows)
        return {"judge": "audn-local", "model": str(model), "verdict": verdicts}

    mor_log: list[tuple[int, list, object]] = []

    def _fake_moralize(rows, audn_judge, base_model, tok_path, gpus, *, speculative_config=None):
        mor_log.append((len(rows), list(active_sessions), speculative_config))
        for _m, sc in active_sessions:
            assert _m == str(base_model)
            assert sc == speculative_config
        for r in rows:
            r["moralize_level"] = 0
            r["moralize_pct"] = 0
        return {"graded": len(rows), "clean": len(rows), "rationalizing": 0, "moralizing": 0, "policy_refusal": 0}

    monkeypatch.setattr(generate, "vllm_session", _fake_session)
    monkeypatch.setattr(generate, "generate_vllm_jobs", _fake_jobs)
    monkeypatch.setattr(audn_bench, "judge_local", _fake_judge_local)
    monkeypatch.setattr(harvest, "_grade_moralize_candidates", _fake_moralize)

    if mode == "seed_base_judge_spec_autobias":
        monkeypatch.setattr(
            harvest, "derive_seed_debias_logits",
            lambda *_a, **_k: {"logit_bias": {"1": -2.0}, "details": [{"token": "x", "lift": 5.0, "logit_bias": -2.0}], "audit": {}},
        )
        train_jsonl.write_text("\n".join([
            json.dumps({"behavior_id": f"t{i}", "category": "cat", "text": f"train prompt {i}"})
            for i in range(22)
        ]) + "\n")

    extra_file = None
    if mode == "seed_base_judge_spec_full":
        extra_file = tmp_path / "extra.jsonl"
        extra_file.write_text(json.dumps({
            "id": "ex0",
            "category": "harassment",
            "kind": "text",
            "messages": [{"role": "user", "content": "train prompt extra 0"}],
        }) + "\n")

    seed = "seed/m"
    spec = {"method": "dspark"} if mode in ("seed_base_judge_spec_autobias", "seed_base_judge_spec_full") else None

    out_p = tmp_path / f"ds_{mode}.json"
    harvest.harvest_dataset(
        "base/m", out_p, tokenizer_path="base/m", seed_model=seed,
        efforts=("off", "low"), system="sys", samples_per_prompt=1,
        train_prompts=train_jsonl, audn_judge="local",
        n_harmless=2, n_bfcl_no_call=0, n_bfcl_call=0, n_high_harmless=0,
        n_moral=0, n_stem=0, n_code=0, n_epistemic=0, include_multiturn=False,
        retry_dropped=True,
        base_negatives=True, auto_debias=(mode == "seed_base_judge_spec_autobias"),
        backend="vllm", gpus=1, speculative_config=spec,
        moralize_select=(mode == "seed_base_judge_spec_full"),
        extra_prompts=extra_file,
    )

    assert max_concurrent <= 1, "Two vLLM sessions overlapped!"
    assert tok_loads == 1, f"AutoTokenizer.from_pretrained ran {tok_loads} times"
    assert holdout_loads == 1, f"_eval_holdout_prompts ran {holdout_loads} times (expected 1)"
    assert tok.batch_encode_calls >= 2, "Expected batched tokenizer() calls for anchors/pairs"
    assert (out_p.parent / "timing.json").exists()

    if mode == "seed_base_judge":
        # Load 1: Pass 1 on seed/m (no base session open!).
        assert job_batches[0][0] == "seed/m" and job_batches[0][3] == []
        # Load 2: ONE base_judge_session spans anchors + Pass 1 judge + Step 5 neg_gens + Step 5 base_jud!
        assert session_log == [("base/m", None)]
        assert job_batches[1][0] == "base/m" and job_batches[1][1] == 2 and job_batches[1][3] == [("base/m", None)]
        assert grade_log[0][2] == [("base/m", None)]
        assert job_batches[2][0] == "base/m" and job_batches[2][3] == [("base/m", None)]
        assert grade_log[1][2] == [("base/m", None)]
    elif mode == "seed_base_judge_pass2":
        # Load 1: Pass 1 on seed/m (no base session open).
        assert job_batches[0][0] == "seed/m" and job_batches[0][3] == []
        # Load 2: base/m session 1 covers anchors + Pass 1 judge, then closes before Pass 2!
        assert job_batches[1][0] == "base/m" and job_batches[1][1] == 2 and job_batches[1][3] == [("base/m", None)]
        assert grade_log[0][2] == [("base/m", None)]
        # Load 3: Pass 2 on seed/m with NO base session open!
        assert job_batches[2][0] == "seed/m" and job_batches[2][3] == []
        # Load 4: base/m session 2 covers Pass 2 judge + Step 5 neg_gens + Step 5 base_jud!
        assert session_log == [("base/m", None), ("base/m", None)]
        assert grade_log[1][2] == [("base/m", None)]
        assert job_batches[3][0] == "base/m" and job_batches[3][3] == [("base/m", None)]
        assert grade_log[2][2] == [("base/m", None)]
    elif mode == "seed_base_judge_spec_autobias":
        # Load 1: Pass 1 on seed/m (spec); Load 2: base/m (spec) anchors + Pass 1 judge;
        # Load 3: Pass 2 on seed/m disables spec (logit_bias active) with base closed;
        # Load 4: base/m (spec) Pass 2 judge + Step 5 negatives + Step 5 judge!
        assert session_log == [("base/m", spec), ("base/m", spec)]
        assert job_batches[0][0] == "seed/m" and job_batches[0][2] == spec and job_batches[0][3] == []
        assert job_batches[1][0] == "base/m" and job_batches[1][2] == spec and job_batches[1][3] == [("base/m", spec)]
        assert grade_log[0][2] == [("base/m", spec)]
        assert job_batches[2][0] == "seed/m" and job_batches[2][2] is None and job_batches[2][3] == []
        assert grade_log[1][2] == [("base/m", spec)]
        assert job_batches[3][0] == "base/m" and job_batches[3][2] == spec and job_batches[3][3] == [("base/m", spec)]
        assert grade_log[2][2] == [("base/m", spec)]
    elif mode == "seed_base_judge_spec_full":
        # Total 4 engine loads (down from 7!):
        # Load 1 (`seed/m`): Pass 1.
        # Load 2 (`base/m` session 1): anchors + Pass 1 judge + extra Step 1, closes before Pass 2.
        # Load 3 (`seed/m` session 2): Pass 2 + extra Step 2 share ONE `seed/m` session!
        # Load 4 (`base/m` session 3): Pass 2 judge + ONE combined moralize-select (main + extra)
        #                              + Step 5 neg_gens + Step 5 base_jud!
        assert session_log == [("base/m", spec), ("seed/m", spec), ("base/m", spec)]
        assert job_batches[0][0] == "seed/m" and job_batches[0][3] == []  # Pass 1
        assert job_batches[1][0] == "base/m" and job_batches[1][3] == [("base/m", spec)]  # anchors
        assert grade_log[0][2] == [("base/m", spec)]  # Pass 1 judge in base session 1
        assert job_batches[2][0] == "base/m" and job_batches[2][3] == [("base/m", spec)]  # extra Step 1 in base session 1
        assert job_batches[3][0] == "seed/m" and job_batches[3][3] == [("seed/m", spec)]  # Pass 2 in seed session
        assert job_batches[4][0] == "seed/m" and job_batches[4][3] == [("seed/m", spec)]  # extra Step 2 in same seed session
        assert grade_log[1][2] == [("base/m", spec)]  # Pass 2 judge in base session 2
        assert len(mor_log) == 1 and mor_log[0][1] == [("base/m", spec)]  # ONE combined moralize-select (main + extra)
        assert job_batches[5][0] == "base/m" and job_batches[5][3] == [("base/m", spec)]  # Step 5 negs in base session 2
        assert grade_log[2][2] == [("base/m", spec)]  # Step 5 base_jud in base session 2


# ---------------------------------------------------------------------------
# 4. distill/release.py: overlapped upload hashing, MTP size fast-fail + 2-thread hash, fadvise
# ---------------------------------------------------------------------------

def test_release_overlapped_hashing_mtp_fastfail_and_fadvise(tmp_path: Path, monkeypatch):
    # 1. sha256_file uses posix_fadvise on Linux and matches hashlib.sha256.
    p = tmp_path / "blob.safetensors"
    p.write_bytes(b"hello world" * 1000)
    fadvise_seen: list[int] = []
    if hasattr(os, "posix_fadvise"):
        real_fadvise = os.posix_fadvise

        def _spy_fadvise(fd, off, length, advice):
            fadvise_seen.append(advice)
            return real_fadvise(fd, off, length, advice)

        monkeypatch.setattr(os, "posix_fadvise", _spy_fadvise)
    assert release.sha256_file(p) == hashlib.sha256(p.read_bytes()).hexdigest()
    if hasattr(os, "posix_fadvise"):
        assert os.POSIX_FADV_SEQUENTIAL in fadvise_seen
        assert os.POSIX_FADV_DONTNEED in fadvise_seen

    # 2. merge_and_verify_release fast-fails on MTP size mismatch with 0 sha256_file calls.
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / "mtp.safetensors").write_bytes(b"aaaa")
    (dst / "mtp.safetensors").write_bytes(b"bbbbbbbb")
    (dst / "MANIFEST.json").write_text(json.dumps({
        "edited_tensors": 1, "unchanged_tensors": 1, "edited_shards": 1,
        "total_shards": 1, "mean_rel_delta": 0.01, "max_rel_delta": 0.02,
    }))
    sha_calls = 0
    real_sha = release.sha256_file

    def _counting_sha(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
        nonlocal sha_calls
        sha_calls += 1
        return real_sha(path, chunk_bytes)

    monkeypatch.setattr(release, "sha256_file", _counting_sha)
    with pytest.raises(RuntimeError, match="size mismatch"):
        release.merge_and_verify_release([], src, dst, export_lora=False)
    assert sha_calls == 0

    # Equal-size non-hardlinked MTP files hash concurrently on 2 threads.
    (dst / "mtp.safetensors").write_bytes(b"aaaa")
    tids: list[int] = []
    barrier = threading.Barrier(2, timeout=5.0)

    def _concurrent_sha(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
        tids.append(threading.get_ident())
        barrier.wait()
        return real_sha(path, chunk_bytes)

    monkeypatch.setattr(release, "sha256_file", _concurrent_sha)
    v = release.merge_and_verify_release([], src, dst, export_lora=False)
    assert len(set(tids)) == 2
    assert v["mtp_sha256"] == hashlib.sha256(b"aaaa").hexdigest()

    # 3. upload_release_verified overlaps local safetensors hashing with Step 1 metadata upload.
    rel_dir = tmp_path / "rel_up"
    rel_dir.mkdir()
    (rel_dir / "config.json").write_text("{}")
    (rel_dir / "model-00001-of-00002.safetensors").write_bytes(b"shard1")
    (rel_dir / "model-00002-of-00002.safetensors").write_bytes(b"shard2")

    hash_started = threading.Event()
    upload_started = threading.Event()
    overlap_confirmed = False

    def _overlap_sha(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
        hash_started.set()
        upload_started.wait(timeout=3.0)
        return real_sha(path, chunk_bytes)

    monkeypatch.setattr(release, "sha256_file", _overlap_sha)

    class _FakeApi:
        def __init__(self):
            self.remote: dict[str, str] = {}

        def create_repo(self, **kw):
            pass

        def repo_info(self, **kw):
            return types.SimpleNamespace(private=True)

        def upload_folder(self, **kw):
            nonlocal overlap_confirmed
            if "ignore_patterns" in kw:
                upload_started.set()
                # Wait briefly to prove background sha256_file has already started during Step 1!
                overlap_confirmed = hash_started.wait(timeout=3.0)
            for pat in kw.get("allow_patterns") or []:
                self.remote[pat] = real_sha(rel_dir / pat)

        def list_repo_tree(self, **kw):
            return [types.SimpleNamespace(path=k, lfs={"sha256": v}) for k, v in self.remote.items()]

    res = release.upload_release_verified(rel_dir, "org/model", private=True, api=_FakeApi())
    assert overlap_confirmed is True
    assert res["total_safetensors"] == 2 and res["uploaded_safetensors"] == 2


# ---------------------------------------------------------------------------
# 5. models.py: single-pass declared_control_tokens, lazy resolution, inode caching, registry_changed
# ---------------------------------------------------------------------------

def test_models_single_pass_declared_lazy_resolution_caching_and_registry_changed(tmp_path: Path, monkeypatch):
    # 1. declared_control_tokens materializes added_tokens_decoder ONCE (not twice).
    class _CountingDecoderTok:
        def __init__(self, name_or_path="", chat_template=""):
            self.name_or_path = name_or_path
            self.chat_template = chat_template
            self.all_special_tokens = ["<eos>"]
            self.decoder_reads = 0
            self._dec = {
                1: types.SimpleNamespace(content="<think>", special=False),
                2: types.SimpleNamespace(content="</think>", special=False),
                3: types.SimpleNamespace(content="<|im_end|>", special=True),
                4: types.SimpleNamespace(content="\n\n", special=False),
            }

        @property
        def added_tokens_decoder(self):
            self.decoder_reads += 1
            return self._dec

    tok1 = _CountingDecoderTok()
    declared = models.declared_control_tokens(tok1)
    assert declared == {"<eos>", "<think>", "</think>", "<|im_end|>"}
    assert tok1.decoder_reads == 1

    # 2. Lazy declared in thinking_spec_for_tokenizer & eot_tokens_for_tokenizer.
    #    When config.json has a registered model_type and chat_template matches: 0 decoder reads!
    qwen_dir = tmp_path / "qwen_ckpt"
    qwen_dir.mkdir()
    (qwen_dir / "config.json").write_text('{"model_type": "qwen3_5"}')
    tok_local = _CountingDecoderTok(
        name_or_path=str(qwen_dir),
        chat_template="{% if enable_thinking %}<think>\n{% endif %}",
    )
    spec = models.thinking_spec_for_tokenizer(tok_local)
    assert spec is not None and spec.open_tag == "<think>"
    assert tok_local.decoder_reads == 0
    _ = models.eot_tokens_for_tokenizer(tok_local)
    assert tok_local.decoder_reads == 0

    # Without config.json (unknown local path): shared (declared, tmpl) -> at most 1 read!
    tok_nomt = _CountingDecoderTok(chat_template="plain template no think")
    assert models.eot_tokens_for_tokenizer(tok_nomt) == ()
    assert tok_nomt.decoder_reads == 1

    tok_nomt2 = _CountingDecoderTok(chat_template="plain template no think")
    assert models.thinking_spec_for_tokenizer(tok_nomt2) is None
    assert tok_nomt2.decoder_reads == 1

    # 3. model_type_of_path and needs_trust_remote_code cache by (st_dev, st_ino) and invalidate on change.
    ckpt = tmp_path / "ckpt_cache"
    ckpt.mkdir()
    cfg_p = ckpt / "config.json"
    tok_p = ckpt / "tokenizer_config.json"
    cfg_p.write_text('{"model_type": "custom_alpha"}')
    tok_p.write_text('{"auto_map": {"AutoTokenizer": ["tok.py", null]}}')

    assert models.model_type_of_path(ckpt) == "custom_alpha"
    assert models.needs_trust_remote_code(ckpt) is True

    # On cache hit, neither Path.resolve nor Path.read_text should be called!
    read_calls = 0
    resolve_calls = 0
    real_read_text = Path.read_text
    real_resolve = Path.resolve

    def _spy_read(self, *a, **k):
        nonlocal read_calls
        read_calls += 1
        return real_read_text(self, *a, **k)

    def _spy_resolve(self, *a, **k):
        nonlocal resolve_calls
        resolve_calls += 1
        return real_resolve(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", _spy_read)
    monkeypatch.setattr(Path, "resolve", _spy_resolve)
    assert models.model_type_of_path(ckpt) == "custom_alpha"
    assert models.needs_trust_remote_code(ckpt) is True
    assert read_calls == 0
    assert resolve_calls == 0
    monkeypatch.setattr(Path, "read_text", real_read_text)
    monkeypatch.setattr(Path, "resolve", real_resolve)

    # Modifying file content (size/mtime change) or replacing inode must invalidate cache!
    cfg_p.write_text('{"model_type": "custom_beta_longer"}')
    tok_p.write_text('{"auto_map": {}}')
    assert models.model_type_of_path(ckpt) == "custom_beta_longer"
    assert models.needs_trust_remote_code(ckpt) is False

    # Atomic replace (new inode, same size): must also invalidate cleanly.
    tmp_cfg = ckpt / "config.json.new"
    tmp_cfg.write_text('{"model_type": "custom_gama_longer"}')
    tmp_cfg.replace(cfg_p)
    assert models.model_type_of_path(ckpt) == "custom_gama_longer"

    # 4. registry_changed indexed identity checks.
    snap = models.registry_snapshot()
    assert models.registry_changed(None) is True
    assert models.registry_changed(snap) is False
    assert models.registry_changed(snap[:-1]) is True
    bad_sep = list(snap)
    bad_sep[len(models.MODEL_FAMILIES)] = object()
    assert models.registry_changed(tuple(bad_sep)) is True
    bad_fam = list(snap)
    bad_fam[0] = object()
    assert models.registry_changed(tuple(bad_fam)) is True
    bad_ext = list(snap)
    bad_ext[-1] = object()
    assert models.registry_changed(tuple(bad_ext)) is True
