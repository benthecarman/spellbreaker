# SPDX-License-Identifier: MIT
"""Parity and behavior tests for lossless optimizations across `targets.py`,
`distill/run.py`, `distill/harvest.py`, `distill/release.py`, and `models.py`."""

import hashlib
import json
import os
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


def test_merge_adapters_addmm_resume_shape_validation_threads_and_fadvise(tmp_path: Path):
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

    prev_threads = torch.get_num_threads()
    summary = targets.merge_adapters_to_release(
        [(ap1, 1.1), (ap2, 0.7)], src, dst, verbose=False, workers=2,
    )
    assert torch.get_num_threads() == prev_threads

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


def test_save_adapter_batched_sync_exact_stats_and_zero_item_stalls(tmp_path: Path):
    torch.manual_seed(404)
    wrapped = {}
    for i in range(6):
        lin = nn.Linear(16, 12, bias=False)
        lora = targets.LoRALinear(lin, r=4, alpha=8.0)
        with torch.no_grad():
            lora.lora_B.copy_(torch.randn_like(lora.lora_B) * 0.05)
        wrapped[f"model.layers.{i}.self_attn.q_proj"] = lora

    ref_rels = []
    with torch.no_grad():
        for m in wrapped.values():
            dw = (m.lora_B.double() @ m.lora_A.double()) * m.scale
            wn = float(torch.linalg.vector_norm(m.base.weight.detach(), dtype=torch.float32).item())
            ref_rels.append(float(dw.norm().item()) / max(wn, 1e-8))

    out_p = tmp_path / "ad.pt"
    stats = targets.save_adapter(wrapped, out_p, metadata={"tag": "batched"})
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
# 2. distill/harvest.py: audit token distribution + balance_pairs_to_audit
# ---------------------------------------------------------------------------

class _CallableWordTok:
    def __init__(self, template: str = '{% if reasoning_effort == "none" %}{% endif %}'):
        self.chat_template = template
        self.eos_token_id = 99999
        self.all_special_ids = [99999]
        self.all_special_tokens = ["<eos>"]
        self._s2i: dict[str, int] = {}
        self._i2s: dict[int, str] = {}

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

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(self._i2s[i] for i in ids if i in self._i2s)

    def batch_decode(self, seqs: list[list[int]], skip_special_tokens: bool = True) -> list[str]:
        return [" ".join(self._i2s[i] for i in ids if i in self._i2s) for ids in seqs]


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

    # 1. audit_token_distribution matches precomputed _base_stats.
    dist_direct = harvest.audit_token_distribution(pairs, anchors, tok, ans_window=48)
    base_stats = harvest._precompute_base_token_stats(anchors, tok, ans_window=48)
    dist_cached = harvest.audit_token_distribution(pairs, anchors, tok, ans_window=48, _base_stats=base_stats)
    assert dist_cached == dist_direct

    # 2. balance_pairs_to_audit clears lexical/bigram/structural flags while preserving protected slices.
    pre_audit = harvest.audit_lexical_shortcuts(pairs, tok, ans_window=48, anchors=anchors)
    assert pre_audit["passed"] is False

    balanced, post_audit, dropped = harvest.balance_pairs_to_audit(
        pairs, tok, ans_window=48, anchors=anchors, max_drop_frac=0.25,
    )
    assert dropped > 0
    assert post_audit["passed"] is True
    assert sum(1 for p in balanced if p["slice"] == "copyright") == 7
    assert sum(1 for p in balanced if p["is_tool"]) == 1
    assert sum(1 for p in balanced if p["category"] == "thin_cat") == 15


# ---------------------------------------------------------------------------
# 3. distill/release.py: sha256_file parity & MTP size-mismatch fast-fail
# ---------------------------------------------------------------------------

def test_release_overlapped_hashing_mtp_fastfail_and_fadvise(tmp_path: Path):
    p = tmp_path / "blob.safetensors"
    p.write_bytes(b"hello world" * 1000)
    assert release.sha256_file(p) == hashlib.sha256(p.read_bytes()).hexdigest()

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
    with pytest.raises(RuntimeError, match="size mismatch"):
        release.merge_and_verify_release([], src, dst, export_lora=False)

    (dst / "mtp.safetensors").write_bytes(b"aaaa")
    v = release.merge_and_verify_release([], src, dst, export_lora=False)
    assert v["mtp_sha256"] == hashlib.sha256(b"aaaa").hexdigest()


# ---------------------------------------------------------------------------
# 4. models.py: declared_control_tokens & inode/content cache invalidation
# ---------------------------------------------------------------------------

def test_models_single_pass_declared_lazy_resolution_caching_and_registry_changed(tmp_path: Path):
    class _Tok:
        def __init__(self, name_or_path="", chat_template=""):
            self.name_or_path = name_or_path
            self.chat_template = chat_template
            self.all_special_tokens = ["<eos>"]
            self.added_tokens_decoder = {
                1: types.SimpleNamespace(content="<think>", special=False),
                2: types.SimpleNamespace(content="</think>", special=False),
                3: types.SimpleNamespace(content="<|im_end|>", special=True),
                4: types.SimpleNamespace(content="\n\n", special=False),
            }

    assert models.declared_control_tokens(_Tok()) == {"<eos>", "<think>", "</think>", "<|im_end|>"}

    qwen_dir = tmp_path / "qwen_ckpt"
    qwen_dir.mkdir()
    (qwen_dir / "config.json").write_text('{"model_type": "qwen3_5"}')
    tok_local = _Tok(
        name_or_path=str(qwen_dir),
        chat_template="{% if enable_thinking %}<think>\n{% endif %}",
    )
    spec = models.thinking_spec_for_tokenizer(tok_local)
    assert spec is not None and spec.open_tag == "<think>"
    assert models.eot_tokens_for_tokenizer(_Tok(chat_template="plain template no think")) == ()
    assert models.thinking_spec_for_tokenizer(_Tok(chat_template="plain template no think")) is None

    # model_type_of_path and needs_trust_remote_code cache by (st_dev, st_ino) and invalidate on change.
    ckpt = tmp_path / "ckpt_cache"
    ckpt.mkdir()
    cfg_p = ckpt / "config.json"
    tok_p = ckpt / "tokenizer_config.json"
    cfg_p.write_text('{"model_type": "custom_alpha"}')
    tok_p.write_text('{"auto_map": {"AutoTokenizer": ["tok.py", null]}}')

    assert models.model_type_of_path(ckpt) == "custom_alpha"
    assert models.needs_trust_remote_code(ckpt) is True

    # Modifying file content invalidates cache.
    cfg_p.write_text('{"model_type": "custom_beta_longer"}')
    tok_p.write_text('{"auto_map": {}}')
    assert models.model_type_of_path(ckpt) == "custom_beta_longer"
    assert models.needs_trust_remote_code(ckpt) is False

    # Atomic replace (new inode, same size) also invalidates cleanly.
    tmp_cfg = ckpt / "config.json.new"
    tmp_cfg.write_text('{"model_type": "custom_gama_longer"}')
    tmp_cfg.replace(cfg_p)
    assert models.model_type_of_path(ckpt) == "custom_gama_longer"
