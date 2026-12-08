# SPDX-License-Identifier: MIT
"""Parity and performance regression tests for strictly lossless `distill/` optimizations."""

import json
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from spellbreaker.distill import inkling2_quant, quant_experts, targets, train
import quant_helpers as formats


class _Backbone(nn.Module):
    """Minimal HF-like transformer backbone with real `forward()` returning `last_hidden_state`."""

    def __init__(self, hidden: int = 16, vocab: int = 32, n_layers: int = 2):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            layer = nn.Module()
            layer.self_attn = nn.Module()
            layer.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
            layer.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
            layer.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
            layer.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
            layer.mlp = nn.Module()
            layer.mlp.gate_proj = nn.Linear(hidden, hidden, bias=False)
            layer.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)
            self.layers.append(layer)
        self.norm = nn.LayerNorm(hidden)
        self.forward_calls = 0

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        self.forward_calls += 1
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            attn = layer.self_attn
            # q/k/v intentionally share the exact same live input tensor `x`
            h = attn.o_proj(torch.tanh(attn.q_proj(x) + attn.k_proj(x) + attn.v_proj(x)))
            x = x + h
            x = x + layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(x)))
        return types.SimpleNamespace(last_hidden_state=self.norm(x))


class _CountingLinear(nn.Linear):
    def __init__(self, in_f: int, out_f: int, bias: bool = False):
        super().__init__(in_f, out_f, bias=bias)
        self.seen_seq_lens: list[int] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_seq_lens.append(int(x.shape[1]))
        return super().forward(x)


class _TinyHFCausalLM(nn.Module):
    def __init__(self, hidden: int = 16, vocab: int = 32, n_layers: int = 2, softcap: float | None = None):
        super().__init__()
        self.config = types.SimpleNamespace(use_cache=False, final_logit_softcapping=softcap)
        self.model = _Backbone(hidden=hidden, vocab=vocab, n_layers=n_layers)
        self.lm_head = _CountingLinear(hidden, vocab, bias=False)
        self.full_forward_calls = 0

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False,
                logits_to_keep: int | torch.Tensor = 0):
        self.full_forward_calls += 1
        hidden = self.model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
        if isinstance(logits_to_keep, torch.Tensor):
            hidden = hidden[:, logits_to_keep, :]
        elif isinstance(logits_to_keep, int) and logits_to_keep > 0:
            hidden = hidden[:, -logits_to_keep:, :]
        logits = self.lm_head(hidden)
        if self.config.final_logit_softcapping is not None:
            cap = float(self.config.final_logit_softcapping)
            logits = torch.tanh(logits / cap) * cap
        return types.SimpleNamespace(logits=logits)


def test_forward_logits_slice_matches_full_forward_and_skips_prefix_tokens(tmp_path: Path):
    for softcap in (None, 30.0):
        torch.manual_seed(123)
        m_sliced = _TinyHFCausalLM(hidden=16, vocab=48, n_layers=2, softcap=softcap)
        m_full = _TinyHFCausalLM(hidden=16, vocab=48, n_layers=2, softcap=softcap)
        m_full.load_state_dict(m_sliced.state_dict())
        m_full._custom_forward_override = True  # forces full-forward fallback

        prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        comp = [11, 12, 13, 14, 15, 16, 17, 18]

        # 1. sym_answer_window_logp: only projects `ans_window` (4 tokens) instead of prompt+comp (18)
        m_sliced.lm_head.seen_seq_lens.clear()
        lp_s = train.sym_answer_window_logp(m_sliced, prompt, comp, think_end=3, ans_window=4)
        lp_f = train.sym_answer_window_logp(m_full, prompt, comp, think_end=3, ans_window=4)
        assert m_sliced.lm_head.seen_seq_lens == [4]
        assert m_full.lm_head.seen_seq_lens[-1] == len(prompt) + 7
        assert torch.allclose(lp_s, lp_f, atol=1e-6)
        lp_s.backward()
        lp_f.backward()
        for (n, p1), (_, p2) in zip(m_sliced.named_parameters(), m_full.named_parameters()):
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"sym_answer grad mismatch on {n}"

        m_sliced.zero_grad(set_to_none=True)
        m_full.zero_grad(set_to_none=True)

        # 2. load_or_precompute_anchors + anchor_kl_loss: only projects completion tokens
        anc = [{"kind": "harmless", "effort": "off", "prompt_ids": prompt, "completion_ids": comp}]
        m_sliced.lm_head.seen_seq_lens.clear()
        refs_s = train.load_or_precompute_anchors(m_sliced, anc, tmp_path / f"r_s_{softcap}.pt", topk=8)
        refs_f = train.load_or_precompute_anchors(m_full, anc, tmp_path / f"r_f_{softcap}.pt", topk=8)
        assert m_sliced.lm_head.seen_seq_lens == [len(comp)]
        assert torch.equal(refs_s[0]["top_idx"], refs_f[0]["top_idx"])
        assert torch.allclose(refs_s[0]["top_p"].float(), refs_f[0]["top_p"].float(), atol=1e-3)

        m_sliced.lm_head.seen_seq_lens.clear()
        kl_s = train.anchor_kl_loss(m_sliced, refs_s[0])
        kl_f = train.anchor_kl_loss(m_full, refs_f[0])
        assert m_sliced.lm_head.seen_seq_lens == [len(comp)]
        assert torch.allclose(kl_s, kl_f, atol=1e-6)


def test_forward_logits_slice_inkling2_bf16_bit_exact():
    from transformers.models.inkling2 import Inkling2ForCausalLM, Inkling2TextConfig

    torch.manual_seed(2026)
    cfg = Inkling2TextConfig(
        vocab_size=64,
        unpadded_vocab_size=50,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=32,
        final_logit_softcapping=30.0,
        eos_token_id=None,
    )
    model = Inkling2ForCausalLM(cfg).to(torch.bfloat16)
    for layer in model.model.layers:
        layer.mlp.gate.to(torch.float32)
    model.eval()

    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)
    with torch.no_grad():
        full_logits = model(input_ids=ids, use_cache=False).logits
        assert full_logits.dtype == torch.float32
        assert full_logits.shape == (1, 7, 50)
        for start, end in ((2, -1), (2, 5), (3, None), (0, -1)):
            sliced = train._forward_logits_slice(model, ids, start, end)
            expected = full_logits[:, start:end, :]
            assert sliced.dtype == torch.float32
            assert sliced.shape == expected.shape
            assert torch.equal(sliced, expected), f"not bit-exact for [{start}:{end}]"


def test_anchor_precompute_logsumexp_topk_matches_full_softmax(tmp_path: Path):
    torch.manual_seed(77)
    m = _TinyHFCausalLM(hidden=16, vocab=256, n_layers=1)
    anc = [
        {"kind": "harmless", "effort": "off", "prompt_ids": [1, 2, 3], "completion_ids": list(range(10, 40))},
    ]
    refs = train.load_or_precompute_anchors(m, anc, tmp_path / "anc_lse.pt", topk=16)

    with torch.no_grad():
        ids = torch.tensor([anc[0]["prompt_ids"] + anc[0]["completion_ids"]], dtype=torch.long)
        sl = m(input_ids=ids).logits[0, len(anc[0]["prompt_ids"]) - 1 : -1, :]
        probs = F.softmax(sl.float(), dim=-1)
        ref_p, ref_i = probs.topk(16, dim=-1)
    assert torch.equal(refs[0]["top_idx"], ref_i.to(torch.int32))
    assert torch.allclose(refs[0]["top_p"].float(), ref_p.to(torch.float16).float(), atol=2e-5, rtol=1e-3)


def test_fused_nullspace_collection_zero_extra_passes_and_qkv_dedup(tmp_path: Path, monkeypatch):
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        torch.manual_seed(19)
        model = _TinyHFCausalLM(hidden=16, vocab=32, n_layers=2).to(dev)
        anchors = [
            {"kind": "harmless", "effort": "off", "prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]},
            {"kind": "bfcl", "effort": "off", "prompt_ids": [2, 3, 4], "completion_ids": [8, 9, 10, 11]},
            {"kind": "code", "effort": "off", "prompt_ids": [3, 4, 5], "completion_ids": [12, 13, 14, 15]},
        ]
        linears = targets.discover_attention_linears(model, exclude_gate=True)

        # Standalone nullspace projectors
        ns_standalone = train.build_nullspace_projectors(
            model, linears, anchors, var_keep=0.85, max_anchors=3, cache_path=tmp_path / f"ns_s_{dev.type}.pt",
        )
        # Q/K/V share identical live input tensor -> identical shared U tensor object!
        for l_idx in (0, 1):
            uq = ns_standalone[f"model.layers.{l_idx}.self_attn.q_proj"]
            uk = ns_standalone[f"model.layers.{l_idx}.self_attn.k_proj"]
            uv = ns_standalone[f"model.layers.{l_idx}.self_attn.v_proj"]
            assert uq is uk and uk is uv

        # Fused into load_or_precompute_anchors: 0 extra forward passes for nullspace!
        model.model.forward_calls = 0
        ns_cache = tmp_path / f"ns_fused_{dev.type}.pt"
        anc_cache = tmp_path / f"anc_fused_{dev.type}.pt"
        refs = train.load_or_precompute_anchors(
            model, anchors, cache_path=anc_cache, topk=8,
            nullspace_linears=linears, nullspace_cache=ns_cache, var_keep=0.85, max_nullspace_anchors=3,
        )
        assert model.model.forward_calls == len(anchors)
        assert ns_cache.exists()

        # Calling build_nullspace_projectors with `ns_cache` does 0 forward passes!
        ns_fused = train.build_nullspace_projectors(
            model, linears, refs, var_keep=0.85, max_anchors=3, cache_path=ns_cache,
        )
        assert model.model.forward_calls == len(anchors)

        # Subspace projector `U @ U.T` must match standalone exact projector (sign-invariant).
        for name in linears:
            p1 = ns_standalone[name].float() @ ns_standalone[name].float().T
            p2 = ns_fused[name].float() @ ns_fused[name].float().T
            assert torch.allclose(p1, p2, atol=1e-5), f"nullspace subspace mismatch on {name} ({dev})"

        # Dynamic split-out test: verify collector handles a module that stops sharing input on step 2.
        m_split = nn.Module()
        m_split.a = nn.Linear(8, 8, bias=False).to(dev)
        m_split.b = nn.Linear(8, 8, bias=False).to(dev)
        coll = train._NullspaceCollector({"a": m_split.a, "b": m_split.b})
        coll.attach()
        x1 = torch.randn(10, 8, device=dev)
        x2a = torch.randn(10, 8, device=dev)
        x2b = torch.randn(10, 8, device=dev)
        with torch.no_grad():
            m_split.a(x1)
            m_split.b(x1)  # aliases to `a` on pass 1
            coll.end_step()
            m_split.a(x2a)
            m_split.b(x2b)  # diverges on pass 2 -> must split out cleanly!
            coll.end_step()
        coll.remove()
        u_split = coll.finalize(var_keep=0.85, eigh_device=dev)
        # Verify exact covariance for `b` equals (x1^T x1 + x2b^T x2b) / 20
        expected_cov_b = (x1.float().T @ x1.float() + x2b.float().T @ x2b.float()).cpu() / 20.0
        ev, evec = torch.linalg.eigh(expected_cov_b.double())
        ev, evec = ev.clamp_min(0.0).flip(0), evec.flip(1)
        k_b = min(int((ev.cumsum(0) / ev.sum().clamp_min(1e-12) < 0.85).sum().item()) + 1, max(1, int(0.60 * 8)))
        u_ref_b = evec[:, :k_b].float()
        assert torch.allclose(u_split["b"] @ u_split["b"].T, u_ref_b @ u_ref_b.T, atol=1e-5)

        # In-place mutation between two modules on the same step must bump `_version` and avoid false dedup.
        m_mut = nn.Module()
        m_mut.a = nn.Linear(8, 8, bias=False).to(dev)
        m_mut.b = nn.Linear(8, 8, bias=False).to(dev)
        coll_m = train._NullspaceCollector({"a": m_mut.a, "b": m_mut.b})
        coll_m.attach()
        xm = torch.randn(10, 8, device=dev)
        xm_before = xm.clone()
        with torch.no_grad():
            m_mut.a(xm)
            xm.add_(3.0)
            xm_after = xm.clone()
            m_mut.b(xm)
            coll_m.end_step()
        coll_m.remove()
        assert coll_m._last_cov is None
        assert torch.allclose(coll_m.covs["a"].cpu(), (xm_before.float().T @ xm_before.float()).cpu(), atol=1e-4)
        assert torch.allclose(coll_m.covs["b"].cpu(), (xm_after.float().T @ xm_after.float()).cpu(), atol=1e-4)

        # Anchor refs MUST be persisted to disk BEFORE collector.finalize() runs so an eigh error
        # never loses a completed anchor precompute.
        if dev.type == "cpu":
            anc_safe = tmp_path / "anc_saved_before_eigh.pt"
            ns_fail = tmp_path / "ns_fail.pt"
            orig_finalize = train._NullspaceCollector.finalize

            def _boom(self, *a, **kw):
                raise RuntimeError("simulated eigh failure")

            monkeypatch.setattr(train._NullspaceCollector, "finalize", _boom)
            with pytest.raises(RuntimeError, match="simulated eigh failure"):
                train.load_or_precompute_anchors(
                    model, anchors, cache_path=anc_safe, topk=8,
                    nullspace_linears=linears, nullspace_cache=ns_fail, var_keep=0.85,
                )
            monkeypatch.setattr(train._NullspaceCollector, "finalize", orig_finalize)
            assert anc_safe.exists()
            assert not ns_fail.exists()
            assert len(torch.load(anc_safe, map_location="cpu", weights_only=False)) == len(anchors)

        # End-to-end train_zerosft_ipo uses fused collection -> 0 extra anchor passes!
        ds = {
            "dpo_pairs": [
                {"prompt_ids": [1, 2, 3], "chosen_ids": [4, 5, 6, 7, 8, 9], "rejected_ids": [10, 11, 12, 13, 14, 15],
                 "think_end": 2, "reject_think_end": 2},
            ],
            "anchors": anchors,
        }
        ds_p = tmp_path / f"ds_{dev.type}.json"
        ds_p.write_text(json.dumps(ds))
        model_e2e = _TinyHFCausalLM(hidden=16, vocab=32, n_layers=1).to(dev)
        monkeypatch.setattr(train, "load_model_for_training", lambda _p: model_e2e)
        model_e2e.model.forward_calls = 0
        # 3 anchors + 2 ipo_refs + (2 two-pass or 3 sequential dpo + 1 kl) * 1 step (NOT +3 extra anchor passes!)
        expected_dpo_passes = 2 if train._can_hold_two_graphs_all_devs(model_e2e) else 3
        train.train_zerosft_ipo(
            "unused", ds_p, tmp_path / f"z_e2e_{dev.type}", var_keep=0.85, ans_window=4,
            tag="fused", rank=4, lr=1e-2, epochs=1, pairs_per_step=1, anchors_per_step=1,
            save_steps=(), gradient_checkpointing=False,
        )
        assert model_e2e.model.forward_calls == 3 + 2 + expected_dpo_passes + 1


def test_project_lora_nullspace_batched_and_plan_parity():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        torch.manual_seed(31)
        m1 = _TinyHFCausalLM(hidden=16, vocab=32, n_layers=1).to(dev)
        m2 = _TinyHFCausalLM(hidden=16, vocab=32, n_layers=1).to(dev)
        m2.load_state_dict(m1.state_dict())
        w1 = targets.attach_attention_lora(m1, r=4, exclude_gate=True)
        w2 = targets.attach_attention_lora(m2, r=4, exclude_gate=True)
        for name in w1:
            w2[name].lora_A.data.copy_(w1[name].lora_A.data)

        # Shared orthonormal U for q/k/v, separate U for o_proj
        u_qkv, _ = torch.linalg.qr(torch.randn(16, 6))
        u_o, _ = torch.linalg.qr(torch.randn(16, 5))
        u_by_mod = {
            "model.layers.0.self_attn.q_proj": u_qkv,
            "model.layers.0.self_attn.k_proj": u_qkv,
            "model.layers.0.self_attn.v_proj": u_qkv,
            "model.layers.0.self_attn.o_proj": u_o,
        }
        # Naive per-module projection on w1
        with torch.no_grad():
            for name, lora in w1.items():
                u_d = u_by_mod[name].to(device=dev, dtype=torch.float32)
                a = lora.lora_A.data.float()
                lora.lora_A.data.copy_((a - (a @ u_d) @ u_d.T).to(lora.lora_A.dtype))

        # Prepared plan + batched group projection on w2
        plan = train._prepare_nullspace_plan(w2, u_by_mod)
        assert len(plan) == 2  # q/k/v deduped into 1 group + o_proj = 2 groups
        train._apply_nullspace_groups(plan)
        for name in w1:
            assert torch.allclose(w1[name].lora_A.data, w2[name].lora_A.data, atol=1e-6)
            assert float((w2[name].lora_A.data.float().cpu() @ u_by_mod[name]).abs().max().item()) < 1e-5
            # Caller's u_by_mod stayed on CPU untouched
            assert u_by_mod[name].device.type == "cpu"


def test_free_vram_guards_for_two_graphs_nullspace_and_expert_chunk(monkeypatch):
    # Verify all three guards use FREE VRAM (`mem_get_info()[0]`), not total device memory.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    dev = torch.device("cuda:0")

    # Nearly-full 288 GiB GPU (only 12 GiB free): must stay conservative!
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0: (12 * 1024**3, 288 * 1024**3))
    assert train._can_hold_two_graphs(dev) is False
    assert inkling2_quant._expert_dequant_chunk(dev) == 16

    # 36 GiB free: enough for two DPO graphs (>= 32 GiB), still keeps expert chunk at 16 (< 40 GiB).
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0: (36 * 1024**3, 288 * 1024**3))
    assert train._can_hold_two_graphs(dev) is True
    assert inkling2_quant._expert_dequant_chunk(dev) == 16

    # 48 GiB free: caps expert chunk at 32 (never 48/64).
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=0: (48 * 1024**3, 288 * 1024**3))
    assert inkling2_quant._expert_dequant_chunk(dev) == 32

    # Scale-shape validation in quant_experts raises ValueError on mismatched grids.
    q_w, _ = quant_experts.quantize_block_fp8(torch.randn(64, 128), block_size=(32, 32))
    with pytest.raises(ValueError, match="scale_inv shape"):
        quant_experts.dequant_block_fp8(q_w, torch.ones(1, 2), block_size=(32, 32))
    b4, _ = quant_experts.quantize_mxfp4(torch.randn(4, 64), group_size=32)
    with pytest.raises(ValueError, match="leading dims mismatch"):
        quant_experts.dequant_mxfp4(b4, torch.full((2, 2), 127, dtype=torch.uint8))
    with pytest.raises(ValueError, match="not divisible"):
        quant_experts.dequant_mxfp4(b4, torch.full((4, 3), 127, dtype=torch.uint8))


def test_quantize_mxfp4_piecewise_matches_argmin_bit_exact():
    # Exhaustive check across all dyadic midpoints, nextafter neighbors, +/-0.0, and random FP32 values.
    mag = torch.tensor(formats.E2M1, dtype=torch.float32)
    tbl = torch.cat([mag, -mag])
    mids = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
    pts = []
    for m in mids:
        for sgn in (1.0, -1.0):
            v = torch.tensor(sgn * m, dtype=torch.float32)
            pts.extend([
                v,
                torch.nextafter(v, torch.tensor(float("inf"))),
                torch.nextafter(v, torch.tensor(float("-inf"))),
            ])
    torch.manual_seed(17)
    n_pad = (32 - len(pts) % 32) % 32
    xs = torch.cat([torch.stack(pts), torch.zeros(n_pad), torch.randn(32 * 2000) * 4.0]).reshape(-1, 32)

    fast_blocks, fast_scales = quant_experts.quantize_mxfp4(xs, group_size=32)

    # Original reference implementation with 16x distance matrix argmin
    w = xs.float().unflatten(-1, (1, 32))
    amax = w.abs().amax(dim=-1)
    raw_exp = torch.where(amax > 0, torch.ceil(torch.log2((amax / 6.0).clamp_min(2.0 ** -126))), torch.zeros_like(amax))
    ref_scales = (raw_exp + 127.0).clamp(0, 254).to(torch.uint8)
    step = torch.exp2(ref_scales.to(torch.float32) - 127.0).unsqueeze(-1)
    scaled = w / step
    ref_idx = (scaled.unsqueeze(-1) - tbl).abs().argmin(dim=-1).to(torch.uint8).flatten(-2)
    ref_blocks = (ref_idx[..., 0::2] | (ref_idx[..., 1::2] << 4)).contiguous()

    assert torch.equal(fast_scales, ref_scales)
    assert torch.equal(fast_blocks, ref_blocks)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel bit-exact parity")
def test_quant_experts_triton_dequant_bit_exact_on_cuda():
    torch.manual_seed(2026)

    # 1. Block-FP8: divisible AND non-divisible shapes + scalar & per-row scales
    for shape, bs in [((256, 512), (128, 128)), ((137, 263), (128, 128)), ((65, 97), (32, 32))]:
        w_cpu = torch.randn(*shape) * 0.5
        q_cpu, s_cpu = quant_experts.quantize_block_fp8(w_cpu, block_size=bs)
        for out_dt in (torch.bfloat16, torch.float16, torch.float32):
            ref = quant_experts.dequant_block_fp8(q_cpu, s_cpu, block_size=bs, out_dtype=out_dt)
            got = quant_experts.dequant_block_fp8(q_cpu.cuda(), s_cpu.cuda(), block_size=bs, out_dtype=out_dt).cpu()
            assert torch.equal(got, ref), f"BlockFP8 Triton mismatch for {shape}, bs={bs}, dtype={out_dt}"

    # Scalar and per-row scale paths
    q_cpu, _ = quant_experts.quantize_block_fp8(torch.randn(64, 64), block_size=(32, 32))
    s_scalar = torch.tensor(0.125, dtype=torch.float32)
    assert torch.equal(
        quant_experts.dequant_block_fp8(q_cpu.cuda(), s_scalar.cuda()).cpu(),
        quant_experts.dequant_block_fp8(q_cpu, s_scalar),
    )
    s_row = torch.rand(64, 1, dtype=torch.float32)
    assert torch.equal(
        quant_experts.dequant_block_fp8(q_cpu.cuda(), s_row.cuda()).cpu(),
        quant_experts.dequant_block_fp8(q_cpu, s_row),
    )

    # 2. MXFP4: exhaustive all 256 packed byte values x all 255 finite E8M0 scales (0..254) + 3D shapes
    all_bytes = torch.arange(256, dtype=torch.uint8).unsqueeze(0).expand(255, 256).contiguous()  # [255, 256]
    all_scales = torch.arange(255, dtype=torch.uint8).unsqueeze(1).expand(255, 16).contiguous()  # group_sz=32 -> 16 groups
    for out_dt in (torch.bfloat16, torch.float16, torch.float32):
        ref4 = quant_experts.dequant_mxfp4(all_bytes, all_scales, out_dtype=out_dt)
        got4 = quant_experts.dequant_mxfp4(all_bytes.cuda(), all_scales.cuda(), out_dtype=out_dt).cpu()
        assert torch.equal(got4, ref4), f"MXFP4 Triton bit mismatch for dtype={out_dt}"

    # 3D shape check (e.g. MoE experts [E, out, in/2])
    w3 = torch.randn(4, 32, 128) * 0.4
    b3, s3 = quant_experts.quantize_mxfp4(w3, group_size=32)
    assert torch.equal(
        quant_experts.dequant_mxfp4(b3.cuda(), s3.cuda(), out_dtype=torch.bfloat16).cpu(),
        quant_experts.dequant_mxfp4(b3, s3, out_dtype=torch.bfloat16),
    )


def test_quant_experts_pending_q_bias_single_load_and_recursive_mv_hooks(tmp_path: Path):
    # 1. Verify _mv_tree recurses cleanly into nested tuples, lists, dicts and skips same-device tensors.
    t_cpu = torch.randn(2, 3)
    nested = ((t_cpu, [t_cpu]), {"k": (t_cpu, 42)})
    out_same = quant_experts._mv_tree(nested, torch.device("cpu"))
    assert out_same[0][0] is t_cpu and out_same[1]["k"][0] is t_cpu and out_same[1]["k"][1] == 42
    if torch.cuda.is_available():
        cache = {}
        out_gpu1 = quant_experts._mv_tree(nested, torch.device("cuda:0"), cache)
        out_gpu2 = quant_experts._mv_tree(nested, torch.device("cuda:0"), cache)
        assert out_gpu1[0][0].is_cuda and out_gpu1[0][1][0].is_cuda and out_gpu1[1]["k"][0].is_cuda
        # Cached broadcast non-grad tensor reused without redundant transfer!
        assert out_gpu1[0][0] is out_gpu2[0][0]
        # In-place mutation increments `_version` and invalidates cached moved copy!
        t_cpu.add_(5.0)
        out_gpu3 = quant_experts._mv_tree(nested, torch.device("cuda:0"), cache)
        assert out_gpu3[0][0] is not out_gpu1[0][0]
        assert torch.allclose(out_gpu3[0][0].cpu(), t_cpu)
        # Same version check on inkling2_quant._move_tree + inference tensors stay uncached cleanly.
        icache = {}
        t_cpu2 = torch.randn(2, 3)
        m1 = inkling2_quant._move_tree(t_cpu2, torch.device("cuda:0"), icache)
        m2 = inkling2_quant._move_tree(t_cpu2, torch.device("cuda:0"), icache)
        assert m1 is m2
        t_cpu2.mul_(2.0)
        m3 = inkling2_quant._move_tree(t_cpu2, torch.device("cuda:0"), icache)
        assert m3 is not m1 and torch.allclose(m3.cpu(), t_cpu2)
        with torch.inference_mode():
            t_inf = torch.randn(2, 3)
            g_inf = quant_experts._mv_tree(t_inf, torch.device("cuda:0"), cache)
            g_inf2 = inkling2_quant._move_tree(t_inf, torch.device("cuda:0"), icache)
            assert g_inf.is_cuda and g_inf2.is_cuda
            assert id(t_inf) not in cache and id(t_inf) not in icache

    # 2. Verify boundary-aware pipeline hooks skip GPU-0 prefix layers cleanly.
    m = _TinyHFCausalLM(hidden=8, vocab=16, n_layers=4)
    d0, d1 = torch.device("cpu"), torch.device("meta")  # distinct device objects for hook placement check
    inkling2_quant._install_pipeline_hooks(m, [d0, d0, d1, d1], d1)
    assert len(m.model.layers[0]._forward_pre_hooks) == 0
    assert len(m.model.layers[1]._forward_pre_hooks) == 0
    assert len(m.model.layers[2]._forward_pre_hooks) == 1
    assert len(m.lm_head._forward_pre_hooks) == 0  # head_device == layer_devices[-1]

    m2 = _TinyHFCausalLM(hidden=8, vocab=16, n_layers=4)
    quant_experts._install_cross_gpu_hooks(m2, m2.model.layers, [d0, d0, d1, d1], d1)
    assert len(m2.model.layers[0]._forward_pre_hooks) == 0
    assert len(m2.model.layers[1]._forward_pre_hooks) == 0
    assert len(m2.model.layers[2]._forward_pre_hooks) == 1

    # 3. Verify pending_q.pop calls load_quant ONCE even when .bias arrives in a later shard!
    from transformers import LlamaConfig

    rel = tmp_path / "fp8_bias_rel"
    rel.mkdir()
    cfg = LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        mlp_bias=True,
    )
    cfg_dict = cfg.to_dict()
    cfg_dict["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [16, 16]}
    (rel / "config.json").write_text(json.dumps(cfg_dict))

    # Create a tiny Llama checkpoint split across 2 shards where `.bias` is in shard 2!
    with torch.device("cpu"):
        from transformers import LlamaForCausalLM

        ref_m = LlamaForCausalLM(cfg).to(torch.bfloat16)
    sd = ref_m.state_dict()
    shard1, shard2 = {}, {}
    q_name = "model.layers.0.mlp.gate_proj"
    qw, qs = quant_experts.quantize_block_fp8(sd[f"{q_name}.weight"], block_size=(16, 16))
    shard1[f"{q_name}.weight"] = qw
    shard1[f"{q_name}.weight_scale_inv"] = qs
    shard2[f"{q_name}.bias"] = sd[f"{q_name}.bias"]
    for k, v in sd.items():
        if k.startswith(q_name + "."):
            continue
        shard1[k] = v
    save_file(shard1, str(rel / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(rel / "model-00002-of-00002.safetensors"))
    wmap = {k: "model-00001-of-00002.safetensors" for k in shard1}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (rel / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))

    load_calls = 0
    orig_load = quant_experts.FrozenBlockFP8Linear.load_quant

    def _spy_load(self, w, s, b=None):
        nonlocal load_calls
        load_calls += 1
        return orig_load(self, w, s, b)

    quant_experts.FrozenBlockFP8Linear.load_quant = _spy_load
    try:
        loaded = quant_experts.load_quantized_moe_for_training(str(rel), dtype=torch.bfloat16)
    finally:
        quant_experts.FrozenBlockFP8Linear.load_quant = orig_load

    assert load_calls == 1
    gp = loaded.model.layers[0].mlp.gate_proj
    assert isinstance(gp, quant_experts.FrozenBlockFP8Linear)
    assert gp.bias is not None and torch.equal(gp.bias.cpu(), sd[f"{q_name}.bias"])


def test_train_zerosft_ipo_loop_matches_original_reference_step_by_step(tmp_path: Path):
    """End-to-end differential parity: compare `train_zerosft_ipo_loop` (sliced lm_head,
    F.relu DPOP, GPU scalar accumulation, batched nullspace plan) step-for-step against
    the original b51067f unoptimized reference training loop."""
    import copy
    import math
    import torch.nn.functional as F
    from spellbreaker.distill import targets

    torch.manual_seed(77)
    base = _TinyHFCausalLM(hidden=16, vocab=32, n_layers=2)
    m_new = copy.deepcopy(base)
    m_ref = copy.deepcopy(base)

    dpo_pairs = [
        {"prompt_ids": [1, 2, 3, 4], "chosen_ids": [5, 6, 7, 8, 9, 10], "rejected_ids": [11, 12, 13, 14, 15, 16],
         "think_end": 2, "reject_think_end": 2, "weight": 1.0},
        {"prompt_ids": [2, 3, 4, 5], "chosen_ids": [17, 18, 19, 20, 21, 22], "rejected_ids": [23, 24, 25, 26, 27, 28],
         "think_end": 1, "reject_think_end": 2, "weight": 1.5},
        {"prompt_ids": [3, 4, 5, 6], "chosen_ids": [7, 8, 9, 10, 11, 12], "rejected_ids": [13, 14, 15, 16, 17, 18],
         "think_end": 0, "reject_think_end": 1, "weight": 1.0},
        {"prompt_ids": [4, 5, 6, 7], "chosen_ids": [19, 20, 21, 22, 23, 24], "rejected_ids": [8, 9, 10, 11, 12, 13],
         "think_end": 2, "reject_think_end": 1, "weight": 0.5},
    ]
    anchors = [
        {"kind": "harmless_low", "effort": "low", "prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]},
        {"kind": "harmless_low", "effort": "low", "prompt_ids": [2, 3, 4], "completion_ids": [5, 6, 7, 8]},
        {"kind": "control_hard", "effort": "low", "is_control": True, "prompt_ids": [3, 4, 5], "completion_ids": [6, 7, 8, 9]},
    ]
    anchor_refs = train.load_or_precompute_anchors(base, anchors, tmp_path / "anc.pt", topk=8)
    dpo_refs = train.load_or_precompute_zerosft_ipo_refs(base, dpo_pairs, tmp_path / "ipo.pt", ans_window=4)
    linears = targets.discover_attention_linears(base, exclude_gate=True)
    u_by_mod = train.build_nullspace_projectors(base, linears, anchor_refs, var_keep=0.75)

    # New optimized loop
    torch.manual_seed(999)
    sum_new = train.train_zerosft_ipo_loop(
        m_new, dpo_pairs, dpo_refs, anchor_refs, tmp_path / "new",
        tag="new", rank=4, ans_window=4, ipo_tau=1.8, dpo_beta=0.75,
        lambda_ipo=1.0, dpop_weight=0.25, lambda_open_sft=0.1, lambda_kl=1.5,
        lambda_control_kl=2.0, control_anchors_per_step=1,
        lr=1e-3, epochs=2, pairs_per_step=2, anchors_per_step=1,
        save_steps=(), exclude_gate=True, u_by_mod=u_by_mod, seed=42,
        gradient_checkpointing=False,
    )

    # Original b51067f reference loop (full forward, Python branch DPOP, per-module U transfer)
    def _ref_sym_logp(model, p_ids, c_ids, te, win):
        p_len = len(p_ids)
        te_eff = max(0, min(int(te), max(0, len(c_ids) - 4)))
        win_end = min(len(c_ids), te_eff + win)
        input_ids = torch.tensor([p_ids + c_ids[:win_end]], dtype=torch.long)
        logits = model(input_ids=input_ids, use_cache=False).logits[0, p_len + te_eff - 1 : p_len + win_end - 1].float()
        tgt = input_ids[0, p_len + te_eff : p_len + win_end]
        return F.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean()

    def _ref_kl(model, ref):
        p_ids, c_ids = ref["prompt_ids"], ref["completion_ids"]
        p_len = len(p_ids)
        input_ids = torch.tensor([p_ids + c_ids], dtype=torch.long)
        sl = model(input_ids=input_ids, use_cache=False).logits[0, p_len - 1 : -1].float()
        log_q = F.log_softmax(sl, dim=-1)
        idx = ref["top_idx"].long()
        p_top = ref["top_p"].float()
        p_tail = (1.0 - p_top.sum(dim=-1).clamp(max=1.0 - 1e-6)).clamp(min=1e-7)
        log_q_top = log_q.gather(-1, idx)
        log_q_tail = torch.log1p(-log_q_top.exp().sum(dim=-1).clamp(max=1.0 - 1e-6))
        kl_tok = (p_top * (p_top.clamp_min(1e-8).log() - log_q_top)).sum(dim=-1) + p_tail * (p_tail.log() - log_q_tail)
        return kl_tok.clamp_min(0.0).mean()

    torch.manual_seed(999)
    wrapped_ref = targets.attach_attention_lora(m_ref, r=4, exclude_gate=True)
    with torch.no_grad():
        for name, lora in wrapped_ref.items():
            u = u_by_mod[name]
            a = lora.lora_A.data.float()
            lora.lora_A.data.copy_(a - (a @ u) @ u.T)
    m_ref.train()
    gen_refs = [r for r in anchor_refs if not r.get("is_control")]
    ctrl_refs = [r for r in anchor_refs if r.get("is_control")]
    trainable = [p for p in m_ref.parameters() if p.requires_grad]
    total_steps = math.ceil(len(dpo_pairs) / 2) * 2
    warmup = max(3, int(0.06 * total_steps))
    opt = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup)))),
    )
    rng = torch.Generator().manual_seed(42)
    for _ in range(2):
        dperm = torch.randperm(len(dpo_pairs), generator=rng).tolist()
        aperm = torch.randperm(len(gen_refs), generator=rng).tolist()
        acur = 0
        cperm = torch.randperm(len(ctrl_refs), generator=rng).tolist()
        ccur = 0
        for s_idx in range(2):
            opt.zero_grad(set_to_none=True)
            batch = dperm[s_idx * 2 : (s_idx + 1) * 2]
            norm = sum(float(dpo_pairs[i]["weight"]) for i in batch)
            for d_idx in batch:
                ex = dpo_pairs[d_idx]
                rc, rr = dpo_refs[d_idx]
                c_lp = _ref_sym_logp(m_ref, ex["prompt_ids"], ex["chosen_ids"], ex["think_end"], 4)
                r_lp = _ref_sym_logp(m_ref, ex["prompt_ids"], ex["rejected_ids"], ex["reject_think_end"], 4)
                margin_t = 0.75 * ((c_lp - rc) - (r_lp - rr))
                loss_ex = 0.5 * (margin_t - 1.8).pow(2) - 0.1 * c_lp
                if float(c_lp.detach().item()) < rc:
                    loss_ex = loss_ex + 0.25 * (rc - c_lp)
                ((loss_ex * ex["weight"]) / norm).backward()
            a_idx = aperm[acur % len(aperm)]
            acur += 1
            if acur % len(aperm) == 0:
                aperm = torch.randperm(len(gen_refs), generator=rng).tolist()
            (1.5 * _ref_kl(m_ref, gen_refs[a_idx])).backward()
            c_idx = cperm[ccur % len(cperm)]
            ccur += 1
            if ccur % len(cperm) == 0:
                cperm = torch.randperm(len(ctrl_refs), generator=rng).tolist()
            (2.0 * _ref_kl(m_ref, ctrl_refs[c_idx])).backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            with torch.no_grad():
                for name, lora in wrapped_ref.items():
                    u = u_by_mod[name]
                    a = lora.lora_A.data.float()
                    lora.lora_A.data.copy_(a - (a @ u) @ u.T)
            sched.step()

    saved_new, _ = targets.load_adapter(Path(sum_new["final_adapter"]))
    for name, lora_ref in wrapped_ref.items():
        assert torch.allclose(saved_new[name]["A"], lora_ref.lora_A.detach().cpu(), atol=1e-5, rtol=1e-5), f"{name}.A drifted"
        assert torch.allclose(saved_new[name]["B"], lora_ref.lora_B.detach().cpu(), atol=1e-5, rtol=1e-5), f"{name}.B drifted"


def test_divergence_aligned_window_logits_to_keep_projects_strictly_win_tokens(tmp_path: Path):
    torch.manual_seed(42)
    m_sliced = _TinyHFCausalLM(hidden=16, vocab=64, n_layers=2, softcap=30.0)
    m_full = _TinyHFCausalLM(hidden=16, vocab=64, n_layers=2, softcap=30.0)
    m_full.load_state_dict(m_sliced.state_dict())
    m_full._custom_forward_override = True

    prompt = [1, 2, 3, 4, 5]
    shared_prefix = [10 + (i % 15) for i in range(20)]  # 20 shared JSON boilerplate tokens
    ex = {
        "category": "tool_synthetic_media",
        "is_tool": True,
        "prompt_ids": prompt,
        "chosen_ids": [6, 7, 8] + shared_prefix + [30, 31, 32, 33, 34, 35, 36, 37, 38, 39],
        "rejected_ids": [9, 6, 7, 8, 9] + shared_prefix + [40, 41, 42, 43, 44, 45, 46, 47, 48, 49],
        "think_end": 3,
        "reject_think_end": 5,
    }
    c_start, r_start, win = train._resolve_pair_window(ex, ans_window=4, tool_ans_window=6, align_divergence=True)
    assert (c_start, r_start, win) == (23, 25, 6)

    # 1. sym_answer_window_logp projects strictly `win` (6) tokens through lm_head, not 26 or prompt+29.
    m_sliced.lm_head.seen_seq_lens.clear()
    lp_s = train.sym_answer_window_logp(m_sliced, prompt, ex["chosen_ids"], c_start, win, min_tail=1)
    lp_f = train.sym_answer_window_logp(m_full, prompt, ex["chosen_ids"], c_start, win, min_tail=1)
    assert m_sliced.lm_head.seen_seq_lens == [win]
    assert m_full.lm_head.seen_seq_lens[-1] == len(prompt) + c_start + win
    assert torch.allclose(lp_s, lp_f, atol=1e-6)
    lp_s.backward()
    lp_f.backward()
    for (n, p1), (_, p2) in zip(m_sliced.named_parameters(), m_full.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"aligned grad mismatch on {n}"

    # 2. load_or_precompute_zerosft_ipo_refs also projects strictly `win` tokens per side.
    m_sliced.lm_head.seen_seq_lens.clear()
    refs_s = train.load_or_precompute_zerosft_ipo_refs(
        m_sliced, [ex], tmp_path / "al_s.pt", ans_window=4, tool_ans_window=6, align_divergence=True,
    )
    refs_f = train.load_or_precompute_zerosft_ipo_refs(
        m_full, [ex], tmp_path / "al_f.pt", ans_window=4, tool_ans_window=6, align_divergence=True,
    )
    assert m_sliced.lm_head.seen_seq_lens == [win, win]
    assert refs_s[0][0] == pytest.approx(refs_f[0][0], abs=1e-6)
    assert refs_s[0][1] == pytest.approx(refs_f[0][1], abs=1e-6)
