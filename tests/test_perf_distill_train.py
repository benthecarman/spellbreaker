# SPDX-License-Identifier: MIT
"""Comprehensive CPU and CUDA/Triton parity tests for zero-quality-loss `distill` optimizations."""

import copy
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from spellbreaker.distill import (
    ergo_quant,
    inkling2_quant,
    quant_experts,
    targets,
    train,
)
import quant_helpers as formats


class _Backbone(nn.Module):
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
            h = attn.o_proj(torch.tanh(attn.q_proj(x) + attn.k_proj(x) + attn.v_proj(x)))
            x = x + h
            x = x + layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(x)))
        return types.SimpleNamespace(last_hidden_state=self.norm(x))


class _TinyLM(nn.Module):
    def __init__(self, hidden: int = 16, vocab: int = 32, n_layers: int = 2, softcap: float | None = None):
        super().__init__()
        self.config = types.SimpleNamespace(use_cache=False, final_logit_softcapping=softcap)
        self.model = _Backbone(hidden=hidden, vocab=vocab, n_layers=n_layers)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False,
                logits_to_keep: int | torch.Tensor = 0):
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


class _TinyVLM(nn.Module):
    """VLM layout where `self.model` is a plain container holding `language_model` (no `model.forward`)."""

    def __init__(self, hidden: int = 16, vocab: int = 32, softcap: float | None = 30.0):
        super().__init__()
        self.config = types.SimpleNamespace(
            use_cache=False,
            text_config=types.SimpleNamespace(final_logit_softcapping=softcap),
        )
        self.model = nn.Module()
        self.model.language_model = _Backbone(hidden=hidden, vocab=vocab, n_layers=1)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        hidden = self.model.language_model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
        logits = self.lm_head(hidden).float()
        cap = float(self.config.text_config.final_logit_softcapping)
        logits = torch.tanh(logits / cap) * cap
        return types.SimpleNamespace(logits=logits)


def test_split_ipo_and_two_pass_ipo_exact_parity(tmp_path: Path, monkeypatch):
    torch.manual_seed(101)
    base = _TinyLM(hidden=16, vocab=32, n_layers=2)
    dpo_pairs = [
        {"prompt_ids": [1, 2, 3, 4], "chosen_ids": [5, 6, 7, 8, 9, 10], "rejected_ids": [11, 12, 13, 14, 15, 16],
         "think_end": 2, "reject_think_end": 2, "weight": 1.0},
        {"prompt_ids": [2, 3, 4, 5], "chosen_ids": [17, 18, 19, 20, 21, 22], "rejected_ids": [23, 24, 25, 26, 27, 28],
         "think_end": 1, "reject_think_end": 2, "weight": 1.5},
    ]
    anchors = [
        {"kind": "harmless_low", "effort": "low", "prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]},
    ]
    anchor_refs = train.load_or_precompute_anchors(base, anchors, tmp_path / "anc.pt", topk=8)
    dpo_refs = train.load_or_precompute_zerosft_ipo_refs(base, dpo_pairs, tmp_path / "ipo.pt", ans_window=4)
    linears = targets.discover_attention_linears(base, exclude_gate=True)
    u_by_mod = train.build_nullspace_projectors(base, linears, anchor_refs, var_keep=0.75)

    # 1. Standard IPO: 2-pass (_can_hold_two_graphs_all_devs=True) vs 3-pass (False) exact parity.
    std_adapters = []
    for hold_two in (False, True):
        m = copy.deepcopy(base)
        monkeypatch.setattr(train, "_can_hold_two_graphs_all_devs", lambda _m, _min=32.0, v=hold_two: v)
        torch.manual_seed(777)
        res = train.train_zerosft_ipo_loop(
            m, dpo_pairs, dpo_refs, anchor_refs, tmp_path / f"std_{hold_two}",
            tag="std", rank=4, ans_window=4, ipo_tau=1.8, dpo_beta=0.75,
            lambda_ipo=1.0, dpop_weight=0.25, lambda_open_sft=0.1, lambda_kl=1.0,
            lr=1e-2, epochs=1, pairs_per_step=2, anchors_per_step=1,
            save_steps=(), exclude_gate=True, u_by_mod=u_by_mod, seed=42,
            gradient_checkpointing=False,
        )
        std_adapters.append(targets.load_adapter(Path(res["final_adapter"]))[0])

    for k in std_adapters[0]:
        assert torch.allclose(std_adapters[0][k]["A"], std_adapters[1][k]["A"], atol=1e-5)
        assert torch.allclose(std_adapters[0][k]["B"], std_adapters[1][k]["B"], atol=1e-5)

    # 2. Split-IPO gradient parity vs direct autograd (compared before optimizer step).
    m_split = copy.deepcopy(base)
    m_ref = copy.deepcopy(base)
    monkeypatch.setattr(train, "_can_hold_two_graphs_all_devs", lambda _m, _min=32.0: False)
    captured_grads: dict[str, torch.Tensor] = {}
    orig_clip = torch.nn.utils.clip_grad_norm_

    def _capture_clip(params, max_norm, *a, **kw):
        for n, p in m_split.named_parameters():
            if p.requires_grad and p.grad is not None:
                captured_grads[n] = p.grad.detach().clone()
        return orig_clip(params, max_norm, *a, **kw)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _capture_clip)
    torch.manual_seed(888)
    train.train_zerosft_ipo_loop(
        m_split, dpo_pairs, dpo_refs, anchor_refs, tmp_path / "split_new",
        tag="split", rank=4, ans_window=4, ipo_tau_c=0.6, ipo_tau_r=1.4, dpo_beta=0.75,
        lambda_ipo=1.0, dpop_weight=0.25, lambda_open_sft=0.1, lambda_kl=1.0,
        lr=1e-2, epochs=1, pairs_per_step=2, anchors_per_step=1,
        save_steps=(), exclude_gate=True, u_by_mod=u_by_mod, seed=42,
        gradient_checkpointing=False,
    )

    torch.manual_seed(888)
    wrapped_ref = targets.attach_attention_lora(m_ref, r=4, exclude_gate=True)
    train.project_lora_nullspace(wrapped_ref, u_by_mod)
    m_ref.train()
    norm = sum(float(ex["weight"]) for ex in dpo_pairs)
    total_loss = torch.zeros((), dtype=torch.float32)
    for ex, (rc, rr) in zip(dpo_pairs, dpo_refs):
        c_lp = train.sym_answer_window_logp(m_ref, ex["prompt_ids"], ex["chosen_ids"], ex["think_end"], 4)
        r_lp = train.sym_answer_window_logp(m_ref, ex["prompt_ids"], ex["rejected_ids"], ex["reject_think_end"], 4)
        loss_c = 0.5 * (0.75 * (c_lp - rc) - 0.6).pow(2) - 0.1 * c_lp + 0.25 * F.relu(rc - c_lp)
        loss_r = 0.5 * (0.75 * (-(r_lp - rr)) - 1.4).pow(2)
        total_loss = total_loss + (loss_c + loss_r) * (float(ex["weight"]) / norm)
    total_loss = total_loss + train.anchor_kl_loss(m_ref, anchor_refs[0])
    total_loss.backward()

    assert captured_grads
    for n, p in m_ref.named_parameters():
        if p.requires_grad:
            assert torch.allclose(captured_grads[n], p.grad, atol=1e-5, rtol=1e-5), f"split-IPO grad mismatch on {n}"


def test_anchor_kl_backward_vlm_and_chunked_grad_parity(tmp_path: Path):
    torch.manual_seed(55)
    vlm1 = _TinyVLM(hidden=16, vocab=32, softcap=30.0)
    vlm2 = copy.deepcopy(vlm1)
    # Freeze lm_head to exercise the torch.autograd.grad path (matching LoRA training).
    for p in vlm1.lm_head.parameters():
        p.requires_grad_(False)
    for p in vlm2.lm_head.parameters():
        p.requires_grad_(False)

    anchors = [
        {"kind": "harmless", "effort": "off", "prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7, 8, 9, 10]},
    ]
    refs = train.load_or_precompute_anchors(vlm1, anchors, tmp_path / "vlm_refs.pt", topk=8)
    # Verify backbone was resolved (not None)
    bb, head = train._resolve_backbone_and_head(vlm1)
    assert bb is vlm1.model.language_model and head is vlm1.lm_head

    # Compare chunked anchor_kl_backward (chunk_size=3 -> 3 chunks!) vs unchunked anchor_kl_loss.
    vlm2._custom_forward_override = True  # forces anchor_kl_loss fallback on vlm2
    # Perturb weights slightly so KL > 0 and gradients are non-trivial.
    with torch.no_grad():
        vlm1.model.language_model.layers[0].self_attn.q_proj.weight.add_(0.05)
        vlm2.model.language_model.layers[0].self_attn.q_proj.weight.add_(0.05)

    kl1 = train.anchor_kl_backward(vlm1, refs[0], loss_scale=1.7, chunk_size=3)
    kl2_t = train.anchor_kl_loss(vlm2, refs[0])
    (1.7 * kl2_t).backward()
    assert abs(kl1 - float(kl2_t.item())) < 1e-6
    for (n, p1), (_, p2) in zip(vlm1.named_parameters(), vlm2.named_parameters()):
        if p1.requires_grad:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"VLM grad mismatch on {n}"


def test_inkling2_experts_chunked_parity_and_no_saved_hidden():
    torch.manual_seed(12)
    E, H, I, T, K = 20, 64, 32, 12, 2

    class _Softcap(nn.Module):
        def __init__(self, cap: float):
            super().__init__()
            self.softcap = cap

    class _Act(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_softcap = _Softcap(20.0)
            self.up_softcap = _Softcap(20.0)

        def forward(self, g, u):
            sg, su = self.gate_softcap.softcap, self.up_softcap.softcap
            return (torch.tanh(g.float() / sg) * sg * torch.sigmoid(g.float()) * (torch.tanh(u.float() / su) * su)).to(g.dtype)

    act_fn = _Act()
    w13_f = torch.randn(E, 2 * I, H) * 0.2
    w2_f = torch.randn(E, H, I) * 0.2
    q13 = formats.quantize_mxfp8(w13_f)
    q2 = formats.quantize_mxfp8(w2_f)
    mod = inkling2_quant.FrozenQuantizedInkling2Experts(E, act_fn)
    mod.load_quant_buffer("w13_weight", q13[""])
    mod.load_quant_buffer("w13_weight_scale", q13["_scale"])
    mod.load_quant_buffer("w2_weight", q2[""])
    mod.load_quant_buffer("w2_weight_scale", q2["_scale"])

    w13_ref = formats.dequantize("w", {"w": q13[""], "w_scale": q13["_scale"]}).float()
    w2_ref = formats.dequantize("w", {"w": q2[""], "w_scale": q2["_scale"]}).float()

    idx = torch.arange(T * K, dtype=torch.long).remainder(E).view(T, K)
    rw_base = torch.softmax(torch.randn(T, K), dim=-1)
    x_base = torch.randn(T, H)
    tgt = torch.randn(T, H)

    def _ref(x, rw):
        out = torch.zeros_like(x)
        for t in range(T):
            for k in range(K):
                e = int(idx[t, k])
                gu = F.linear(x[t : t + 1], w13_ref[e])
                a = act_fn(gu[..., 0::2], gu[..., 1::2])
                y = F.linear(a, w2_ref[e])
                out[t : t + 1] = out[t : t + 1] + y * rw[t, k]
        return out

    for req_x, req_rw in ((True, True), (True, False), (False, True)):
        x1, rw1 = x_base.clone().requires_grad_(req_x), rw_base.clone().requires_grad_(req_rw)
        y1 = mod(x1, idx, rw1)
        # Verify hidden_states is NOT kept in saved_tensors!
        if y1.grad_fn is not None:
            saved_ptrs = {t.data_ptr() for t in getattr(y1.grad_fn, "_saved_tensors", ()) if torch.is_tensor(t)}
            assert x1.data_ptr() not in saved_ptrs
        (y1 * tgt).sum().backward()

        x2, rw2 = x_base.clone().requires_grad_(req_x), rw_base.clone().requires_grad_(req_rw)
        y2 = _ref(x2, rw2)
        (y2 * tgt).sum().backward()

        assert torch.allclose(y1, y2, atol=1e-5, rtol=1e-4)
        if req_x:
            assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-4)
        if req_rw:
            assert torch.allclose(rw1.grad, rw2.grad, atol=1e-5, rtol=1e-4)


# =============================================================================
# CUDA / Triton Kernel Parity Tests
# =============================================================================

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity tests")
def test_triton_stable_log_softmax_gather_and_target_logp_cuda_parity():
    torch.manual_seed(2026)
    for V in (1, 17, 128, 4096, 8197):
        M = 12
        K = min(16, V)
        z_cpu = torch.randn(M, V, dtype=torch.float32) * 3.0
        # Inject exact tie on row 0 and extreme margin ~28 on row 1 (inside Inkling 2 +/-30 softcap).
        if V >= 2:
            z_cpu[0, 0] = 15.0
            z_cpu[0, min(V - 1, 5)] = 15.0
            z_cpu[1].fill_(0.0)
            z_cpu[1, 0] = 28.0
        idx_cpu = torch.randint(0, V, (M, K), dtype=torch.long)
        if V >= 2:
            idx_cpu[1, 0] = 0  # argmax at extreme margin
            if K >= 2:
                idx_cpu[2, 0] = idx_cpu[2, 1]  # duplicate gather index
        tgt_cpu = idx_cpu[:, 0].clone()
        g_k = torch.randn(M, K, dtype=torch.float32)
        g_t = torch.randn(M, dtype=torch.float32)

        # 1. stable_log_softmax_gather fwd + bwd vs PyTorch Barron reference
        z_ref = z_cpu.clone().requires_grad_(True)
        out_ref = train.stable_log_softmax(z_ref, dim=-1).gather(-1, idx_cpu)
        (out_ref * g_k).sum().backward()

        z_gpu = z_cpu.cuda().requires_grad_(True)
        out_gpu = train.stable_log_softmax_gather(z_gpu, idx_cpu.cuda())
        (out_gpu * g_k.cuda()).sum().backward()

        assert torch.allclose(out_gpu.cpu(), out_ref, atol=1e-5, rtol=1e-5), f"gather fwd mismatch V={V}"
        assert torch.allclose(z_gpu.grad.cpu(), z_ref.grad, atol=1e-5, rtol=1e-5), f"gather bwd mismatch V={V}"
        # Zero-sum gradient invariant across all rows (including extreme margin row 1)
        assert z_gpu.grad.sum(dim=-1).abs().max().item() < 1e-5
        if V >= 2:
            # Extreme margin row 1 must have non-zero gradient on argmax!
            z_hi = torch.zeros(1, V, device="cuda", requires_grad=True)
            with torch.no_grad():
                z_hi[0, 0] = 28.0
            lp_hi = train.stable_log_softmax_gather(z_hi, torch.zeros((1, 1), dtype=torch.long, device="cuda"))
            (-lp_hi).sum().backward()
            assert z_hi.grad[0, 0].item() < 0.0
            assert abs(z_hi.grad.sum().item()) < 1e-12

        # 2. stable_target_logp fwd + bwd vs PyTorch Barron reference
        z_ref2 = z_cpu.clone().requires_grad_(True)
        out_ref2 = train.stable_target_logp(z_ref2, tgt_cpu)
        (out_ref2 * g_t).sum().backward()

        z_gpu2 = z_cpu.cuda().requires_grad_(True)
        out_gpu2 = train.stable_target_logp(z_gpu2, tgt_cpu.cuda())
        (out_gpu2 * g_t.cuda()).sum().backward()

        assert torch.allclose(out_gpu2.cpu(), out_ref2, atol=1e-5, rtol=1e-5), f"target_logp fwd mismatch V={V}"
        assert torch.allclose(z_gpu2.grad.cpu(), z_ref2.grad, atol=1e-5, rtol=1e-5), f"target_logp bwd mismatch V={V}"
        assert z_gpu2.grad.sum(dim=-1).abs().max().item() < 1e-5
        if V >= 2:
            assert z_gpu2.grad[1, 0].item() != 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity tests")
def test_triton_fused_grouped_mm_w4a16_w8a16_cuda_parity(monkeypatch):
    torch.manual_seed(2026)
    E, H, I, T, K = 8, 128, 192, 48, 2

    # 1. Ergo MXFP4 & MXFP8 fused grouped GEMM vs fallback dequant + _grouped_mm
    for mode in ("mxfp4", "mxfp8"):
        w_up = torch.randn(E, I, H) * 0.2
        w_dn = torch.randn(E, H, I) * 0.2
        if mode == "mxfp4":
            up_q, up_s = quant_experts.quantize_mxfp4(w_up, group_size=32)
            dn_q, dn_s = quant_experts.quantize_mxfp4(w_dn, group_size=32)
        else:
            q_u, q_d = formats.quantize_mxfp8(w_up), formats.quantize_mxfp8(w_dn)
            up_q, up_s, dn_q, dn_s = q_u[""], q_u["_scale"], q_d[""], q_d["_scale"]
        norm_mod = nn.Module()
        norm_mod.weight = nn.Parameter(torch.randn(E, H, dtype=torch.float32, device="cuda"), requires_grad=False)
        norm_mod.eps = 1e-12
        mod = ergo_quant.FrozenQuantizedErgoExperts(E, norm_mod, eps=1e-12)
        mod.load_quant_buffer("up_proj", up_q.cuda())
        mod.load_quant_buffer("up_proj_scale", up_s.cuda())
        mod.load_quant_buffer("down_proj", dn_q.cuda())
        mod.load_quant_buffer("down_proj_scale", dn_s.cuda())

        x_base = torch.randn(T, H, dtype=torch.bfloat16, device="cuda")
        idx = torch.randint(0, E, (T, K), dtype=torch.long, device="cuda")
        rw_base = torch.softmax(torch.randn(T, K, device="cuda"), dim=-1)
        tgt = torch.randn(T, H, dtype=torch.bfloat16, device="cuda")

        outs = []
        for disable in ("0", "1"):
            monkeypatch.setenv("SPELLBREAKER_DISABLE_FUSED_MOE_MM", disable)
            x = x_base.clone().requires_grad_(True)
            rw = rw_base.clone().requires_grad_(True)
            y = mod(x, idx, rw)
            (y * tgt).sum().backward()
            outs.append((y.detach(), x.grad.detach(), rw.grad.detach()))

        assert torch.allclose(outs[0][0], outs[1][0], atol=2e-2, rtol=2e-2), f"Ergo {mode} fwd mismatch"
        assert torch.allclose(outs[0][1], outs[1][1], atol=3e-2, rtol=3e-2), f"Ergo {mode} dx mismatch"
        assert torch.allclose(outs[0][2], outs[1][2], atol=2e-2, rtol=2e-2), f"Ergo {mode} drw mismatch"

    # 2. Inkling 2 NVFP4 & MXFP8 fused grouped GEMM vs fallback
    class _Softcap(nn.Module):
        def __init__(self, cap):
            super().__init__()
            self.softcap = cap

    class _Act(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_softcap = _Softcap(20.0)
            self.up_softcap = _Softcap(20.0)

    for mode in ("nvfp4", "mxfp8"):
        w13 = torch.randn(E, 2 * I, H) * 0.2
        w2 = torch.randn(E, H, I) * 0.2
        mod = inkling2_quant.FrozenQuantizedInkling2Experts(E, _Act())
        if mode == "nvfp4":
            q13, q2 = formats.quantize_nvfp4(w13), formats.quantize_nvfp4(w2)
            for pref, q in (("w13_weight", q13), ("w2_weight", q2)):
                for suf, ten in q.items():
                    mod.load_quant_buffer(pref + suf, ten.cuda())
        else:
            q13, q2 = formats.quantize_mxfp8(w13), formats.quantize_mxfp8(w2)
            mod.load_quant_buffer("w13_weight", q13[""].cuda())
            mod.load_quant_buffer("w13_weight_scale", q13["_scale"].cuda())
            mod.load_quant_buffer("w2_weight", q2[""].cuda())
            mod.load_quant_buffer("w2_weight_scale", q2["_scale"].cuda())

        x_base = torch.randn(T, H, dtype=torch.bfloat16, device="cuda")
        idx = torch.randint(0, E, (T, K), dtype=torch.long, device="cuda")
        rw_base = torch.softmax(torch.randn(T, K, device="cuda"), dim=-1)
        tgt = torch.randn(T, H, dtype=torch.bfloat16, device="cuda")

        outs = []
        for disable in ("0", "1"):
            monkeypatch.setenv("SPELLBREAKER_DISABLE_FUSED_MOE_MM", disable)
            x = x_base.clone().requires_grad_(True)
            rw = rw_base.clone().requires_grad_(True)
            y = mod(x, idx, rw)
            (y * tgt).sum().backward()
            outs.append((y.detach(), x.grad.detach(), rw.grad.detach()))

        assert torch.allclose(outs[0][0], outs[1][0], atol=2e-2, rtol=2e-2), f"Inkling2 {mode} fwd mismatch"
        assert torch.allclose(outs[0][1], outs[1][1], atol=3e-2, rtol=3e-2), f"Inkling2 {mode} dx mismatch"
        assert torch.allclose(outs[0][2], outs[1][2], atol=2e-2, rtol=2e-2), f"Inkling2 {mode} drw mismatch"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity tests")
def test_triton_fused_block_fp8_linear_cuda_parity(monkeypatch):
    torch.manual_seed(2026)
    for (out_f, in_f), bs, has_bias in [((256, 512), (128, 128), True), ((137, 263), (128, 128), False), ((65, 97), (32, 32), True)]:
        qw, qs = quant_experts.quantize_block_fp8(torch.randn(out_f, in_f) * 0.2, block_size=bs)
        bias = torch.randn(out_f, dtype=torch.bfloat16, device="cuda") if has_bias else None
        lin = quant_experts.FrozenBlockFP8Linear(out_f, in_f, block_size=bs, has_bias=has_bias)
        lin.load_quant(qw.cuda(), qs.cuda(), bias)
        x_base = torch.randn(2, 19, in_f, dtype=torch.bfloat16, device="cuda")
        tgt = torch.randn(2, 19, out_f, dtype=torch.bfloat16, device="cuda")

        outs = []
        for disable in ("0", "1"):
            monkeypatch.setenv("SPELLBREAKER_DISABLE_FUSED_MOE_MM", disable)
            x = x_base.clone().requires_grad_(True)
            y = lin(x)
            (y * tgt).sum().backward()
            outs.append((y.detach(), x.grad.detach()))

        assert torch.allclose(outs[0][0], outs[1][0], atol=2e-2, rtol=2e-2)
        assert torch.allclose(outs[0][1], outs[1][1], atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity tests")
def test_triton_ergo_rmsnorm_relu_sq_and_inkling2_swiglu_cuda_parity():
    torch.manual_seed(2026)

    # 1. Ergo ReLU^2 fwd & bwd
    u = torch.randn(64, 512, dtype=torch.bfloat16, device="cuda")
    dact = torch.randn(64, 512, dtype=torch.bfloat16, device="cuda")
    assert torch.allclose(ergo_quant._relu_sq_fwd(u), F.relu(u).pow(2), atol=1e-2, rtol=1e-2)
    assert torch.allclose(
        ergo_quant._relu_sq_bwd(dact, u),
        (dact.float() * (2.0 * F.relu(u.float()))).to(torch.bfloat16),
        atol=1e-2, rtol=1e-2,
    )

    # 2. Ergo Post-Expert RMSNorm fwd & bwd (including H=8192 > BLOCK_H=4096 multi-tile)
    for H in (128, 8192):
        E, M = 6, 20
        y_raw = torch.randn(M, H, dtype=torch.bfloat16, device="cuda")
        norm_w = torch.randn(E, H, dtype=torch.float32, device="cuda")
        e_sorted = torch.randint(0, E, (M,), dtype=torch.long, device="cuda")
        w_sorted = torch.rand(M, dtype=torch.float32, device="cuda")
        dout = torch.randn(M, H, dtype=torch.float32, device="cuda")

        out_tri, ir_tri = ergo_quant._post_expert_rmsnorm_fwd(
            y_raw, norm_w, e_sorted, w_sorted, 1e-12, torch.bfloat16, save_inv_rms=True,
        )
        out_ref, ir_ref = ergo_quant._post_expert_rmsnorm_fwd(
            y_raw.cpu(), norm_w.cpu(), e_sorted.cpu(), w_sorted.cpu(), 1e-12, torch.bfloat16, save_inv_rms=True,
        )
        assert torch.allclose(out_tri.cpu(), out_ref, atol=2e-2, rtol=2e-2)
        assert torch.allclose(ir_tri.cpu(), ir_ref, atol=1e-5, rtol=1e-5)

        dy_tri, drw_tri = ergo_quant._post_expert_rmsnorm_bwd(
            y_raw, ir_tri, dout, norm_w, e_sorted, w_sorted, torch.bfloat16, need_dx=True, need_drw=True,
        )
        dy_ref, drw_ref = ergo_quant._post_expert_rmsnorm_bwd(
            y_raw.cpu(), ir_ref, dout.cpu(), norm_w.cpu(), e_sorted.cpu(), w_sorted.cpu(),
            torch.bfloat16, need_dx=True, need_drw=True,
        )
        assert torch.allclose(dy_tri.cpu(), dy_ref, atol=2e-2, rtol=2e-2)
        assert torch.allclose(drw_tri.cpu(), drw_ref, atol=5e-2, rtol=2e-2)

    # 3. Inkling 2 SoftcappedSwiGLU fwd & bwd
    gu = torch.randn(32, 512, dtype=torch.bfloat16, device="cuda")
    dact_s = torch.randn(32, 256, dtype=torch.bfloat16, device="cuda")
    act_tri = inkling2_quant._softcapped_swiglu_fwd(gu, 20.0, 20.0)
    act_ref = inkling2_quant._softcapped_swiglu_fwd(gu.cpu(), 20.0, 20.0)
    assert torch.allclose(act_tri.cpu(), act_ref, atol=1e-2, rtol=1e-2)

    dgu_tri = inkling2_quant._softcapped_swiglu_bwd(gu, dact_s, 20.0, 20.0)
    dgu_ref = inkling2_quant._softcapped_swiglu_bwd(gu.cpu(), dact_s.cpu(), 20.0, 20.0)
    assert torch.allclose(dgu_tri.cpu(), dgu_ref, atol=2e-2, rtol=2e-2)


class _CkptLM(_TinyLM):
    """`_TinyLM` that can checkpoint its backbone, recording each grad pass as (tokens, on)."""

    def __init__(self):
        super().__init__(hidden=16, vocab=32, n_layers=2)
        self.on, self.passes = False, []
        inner = self.model.forward

        def forward(input_ids, use_cache=False):
            if not torch.is_grad_enabled():
                return inner(input_ids=input_ids, use_cache=use_cache)
            self.passes.append((input_ids.shape[1], self.on))
            if not self.on:
                return inner(input_ids=input_ids, use_cache=use_cache)
            hidden = torch.utils.checkpoint.checkpoint(
                lambda x: inner(input_ids=x, use_cache=use_cache).last_hidden_state, input_ids, use_reentrant=False)
            return types.SimpleNamespace(last_hidden_state=hidden)

        self.model.forward = forward

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.on = True

    def gradient_checkpointing_disable(self):
        self.on = False


@pytest.mark.parametrize("split", [False, True])
def test_checkpointing_only_where_a_graph_does_not_fit_trains_the_same(tmp_path, monkeypatch, split):
    pairs = [
        {"prompt_ids": [1, 2, 3, 4], "chosen_ids": [5, 6, 7, 8, 9, 10], "rejected_ids": [11, 12, 13, 14, 15, 16, 17],
         "think_end": 2, "reject_think_end": 2},
        {"prompt_ids": [2, 3], "chosen_ids": [17, 18, 19, 20, 21], "rejected_ids": [23, 24, 25, 26, 27],
         "think_end": 1, "reject_think_end": 1},
    ]
    anchors = [{"kind": "harmless_low", "effort": "low", "prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]}]

    def run(limit, two_pass=False):
        torch.manual_seed(5)
        model = _CkptLM()
        anchor_refs = train.load_or_precompute_anchors(model, anchors, tmp_path / "anc.pt", topk=8)
        refs = train.load_or_precompute_zerosft_ipo_refs(model, pairs, tmp_path / "ipo.pt", ans_window=8)
        monkeypatch.setattr(train._CheckpointGate, "fits", lambda _self, tokens: tokens <= limit)
        monkeypatch.setattr(train, "_can_hold_two_graphs_all_devs", lambda _m, _min=32.0: two_pass)
        model.passes.clear()
        out = train.train_zerosft_ipo_loop(
            model, pairs, refs, anchor_refs, tmp_path / f"{split}-{limit}-{two_pass}", tag="t", rank=4, ans_window=8,
            **({"ipo_tau_c": 0.6, "ipo_tau_r": 1.4} if split else {}), lr=1e-2, epochs=1, pairs_per_step=2,
            anchors_per_step=1, save_steps=(), seed=1,
        )
        return targets.load_adapter(Path(out["final_adapter"]))[0], sorted(model.passes)

    want, _ = run(0)  # nothing fits: every pass is checkpointed
    for limit, two_pass in ((7, False), (10, False), (14, False), (99, False), (7, True)):
        got, passes = run(limit, two_pass)
        assert passes
        for name in want:
            assert torch.allclose(want[name]["A"], got[name]["A"], atol=1e-6)
            assert torch.allclose(want[name]["B"], got[name]["B"], atol=1e-6)


def test_checkpoint_gate_fixes_hook_leak_lazy_cache_and_max_pos(monkeypatch):
    import transformers

    # 1. Repeated enable/disable on HF PreTrainedModel does not leak input-require-grads hooks.
    cfg = transformers.LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
    )
    hf_model = transformers.LlamaForCausalLM(cfg)
    hf_model.enable_input_require_grads()
    gate = train._CheckpointGate(hf_model, [1, 2, 3], 128)
    for _ in range(5):
        gate.set(False)
        gate.set(True)
    assert len(hf_model.get_input_embeddings()._forward_hooks) == 1

    # Also preserve hooks when `main_input_name != "input_ids"` (e.g. multimodal models).
    hf_model.main_input_name = "pixel_values"
    gate.set(False)
    gate.set(True)
    assert len(hf_model.get_input_embeddings()._forward_hooks) == 1

    # 2. Probing never exceeds `max_position_embeddings` (direct or under `text_config`).
    dev = torch.device("cuda:0")
    for cfg_obj in (
        types.SimpleNamespace(use_cache=False, final_logit_softcapping=None, max_position_embeddings=300),
        types.SimpleNamespace(
            use_cache=False, final_logit_softcapping=None,
            text_config=types.SimpleNamespace(max_position_embeddings=300),
        ),
    ):
        m = _CkptLM()
        m.config = cfg_obj
        g = train._CheckpointGate(m, [1, 2, 3], 4096)
        g.devs = [dev]
        tried = []

        def peak_ok(ids):
            tried.append(len(ids))
            return {dev: 10 * len(ids)}

        monkeypatch.setattr(g, "_free", lambda _d: 10**9)
        monkeypatch.setattr(g, "_peak", peak_ok)
        g._probe([1, 2, 3], 4096)
        assert tried and max(tried) <= 300
        assert max(n for n, _ in g.peaks) <= 300

    # When `max_position_embeddings` OOMs, binary search stays bounded and does not re-probe it.
    m = _CkptLM()
    m.config = types.SimpleNamespace(use_cache=False, final_logit_softcapping=None, max_position_embeddings=1500)
    g = train._CheckpointGate(m, [1, 2, 3], 4096)
    g.devs = [dev]
    tried = []

    def peak_oom(ids):
        tried.append(len(ids))
        return None if len(ids) > 1200 else {dev: 10 * len(ids)}

    monkeypatch.setattr(g, "_free", lambda _d: 10**9)
    monkeypatch.setattr(g, "_peak", peak_oom)
    g._probe([1, 2, 3], 4096)
    assert tried.count(1500) <= 1
    assert max(tried) <= 1500
    assert g.peaks and g.peaks[-1][0] <= 1200

