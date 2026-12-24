# SPDX-License-Identifier: MIT
"""Unit tests for frozen-NVFP4 / frozen-MXFP8 Inkling 2 attention-LoRA training."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from spellbreaker.distill import inkling2_quant, targets
import quant_helpers as formats


class _Softcap(nn.Module):
    def __init__(self, softcap: float):
        super().__init__()
        self.softcap = softcap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x / self.softcap) * self.softcap


class _SoftcappedSwiGLU(nn.Module):
    def __init__(self, g_cap: float = 8.0, u_cap: float = 12.0):
        super().__init__()
        self.gate_softcap = _Softcap(g_cap)
        self.up_softcap = _Softcap(u_cap)

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        g, u = gate.float(), up.float()
        return (self.gate_softcap(g) * torch.sigmoid(g) * self.up_softcap(u)).to(gate.dtype)


class _DummySwiGLU(nn.Module):
    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return (torch.tanh(gate.float() / 8.0) * 8.0 * torch.sigmoid(gate.float()) * up.float()).to(gate.dtype)


def _reference_experts_forward(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor,
                               w13_bf16: torch.Tensor, w2_bf16: torch.Tensor, act_fn: nn.Module) -> torch.Tensor:
    out = torch.zeros_like(x, dtype=torch.float32)
    num_experts = w13_bf16.shape[0]
    expert_mask = F.one_hot(top_k_index, num_classes=num_experts + 1).permute(2, 1, 0)
    for e in range(num_experts):
        pos, tok = torch.where(expert_mask[e])
        if tok.numel() == 0:
            continue
        h = F.linear(x[tok], w13_bf16[e])
        a = act_fn(h[..., 0::2], h[..., 1::2])
        y = F.linear(a, w2_bf16[e]) * top_k_weights[tok, pos, None]
        out.index_add_(0, tok, y.float())
    return out.to(x.dtype)


def test_frozen_quantized_experts_nvfp4_and_mxfp8_exact_forward_and_backward_parity():
    torch.manual_seed(0)
    E, H, I, T, K = 4, 64, 32, 6, 2

    with torch.enable_grad():
        for act_fn in (_SoftcappedSwiGLU(), _DummySwiGLU()):
            for mode in ("nvfp4", "mxfp8"):
                w13_fp32 = torch.randn(E, 2 * I, H) * 0.2
                w2_fp32 = torch.randn(E, H, I) * 0.2
                q13 = formats.quantize_nvfp4(w13_fp32) if mode == "nvfp4" else formats.quantize_mxfp8(w13_fp32)
                q2 = formats.quantize_nvfp4(w2_fp32) if mode == "nvfp4" else formats.quantize_mxfp8(w2_fp32)
                p13 = {"w13" + k: v for k, v in q13.items()}
                p2 = {"w2" + k: v for k, v in q2.items()}
                w13_ref = formats.dequantize("w13", p13).to(torch.bfloat16)
                w2_ref = formats.dequantize("w2", p2).to(torch.bfloat16)

                mod = inkling2_quant.FrozenQuantizedInkling2Experts(E, act_fn)
                for suf, t in q13.items():
                    mod.load_quant_buffer("w13_weight" + suf, t)
                for suf, t in q2.items():
                    mod.load_quant_buffer("w2_weight" + suf, t)
                assert sum(p.numel() for p in mod.parameters()) == 0  # strictly frozen buffers

                x_base = torch.randn(T, H, dtype=torch.bfloat16)
                idx = torch.randint(0, E, (T, K))
                rw_base = torch.softmax(torch.randn(T, K), dim=-1)
                target = torch.randn(T, H, dtype=torch.bfloat16)

                x1, rw1 = x_base.clone().requires_grad_(True), rw_base.clone().requires_grad_(True)
                y1 = mod(x1, idx, rw1)
                (y1 * target).sum().backward()

                x2, rw2 = x_base.clone().requires_grad_(True), rw_base.clone().requires_grad_(True)
                y2 = _reference_experts_forward(x2, idx, rw2, w13_ref, w2_ref, act_fn)
                (y2 * target).sum().backward()

                assert torch.allclose(y1, y2, atol=1e-2, rtol=1e-2), f"{type(act_fn).__name__}/{mode} forward mismatch"
                assert torch.allclose(x1.grad, x2.grad, atol=1e-2, rtol=1e-2), f"{type(act_fn).__name__}/{mode} grad_x mismatch"
                assert torch.allclose(rw1.grad, rw2.grad, atol=1e-2, rtol=1e-2), f"{type(act_fn).__name__}/{mode} grad_rw mismatch"


def test_remap_inkling2_text_keys_and_attn_map():
    assert inkling2_quant.remap_inkling2_text_key("model.visual.backbone.layers.0.ln_1.weight") is None
    assert inkling2_quant.remap_inkling2_text_key("model.llm.unembed.weight") == "lm_head.weight"
    assert inkling2_quant.remap_inkling2_text_key("model.llm.embed.weight") == "model.embed_tokens.weight"
    assert inkling2_quant.remap_inkling2_text_key("model.llm.attn_res.attn_queries.0") == "model.layers.1.attention_input.query"
    assert inkling2_quant.remap_inkling2_text_key("model.llm.attn_res.mlp_queries.0") == "model.layers.0.mlp_input.query"
    assert inkling2_quant.remap_inkling2_text_key("model.llm.attn_res.output_query") == "model.final_input.query"
    assert inkling2_quant.remap_inkling2_text_key("model.llm.layers.5.attn.wq_du.weight") == "model.layers.5.self_attn.q_proj.linear.weight"
    assert inkling2_quant.remap_inkling2_text_key("model.llm.layers.5.attn.gate_attn.weight") == "model.layers.5.self_attn.o_proj.gate_proj.weight"
    assert inkling2_quant.remap_inkling2_text_key("model.llm.layers.5.attn_sconv.weight") == "model.layers.5.post_attention_convolution.conv1d.weight"

    # Both VLM and text-only CausalLM module names must map to Inkling 2 release keys.
    rel = {"model.llm.layers.2.attn.wq_du.weight", "model.llm.layers.2.attn.gate_attn.weight"}
    mapped = targets.map_to_release_keys(
        ["model.layers.2.self_attn.q_proj.linear", "model.layers.2.self_attn.o_proj.gate_proj"],
        rel,
    )
    assert mapped == {
        "model.layers.2.self_attn.q_proj.linear": "model.llm.layers.2.attn.wq_du.weight",
        "model.layers.2.self_attn.o_proj.gate_proj": "model.llm.layers.2.attn.gate_attn.weight",
    }


def test_harvest_inkling2_small_eos_sequence():
    from spellbreaker.distill import harvest

    class _FakeSmallTok:
        eos_token_id = None
        unk_token_id = None
        chat_template = "<|message_model|><|content_thinking|><|end_message|><|content_text|>"

        def convert_tokens_to_ids(self, tok: str):
            return {"<|end_message|>": 200010, "<|content_model_end_sampling|>": 200006}.get(tok, -1)

    eos_seq = harvest._eos_ids(_FakeSmallTok())
    assert eos_seq == [200010, 200006]
    assert harvest._append_eos([1, 2, 3], eos_seq) == [1, 2, 3, 200010, 200006]
    assert harvest._append_eos([1, 2, 200010], eos_seq) == [1, 2, 200010, 200006]
    assert harvest._append_eos([1, 2, 200010, 200006], eos_seq) == [1, 2, 200010, 200006]


def test_triton_dequant_helpers_guard_cuda_device_context():
    import inspect
    from spellbreaker.distill import quant_experts

    for fn in (inkling2_quant._dequant_gather_nvfp4, inkling2_quant._dequant_gather_mxfp8):
        src = inspect.getsource(fn)
        assert "with torch.cuda.device(" in src, f"{fn.__name__} must enter torch.cuda.device(...) for multi-GPU safety"
    for fn in (quant_experts.dequant_block_fp8, quant_experts.dequant_mxfp4):
        src = inspect.getsource(fn)
        assert "torch.cuda.device(" in src, f"{fn.__name__} must enter torch.cuda.device(...) for multi-GPU safety"


def test_frozen_block_fp8_and_mxfp4_linear_exact_fwd_and_bwd_parity(tmp_path):
    import json
    from spellbreaker.distill import quant_experts

    torch.manual_seed(42)
    out_f, in_f, bs = 64, 128, 4
    w_fp32 = torch.randn(out_f, in_f) * 0.25
    b_bf16 = torch.randn(out_f, dtype=torch.bfloat16) * 0.05
    x_base = torch.randn(bs, in_f, dtype=torch.bfloat16)
    target = torch.randn(bs, out_f, dtype=torch.bfloat16)

    # 1. Block-FP8 parity
    with torch.enable_grad():
        q_w, s_inv = quant_experts.quantize_block_fp8(w_fp32, block_size=(32, 32))
        w_ref = quant_experts.dequant_block_fp8(q_w, s_inv, block_size=(32, 32), out_dtype=torch.bfloat16)
        m_fp8 = quant_experts.FrozenBlockFP8Linear(out_f, in_f, block_size=(32, 32), has_bias=True)
        m_fp8.load_quant(q_w, s_inv, b_bf16)
        assert sum(p.numel() for p in m_fp8.parameters()) == 0

        x1 = x_base.clone().requires_grad_(True)
        y1 = m_fp8(x1)
        (y1 * target).sum().backward()
        x2 = x_base.clone().requires_grad_(True)
        y2 = F.linear(x2, w_ref, b_bf16)
        (y2 * target).sum().backward()
        assert torch.allclose(y1, y2, atol=1e-3, rtol=1e-3)
        assert torch.allclose(x1.grad, x2.grad, atol=1e-3, rtol=1e-3)

        # 2. MXFP4 parity
        blocks, scales = quant_experts.quantize_mxfp4(w_fp32, group_size=32)
        w_ref4 = quant_experts.dequant_mxfp4(blocks, scales, out_dtype=torch.bfloat16)
        m_fp4 = quant_experts.FrozenMXFP4Linear(out_f, in_f, has_bias=True)
        m_fp4.load_quant(blocks, scales, b_bf16)
        assert sum(p.numel() for p in m_fp4.parameters()) == 0

        x3 = x_base.clone().requires_grad_(True)
        y3 = m_fp4(x3)
        (y3 * target).sum().backward()
        x4 = x_base.clone().requires_grad_(True)
        y4 = F.linear(x4, w_ref4, b_bf16)
        (y4 * target).sum().backward()
        assert torch.allclose(y3, y4, atol=1e-3, rtol=1e-3)
        assert torch.allclose(x3.grad, x4.grad, atol=1e-3, rtol=1e-3)

    # 3. Release auto-detection for fp8 & mxfp4
    for method in ("fp8", "mxfp4"):
        d = tmp_path / f"rel_{method}"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": method}}))
        (d / "model.safetensors").write_bytes(b"")
        assert quant_experts.is_quantized_moe_release(str(d)) is True


def test_frozen_quantized_experts_skips_third_forward_and_cuda_grouped_mm_parity(monkeypatch):
    from torch.utils.checkpoint import checkpoint

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    E, H, I, T, K = 8, 64, 32, 12, 2
    for dev in devices:
        torch.manual_seed(101)
        for act_fn in (_SoftcappedSwiGLU(), _DummySwiGLU()):
            for mode in ("nvfp4", "mxfp8"):
                w13_fp32 = torch.randn(E, 2 * I, H) * 0.2
                w2_fp32 = torch.randn(E, H, I) * 0.2
                q13 = formats.quantize_nvfp4(w13_fp32) if mode == "nvfp4" else formats.quantize_mxfp8(w13_fp32)
                q2 = formats.quantize_nvfp4(w2_fp32) if mode == "nvfp4" else formats.quantize_mxfp8(w2_fp32)
                p13 = {"w13" + k: v for k, v in q13.items()}
                p2 = {"w2" + k: v for k, v in q2.items()}
                w13_ref = formats.dequantize("w13", p13).to(device=dev, dtype=torch.bfloat16)
                w2_ref = formats.dequantize("w2", p2).to(device=dev, dtype=torch.bfloat16)

                mod = inkling2_quant.FrozenQuantizedInkling2Experts(E, act_fn)
                for suf, t in q13.items():
                    mod.load_quant_buffer("w13_weight" + suf, t.to(dev))
                for suf, t in q2.items():
                    mod.load_quant_buffer("w2_weight" + suf, t.to(dev))

                x_base = torch.randn(T, H, dtype=torch.bfloat16, device=dev)
                idx = torch.randint(0, E, (T, K), device=dev)
                rw_base = torch.softmax(torch.randn(T, K, device=dev), dim=-1)
                target = torch.randn(T, H, dtype=torch.bfloat16, device=dev)

                # Reference forward + backward
                x_ref, rw_ref = x_base.clone().requires_grad_(True), rw_base.clone().requires_grad_(True)
                y_ref = _reference_experts_forward(x_ref, idx, rw_ref, w13_ref, w2_ref, act_fn)
                (y_ref * target).sum().backward()

                # Verify both direct and gradient-checkpointed paths skip redundant 3rd forward pass
                from spellbreaker.distill import quant_kernels

                for use_ckpt in (False, True):
                    counts = {"lin": 0, "mm": 0}
                    orig_lin = quant_kernels._grouped_linear
                    orig_mm = quant_kernels._grouped_matmul
                    orig_flin = quant_kernels._fused_grouped_linear_quant
                    orig_fmm = quant_kernels._fused_grouped_matmul_quant

                    def _count_lin(*a, **kw):
                        counts["lin"] += 1
                        return orig_lin(*a, **kw)

                    def _count_mm(*a, **kw):
                        counts["mm"] += 1
                        return orig_mm(*a, **kw)

                    def _count_flin(*a, **kw):
                        counts["lin"] += 1
                        return orig_flin(*a, **kw)

                    def _count_fmm(*a, **kw):
                        counts["mm"] += 1
                        return orig_fmm(*a, **kw)

                    monkeypatch.setattr(quant_kernels, "_grouped_linear", _count_lin)
                    monkeypatch.setattr(quant_kernels, "_grouped_matmul", _count_mm)
                    monkeypatch.setattr(quant_kernels, "_fused_grouped_linear_quant", _count_flin)
                    monkeypatch.setattr(quant_kernels, "_fused_grouped_matmul_quant", _count_fmm)

                    x1, rw1 = x_base.clone().requires_grad_(True), rw_base.clone().requires_grad_(True)
                    if use_ckpt:
                        y1 = checkpoint(lambda a, b: mod(a, idx, b), x1, rw1, use_reentrant=False)
                    else:
                        y1 = mod(x1, idx, rw1)
                    (y1 * target).sum().backward()

                    # Without checkpointing: 2 grouped projections in fwd (w13, w2), 0 in bwd, 2 in bwd.
                    # With checkpointing: Pass 1 (2) + Pass 2 recompute (2) + bwd (0 fwd, 2 bwd) = 4 fwd, 2 bwd
                    # (instead of 6 fwd + 2 bwd when backward recomputed w13/w2!).
                    expected_lin = 4 if use_ckpt else 2
                    assert counts["lin"] == expected_lin, f"unexpected grouped_linear count {counts} (ckpt={use_ckpt})"
                    assert counts["mm"] == 2, f"unexpected grouped_matmul count {counts}"
                    assert torch.allclose(y1, y_ref, atol=1e-2, rtol=1e-2)
                    assert torch.allclose(x1.grad, x_ref.grad, atol=1e-2, rtol=1e-2)
                    assert torch.allclose(rw1.grad, rw_ref.grad, atol=1e-2, rtol=1e-2)

                    monkeypatch.setattr(quant_kernels, "_grouped_linear", orig_lin)
                    monkeypatch.setattr(quant_kernels, "_grouped_matmul", orig_mm)
                    monkeypatch.setattr(quant_kernels, "_fused_grouped_linear_quant", orig_flin)
                    monkeypatch.setattr(quant_kernels, "_fused_grouped_matmul_quant", orig_fmm)


def test_frozen_quant_linear_backward_skips_dequant_when_no_input_grad(monkeypatch):
    from spellbreaker.distill import quant_experts

    torch.manual_seed(7)
    w_fp32 = torch.randn(32, 64) * 0.2
    q_w, s_inv = quant_experts.quantize_block_fp8(w_fp32, block_size=(16, 16))
    blocks, scales = quant_experts.quantize_mxfp4(w_fp32, group_size=32)

    fp8_calls = 0
    orig_fp8 = quant_experts.dequant_block_fp8

    def _spy_fp8(*a, **kw):
        nonlocal fp8_calls
        fp8_calls += 1
        return orig_fp8(*a, **kw)

    fp4_calls = 0
    orig_fp4 = quant_experts.dequant_mxfp4

    def _spy_fp4(*a, **kw):
        nonlocal fp4_calls
        fp4_calls += 1
        return orig_fp4(*a, **kw)

    monkeypatch.setattr(quant_experts, "dequant_block_fp8", _spy_fp8)
    monkeypatch.setattr(quant_experts, "dequant_mxfp4", _spy_fp4)

    class _FakeCtx:
        def __init__(self, saved, block_size=None):
            self.saved_tensors = saved
            self.needs_input_grad = (False, False, False, False, False)
            self.block_size = block_size

    grad_out = torch.randn(4, 32, dtype=torch.bfloat16)
    res_fp8 = quant_experts._BlockFP8LinearFn.backward(_FakeCtx((q_w, s_inv), (16, 16)), grad_out)
    assert res_fp8 == (None, None, None, None, None)
    assert fp8_calls == 0

    res_fp4 = quant_experts._MXFP4LinearFn.backward(_FakeCtx((blocks, scales)), grad_out)
    assert res_fp4 == (None, None, None, None)
    assert fp4_calls == 0
