# SPDX-License-Identifier: MIT
"""Unit tests for frozen-NVFP4 / frozen-MXFP8 Inkling 2 attention-LoRA training."""

import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import quant_helpers as formats
from spellbreaker.distill import harvest, inkling2_quant, quant_experts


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
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    E, H, I, T, K = 8, 64, 32, 12, 2
    with torch.enable_grad():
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
                    assert sum(p.numel() for p in mod.parameters()) == 0  # strictly frozen buffers

                    x_base = torch.randn(T, H, dtype=torch.bfloat16, device=dev)
                    idx = torch.randint(0, E, (T, K), device=dev)
                    rw_base = torch.softmax(torch.randn(T, K, device=dev), dim=-1)
                    target = torch.randn(T, H, dtype=torch.bfloat16, device=dev)

                    x_ref, rw_ref = x_base.clone().requires_grad_(True), rw_base.clone().requires_grad_(True)
                    y_ref = _reference_experts_forward(x_ref, idx, rw_ref, w13_ref, w2_ref, act_fn)
                    (y_ref * target).sum().backward()

                    for use_ckpt in (False, True):
                        x1, rw1 = x_base.clone().requires_grad_(True), rw_base.clone().requires_grad_(True)
                        if use_ckpt:
                            y1 = checkpoint(lambda a, b: mod(a, idx, b), x1, rw1, use_reentrant=False)
                        else:
                            y1 = mod(x1, idx, rw1)
                        (y1 * target).sum().backward()

                        tag = f"{dev}/{type(act_fn).__name__}/{mode}/ckpt={use_ckpt}"
                        assert torch.allclose(y1, y_ref, atol=1e-2, rtol=1e-2), f"{tag} forward mismatch"
                        assert torch.allclose(x1.grad, x_ref.grad, atol=1e-2, rtol=1e-2), f"{tag} grad_x mismatch"
                        assert torch.allclose(rw1.grad, rw_ref.grad, atol=1e-2, rtol=1e-2), f"{tag} grad_rw mismatch"


def test_remap_inkling2_text_keys():
    assert inkling2_quant.remap_inkling2_text_key("model.visual.backbone.layers.0.ln_1.weight") is None
    assert inkling2_quant.remap_inkling2_text_key("model.llm.unembed.weight") == "lm_head.weight"
    assert inkling2_quant.remap_inkling2_text_key("model.llm.embed.weight") == "model.embed_tokens.weight"
    assert inkling2_quant.remap_inkling2_text_key("model.llm.attn_res.attn_queries.0") == "model.layers.1.attention_input.query"
    assert inkling2_quant.remap_inkling2_text_key("model.llm.attn_res.mlp_queries.0") == "model.layers.0.mlp_input.query"
    assert inkling2_quant.remap_inkling2_text_key("model.llm.attn_res.output_query") == "model.final_input.query"
    assert inkling2_quant.remap_inkling2_text_key("model.llm.layers.5.attn.wq_du.weight") == "model.layers.5.self_attn.q_proj.linear.weight"
    assert inkling2_quant.remap_inkling2_text_key("model.llm.layers.5.attn.gate_attn.weight") == "model.layers.5.self_attn.o_proj.gate_proj.weight"
    assert inkling2_quant.remap_inkling2_text_key("model.llm.layers.5.attn_sconv.weight") == "model.layers.5.post_attention_convolution.conv1d.weight"


def test_harvest_inkling2_small_eos_sequence():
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


def test_frozen_block_fp8_and_mxfp4_linear_exact_fwd_and_bwd_parity(tmp_path):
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
