# SPDX-License-Identifier: MIT
"""Native frozen-NVFP4 / frozen-MXFP8 Inkling 2 loader for attention-only LoRA training.

Inkling 2 Small (594B) is 367 GB in its native NVFP4 (layers 0-39) + MXFP8 (layers 40-47)
release, but ~1.15 TB if dequantized to BF16. Because `spellbreaker distill` freezes all
384 routed experts per layer and only trains BF16 attention LoRA projections (< 1 GB
optimizer state), we never need BF16 copies of the experts in VRAM or on disk:

  - Every `layer.mlp.experts` module is replaced with `FrozenQuantizedInkling2Experts`,
    storing the release's exact `uint8` (NVFP4) or `float8_e4m3fn` (MXFP8) expert weights
    and block scales as frozen buffers (~18 GB total on Mini; ~367 GB total on Small).
  - Active experts are dequantized one expert at a time inside a custom `autograd.Function`
    (`_FrozenExpertFn`) so peak scratch VRAM is < 100 MB per GPU and exact gradients flow
    through the native quantized forward pass back into the trainable attention LoRAs.
  - Across multiple GPUs (e.g. 2x B300 or 4x B200), layers are placed evenly by index with
    lightweight forward pre-hooks transferring activations across GPU boundaries.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import math
import re
import threading
import time
import weakref
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open

from .quant_experts import E2M1 as E2M1, MXFP8_BLOCK as MXFP8_BLOCK, NVFP4_BLOCK as NVFP4_BLOCK
from .quant_kernels import (
    _HAS_TRITON,
    _can_use_fused_grouped_mm as _can_use_fused_grouped_mm,
    _can_use_grouped_mm as _can_use_grouped_mm,
    _dequant_gather as _dequant_gather,
    _dequant_gather_mxfp8 as _dequant_gather_mxfp8,
    _dequant_gather_nvfp4 as _dequant_gather_nvfp4,
    _e2m1_table as _e2m1_table,
    _fused_grouped_linear_quant as _fused_grouped_linear_quant,
    _fused_grouped_matmul_quant as _fused_grouped_matmul_quant,
    _grouped_linear as _grouped_linear,
    _grouped_matmul as _grouped_matmul,
    dequant_chunk_mxfp8 as dequant_chunk_mxfp8,
    dequant_chunk_nvfp4 as dequant_chunk_nvfp4,
    tl,
    triton,
)


if _HAS_TRITON:

    @triton.jit
    def _softcapped_swiglu_fwd_kernel(
        gu_ptr,
        out_ptr,
        I,
        stride_gur,
        stride_or,
        s_g,
        s_u,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        ib = tl.program_id(1)
        i_offs = ib * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = i_offs < I
        base = gu_ptr + row * stride_gur
        g = tl.load(base + (2 * i_offs), mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base + (2 * i_offs + 1), mask=mask, other=0.0).to(tl.float32)
        gs = tl.extra.cuda.libdevice.tanh(g / s_g) * s_g
        us = tl.extra.cuda.libdevice.tanh(u / s_u) * s_u
        act = gs * tl.sigmoid(g) * us
        tl.store(out_ptr + row * stride_or + i_offs, act.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _softcapped_swiglu_bwd_kernel(
        gu_ptr,
        dact_ptr,
        dgu_ptr,
        I,
        stride_gur,
        stride_dar,
        stride_dgur,
        s_g,
        s_u,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        ib = tl.program_id(1)
        i_offs = ib * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = i_offs < I
        base = gu_ptr + row * stride_gur
        g = tl.load(base + (2 * i_offs), mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base + (2 * i_offs + 1), mask=mask, other=0.0).to(tl.float32)
        dact = tl.load(dact_ptr + row * stride_dar + i_offs, mask=mask, other=0.0).to(tl.float32)

        tg = tl.extra.cuda.libdevice.tanh(g / s_g)
        gs = tg * s_g
        sig = tl.sigmoid(g)
        tu = tl.extra.cuda.libdevice.tanh(u / s_u)
        us = tu * s_u
        dg = dact * us * sig * ((1.0 - tg * tg) + gs * (1.0 - sig))
        du = dact * (gs * sig) * (1.0 - tu * tu)

        dgu = tl.interleave(dg, du).to(dgu_ptr.dtype.element_ty)
        out_offs = ib * (2 * BLOCK_I) + tl.arange(0, 2 * BLOCK_I)
        tl.store(dgu_ptr + row * stride_dgur + out_offs, dgu, mask=out_offs < (2 * I))


def _softcapped_swiglu_fwd(gu: torch.Tensor, s_g: float, s_u: float) -> torch.Tensor:
    if _HAS_TRITON and gu.is_cuda and gu.shape[0] > 0:
        gu_c = gu.contiguous()
        M, I2 = gu_c.shape
        I = I2 // 2
        with torch.cuda.device(gu_c.device):
            out = torch.empty((M, I), dtype=gu_c.dtype, device=gu_c.device)
            BLOCK_I = min(1024, triton.next_power_of_2(max(64, I)))
            grid = (M, (I + BLOCK_I - 1) // BLOCK_I)
            _softcapped_swiglu_fwd_kernel[grid](
                gu_c, out, I, gu_c.stride(0), out.stride(0), float(s_g), float(s_u), BLOCK_I=BLOCK_I,
            )
        return out
    g = gu[..., 0::2].float()
    u = gu[..., 1::2].float()
    return (torch.tanh(g / s_g) * s_g * torch.sigmoid(g) * (torch.tanh(u / s_u) * s_u)).to(gu.dtype)


def _softcapped_swiglu_bwd(gu: torch.Tensor, dact: torch.Tensor, s_g: float, s_u: float) -> torch.Tensor:
    if _HAS_TRITON and gu.is_cuda and dact.is_cuda and gu.shape[0] > 0:
        gu_c = gu.contiguous()
        da_c = dact.contiguous()
        M, I2 = gu_c.shape
        I = I2 // 2
        with torch.cuda.device(gu_c.device):
            dgu = torch.empty((M, I2), dtype=gu_c.dtype, device=gu_c.device)
            BLOCK_I = min(1024, triton.next_power_of_2(max(64, I)))
            grid = (M, (I + BLOCK_I - 1) // BLOCK_I)
            _softcapped_swiglu_bwd_kernel[grid](
                gu_c, da_c, dgu, I, gu_c.stride(0), da_c.stride(0), dgu.stride(0),
                float(s_g), float(s_u), BLOCK_I=BLOCK_I,
            )
        return dgu
    g = gu[..., 0::2].float()
    u = gu[..., 1::2].float()
    tg = torch.tanh(g / s_g)
    gs = tg * s_g
    sig = torch.sigmoid(g)
    tu = torch.tanh(u / s_u)
    us = tu * s_u
    gs_sig = gs * sig
    dact_f = dact.float()
    dg = dact_f * us * sig * ((1.0 - tg * tg) + gs * (1.0 - sig))
    du = dact_f * gs_sig * (1.0 - tu * tu)
    return torch.stack((dg, du), dim=-1).flatten(-2).to(gu.dtype)


EXPERT_DEQUANT_CHUNK = 16
_EXPERT_CHUNK_CACHE: dict[int, tuple[float, int]] = {}
_EXPERT_CHUNK_TTL_S = 10.0


def _expert_dequant_chunk(device: torch.device, *, use_cache: bool = False) -> int:
    """Keep active-expert dequantization chunk at 16 unless free VRAM (including reusable
    caching-allocator headroom) on `device` is >= 40 GiB (capped at 32), while respecting
    explicit overrides of `EXPERT_DEQUANT_CHUNK`."""
    if EXPERT_DEQUANT_CHUNK != 16 or device.type != "cuda" or not torch.cuda.is_available():
        return EXPERT_DEQUANT_CHUNK
    idx = 0 if device.index is None else int(device.index)
    if use_cache:
        hit = _EXPERT_CHUNK_CACHE.get(idx)
        now = time.monotonic()
        if hit is not None and (now - hit[0]) < _EXPERT_CHUNK_TTL_S:
            return hit[1]
    try:
        free_b, _ = torch.cuda.mem_get_info(idx)
        cached_free = 0
        try:
            cached_free = max(0, int(torch.cuda.memory_reserved(idx)) - int(torch.cuda.memory_allocated(idx)))
        except Exception:
            cached_free = 0
        free_gib = (free_b + cached_free) / (1024**3)
    except Exception:
        free_gib = 0.0
    chunk = 32 if free_gib >= 40.0 else 16
    if use_cache:
        _EXPERT_CHUNK_CACHE[idx] = (time.monotonic(), chunk)
    return chunk


class _FrozenExpertsLayerFn(torch.autograd.Function):
    """Exact forward & backward across an entire frozen quantized Inkling 2 MoE layer in ONE
    autograd node:
      - One int16 GPU argsort + GPU-built `all_e_ids`/`all_starts`/`all_ends` (zero H2D copies).
      - Fused Triton on-the-fly dequant + grouped GEMM (no BF16 weight scratch in HBM) with
        clean fallback to upgraded tiled Triton gather-dequant + `torch._grouped_mm`.
      - Fused Triton SoftcappedSwiGLU fwd/bwd + chunk-by-chunk `index_add_` (eliminating
        full-layer `out_sorted`, `dout_sorted`, `dy_sorted`, `dx_sorted`, and `drw_sorted`).
      - Drops unused `hidden_states` from `ctx.save_for_backward` and saves `(gu_sorted, y_sorted)`
        so `backward()` skips the redundant 3rd `w13`/`w2` forward pass."""

    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor,
                w13: torch.Tensor, w13_s: torch.Tensor, w13_f: torch.Tensor | None,
                w2: torch.Tensor, w2_s: torch.Tensor, w2_f: torch.Tensor | None,
                num_experts: int, act_fn: nn.Module):
        need_dx = bool(ctx.needs_input_grad[0])
        need_drw = bool(ctx.needs_input_grad[2])
        dev = hidden_states.device
        in_dtype = hidden_states.dtype
        chunk_sz = _expert_dequant_chunk(dev, use_cache=True)
        has_softcap = hasattr(act_fn, "gate_softcap") and hasattr(act_fn, "up_softcap")
        if has_softcap:
            s_g = float(act_fn.gate_softcap.softcap)
            s_u = float(act_fn.up_softcap.softcap)

        with torch.no_grad():
            T, K = top_k_index.shape
            flat_e = top_k_index.reshape(-1)
            sort_keys = flat_e.to(torch.int16) if num_experts <= 32767 else flat_e
            order = torch.argsort(sort_keys, stable=False)
            tok_sorted = order // K

            counts = torch.bincount(flat_e, minlength=num_experts)[:num_experts]
            nz_mask = counts > 0
            all_e_ids = torch.nonzero(nz_mask, as_tuple=False).squeeze(-1).to(torch.int32)
            active_counts = counts[nz_mask]
            all_ends = torch.cumsum(active_counts, dim=0, dtype=torch.int32)
            all_starts = all_ends - active_counts.to(torch.int32)
            if all_e_ids.numel() > 0:
                meta_cpu = torch.stack([all_e_ids, all_starts, all_ends], dim=1).cpu().tolist()
                active: list[tuple[int, int, int]] = [(int(e), int(s0), int(s1)) for e, s0, s1 in meta_cpu]
                off = active[-1][2]
            else:
                active = []
                off = 0

            x_sorted = hidden_states[tok_sorted[:off]]
            w_sorted = top_k_weights.reshape(-1)[order[:off]].float()
            final_hidden = torch.zeros_like(hidden_states, dtype=torch.float32)
            gu_sorted = (
                torch.empty((off, w13.shape[1]), dtype=in_dtype, device=dev)
                if (need_dx and off > 0) else None
            )
            y_sorted = (
                torch.empty((off, hidden_states.shape[-1]), dtype=in_dtype, device=dev)
                if (need_drw and off > 0) else None
            )

            use_fused_w13 = _can_use_fused_grouped_mm(x_sorted, w13, w13_s, w13_f, all_e_ids)
            use_fused_w2 = _can_use_fused_grouped_mm(x_sorted, w2, w2_s, w2_f, all_e_ids)

            for s in range(0, len(active), chunk_sz):
                chunk = active[s : s + chunk_sz]
                c0, c1 = chunk[0][1], chunk[-1][2]
                e_ids = all_e_ids[s : s + len(chunk)]
                starts_c = all_starts[s : s + len(chunk)] - c0
                offs = all_ends[s : s + len(chunk)] - c0
                max_m = max(s1 - s0 for _, s0, s1 in chunk)

                if use_fused_w13:
                    gu = _fused_grouped_linear_quant(x_sorted[c0:c1], w13, w13_s, w13_f, e_ids, starts_c, offs, max_m)
                else:
                    w13_c = _dequant_gather(w13, w13_s, w13_f, e_ids, in_dtype)
                    gu = _grouped_linear(x_sorted[c0:c1], w13_c, chunk, offs)
                    del w13_c
                if gu_sorted is not None:
                    gu_sorted[c0:c1] = gu
                if has_softcap:
                    act = _softcapped_swiglu_fwd(gu, s_g, s_u)
                else:
                    act = act_fn(gu[..., 0::2], gu[..., 1::2])
                del gu

                if use_fused_w2:
                    y = _fused_grouped_linear_quant(act, w2, w2_s, w2_f, e_ids, starts_c, offs, max_m)
                else:
                    w2_c = _dequant_gather(w2, w2_s, w2_f, e_ids, in_dtype)
                    y = _grouped_linear(act, w2_c, chunk, offs)
                    del w2_c
                del act
                if y_sorted is not None:
                    y_sorted[c0:c1] = y
                out_c = y.float() * w_sorted[c0:c1, None]
                final_hidden.index_add_(0, tok_sorted[c0:c1], out_c)
                del y, out_c

        ctx.active = active
        ctx.off = off
        ctx.act_fn = act_fn
        ctx.has_factor = w13_f is not None
        ctx.has_gu = gu_sorted is not None
        ctx.has_y = y_sorted is not None
        ctx.has_rw = need_dx
        ctx.x_shape, ctx.in_dtype, ctx.dev = tuple(hidden_states.shape), in_dtype, dev
        ctx.rw_shape, ctx.rw_dtype, ctx.rw_dev = tuple(top_k_weights.shape), top_k_weights.dtype, top_k_weights.device
        if need_dx or need_drw:
            saved = [order, tok_sorted, w13, w13_s, w2, w2_s, all_e_ids, all_starts, all_ends]
            if need_dx:
                saved.append(top_k_weights)
            if w13_f is not None:
                saved.extend([w13_f, w2_f])
            if gu_sorted is not None:
                saved.append(gu_sorted)
            if y_sorted is not None:
                saved.append(y_sorted)
            ctx.save_for_backward(*saved)
        return final_hidden.to(in_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dx = bool(ctx.needs_input_grad[0])
        need_drw = bool(ctx.needs_input_grad[2])
        if not (need_dx or need_drw):
            return (None,) * 11

        saved = ctx.saved_tensors
        order, tok_sorted, w13, w13_s, w2, w2_s, all_e_ids, all_starts, all_ends = saved[:9]
        pos = 9
        top_k_weights = saved[pos] if ctx.has_rw else None
        if ctx.has_rw:
            pos += 1
        if ctx.has_factor:
            w13_f, w2_f = saved[pos], saved[pos + 1]
            pos += 2
        else:
            w13_f, w2_f = None, None
        gu_sorted = saved[pos] if ctx.has_gu else None
        if ctx.has_gu:
            pos += 1
        y_sorted = saved[pos] if ctx.has_y else None

        active = ctx.active
        off = ctx.off
        act_fn = ctx.act_fn
        in_dtype = ctx.in_dtype
        dev = ctx.dev
        chunk_sz = _expert_dequant_chunk(dev, use_cache=True)

        has_softcap = hasattr(act_fn, "gate_softcap") and hasattr(act_fn, "up_softcap")
        if has_softcap:
            s_g = float(act_fn.gate_softcap.softcap)
            s_u = float(act_fn.up_softcap.softcap)

        with torch.no_grad():
            grad_out_in = grad_out.to(in_dtype)
            grad_rw_flat = (
                torch.zeros(math.prod(ctx.rw_shape), dtype=torch.float32, device=ctx.rw_dev)
                if need_drw else None
            )
            grad_x_f = torch.zeros(ctx.x_shape, dtype=torch.float32, device=dev) if need_dx else None

            if off > 0:
                w_sorted = top_k_weights.reshape(-1)[order[:off]].float() if top_k_weights is not None else None
                use_fused_w2 = need_dx and _can_use_fused_grouped_mm(grad_out_in, w2, w2_s, w2_f, all_e_ids)
                use_fused_w13 = need_dx and _can_use_fused_grouped_mm(grad_out_in, w13, w13_s, w13_f, all_e_ids)

                for s in range(0, len(active), chunk_sz):
                    chunk = active[s : s + chunk_sz]
                    c0, c1 = chunk[0][1], chunk[-1][2]
                    e_ids = all_e_ids[s : s + len(chunk)]
                    starts_c = all_starts[s : s + len(chunk)] - c0
                    offs = all_ends[s : s + len(chunk)] - c0
                    max_m = max(s1 - s0 for _, s0, s1 in chunk)

                    dout_c = grad_out_in[tok_sorted[c0:c1]].float()
                    if need_drw:
                        assert y_sorted is not None and grad_rw_flat is not None
                        drw_c = (dout_c * y_sorted[c0:c1].float()).sum(dim=-1)
                        grad_rw_flat[order[c0:c1]] = drw_c.to(grad_rw_flat.device)
                        del drw_c

                    if need_dx:
                        assert gu_sorted is not None and w_sorted is not None and grad_x_f is not None
                        dy_c = (dout_c * w_sorted[c0:c1, None]).to(in_dtype)
                        if use_fused_w2:
                            dact = _fused_grouped_matmul_quant(dy_c, w2, w2_s, w2_f, e_ids, starts_c, offs, max_m)
                        else:
                            w2_c = _dequant_gather(w2, w2_s, w2_f, e_ids, in_dtype)
                            dact = _grouped_matmul(dy_c, w2_c, chunk, offs)
                            del w2_c
                        del dy_c

                        gu = gu_sorted[c0:c1]
                        if has_softcap:
                            dgu = _softcapped_swiglu_bwd(gu, dact, s_g, s_u)
                        else:
                            with torch.enable_grad():
                                g_req = gu[..., 0::2].detach().requires_grad_(True)
                                u_req = gu[..., 1::2].detach().requires_grad_(True)
                                act_g = act_fn(g_req, u_req)
                                dg, du = torch.autograd.grad(act_g, (g_req, u_req), dact)
                            dgu = torch.stack((dg, du), dim=-1).flatten(-2).to(in_dtype)
                            del dg, du
                        del dact

                        if use_fused_w13:
                            dx_c = _fused_grouped_matmul_quant(dgu, w13, w13_s, w13_f, e_ids, starts_c, offs, max_m)
                        else:
                            w13_c = _dequant_gather(w13, w13_s, w13_f, e_ids, in_dtype)
                            dx_c = _grouped_matmul(dgu, w13_c, chunk, offs)
                            del w13_c
                        grad_x_f.index_add_(0, tok_sorted[c0:c1], dx_c.float())
                        del dgu, dx_c
                    del dout_c

            grad_rw = (
                grad_rw_flat.view(ctx.rw_shape).to(ctx.rw_dtype)
                if grad_rw_flat is not None else None
            )
            grad_x = grad_x_f.to(in_dtype) if grad_x_f is not None else None

        return (
            grad_x,
            None,
            grad_rw,
            None, None, None, None, None, None, None, None,
        )


class FrozenQuantizedInkling2Experts(nn.Module):
    """Drop-in replacement for `Inkling2Experts` / `Inkling2LoopExperts` holding frozen
    native NVFP4 or MXFP8 tensors directly from the release checkpoint."""

    def __init__(self, num_experts: int, act_fn: nn.Module):
        super().__init__()
        self.num_experts = int(num_experts)
        self.act_fn = act_fn
        # Registered as buffers when loaded from safetensors (zero trainable params).
        self.register_buffer("w13_weight", None, persistent=True)
        self.register_buffer("w13_weight_scale", None, persistent=True)
        self.register_buffer("w13_weight_amax", None, persistent=True)
        self.register_buffer("w13_weight_outer_scale_denominator", None, persistent=True)
        self.register_buffer("w13_weight_factor", None, persistent=False)
        self.register_buffer("w2_weight", None, persistent=True)
        self.register_buffer("w2_weight_scale", None, persistent=True)
        self.register_buffer("w2_weight_amax", None, persistent=True)
        self.register_buffer("w2_weight_outer_scale_denominator", None, persistent=True)
        self.register_buffer("w2_weight_factor", None, persistent=False)

    def load_quant_buffer(self, suffix: str, tensor: torch.Tensor) -> None:
        self.register_buffer(suffix, tensor.contiguous(), persistent=True)
        for prefix in ("w13_weight", "w2_weight"):
            amax = getattr(self, f"{prefix}_amax", None)
            denom = getattr(self, f"{prefix}_outer_scale_denominator", None)
            if amax is not None and denom is not None:
                self.register_buffer(
                    f"{prefix}_factor",
                    (amax.float() / denom.float().squeeze()).contiguous(),
                    persistent=False,
                )

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
        return _FrozenExpertsLayerFn.apply(
            hidden_states, top_k_index, top_k_weights,
            self.w13_weight, self.w13_weight_scale, self.w13_weight_factor,
            self.w2_weight, self.w2_weight_scale, self.w2_weight_factor,
            self.num_experts, self.act_fn,
        )


# Exact key-renaming rules mirroring transformers' `inkling2_loop_text` + `inkling2_text` mapping.
# Supports both newer nested-attention transformers (`q_proj.linear`, `o_proj.gate_proj`) and
# flat-attention transformers (`109a7d19b`: `q_proj`, `gate_proj`).
# Note: `controllers.*` rules MUST run BEFORE `.attn.` -> `.self_attn.`.
_TEXT_RENAMES_COMMON: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"^model\.llm\.unembed\."), "lm_head."),
    (re.compile(r"^model\.llm\."), "model."),
    (re.compile(r"controllers\.attn\."), "q_message_gate."),
    (re.compile(r"controllers\.k\."), "k_message_gate."),
    (re.compile(r"controllers\.v\."), "v_message_gate."),
    (re.compile(r"controllers\.mlp\."), "mlp_message_gate."),
    (re.compile(r"_message_gate\.down_weight"), "_message_gate.down_proj.weight"),
    (re.compile(r"_message_gate\.gain_weight"), "_message_gate.message_gate_proj.weight"),
    (re.compile(r"_message_gate\.forget_weight"), "_message_gate.forget_gate_proj.weight"),
    (re.compile(r"embed\.weight$"), "embed_tokens.weight"),
    (re.compile(r"embed_norm\."), "embed_tokens.embed_norm."),
    (re.compile(r"mlp\.gate\.bias$"), "mlp.gate.e_score_correction_bias"),
    (re.compile(r"\.attn\."), ".self_attn."),
)
_TEXT_RENAMES_NESTED: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"self_attn\.wq_du"), "self_attn.q_proj.linear"),
    (re.compile(r"self_attn\.wk_dv"), "self_attn.k_proj.linear"),
    (re.compile(r"self_attn\.wv_dv"), "self_attn.v_proj.linear"),
    (re.compile(r"self_attn\.k_sconv\."), "self_attn.k_proj.sconv."),
    (re.compile(r"self_attn\.v_sconv\."), "self_attn.v_proj.sconv."),
    (re.compile(r"self_attn\.rel_logits_proj\."), "self_attn.relative_position_bias."),
    (re.compile(r"self_attn\.wr_du"), "self_attn.relative_position_bias.linear"),
    (re.compile(r"self_attn\.q_l2_clip\."), "self_attn.q_proj.norm."),
    (re.compile(r"self_attn\.rel_l2_clip\."), "self_attn.relative_position_bias.norm."),
    (re.compile(r"self_attn\.wo_ud"), "self_attn.o_proj.linear"),
    (re.compile(r"self_attn\.gate_attn"), "self_attn.o_proj.gate_proj"),
    (re.compile(r"self_attn\.attn_sink_proj"), "self_attn.sink_proj"),
)
_TEXT_RENAMES_FLAT: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"self_attn\.wq_du"), "self_attn.q_proj"),
    (re.compile(r"self_attn\.wk_dv"), "self_attn.k_proj"),
    (re.compile(r"self_attn\.wv_dv"), "self_attn.v_proj"),
    (re.compile(r"self_attn\.wr_du"), "self_attn.r_proj"),
    (re.compile(r"self_attn\.wo_ud"), "self_attn.o_proj"),
    (re.compile(r"self_attn\.gate_attn"), "self_attn.gate_proj"),
    (re.compile(r"self_attn\.attn_sink_proj"), "self_attn.sink_proj"),
)
_TEXT_RENAMES_TAIL: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"attn_sconv\."), "post_attention_convolution."),
    (re.compile(r"mlp_sconv\."), "post_mlp_convolution."),
    (re.compile(r"(convolution|sconv)\.weight(?!_)"), r"\1.conv1d.weight"),
    (re.compile(r"(convolution|sconv)\.static_w"), r"\1.static_weight"),
    (re.compile(r"(convolution|sconv)\.weight_proj"), r"\1.weight_proj.weight"),
    (re.compile(r"mlp_norm"), "post_attention_layernorm"),
    (re.compile(r"attn_norm"), "input_layernorm"),
    (re.compile(r"(q|k|v)_input_norm"), r"\1_input_layernorm"),
    (re.compile(r"attn_res\.mlp_queries\.(\d+)"), r"layers.\1.mlp_input.query"),
    (re.compile(r"attn_res\.output_query"), "final_input.query"),
)
_ATTN_QUERY_RE = re.compile(r"attn_res\.attn_queries\.(\d+)")
_EXPERT_RE = re.compile(r"^model\.llm\.layers\.(\d+)\.mlp\.experts\.(w(?:13|2)_weight(?:_scale|_amax|_outer_scale_denominator)?)$")


def remap_inkling2_text_key(src_key: str, *, nested_attn: bool = True) -> str | None:
    """Map a release checkpoint tensor name to its `Inkling2*ForCausalLM` state_dict key.
    Returns `None` for non-text (vision) tensors."""
    if src_key.startswith("model.visual."):
        return None
    k = src_key
    mid = _TEXT_RENAMES_NESTED if nested_attn else _TEXT_RENAMES_FLAT
    for rx, repl in _TEXT_RENAMES_COMMON + mid + _TEXT_RENAMES_TAIL:
        k = rx.sub(repl, k)
    m = _ATTN_QUERY_RE.search(k)
    if m:
        idx = int(m.group(1)) + 1
        k = _ATTN_QUERY_RE.sub(f"layers.{idx}.attention_input.query", k)
    return k


def is_quantized_inkling2_release(model_path: str) -> bool:
    """Whether `model_path` is a local native NVFP4/MXFP8 Inkling 2 release checkpoint."""
    p = Path(model_path)
    cfg_p = p / "config.json"
    if not cfg_p.is_file():
        return False
    cfg = json.loads(cfg_p.read_text())
    mtype = cfg.get("model_type") or ""
    if mtype not in ("inkling2", "inkling2_loop", "inkling2_text", "inkling2_loop_text"):
        return False
    return (p / "hf_quant_config.json").is_file()


def _tensor_version(t: torch.Tensor) -> int | None:
    if t.is_inference():
        return None
    try:
        return int(t._version)
    except RuntimeError:
        return None


def _move_tree(obj, device: torch.device,
               cache: dict[int, tuple[weakref.ref, int, torch.Tensor]] | None = None):
    if torch.is_tensor(obj):
        if obj.device == device:
            return obj
        if cache is not None and not obj.requires_grad:
            ver = _tensor_version(obj)
            if ver is not None:
                oid = id(obj)
                hit = cache.get(oid)
                if hit is not None and hit[0]() is obj and hit[1] == ver:
                    return hit[2]
                moved = obj.to(device, non_blocking=False)
                cache[oid] = (weakref.ref(obj), ver, moved)
                return moved
        return obj.to(device, non_blocking=False)
    if isinstance(obj, tuple):
        return tuple(_move_tree(x, device, cache) for x in obj)
    if isinstance(obj, list):
        return [_move_tree(x, device, cache) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree(v, device, cache) for k, v in obj.items()}
    return obj


def _install_pipeline_hooks(model: nn.Module, layer_devices: list[torch.device],
                            head_device: torch.device) -> None:
    """Move activations across GPU boundaries when layers span multiple GPUs.

    Skips hooks entirely on GPU-0 prefix layers (already on `embed_device`), short-circuits
    tensors already on `target_dev`, and caches moved non-grad broadcast kwargs (such as
    `position_embeddings` and `attention_mask`) per target GPU so they transfer once per
    GPU instead of once per layer."""
    if not layer_devices or len(set(layer_devices) | {head_device}) <= 1:
        return

    embed_dev = layer_devices[0]
    caches: dict[torch.device, dict[int, tuple[weakref.ref, int, torch.Tensor]]] = {}

    def _dev_cache(dev: torch.device) -> dict[int, tuple[weakref.ref, int, torch.Tensor]]:
        c = caches.get(dev)
        if c is None:
            c = {}
            caches[dev] = c
        return c

    def make_pre_hook(target_dev: torch.device, *, is_boundary: bool = False):
        dev_cache = _dev_cache(target_dev)

        def _hook(_mod, args, kwargs):
            if is_boundary and len(dev_cache) > 32:
                for k_id in [k_id for k_id, (ref, _, _) in dev_cache.items() if ref() is None]:
                    dev_cache.pop(k_id, None)
            if is_boundary:
                return _move_tree(args, target_dev, dev_cache), _move_tree(kwargs, target_dev, dev_cache)
            # Non-boundary layer on a secondary GPU: `args` are already on `target_dev` unless
            # a model passes cross-GPU residual history, while `kwargs` (e.g. rotary cos/sin)
            # hit `dev_cache` in O(1) without extra PCIe copies.
            new_args = (
                args if (len(args) == 1 and torch.is_tensor(args[0]) and args[0].device == target_dev)
                else _move_tree(args, target_dev, dev_cache)
            )
            new_kwargs = _move_tree(kwargs, target_dev, dev_cache) if kwargs else kwargs
            return new_args, new_kwargs

        return _hook

    for i, (layer, dev) in enumerate(zip(model.model.layers, layer_devices)):
        prev_dev = embed_dev if i == 0 else layer_devices[i - 1]
        is_boundary = dev != prev_dev
        if not is_boundary and dev == embed_dev:
            continue
        layer.register_forward_pre_hook(make_pre_hook(dev, is_boundary=is_boundary), with_kwargs=True)

    # Inkling 2's `final_input` gathers cross-GPU residual history; always hook it.
    if hasattr(model.model, "final_input") and model.model.final_input is not None:
        model.model.final_input.register_forward_pre_hook(
            make_pre_hook(head_device, is_boundary=True), with_kwargs=True
        )
    if head_device != layer_devices[-1]:
        if hasattr(model.model, "norm") and model.model.norm is not None:
            model.model.norm.register_forward_pre_hook(
                make_pre_hook(head_device, is_boundary=True), with_kwargs=True
            )
        model.lm_head.register_forward_pre_hook(
            make_pre_hook(head_device, is_boundary=True), with_kwargs=True
        )


def _prepare_tensor(root: nn.Module, dotted: str, tensor: torch.Tensor, *,
                    force_fp32: bool = False) -> tuple[nn.Module, str, bool, torch.Tensor]:
    """Resolve target module/leaf and cast `tensor` to its destination dtype outside `model_lock`."""
    parts = dotted.split(".")
    mod = root
    for p in parts[:-1]:
        mod = getattr(mod, p)
    leaf = parts[-1]
    if leaf in mod._parameters:
        old, is_param = mod._parameters[leaf], True
    elif leaf in mod._buffers:
        old, is_param = mod._buffers[leaf], False
    else:
        raise KeyError(f"inkling2_quant: unexpected target key {dotted}")
    if force_fp32:
        target_dtype = torch.float32
    else:
        target_dtype = old.dtype if old is not None and old.dtype.is_floating_point else tensor.dtype
    return mod, leaf, is_param, tensor.to(dtype=target_dtype)


def _assign_tensor(mod: nn.Module, leaf: str, is_param: bool, tensor: torch.Tensor) -> None:
    if is_param:
        mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    else:
        mod._buffers[leaf] = tensor


def _set_param_or_buffer(root: nn.Module, dotted: str, tensor: torch.Tensor, *, force_fp32: bool = False) -> None:
    _assign_tensor(*_prepare_tensor(root, dotted, tensor, force_fp32=force_fp32))


def load_quantized_inkling2_for_training(model_path: str, dtype: torch.dtype = torch.bfloat16,
                                         devices: list[str] | None = None) -> nn.Module:
    """Load an Inkling 2 Mini or Small native NVFP4/MXFP8 release directly for BF16
    attention-only LoRA training without dequantizing experts to BF16."""
    from transformers import AutoConfig, AutoModelForCausalLM

    t0 = time.time()
    src = Path(model_path)
    full_cfg = AutoConfig.from_pretrained(model_path)
    text_cfg = full_cfg.get_text_config()
    text_cfg.use_cache = False

    if devices is None:
        n_gpu = torch.cuda.device_count()
        devs = [torch.device(f"cuda:{i}") for i in range(n_gpu)] if n_gpu > 0 else [torch.device("cpu")]
    else:
        devs = [torch.device(d) for d in devices]

    # Build text-only causal LM skeleton on meta device (0 MB allocated).
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(text_cfg, dtype=dtype)

    num_layers = len(model.model.layers)
    layer_devices = [devs[(i * len(devs)) // num_layers] for i in range(num_layers)]
    embed_device = devs[0]
    head_device = devs[-1]

    # Replace every BF16 expert container with our frozen quantized expert wrapper.
    for layer in model.model.layers:
        orig_experts = layer.mlp.experts
        layer.mlp.experts = FrozenQuantizedInkling2Experts(orig_experts.num_experts, orig_experts.act_fn)

    # Materialize any non-checkpoint buffers (e.g. rotary inv_freq) on their target devices.
    def _target_dev_for(key: str) -> torch.device:
        m = re.match(r"^model\.layers\.(\d+)\.", key)
        if m:
            return layer_devices[int(m.group(1))]
        if key.startswith(("lm_head.", "model.norm.", "model.final_input.")):
            return head_device
        return embed_device

    # Stream every safetensors shard once directly into its target GPU.
    idx_file = src / "model.safetensors.index.json"
    weight_map: dict[str, str] | None = None
    if idx_file.exists():
        weight_map = json.loads(idx_file.read_text())["weight_map"]
        shards = sorted(set(weight_map.values()))
    else:
        shards = sorted(p.name for p in src.glob("*.safetensors") if p.name != "mtp.safetensors")

    nested_attn = hasattr(model.model.layers[0].self_attn.o_proj, "linear")
    keep_fp32 = tuple(
        list(getattr(model, "_keep_in_fp32_modules_strict", None) or [])
        + list(getattr(model, "_keep_in_fp32_modules", None) or [])
    )

    def _needs_fp32(key: str) -> bool:
        return any(pat in key for pat in keep_fp32)

    shard_keys_map: dict[str, list[str]] = {}
    if weight_map is not None:
        for k, sh in weight_map.items():
            shard_keys_map.setdefault(sh, []).append(k)

    def _shard_open_dev(shard: str) -> str:
        if len(devs) == 1:
            return str(devs[0])
        keys = shard_keys_map.get(shard)
        if not keys:
            return "cpu"
        target_devs: set[torch.device] = set()
        for src_key in keys:
            em = _EXPERT_RE.match(src_key)
            if em:
                target_devs.add(layer_devices[int(em.group(1))])
                continue
            if src_key.endswith(("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries")):
                target_devs.add(embed_device)
                continue
            dst_key = remap_inkling2_text_key(src_key, nested_attn=nested_attn)
            if dst_key is not None:
                target_devs.add(_target_dev_for(dst_key))
        return str(next(iter(target_devs))) if len(target_devs) == 1 else "cpu"

    loaded_keys: set[str] = set()
    n_expert_bufs = 0
    loop_msg_q: dict[str, torch.Tensor] = {}
    model_lock = threading.Lock()

    def _load_one_shard(shard: str) -> int:
        local_expert_bufs = 0
        open_dev = _shard_open_dev(shard)
        with safe_open(str(src / shard), framework="pt", device=open_dev) as f:
            for src_key in f.keys():
                em = _EXPERT_RE.match(src_key)
                if em:
                    l_idx, suffix = int(em.group(1)), em.group(2)
                    t = f.get_tensor(src_key)
                    t_dev = layer_devices[l_idx]
                    if t.device != t_dev:
                        t = t.to(t_dev, non_blocking=(t_dev.type == "cuda"))
                    with model_lock:
                        model.model.layers[l_idx].mlp.experts.load_quant_buffer(suffix, t)
                    local_expert_bufs += 1
                    continue
                if src_key.endswith(("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries")):
                    t = f.get_tensor(src_key)
                    with model_lock:
                        loop_msg_q[src_key.rsplit(".", 1)[-1]] = t
                    continue
                dst_key = remap_inkling2_text_key(src_key, nested_attn=nested_attn)
                if dst_key is None:
                    continue
                t = f.get_tensor(src_key)
                if dst_key == "lm_head.weight" and hasattr(text_cfg, "unpadded_vocab_size"):
                    t = t[: text_cfg.unpadded_vocab_size].contiguous()
                dev = _target_dev_for(dst_key)
                if t.device != dev:
                    t = t.to(dev, non_blocking=(dev.type == "cuda"))
                target = _prepare_tensor(model, dst_key, t, force_fp32=_needs_fp32(dst_key))
                with model_lock:
                    _assign_tensor(*target)
                    loaded_keys.add(dst_key)
        return local_expert_bufs

    if len(shards) > 1:
        max_workers = min(max(4, len(devs) * 2), len(shards), 16)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            n_expert_bufs = sum(pool.map(_load_one_shard, shards))
    else:
        for shard in shards:
            n_expert_bufs += _load_one_shard(shard)

    for dev in devs:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    if len(loop_msg_q) == 2:
        q = loop_msg_q["middle_cycle_cross_pass_queries"].unflatten(0, (-1, 2))
        kv = loop_msg_q["middle_cycle_cross_pass_kv_queries"].unflatten(0, (-1, 2))
        merged_msg = torch.stack([q[:, 0], kv[:, 0], kv[:, 1], q[:, 1]], dim=1).contiguous()
        _set_param_or_buffer(
            model, "model.message_input.query", merged_msg.to(embed_device),
            force_fp32=_needs_fp32("model.message_input.query"),
        )
        loaded_keys.add("model.message_input.query")

    # Materialize remaining meta buffers (e.g. rotary_emb.inv_freq) on embed_device.
    for mod_name, mod in model.named_modules():
        for b_name, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type == "meta":
                dev = _target_dev_for(f"{mod_name}.{b_name}")
                if b_name == "inv_freq" and hasattr(mod, "rope_init_fn"):
                    inv_freq, _ = mod.rope_init_fn(mod.config, dev)
                    mod._buffers[b_name] = inv_freq
                else:
                    mod._buffers[b_name] = torch.zeros(buf.shape, dtype=buf.dtype, device=dev)

    # Verify no parameters remain on meta device.
    meta_params = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if meta_params:
        raise RuntimeError(f"inkling2_quant: {len(meta_params)} parameters left on meta device (first: {meta_params[:5]})")

    _install_pipeline_hooks(model, layer_devices, head_device)
    model.eval()
    model.config.use_cache = False

    mem_s = ""
    if torch.cuda.is_available():
        mem_s = " | VRAM: " + ", ".join(
            f"gpu{i}={torch.cuda.memory_allocated(i) / 2**30:.1f}GiB" for i in range(torch.cuda.device_count())
        )
    print(
        f"[distill/inkling2_quant] Loaded native quantized {model_path} ({type(model).__name__}, "
        f"{len(loaded_keys)} dense tensors + {n_expert_bufs} frozen quant expert buffers across "
        f"{len(devs)} device(s)) in {time.time() - t0:.1f}s{mem_s}",
        flush=True,
    )
    return model


is_quantized_release = is_quantized_inkling2_release
load_quantized_for_training = load_quantized_inkling2_for_training
