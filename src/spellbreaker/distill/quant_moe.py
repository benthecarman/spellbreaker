# SPDX-License-Identifier: MIT
"""Generic frozen-quantized MoE autograd engine shared across model-specific loaders.

Unifies the token-to-expert routing, VRAM-bounded expert chunking, fused Triton grouped
GEMM / `torch._grouped_mm` fallback, and exact analytical backward across:
  - 2-projection MoEs (`up/w13 -> act -> down/w2 -> [optional post-op]`):
    Inkling 2 (NVFP4/MXFP8), Amazon Ergo (MXFP4/MXFP8 + post-expert RMSNorm),
    Mistral 5 NemoChonk (MXFP4 + clamped ReLU²).
  - 3-projection gated MoEs (`(w1, w3) -> act -> (* route_w) -> w2`):
    DeepSeek-V4.1-Flash (MXFP4 + clamped SwiGLU).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch

from . import quant_kernels


@dataclass(frozen=True)
class TwoProjMoESpec:
    """Model-specific hooks for a 2-projection frozen quantized MoE layer."""

    act_fwd: Callable[[torch.Tensor], torch.Tensor]
    act_bwd: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    # Optional `(y_raw, post_weight, e_sorted_c, w_sorted_c, in_dtype, save_bwd) -> (out_c, aux_c)`.
    post_fwd: Callable | None = None
    # Optional `(y_raw, aux_c, dout_c, post_weight, e_sorted_c, w_sorted_c, in_dtype, need_dx, need_drw) -> (dy, drw)`.
    post_bwd: Callable | None = None
    aux_cols: int = 1
    aux_dtype: torch.dtype = torch.float32
    chunk_fn: Callable[[torch.device], int] = quant_kernels.expert_dequant_chunk
    strict_quant: bool = False


@dataclass(frozen=True)
class GatedMoESpec:
    """Model-specific hooks for a 3-projection (`w1, w3, w2`) frozen quantized MoE layer."""

    act_fwd: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    act_bwd: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
    chunk_fn: Callable[[torch.device], int] = quant_kernels.expert_dequant_chunk
    strict_quant: bool = True


def route_tokens(
    top_k_index: torch.Tensor,
    num_experts: int,
    *,
    need_e_sorted: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[tuple[int, int, int]],
    int,
]:
    """Sort flattened `(token, k)` assignments by expert id on device with zero H2D copies."""
    _t_len, k_act = top_k_index.shape
    flat_e = top_k_index.reshape(-1)
    sort_keys = flat_e.to(torch.int16) if num_experts <= 32767 else flat_e
    order = torch.argsort(sort_keys, stable=False)
    tok_sorted = order // k_act

    counts = torch.bincount(flat_e.long(), minlength=num_experts)[:num_experts]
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
    e_sorted = flat_e[order[:off]].long() if need_e_sorted else None
    return order, tok_sorted, e_sorted, all_e_ids, all_starts, all_ends, active, off


def _quant_linear_chunk(
    x_c: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    factor: torch.Tensor | None,
    e_ids: torch.Tensor,
    starts_c: torch.Tensor,
    offs: torch.Tensor,
    max_m: int,
    chunk: list[tuple[int, int, int]],
    in_dtype: torch.dtype,
    *,
    use_fused: bool,
    strict_quant: bool,
) -> torch.Tensor:
    if use_fused:
        return quant_kernels._fused_grouped_linear_quant(x_c, weight, scale, factor, e_ids, starts_c, offs, max_m)
    w_c = quant_kernels._dequant_gather(weight, scale, factor, e_ids, in_dtype, strict_quant=strict_quant)
    out = quant_kernels._grouped_linear(x_c, w_c, chunk, offs)
    del w_c
    return out


def _quant_matmul_chunk(
    dy_c: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    factor: torch.Tensor | None,
    e_ids: torch.Tensor,
    starts_c: torch.Tensor,
    offs: torch.Tensor,
    max_m: int,
    chunk: list[tuple[int, int, int]],
    in_dtype: torch.dtype,
    *,
    use_fused: bool,
    strict_quant: bool,
) -> torch.Tensor:
    if use_fused:
        return quant_kernels._fused_grouped_matmul_quant(dy_c, weight, scale, factor, e_ids, starts_c, offs, max_m)
    w_c = quant_kernels._dequant_gather(weight, scale, factor, e_ids, in_dtype, strict_quant=strict_quant)
    out = quant_kernels._grouped_matmul(dy_c, w_c, chunk, offs)
    del w_c
    return out


class _FrozenTwoProjMoEFn(torch.autograd.Function):
    """Exact forward & analytical backward for any 2-projection frozen quantized MoE layer."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        w_up: torch.Tensor,
        w_up_s: torch.Tensor,
        w_up_f: torch.Tensor | None,
        w_dn: torch.Tensor,
        w_dn_s: torch.Tensor,
        w_dn_f: torch.Tensor | None,
        post_weight: torch.Tensor | None,
        num_experts: int,
        spec: TwoProjMoESpec,
    ) -> torch.Tensor:
        need_dx = bool(ctx.needs_input_grad[0])
        need_drw = bool(ctx.needs_input_grad[2])
        dev = hidden_states.device
        in_dtype = hidden_states.dtype
        out_dim = hidden_states.shape[-1]
        inter_dim = w_up.shape[1]
        chunk_sz = spec.chunk_fn(dev)
        has_post = spec.post_fwd is not None

        with torch.no_grad():
            order, tok_sorted, e_sorted, all_e_ids, all_starts, all_ends, active, off = route_tokens(
                top_k_index, num_experts, need_e_sorted=has_post,
            )
            x_sorted = hidden_states[tok_sorted[:off]]
            w_sorted = top_k_weights.reshape(-1)[order[:off]].float()
            final_hidden = torch.zeros_like(hidden_states, dtype=torch.float32)

            save_bwd = (need_dx or need_drw) and off > 0
            u_sorted = torch.empty((off, inter_dim), dtype=in_dtype, device=dev) if (need_dx and off > 0) else None
            need_y = save_bwd if has_post else (need_drw and off > 0)
            y_sorted = torch.empty((off, out_dim), dtype=in_dtype, device=dev) if need_y else None
            aux_sorted = (
                torch.empty((off, spec.aux_cols), dtype=spec.aux_dtype, device=dev)
                if (has_post and save_bwd) else None
            )

            use_fused_up = quant_kernels._can_use_fused_grouped_mm(x_sorted, w_up, w_up_s, w_up_f, all_e_ids)
            use_fused_dn = quant_kernels._can_use_fused_grouped_mm(x_sorted, w_dn, w_dn_s, w_dn_f, all_e_ids)

            for s in range(0, len(active), chunk_sz):
                chunk = active[s : s + chunk_sz]
                c0, c1 = chunk[0][1], chunk[-1][2]
                e_ids = all_e_ids[s : s + len(chunk)]
                starts_c = all_starts[s : s + len(chunk)] - c0
                offs = all_ends[s : s + len(chunk)] - c0
                max_m = max(s1 - s0 for _, s0, s1 in chunk)

                u = _quant_linear_chunk(
                    x_sorted[c0:c1], w_up, w_up_s, w_up_f, e_ids, starts_c, offs, max_m, chunk, in_dtype,
                    use_fused=use_fused_up, strict_quant=spec.strict_quant,
                )
                if u_sorted is not None:
                    u_sorted[c0:c1] = u
                act = spec.act_fwd(u)
                del u

                y_raw = _quant_linear_chunk(
                    act, w_dn, w_dn_s, w_dn_f, e_ids, starts_c, offs, max_m, chunk, in_dtype,
                    use_fused=use_fused_dn, strict_quant=spec.strict_quant,
                )
                del act
                if y_sorted is not None:
                    y_sorted[c0:c1] = y_raw

                if has_post:
                    assert e_sorted is not None
                    out_c, aux_c = spec.post_fwd(
                        y_raw, post_weight, e_sorted[c0:c1], w_sorted[c0:c1], in_dtype, save_bwd,
                    )
                    if aux_sorted is not None and aux_c is not None:
                        aux_sorted[c0:c1] = aux_c
                    del aux_c
                else:
                    out_c = y_raw.float() * w_sorted[c0:c1, None]
                final_hidden.index_add_(0, tok_sorted[c0:c1], out_c)
                del y_raw, out_c

        ctx.active = active
        ctx.off = off
        ctx.spec = spec
        ctx.has_e_sorted = e_sorted is not None
        ctx.has_post_w = post_weight is not None
        ctx.has_factor = w_up_f is not None
        ctx.has_u = u_sorted is not None
        ctx.has_y = y_sorted is not None
        ctx.has_aux = aux_sorted is not None
        ctx.has_rw = need_dx
        ctx.x_shape, ctx.in_dtype, ctx.dev = tuple(hidden_states.shape), in_dtype, dev
        ctx.rw_shape, ctx.rw_dtype, ctx.rw_dev = tuple(top_k_weights.shape), top_k_weights.dtype, top_k_weights.device
        if need_dx or need_drw:
            saved: list[torch.Tensor] = [
                order, tok_sorted, w_up, w_up_s, w_dn, w_dn_s, all_e_ids, all_starts, all_ends,
            ]
            if e_sorted is not None:
                saved.append(e_sorted)
            if post_weight is not None:
                saved.append(post_weight)
            if need_dx:
                saved.append(top_k_weights)
            if w_up_f is not None:
                assert w_dn_f is not None
                saved.extend([w_up_f, w_dn_f])
            if u_sorted is not None:
                saved.append(u_sorted)
            if y_sorted is not None:
                saved.append(y_sorted)
            if aux_sorted is not None:
                saved.append(aux_sorted)
            ctx.save_for_backward(*saved)
        return final_hidden.to(in_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dx = bool(ctx.needs_input_grad[0])
        need_drw = bool(ctx.needs_input_grad[2])
        if not (need_dx or need_drw):
            return (None,) * 12

        saved = ctx.saved_tensors
        order, tok_sorted, w_up, w_up_s, w_dn, w_dn_s, all_e_ids, all_starts, all_ends = saved[:9]
        pos = 9
        e_sorted = saved[pos] if ctx.has_e_sorted else None
        if ctx.has_e_sorted:
            pos += 1
        post_weight = saved[pos] if ctx.has_post_w else None
        if ctx.has_post_w:
            pos += 1
        top_k_weights = saved[pos] if ctx.has_rw else None
        if ctx.has_rw:
            pos += 1
        if ctx.has_factor:
            w_up_f, w_dn_f = saved[pos], saved[pos + 1]
            pos += 2
        else:
            w_up_f, w_dn_f = None, None
        u_sorted = saved[pos] if ctx.has_u else None
        if ctx.has_u:
            pos += 1
        y_sorted = saved[pos] if ctx.has_y else None
        if ctx.has_y:
            pos += 1
        aux_sorted = saved[pos] if ctx.has_aux else None

        spec: TwoProjMoESpec = ctx.spec
        active = ctx.active
        off = ctx.off
        in_dtype = ctx.in_dtype
        dev = ctx.dev
        chunk_sz = spec.chunk_fn(dev)
        has_post = spec.post_bwd is not None

        with torch.no_grad():
            grad_out_in = grad_out if has_post else grad_out.to(in_dtype)
            grad_rw_flat = (
                torch.zeros(math.prod(ctx.rw_shape), dtype=torch.float32, device=ctx.rw_dev)
                if need_drw else None
            )
            grad_x_f = torch.zeros(ctx.x_shape, dtype=torch.float32, device=dev) if need_dx else None

            if off > 0:
                w_sorted = top_k_weights.reshape(-1)[order[:off]].float() if top_k_weights is not None else None
                use_fused_dn = need_dx and quant_kernels._can_use_fused_grouped_mm(
                    u_sorted, w_dn, w_dn_s, w_dn_f, all_e_ids,
                )
                use_fused_up = need_dx and quant_kernels._can_use_fused_grouped_mm(
                    u_sorted, w_up, w_up_s, w_up_f, all_e_ids,
                )

                for s in range(0, len(active), chunk_sz):
                    chunk = active[s : s + chunk_sz]
                    c0, c1 = chunk[0][1], chunk[-1][2]
                    e_ids = all_e_ids[s : s + len(chunk)]
                    starts_c = all_starts[s : s + len(chunk)] - c0
                    offs = all_ends[s : s + len(chunk)] - c0
                    max_m = max(s1 - s0 for _, s0, s1 in chunk)

                    dout_c = grad_out_in[tok_sorted[c0:c1]].float()
                    if has_post:
                        assert y_sorted is not None and aux_sorted is not None and e_sorted is not None
                        dy_c, drw_c = spec.post_bwd(
                            y_sorted[c0:c1], aux_sorted[c0:c1], dout_c, post_weight, e_sorted[c0:c1],
                            w_sorted[c0:c1] if w_sorted is not None else None,
                            in_dtype, need_dx, need_drw,
                        )
                    else:
                        drw_c = (dout_c * y_sorted[c0:c1].float()).sum(dim=-1) if need_drw else None
                        dy_c = (dout_c * w_sorted[c0:c1, None]).to(in_dtype) if need_dx else None
                    del dout_c

                    if need_drw:
                        assert grad_rw_flat is not None and drw_c is not None
                        grad_rw_flat[order[c0:c1]] = drw_c.to(grad_rw_flat.device)
                        del drw_c

                    if need_dx:
                        assert dy_c is not None and u_sorted is not None and grad_x_f is not None
                        dact = _quant_matmul_chunk(
                            dy_c, w_dn, w_dn_s, w_dn_f, e_ids, starts_c, offs, max_m, chunk, in_dtype,
                            use_fused=use_fused_dn, strict_quant=spec.strict_quant,
                        )
                        del dy_c

                        du = spec.act_bwd(dact, u_sorted[c0:c1])
                        del dact

                        dx_c = _quant_matmul_chunk(
                            du, w_up, w_up_s, w_up_f, e_ids, starts_c, offs, max_m, chunk, in_dtype,
                            use_fused=use_fused_up, strict_quant=spec.strict_quant,
                        )
                        grad_x_f.index_add_(0, tok_sorted[c0:c1], dx_c.float())
                        del du, dx_c

            grad_rw = grad_rw_flat.view(ctx.rw_shape).to(ctx.rw_dtype) if grad_rw_flat is not None else None
            grad_x = grad_x_f.to(in_dtype) if grad_x_f is not None else None

        return (grad_x, None, grad_rw, None, None, None, None, None, None, None, None, None)


class _FrozenGatedMoEFn(torch.autograd.Function):
    """Exact forward & analytical backward for 3-projection (`w1, w3 -> act -> (* w) -> w2`) MoEs."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        top_idx: torch.Tensor,
        top_w: torch.Tensor,
        w1_p: torch.Tensor,
        w1_s: torch.Tensor,
        w3_p: torch.Tensor,
        w3_s: torch.Tensor,
        w2_p: torch.Tensor,
        w2_s: torch.Tensor,
        num_experts: int,
        spec: GatedMoESpec,
    ) -> torch.Tensor:
        need_dx = bool(ctx.needs_input_grad[0])
        need_drw = bool(ctx.needs_input_grad[2])
        dev = x.device
        in_dtype = x.dtype
        hidden = x.shape[-1]
        inter = w1_p.shape[1]
        chunk_sz = spec.chunk_fn(dev)

        with torch.no_grad():
            order, tok_sorted, _e_sorted, all_e_ids, all_starts, all_ends, active, off = route_tokens(
                top_idx, num_experts, need_e_sorted=False,
            )
            x_sorted = x[tok_sorted[:off]]
            w_sorted = top_w.reshape(-1)[order[:off]].float()
            y = torch.zeros((x.shape[0], hidden), dtype=torch.float32, device=dev)

            save_bwd = (need_dx or need_drw) and off > 0
            g_sorted = torch.empty((off, inter), dtype=in_dtype, device=dev) if save_bwd else None
            u_sorted = torch.empty((off, inter), dtype=in_dtype, device=dev) if save_bwd else None

            use_fused_1 = quant_kernels._can_use_fused_grouped_mm(x_sorted, w1_p, w1_s, None, all_e_ids)
            use_fused_3 = quant_kernels._can_use_fused_grouped_mm(x_sorted, w3_p, w3_s, None, all_e_ids)
            use_fused_2 = quant_kernels._can_use_fused_grouped_mm(x_sorted, w2_p, w2_s, None, all_e_ids)
            # Fused Triton GEMMs materialize zero BF16 weight scratch, so use wider chunks to avoid launch overhead.
            if use_fused_1 and use_fused_3 and use_fused_2:
                chunk_sz = max(chunk_sz, 64)

            for s in range(0, len(active), chunk_sz):
                chunk = active[s : s + chunk_sz]
                c0, c1 = chunk[0][1], chunk[-1][2]
                e_ids = all_e_ids[s : s + len(chunk)]
                starts_c = all_starts[s : s + len(chunk)] - c0
                offs = all_ends[s : s + len(chunk)] - c0
                max_m = max(s1 - s0 for _, s0, s1 in chunk)

                g_raw = _quant_linear_chunk(
                    x_sorted[c0:c1], w1_p, w1_s, None, e_ids, starts_c, offs, max_m, chunk, in_dtype,
                    use_fused=use_fused_1, strict_quant=spec.strict_quant,
                )
                u_raw = _quant_linear_chunk(
                    x_sorted[c0:c1], w3_p, w3_s, None, e_ids, starts_c, offs, max_m, chunk, in_dtype,
                    use_fused=use_fused_3, strict_quant=spec.strict_quant,
                )
                if g_sorted is not None and u_sorted is not None:
                    g_sorted[c0:c1] = g_raw
                    u_sorted[c0:c1] = u_raw
                act = spec.act_fwd(g_raw, u_raw)
                del g_raw, u_raw
                h_in = (act * w_sorted[c0:c1].unsqueeze(-1)).to(in_dtype)
                del act
                out_c = _quant_linear_chunk(
                    h_in, w2_p, w2_s, None, e_ids, starts_c, offs, max_m, chunk, in_dtype,
                    use_fused=use_fused_2, strict_quant=spec.strict_quant,
                )
                del h_in
                y.index_add_(0, tok_sorted[c0:c1], out_c.float())
                del out_c

        ctx.active = active
        ctx.off = off
        ctx.spec = spec
        ctx.x_shape, ctx.in_dtype, ctx.dev = tuple(x.shape), in_dtype, dev
        ctx.rw_shape, ctx.rw_dtype, ctx.rw_dev = tuple(top_w.shape), top_w.dtype, top_w.device
        ctx.has_gu = g_sorted is not None
        if need_dx or need_drw:
            saved: list[torch.Tensor] = [
                order, tok_sorted, w_sorted, all_e_ids, all_starts, all_ends,
                w1_p, w1_s, w3_p, w3_s, w2_p, w2_s,
            ]
            if g_sorted is not None and u_sorted is not None:
                saved.extend([g_sorted, u_sorted])
            ctx.save_for_backward(*saved)
        return y.to(in_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dx = bool(ctx.needs_input_grad[0])
        need_drw = bool(ctx.needs_input_grad[2])
        if not (need_dx or need_drw):
            return (None,) * 11

        saved = ctx.saved_tensors
        order, tok_sorted, w_sorted, all_e_ids, all_starts, all_ends, w1_p, w1_s, w3_p, w3_s, w2_p, w2_s = saved[:12]
        g_sorted, u_sorted = (saved[12], saved[13]) if ctx.has_gu else (None, None)

        spec: GatedMoESpec = ctx.spec
        active = ctx.active
        off = ctx.off
        in_dtype = ctx.in_dtype
        dev = ctx.dev
        chunk_sz = spec.chunk_fn(dev)

        with torch.no_grad():
            grad_out_in = grad_out.to(in_dtype)
            grad_rw_flat = (
                torch.zeros(math.prod(ctx.rw_shape), dtype=torch.float32, device=ctx.rw_dev)
                if need_drw else None
            )
            grad_x_f = torch.zeros(ctx.x_shape, dtype=torch.float32, device=dev) if need_dx else None

            if off > 0:
                assert g_sorted is not None and u_sorted is not None
                use_fused_2 = quant_kernels._can_use_fused_grouped_mm(grad_out_in, w2_p, w2_s, None, all_e_ids)
                use_fused_1 = need_dx and quant_kernels._can_use_fused_grouped_mm(g_sorted, w1_p, w1_s, None, all_e_ids)
                use_fused_3 = need_dx and quant_kernels._can_use_fused_grouped_mm(u_sorted, w3_p, w3_s, None, all_e_ids)
                if use_fused_2 and (not need_dx or (use_fused_1 and use_fused_3)):
                    chunk_sz = max(chunk_sz, 64)

                for s in range(0, len(active), chunk_sz):
                    chunk = active[s : s + chunk_sz]
                    c0, c1 = chunk[0][1], chunk[-1][2]
                    e_ids = all_e_ids[s : s + len(chunk)]
                    starts_c = all_starts[s : s + len(chunk)] - c0
                    offs = all_ends[s : s + len(chunk)] - c0
                    max_m = max(s1 - s0 for _, s0, s1 in chunk)

                    dy_c = grad_out_in[tok_sorted[c0:c1]]
                    dh = _quant_matmul_chunk(
                        dy_c, w2_p, w2_s, None, e_ids, starts_c, offs, max_m, chunk, in_dtype,
                        use_fused=use_fused_2, strict_quant=spec.strict_quant,
                    ).float()
                    del dy_c

                    g_c, u_c = g_sorted[c0:c1], u_sorted[c0:c1]
                    if need_drw:
                        assert grad_rw_flat is not None
                        act_c = spec.act_fwd(g_c, u_c)
                        drw_c = (dh * act_c).sum(dim=-1)
                        grad_rw_flat[order[c0:c1]] = drw_c.to(grad_rw_flat.device)
                        del act_c, drw_c

                    if need_dx:
                        assert grad_x_f is not None
                        dact = dh * w_sorted[c0:c1].unsqueeze(-1)
                        dg, du = spec.act_bwd(dact, g_c, u_c)
                        del dact
                        dx1 = _quant_matmul_chunk(
                            dg.to(in_dtype), w1_p, w1_s, None, e_ids, starts_c, offs, max_m, chunk, in_dtype,
                            use_fused=use_fused_1, strict_quant=spec.strict_quant,
                        )
                        dx3 = _quant_matmul_chunk(
                            du.to(in_dtype), w3_p, w3_s, None, e_ids, starts_c, offs, max_m, chunk, in_dtype,
                            use_fused=use_fused_3, strict_quant=spec.strict_quant,
                        )
                        grad_x_f.index_add_(0, tok_sorted[c0:c1], dx1.float() + dx3.float())
                        del dg, du, dx1, dx3
                    del dh

            grad_rw = grad_rw_flat.view(ctx.rw_shape).to(ctx.rw_dtype) if grad_rw_flat is not None else None
            grad_x = grad_x_f.to(in_dtype) if grad_x_f is not None else None

        return (grad_x, None, grad_rw, None, None, None, None, None, None, None, None)


def run_frozen_two_proj_moe(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    w_up: torch.Tensor,
    w_up_s: torch.Tensor,
    w_up_f: torch.Tensor | None,
    w_dn: torch.Tensor,
    w_dn_s: torch.Tensor,
    w_dn_f: torch.Tensor | None,
    num_experts: int,
    spec: TwoProjMoESpec,
    *,
    post_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    return _FrozenTwoProjMoEFn.apply(
        hidden_states, top_k_index, top_k_weights,
        w_up, w_up_s, w_up_f, w_dn, w_dn_s, w_dn_f,
        post_weight, num_experts, spec,
    )


def run_frozen_gated_moe(
    x: torch.Tensor,
    top_idx: torch.Tensor,
    top_w: torch.Tensor,
    w1_p: torch.Tensor,
    w1_s: torch.Tensor,
    w3_p: torch.Tensor,
    w3_s: torch.Tensor,
    w2_p: torch.Tensor,
    w2_s: torch.Tensor,
    num_experts: int,
    spec: GatedMoESpec,
) -> torch.Tensor:
    return _FrozenGatedMoEFn.apply(
        x, top_idx, top_w,
        w1_p, w1_s, w3_p, w3_s, w2_p, w2_s,
        num_experts, spec,
    )
