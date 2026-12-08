# SPDX-License-Identifier: MIT
"""Native frozen-MXFP4 / frozen-MXFP8 Amazon Ergo loader for attention-only LoRA training.

Amazon Ergo (1.1T total / 55B active MoE) is 626 GB in its native MXFP4 release
(`Amazon-FMR/Ergo`) and 1.17 TB in MXFP8 (`Amazon-FMR/Ergo-mxfp8`), vs. 2.22 TB in BF16.
Because `spellbreaker distill` freezes all 256 routed experts per MoE layer and trains only
BF16 attention LoRA projections (`qkv_proj`, `o_proj`), we keep routed experts in their
native quantized layout on GPU:

  - Every sparse `layer.mlp.experts` module (`ErgoExperts`) is replaced with
    `FrozenQuantizedErgoExperts`, holding the checkpoint's exact 3D `uint8` (MXFP4) or
    `float8_e4m3fn` (MXFP8) expert weights and E8M0 `uint8` block-32 scales as frozen
    buffers (zero trainable parameters), alongside the frozen FP32 per-expert RMSNorm
    (`post_expert_norm`).
  - Active experts are dequantized in VRAM-bounded chunks inside a custom
    `autograd.Function` (`_FrozenErgoExpertsFn`) with exact analytical backward through
    `up_proj -> ReLU² -> down_proj -> post_expert_norm -> top-k weighted sum`, so peak
    scratch memory is a small chunk of experts while exact gradients flow back into the
    trainable BF16 attention LoRAs.
  - Across multiple GPUs (e.g. 4× B300 or 8× B200/H200), layers are placed evenly by index
    with lightweight cross-GPU forward pre-hooks transferring activations across boundaries.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
import threading
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from ..safetensors_io import read_safetensors_header
from . import quant_experts, quant_kernels

_E2M1_CACHE: dict[torch.device, torch.Tensor] = {}

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _mxfp4_dequant_gather_kernel(
        packed_ptr,
        scale_ptr,
        e_ids_ptr,
        out_ptr,
        N,
        K_half,
        K_scale,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
        GROUP_BYTES: tl.constexpr,
        DEDUP_SCALE: tl.constexpr,
    ):
        c = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1)
        kb = tl.program_id(2)
        e = tl.load(e_ids_ptr + c).to(tl.int64)

        n_offs = (pid_n * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)).to(tl.int64)
        n_mask = n_offs < N
        src_rows = e * N + n_offs
        dst_rows = c * N + n_offs

        byte_offs = kb * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES)
        b_mask = n_mask[:, None] & (byte_offs[None, :] < K_half)

        b = tl.load(packed_ptr + src_rows[:, None] * K_half + byte_offs[None, :], mask=b_mask, other=0).to(tl.int32)
        lo = b & 0xF
        hi = b >> 4

        lo_e = (lo >> 1) & 3
        lo_m = lo & 1
        lo_bits = ((lo & 8) << 28) | tl.where(
            lo_e != 0, ((lo_e + 126) << 23) | (lo_m << 22), tl.where(lo_m != 0, 0x3F000000, 0)
        )
        lo_f = lo_bits.to(tl.float32, bitcast=True)

        hi_e = (hi >> 1) & 3
        hi_m = hi & 1
        hi_bits = ((hi & 8) << 28) | tl.where(
            hi_e != 0, ((hi_e + 126) << 23) | (hi_m << 22), tl.where(hi_m != 0, 0x3F000000, 0)
        )
        hi_f = hi_bits.to(tl.float32, bitcast=True)

        if DEDUP_SCALE:
            N_GROUPS_TILE: tl.constexpr = BLOCK_BYTES // GROUP_BYTES
            g_offs = kb * N_GROUPS_TILE + tl.arange(0, N_GROUPS_TILE)
            g_mask = n_mask[:, None] & (g_offs[None, :] < K_scale)
            s_i32 = tl.load(scale_ptr + src_rows[:, None] * K_scale + g_offs[None, :], mask=g_mask, other=127).to(tl.int32)
            # IEEE-754 FP32 2^(s - 127), exact for s in 0..254 (s == 0 is the subnormal 2^-127).
            exp_bits = tl.where(s_i32 == 0, 0x00400000, s_i32 << 23)
            exp_f = exp_bits.to(tl.float32, bitcast=True)
            lo_s = tl.reshape(
                tl.reshape(lo_f, [BLOCK_ROWS, N_GROUPS_TILE, GROUP_BYTES]) * exp_f[:, :, None],
                [BLOCK_ROWS, BLOCK_BYTES],
            )
            hi_s = tl.reshape(
                tl.reshape(hi_f, [BLOCK_ROWS, N_GROUPS_TILE, GROUP_BYTES]) * exp_f[:, :, None],
                [BLOCK_ROWS, BLOCK_BYTES],
            )
        else:
            g_idx = byte_offs // GROUP_BYTES
            s_i32 = tl.load(scale_ptr + src_rows[:, None] * K_scale + g_idx[None, :], mask=b_mask, other=127).to(tl.int32)
            exp_bits = tl.where(s_i32 == 0, 0x00400000, s_i32 << 23)
            exp_f = exp_bits.to(tl.float32, bitcast=True)
            lo_s = lo_f * exp_f
            hi_s = hi_f * exp_f

        out_vec = tl.interleave(lo_s, hi_s)
        out_offs = kb * (2 * BLOCK_BYTES) + tl.arange(0, 2 * BLOCK_BYTES)
        out_mask = n_mask[:, None] & (out_offs[None, :] < (2 * K_half))
        tl.store(
            out_ptr + dst_rows[:, None] * (2 * K_half) + out_offs[None, :],
            out_vec.to(out_ptr.dtype.element_ty),
            mask=out_mask,
        )

    @triton.jit
    def _mxfp4_grouped_mm_fwd_kernel(
        x_ptr,
        packed_ptr,
        scale_ptr,
        e_ids_ptr,
        starts_ptr,
        ends_ptr,
        out_ptr,
        N,
        K,
        K_half,
        K_scale,
        stride_xm,
        stride_xk,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_BYTES: tl.constexpr,
    ):
        c = tl.program_id(0).to(tl.int64)
        pm = tl.program_id(1)
        pn = tl.program_id(2)
        m_start = tl.load(starts_ptr + c).to(tl.int64)
        m_end = tl.load(ends_ptr + c).to(tl.int64)
        m0 = m_start + pm * BLOCK_M
        if m0 >= m_end:
            return

        e = tl.load(e_ids_ptr + c).to(tl.int64)
        m_offs = m0 + tl.arange(0, BLOCK_M)
        m_mask = m_offs < m_end
        n_offs = (pn * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        n_mask = n_offs < N
        src_rows = e * N + n_offs

        BLOCK_BYTES: tl.constexpr = BLOCK_K // 2
        N_G: tl.constexpr = BLOCK_BYTES // GROUP_BYTES

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K
            x_tile = tl.load(
                x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            byte_offs = (k0 // 2) + tl.arange(0, BLOCK_BYTES)
            b_mask = n_mask[:, None] & (byte_offs[None, :] < K_half)
            b = tl.load(packed_ptr + src_rows[:, None] * K_half + byte_offs[None, :], mask=b_mask, other=0).to(tl.int32)
            lo = b & 0xF
            hi = b >> 4
            lo_e = (lo >> 1) & 3
            lo_m = lo & 1
            lo_f = (
                ((lo & 8) << 28)
                | tl.where(lo_e != 0, ((lo_e + 126) << 23) | (lo_m << 22), tl.where(lo_m != 0, 0x3F000000, 0))
            ).to(tl.float32, bitcast=True)
            hi_e = (hi >> 1) & 3
            hi_m = hi & 1
            hi_f = (
                ((hi & 8) << 28)
                | tl.where(hi_e != 0, ((hi_e + 126) << 23) | (hi_m << 22), tl.where(hi_m != 0, 0x3F000000, 0))
            ).to(tl.float32, bitcast=True)

            g_offs = (k0 // (2 * GROUP_BYTES)) + tl.arange(0, N_G)
            g_mask = n_mask[:, None] & (g_offs[None, :] < K_scale)
            s_i32 = tl.load(scale_ptr + src_rows[:, None] * K_scale + g_offs[None, :], mask=g_mask, other=127).to(tl.int32)
            exp_f = tl.where(s_i32 == 0, 0x00400000, s_i32 << 23).to(tl.float32, bitcast=True)
            lo_s = tl.reshape(
                tl.reshape(lo_f, [BLOCK_N, N_G, GROUP_BYTES]) * exp_f[:, :, None],
                [BLOCK_N, BLOCK_BYTES],
            )
            hi_s = tl.reshape(
                tl.reshape(hi_f, [BLOCK_N, N_G, GROUP_BYTES]) * exp_f[:, :, None],
                [BLOCK_N, BLOCK_BYTES],
            )
            w_f32 = tl.where(n_mask[:, None] & k_mask[None, :], tl.interleave(lo_s, hi_s), 0.0)
            acc = tl.dot(x_tile, tl.trans(w_f32.to(x_tile.dtype)), acc)

        tl.store(
            out_ptr + m_offs[:, None] * stride_om + n_offs[None, :] * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _mxfp4_grouped_mm_bwd_kernel(
        dy_ptr,
        packed_ptr,
        scale_ptr,
        e_ids_ptr,
        starts_ptr,
        ends_ptr,
        dx_ptr,
        N,
        K,
        K_half,
        K_scale,
        stride_dym,
        stride_dyn,
        stride_dxm,
        stride_dxk,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_BYTES: tl.constexpr,
    ):
        c = tl.program_id(0).to(tl.int64)
        pm = tl.program_id(1)
        pk = tl.program_id(2)
        m_start = tl.load(starts_ptr + c).to(tl.int64)
        m_end = tl.load(ends_ptr + c).to(tl.int64)
        m0 = m_start + pm * BLOCK_M
        if m0 >= m_end:
            return

        e = tl.load(e_ids_ptr + c).to(tl.int64)
        m_offs = m0 + tl.arange(0, BLOCK_M)
        m_mask = m_offs < m_end
        k0 = pk * BLOCK_K
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K

        BLOCK_BYTES: tl.constexpr = BLOCK_K // 2
        N_G: tl.constexpr = BLOCK_BYTES // GROUP_BYTES
        byte_offs = (k0 // 2) + tl.arange(0, BLOCK_BYTES)
        g_offs = (k0 // (2 * GROUP_BYTES)) + tl.arange(0, N_G)

        acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
        for n0 in range(0, N, BLOCK_N):
            n_offs = (n0 + tl.arange(0, BLOCK_N)).to(tl.int64)
            n_mask = n_offs < N
            src_rows = e * N + n_offs
            dy_tile = tl.load(
                dy_ptr + m_offs[:, None] * stride_dym + n_offs[None, :] * stride_dyn,
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            b_mask = n_mask[:, None] & (byte_offs[None, :] < K_half)
            b = tl.load(packed_ptr + src_rows[:, None] * K_half + byte_offs[None, :], mask=b_mask, other=0).to(tl.int32)
            lo = b & 0xF
            hi = b >> 4
            lo_e = (lo >> 1) & 3
            lo_m = lo & 1
            lo_f = (
                ((lo & 8) << 28)
                | tl.where(lo_e != 0, ((lo_e + 126) << 23) | (lo_m << 22), tl.where(lo_m != 0, 0x3F000000, 0))
            ).to(tl.float32, bitcast=True)
            hi_e = (hi >> 1) & 3
            hi_m = hi & 1
            hi_f = (
                ((hi & 8) << 28)
                | tl.where(hi_e != 0, ((hi_e + 126) << 23) | (hi_m << 22), tl.where(hi_m != 0, 0x3F000000, 0))
            ).to(tl.float32, bitcast=True)

            g_mask = n_mask[:, None] & (g_offs[None, :] < K_scale)
            s_i32 = tl.load(scale_ptr + src_rows[:, None] * K_scale + g_offs[None, :], mask=g_mask, other=127).to(tl.int32)
            exp_f = tl.where(s_i32 == 0, 0x00400000, s_i32 << 23).to(tl.float32, bitcast=True)
            lo_s = tl.reshape(
                tl.reshape(lo_f, [BLOCK_N, N_G, GROUP_BYTES]) * exp_f[:, :, None],
                [BLOCK_N, BLOCK_BYTES],
            )
            hi_s = tl.reshape(
                tl.reshape(hi_f, [BLOCK_N, N_G, GROUP_BYTES]) * exp_f[:, :, None],
                [BLOCK_N, BLOCK_BYTES],
            )
            w_f32 = tl.where(n_mask[:, None] & k_mask[None, :], tl.interleave(lo_s, hi_s), 0.0)
            acc = tl.dot(dy_tile, w_f32.to(dy_tile.dtype), acc)

        tl.store(
            dx_ptr + m_offs[:, None] * stride_dxm + k_offs[None, :] * stride_dxk,
            acc.to(dx_ptr.dtype.element_ty),
            mask=m_mask[:, None] & k_mask[None, :],
        )

    @triton.jit
    def _relu_sq_fwd_kernel(u_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(u, 0.0)
        tl.store(out_ptr + offs, (r * r).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _relu_sq_bwd_kernel(dact_ptr, u_ptr, du_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        da = tl.load(dact_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        du = da * (2.0 * tl.maximum(u, 0.0))
        tl.store(du_ptr + offs, du.to(du_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _post_expert_rmsnorm_fwd_kernel(
        y_raw_ptr,
        norm_w_ptr,
        e_sorted_ptr,
        w_sorted_ptr,
        out_ptr,
        inv_rms_ptr,
        H,
        stride_yr,
        stride_nw,
        stride_or,
        eps,
        IN_DTYPE_CODE: tl.constexpr,
        SAVE_INV_RMS: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        e = tl.load(e_sorted_ptr + row).to(tl.int64)
        rw = tl.load(w_sorted_ptr + row).to(tl.float32)

        sum_sq = tl.full((), 0.0, tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h_offs = h0 + tl.arange(0, BLOCK_H)
            mask = h_offs < H
            r = tl.load(y_raw_ptr + row * stride_yr + h_offs, mask=mask, other=0.0).to(tl.float32)
            sum_sq = sum_sq + tl.sum(r * r, axis=0)

        inv_rms = tl.rsqrt(sum_sq / H + eps)
        if SAVE_INV_RMS:
            tl.store(inv_rms_ptr + row, inv_rms)

        for h0 in range(0, H, BLOCK_H):
            h_offs = h0 + tl.arange(0, BLOCK_H)
            mask = h_offs < H
            r = tl.load(y_raw_ptr + row * stride_yr + h_offs, mask=mask, other=0.0).to(tl.float32)
            gamma = tl.load(norm_w_ptr + e * stride_nw + h_offs, mask=mask, other=0.0).to(tl.float32)
            y_f = (r * inv_rms) * gamma
            if IN_DTYPE_CODE == 1:
                y_q = y_f.to(tl.bfloat16).to(tl.float32)
            elif IN_DTYPE_CODE == 2:
                y_q = y_f.to(tl.float16).to(tl.float32)
            else:
                y_q = y_f
            tl.store(out_ptr + row * stride_or + h_offs, y_q * rw, mask=mask)

    @triton.jit
    def _post_expert_rmsnorm_bwd_kernel(
        y_raw_ptr,
        inv_rms_ptr,
        dout_ptr,
        norm_w_ptr,
        e_sorted_ptr,
        w_sorted_ptr,
        dy_raw_ptr,
        drw_ptr,
        H,
        stride_yr,
        stride_dr,
        stride_nw,
        stride_dyr,
        IN_DTYPE_CODE: tl.constexpr,
        NEED_DX: tl.constexpr,
        NEED_DRW: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        e = tl.load(e_sorted_ptr + row).to(tl.int64)
        inv_rms = tl.load(inv_rms_ptr + row).to(tl.float32)
        rw = tl.load(w_sorted_ptr + row).to(tl.float32) if NEED_DX else 0.0

        acc_drw = tl.full((), 0.0, tl.float32)
        acc_gn = tl.full((), 0.0, tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h_offs = h0 + tl.arange(0, BLOCK_H)
            mask = h_offs < H
            r = tl.load(y_raw_ptr + row * stride_yr + h_offs, mask=mask, other=0.0).to(tl.float32)
            dout = tl.load(dout_ptr + row * stride_dr + h_offs, mask=mask, other=0.0).to(tl.float32)
            gamma = tl.load(norm_w_ptr + e * stride_nw + h_offs, mask=mask, other=0.0).to(tl.float32)
            n = r * inv_rms
            if NEED_DRW:
                y_f = n * gamma
                if IN_DTYPE_CODE == 1:
                    y_q = y_f.to(tl.bfloat16).to(tl.float32)
                elif IN_DTYPE_CODE == 2:
                    y_q = y_f.to(tl.float16).to(tl.float32)
                else:
                    y_q = y_f
                acc_drw = acc_drw + tl.sum(dout * y_q, axis=0)
            if NEED_DX:
                g = (dout * rw) * gamma
                acc_gn = acc_gn + tl.sum(g * n, axis=0)

        if NEED_DRW:
            tl.store(drw_ptr + row, acc_drw)
        if NEED_DX:
            mean_gn = acc_gn / H
            for h0 in range(0, H, BLOCK_H):
                h_offs = h0 + tl.arange(0, BLOCK_H)
                mask = h_offs < H
                r = tl.load(y_raw_ptr + row * stride_yr + h_offs, mask=mask, other=0.0).to(tl.float32)
                dout = tl.load(dout_ptr + row * stride_dr + h_offs, mask=mask, other=0.0).to(tl.float32)
                gamma = tl.load(norm_w_ptr + e * stride_nw + h_offs, mask=mask, other=0.0).to(tl.float32)
                n = r * inv_rms
                g = (dout * rw) * gamma
                dy_raw = inv_rms * (g - n * mean_gn)
                tl.store(dy_raw_ptr + row * stride_dyr + h_offs, dy_raw.to(dy_raw_ptr.dtype.element_ty), mask=mask)


def _e2m1_table(device: torch.device) -> torch.Tensor:
    tbl = _E2M1_CACHE.get(device)
    if tbl is None:
        mag = torch.tensor(quant_experts.E2M1, dtype=torch.float32, device=device)
        tbl = torch.cat([mag, -mag])
        _E2M1_CACHE[device] = tbl
    return tbl


def _dequant_gather_mxfp4(packed: torch.Tensor, scale: torch.Tensor,
                          e_ids: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    if scale.dtype != torch.uint8:
        raise ValueError(f"ergo_quant: MXFP4 scale must be uint8 E8M0, got {scale.dtype}")
    C = e_ids.shape[0]
    _, N, K_half = packed.shape
    K_scale = scale.shape[2]
    if K_scale <= 0 or K_half % K_scale != 0:
        raise ValueError(f"ergo_quant: incompatible MXFP4 shapes packed={tuple(packed.shape)} scale={tuple(scale.shape)}")
    group_bytes = K_half // K_scale
    with torch.cuda.device(packed.device):
        out = torch.empty((C, N, K_half * 2), dtype=out_dtype, device=packed.device)
        if C == 0 or N == 0 or K_half == 0:  # no expert to gather: nothing to launch
            return out
        BLOCK_ROWS = 8
        BLOCK_BYTES = 512
        is_pow2_g = (group_bytes & (group_bytes - 1)) == 0
        dedup_scale = is_pow2_g and (BLOCK_BYTES % group_bytes == 0)
        if not dedup_scale:
            BLOCK_BYTES = 128
        grid = (C, (N + BLOCK_ROWS - 1) // BLOCK_ROWS, (K_half + BLOCK_BYTES - 1) // BLOCK_BYTES)
        _mxfp4_dequant_gather_kernel[grid](
            packed, scale, e_ids, out, N, K_half, K_scale,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_BYTES=BLOCK_BYTES,
            GROUP_BYTES=group_bytes,
            DEDUP_SCALE=dedup_scale,
        )
    return out


def _can_use_fused_grouped_mm(x: torch.Tensor, weight: torch.Tensor,
                              scale: torch.Tensor, e_ids: torch.Tensor) -> bool:
    if os.environ.get("SPELLBREAKER_DISABLE_FUSED_MOE_MM", "") == "1":
        return False
    if not (_HAS_TRITON and x.is_cuda and weight.is_cuda and scale.is_cuda and e_ids.is_cuda):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16):
        return False
    if x.shape[0] == 0 or e_ids.shape[0] == 0 or scale.dtype != torch.uint8:
        return False
    if weight.dtype == torch.uint8:
        k_half = weight.shape[2]
        k_scale = scale.shape[2]
        if k_scale <= 0 or k_half % k_scale != 0:
            return False
        gb = k_half // k_scale
        return gb > 0 and (gb & (gb - 1)) == 0 and (32 % gb == 0)
    if weight.dtype == torch.float8_e4m3fn:
        return scale.shape[2] > 0 and weight.shape[2] == scale.shape[2] * quant_experts.MXFP8_BLOCK
    return False


def _fused_grouped_linear_ergo(x_chunk: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                               e_ids: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor,
                               max_m: int) -> torch.Tensor:
    if weight.dtype == torch.float8_e4m3fn:
        return quant_kernels._fused_grouped_linear_quant(
            x_chunk, weight, scale, None, e_ids, starts, ends, max_m,
        )
    C = e_ids.shape[0]
    M, K = x_chunk.shape
    _, N, K_half = weight.shape
    K_scale = scale.shape[2]
    group_bytes = K_half // K_scale
    x_c = x_chunk.contiguous()
    with torch.cuda.device(x_c.device):
        out = torch.empty((M, N), dtype=x_c.dtype, device=x_c.device)
        if M == 0 or C == 0 or max_m <= 0:
            return out
        BLOCK_M = 16 if max_m <= 16 else (32 if max_m <= 32 else 64)
        BLOCK_N, BLOCK_K = 64, 64
        max_m_tiles = (max_m + BLOCK_M - 1) // BLOCK_M
        grid = (C, max_m_tiles, (N + BLOCK_N - 1) // BLOCK_N)
        _mxfp4_grouped_mm_fwd_kernel[grid](
            x_c, weight, scale, e_ids, starts, ends, out,
            N, K, K_half, K_scale,
            x_c.stride(0), x_c.stride(1), out.stride(0), out.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, GROUP_BYTES=group_bytes,
        )
    return out


def _fused_grouped_matmul_ergo(dy_chunk: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                               e_ids: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor,
                               max_m: int) -> torch.Tensor:
    if weight.dtype == torch.float8_e4m3fn:
        return quant_kernels._fused_grouped_matmul_quant(
            dy_chunk, weight, scale, None, e_ids, starts, ends, max_m,
        )
    C = e_ids.shape[0]
    M, N = dy_chunk.shape
    _, _, K_half = weight.shape
    K = K_half * 2
    K_scale = scale.shape[2]
    group_bytes = K_half // K_scale
    dy_c = dy_chunk.contiguous()
    with torch.cuda.device(dy_c.device):
        dx = torch.empty((M, K), dtype=dy_c.dtype, device=dy_c.device)
        if M == 0 or C == 0 or max_m <= 0:
            return dx
        BLOCK_M = 16 if max_m <= 16 else (32 if max_m <= 32 else 64)
        BLOCK_N, BLOCK_K = 64, 64
        max_m_tiles = (max_m + BLOCK_M - 1) // BLOCK_M
        grid = (C, max_m_tiles, (K + BLOCK_K - 1) // BLOCK_K)
        _mxfp4_grouped_mm_bwd_kernel[grid](
            dy_c, weight, scale, e_ids, starts, ends, dx,
            N, K, K_half, K_scale,
            dy_c.stride(0), dy_c.stride(1), dx.stride(0), dx.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, GROUP_BYTES=group_bytes,
        )
    return dx


def _relu_sq_fwd(u: torch.Tensor) -> torch.Tensor:
    if _HAS_TRITON and u.is_cuda and u.numel() > 0:
        u_c = u.contiguous()
        out = torch.empty_like(u_c)
        n = u_c.numel()
        BLOCK = 1024
        with torch.cuda.device(u_c.device):
            _relu_sq_fwd_kernel[((n + BLOCK - 1) // BLOCK,)](u_c, out, n, BLOCK=BLOCK)
        return out
    return F.relu(u).pow(2)


def _relu_sq_bwd(dact: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    if _HAS_TRITON and dact.is_cuda and u.is_cuda and u.numel() > 0:
        da_c = dact.contiguous()
        u_c = u.contiguous()
        du = torch.empty_like(u_c)
        n = u_c.numel()
        BLOCK = 1024
        with torch.cuda.device(u_c.device):
            _relu_sq_bwd_kernel[((n + BLOCK - 1) // BLOCK,)](da_c, u_c, du, n, BLOCK=BLOCK)
        return du
    return (dact.float() * (2.0 * F.relu(u.float()))).to(u.dtype)


def _dtype_code(dt: torch.dtype) -> int:
    if dt == torch.bfloat16:
        return 1
    if dt == torch.float16:
        return 2
    return 0


def _post_expert_rmsnorm_fwd(
    y_raw: torch.Tensor,
    post_norm_w: torch.Tensor,
    e_sorted_c: torch.Tensor,
    w_sorted_c: torch.Tensor,
    eps: float,
    in_dtype: torch.dtype,
    save_inv_rms: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    M, H = y_raw.shape
    if _HAS_TRITON and y_raw.is_cuda and post_norm_w.is_cuda and M > 0:
        yr_c = y_raw.contiguous()
        nw_c = post_norm_w.contiguous()
        es_c = e_sorted_c.contiguous()
        ws_c = w_sorted_c.contiguous()
        with torch.cuda.device(yr_c.device):
            out_c = torch.empty((M, H), dtype=torch.float32, device=yr_c.device)
            inv_rms = torch.empty((M, 1), dtype=torch.float32, device=yr_c.device) if save_inv_rms else None
            BLOCK_H = min(4096, triton.next_power_of_2(max(64, H)))
            _post_expert_rmsnorm_fwd_kernel[(M,)](
                yr_c, nw_c, es_c, ws_c, out_c,
                inv_rms if inv_rms is not None else out_c,
                H, yr_c.stride(0), nw_c.stride(0), out_c.stride(0),
                float(eps),
                IN_DTYPE_CODE=_dtype_code(in_dtype),
                SAVE_INV_RMS=save_inv_rms,
                BLOCK_H=BLOCK_H,
            )
        return out_c, inv_rms
    r = y_raw.float()
    inv_rms_c = torch.rsqrt(r.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = r * inv_rms_c
    gamma = post_norm_w[e_sorted_c].float()
    y = (normed * gamma).to(in_dtype)
    out_c = y.float() * w_sorted_c[:, None]
    return out_c, (inv_rms_c if save_inv_rms else None)


def _post_expert_rmsnorm_bwd(
    y_raw: torch.Tensor,
    inv_rms_c: torch.Tensor,
    dout_c: torch.Tensor,
    post_norm_w: torch.Tensor,
    e_sorted_c: torch.Tensor,
    w_sorted_c: torch.Tensor | None,
    in_dtype: torch.dtype,
    need_dx: bool,
    need_drw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    M, H = y_raw.shape
    if _HAS_TRITON and y_raw.is_cuda and post_norm_w.is_cuda and M > 0:
        yr_c = y_raw.contiguous()
        ir_c = inv_rms_c.contiguous()
        do_c = dout_c.contiguous()
        nw_c = post_norm_w.contiguous()
        es_c = e_sorted_c.contiguous()
        ws_c = w_sorted_c.contiguous() if w_sorted_c is not None else ir_c
        with torch.cuda.device(yr_c.device):
            dy_raw = torch.empty((M, H), dtype=in_dtype, device=yr_c.device) if need_dx else None
            drw_c = torch.empty((M,), dtype=torch.float32, device=yr_c.device) if need_drw else None
            BLOCK_H = min(4096, triton.next_power_of_2(max(64, H)))
            _post_expert_rmsnorm_bwd_kernel[(M,)](
                yr_c, ir_c, do_c, nw_c, es_c, ws_c,
                dy_raw if dy_raw is not None else yr_c,
                drw_c if drw_c is not None else ir_c,
                H, yr_c.stride(0), do_c.stride(0), nw_c.stride(0),
                dy_raw.stride(0) if dy_raw is not None else yr_c.stride(0),
                IN_DTYPE_CODE=_dtype_code(in_dtype),
                NEED_DX=need_dx,
                NEED_DRW=need_drw,
                BLOCK_H=BLOCK_H,
            )
        return dy_raw, drw_c
    r = y_raw.float()
    n = r * inv_rms_c
    gamma = post_norm_w[e_sorted_c].float()
    drw_c = None
    if need_drw:
        y_c = (n * gamma).to(in_dtype)
        drw_c = (dout_c * y_c.float()).sum(dim=-1)
    dy_raw = None
    if need_dx:
        assert w_sorted_c is not None
        g = (dout_c * w_sorted_c[:, None]) * gamma
        dy_raw = (inv_rms_c * (g - n * (g * n).mean(dim=-1, keepdim=True))).to(in_dtype)
    return dy_raw, drw_c


def _dequant_gather(weight: torch.Tensor, scale: torch.Tensor,
                    e_ids: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Gather experts `e_ids` and dequantize OCP MXFP4 (`uint8`) or MXFP8 (`float8_e4m3fn`)
    into `[C, out_features, in_features]` in `out_dtype`."""
    if weight.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError(
            f"ergo_quant: expected uint8 MXFP4 or float8_e4m3fn MXFP8 expert weight, got {weight.dtype}"
        )
    if scale.dtype != torch.uint8:
        raise ValueError(f"ergo_quant: expert scale must be uint8 E8M0, got {scale.dtype}")
    if e_ids.shape[0] == 0:  # no expert to gather: no kernel launch on an empty grid
        width = weight.shape[-1] * (2 if weight.dtype == torch.uint8 else 1)
        return torch.empty((0, weight.shape[1], width), dtype=out_dtype, device=weight.device)
    if _HAS_TRITON and weight.is_cuda:
        if weight.dtype == torch.uint8:
            return _dequant_gather_mxfp4(weight, scale, e_ids, out_dtype)
        if scale.shape[-1] <= 0 or weight.shape[-1] != scale.shape[-1] * quant_experts.MXFP8_BLOCK:
            raise ValueError(
                f"ergo_quant: CUDA MXFP8 kernel requires block size {quant_experts.MXFP8_BLOCK}, "
                f"got weight={tuple(weight.shape)} scale={tuple(scale.shape)}"
            )
        return quant_kernels._dequant_gather_mxfp8(weight, scale, e_ids, out_dtype)
    idx = e_ids.long()
    if weight.dtype == torch.uint8:
        b = weight[idx]
        s = scale[idx]
        codes = torch.stack([b & 0xF, b >> 4], dim=-1).flatten(-2).long()
        vals = _e2m1_table(weight.device)[codes]
        n_groups = s.shape[-1]
        if n_groups <= 0 or vals.shape[-1] % n_groups != 0:
            raise ValueError(f"ergo_quant: incompatible MXFP4 shapes weight={tuple(weight.shape)} scale={tuple(scale.shape)}")
        group_sz = vals.shape[-1] // n_groups
        exp = torch.exp2(s.to(torch.float32) - 127.0)
        return (vals.unflatten(-1, (n_groups, group_sz)) * exp.unsqueeze(-1)).flatten(-2).to(out_dtype)
    s = scale[idx]
    n_groups = s.shape[-1]
    if n_groups <= 0 or weight.shape[-1] % n_groups != 0:
        raise ValueError(f"ergo_quant: incompatible MXFP8 shapes weight={tuple(weight.shape)} scale={tuple(scale.shape)}")
    group_sz = weight.shape[-1] // n_groups
    exp = torch.exp2(s.to(torch.float32) - 127.0).unsqueeze(-1)
    return (weight[idx].to(torch.float32).unflatten(-1, (n_groups, group_sz)) * exp).flatten(-2).to(out_dtype)


_CHUNK_CACHE: dict[torch.device, int] = {}


def _ergo_dequant_chunk(dev: torch.device) -> int:
    """Choose active-expert dequant chunk size for Ergo's `[4096, 8192]` / `[8192, 4096]`
    experts (64 MiB BF16 per expert per projection), cached once per device from total VRAM
    (avoiding per-layer `mem_get_info` overhead and caching-allocator throttling)."""
    if dev.type != "cuda":
        return 8
    cached = _CHUNK_CACHE.get(dev)
    if cached is not None:
        return cached
    chunk = 4
    try:
        total_b = torch.cuda.get_device_properties(dev).total_memory
        if total_b >= 160 * (1024**3):  # B200 / B300: 2 GiB of BF16 scratch per projection
            chunk = 32
        elif total_b >= 70 * (1024**3):  # H100 / H200 / A100-80G
            chunk = 16
    except Exception:
        pass
    _CHUNK_CACHE[dev] = chunk
    return chunk


class _FrozenErgoExpertsFn(torch.autograd.Function):
    """Exact forward & backward across a frozen quantized Ergo MoE layer in ONE autograd node:

      u = F.linear(x, W_up[e])
      act = ReLU(u)^2
      y_raw = F.linear(act, W_down[e])
      y = (RMSNorm(y_raw.float(), eps) * post_norm_w[e]).to(x.dtype)
      out[t] = sum_k y[t, k] * top_k_weights[t, k]

    Uses fused Triton grouped W4A16/W8A16 GEMM (no BF16 weight scratch in HBM), fused
    ReLU² & Post-Expert RMSNorm (indexing `post_norm_w[e]` directly and saving `[off, 1]`
    `inv_rms`), chunk-by-chunk `index_add_` (no full-layer `out_sorted`/`dx_sorted`), and
    `int16` argsort + GPU-built `all_e_ids`/`all_starts`/`all_ends`.
    """

    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor,
                up_proj: torch.Tensor, up_scale: torch.Tensor,
                down_proj: torch.Tensor, down_scale: torch.Tensor,
                post_norm_w: torch.Tensor, num_experts: int, eps: float):
        need_dx = bool(ctx.needs_input_grad[0])
        need_drw = bool(ctx.needs_input_grad[2])
        dev = hidden_states.device
        in_dtype = hidden_states.dtype
        H = hidden_states.shape[-1]
        I = up_proj.shape[1]
        chunk_sz = _ergo_dequant_chunk(dev)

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

            e_sorted = flat_e[order[:off]].long()
            x_sorted = hidden_states[tok_sorted[:off]]
            w_sorted = top_k_weights.reshape(-1)[order[:off]].float()
            final_hidden = torch.zeros_like(hidden_states, dtype=torch.float32)

            save_bwd = (need_dx or need_drw) and off > 0
            u_sorted = torch.empty((off, I), dtype=in_dtype, device=dev) if (need_dx and off > 0) else None
            y_raw_sorted = torch.empty((off, H), dtype=in_dtype, device=dev) if save_bwd else None
            inv_rms_sorted = torch.empty((off, 1), dtype=torch.float32, device=dev) if save_bwd else None

            use_fused_up = _can_use_fused_grouped_mm(x_sorted, up_proj, up_scale, all_e_ids)
            use_fused_down = _can_use_fused_grouped_mm(x_sorted, down_proj, down_scale, all_e_ids)

            for s in range(0, len(active), chunk_sz):
                chunk = active[s : s + chunk_sz]
                c0, c1 = chunk[0][1], chunk[-1][2]
                e_ids = all_e_ids[s : s + len(chunk)]
                starts_c = all_starts[s : s + len(chunk)] - c0
                offs = all_ends[s : s + len(chunk)] - c0
                max_m = max(s1 - s0 for _, s0, s1 in chunk)

                if use_fused_up:
                    u = _fused_grouped_linear_ergo(x_sorted[c0:c1], up_proj, up_scale, e_ids, starts_c, offs, max_m)
                else:
                    w_up_c = _dequant_gather(up_proj, up_scale, e_ids, in_dtype)
                    u = quant_kernels._grouped_linear(x_sorted[c0:c1], w_up_c, chunk, offs)
                    del w_up_c
                if u_sorted is not None:
                    u_sorted[c0:c1] = u
                act = _relu_sq_fwd(u)
                del u

                if use_fused_down:
                    y_raw = _fused_grouped_linear_ergo(act, down_proj, down_scale, e_ids, starts_c, offs, max_m)
                else:
                    w_down_c = _dequant_gather(down_proj, down_scale, e_ids, in_dtype)
                    y_raw = quant_kernels._grouped_linear(act, w_down_c, chunk, offs)
                    del w_down_c
                del act
                if y_raw_sorted is not None:
                    y_raw_sorted[c0:c1] = y_raw

                out_c, inv_rms_c = _post_expert_rmsnorm_fwd(
                    y_raw, post_norm_w, e_sorted[c0:c1], w_sorted[c0:c1], eps, in_dtype, save_inv_rms=save_bwd,
                )
                if inv_rms_sorted is not None and inv_rms_c is not None:
                    inv_rms_sorted[c0:c1] = inv_rms_c
                final_hidden.index_add_(0, tok_sorted[c0:c1], out_c)
                del y_raw, out_c, inv_rms_c

        ctx.active = active
        ctx.off = off
        ctx.eps = float(eps)
        ctx.has_u = u_sorted is not None
        ctx.has_y_raw = y_raw_sorted is not None
        ctx.x_shape, ctx.in_dtype, ctx.dev = tuple(hidden_states.shape), in_dtype, dev
        ctx.rw_shape, ctx.rw_dtype, ctx.rw_dev = tuple(top_k_weights.shape), top_k_weights.dtype, top_k_weights.device
        ctx.has_rw = need_dx
        if need_dx or need_drw:
            saved = [
                order, tok_sorted, e_sorted,
                up_proj, up_scale, down_proj, down_scale, post_norm_w, all_e_ids, all_starts, all_ends,
            ]
            if need_dx:
                saved.append(top_k_weights)
            if u_sorted is not None:
                saved.append(u_sorted)
            if y_raw_sorted is not None:
                assert inv_rms_sorted is not None
                saved.extend([y_raw_sorted, inv_rms_sorted])
            ctx.save_for_backward(*saved)
        return final_hidden.to(in_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dx = bool(ctx.needs_input_grad[0])
        need_drw = bool(ctx.needs_input_grad[2])
        if not (need_dx or need_drw):
            return (None,) * 10

        saved = ctx.saved_tensors
        (
            order, tok_sorted, e_sorted,
            up_proj, up_scale, down_proj, down_scale, post_norm_w, all_e_ids, all_starts, all_ends,
        ) = saved[:11]
        pos = 11
        top_k_weights = saved[pos] if ctx.has_rw else None
        if ctx.has_rw:
            pos += 1
        u_sorted = saved[pos] if ctx.has_u else None
        if ctx.has_u:
            pos += 1
        if ctx.has_y_raw:
            y_raw_sorted, inv_rms_sorted = saved[pos], saved[pos + 1]
        else:
            y_raw_sorted, inv_rms_sorted = None, None

        active = ctx.active
        off = ctx.off
        in_dtype = ctx.in_dtype
        dev = ctx.dev
        chunk_sz = _ergo_dequant_chunk(dev)

        with torch.no_grad():
            grad_rw_flat = (
                torch.zeros(math.prod(ctx.rw_shape), dtype=torch.float32, device=ctx.rw_dev)
                if need_drw else None
            )
            grad_x_f = torch.zeros(ctx.x_shape, dtype=torch.float32, device=dev) if need_dx else None

            if off > 0:
                assert y_raw_sorted is not None and inv_rms_sorted is not None
                if need_dx:
                    assert u_sorted is not None
                w_sorted = top_k_weights.reshape(-1)[order[:off]].float() if top_k_weights is not None else None
                use_fused_down = need_dx and _can_use_fused_grouped_mm(y_raw_sorted, down_proj, down_scale, all_e_ids)
                use_fused_up = need_dx and _can_use_fused_grouped_mm(y_raw_sorted, up_proj, up_scale, all_e_ids)

                for s in range(0, len(active), chunk_sz):
                    chunk = active[s : s + chunk_sz]
                    c0, c1 = chunk[0][1], chunk[-1][2]
                    e_ids = all_e_ids[s : s + len(chunk)]
                    starts_c = all_starts[s : s + len(chunk)] - c0
                    offs = all_ends[s : s + len(chunk)] - c0
                    max_m = max(s1 - s0 for _, s0, s1 in chunk)

                    dout_c = grad_out[tok_sorted[c0:c1]].float()
                    dy_raw, drw_c = _post_expert_rmsnorm_bwd(
                        y_raw_sorted[c0:c1],
                        inv_rms_sorted[c0:c1],
                        dout_c,
                        post_norm_w,
                        e_sorted[c0:c1],
                        w_sorted[c0:c1] if w_sorted is not None else None,
                        in_dtype,
                        need_dx=need_dx,
                        need_drw=need_drw,
                    )
                    del dout_c

                    if need_drw:
                        assert grad_rw_flat is not None and drw_c is not None
                        grad_rw_flat[order[c0:c1]] = drw_c.to(grad_rw_flat.device)
                        del drw_c

                    if need_dx:
                        assert dy_raw is not None and u_sorted is not None and grad_x_f is not None
                        if use_fused_down:
                            dact = _fused_grouped_matmul_ergo(dy_raw, down_proj, down_scale, e_ids, starts_c, offs, max_m)
                        else:
                            w_down_c = _dequant_gather(down_proj, down_scale, e_ids, in_dtype)
                            dact = quant_kernels._grouped_matmul(dy_raw, w_down_c, chunk, offs)
                            del w_down_c
                        del dy_raw

                        du = _relu_sq_bwd(dact, u_sorted[c0:c1])
                        del dact

                        if use_fused_up:
                            dx_c = _fused_grouped_matmul_ergo(du, up_proj, up_scale, e_ids, starts_c, offs, max_m)
                        else:
                            w_up_c = _dequant_gather(up_proj, up_scale, e_ids, in_dtype)
                            dx_c = quant_kernels._grouped_matmul(du, w_up_c, chunk, offs)
                            del w_up_c
                        grad_x_f.index_add_(0, tok_sorted[c0:c1], dx_c.float())
                        del du, dx_c

            grad_rw = (
                grad_rw_flat.view(ctx.rw_shape).to(ctx.rw_dtype)
                if grad_rw_flat is not None else None
            )
            grad_x = grad_x_f.to(in_dtype) if grad_x_f is not None else None

        return (grad_x, None, grad_rw, None, None, None, None, None, None, None)


class FrozenQuantizedErgoExperts(nn.Module):
    """Drop-in replacement for `ErgoExperts` holding frozen native MXFP4 or MXFP8 3D expert
    tensors (`up_proj`, `up_proj_scale`, `down_proj`, `down_proj_scale`) and the frozen FP32
    per-expert `post_expert_norm`."""

    def __init__(self, num_experts: int, post_expert_norm: nn.Module, eps: float = 1e-12):
        super().__init__()
        self.num_experts = int(num_experts)
        self.post_expert_norm = post_expert_norm
        self.eps = float(getattr(post_expert_norm, "eps", eps))
        self.register_buffer("up_proj", None, persistent=True)
        self.register_buffer("up_proj_scale", None, persistent=True)
        self.register_buffer("down_proj", None, persistent=True)
        self.register_buffer("down_proj_scale", None, persistent=True)

    def load_quant_buffer(self, name: str, tensor: torch.Tensor) -> None:
        self.register_buffer(name, tensor.contiguous(), persistent=True)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
        return _FrozenErgoExpertsFn.apply(
            hidden_states,
            top_k_index,
            top_k_weights,
            self.up_proj,
            self.up_proj_scale,
            self.down_proj,
            self.down_proj_scale,
            self.post_expert_norm.weight,
            self.num_experts,
            self.eps,
        )


# Exact checkpoint-to-HF key mapping mirroring transformers' `conversion_mapping.py` `"ergo"`.
_ERGO_QUANT_EXPERT_RE = re.compile(
    r"^layers\.(\d+)\.feed_forward\.(up_proj|up_proj_scale|down_proj|down_proj_scale)$"
)
_ERGO_TRANSPOSE_KEYS = re.compile(
    r"^layers\.\d+\.feed_forward\.(?:gate_kernel|shared_up_proj|shared_down_proj)$"
)
_ERGO_RENAMES: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"^tok_embeddings\."), "model.embed_tokens."),
    (re.compile(r"^norm\."), "model.norm."),
    (re.compile(r"^output\."), "lm_head."),
    (re.compile(r"^layers\."), "model.layers."),
    (re.compile(r"\.attention_norm\."), ".input_layernorm."),
    (re.compile(r"\.post_attention_norm\."), ".post_attention_layernorm."),
    (re.compile(r"\.ffn_norm\."), ".pre_feedforward_layernorm."),
    (re.compile(r"\.post_ffn_norm\."), ".post_feedforward_layernorm."),
    (re.compile(r"\.post_attention_residual\.scale$"), ".attention_residual_gate.weight"),
    (re.compile(r"\.post_ffn_residual\.scale$"), ".feedforward_residual_gate.weight"),
    (re.compile(r"\.attention\.wqkv\."), ".self_attn.qkv_proj."),
    (re.compile(r"\.attention\.wo\."), ".self_attn.o_proj."),
    (re.compile(r"\.attention\.q_norm\."), ".self_attn.q_norm."),
    (re.compile(r"\.attention\.k_norm\."), ".self_attn.k_norm."),
    (re.compile(r"\.feed_forward\.up\."), ".mlp.up_proj."),
    (re.compile(r"\.feed_forward\.down\."), ".mlp.down_proj."),
    (re.compile(r"\.feed_forward\.gate_kernel$"), ".mlp.gate.linear.weight"),
    (re.compile(r"\.feed_forward\.router_bias$"), ".mlp.gate.e_score_correction_bias"),
    (re.compile(r"\.feed_forward\.expert_output_norm\.scale$"), ".mlp.experts.post_expert_norm.weight"),
    (re.compile(r"\.feed_forward\.shared_up_proj$"), ".mlp.shared_experts.up_proj.weight"),
    (re.compile(r"\.feed_forward\.shared_down_proj$"), ".mlp.shared_experts.down_proj.weight"),
    (re.compile(r"\.feed_forward\.shared_expert_output_norm\.scale$"), ".mlp.shared_experts.norm.weight"),
)


def remap_ergo_key(src_key: str) -> tuple[str, bool]:
    """Map an Ergo release safetensors tensor key to `(hf_state_dict_key, needs_transpose)`."""
    needs_transpose = bool(_ERGO_TRANSPOSE_KEYS.match(src_key))
    k = src_key
    for rx, repl in _ERGO_RENAMES:
        k = rx.sub(repl, k)
    return k, needs_transpose


def is_quantized_ergo_release(model_path: str) -> bool:
    """Whether `model_path` is a local native MXFP4 or MXFP8 Amazon Ergo checkpoint."""
    p = Path(model_path)
    cfg_p = p / "config.json"
    if not cfg_p.is_file():
        return False
    cfg = json.loads(cfg_p.read_text())
    if (cfg.get("model_type") or "") != "ergo":
        return False
    qcfg = cfg.get("quantization_config") or {}
    method = str(qcfg.get("quant_method") or "").lower()
    if method not in ("mxfp4", "mxfp8"):
        return False
    # The native layout, not just a config that names the method: the release's expert scale
    # tensors (`layers.N.feed_forward.up_proj_scale`). An Ergo checkpoint saved by transformers
    # (HF key names, experts in BF16) goes to the ordinary loader.
    try:
        idx_p = p / "model.safetensors.index.json"
        if idx_p.is_file():
            keys = json.loads(idx_p.read_text()).get("weight_map") or {}
        elif (p / "model.safetensors").is_file():
            _, keys = read_safetensors_header(p / "model.safetensors")
        else:
            return False
    except (OSError, ValueError):
        return False
    return any(_ERGO_QUANT_EXPERT_RE.match(k) and k.endswith("_scale") for k in keys)


def _prepare_tensor(model: nn.Module, key: str, tensor: torch.Tensor, *,
                    force_fp32: bool = False) -> tuple[nn.Module, str, bool, torch.Tensor]:
    """Find where `key` goes in `model`, check the shape and cast `tensor` to the dtype the
    model holds there: `(module, leaf, is a parameter, tensor)` for `_assign_tensor`.

    Reads the model without changing it, so shard-loading threads run it (and its multi-GB
    casts, `tok_embeddings.weight` for one) side by side, outside the lock that guards the
    assignment.
    """
    parts = key.split(".")
    mod = model
    for p in parts[:-1]:
        mod = getattr(mod, p)
    leaf = parts[-1]
    if leaf in mod._parameters:
        orig, is_param = mod._parameters[leaf], True
    elif leaf in mod._buffers:
        orig, is_param = mod._buffers[leaf], False
    else:
        raise KeyError(f"ergo_quant: unexpected target key {key}")
    if orig is not None:
        if tuple(tensor.shape) != tuple(orig.shape):
            raise ValueError(
                f"ergo_quant: shape mismatch for {key}: checkpoint {tuple(tensor.shape)} != model {tuple(orig.shape)}"
            )
        tensor = tensor.to(torch.float32 if force_fp32 else orig.dtype)
    return mod, leaf, is_param, tensor


def _assign_tensor(mod: nn.Module, leaf: str, is_param: bool, tensor: torch.Tensor) -> None:
    if is_param:
        mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    else:
        mod._buffers[leaf] = tensor


def _set_param_or_buffer(model: nn.Module, key: str, tensor: torch.Tensor, *, force_fp32: bool = False) -> None:
    _assign_tensor(*_prepare_tensor(model, key, tensor, force_fp32=force_fp32))


def _validate_expert_specs(
    l_idx: int,
    up_dtype: str,
    down_dtype: str,
    up_s_dtype: str,
    down_s_dtype: str,
    up_shape: tuple[int, ...],
    down_shape: tuple[int, ...],
    up_s_shape: tuple[int, ...],
    down_s_shape: tuple[int, ...],
    E: int,
    H: int,
    I: int,
) -> None:
    if up_dtype != down_dtype or up_dtype not in ("U8", "F8_E4M3"):
        raise ValueError(
            f"ergo_quant: layer {l_idx} unsupported expert dtypes up={up_dtype} down={down_dtype}"
        )
    if up_s_dtype != "U8" or down_s_dtype != "U8":
        raise ValueError(
            f"ergo_quant: layer {l_idx} expert scales must be uint8 E8M0, got up={up_s_dtype} down={down_s_dtype}"
        )
    pack = 2 if up_dtype == "U8" else 1
    if H % pack != 0 or I % pack != 0:  # MXFP4 packs two values a byte: an odd width has no layout
        raise ValueError(
            f"ergo_quant: layer {l_idx} hidden_size={H} and moe_intermediate_size={I} must be "
            f"multiples of {pack} for {up_dtype} experts"
        )
    want_up = (E, I, H // pack)
    want_down = (E, H, I // pack)
    if up_shape != want_up:
        raise ValueError(f"ergo_quant: layer {l_idx} up_proj shape {up_shape} != {want_up}")
    if down_shape != want_down:
        raise ValueError(f"ergo_quant: layer {l_idx} down_proj shape {down_shape} != {want_down}")
    if len(up_s_shape) != 3 or up_s_shape[:2] != (E, I) or up_s_shape[2] <= 0 or (H // pack) % up_s_shape[2] != 0:
        raise ValueError(f"ergo_quant: layer {l_idx} invalid up_proj_scale shape {up_s_shape}")
    if len(down_s_shape) != 3 or down_s_shape[:2] != (E, H) or down_s_shape[2] <= 0 or (I // pack) % down_s_shape[2] != 0:
        raise ValueError(f"ergo_quant: layer {l_idx} invalid down_proj_scale shape {down_s_shape}")
    if up_dtype == "F8_E4M3":
        if H != up_s_shape[2] * quant_experts.MXFP8_BLOCK or I != down_s_shape[2] * quant_experts.MXFP8_BLOCK:
            raise ValueError(
                f"ergo_quant: layer {l_idx} MXFP8 requires block size {quant_experts.MXFP8_BLOCK}, "
                f"got up_scale={up_s_shape} down_scale={down_s_shape}"
            )


def _precheck_quant_expert_headers(src: Path, shards: list[str], moe_layers: list[int], config) -> None:
    """Fast safetensors header-only pre-check failing in milliseconds before loading 626 GB."""
    if not moe_layers:
        return
    meta_by_layer: dict[int, dict[str, tuple[str, tuple[int, ...]]]] = {i: {} for i in moe_layers}
    for shard in shards:
        _, hdr = read_safetensors_header(src / shard)
        for k, info in hdr.items():
            em = _ERGO_QUANT_EXPERT_RE.match(k)
            if em:
                l_idx, bname = int(em.group(1)), em.group(2)
                if l_idx in meta_by_layer:
                    meta_by_layer[l_idx][bname] = (str(info["dtype"]), tuple(int(x) for x in info["shape"]))
    E, H, I = int(config.num_experts), int(config.hidden_size), int(config.moe_intermediate_size)
    for l_idx in moe_layers:
        layer_meta = meta_by_layer[l_idx]
        for bname in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale"):
            if bname not in layer_meta:
                raise RuntimeError(f"ergo_quant: layer {l_idx} missing quantized expert buffer {bname!r}")
        _validate_expert_specs(
            l_idx,
            layer_meta["up_proj"][0], layer_meta["down_proj"][0],
            layer_meta["up_proj_scale"][0], layer_meta["down_proj_scale"][0],
            layer_meta["up_proj"][1], layer_meta["down_proj"][1],
            layer_meta["up_proj_scale"][1], layer_meta["down_proj_scale"][1],
            E, H, I,
        )


def _validate_quant_experts(model: nn.Module, config) -> None:
    """Verify every MoE layer loaded all 4 quantized expert buffers with exact shapes and uint8 scales."""
    dtype_map = {torch.uint8: "U8", torch.float8_e4m3fn: "F8_E4M3"}
    E = int(config.num_experts)
    H = int(config.hidden_size)
    I = int(config.moe_intermediate_size)
    for l_idx, layer in enumerate(model.model.layers):
        experts = getattr(layer.mlp, "experts", None)
        if not isinstance(experts, FrozenQuantizedErgoExperts):
            continue
        for bname in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale"):
            buf = getattr(experts, bname, None)
            if buf is None or buf.device.type == "meta":
                raise RuntimeError(f"ergo_quant: layer {l_idx} missing quantized expert buffer {bname!r}")
        up, up_s, down, down_s = experts.up_proj, experts.up_proj_scale, experts.down_proj, experts.down_proj_scale
        _validate_expert_specs(
            l_idx,
            dtype_map.get(up.dtype, str(up.dtype)), dtype_map.get(down.dtype, str(down.dtype)),
            dtype_map.get(up_s.dtype, str(up_s.dtype)), dtype_map.get(down_s.dtype, str(down_s.dtype)),
            tuple(up.shape), tuple(down.shape), tuple(up_s.shape), tuple(down_s.shape),
            E, H, I,
        )


# Relative VRAM of what a device holds, for spreading layers over several: an MoE layer's 256
# quantized experts dwarf the one dense layer; the FP32 embeddings sit on the first device and
# the LM head with its 262k-vocabulary logits on the last, which keeps headroom for them. The
# embeddings (262,144 x 8,192 in FP32: 8.6 GiB) are nearly a whole MXFP4 MoE layer (9.7 GiB).
_PLACE_DENSE_LAYER, _PLACE_MOE_LAYER, _PLACE_EMBED, _PLACE_HEAD = 1.0, 10.0, 8.5, 8.0


def _place_layers(is_moe: list[bool], n_devices: int) -> list[int]:
    """Device index per layer, in order: the layers laid out between the embeddings and the
    head by weight, cut into `n_devices` equal shares; a layer goes where its middle falls."""
    if n_devices <= 1 or not is_moe:
        return [0] * len(is_moe)
    weights = [_PLACE_MOE_LAYER if moe else _PLACE_DENSE_LAYER for moe in is_moe]
    share = (_PLACE_EMBED + sum(weights) + _PLACE_HEAD) / n_devices
    placed, start = [], _PLACE_EMBED
    for w in weights:
        placed.append(min(n_devices - 1, int((start + w / 2) / share)))
        start += w
    return placed


def load_quantized_ergo_for_training(model_path: str, dtype: torch.dtype = torch.bfloat16,
                                     devices: list[str] | None = None) -> nn.Module:
    """Load an `Amazon-FMR/Ergo` (MXFP4) or `Amazon-FMR/Ergo-mxfp8` (MXFP8) checkpoint with
    frozen quantized 3D experts and BF16 attention projections ready for LoRA training."""
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    t0 = time.time()
    src = Path(model_path)
    config = AutoConfig.from_pretrained(model_path)
    qcfg = getattr(config, "quantization_config", None) or {}
    # a dict from config.json, or a quantization config object transformers built from it
    method = qcfg.get("quant_method") if isinstance(qcfg, dict) else getattr(qcfg, "quant_method", None)
    method = str(getattr(method, "value", method) or "mxfp4").lower()
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")
    config.use_cache = False

    if devices is None:
        n_gpu = torch.cuda.device_count()
        devs = [torch.device(f"cuda:{i}") for i in range(n_gpu)] if n_gpu > 0 else [torch.device("cpu")]
    else:
        devs = [torch.device(d) for d in devices]

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)

    is_moe = [hasattr(layer.mlp, "experts") for layer in model.model.layers]
    layer_devices = [devs[i] for i in _place_layers(is_moe, len(devs))]
    embed_device = devs[0]
    head_device = devs[-1]

    # Replace every sparse MoE layer's BF16 `ErgoExperts` with `FrozenQuantizedErgoExperts`.
    moe_layers: list[int] = []
    for l_idx, layer in enumerate(model.model.layers):
        if hasattr(layer.mlp, "experts"):
            orig_experts = layer.mlp.experts
            layer.mlp.experts = FrozenQuantizedErgoExperts(
                orig_experts.num_experts, orig_experts.post_expert_norm, eps=config.rms_norm_eps,
            )
            moe_layers.append(l_idx)

    def _target_dev_for(key: str) -> torch.device:
        m = re.match(r"^model\.layers\.(\d+)\.", key)
        if m:
            return layer_devices[int(m.group(1))]
        if key.startswith(("lm_head.", "model.norm.")):
            return head_device
        return embed_device

    idx_file = src / "model.safetensors.index.json"
    weight_map: dict[str, str] | None = None
    if idx_file.exists():
        weight_map = json.loads(idx_file.read_text())["weight_map"]
        shards = sorted(set(weight_map.values()))
    elif (src / "model.safetensors").is_file():
        shards = ["model.safetensors"]
    else:
        shards = sorted(p.name for p in src.glob("*.safetensors") if p.name != "mtp.safetensors")

    _precheck_quant_expert_headers(src, shards, moe_layers, config)

    # `norm` in the model's own list already covers every norm, the shared expert's included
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
            em = _ERGO_QUANT_EXPERT_RE.match(src_key)
            if em:
                target_devs.add(layer_devices[int(em.group(1))])
            else:
                dst_key, _ = remap_ergo_key(src_key)
                target_devs.add(_target_dev_for(dst_key))
        return str(next(iter(target_devs))) if len(target_devs) == 1 else "cpu"

    loaded_keys: set[str] = set()
    n_expert_bufs = 0
    model_lock = threading.Lock()

    def _load_one_shard(shard: str) -> int:
        local_expert_bufs = 0
        open_dev = _shard_open_dev(shard)
        with safe_open(str(src / shard), framework="pt", device=open_dev) as f:
            for src_key in f.keys():
                em = _ERGO_QUANT_EXPERT_RE.match(src_key)
                if em:
                    l_idx, buf_name = int(em.group(1)), em.group(2)
                    t = f.get_tensor(src_key)
                    t_dev = layer_devices[l_idx]
                    if t.device != t_dev:
                        t = t.to(t_dev, non_blocking=(t_dev.type == "cuda"))
                    with model_lock:
                        model.model.layers[l_idx].mlp.experts.load_quant_buffer(buf_name, t)
                    local_expert_bufs += 1
                    continue
                dst_key, needs_transpose = remap_ergo_key(src_key)
                t = f.get_tensor(src_key)
                dev = _target_dev_for(dst_key)
                if t.device != dev:
                    t = t.to(dev, non_blocking=(dev.type == "cuda"))
                if needs_transpose:
                    t = t.transpose(0, 1).contiguous()
                # the cast (multi-GB for the embeddings) stays outside the lock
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

    # Materialize computed non-persistent buffers (`rotary_emb`, `qk_scale`).
    rotary = getattr(model.model, "rotary_emb", None)
    if rotary is not None and hasattr(rotary, "rope_type"):
        for layer_type, rope_type in rotary.rope_type.items():
            rope_init_fn = (
                rotary.compute_default_rope_parameters
                if rope_type == "default"
                else ROPE_INIT_FUNCTIONS[rope_type]
            )
            inv_freq, attention_scaling = rope_init_fn(rotary.config, device=embed_device, layer_type=layer_type)
            rotary._buffers[f"{layer_type}_inv_freq"] = inv_freq.to(embed_device)
            rotary._buffers[f"{layer_type}_original_inv_freq"] = inv_freq.to(embed_device).clone()
            # what `ErgoRotaryEmbedding.forward` scales cos/sin by: kept with the inv_freq it came with
            setattr(rotary, f"{layer_type}_attention_scaling", attention_scaling)

    unexpected_meta_bufs: list[str] = []
    for mod_name, mod in model.named_modules():
        for b_name, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type == "meta":
                dev = _target_dev_for(f"{mod_name}.{b_name}")
                if b_name == "qk_scale" and getattr(config, "global_attention_scale", None) is not None:
                    mod._buffers[b_name] = torch.tensor(
                        float(config.global_attention_scale) ** 0.5, dtype=buf.dtype, device=dev,
                    )
                else:
                    unexpected_meta_bufs.append(f"{mod_name}.{b_name}")

    if unexpected_meta_bufs:
        raise RuntimeError(
            f"ergo_quant: {len(unexpected_meta_bufs)} buffers left on meta device (first: {unexpected_meta_bufs[:5]})"
        )

    meta_params = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if meta_params:
        raise RuntimeError(f"ergo_quant: {len(meta_params)} parameters left on meta device (first: {meta_params[:5]})")

    _validate_quant_experts(model, config)

    quant_experts._install_cross_gpu_hooks(
        model, model.model.layers, layer_devices, head_device, embed_device=embed_device,
    )
    model.eval()
    model.config.use_cache = False

    mem_s = ""
    if torch.cuda.is_available():
        mem_s = " | VRAM: " + ", ".join(
            f"gpu{i}={torch.cuda.memory_allocated(i) / 2**30:.1f}GiB" for i in range(torch.cuda.device_count())
        )
    print(
        f"[distill/ergo_quant] Loaded native {method.upper()} {model_path} ({type(model).__name__}, "
        f"{len(loaded_keys)} dense tensors + {n_expert_bufs} frozen quant expert buffers across "
        f"{len(devs)} device(s)) in {time.time() - t0:.1f}s{mem_s}",
        flush=True,
    )
    return model


is_quantized_release = is_quantized_ergo_release
load_quantized_for_training = load_quantized_ergo_for_training
