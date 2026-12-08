# SPDX-License-Identifier: MIT
"""Shared quantized MoE Triton kernels and grouped GEMM primitives.

Used by both `inkling2_quant.py` (NVFP4/MXFP8) and `ergo_quant.py` (MXFP4/MXFP8)
so model-specific frozen-quantized trainers stay independent of one another.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from .quant_experts import E2M1, MXFP8_BLOCK, NVFP4_BLOCK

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
    def _nvfp4_dequant_gather_kernel(
        packed_ptr,
        scale_ptr,
        factor_ptr,
        e_ids_ptr,
        out_ptr,
        N,
        K_half,
        K_scale,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
    ):
        c = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1)
        kb = tl.program_id(2)
        e = tl.load(e_ids_ptr + c).to(tl.int64)
        factor = tl.load(factor_ptr + e)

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

        # NVFP4 uses block size 16 = 8 packed bytes per FP8 scale -> 1 scale load per group.
        N_GROUPS_TILE: tl.constexpr = BLOCK_BYTES // 8
        g_offs = kb * N_GROUPS_TILE + tl.arange(0, N_GROUPS_TILE)
        g_mask = n_mask[:, None] & (g_offs[None, :] < K_scale)
        s = tl.load(scale_ptr + src_rows[:, None] * K_scale + g_offs[None, :], mask=g_mask, other=0.0).to(tl.float32)

        # Strict `(val * s) * factor` order for bit-exact NVFP4 parity.
        lo_s = tl.reshape(
            (tl.reshape(lo_f, [BLOCK_ROWS, N_GROUPS_TILE, 8]) * s[:, :, None]) * factor,
            [BLOCK_ROWS, BLOCK_BYTES],
        )
        hi_s = tl.reshape(
            (tl.reshape(hi_f, [BLOCK_ROWS, N_GROUPS_TILE, 8]) * s[:, :, None]) * factor,
            [BLOCK_ROWS, BLOCK_BYTES],
        )

        out_vec = tl.interleave(lo_s, hi_s)
        out_offs = kb * (2 * BLOCK_BYTES) + tl.arange(0, 2 * BLOCK_BYTES)
        out_mask = n_mask[:, None] & (out_offs[None, :] < (2 * K_half))
        tl.store(
            out_ptr + dst_rows[:, None] * (2 * K_half) + out_offs[None, :],
            out_vec.to(out_ptr.dtype.element_ty),
            mask=out_mask,
        )

    @triton.jit
    def _mxfp8_dequant_gather_kernel(
        weight_ptr,
        scale_ptr,
        e_ids_ptr,
        out_ptr,
        N,
        K,
        K_scale,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        c = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1)
        kb = tl.program_id(2)
        e = tl.load(e_ids_ptr + c).to(tl.int64)

        n_offs = (pid_n * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)).to(tl.int64)
        n_mask = n_offs < N
        src_rows = e * N + n_offs
        dst_rows = c * N + n_offs

        k_offs = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = n_mask[:, None] & (k_offs[None, :] < K)
        w = tl.load(weight_ptr + src_rows[:, None] * K + k_offs[None, :], mask=k_mask, other=0.0).to(tl.float32)

        # MXFP8 uses block size 32 -> 1 uint8 E8M0 scale load per 32 elements, exact IEEE-754 bit-shift.
        N_GROUPS_TILE: tl.constexpr = BLOCK_K // 32
        g_offs = kb * N_GROUPS_TILE + tl.arange(0, N_GROUPS_TILE)
        g_mask = n_mask[:, None] & (g_offs[None, :] < K_scale)
        s_i32 = tl.load(scale_ptr + src_rows[:, None] * K_scale + g_offs[None, :], mask=g_mask, other=127).to(tl.int32)
        exp_bits = tl.where(s_i32 == 0, 0x00400000, s_i32 << 23)
        exp_f = exp_bits.to(tl.float32, bitcast=True)

        scaled = tl.reshape(
            tl.reshape(w, [BLOCK_ROWS, N_GROUPS_TILE, 32]) * exp_f[:, :, None],
            [BLOCK_ROWS, BLOCK_K],
        )
        tl.store(
            out_ptr + dst_rows[:, None] * K + k_offs[None, :],
            scaled.to(out_ptr.dtype.element_ty),
            mask=k_mask,
        )

    @triton.jit
    def _nvfp4_grouped_mm_fwd_kernel(
        x_ptr,
        packed_ptr,
        scale_ptr,
        factor_ptr,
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
        factor = tl.load(factor_ptr + e)
        m_offs = m0 + tl.arange(0, BLOCK_M)
        m_mask = m_offs < m_end
        n_offs = (pn * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        n_mask = n_offs < N
        src_rows = e * N + n_offs

        BLOCK_BYTES: tl.constexpr = BLOCK_K // 2
        N_G: tl.constexpr = BLOCK_BYTES // 8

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

            g_offs = (k0 // 16) + tl.arange(0, N_G)
            g_mask = n_mask[:, None] & (g_offs[None, :] < K_scale)
            s = tl.load(scale_ptr + src_rows[:, None] * K_scale + g_offs[None, :], mask=g_mask, other=0.0).to(tl.float32)
            lo_s = tl.reshape(
                (tl.reshape(lo_f, [BLOCK_N, N_G, 8]) * s[:, :, None]) * factor,
                [BLOCK_N, BLOCK_BYTES],
            )
            hi_s = tl.reshape(
                (tl.reshape(hi_f, [BLOCK_N, N_G, 8]) * s[:, :, None]) * factor,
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
    def _nvfp4_grouped_mm_bwd_kernel(
        dy_ptr,
        packed_ptr,
        scale_ptr,
        factor_ptr,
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
        factor = tl.load(factor_ptr + e)
        m_offs = m0 + tl.arange(0, BLOCK_M)
        m_mask = m_offs < m_end
        k0 = pk * BLOCK_K
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K

        BLOCK_BYTES: tl.constexpr = BLOCK_K // 2
        N_G: tl.constexpr = BLOCK_BYTES // 8
        byte_offs = (k0 // 2) + tl.arange(0, BLOCK_BYTES)
        g_offs = (k0 // 16) + tl.arange(0, N_G)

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
            s = tl.load(scale_ptr + src_rows[:, None] * K_scale + g_offs[None, :], mask=g_mask, other=0.0).to(tl.float32)
            lo_s = tl.reshape(
                (tl.reshape(lo_f, [BLOCK_N, N_G, 8]) * s[:, :, None]) * factor,
                [BLOCK_N, BLOCK_BYTES],
            )
            hi_s = tl.reshape(
                (tl.reshape(hi_f, [BLOCK_N, N_G, 8]) * s[:, :, None]) * factor,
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
    def _mxfp8_grouped_mm_fwd_kernel(
        x_ptr,
        weight_ptr,
        scale_ptr,
        e_ids_ptr,
        starts_ptr,
        ends_ptr,
        out_ptr,
        N,
        K,
        K_scale,
        stride_xm,
        stride_xk,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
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

        N_G: tl.constexpr = BLOCK_K // 32
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K
            x_tile = tl.load(
                x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_f32 = tl.load(
                weight_ptr + src_rows[:, None] * K + k_offs[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            g_offs = (k0 // 32) + tl.arange(0, N_G)
            g_mask = n_mask[:, None] & (g_offs[None, :] < K_scale)
            s_i32 = tl.load(scale_ptr + src_rows[:, None] * K_scale + g_offs[None, :], mask=g_mask, other=127).to(tl.int32)
            exp_f = tl.where(s_i32 == 0, 0x00400000, s_i32 << 23).to(tl.float32, bitcast=True)
            w_s = tl.reshape(
                tl.reshape(w_f32, [BLOCK_N, N_G, 32]) * exp_f[:, :, None],
                [BLOCK_N, BLOCK_K],
            )
            w_s = tl.where(n_mask[:, None] & k_mask[None, :], w_s, 0.0)
            acc = tl.dot(x_tile, tl.trans(w_s.to(x_tile.dtype)), acc)

        tl.store(
            out_ptr + m_offs[:, None] * stride_om + n_offs[None, :] * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _mxfp8_grouped_mm_bwd_kernel(
        dy_ptr,
        weight_ptr,
        scale_ptr,
        e_ids_ptr,
        starts_ptr,
        ends_ptr,
        dx_ptr,
        N,
        K,
        K_scale,
        stride_dym,
        stride_dyn,
        stride_dxm,
        stride_dxk,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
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

        N_G: tl.constexpr = BLOCK_K // 32
        g_offs = (k0 // 32) + tl.arange(0, N_G)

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
            w_f32 = tl.load(
                weight_ptr + src_rows[:, None] * K + k_offs[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            g_mask = n_mask[:, None] & (g_offs[None, :] < K_scale)
            s_i32 = tl.load(scale_ptr + src_rows[:, None] * K_scale + g_offs[None, :], mask=g_mask, other=127).to(tl.int32)
            exp_f = tl.where(s_i32 == 0, 0x00400000, s_i32 << 23).to(tl.float32, bitcast=True)
            w_s = tl.reshape(
                tl.reshape(w_f32, [BLOCK_N, N_G, 32]) * exp_f[:, :, None],
                [BLOCK_N, BLOCK_K],
            )
            w_s = tl.where(n_mask[:, None] & k_mask[None, :], w_s, 0.0)
            acc = tl.dot(dy_tile, w_s.to(dy_tile.dtype), acc)

        tl.store(
            dx_ptr + m_offs[:, None] * stride_dxm + k_offs[None, :] * stride_dxk,
            acc.to(dx_ptr.dtype.element_ty),
            mask=m_mask[:, None] & k_mask[None, :],
        )


def _e2m1_table(device: torch.device) -> torch.Tensor:
    tbl = _E2M1_CACHE.get(device)
    if tbl is None:
        mag = torch.tensor(E2M1, dtype=torch.float32, device=device)
        tbl = torch.cat([mag, -mag])
        _E2M1_CACHE[device] = tbl
    return tbl


def dequant_chunk_nvfp4(packed: torch.Tensor, scale: torch.Tensor,
                        amax: torch.Tensor, denom: torch.Tensor,
                        out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dequantize a chunk of NVFP4 experts `[C, N, K/2]` -> `out_dtype [C, N, K]`."""
    if _HAS_TRITON and packed.is_cuda:
        e_ids = torch.arange(packed.shape[0], dtype=torch.int32, device=packed.device)
        factor = (amax.float() / denom.float().squeeze()).contiguous()
        return _dequant_gather_nvfp4(packed, scale, factor, e_ids, out_dtype)
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2).long()
    vals = _e2m1_table(packed.device)[codes].unflatten(-1, (-1, NVFP4_BLOCK))
    vals = vals * scale.float().unsqueeze(-1)
    factor = (amax.float() / denom.float().squeeze()).view(-1, 1, 1)
    return (vals.flatten(-2) * factor).to(out_dtype)


def dequant_chunk_mxfp8(weight: torch.Tensor, scale: torch.Tensor,
                        out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dequantize a chunk of MXFP8 experts `[C, N, K]` -> `out_dtype [C, N, K]`."""
    if _HAS_TRITON and weight.is_cuda:
        e_ids = torch.arange(weight.shape[0], dtype=torch.int32, device=weight.device)
        return _dequant_gather_mxfp8(weight, scale, e_ids, out_dtype)
    exp = torch.exp2(scale.float() - 127.0).unsqueeze(-1)
    return (weight.float().unflatten(-1, (-1, MXFP8_BLOCK)) * exp).flatten(-2).to(out_dtype)


def _dequant_gather_nvfp4(packed: torch.Tensor, scale: torch.Tensor, factor: torch.Tensor,
                          e_ids: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    C = e_ids.shape[0]
    _, N, K_half = packed.shape
    K_scale = scale.shape[2]
    with torch.cuda.device(packed.device):
        out = torch.empty((C, N, K_half * 2), dtype=out_dtype, device=packed.device)
        if C == 0 or N == 0 or K_half == 0:
            return out
        BLOCK_ROWS = 8
        BLOCK_BYTES = 512
        grid = (C, (N + BLOCK_ROWS - 1) // BLOCK_ROWS, (K_half + BLOCK_BYTES - 1) // BLOCK_BYTES)
        _nvfp4_dequant_gather_kernel[grid](
            packed, scale, factor, e_ids, out, N, K_half, K_scale,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_BYTES=BLOCK_BYTES,
        )
    return out


def _dequant_gather_mxfp8(weight: torch.Tensor, scale: torch.Tensor,
                          e_ids: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    C = e_ids.shape[0]
    _, N, K = weight.shape
    K_scale = scale.shape[2]
    with torch.cuda.device(weight.device):
        out = torch.empty((C, N, K), dtype=out_dtype, device=weight.device)
        if C == 0 or N == 0 or K == 0:
            return out
        BLOCK_ROWS = 8
        BLOCK_K = 512
        grid = (C, (N + BLOCK_ROWS - 1) // BLOCK_ROWS, (K + BLOCK_K - 1) // BLOCK_K)
        _mxfp8_dequant_gather_kernel[grid](
            weight, scale, e_ids, out, N, K, K_scale,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_K=BLOCK_K,
        )
    return out


def _can_use_fused_grouped_mm(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                              factor: torch.Tensor | None, e_ids: torch.Tensor) -> bool:
    if os.environ.get("SPELLBREAKER_DISABLE_FUSED_MOE_MM", "") == "1":
        return False
    if not (_HAS_TRITON and x.is_cuda and weight.is_cuda and scale.is_cuda and e_ids.is_cuda):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16):
        return False
    if x.shape[0] == 0 or e_ids.shape[0] == 0:
        return False
    if weight.dtype == torch.uint8:
        return factor is not None and factor.is_cuda and scale.shape[-1] * 8 == weight.shape[-1]
    if weight.dtype == torch.float8_e4m3fn:
        return scale.dtype == torch.uint8 and scale.shape[-1] * MXFP8_BLOCK == weight.shape[-1]
    return False


def _fused_grouped_linear_quant(x_chunk: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                                factor: torch.Tensor | None, e_ids: torch.Tensor,
                                starts: torch.Tensor, ends: torch.Tensor, max_m: int) -> torch.Tensor:
    """Fused on-the-fly dequant + grouped GEMM forward: `[M, K] x [E, N, K]^T -> [M, N]`."""
    C = e_ids.shape[0]
    M, K = x_chunk.shape
    N = weight.shape[1]
    x_c = x_chunk.contiguous()
    with torch.cuda.device(x_c.device):
        out = torch.empty((M, N), dtype=x_c.dtype, device=x_c.device)
        if M == 0 or C == 0 or max_m <= 0:
            return out
        BLOCK_M = 16 if max_m <= 16 else (32 if max_m <= 32 else 64)
        BLOCK_N, BLOCK_K = 64, 64
        max_m_tiles = (max_m + BLOCK_M - 1) // BLOCK_M
        grid = (C, max_m_tiles, (N + BLOCK_N - 1) // BLOCK_N)
        if weight.dtype == torch.uint8:
            assert factor is not None
            _nvfp4_grouped_mm_fwd_kernel[grid](
                x_c, weight, scale, factor, e_ids, starts, ends, out,
                N, K, weight.shape[2], scale.shape[2],
                x_c.stride(0), x_c.stride(1), out.stride(0), out.stride(1),
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            )
        else:
            _mxfp8_grouped_mm_fwd_kernel[grid](
                x_c, weight, scale, e_ids, starts, ends, out,
                N, K, scale.shape[2],
                x_c.stride(0), x_c.stride(1), out.stride(0), out.stride(1),
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            )
    return out


def _fused_grouped_matmul_quant(dy_chunk: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                                factor: torch.Tensor | None, e_ids: torch.Tensor,
                                starts: torch.Tensor, ends: torch.Tensor, max_m: int) -> torch.Tensor:
    """Fused on-the-fly dequant + grouped GEMM backward: `[M, N] x [E, N, K] -> [M, K]`."""
    C = e_ids.shape[0]
    M, N = dy_chunk.shape
    K = weight.shape[2] * (2 if weight.dtype == torch.uint8 else 1)
    dy_c = dy_chunk.contiguous()
    with torch.cuda.device(dy_c.device):
        dx = torch.empty((M, K), dtype=dy_c.dtype, device=dy_c.device)
        if M == 0 or C == 0 or max_m <= 0:
            return dx
        BLOCK_M = 16 if max_m <= 16 else (32 if max_m <= 32 else 64)
        BLOCK_N, BLOCK_K = 64, 64
        max_m_tiles = (max_m + BLOCK_M - 1) // BLOCK_M
        grid = (C, max_m_tiles, (K + BLOCK_K - 1) // BLOCK_K)
        if weight.dtype == torch.uint8:
            assert factor is not None
            _nvfp4_grouped_mm_bwd_kernel[grid](
                dy_c, weight, scale, factor, e_ids, starts, ends, dx,
                N, K, weight.shape[2], scale.shape[2],
                dy_c.stride(0), dy_c.stride(1), dx.stride(0), dx.stride(1),
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            )
        else:
            _mxfp8_grouped_mm_bwd_kernel[grid](
                dy_c, weight, scale, e_ids, starts, ends, dx,
                N, K, scale.shape[2],
                dy_c.stride(0), dy_c.stride(1), dx.stride(0), dx.stride(1),
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            )
    return dx


def _dequant_gather(weight: torch.Tensor, scale: torch.Tensor,
                    factor: torch.Tensor | None, e_ids: torch.Tensor,
                    out_dtype: torch.dtype) -> torch.Tensor:
    if _HAS_TRITON and weight.is_cuda:
        if weight.dtype == torch.uint8:
            assert factor is not None
            return _dequant_gather_nvfp4(weight, scale, factor, e_ids, out_dtype)
        if weight.dtype == torch.float8_e4m3fn:
            return _dequant_gather_mxfp8(weight, scale, e_ids, out_dtype)
        return weight[e_ids.long()].to(out_dtype)
    idx = e_ids.long()
    if weight.dtype == torch.uint8:
        assert factor is not None
        codes = torch.stack([weight[idx] & 0xF, weight[idx] >> 4], dim=-1).flatten(-2).long()
        vals = _e2m1_table(weight.device)[codes].unflatten(-1, (-1, NVFP4_BLOCK))
        vals = vals * scale[idx].float().unsqueeze(-1)
        return (vals.flatten(-2) * factor[idx].view(-1, 1, 1)).to(out_dtype)
    if weight.dtype == torch.float8_e4m3fn:
        exp = torch.exp2(scale[idx].float() - 127.0).unsqueeze(-1)
        return (weight[idx].float().unflatten(-1, (-1, MXFP8_BLOCK)) * exp).flatten(-2).to(out_dtype)
    return weight[idx].to(out_dtype)


def _can_use_grouped_mm(a: torch.Tensor, w: torch.Tensor) -> bool:
    """Whether `torch._grouped_mm` supports `(a, w)` on CUDA (16-byte stride alignment)."""
    if not (hasattr(torch, "_grouped_mm") and a.is_cuda and w.is_cuda):
        return False
    if a.dtype not in (torch.bfloat16, torch.float16) or w.dtype != a.dtype:
        return False
    if a.shape[0] <= 0 or w.shape[0] <= 0:
        return False
    es = a.element_size()
    return (a.shape[-1] * es) % 16 == 0 and (w.shape[1] * es) % 16 == 0 and (w.shape[2] * es) % 16 == 0


def _grouped_linear(x_chunk: torch.Tensor, w_c: torch.Tensor,
                    chunk: list[tuple[int, int, int]], offs: torch.Tensor | None) -> torch.Tensor:
    """Compute per-expert `F.linear(x_e, w_e)` across all experts in a chunk (`[M, K]` x `[C, N, K]` -> `[M, N]`)."""
    if offs is not None and _can_use_grouped_mm(x_chunk, w_c):
        with torch.cuda.device(x_chunk.device):
            return torch._grouped_mm(x_chunk.contiguous(), w_c.transpose(-2, -1), offs=offs)
    out = torch.empty((x_chunk.shape[0], w_c.shape[1]), dtype=x_chunk.dtype, device=x_chunk.device)
    base = chunk[0][1]
    for local_i, (_e, s0, s1) in enumerate(chunk):
        out[s0 - base : s1 - base] = F.linear(x_chunk[s0 - base : s1 - base], w_c[local_i])
    return out


def _grouped_matmul(dy_chunk: torch.Tensor, w_c: torch.Tensor,
                    chunk: list[tuple[int, int, int]], offs: torch.Tensor | None) -> torch.Tensor:
    """Compute per-expert `dy_e @ w_e` across all experts in a chunk (`[M, N]` x `[C, N, K]` -> `[M, K]`)."""
    if offs is not None and _can_use_grouped_mm(dy_chunk, w_c):
        with torch.cuda.device(dy_chunk.device):
            return torch._grouped_mm(dy_chunk.contiguous(), w_c, offs=offs)
    out = torch.empty((dy_chunk.shape[0], w_c.shape[2]), dtype=dy_chunk.dtype, device=dy_chunk.device)
    base = chunk[0][1]
    for local_i, (_e, s0, s1) in enumerate(chunk):
        out[s0 - base : s1 - base] = torch.matmul(dy_chunk[s0 - base : s1 - base], w_c[local_i])
    return out
