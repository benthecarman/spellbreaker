# SPDX-License-Identifier: MIT
"""Shared quantized MoE Triton kernels, format primitives, and grouped GEMM dispatchers.

Single source of truth for NVFP4, OCP MXFP4, and OCP MXFP8 frozen-expert kernels across
all model-specific quantized trainers (`inkling2_quant`, `ergo_quant`, `deepseek_v41_quant`,
`nemochonk_quant`) and generic HF quantized loaders (`quant_experts`), keeping all
model-specific trainers decoupled from one another.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
NVFP4_BLOCK = 16
MXFP8_BLOCK = 32

_FMT_NVFP4 = 0
_FMT_MXFP4 = 1
_FMT_MXFP8 = 2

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
    def _unpack_e2m1_nibble(nib):
        """Decode a 4-bit E2M1 code (sign + 2-bit exp + 1-bit mantissa) to exact FP32."""
        e = (nib >> 1) & 3
        m = nib & 1
        bits = ((nib & 8) << 28) | tl.where(
            e != 0,
            ((e + 126) << 23) | (m << 22),
            tl.where(m != 0, 0x3F000000, 0),
        )
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _e8m0_to_fp32(s_i32):
        """Exact IEEE-754 FP32 `2^(s - 127)` for E8M0 `s in 0..254` (s == 0 -> subnormal 2^-127)."""
        return tl.where(s_i32 == 0, 0x00400000, s_i32 << 23).to(tl.float32, bitcast=True)

    @triton.jit
    def _load_dequant_tile(
        weight_ptr,
        scale_ptr,
        factor,
        src_rows,
        n_mask,
        k0,
        k_offs,
        k_mask,
        K_packed,
        K_scale,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        FMT: tl.constexpr,
        GROUP_BYTES: tl.constexpr,
    ):
        """Load and dequantize one `[BLOCK_N, BLOCK_K]` weight tile in FP32 for NVFP4/MXFP4/MXFP8."""
        if FMT == 2:
            # MXFP8: float8_e4m3fn weight + uint8 E8M0 scale (block size 32).
            N_G_FP8: tl.constexpr = BLOCK_K // 32
            w_f32 = tl.load(
                weight_ptr + src_rows[:, None] * K_packed + k_offs[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            g_offs = (k0 // 32) + tl.arange(0, N_G_FP8)
            g_mask = n_mask[:, None] & (g_offs[None, :] < K_scale)
            s_i32 = tl.load(
                scale_ptr + src_rows[:, None] * K_scale + g_offs[None, :],
                mask=g_mask,
                other=127,
            ).to(tl.int32)
            exp_f = _e8m0_to_fp32(s_i32)
            w_s = tl.reshape(
                tl.reshape(w_f32, [BLOCK_N, N_G_FP8, 32]) * exp_f[:, :, None],
                [BLOCK_N, BLOCK_K],
            )
            return tl.where(n_mask[:, None] & k_mask[None, :], w_s, 0.0)
        else:
            # Packed E2M1 FP4 (NVFP4: FMT == 0, GROUP_BYTES == 8; MXFP4: FMT == 1, E8M0 scales).
            BLOCK_BYTES: tl.constexpr = BLOCK_K // 2
            N_G_FP4: tl.constexpr = BLOCK_BYTES // GROUP_BYTES
            byte_offs = (k0 // 2) + tl.arange(0, BLOCK_BYTES)
            b_mask = n_mask[:, None] & (byte_offs[None, :] < K_packed)
            b = tl.load(
                weight_ptr + src_rows[:, None] * K_packed + byte_offs[None, :],
                mask=b_mask,
                other=0,
            ).to(tl.int32)
            lo_f = _unpack_e2m1_nibble(b & 0xF)
            hi_f = _unpack_e2m1_nibble(b >> 4)

            g_offs = (k0 // (2 * GROUP_BYTES)) + tl.arange(0, N_G_FP4)
            g_mask = n_mask[:, None] & (g_offs[None, :] < K_scale)
            if FMT == 0:
                # Strict `(val * s) * factor` order for bit-exact NVFP4 parity.
                s = tl.load(
                    scale_ptr + src_rows[:, None] * K_scale + g_offs[None, :],
                    mask=g_mask,
                    other=0.0,
                ).to(tl.float32)
                lo_s = tl.reshape(
                    (tl.reshape(lo_f, [BLOCK_N, N_G_FP4, GROUP_BYTES]) * s[:, :, None]) * factor,
                    [BLOCK_N, BLOCK_BYTES],
                )
                hi_s = tl.reshape(
                    (tl.reshape(hi_f, [BLOCK_N, N_G_FP4, GROUP_BYTES]) * s[:, :, None]) * factor,
                    [BLOCK_N, BLOCK_BYTES],
                )
            else:
                s_i32 = tl.load(
                    scale_ptr + src_rows[:, None] * K_scale + g_offs[None, :],
                    mask=g_mask,
                    other=127,
                ).to(tl.int32)
                exp_f = _e8m0_to_fp32(s_i32)
                lo_s = tl.reshape(
                    tl.reshape(lo_f, [BLOCK_N, N_G_FP4, GROUP_BYTES]) * exp_f[:, :, None],
                    [BLOCK_N, BLOCK_BYTES],
                )
                hi_s = tl.reshape(
                    tl.reshape(hi_f, [BLOCK_N, N_G_FP4, GROUP_BYTES]) * exp_f[:, :, None],
                    [BLOCK_N, BLOCK_BYTES],
                )
            return tl.where(n_mask[:, None] & k_mask[None, :], tl.interleave(lo_s, hi_s), 0.0)

    @triton.jit
    def _fp4_dequant_gather_kernel(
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
        GROUP_BYTES: tl.constexpr,
        IS_NVFP4: tl.constexpr,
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
        lo_f = _unpack_e2m1_nibble(b & 0xF)
        hi_f = _unpack_e2m1_nibble(b >> 4)

        if IS_NVFP4:
            factor = tl.load(factor_ptr + e)
            N_GROUPS_TILE: tl.constexpr = BLOCK_BYTES // GROUP_BYTES
            g_offs = kb * N_GROUPS_TILE + tl.arange(0, N_GROUPS_TILE)
            g_mask = n_mask[:, None] & (g_offs[None, :] < K_scale)
            s = tl.load(scale_ptr + src_rows[:, None] * K_scale + g_offs[None, :], mask=g_mask, other=0.0).to(tl.float32)
            # Strict `(val * s) * factor` order for bit-exact NVFP4 parity.
            lo_s = tl.reshape(
                (tl.reshape(lo_f, [BLOCK_ROWS, N_GROUPS_TILE, GROUP_BYTES]) * s[:, :, None]) * factor,
                [BLOCK_ROWS, BLOCK_BYTES],
            )
            hi_s = tl.reshape(
                (tl.reshape(hi_f, [BLOCK_ROWS, N_GROUPS_TILE, GROUP_BYTES]) * s[:, :, None]) * factor,
                [BLOCK_ROWS, BLOCK_BYTES],
            )
        elif DEDUP_SCALE:
            N_GROUPS_TILE: tl.constexpr = BLOCK_BYTES // GROUP_BYTES
            g_offs = kb * N_GROUPS_TILE + tl.arange(0, N_GROUPS_TILE)
            g_mask = n_mask[:, None] & (g_offs[None, :] < K_scale)
            s_i32 = tl.load(
                scale_ptr + src_rows[:, None] * K_scale + g_offs[None, :],
                mask=g_mask,
                other=127,
            ).to(tl.int32)
            exp_f = _e8m0_to_fp32(s_i32)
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
            s_i32 = tl.load(
                scale_ptr + src_rows[:, None] * K_scale + g_idx[None, :],
                mask=b_mask,
                other=127,
            ).to(tl.int32)
            exp_f = _e8m0_to_fp32(s_i32)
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
        exp_f = _e8m0_to_fp32(s_i32)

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
    def _quant_grouped_mm_fwd_kernel(
        x_ptr,
        weight_ptr,
        scale_ptr,
        factor_ptr,
        e_ids_ptr,
        starts_ptr,
        ends_ptr,
        out_ptr,
        N,
        K,
        K_packed,
        K_scale,
        stride_xm,
        stride_xk,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        FMT: tl.constexpr,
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
        factor = tl.load(factor_ptr + e) if FMT == 0 else 1.0
        m_offs = m0 + tl.arange(0, BLOCK_M)
        m_mask = m_offs < m_end
        n_offs = (pn * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        n_mask = n_offs < N
        src_rows = e * N + n_offs

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K
            x_tile = tl.load(
                x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_f32 = _load_dequant_tile(
                weight_ptr, scale_ptr, factor, src_rows, n_mask, k0, k_offs, k_mask,
                K_packed, K_scale, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, FMT=FMT, GROUP_BYTES=GROUP_BYTES,
            )
            acc = tl.dot(x_tile, tl.trans(w_f32.to(x_tile.dtype)), acc)

        tl.store(
            out_ptr + m_offs[:, None] * stride_om + n_offs[None, :] * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _quant_grouped_mm_bwd_kernel(
        dy_ptr,
        weight_ptr,
        scale_ptr,
        factor_ptr,
        e_ids_ptr,
        starts_ptr,
        ends_ptr,
        dx_ptr,
        N,
        K,
        K_packed,
        K_scale,
        stride_dym,
        stride_dyn,
        stride_dxm,
        stride_dxk,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        FMT: tl.constexpr,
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
        factor = tl.load(factor_ptr + e) if FMT == 0 else 1.0
        m_offs = m0 + tl.arange(0, BLOCK_M)
        m_mask = m_offs < m_end
        k0 = pk * BLOCK_K
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K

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
            w_f32 = _load_dequant_tile(
                weight_ptr, scale_ptr, factor, src_rows, n_mask, k0, k_offs, k_mask,
                K_packed, K_scale, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, FMT=FMT, GROUP_BYTES=GROUP_BYTES,
            )
            acc = tl.dot(dy_tile, w_f32.to(dy_tile.dtype), acc)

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


def e8m0_to_float(scale: torch.Tensor) -> torch.Tensor:
    """Convert `uint8` or `float8_e8m0fnu` E8M0 scale tensor to exact FP32 powers of two."""
    if scale.dtype == torch.uint8:
        s_i32 = scale.to(torch.int32)
        exp_bits = torch.where(s_i32 == 0, torch.full_like(s_i32, 0x00400000), s_i32 << 23)
        return exp_bits.view(torch.float32)
    e8m0_dt = getattr(torch, "float8_e8m0fnu", None)
    if e8m0_dt is not None and scale.dtype == e8m0_dt:
        return scale.float()
    raise TypeError(f"e8m0_to_float expects uint8 or float8_e8m0fnu scale tensor, got {scale.dtype}")


def scale_to_uint8(scale: torch.Tensor) -> torch.Tensor:
    """View `float8_e8m0fnu` or `uint8` E8M0 scale tensor as raw `uint8` without copy."""
    if scale.dtype == torch.uint8:
        return scale
    if scale.element_size() != 1:
        raise ValueError(f"Expected 1-byte E8M0 scale tensor, got dtype={scale.dtype}")
    return scale.contiguous().view(torch.uint8)


def dequant_block_fp8_e8m0(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    block_size: int = 32,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a 2D `[N, K]` block-FP8 (`F8_E4M3` + `F8_E8M0`/`uint8`) tensor."""
    n, k = weight.shape
    s_f = e8m0_to_float(scale)
    s_full = s_f.repeat_interleave(block_size, dim=0)[:n].repeat_interleave(block_size, dim=1)[:, :k]
    return (weight.float() * s_full).to(out_dtype)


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
    exp = e8m0_to_float(scale).unsqueeze(-1)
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
        _fp4_dequant_gather_kernel[grid](
            packed, scale, factor, e_ids, out, N, K_half, K_scale,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_BYTES=BLOCK_BYTES,
            GROUP_BYTES=8,
            IS_NVFP4=True,
            DEDUP_SCALE=True,
        )
    return out


def _dequant_gather_mxfp4(packed: torch.Tensor, scale: torch.Tensor,
                          e_ids: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    if scale.dtype != torch.uint8:
        raise ValueError(f"quant_kernels: MXFP4 scale must be uint8 E8M0, got {scale.dtype}")
    C = e_ids.shape[0]
    _, N, K_half = packed.shape
    K_scale = scale.shape[2]
    if K_scale <= 0 or K_half % K_scale != 0:
        raise ValueError(f"quant_kernels: incompatible MXFP4 shapes packed={tuple(packed.shape)} scale={tuple(scale.shape)}")
    group_bytes = K_half // K_scale
    with torch.cuda.device(packed.device):
        out = torch.empty((C, N, K_half * 2), dtype=out_dtype, device=packed.device)
        if C == 0 or N == 0 or K_half == 0:
            return out
        BLOCK_ROWS = 8
        BLOCK_BYTES = 512
        is_pow2_g = (group_bytes & (group_bytes - 1)) == 0
        dedup_scale = is_pow2_g and (BLOCK_BYTES % group_bytes == 0)
        if not dedup_scale:
            BLOCK_BYTES = 128
        grid = (C, (N + BLOCK_ROWS - 1) // BLOCK_ROWS, (K_half + BLOCK_BYTES - 1) // BLOCK_BYTES)
        _fp4_dequant_gather_kernel[grid](
            packed, scale, scale, e_ids, out, N, K_half, K_scale,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_BYTES=BLOCK_BYTES,
            GROUP_BYTES=group_bytes,
            IS_NVFP4=False,
            DEDUP_SCALE=dedup_scale,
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


def _resolve_quant_fmt(weight: torch.Tensor, scale: torch.Tensor,
                       factor: torch.Tensor | None) -> tuple[int, int]:
    """Return `(FMT, GROUP_BYTES)` for NVFP4, MXFP4, or MXFP8 expert weights."""
    if weight.dtype == torch.uint8:
        if factor is not None:
            return _FMT_NVFP4, 8
        k_half, k_scale = weight.shape[2], scale.shape[2]
        return _FMT_MXFP4, k_half // k_scale
    if weight.dtype == torch.float8_e4m3fn:
        return _FMT_MXFP8, MXFP8_BLOCK  # GROUP_BYTES is ignored for FMT == 2 (fixed 32-elem MXFP8 block)
    raise ValueError(f"quant_kernels: unsupported quantized weight dtype {weight.dtype}")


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
        if factor is not None:
            return factor.is_cuda and scale.shape[-1] * 8 == weight.shape[-1]
        if scale.dtype != torch.uint8:
            return False
        k_half, k_scale = weight.shape[2], scale.shape[2]
        if k_scale <= 0 or k_half % k_scale != 0:
            return False
        gb = k_half // k_scale
        return gb > 0 and (gb & (gb - 1)) == 0 and (32 % gb == 0)
    if weight.dtype == torch.float8_e4m3fn:
        return scale.dtype == torch.uint8 and scale.shape[-1] > 0 and scale.shape[-1] * MXFP8_BLOCK == weight.shape[-1]
    return False


def _fused_grouped_linear_quant(x_chunk: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                                factor: torch.Tensor | None, e_ids: torch.Tensor,
                                starts: torch.Tensor, ends: torch.Tensor, max_m: int) -> torch.Tensor:
    """Fused on-the-fly dequant + grouped GEMM forward: `[M, K] x [E, N, K]^T -> [M, N]`."""
    C = e_ids.shape[0]
    M, K = x_chunk.shape
    N = weight.shape[1]
    fmt, group_bytes = _resolve_quant_fmt(weight, scale, factor)
    x_c = x_chunk.contiguous()
    with torch.cuda.device(x_c.device):
        out = torch.empty((M, N), dtype=x_c.dtype, device=x_c.device)
        if M == 0 or C == 0 or max_m <= 0:
            return out
        BLOCK_M = 16 if max_m <= 16 else (32 if max_m <= 32 else 64)
        BLOCK_N, BLOCK_K = 64, 64
        max_m_tiles = (max_m + BLOCK_M - 1) // BLOCK_M
        grid = (C, max_m_tiles, (N + BLOCK_N - 1) // BLOCK_N)
        _quant_grouped_mm_fwd_kernel[grid](
            x_c, weight, scale, factor if factor is not None else scale,
            e_ids, starts, ends, out,
            N, K, weight.shape[2], scale.shape[2],
            x_c.stride(0), x_c.stride(1), out.stride(0), out.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            FMT=fmt, GROUP_BYTES=group_bytes,
        )
    return out


def _fused_grouped_matmul_quant(dy_chunk: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                                factor: torch.Tensor | None, e_ids: torch.Tensor,
                                starts: torch.Tensor, ends: torch.Tensor, max_m: int) -> torch.Tensor:
    """Fused on-the-fly dequant + grouped GEMM backward: `[M, N] x [E, N, K] -> [M, K]`."""
    C = e_ids.shape[0]
    M, N = dy_chunk.shape
    K = weight.shape[2] * (2 if weight.dtype == torch.uint8 else 1)
    fmt, group_bytes = _resolve_quant_fmt(weight, scale, factor)
    dy_c = dy_chunk.contiguous()
    with torch.cuda.device(dy_c.device):
        dx = torch.empty((M, K), dtype=dy_c.dtype, device=dy_c.device)
        if M == 0 or C == 0 or max_m <= 0:
            return dx
        BLOCK_M = 16 if max_m <= 16 else (32 if max_m <= 32 else 64)
        BLOCK_N, BLOCK_K = 64, 64
        max_m_tiles = (max_m + BLOCK_M - 1) // BLOCK_M
        grid = (C, max_m_tiles, (K + BLOCK_K - 1) // BLOCK_K)
        _quant_grouped_mm_bwd_kernel[grid](
            dy_c, weight, scale, factor if factor is not None else scale,
            e_ids, starts, ends, dx,
            N, K, weight.shape[2], scale.shape[2],
            dy_c.stride(0), dy_c.stride(1), dx.stride(0), dx.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            FMT=fmt, GROUP_BYTES=group_bytes,
        )
    return dx


def _dequant_gather(weight: torch.Tensor, scale: torch.Tensor,
                    factor: torch.Tensor | None, e_ids: torch.Tensor,
                    out_dtype: torch.dtype, *, strict_quant: bool = False) -> torch.Tensor:
    """Gather experts `e_ids` and dequantize NVFP4, MXFP4, or MXFP8 into `[C, N, K]`."""
    if strict_quant and weight.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError(
            f"quant_kernels: expected uint8 MXFP4 or float8_e4m3fn MXFP8 expert weight, got {weight.dtype}"
        )
    if factor is None and weight.dtype in (torch.uint8, torch.float8_e4m3fn) and scale.dtype != torch.uint8:
        raise ValueError(f"quant_kernels: expert scale must be uint8 E8M0, got {scale.dtype}")
    if e_ids.shape[0] == 0:
        width = weight.shape[-1] * (2 if weight.dtype == torch.uint8 else 1)
        return torch.empty((0, weight.shape[1], width), dtype=out_dtype, device=weight.device)
    if _HAS_TRITON and weight.is_cuda:
        if weight.dtype == torch.uint8:
            if factor is not None:
                return _dequant_gather_nvfp4(weight, scale, factor, e_ids, out_dtype)
            return _dequant_gather_mxfp4(weight, scale, e_ids, out_dtype)
        if weight.dtype == torch.float8_e4m3fn:
            if scale.shape[-1] <= 0 or weight.shape[-1] != scale.shape[-1] * MXFP8_BLOCK:
                raise ValueError(
                    f"quant_kernels: CUDA MXFP8 kernel requires block size {MXFP8_BLOCK}, "
                    f"got weight={tuple(weight.shape)} scale={tuple(scale.shape)}"
                )
            return _dequant_gather_mxfp8(weight, scale, e_ids, out_dtype)
        return weight[e_ids.long()].to(out_dtype)

    idx = e_ids.long()
    if weight.dtype == torch.uint8:
        codes = torch.stack([weight[idx] & 0xF, weight[idx] >> 4], dim=-1).flatten(-2).long()
        vals = _e2m1_table(weight.device)[codes]
        if factor is not None:
            vals = vals.unflatten(-1, (-1, NVFP4_BLOCK)) * scale[idx].float().unsqueeze(-1)
            return (vals.flatten(-2) * factor[idx].view(-1, 1, 1)).to(out_dtype)
        s = scale[idx]
        n_groups = s.shape[-1]
        if n_groups <= 0 or vals.shape[-1] % n_groups != 0:
            raise ValueError(
                f"quant_kernels: incompatible MXFP4 shapes weight={tuple(weight.shape)} scale={tuple(scale.shape)}"
            )
        group_sz = vals.shape[-1] // n_groups
        exp = e8m0_to_float(s)
        return (vals.unflatten(-1, (n_groups, group_sz)) * exp.unsqueeze(-1)).flatten(-2).to(out_dtype)
    if weight.dtype == torch.float8_e4m3fn:
        s = scale[idx]
        n_groups = s.shape[-1]
        if n_groups <= 0 or weight.shape[-1] % n_groups != 0:
            raise ValueError(
                f"quant_kernels: incompatible MXFP8 shapes weight={tuple(weight.shape)} scale={tuple(scale.shape)}"
            )
        group_sz = weight.shape[-1] // n_groups
        exp = e8m0_to_float(s).unsqueeze(-1)
        return (weight[idx].to(torch.float32).unflatten(-1, (n_groups, group_sz)) * exp).flatten(-2).to(out_dtype)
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


_TOTAL_VRAM_CHUNK_CACHE: dict[torch.device, int] = {}


def expert_dequant_chunk(dev: torch.device, *, use_cache: bool = True) -> int:
    """Choose active-expert dequant chunk size from total GPU VRAM (cached once per device)."""
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 8
    if use_cache:
        cached = _TOTAL_VRAM_CHUNK_CACHE.get(dev)
        if cached is not None:
            return cached
    chunk = 4
    try:
        total_b = torch.cuda.get_device_properties(dev).total_memory
        if total_b >= 160 * (1024**3):
            chunk = 32
        elif total_b >= 70 * (1024**3):
            chunk = 16
    except Exception:
        pass
    if use_cache:
        _TOTAL_VRAM_CHUNK_CACHE[dev] = chunk
    return chunk
