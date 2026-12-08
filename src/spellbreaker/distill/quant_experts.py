# SPDX-License-Identifier: MIT
"""Generalized frozen-quantized-expert loader for standard HF FP8 and MXFP4 MoE releases.

Complements `inkling2_quant.py` (native NVFP4/MXFP8 Inkling 2 checkpoints) so any giant
block-FP8 (DeepSeek-V3/V4, Qwen3-MoE, GLM-5) or MXFP4 (gpt-oss / OCP MXFP4) MoE model
can train BF16 attention-only LoRA adapters without dequantizing routed experts to BF16:

  - `FrozenBlockFP8Linear`: stores native `float8_e4m3fn` weights and 2D block
    `weight_scale_inv` scales as frozen buffers; dequantizes on-the-fly inside a custom
    `autograd.Function` so peak scratch memory is one linear layer at a time.
  - `FrozenMXFP4Linear`: stores packed E2M1 nibbles (`blocks`, `uint8`) and E8M0 shared
    exponents (`scales`, `uint8`, group 32) as frozen buffers; dequantizes on-the-fly
    inside a custom `autograd.Function`.
  - All quantized expert layers have zero `nn.Parameter`s, while BF16 attention
    projections remain normal `nn.Linear` modules ready for `targets.attach_attention_lora`.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import threading
import time
import weakref
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from . import targets

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
NVFP4_BLOCK = 16
MXFP8_BLOCK = 32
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
    def _block_fp8_dequant_kernel(
        w_ptr,
        s_ptr,
        out_ptr,
        out_f,
        in_f,
        stride_wr,
        stride_wc,
        stride_sr,
        stride_sc,
        stride_or,
        stride_oc,
        BH: tl.constexpr,
        BW: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask = (rm[:, None] < out_f) & (rn[None, :] < in_f)

        w = tl.load(w_ptr + rm[:, None] * stride_wr + rn[None, :] * stride_wc, mask=mask, other=0.0).to(tl.float32)
        if BH >= BLOCK_M and (BH % BLOCK_M == 0) and BW >= BLOCK_N and (BW % BLOCK_N == 0):
            # Entire CTA lies inside one (BH, BW) scale block: 1 scalar scale load per CTA.
            sm = (pid_m * BLOCK_M) // BH
            sn = (pid_n * BLOCK_N) // BW
            s = tl.load(s_ptr + sm.to(tl.int64) * stride_sr + sn.to(tl.int64) * stride_sc).to(tl.float32)
        else:
            sm = rm // BH
            sn = rn // BW
            s = tl.load(s_ptr + sm[:, None] * stride_sr + sn[None, :] * stride_sc, mask=mask, other=1.0).to(tl.float32)
        out = (w * s).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + rm[:, None] * stride_or + rn[None, :] * stride_oc, out, mask=mask)

    @triton.jit
    def _mxfp4_dequant_kernel(
        blocks_ptr,
        scales_ptr,
        out_ptr,
        M,
        K_half,
        n_groups,
        GROUP_BYTES: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
        DEDUP_SCALE: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        kb = tl.program_id(1)
        rows = (pid_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)).to(tl.int64)
        row_mask = rows < M
        byte_offs = kb * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES)
        b_mask = row_mask[:, None] & (byte_offs[None, :] < K_half)

        b = tl.load(blocks_ptr + rows[:, None] * K_half + byte_offs[None, :], mask=b_mask, other=0).to(tl.int32)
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
            g_mask = row_mask[:, None] & (g_offs[None, :] < n_groups)
            s_i32 = tl.load(scales_ptr + rows[:, None] * n_groups + g_offs[None, :], mask=g_mask, other=127).to(tl.int32)
            # Exact IEEE-754 FP32 2^(s - 127): s=0 -> subnormal 2^-127 (0x00400000); s=1..254 -> s << 23.
            exp_bits = tl.where(s_i32 == 0, 0x00400000, s_i32 << 23)
            exp_f = exp_bits.to(tl.float32, bitcast=True)
            lo_scaled = tl.reshape(
                tl.reshape(lo_f, [BLOCK_ROWS, N_GROUPS_TILE, GROUP_BYTES]) * exp_f[:, :, None],
                [BLOCK_ROWS, BLOCK_BYTES],
            )
            hi_scaled = tl.reshape(
                tl.reshape(hi_f, [BLOCK_ROWS, N_GROUPS_TILE, GROUP_BYTES]) * exp_f[:, :, None],
                [BLOCK_ROWS, BLOCK_BYTES],
            )
        else:
            g_idx = byte_offs // GROUP_BYTES
            s_i32 = tl.load(scales_ptr + rows[:, None] * n_groups + g_idx[None, :], mask=b_mask, other=127).to(tl.int32)
            exp_bits = tl.where(s_i32 == 0, 0x00400000, s_i32 << 23)
            exp_f = exp_bits.to(tl.float32, bitcast=True)
            lo_scaled = lo_f * exp_f
            hi_scaled = hi_f * exp_f

        out_vec = tl.interleave(lo_scaled, hi_scaled)
        out_offs = kb * (2 * BLOCK_BYTES) + tl.arange(0, 2 * BLOCK_BYTES)
        out_mask = row_mask[:, None] & (out_offs[None, :] < (2 * K_half))
        tl.store(
            out_ptr + rows[:, None] * (2 * K_half) + out_offs[None, :],
            out_vec.to(out_ptr.dtype.element_ty),
            mask=out_mask,
        )

    @triton.jit
    def _block_fp8_matmul_fwd_kernel(
        x_ptr,
        w_ptr,
        s_ptr,
        bias_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sr,
        stride_sc,
        stride_om,
        stride_on,
        BH: tl.constexpr,
        BW: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        m_offs = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        n_offs = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        m_mask = m_offs < M
        n_mask = n_offs < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_offs = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
            k_mask = k_offs < K
            x_tile = tl.load(
                x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_f32 = tl.load(
                w_ptr + n_offs[:, None] * stride_wn + k_offs[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            if BH >= BLOCK_N and (BH % BLOCK_N == 0) and BW >= BLOCK_K and (BW % BLOCK_K == 0):
                sn = (pid_n * BLOCK_N) // BH
                sk = k0 // BW
                s = tl.load(s_ptr + sn.to(tl.int64) * stride_sr + sk.to(tl.int64) * stride_sc).to(tl.float32)
            else:
                sn = n_offs // BH
                sk = k_offs // BW
                s = tl.load(
                    s_ptr + sn[:, None] * stride_sr + sk[None, :] * stride_sc,
                    mask=n_mask[:, None] & k_mask[None, :],
                    other=1.0,
                ).to(tl.float32)
            w_tile = (w_f32 * s).to(x_tile.dtype)
            acc = tl.dot(x_tile, tl.trans(w_tile), acc)

        if HAS_BIAS:
            b = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
            acc = acc + b[None, :]
        tl.store(
            out_ptr + m_offs[:, None] * stride_om + n_offs[None, :] * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _block_fp8_matmul_bwd_kernel(
        dy_ptr,
        w_ptr,
        s_ptr,
        dx_ptr,
        M,
        N,
        K,
        stride_dym,
        stride_dyn,
        stride_wn,
        stride_wk,
        stride_sr,
        stride_sc,
        stride_dxm,
        stride_dxk,
        BH: tl.constexpr,
        BW: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        m_offs = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        k_offs = (pid_k * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
        m_mask = m_offs < M
        k_mask = k_offs < K

        acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
        for n0 in range(0, N, BLOCK_N):
            n_offs = (n0 + tl.arange(0, BLOCK_N)).to(tl.int64)
            n_mask = n_offs < N
            dy_tile = tl.load(
                dy_ptr + m_offs[:, None] * stride_dym + n_offs[None, :] * stride_dyn,
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            w_f32 = tl.load(
                w_ptr + n_offs[:, None] * stride_wn + k_offs[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            if BH >= BLOCK_N and (BH % BLOCK_N == 0) and BW >= BLOCK_K and (BW % BLOCK_K == 0):
                sn = n0 // BH
                sk = (pid_k * BLOCK_K) // BW
                s = tl.load(s_ptr + sn.to(tl.int64) * stride_sr + sk.to(tl.int64) * stride_sc).to(tl.float32)
            else:
                sn = n_offs // BH
                sk = k_offs // BW
                s = tl.load(
                    s_ptr + sn[:, None] * stride_sr + sk[None, :] * stride_sc,
                    mask=n_mask[:, None] & k_mask[None, :],
                    other=1.0,
                ).to(tl.float32)
            w_tile = (w_f32 * s).to(dy_tile.dtype)
            acc = tl.dot(dy_tile, w_tile, acc)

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


def dequant_block_fp8(weight: torch.Tensor, scale_inv: torch.Tensor,
                      block_size: tuple[int, int] = (128, 128),
                      out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dequantize a 2D block-wise FP8 weight `[out_f, in_f]` using `weight_scale_inv`."""
    ctx = torch.cuda.device(weight.device) if weight.is_cuda else _nullcontext()
    with ctx:
        out_f, in_f = weight.shape
        bh, bw = block_size
        if scale_inv.ndim == 0 or scale_inv.numel() == 1:
            return (weight.to(torch.float32) * scale_inv.to(torch.float32)).to(out_dtype)
        if scale_inv.shape == (out_f, 1) or scale_inv.shape == (out_f,):
            return (weight.to(torch.float32) * scale_inv.to(torch.float32).view(out_f, 1)).to(out_dtype)
        exp_h = (out_f + bh - 1) // bh
        exp_w = (in_f + bw - 1) // bw
        if scale_inv.ndim != 2 or tuple(scale_inv.shape) != (exp_h, exp_w):
            raise ValueError(
                f"dequant_block_fp8: scale_inv shape {tuple(scale_inv.shape)} does not match "
                f"expected block grid ({exp_h}, {exp_w}) for weight {tuple(weight.shape)} "
                f"and block_size={block_size}"
            )
        if _HAS_TRITON and weight.is_cuda and scale_inv.is_cuda and out_f > 0 and in_f > 0:
            out = torch.empty((out_f, in_f), dtype=out_dtype, device=weight.device)
            BLOCK_M = 32 if bh >= 32 else 16
            BLOCK_N = 128 if bw >= 128 else (64 if bw >= 64 else (32 if bw >= 32 else 16))
            grid = ((out_f + BLOCK_M - 1) // BLOCK_M, (in_f + BLOCK_N - 1) // BLOCK_N)
            _block_fp8_dequant_kernel[grid](
                weight, scale_inv, out,
                out_f, in_f,
                weight.stride(0), weight.stride(1),
                scale_inv.stride(0), scale_inv.stride(1),
                out.stride(0), out.stride(1),
                BH=bh, BW=bw,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )
            return out
        # Exact PyTorch fallback on CPU (or when Triton is unavailable).
        w_f = weight.to(torch.float32)
        s = scale_inv.to(torch.float32)
        s_full = s.repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)[:out_f, :in_f]
        return (w_f * s_full).to(out_dtype)


def quantize_block_fp8(weight: torch.Tensor,
                       block_size: tuple[int, int] = (128, 128)) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D float tensor `[out_f, in_f]` to block-wise `float8_e4m3fn` + `scale_inv`."""
    out_f, in_f = weight.shape
    bh, bw = block_size
    pad_h = (bh - out_f % bh) % bh
    pad_w = (bw - in_f % bw) % bw
    w = F.pad(weight.float(), (0, pad_w, 0, pad_h))
    gh, gw = w.shape[0] // bh, w.shape[1] // bw
    blocks = w.view(gh, bh, gw, bw).permute(0, 2, 1, 3)  # [gh, gw, bh, bw]
    amax = blocks.abs().amax(dim=(-2, -1)).clamp_min(1e-12)
    scale_inv = amax / 448.0
    q_blocks = (blocks / scale_inv.unsqueeze(-1).unsqueeze(-1)).clamp(-448.0, 448.0)
    q = q_blocks.permute(0, 2, 1, 3).reshape(gh * bh, gw * bw)[:out_f, :in_f].to(torch.float8_e4m3fn)
    return q.contiguous(), scale_inv.to(torch.float32).contiguous()


def dequant_mxfp4(blocks: torch.Tensor, scales: torch.Tensor,
                  out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dequantize OCP MXFP4 `[..., K // 2]` packed E2M1 `uint8` + E8M0 `uint8` scales (group 32)."""
    ctx = torch.cuda.device(blocks.device) if blocks.is_cuda else _nullcontext()
    with ctx:
        if blocks.ndim < 1 or scales.ndim != blocks.ndim or blocks.shape[:-1] != scales.shape[:-1]:
            raise ValueError(
                f"dequant_mxfp4: leading dims mismatch between blocks {tuple(blocks.shape)} "
                f"and scales {tuple(scales.shape)}"
            )
        k_half = blocks.shape[-1]
        n_groups = scales.shape[-1]
        if n_groups <= 0 or (k_half * 2) % n_groups != 0:
            raise ValueError(
                f"dequant_mxfp4: unpacked width {k_half * 2} is not divisible by n_groups={n_groups}"
            )
        if _HAS_TRITON and blocks.is_cuda and scales.is_cuda and blocks.numel() > 0:
            group_bytes = k_half // n_groups
            if group_bytes > 0 and k_half % n_groups == 0:
                b2d = blocks.contiguous().reshape(-1, k_half)
                s2d = scales.contiguous().reshape(-1, n_groups)
                m = b2d.shape[0]
                out2d = torch.empty((m, k_half * 2), dtype=out_dtype, device=blocks.device)
                BLOCK_ROWS = 8
                BLOCK_BYTES = 512
                is_pow2_g = (group_bytes & (group_bytes - 1)) == 0
                dedup_scale = is_pow2_g and (BLOCK_BYTES % group_bytes == 0)
                if not dedup_scale:
                    BLOCK_BYTES = 128
                grid = ((m + BLOCK_ROWS - 1) // BLOCK_ROWS, (k_half + BLOCK_BYTES - 1) // BLOCK_BYTES)
                _mxfp4_dequant_kernel[grid](
                    b2d, s2d, out2d, m, k_half, n_groups,
                    GROUP_BYTES=group_bytes,
                    BLOCK_ROWS=BLOCK_ROWS,
                    BLOCK_BYTES=BLOCK_BYTES,
                    DEDUP_SCALE=dedup_scale,
                )
                return out2d.reshape(*blocks.shape[:-1], k_half * 2)
        codes = torch.stack([blocks & 0xF, blocks >> 4], dim=-1).flatten(-2).long()
        vals = _e2m1_table(blocks.device)[codes]
        group_sz = vals.shape[-1] // n_groups
        exp = torch.exp2(scales.to(torch.float32) - 127.0)
        return (vals.unflatten(-1, (n_groups, group_sz)) * exp.unsqueeze(-1)).flatten(-2).to(out_dtype)


def quantize_mxfp4(weight: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a float tensor `[..., K]` (K divisible by `group_size`) to MXFP4 `(blocks, scales)`."""
    orig_shape = weight.shape
    k = orig_shape[-1]
    assert k % group_size == 0 and group_size % 2 == 0, f"K={k} must be divisible by group_size={group_size}"
    w = weight.float().unflatten(-1, (k // group_size, group_size))
    amax = w.abs().amax(dim=-1)
    # E8M0 exponent chosen so max magnitude fits inside E2M1 max (6.0).
    raw_exp = torch.where(amax > 0, torch.ceil(torch.log2((amax / 6.0).clamp_min(2.0 ** -126))), torch.zeros_like(amax))
    scales = (raw_exp + 127.0).clamp(0, 254).to(torch.uint8)
    step = torch.exp2(scales.to(torch.float32) - 127.0).unsqueeze(-1)
    scaled = w / step
    # Exact piecewise threshold quantization matching `(scaled.unsqueeze(-1) - tbl).abs().argmin(-1)`
    # bit-for-bit across all FP32 values (including exact dyadic midpoints and -0.25..0 -> code 0).
    ax = scaled.abs()
    mag = (
        (ax > 0.25).to(torch.uint8)
        + (ax > 0.75).to(torch.uint8)
        + (ax > 1.25).to(torch.uint8)
        + (ax > 1.75).to(torch.uint8)
        + (ax > 2.50).to(torch.uint8)
        + (ax > 3.50).to(torch.uint8)
        + (ax > 5.00).to(torch.uint8)
    )
    idx = (mag | ((scaled < -0.25).to(torch.uint8) << 3)).flatten(-2)
    packed = (idx[..., 0::2] | (idx[..., 1::2] << 4)).contiguous()
    return packed, scales.contiguous()


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def _can_use_fused_block_fp8_mm(x: torch.Tensor, weight: torch.Tensor,
                                scale_inv: torch.Tensor, block_size: tuple[int, int]) -> bool:
    if os.environ.get("SPELLBREAKER_DISABLE_FUSED_MOE_MM", "") == "1":
        return False
    if not (_HAS_TRITON and x.is_cuda and weight.is_cuda and scale_inv.is_cuda):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16) or weight.dtype != torch.float8_e4m3fn:
        return False
    if x.numel() == 0 or weight.shape[0] == 0 or weight.shape[1] == 0:
        return False
    bh, bw = block_size
    out_f, in_f = weight.shape
    return (
        scale_inv.ndim == 2
        and tuple(scale_inv.shape) == ((out_f + bh - 1) // bh, (in_f + bw - 1) // bw)
    )


def _fused_block_fp8_fwd(x: torch.Tensor, weight: torch.Tensor, scale_inv: torch.Tensor,
                         bias: torch.Tensor | None, block_size: tuple[int, int]) -> torch.Tensor:
    out_f, in_f = weight.shape
    bh, bw = block_size
    x2d = x.contiguous().reshape(-1, in_f)
    M = x2d.shape[0]
    with torch.cuda.device(x.device):
        out2d = torch.empty((M, out_f), dtype=x.dtype, device=x.device)
        BLOCK_M = 16 if M <= 16 else (32 if M <= 32 else 64)
        BLOCK_N, BLOCK_K = 64, 64
        grid = ((M + BLOCK_M - 1) // BLOCK_M, (out_f + BLOCK_N - 1) // BLOCK_N)
        _block_fp8_matmul_fwd_kernel[grid](
            x2d, weight, scale_inv, bias if bias is not None else out2d, out2d,
            M, out_f, in_f,
            x2d.stride(0), x2d.stride(1),
            weight.stride(0), weight.stride(1),
            scale_inv.stride(0), scale_inv.stride(1),
            out2d.stride(0), out2d.stride(1),
            BH=bh, BW=bw, HAS_BIAS=bias is not None,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
    return out2d.reshape(*x.shape[:-1], out_f)


def _fused_block_fp8_bwd(grad_out: torch.Tensor, weight: torch.Tensor, scale_inv: torch.Tensor,
                         block_size: tuple[int, int]) -> torch.Tensor:
    out_f, in_f = weight.shape
    bh, bw = block_size
    dy2d = grad_out.contiguous().reshape(-1, out_f)
    M = dy2d.shape[0]
    with torch.cuda.device(grad_out.device):
        dx2d = torch.empty((M, in_f), dtype=grad_out.dtype, device=grad_out.device)
        BLOCK_M = 16 if M <= 16 else (32 if M <= 32 else 64)
        BLOCK_N, BLOCK_K = 64, 64
        grid = ((M + BLOCK_M - 1) // BLOCK_M, (in_f + BLOCK_K - 1) // BLOCK_K)
        _block_fp8_matmul_bwd_kernel[grid](
            dy2d, weight, scale_inv, dx2d,
            M, out_f, in_f,
            dy2d.stride(0), dy2d.stride(1),
            weight.stride(0), weight.stride(1),
            scale_inv.stride(0), scale_inv.stride(1),
            dx2d.stride(0), dx2d.stride(1),
            BH=bh, BW=bw,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
    return dx2d.reshape(*grad_out.shape[:-1], in_f)


class _BlockFP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, scale_inv: torch.Tensor,
                bias: torch.Tensor | None, block_size: tuple[int, int]):
        ctx.save_for_backward(weight, scale_inv)
        ctx.has_bias = bias is not None
        ctx.block_size = block_size
        if _can_use_fused_block_fp8_mm(x, weight, scale_inv, block_size):
            return _fused_block_fp8_fwd(x, weight, scale_inv, bias, block_size)
        w = dequant_block_fp8(weight, scale_inv, block_size=block_size, out_dtype=x.dtype)
        return F.linear(x, w, bias)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        weight, scale_inv = ctx.saved_tensors
        if _can_use_fused_block_fp8_mm(grad_out, weight, scale_inv, ctx.block_size):
            return _fused_block_fp8_bwd(grad_out, weight, scale_inv, ctx.block_size), None, None, None, None
        w = dequant_block_fp8(weight, scale_inv, block_size=ctx.block_size, out_dtype=grad_out.dtype)
        return grad_out @ w, None, None, None, None


class FrozenBlockFP8Linear(nn.Module):
    """Frozen block-wise FP8 linear layer with on-the-fly dequantization in fwd & bwd."""

    def __init__(self, out_features: int, in_features: int,
                 block_size: tuple[int, int] = (128, 128), has_bias: bool = False):
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.block_size = block_size
        self.register_buffer("weight", None, persistent=True)
        self.register_buffer("weight_scale_inv", None, persistent=True)
        self.register_buffer("bias", None, persistent=has_bias)

    def load_quant(self, weight: torch.Tensor, scale_inv: torch.Tensor,
                   bias: torch.Tensor | None = None) -> None:
        self._buffers["weight"] = weight.contiguous()
        self._buffers["weight_scale_inv"] = scale_inv.contiguous()
        if bias is not None:
            self._buffers["bias"] = bias.contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _BlockFP8LinearFn.apply(x, self.weight, self.weight_scale_inv, self.bias, self.block_size)


class _MXFP4LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, blocks: torch.Tensor, scales: torch.Tensor,
                bias: torch.Tensor | None):
        ctx.save_for_backward(blocks, scales)
        w = dequant_mxfp4(blocks, scales, out_dtype=x.dtype)
        return F.linear(x, w, bias)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        blocks, scales = ctx.saved_tensors
        w = dequant_mxfp4(blocks, scales, out_dtype=grad_out.dtype)
        return grad_out @ w, None, None, None


class FrozenMXFP4Linear(nn.Module):
    """Frozen OCP MXFP4 linear layer with on-the-fly dequantization in fwd & bwd."""

    def __init__(self, out_features: int, in_features: int, has_bias: bool = False):
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.register_buffer("blocks", None, persistent=True)
        self.register_buffer("scales", None, persistent=True)
        self.register_buffer("bias", None, persistent=has_bias)

    def load_quant(self, blocks: torch.Tensor, scales: torch.Tensor,
                   bias: torch.Tensor | None = None) -> None:
        self._buffers["blocks"] = blocks.contiguous()
        self._buffers["scales"] = scales.contiguous()
        if bias is not None:
            self._buffers["bias"] = bias.contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _MXFP4LinearFn.apply(x, self.blocks, self.scales, self.bias)


def _quant_method(model_path: str) -> tuple[str | None, dict]:
    from .. import models as _models

    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.exists():
        return None, {}
    cfg = json.loads(cfg_path.read_text())
    fam = _models.family_for_path(model_path)
    if fam is not None and fam.quant_loader is not None:
        # A family with its own frozen-quantized trainer (Inkling 2, Amazon Ergo): its native
        # releases load there. Any other checkpoint of that family is an ordinary one, even
        # with a `quantization_config` left over from the release it was saved from (an Ergo
        # checkpoint saved by transformers has HF key names and BF16 experts): this loader
        # would find none of its `.blocks`/`.scales` keys and leave the experts uninitialized.
        return None, cfg.get("quantization_config") or {}
    qcfg = cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config") or {}
    method = str(qcfg.get("quant_method") or "").lower()
    if method in ("fp8", "mxfp4"):
        return method, qcfg
    return None, qcfg


def is_quantized_moe_release(model_path: str) -> bool:
    """Whether `model_path` is a local HF block-FP8 or MXFP4 checkpoint with safetensors."""
    method, _ = _quant_method(model_path)
    if method is None:
        return False
    p = Path(model_path)
    return (p / "model.safetensors.index.json").exists() or (p / "model.safetensors").exists()


def _is_mlp_or_expert(name: str) -> bool:
    parts = set(name.split("."))
    return bool(parts & {"mlp", "experts", "shared_experts", "shared_expert", "feed_forward", "ffn"})


def load_quantized_moe_for_training(model_path: str, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """Load an HF block-FP8 or MXFP4 checkpoint with quantized MLP/expert linears frozen
    in native precision and decoder attention projections in BF16 for LoRA training."""
    from transformers import AutoConfig, AutoModelForCausalLM

    t0 = time.time()
    method, qcfg = _quant_method(model_path)
    block_sz = tuple(qcfg.get("weight_block_size") or (128, 128))
    if len(block_sz) != 2:
        block_sz = (128, 128)

    rel = Path(model_path)
    weight_map = targets._shard_index(rel)
    config = AutoConfig.from_pretrained(model_path)
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)

    # Identify quantized MLP/expert Linear modules present in the checkpoint.
    quant_mods: dict[str, tuple[str, nn.Module]] = {}
    for mod_name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear) or not _is_mlp_or_expert(mod_name):
            continue
        has_bias = mod.bias is not None
        if method == "fp8" and f"{mod_name}.weight_scale_inv" in weight_map:
            rep = FrozenBlockFP8Linear(mod.out_features, mod.in_features, block_size=block_sz, has_bias=has_bias)
            parent, attr = targets._parent_and_attr(model, mod_name)
            setattr(parent, attr, rep)
            quant_mods[mod_name] = ("fp8", rep)
        elif method == "mxfp4" and f"{mod_name}.blocks" in weight_map and f"{mod_name}.scales" in weight_map:
            rep = FrozenMXFP4Linear(mod.out_features, mod.in_features, has_bias=has_bias)
            parent, attr = targets._parent_and_attr(model, mod_name)
            setattr(parent, attr, rep)
            quant_mods[mod_name] = ("mxfp4", rep)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devices = [torch.device(f"cuda:{i}") for i in range(n_gpus)] if n_gpus > 0 else [torch.device("cpu")]
    layers = getattr(getattr(model, "model", model), "layers", None)
    n_layers = len(layers) if layers is not None else 1

    def dev_for(name: str) -> torch.device:
        if len(devices) == 1:
            return devices[0]
        parts = name.split(".")
        if "layers" in parts:
            idx = int(parts[parts.index("layers") + 1])
            per = math.ceil(n_layers / len(devices))
            return devices[min(len(devices) - 1, idx // per)]
        if name.startswith(("lm_head", "model.norm")):
            return devices[-1]
        return devices[0]

    # Record target metadata on the meta skeleton (zero empty GPU preallocation or copy_).
    param_meta: dict[str, tuple[nn.Module, str, torch.dtype, torch.device]] = {}
    for p_name, p in list(model.named_parameters()):
        if p.is_meta:
            parent, attr = targets._parent_and_attr(model, p_name)
            param_meta[p_name] = (parent, attr, p.dtype, dev_for(p_name))
    buf_meta: dict[str, tuple[nn.Module, str, torch.dtype, torch.device]] = {}
    for b_name, b in list(model.named_buffers()):
        if b is not None and b.is_meta:
            parent, attr = targets._parent_and_attr(model, b_name)
            buf_meta[b_name] = (parent, attr, b.dtype, dev_for(b_name))

    by_shard: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        by_shard.setdefault(sh, []).append(k)

    # Precompute the exact set of expected keys per quantized module so `load_quant` runs
    # once and `pending_q.pop(base)` frees references immediately even when `.bias` is present.
    need_by_mod: dict[str, tuple[str, ...]] = {}
    for base, (kind, _mod) in quant_mods.items():
        base_need = ("weight", "weight_scale_inv") if kind == "fp8" else ("blocks", "scales")
        if f"{base}.bias" in weight_map:
            base_need = (*base_need, "bias")
        need_by_mod[base] = base_need

    def _match_quant_key(k: str) -> tuple[str, str] | None:
        for suf in (".weight_scale_inv", ".weight", ".blocks", ".scales", ".bias"):
            if k.endswith(suf):
                base = k[: -len(suf)]
                if base in quant_mods:
                    return base, suf.lstrip(".")
        return None

    def _shard_open_dev(keys: list[str]) -> str:
        if len(devices) == 1:
            return str(devices[0])
        target_devs: set[torch.device] = set()
        for k in keys:
            mq = _match_quant_key(k)
            if mq is not None:
                target_devs.add(dev_for(mq[0]))
            elif k in param_meta:
                target_devs.add(param_meta[k][3])
            elif k in buf_meta:
                target_devs.add(buf_meta[k][3])
        return str(next(iter(target_devs))) if len(target_devs) == 1 else "cpu"

    pending_q: dict[str, dict[str, torch.Tensor]] = {}
    state_lock = threading.Lock()

    def _load_one_shard(item: tuple[str, list[str]]) -> None:
        shard, keys = item
        open_dev = _shard_open_dev(keys)
        with safe_open(str(rel / shard), framework="pt", device=open_dev) as f:
            for k in keys:
                matched_q = _match_quant_key(k)
                if matched_q is not None:
                    base, field = matched_q
                    dev = dev_for(base)
                    t = f.get_tensor(k)
                    if t.device != dev:
                        t = t.to(device=dev, non_blocking=(dev.type == "cuda"))
                    bag = None
                    with state_lock:
                        slot = pending_q.setdefault(base, {})
                        slot[field] = t
                        need = need_by_mod[base]
                        if all(nk in slot for nk in need):
                            bag = pending_q.pop(base)
                    if bag is not None:
                        kind, mod = quant_mods[base]
                        if kind == "fp8":
                            mod.load_quant(bag["weight"], bag["weight_scale_inv"], bag.get("bias"))
                        else:
                            mod.load_quant(bag["blocks"], bag["scales"], bag.get("bias"))
                elif k in param_meta:
                    parent, attr, target_dtype, dev = param_meta[k]
                    t = f.get_tensor(k)
                    if t.device != dev or t.dtype != target_dtype:
                        t = t.to(device=dev, dtype=target_dtype, non_blocking=(dev.type == "cuda"))
                    param = nn.Parameter(t.contiguous(), requires_grad=False)
                    with state_lock:
                        setattr(parent, attr, param)
                elif k in buf_meta:
                    parent, attr, target_dtype, dev = buf_meta[k]
                    t = f.get_tensor(k)
                    if t.device != dev or t.dtype != target_dtype:
                        t = t.to(device=dev, dtype=target_dtype, non_blocking=(dev.type == "cuda"))
                    buf = t.contiguous()
                    with state_lock:
                        parent._buffers[attr] = buf

    shard_items = sorted(by_shard.items())
    if len(shard_items) > 1:
        max_workers = min(max(4, len(devices) * 2), len(shard_items), 16)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            list(pool.map(_load_one_shard, shard_items))
    else:
        for item in shard_items:
            _load_one_shard(item)

    for dev in devices:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    # Materialize any non-checkpoint meta buffers/params (e.g. rotary inv_freq, tied embeddings).
    if getattr(config, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
        try:
            model.tie_weights()
        except Exception:
            pass
    for p_name, p in list(model.named_parameters()):
        if p.is_meta:
            parent, attr = targets._parent_and_attr(model, p_name)
            setattr(parent, attr, nn.Parameter(torch.empty(p.shape, dtype=p.dtype, device=dev_for(p_name)),
                                               requires_grad=False))
    for b_name, b in list(model.named_buffers()):
        if b is not None and b.is_meta:
            parent, attr = targets._parent_and_attr(model, b_name)
            dev = dev_for(b_name)
            if attr == "inv_freq" and hasattr(parent, "rope_init_fn"):
                inv_freq, _ = parent.rope_init_fn(parent.config, dev)
                parent._buffers[attr] = inv_freq
            else:
                parent._buffers[attr] = torch.empty(b.shape, dtype=b.dtype, device=dev)

    # Attach lightweight cross-GPU forward pre-hooks when split across multiple devices.
    if len(devices) > 1 and layers is not None:
        layer_devs = [dev_for(f"model.layers.{i}") for i in range(len(layers))]
        _install_cross_gpu_hooks(model, layers, layer_devs, devices[-1])

    model.eval()
    model.config.use_cache = False
    print(f"[distill/quant_experts] Loaded {model_path} ({method}, {len(quant_mods)} frozen quantized linears "
          f"across {len(devices)} device(s)) in {time.time() - t0:.1f}s", flush=True)
    return model


def _tensor_version(t: torch.Tensor) -> int | None:
    if t.is_inference():
        return None
    try:
        return int(t._version)
    except RuntimeError:
        return None


def _mv_tree(v, dev: torch.device,
             cache: dict[int, tuple[weakref.ref, int, torch.Tensor]] | None = None):
    """Recursively move tensors inside tuples, lists, and dicts to `dev`, short-circuiting
    tensors already on `dev` and caching non-grad broadcast tensors per target GPU."""
    if isinstance(v, torch.Tensor):
        if v.device == dev:
            return v
        if cache is not None and not v.requires_grad:
            ver = _tensor_version(v)
            if ver is not None:
                oid = id(v)
                hit = cache.get(oid)
                if hit is not None and hit[0]() is v and hit[1] == ver:
                    return hit[2]
                moved = v.to(dev)
                cache[oid] = (weakref.ref(v), ver, moved)
                return moved
        return v.to(dev)
    if isinstance(v, tuple):
        return tuple(_mv_tree(x, dev, cache) for x in v)
    if isinstance(v, list):
        return [_mv_tree(x, dev, cache) for x in v]
    if isinstance(v, dict):
        return {k: _mv_tree(val, dev, cache) for k, val in v.items()}
    return v


def _install_cross_gpu_hooks(model: nn.Module, layers: nn.ModuleList,
                             layer_devices: list[torch.device],
                             head_device: torch.device,
                             embed_device: torch.device | None = None) -> None:
    """Install multi-GPU transfer pre-hooks skipping the embedding device's prefix layers and
    caching non-grad broadcast kwargs (`position_embeddings`, `attention_mask`) per target GPU.

    `embed_device` is where the embeddings (and so the first layer's inputs) live; it defaults
    to the first layer's device. A loader that places layers by weight (Ergo's) can put the
    first layer on another device than the embeddings, and that layer then needs a hook too.
    """
    if not layer_devices:
        return
    embed_dev = layer_devices[0] if embed_device is None else embed_device
    if len(set(layer_devices) | {embed_dev, head_device}) <= 1:
        return
    caches: dict[torch.device, dict[int, tuple[weakref.ref, int, torch.Tensor]]] = {}

    def _dev_cache(dev: torch.device) -> dict[int, tuple[weakref.ref, int, torch.Tensor]]:
        c = caches.get(dev)
        if c is None:
            c = {}
            caches[dev] = c
        return c

    def _make_hook(dev: torch.device, *, is_boundary: bool = False):
        dev_cache = _dev_cache(dev)

        def _hook(_mod, args, kwargs):
            if is_boundary and len(dev_cache) > 32:
                for k_id in [k_id for k_id, (ref, _, _) in dev_cache.items() if ref() is None]:
                    dev_cache.pop(k_id, None)
            if is_boundary:
                return _mv_tree(args, dev, dev_cache), _mv_tree(kwargs, dev, dev_cache)
            new_args = (
                args if (len(args) == 1 and isinstance(args[0], torch.Tensor) and args[0].device == dev)
                else _mv_tree(args, dev, dev_cache)
            )
            new_kwargs = _mv_tree(kwargs, dev, dev_cache) if kwargs else kwargs
            return new_args, new_kwargs

        return _hook

    for i, (layer, target_dev) in enumerate(zip(layers, layer_devices)):
        prev_dev = embed_dev if i == 0 else layer_devices[i - 1]
        is_boundary = target_dev != prev_dev
        if not is_boundary and target_dev == embed_dev:
            continue
        layer.register_forward_pre_hook(_make_hook(target_dev, is_boundary=is_boundary), with_kwargs=True)

    if head_device != layer_devices[-1]:
        backbone = getattr(model, "model", model)
        if hasattr(backbone, "norm") and backbone.norm is not None:
            backbone.norm.register_forward_pre_hook(_make_hook(head_device, is_boundary=True), with_kwargs=True)
        if hasattr(model, "lm_head") and model.lm_head is not None:
            model.lm_head.register_forward_pre_hook(_make_hook(head_device, is_boundary=True), with_kwargs=True)
