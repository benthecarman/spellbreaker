# SPDX-License-Identifier: MIT
"""Test-only NVFP4 / MXFP8 encoders & reference decoders for building synthetic
quantized MoE fixtures (`test_inkling2_quant.py`, `test_ergo.py`, `test_perf_distill_train.py`)."""

import torch
from torch import Tensor

from spellbreaker.distill.quant_experts import E2M1, MXFP8_BLOCK, NVFP4_BLOCK

NVFP4_DENOMINATOR = 6.0 * 448.0
E4M3_MAX = 448.0


def _table(device, dtype: torch.dtype = torch.float32) -> Tensor:
    mag = torch.tensor(E2M1, dtype=dtype, device=device)
    return torch.cat([mag, -mag])


def _per_expert(t: Tensor, ndim: int) -> Tensor:
    return t.view(-1, *([1] * (ndim - 1)))


def dequantize_nvfp4(packed: Tensor, scale: Tensor, amax: Tensor, denominator: Tensor) -> Tensor:
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2).to(torch.int32)
    values = _table(packed.device)[codes].unflatten(-1, (-1, NVFP4_BLOCK))
    values = values * scale.float().unsqueeze(-1)
    factor = amax.float() / denominator.float()
    return values.flatten(-2) * _per_expert(factor, packed.dim())


def quantize_nvfp4(W: Tensor, denominator: float = NVFP4_DENOMINATOR) -> dict[str, Tensor]:
    W = W.float()
    blocks = W.unflatten(-1, (-1, NVFP4_BLOCK))
    block_amax = blocks.abs().amax(dim=-1)
    amax = block_amax.flatten(1).amax(dim=1)
    factor = _per_expert(amax / denominator, W.dim())
    scale = (block_amax / 6.0 / torch.where(factor == 0, 1.0, factor)).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    divisor = scale.float() * factor
    ratio = blocks / torch.where(divisor == 0, 1.0, divisor).unsqueeze(-1)
    grid = torch.tensor(E2M1, dtype=torch.float32, device=W.device)
    midpoints = (grid[:-1] + grid[1:]) / 2
    codes = torch.bucketize(ratio.abs(), midpoints, out_int32=True).to(torch.uint8)
    codes = codes + 8 * (ratio < 0).to(torch.uint8)
    codes = codes.flatten(-2)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return {
        "": packed,
        "_scale": scale,
        "_amax": amax,
        "_outer_scale_denominator": torch.tensor([denominator], dtype=torch.float32, device=W.device),
    }


def dequantize_mxfp8(weight: Tensor, scale: Tensor) -> Tensor:
    exp = torch.exp2(scale.float() - 127.0).unsqueeze(-1)
    return (weight.float().unflatten(-1, (-1, MXFP8_BLOCK)) * exp).flatten(-2)


def quantize_mxfp8(W: Tensor) -> dict[str, Tensor]:
    blocks = W.float().unflatten(-1, (-1, MXFP8_BLOCK))
    block_amax = blocks.abs().amax(dim=-1)
    exponent = torch.ceil(torch.log2(block_amax / E4M3_MAX)).clamp(-127, 127)
    exponent = torch.where(block_amax == 0, -127.0, exponent)
    codes = (blocks / torch.exp2(exponent).unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return {"": codes.flatten(-2), "_scale": (exponent + 127).to(torch.uint8)}


def dequantize(name: str, tensors: dict[str, Tensor]) -> Tensor:
    weight = tensors[name]
    if weight.dtype == torch.uint8:
        return dequantize_nvfp4(
            weight,
            tensors[name + "_scale"],
            tensors[name + "_amax"],
            tensors[name + "_outer_scale_denominator"],
        )
    if weight.dtype == torch.float8_e4m3fn:
        return dequantize_mxfp8(weight, tensors[name + "_scale"])
    return weight.float()
