# SPDX-License-Identifier: MIT
"""General streaming OCP MXFP4 -> compressed-tensors NVFP4 (`W4A16_NVFP4`) repacker.

Checkpoints that already store quantized weights in OCP MXFP4 (FP4 E2M1 nibbles
in `uint8`, block size 32, UE8M0 power-of-two `uint8` scales) — whether HF
`config.json` or Mistral consolidated `params.json`, 2D per-expert or 3D stacked
MoE tensors — do not need ModelOpt calibration or `transformers` loading to
produce a Blackwell-native NVFP4 checkpoint.

This module auto-discovers every MXFP4 `(weight, weight_scale)` tensor pair from
the safetensors headers (`weight` U8 `[..., N, K//2]` paired with `weight_scale`
U8 `[..., N, K//32]`), repacks each matrix into `compressed-tensors`
`nvfp4-pack-quantized` (`group_size=16`, FP8 E4M3 block scales + exact
power-of-two FP32 global encode scale `weight_global_scale = 2^(135 - e_max)` +
`input_global_scale = 1.0`), and stream-copies every non-MXFP4 tensor raw bytes
via `StreamingWriter` with < 2 GiB peak RAM.

Because all 18 top octaves (`2^-9 .. 2^8`) are exact powers of two in FP8 E4M3,
~99.3% of blocks repack bit-identically with ~2e-8 mean relative L2 error while
leaving all BF16/FP32 weights (attention, norms, embeddings, vision, routers)
bit-for-bit untouched.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from ..safetensors_io import (
    SAFE_TO_TORCH,
    StreamingWriter,
    find_index_file,
    read_safetensors_header,
)
from .protect import layer_tail

# Exact FP4 E2M1 lookup table (nibbles 0..15; bit 3 is sign).
_E2M1_LUT = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)

# 18-entry uint8 LUT mapping `rel_exp + 9` (for `rel_exp in [-9, 8]`) -> exact FP8 E4M3FN byte.
# Avoids scalar CPU float8 casts (~500x faster than `.to(torch.float8_e4m3fn)` on CPU).
_FP8_POW2_U8 = torch.tensor(
    [
        torch.tensor(2.0 ** e, dtype=torch.float8_e4m3fn).view(torch.uint8).item()
        for e in range(-9, 9)
    ],
    dtype=torch.uint8,
)
_FP8_SUBNORMAL_MIN_U8 = int(_FP8_POW2_U8[0].item())  # 2^-9 = 0x01

# 256-entry LUTs for fast exact per-byte sum-of-squares & max-abs of two E2M1 nibbles.
_BYTE_SQ_LUT = torch.tensor(
    [float(_E2M1_LUT[b & 0xF] ** 2 + _E2M1_LUT[(b >> 4) & 0xF] ** 2) for b in range(256)],
    dtype=torch.float32,
)
_BYTE_AMAX_LUT = torch.tensor(
    [float(max(abs(_E2M1_LUT[b & 0xF]), abs(_E2M1_LUT[(b >> 4) & 0xF]))) for b in range(256)],
    dtype=torch.float32,
)

# Standard non-expert / unquantized module patterns for compressed-tensors `ignore`
# when repacking routed-expert MXFP4 checkpoints in Mistral consolidated or HF layout.
_MISTRAL_NON_EXPERT_IGNORE = (
    "re:.*lm_head.*",
    "re:.*embed_tokens.*",
    "re:.*vision_encoder.*",
    "re:.*patch_merger.*",
    "re:.*vision_language_adapter.*",
    "re:.*self_attn.*",
    r"re:.*\.mlp\.gate$",
    r"re:.*\.mlp\.routed_expert_.*",
    "re:.*eagle_linear.*",
    r"re:.*\.mlp\.shared_experts\..*",
    r"re:.*\.mlp\.w[12]$",
)


def _is_mxfp4_pair(w_meta: dict, s_meta: dict | None) -> bool:
    """True if `(w_meta, s_meta)` has OCP MXFP4 shapes & dtypes: U8 `[..., N, K//2]` + U8 `[..., N, K//32]`."""
    if s_meta is None:
        return False
    if w_meta.get("dtype") != "U8" or s_meta.get("dtype") != "U8":
        return False
    w_shape = w_meta.get("shape") or []
    s_shape = s_meta.get("shape") or []
    if len(w_shape) < 2 or len(w_shape) != len(s_shape):
        return False
    if w_shape[:-1] != s_shape[:-1]:
        return False
    return w_shape[-1] > 0 and s_shape[-1] > 0 and w_shape[-1] == s_shape[-1] * 16


def has_packed_mxfp4_weights(checkpoint: Path) -> bool:
    """Return True if `checkpoint` declares or stores packed OCP MXFP4 weights."""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_dir():
        return False
    params_path = checkpoint / "params.json"
    if params_path.is_file() and not (checkpoint / "config.json").is_file():
        try:
            params = json.loads(params_path.read_text())
        except (OSError, json.JSONDecodeError):
            return False
        return bool((params.get("converted") or {}).get("PackMxfp4RoutedExperts"))

    cfg_path = checkpoint / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text())
        except (OSError, json.JSONDecodeError):
            return False
        qc = cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config")
        if isinstance(qc, dict):
            qm = str(qc.get("quant_method", "")).lower().replace("_", "-")
            fmt = str(qc.get("format", "")).lower()
            if qm == "mxfp4" or (qm == "compressed-tensors" and "mxfp4" in fmt):
                return True
    return False


def _quant_e2m1_nibbles(x: torch.Tensor) -> torch.Tensor:
    """Quantize float32 tensor to FP4 E2M1 nibbles (0..15) with round-to-nearest-even."""
    sign = (x < 0).to(torch.uint8) << 3
    ax = x.abs().clamp(max=6.0)
    code = torch.zeros_like(sign)
    code = torch.where(ax > 0.25, torch.tensor(1, dtype=torch.uint8, device=x.device), code)
    code = torch.where(ax >= 0.75, torch.tensor(2, dtype=torch.uint8, device=x.device), code)
    code = torch.where(ax > 1.25, torch.tensor(3, dtype=torch.uint8, device=x.device), code)
    code = torch.where(ax >= 1.75, torch.tensor(4, dtype=torch.uint8, device=x.device), code)
    code = torch.where(ax > 2.5, torch.tensor(5, dtype=torch.uint8, device=x.device), code)
    code = torch.where(ax >= 3.5, torch.tensor(6, dtype=torch.uint8, device=x.device), code)
    code = torch.where(ax > 5.0, torch.tensor(7, dtype=torch.uint8, device=x.device), code)
    return sign | code


def dequantize_mxfp4(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    """Dequantize OCP MXFP4 (`[..., N, K//2]` U8 + `[..., N, K//32]` U8) to float32."""
    lead = w_u8.shape[:-1]
    half_k = w_u8.shape[-1]
    lut = _E2M1_LUT.to(w_u8.device)
    lo = (w_u8 & 0x0F).to(torch.long)
    hi = ((w_u8 >> 4) & 0x0F).to(torch.long)
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(*lead, -1, 32)
    scales = torch.ldexp(
        torch.ones_like(s_u8, dtype=torch.float32),
        s_u8.to(torch.int32) - 127,
    )
    scales = torch.where(s_u8 == 255, torch.zeros_like(scales), scales)
    return (vals * scales.unsqueeze(-1)).reshape(*lead, half_k * 2)


def dequantize_nvfp4(
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    weight_global_scale: torch.Tensor,
) -> torch.Tensor:
    """Dequantize compressed-tensors NVFP4 (`weight_global_scale` is the encode divisor) to float32."""
    lead = w_packed.shape[:-1]
    half_k = w_packed.shape[-1]
    lut = _E2M1_LUT.to(w_packed.device)
    lo = (w_packed & 0x0F).to(torch.long)
    hi = ((w_packed >> 4) & 0x0F).to(torch.long)
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(*lead, -1, 16)
    gscale = weight_global_scale.float()
    while gscale.ndim < w_scale.ndim:
        gscale = gscale.unsqueeze(-1)
    scales = w_scale.to(torch.float32) * (1.0 / gscale)
    return (vals * scales.unsqueeze(-1)).reshape(*lead, half_k * 2)


@dataclass
class ConversionStats:
    matrices: int = 0
    exact_matrices: int = 0
    total_blocks_16: int = 0
    exact_blocks_16: int = 0
    sum_rel_l2: float = 0.0
    max_rel_l2: float = 0.0
    max_abs_rel_amax: float = 0.0

    def record(self, metrics: dict) -> None:
        if metrics["exact_matrix"]:
            self.exact_matrices += 1
        self.total_blocks_16 += metrics["total_blocks_16"]
        self.exact_blocks_16 += metrics["exact_blocks_16"]
        self.sum_rel_l2 += metrics["rel_l2"]
        self.max_rel_l2 = max(self.max_rel_l2, metrics["rel_l2"])
        self.max_abs_rel_amax = max(self.max_abs_rel_amax, metrics["abs_rel_amax"])

    def to_dict(self) -> dict:
        return {
            "matrices": self.matrices,
            "exact_matrices": self.exact_matrices,
            "total_blocks_16": self.total_blocks_16,
            "exact_blocks_16": self.exact_blocks_16,
            "exact_blocks_pct": round(
                100.0 * self.exact_blocks_16 / max(1, self.total_blocks_16), 4
            ),
            "mean_rel_l2": self.sum_rel_l2 / max(1, self.matrices),
            "max_rel_l2": self.max_rel_l2,
            "max_abs_rel_amax": self.max_abs_rel_amax,
        }


def _repack_2d(
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    *,
    verify: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict | None]:
    """Repack one 2D OCP MXFP4 matrix `[N, K//2]` to compressed-tensors NVFP4 (`group_size=16`)."""
    n, half_k = w_u8.shape
    k = half_k * 2
    assert k % 32 == 0 and s_u8.shape == (n, k // 32), (
        f"unexpected MXFP4 shapes: weight={tuple(w_u8.shape)}, scale={tuple(s_u8.shape)}"
    )

    w_blk = w_u8.reshape(n, k // 32, 16)
    nonzero_blk = ((w_blk & 0x77) != 0).any(dim=-1) & (s_u8 != 255)
    if not nonzero_blk.any():
        metrics = (
            {
                "exact_matrix": True,
                "total_blocks_16": n * (k // 16),
                "exact_blocks_16": n * (k // 16),
                "rel_l2": 0.0,
                "abs_rel_amax": 0.0,
            }
            if verify
            else None
        )
        return (
            torch.zeros_like(w_u8),
            torch.zeros((n, k // 16), dtype=torch.float8_e4m3fn, device=w_u8.device),
            torch.ones((1,), dtype=torch.float32, device=w_u8.device),
            metrics,
        )

    e_max = int(s_u8[nonzero_blk].max().item())
    if not (9 <= e_max <= 254):
        raise ValueError(f"MXFP4 max exponent {e_max} out of safe FP32 power-of-two range")

    encode_scale = torch.ldexp(
        torch.tensor([1.0], dtype=torch.float32, device=w_u8.device),
        torch.tensor([135 - e_max], dtype=torch.int32, device=w_u8.device),
    )

    rel_idx = s_u8.to(torch.int32) - (e_max - 17)
    exact_mask = (rel_idx >= 0) & nonzero_blk

    fp8_lut = _FP8_POW2_U8.to(w_u8.device)
    s_u8_fp8 = torch.where(
        exact_mask,
        fp8_lut[rel_idx.clamp(0, 17)],
        torch.tensor(0, dtype=torch.uint8, device=w_u8.device),
    )
    w_scale_u8 = s_u8_fp8.repeat_interleave(2, dim=-1)

    underflow = (~exact_mask) & nonzero_blk
    if not underflow.any():
        w_packed_out = (
            w_u8.clone()
            if nonzero_blk.all()
            else torch.where(exact_mask.unsqueeze(-1), w_blk, torch.zeros_like(w_blk)).reshape(n, half_k)
        )
        metrics = (
            {
                "exact_matrix": True,
                "total_blocks_16": n * (k // 16),
                "exact_blocks_16": n * (k // 16),
                "rel_l2": 0.0,
                "abs_rel_amax": 0.0,
            }
            if verify
            else None
        )
        return w_packed_out, w_scale_u8.view(torch.float8_e4m3fn), encode_scale, metrics

    w_packed = torch.where(exact_mask.unsqueeze(-1), w_blk, torch.zeros_like(w_blk))
    lut = _E2M1_LUT.to(w_u8.device)
    uf_bytes = w_blk[underflow]
    uf_lo = (uf_bytes & 0x0F).to(torch.long)
    uf_hi = ((uf_bytes >> 4) & 0x0F).to(torch.long)
    uf_raw = torch.stack([lut[uf_lo], lut[uf_hi]], dim=-1).reshape(-1, 2, 16)
    shift = (s_u8[underflow].to(torch.int32) - (e_max - 17)).reshape(-1, 1, 1)
    scaled = torch.ldexp(uf_raw, shift)
    nibs = _quant_e2m1_nibbles(scaled)
    w_packed[underflow] = (nibs[:, :, 0::2] | (nibs[:, :, 1::2] << 4)).reshape(-1, 16)

    has_nonzero_half = ((nibs & 0x07) != 0).any(dim=-1)
    w_scale_view = w_scale_u8.reshape(n, k // 32, 2)
    w_scale_view[underflow] = torch.where(
        has_nonzero_half,
        torch.tensor(_FP8_SUBNORMAL_MIN_U8, dtype=torch.uint8, device=w_u8.device),
        torch.tensor(0, dtype=torch.uint8, device=w_u8.device),
    )

    w_packed_out = w_packed.reshape(n, half_k)
    w_scale_fp8 = w_scale_u8.view(torch.float8_e4m3fn)

    metrics = None
    if verify:
        sub_decode = float(2.0 ** (e_max - 144))
        uf_ref = scaled * sub_decode
        uf_got = lut[nibs.to(torch.long)] * sub_decode
        uf_diff = uf_ref - uf_got
        uf_diff_sq = float((uf_diff * uf_diff).sum().item())
        uf_diff_amax = float(uf_diff.abs().amax().item())
        uf_exact_16 = int((uf_diff.abs().amax(dim=-1) == 0).sum().item())
        total_b = n * (k // 16)
        exact_b = total_b - int(uf_raw.shape[0] * 2) + uf_exact_16

        sq_lut = _BYTE_SQ_LUT.to(w_u8.device)
        amax_lut = _BYTE_AMAX_LUT.to(w_u8.device)
        blk_sq = sq_lut[w_blk.to(torch.long)].sum(dim=-1)
        blk_scales = torch.where(
            nonzero_blk,
            torch.ldexp(torch.ones_like(s_u8, dtype=torch.float32), s_u8.to(torch.int32) - 127),
            torch.zeros_like(s_u8, dtype=torch.float32),
        )
        ref_norm = float((blk_sq * blk_scales * blk_scales).sum().sqrt().item())
        ref_amax = float((amax_lut[w_blk.to(torch.long)].amax(dim=-1) * blk_scales).amax().item())
        metrics = {
            "exact_matrix": exact_b == total_b,
            "total_blocks_16": total_b,
            "exact_blocks_16": exact_b,
            "rel_l2": (uf_diff_sq ** 0.5) / max(ref_norm, 1e-12),
            "abs_rel_amax": uf_diff_amax / max(ref_amax, 1e-12),
        }

    return w_packed_out, w_scale_fp8, encode_scale, metrics


def mxfp4_to_nvfp4(
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    *,
    verify: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
    """Repack a 2D `[N, K//2]` or 3D `[E, N, K//2]` OCP MXFP4 tensor to compressed-tensors NVFP4.

    For 2D tensors returns `weight_global_scale` of shape `[1]`; for 3D stacked MoE
    tensors repacks each leading slice independently and returns shape `[E]`.
    """
    if w_u8.ndim == 2:
        wp, ws, gs, m = _repack_2d(w_u8, s_u8, verify=verify)
        return wp, ws, gs, ([m] if m is not None else [])
    if w_u8.ndim == 3:
        wps, wss, gss, ms = [], [], [], []
        for idx in range(w_u8.shape[0]):
            wp, ws, gs, m = _repack_2d(w_u8[idx], s_u8[idx], verify=verify)
            wps.append(wp)
            wss.append(ws)
            gss.append(gs[0])
            if m is not None:
                ms.append(m)
        return torch.stack(wps), torch.stack(wss), torch.stack(gss), ms
    raise ValueError(f"Expected 2D or 3D MXFP4 weight tensor, got shape {tuple(w_u8.shape)}")


def make_nvfp4_quant_config(ignore: list[str]) -> dict:
    """Standard compressed-tensors `W4A16_NVFP4` (`nvfp4-pack-quantized`, `group_size=16`) config."""
    return {
        "quant_method": "compressed-tensors",
        "format": "nvfp4-pack-quantized",
        "quantization_status": "compressed",
        "kv_cache_scheme": None,
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "float",
                    "strategy": "tensor_group",
                    "group_size": 16,
                    "symmetric": True,
                    "dynamic": False,
                    "observer": "minmax",
                },
                "input_activations": None,
                "output_activations": None,
            }
        },
        "ignore": list(ignore),
    }


def _collect_shard_map(src: Path) -> tuple[dict[str, str], str | None]:
    """Return `(weight_map, index_filename_or_None)` for any sharded or single-file checkpoint."""
    idx_file = find_index_file(src)
    if idx_file is not None:
        return json.loads(idx_file.read_text())["weight_map"], idx_file.name
    weight_map: dict[str, str] = {}
    for sh in sorted(src.glob("*.safetensors")):
        _, hdr = read_safetensors_header(sh)
        for k in hdr:
            weight_map[k] = sh.name
    if not weight_map:
        raise FileNotFoundError(f"No .safetensors files found in {src}")
    return weight_map, None


def _derive_ignore_patterns(
    *,
    is_mistral_consolidated: bool,
    unquantized_2d_keys: list[str],
    protected: list[str],
) -> list[str]:
    if is_mistral_consolidated:
        ignore = list(_MISTRAL_NON_EXPERT_IGNORE)
        for key in protected:
            pat = f"*{layer_tail(key)}*"
            if pat not in ignore:
                ignore.append(pat)
        return ignore
    # Standard HF checkpoint: list every unquantized 2D linear module explicitly.
    ignore = []
    for key in sorted(unquantized_2d_keys):
        mod = key[: -len(".weight")] if key.endswith(".weight") else key
        if mod not in ignore:
            ignore.append(mod)
    return ignore


def build(
    src: Path,
    out: Path,
    *,
    protect: list[str] | None = None,
    verify: bool = True,
    device: str = "cpu",
) -> dict:
    """Stream-repack any OCP MXFP4 checkpoint (`config.json` or `params.json`) into W4A16 NVFP4."""
    src = Path(src)
    out = Path(out)
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 4))
    t0 = time.monotonic()

    is_mistral_consolidated = (src / "params.json").is_file() and not (src / "config.json").is_file()
    src_weight_map, index_name = _collect_shard_map(src)
    protected_tails = {layer_tail(k) for k in (protect or [])}

    # Read headers once across shards (fast metadata-only scan) to discover every MXFP4 pair.
    shard_headers: dict[str, tuple[int, dict[str, dict]]] = {}
    all_meta: dict[str, dict] = {}
    for sh in sorted(set(src_weight_map.values())):
        ds, hdr = read_safetensors_header(src / sh)
        shard_headers[sh] = (ds, hdr)
        all_meta.update(hdr)

    mxfp4_prefixes: set[str] = set()
    scale_keys: set[str] = set()
    for key, meta in all_meta.items():
        if not key.endswith(".weight"):
            continue
        prefix = key[: -len(".weight")]
        s_key = f"{prefix}.weight_scale"
        if _is_mxfp4_pair(meta, all_meta.get(s_key)) and layer_tail(key) not in protected_tails:
            mxfp4_prefixes.add(prefix)
            scale_keys.add(s_key)

    if not mxfp4_prefixes:
        raise RuntimeError(f"No OCP MXFP4 (weight, weight_scale) pairs found in {src}")

    out.mkdir(parents=True, exist_ok=True)
    new_weight_map: dict[str, str] = {}
    unquantized_2d_keys: list[str] = []
    stats = ConversionStats()
    copied_tensors = 0
    dropped_qscales = 0

    for shard in sorted(shard_headers):
        src_shard_path = src / shard
        dst_shard_path = out / shard
        partial_path = out / f"{shard}.partial"
        data_start, header = shard_headers[shard]
        ordered_keys = sorted(header, key=lambda name: header[name]["data_offsets"][0])

        entries: list[tuple[str, torch.dtype, list[int]]] = []
        ops: list[tuple[str, str, object]] = []

        for key in ordered_keys:
            if is_mistral_consolidated and key.endswith(".qscale_weight"):
                dropped_qscales += 1
                continue
            if key in scale_keys:
                continue
            if key.endswith(".weight") and key[: -len(".weight")] in mxfp4_prefixes:
                prefix = key[: -len(".weight")]
                s_key = f"{prefix}.weight_scale"
                w_shape = list(header[key]["shape"])
                s_shape = list(all_meta[s_key]["shape"])
                nv_scale_shape = [*w_shape[:-1], w_shape[-1] // 8]  # K // 16 = (K // 2) // 8
                gscale_shape = [1] if len(w_shape) == 2 else [w_shape[0]]
                assert nv_scale_shape[-1] == s_shape[-1] * 2
                entries.append((f"{prefix}.weight_packed", torch.uint8, w_shape))
                entries.append((f"{prefix}.weight_scale", torch.float8_e4m3fn, nv_scale_shape))
                entries.append((f"{prefix}.weight_global_scale", torch.float32, gscale_shape))
                entries.append((f"{prefix}.input_global_scale", torch.float32, gscale_shape))
                ops.append(("mxfp4", prefix, src_weight_map[s_key]))
            else:
                meta = header[key]
                start_off, end_off = meta["data_offsets"]
                entries.append((key, SAFE_TO_TORCH[meta["dtype"]], list(meta["shape"])))
                ops.append(("raw", key, (data_start + start_off, end_off - start_off)))
                if key.endswith(".weight") and len(meta["shape"]) >= 2:
                    unquantized_2d_keys.append(key)

        t_sh = time.monotonic()
        with open(src_shard_path, "rb") as src_fp, safe_open(src_shard_path, framework="pt", device=device) as sf:
            extra_sfs: dict[str, object] = {}
            writer = StreamingWriter(partial_path, entries, metadata={"format": "pt"})
            try:
                for kind, target, payload in ops:
                    if kind == "raw":
                        abs_off, nbytes = payload  # type: ignore[misc]
                        writer.write_raw_from_file(target, src_fp, abs_off, nbytes)
                        copied_tensors += 1
                    else:
                        prefix = target
                        scale_shard = payload
                        w_u8 = sf.get_tensor(f"{prefix}.weight")
                        if scale_shard == shard:
                            s_u8 = sf.get_tensor(f"{prefix}.weight_scale")
                        else:
                            if scale_shard not in extra_sfs:
                                extra_sfs[scale_shard] = safe_open(
                                    src / scale_shard, framework="pt", device=device
                                )
                            s_u8 = extra_sfs[scale_shard].get_tensor(f"{prefix}.weight_scale")  # type: ignore[attr-defined]
                        w_packed, w_scale, w_gscale, metrics_list = mxfp4_to_nvfp4(
                            w_u8, s_u8, verify=verify
                        )
                        ones_like_gs = torch.ones_like(w_gscale, dtype=torch.float32, device="cpu")
                        writer.write(f"{prefix}.weight_packed", w_packed.cpu())
                        writer.write(f"{prefix}.weight_scale", w_scale.cpu())
                        writer.write(f"{prefix}.weight_global_scale", w_gscale.cpu())
                        writer.write(f"{prefix}.input_global_scale", ones_like_gs)
                        stats.matrices += 1 if w_u8.ndim == 2 else int(w_u8.shape[0])
                        for m in metrics_list:
                            stats.record(m)
                writer.close()
            except BaseException:
                writer.file.close()
                partial_path.unlink(missing_ok=True)
                raise
            finally:
                for extra in extra_sfs.values():
                    extra.__exit__(None, None, None)  # type: ignore[attr-defined]

        os.replace(partial_path, dst_shard_path)
        for name, _, _ in entries:
            new_weight_map[name] = shard
        print(
            f"[mxfp4_to_nvfp4] {shard}: {len(entries)} tensors "
            f"({stats.matrices} matrices total, {time.monotonic() - t_sh:.1f}s)",
            flush=True,
        )

    if index_name is not None:
        idx_tmp = out / f"{index_name}.partial"
        idx_tmp.write_text(json.dumps({"metadata": {}, "weight_map": new_weight_map}, indent=2))
        os.replace(idx_tmp, out / index_name)

    ignore = _derive_ignore_patterns(
        is_mistral_consolidated=is_mistral_consolidated,
        unquantized_2d_keys=unquantized_2d_keys,
        protected=protect or [],
    )
    qcfg = make_nvfp4_quant_config(ignore)

    if is_mistral_consolidated:
        params = json.loads((src / "params.json").read_text())
        params["quantization"] = qcfg
        params.pop("converted", None)
        p_tmp = out / "params.json.partial"
        p_tmp.write_text(json.dumps(params, indent=2))
        os.replace(p_tmp, out / "params.json")
    else:
        cfg = json.loads((src / "config.json").read_text())
        cfg["quantization_config"] = qcfg
        c_tmp = out / "config.json.partial"
        c_tmp.write_text(json.dumps(cfg, indent=2))
        os.replace(c_tmp, out / "config.json")

    skip_names = {
        "config.json",
        "params.json",
        "model.safetensors.index.json",
        "consolidated.safetensors.index.json",
        "MANIFEST.json",
        "README.md",
        "trial.json",
        "verify.json",
        "download.log",
        ".exported",
    }
    for f in src.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and f.name not in skip_names and not f.name.endswith(".partial"):
            shutil.copy2(f, out / f.name)

    # Verify every shard header matches the written index
    shard_expected: dict[str, set[str]] = {}
    for k, sh in new_weight_map.items():
        shard_expected.setdefault(sh, set()).add(k)
    total_bytes = 0
    for sh, expected_keys in sorted(shard_expected.items()):
        sh_path = out / sh
        total_bytes += sh_path.stat().st_size
        _, hdr = read_safetensors_header(sh_path)
        if set(hdr) != expected_keys:
            raise RuntimeError(f"shard {sh} key mismatch after repack")

    summary = {
        "source": str(src),
        "out": str(out),
        "format": "compressed-tensors-w4a16-nvfp4",
        "group_size": 16,
        "total_tensors": len(new_weight_map),
        "copied_non_mxfp4_tensors": copied_tensors,
        "dropped_qscale_weight_tensors": dropped_qscales,
        "weight_bytes": total_bytes,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "conversion_stats": stats.to_dict(),
    }
    print(f"[mxfp4_to_nvfp4] DONE: {json.dumps(summary, indent=2)}", flush=True)
    return summary


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Repack any OCP MXFP4 checkpoint into W4A16 NVFP4.")
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--device", default="cpu")
    ns = ap.parse_args()
    build(ns.src, ns.out, verify=not ns.no_verify, device=ns.device)
