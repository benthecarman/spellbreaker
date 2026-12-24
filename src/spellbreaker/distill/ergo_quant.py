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
  - Active experts run through `quant_moe`'s shared frozen-MoE autograd engine with
    exact analytical backward through `up_proj -> ReLU² -> down_proj -> post_expert_norm
    -> top-k weighted sum`, so peak scratch memory is bounded while exact gradients flow
    back into the trainable BF16 attention LoRAs.
  - Across multiple GPUs (e.g. 4× B300 or 8× B200/H200), layers are placed evenly by index
    with lightweight cross-GPU forward pre-hooks transferring activations across boundaries.
"""

import json
import re
import threading
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from ..safetensors_io import read_safetensors_header
from . import quant_kernels, quant_loader, quant_moe
from .quant_kernels import _HAS_TRITON, MXFP8_BLOCK, tl, triton


if _HAS_TRITON:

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
    """Gather experts `e_ids` and dequantize OCP MXFP4 (`uint8`) or MXFP8 (`float8_e4m3fn`)."""
    return quant_kernels._dequant_gather(weight, scale, None, e_ids, out_dtype, strict_quant=True)


def _ergo_dequant_chunk(dev: torch.device) -> int:
    return quant_kernels.expert_dequant_chunk(dev)


class FrozenQuantizedErgoExperts(nn.Module):
    """Drop-in replacement for `ErgoExperts` holding frozen native MXFP4 or MXFP8 3D expert
    tensors (`up_proj`, `up_proj_scale`, `down_proj`, `down_proj_scale`) and the frozen FP32
    per-expert `post_expert_norm`."""

    def __init__(self, num_experts: int, post_expert_norm: nn.Module, eps: float = 1e-12):
        super().__init__()
        self.num_experts = int(num_experts)
        self.post_expert_norm = post_expert_norm
        self.eps = float(getattr(post_expert_norm, "eps", eps))
        eps_val = self.eps
        self._moe_spec = quant_moe.TwoProjMoESpec(
            act_fwd=_relu_sq_fwd,
            act_bwd=_relu_sq_bwd,
            post_fwd=lambda y_raw, norm_w, e_c, w_c, in_dt, save_bwd: _post_expert_rmsnorm_fwd(
                y_raw, norm_w, e_c, w_c, eps_val, in_dt, save_inv_rms=save_bwd,
            ),
            post_bwd=lambda y_raw, inv_rms, dout_c, norm_w, e_c, w_c, in_dt, need_dx, need_drw: _post_expert_rmsnorm_bwd(
                y_raw, inv_rms, dout_c, norm_w, e_c, w_c, in_dt, need_dx=need_dx, need_drw=need_drw,
            ),
            aux_cols=1,
            aux_dtype=torch.float32,
            chunk_fn=_ergo_dequant_chunk,
            strict_quant=True,
        )
        self.register_buffer("up_proj", None, persistent=True)
        self.register_buffer("up_proj_scale", None, persistent=True)
        self.register_buffer("down_proj", None, persistent=True)
        self.register_buffer("down_proj_scale", None, persistent=True)

    def load_quant_buffer(self, name: str, tensor: torch.Tensor) -> None:
        self.register_buffer(name, tensor.contiguous(), persistent=True)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
        return quant_moe.run_frozen_two_proj_moe(
            hidden_states, top_k_index, top_k_weights,
            self.up_proj, self.up_proj_scale, None,
            self.down_proj, self.down_proj_scale, None,
            self.num_experts, self._moe_spec,
            post_weight=self.post_expert_norm.weight,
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
        if H != up_s_shape[2] * MXFP8_BLOCK or I != down_s_shape[2] * MXFP8_BLOCK:
            raise ValueError(
                f"ergo_quant: layer {l_idx} MXFP8 requires block size {MXFP8_BLOCK}, "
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
    weights = [_PLACE_MOE_LAYER if moe else _PLACE_DENSE_LAYER for moe in is_moe]
    return quant_loader.place_layers_weighted(
        weights, n_devices, embed_weight=_PLACE_EMBED, head_weight=_PLACE_HEAD,
    )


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

    devs = quant_loader.resolve_devices(devices)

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

    shards, _weight_map, shard_keys_map = quant_loader.discover_shards(src)
    _precheck_quant_expert_headers(src, shards, moe_layers, config)

    keep_fp32 = quant_loader.keep_fp32_patterns(model)

    def _needs_fp32(key: str) -> bool:
        return any(pat in key for pat in keep_fp32)

    def _src_key_dev(src_key: str) -> torch.device:
        em = _ERGO_QUANT_EXPERT_RE.match(src_key)
        if em:
            return layer_devices[int(em.group(1))]
        dst_key, _ = remap_ergo_key(src_key)
        return _target_dev_for(dst_key)

    loaded_keys: set[str] = set()
    model_lock = threading.Lock()

    def _load_one_shard(shard: str) -> int:
        local_expert_bufs = 0
        open_dev = quant_loader.shard_open_device(shard_keys_map.get(shard), devs, _src_key_dev)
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
                target = quant_loader.prepare_meta_tensor(
                    model, dst_key, t, force_fp32=_needs_fp32(dst_key), check_shape=True, tag="ergo_quant",
                )
                with model_lock:
                    quant_loader.assign_tensor(*target)
                    loaded_keys.add(dst_key)
        return local_expert_bufs

    n_expert_bufs = sum(quant_loader.stream_shards(shards, _load_one_shard, devices=devs))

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
            setattr(rotary, f"{layer_type}_attention_scaling", attention_scaling)

    for mod_name, mod in model.named_modules():
        for b_name, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type == "meta":
                if b_name == "qk_scale" and getattr(config, "global_attention_scale", None) is not None:
                    dev = _target_dev_for(f"{mod_name}.{b_name}")
                    mod._buffers[b_name] = torch.tensor(
                        float(config.global_attention_scale) ** 0.5, dtype=buf.dtype, device=dev,
                    )

    quant_loader.verify_no_meta_tensors(model, tag="ergo_quant", check_buffers=True)
    _validate_quant_experts(model, config)

    quant_loader.install_cross_gpu_hooks(
        model, model.model.layers, layer_devices, head_device, embed_device=embed_device,
    )
    model.eval()
    model.config.use_cache = False

    print(
        f"[distill/ergo_quant] Loaded native {method.upper()} {model_path} ({type(model).__name__}, "
        f"{len(loaded_keys)} dense tensors + {n_expert_bufs} frozen quant expert buffers across "
        f"{len(devs)} device(s)) in {time.time() - t0:.1f}s{quant_loader.format_vram_summary()}",
        flush=True,
    )
    return model


is_quantized_release = is_quantized_ergo_release
load_quantized_for_training = load_quantized_ergo_for_training
