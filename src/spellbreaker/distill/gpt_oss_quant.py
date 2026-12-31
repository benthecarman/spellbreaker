# SPDX-License-Identifier: MIT
"""Native frozen-MXFP4 GPT-OSS loader for attention-only LoRA training and exact KL.

OpenAI's `gpt-oss-20b` / `gpt-oss-120b` checkpoints store all routed MoE experts in 3D
packed OCP MXFP4 tensors (`gate_up_proj_{blocks,scales,bias}` and
`down_proj_{blocks,scales,bias}`), reducing `gpt-oss-20b` from ~42 GB (BF16) to ~13.8 GB.
Because `spellbreaker` freezes all routed experts and trains only BF16 decoder attention
LoRA projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`), we keep every `GptOssExperts`
module in native MXFP4 on GPU and dequantize one active expert at a time inside a custom
`autograd.Function` with exact analytical gradients for both `hidden_states` and
`routing_weights`.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open

from . import quant_kernels, quant_loader, quant_moe, targets


def _gpt_oss_swiglu_fwd(gate_up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    gate = gate_up[..., ::2].clamp(max=limit)
    up = gate_up[..., 1::2].clamp(min=-limit, max=limit)
    glu = gate * torch.sigmoid(gate * alpha)
    return (up + 1.0) * glu


def _gpt_oss_swiglu_bwd(
    d_act: torch.Tensor, gate_up: torch.Tensor, alpha: float, limit: float
) -> torch.Tensor:
    g_raw = gate_up[..., ::2].float()
    u_raw = gate_up[..., 1::2].float()
    g = g_raw.clamp(max=limit)
    u = u_raw.clamp(min=-limit, max=limit)
    sig = torch.sigmoid(g * alpha)
    glu = g * sig

    da = d_act.float()
    d_u = da * glu * ((u_raw >= -limit) & (u_raw <= limit))
    d_glu = da * (u + 1.0)
    d_g = d_glu * sig * (1.0 + g * alpha * (1.0 - sig)) * (g_raw <= limit)

    d_gu = torch.empty_like(gate_up, dtype=torch.float32)
    d_gu[..., ::2] = d_g
    d_gu[..., 1::2] = d_u
    return d_gu.to(gate_up.dtype)


class _FrozenMXFP4GptOssExpertsFn(torch.autograd.Function):
    """Exact forward and analytical backward through frozen MXFP4 `GptOssExperts`.

    Uses `quant_moe.route_tokens` + chunked fused Triton grouped GEMM (with automatic
    dequant-gather + `torch._grouped_mm` / CPU fallback) to eliminate per-expert Python
    loops and `.item()` CPU–GPU syncs while preserving per-expert `gu_bias`/`d_bias` and
    clamped interleaved SwiGLU with FP32 accumulation matching the exact per-expert reference.
    """

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        router_indices: torch.Tensor,
        routing_weights: torch.Tensor,
        gu_blocks: torch.Tensor,
        gu_scales: torch.Tensor,
        gu_bias: torch.Tensor,
        d_blocks: torch.Tensor,
        d_scales: torch.Tensor,
        d_bias: torch.Tensor,
        alpha: float,
        limit: float,
    ) -> torch.Tensor:
        need_dx = bool(ctx.needs_input_grad[0])
        need_drw = bool(ctx.needs_input_grad[2])
        num_experts = gu_blocks.shape[0]
        dev = hidden_states.device
        in_dtype = hidden_states.dtype
        out_dim = hidden_states.shape[-1]
        gu_dim = gu_blocks.shape[1]

        with torch.no_grad():
            order, tok_sorted, e_sorted, all_e_ids, all_starts, all_ends, active, off = quant_moe.route_tokens(
                router_indices, num_experts, need_e_sorted=True,
            )
            assert e_sorted is not None
            x_sorted = hidden_states[tok_sorted[:off]]
            w_sorted = routing_weights.reshape(-1)[order[:off]].float()
            next_states_f = torch.zeros_like(hidden_states, dtype=torch.float32)

            gu_sorted = (
                torch.empty((off, gu_dim), dtype=in_dtype, device=dev) if (need_dx and off > 0) else None
            )
            out_sorted = (
                torch.empty((off, out_dim), dtype=in_dtype, device=dev) if (need_drw and off > 0) else None
            )

            use_fused_gu = quant_kernels._can_use_fused_grouped_mm(x_sorted, gu_blocks, gu_scales, None, all_e_ids)
            use_fused_dn = quant_kernels._can_use_fused_grouped_mm(x_sorted, d_blocks, d_scales, None, all_e_ids)
            base_chunk = quant_kernels.expert_dequant_chunk(dev)
            chunk_sz = max(base_chunk, 64) if (use_fused_gu and use_fused_dn) else base_chunk

            gu_b = gu_bias if gu_bias.dtype == in_dtype else gu_bias.to(in_dtype)
            d_b = d_bias if d_bias.dtype == in_dtype else d_bias.to(in_dtype)

            for s in range(0, len(active), chunk_sz):
                chunk = active[s : s + chunk_sz]
                c0, c1 = chunk[0][1], chunk[-1][2]
                e_ids = all_e_ids[s : s + len(chunk)]
                starts_c = all_starts[s : s + len(chunk)] - c0
                offs = all_ends[s : s + len(chunk)] - c0
                max_m = max(s1 - s0 for _, s0, s1 in chunk)
                e_c = e_sorted[c0:c1]

                gu = quant_moe._quant_linear_chunk(
                    x_sorted[c0:c1], gu_blocks, gu_scales, None, e_ids, starts_c, offs, max_m, chunk, in_dtype,
                    use_fused=use_fused_gu, strict_quant=True,
                )
                gu = gu + gu_b[e_c]
                if gu_sorted is not None:
                    gu_sorted[c0:c1] = gu
                act = _gpt_oss_swiglu_fwd(gu, alpha, limit)
                del gu

                out_e = quant_moe._quant_linear_chunk(
                    act, d_blocks, d_scales, None, e_ids, starts_c, offs, max_m, chunk, in_dtype,
                    use_fused=use_fused_dn, strict_quant=True,
                )
                del act
                # `d_bias` is added inside `F.linear(act, w_d, d_bias[e])` BEFORE routing weight scaling.
                out_e = out_e + d_b[e_c]
                if out_sorted is not None:
                    out_sorted[c0:c1] = out_e
                weighted = out_e.float() * w_sorted[c0:c1, None]
                next_states_f.index_add_(0, tok_sorted[c0:c1], weighted)
                del out_e, weighted

        ctx.active = active
        ctx.off = off
        ctx.alpha = alpha
        ctx.limit = limit
        ctx.has_gu = gu_sorted is not None
        ctx.has_out = out_sorted is not None
        ctx.has_rw = need_dx
        ctx.x_shape, ctx.in_dtype, ctx.dev = tuple(hidden_states.shape), in_dtype, dev
        ctx.rw_shape, ctx.rw_dtype, ctx.rw_dev = (
            tuple(routing_weights.shape), routing_weights.dtype, routing_weights.device,
        )
        if need_dx or need_drw:
            saved: list[torch.Tensor] = [
                order, tok_sorted, gu_blocks, gu_scales, d_blocks, d_scales, all_e_ids, all_starts, all_ends,
            ]
            if need_dx:
                saved.append(routing_weights)
            if gu_sorted is not None:
                saved.append(gu_sorted)
            if out_sorted is not None:
                saved.append(out_sorted)
            ctx.save_for_backward(*saved)
        return next_states_f.to(in_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dx = bool(ctx.needs_input_grad[0])
        need_drw = bool(ctx.needs_input_grad[2])
        if not (need_dx or need_drw):
            return (None,) * 11

        saved = ctx.saved_tensors
        order, tok_sorted, gu_blocks, gu_scales, d_blocks, d_scales, all_e_ids, all_starts, all_ends = saved[:9]
        pos = 9
        routing_weights = saved[pos] if ctx.has_rw else None
        if ctx.has_rw:
            pos += 1
        gu_sorted = saved[pos] if ctx.has_gu else None
        if ctx.has_gu:
            pos += 1
        out_sorted = saved[pos] if ctx.has_out else None

        active = ctx.active
        off = ctx.off
        alpha = ctx.alpha
        limit = ctx.limit
        in_dtype = ctx.in_dtype
        dev = ctx.dev

        with torch.no_grad():
            grad_x_f = torch.zeros(ctx.x_shape, dtype=torch.float32, device=dev) if need_dx else None
            grad_rw_flat = (
                torch.zeros(math.prod(ctx.rw_shape), dtype=torch.float32, device=ctx.rw_dev)
                if need_drw else None
            )
            if off > 0:
                w_sorted = routing_weights.reshape(-1)[order[:off]].float() if routing_weights is not None else None
                use_fused_dn = need_dx and quant_kernels._can_use_fused_grouped_mm(
                    gu_sorted, d_blocks, d_scales, None, all_e_ids,
                )
                use_fused_gu = need_dx and quant_kernels._can_use_fused_grouped_mm(
                    gu_sorted, gu_blocks, gu_scales, None, all_e_ids,
                )
                base_chunk = quant_kernels.expert_dequant_chunk(dev)
                chunk_sz = max(base_chunk, 64) if (use_fused_dn and use_fused_gu) else base_chunk

                for s in range(0, len(active), chunk_sz):
                    chunk = active[s : s + chunk_sz]
                    c0, c1 = chunk[0][1], chunk[-1][2]
                    e_ids = all_e_ids[s : s + len(chunk)]
                    starts_c = all_starts[s : s + len(chunk)] - c0
                    offs = all_ends[s : s + len(chunk)] - c0
                    max_m = max(s1 - s0 for _, s0, s1 in chunk)

                    dout_c = grad_out[tok_sorted[c0:c1]].float()
                    if need_drw:
                        assert grad_rw_flat is not None and out_sorted is not None
                        grad_rw_flat[order[c0:c1]] = (dout_c * out_sorted[c0:c1].float()).sum(dim=-1)
                    if need_dx:
                        assert grad_x_f is not None and w_sorted is not None and gu_sorted is not None
                        d_out_c = (dout_c * w_sorted[c0:c1, None]).to(in_dtype)
                        d_act = quant_moe._quant_matmul_chunk(
                            d_out_c, d_blocks, d_scales, None, e_ids, starts_c, offs, max_m, chunk, in_dtype,
                            use_fused=use_fused_dn, strict_quant=True,
                        )
                        del d_out_c
                        d_gu = _gpt_oss_swiglu_bwd(d_act, gu_sorted[c0:c1], alpha, limit)
                        del d_act
                        dx_c = quant_moe._quant_matmul_chunk(
                            d_gu, gu_blocks, gu_scales, None, e_ids, starts_c, offs, max_m, chunk, in_dtype,
                            use_fused=use_fused_gu, strict_quant=True,
                        )
                        grad_x_f.index_add_(0, tok_sorted[c0:c1], dx_c.float())
                        del d_gu, dx_c
                    del dout_c

            grad_x = grad_x_f.to(in_dtype) if grad_x_f is not None else None
            grad_w = grad_rw_flat.view(ctx.rw_shape).to(ctx.rw_dtype) if grad_rw_flat is not None else None

        return grad_x, None, grad_w, None, None, None, None, None, None, None, None


class FrozenMXFP4GptOssExperts(nn.Module):
    """Drop-in frozen MXFP4 replacement for `transformers.models.gpt_oss.GptOssExperts`."""

    def __init__(self, config):
        super().__init__()
        self.intermediate_size = int(config.intermediate_size)
        self.num_experts = int(config.num_local_experts)
        self.hidden_size = int(config.hidden_size)
        self.alpha = float(getattr(config, "swiglu_alpha", 1.702))
        self.limit = float(getattr(config, "swiglu_limit", 7.0))
        self.register_buffer("gate_up_proj_blocks", None, persistent=True)
        self.register_buffer("gate_up_proj_scales", None, persistent=True)
        self.register_buffer("gate_up_proj_bias", None, persistent=True)
        self.register_buffer("down_proj_blocks", None, persistent=True)
        self.register_buffer("down_proj_scales", None, persistent=True)
        self.register_buffer("down_proj_bias", None, persistent=True)

    def load_quant(
        self,
        gu_blocks: torch.Tensor,
        gu_scales: torch.Tensor,
        gu_bias: torch.Tensor,
        d_blocks: torch.Tensor,
        d_scales: torch.Tensor,
        d_bias: torch.Tensor,
    ) -> None:
        # Checkpoint stores `[E, out, n_groups, 16]`; flatten last 2 dims -> `[E, out, in // 2]`.
        if gu_blocks.ndim == 4:
            gu_blocks = gu_blocks.flatten(-2)
        if d_blocks.ndim == 4:
            d_blocks = d_blocks.flatten(-2)
        self._buffers["gate_up_proj_blocks"] = gu_blocks.contiguous()
        self._buffers["gate_up_proj_scales"] = gu_scales.contiguous()
        self._buffers["gate_up_proj_bias"] = gu_bias.contiguous()
        self._buffers["down_proj_blocks"] = d_blocks.contiguous()
        self._buffers["down_proj_scales"] = d_scales.contiguous()
        self._buffers["down_proj_bias"] = d_bias.contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_indices: torch.Tensor | None = None,
        routing_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _FrozenMXFP4GptOssExpertsFn.apply(
            hidden_states,
            router_indices,
            routing_weights,
            self.gate_up_proj_blocks,
            self.gate_up_proj_scales,
            self.gate_up_proj_bias,
            self.down_proj_blocks,
            self.down_proj_scales,
            self.down_proj_bias,
            self.alpha,
            self.limit,
        )


def is_quantized_release(model_path: str) -> bool:
    """Whether `model_path` is a local native MXFP4 `gpt_oss` checkpoint."""
    rel = Path(model_path)
    cfg_path = rel / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if cfg.get("model_type") != "gpt_oss":
        return False
    qcfg = cfg.get("quantization_config") or {}
    if str(qcfg.get("quant_method") or "").lower() != "mxfp4":
        return False
    try:
        wmap = targets._shard_index(rel)
    except Exception:
        return False
    return any(k.endswith(".mlp.experts.gate_up_proj_blocks") for k in wmap)


def load_quantized_for_training(model_path: str, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """Load an MXFP4 `gpt_oss` checkpoint with frozen native-MXFP4 experts and BF16 attention."""
    from transformers import AutoConfig, AutoModelForCausalLM

    t0 = time.time()
    rel = Path(model_path)
    weight_map = targets._shard_index(rel)
    config = AutoConfig.from_pretrained(model_path)
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)

    expert_mods: dict[str, FrozenMXFP4GptOssExperts] = {}
    for mod_name, mod in list(model.named_modules()):
        if mod_name.endswith(".mlp.experts") and f"{mod_name}.gate_up_proj_blocks" in weight_map:
            rep = FrozenMXFP4GptOssExperts(config)
            parent, attr = targets._parent_and_attr(model, mod_name)
            setattr(parent, attr, rep)
            expert_mods[mod_name] = rep

    devices = quant_loader.resolve_devices()
    layers = getattr(getattr(model, "model", model), "layers", None)
    n_layers = len(layers) if layers is not None else 0
    layer_devices = quant_loader.place_layers_uniform(n_layers, devices) if n_layers > 0 else []

    def dev_for(name: str) -> torch.device:
        if len(devices) == 1:
            return devices[0]
        parts = name.split(".")
        if "layers" in parts and layer_devices:
            idx = int(parts[parts.index("layers") + 1])
            return layer_devices[min(len(layer_devices) - 1, idx)]
        if name.startswith(("lm_head", "model.norm")):
            return devices[-1]
        return devices[0]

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

    expert_fields = (
        "gate_up_proj_blocks",
        "gate_up_proj_scales",
        "gate_up_proj_bias",
        "down_proj_blocks",
        "down_proj_scales",
        "down_proj_bias",
    )

    def _match_expert_key(k: str) -> tuple[str, str] | None:
        for suf in expert_fields:
            dot_suf = f".{suf}"
            if k.endswith(dot_suf):
                base = k[: -len(dot_suf)]
                if base in expert_mods:
                    return base, suf
        return None

    by_shard: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        by_shard.setdefault(sh, []).append(k)

    pending: dict[str, dict[str, torch.Tensor]] = {}
    state_lock = threading.Lock()

    def _load_one_shard(item: tuple[str, list[str]]) -> None:
        shard, keys = item
        open_dev = quant_loader.shard_open_device(keys, devices, dev_for)
        with safe_open(str(rel / shard), framework="pt", device=open_dev) as f:
            for k in keys:
                matched = _match_expert_key(k)
                if matched is not None:
                    base, field = matched
                    dev = dev_for(base)
                    t = f.get_tensor(k)
                    if field.endswith("_bias") and t.dtype != dtype:
                        t = t.to(dtype=dtype)
                    if t.device != dev:
                        t = t.to(device=dev, non_blocking=(dev.type == "cuda"))
                    bag = None
                    with state_lock:
                        slot = pending.setdefault(base, {})
                        slot[field] = t
                        if len(slot) == len(expert_fields):
                            bag = pending.pop(base)
                    if bag is not None:
                        expert_mods[base].load_quant(
                            bag["gate_up_proj_blocks"],
                            bag["gate_up_proj_scales"],
                            bag["gate_up_proj_bias"],
                            bag["down_proj_blocks"],
                            bag["down_proj_scales"],
                            bag["down_proj_bias"],
                        )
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

    quant_loader.stream_shards(sorted(by_shard.items()), _load_one_shard, devices=devices)

    if pending:
        raise RuntimeError(f"gpt_oss_quant: incomplete expert tensors for {sorted(pending)}")
    missing_experts = [n for n, m in expert_mods.items() if m.gate_up_proj_blocks is None]
    if missing_experts:
        raise RuntimeError(f"gpt_oss_quant: uninitialized experts {missing_experts}")

    # Re-instantiate rotary_emb off meta device so YaRN `inv_freq`, `original_inv_freq`,
    # and `attention_scaling` match `GptOssForCausalLM` bit-for-bit across transformers versions.
    inner = getattr(model, "model", model)
    rotary = getattr(inner, "rotary_emb", None)
    if rotary is not None:
        inner.rotary_emb = type(rotary)(rotary.config).to(devices[0])

    # Materialize any remaining non-checkpoint meta buffers on the right device.
    for b_name, b in list(model.named_buffers()):
        if b is not None and b.is_meta:
            parent, attr = targets._parent_and_attr(model, b_name)
            parent._buffers[attr] = torch.zeros(b.shape, dtype=b.dtype, device=dev_for(b_name))

    quant_loader.verify_no_meta_tensors(model, tag="gpt_oss_quant")

    if len(devices) > 1 and layers is not None:
        quant_loader.install_cross_gpu_hooks(
            model, layers, layer_devices, head_device=devices[-1], embed_device=devices[0]
        )

    model.eval()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    print(
        f"[gpt_oss_quant] Loaded {model_path} ({len(expert_mods)} frozen MXFP4 expert layers, "
        f"devices={[str(d) for d in devices]}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return model
