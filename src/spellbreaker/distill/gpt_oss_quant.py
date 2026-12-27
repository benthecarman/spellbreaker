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
import threading
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from . import quant_experts, quant_loader, targets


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

    Dequantizes one active expert at a time (~33 MB peak scratch on gpt-oss-20b) and
    recomputes per-expert intermediates in backward so activation memory stays flat.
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
        num_experts = gu_blocks.shape[0]
        dtype = hidden_states.dtype
        next_states = torch.zeros_like(hidden_states)

        with torch.no_grad():
            expert_mask = F.one_hot(router_indices, num_classes=num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for row in expert_hit:
                e = int(row[0].item())
                top_k_pos, token_idx = torch.where(expert_mask[e])
                x_e = hidden_states[token_idx]
                w_gu = quant_experts.dequant_mxfp4(gu_blocks[e], gu_scales[e], out_dtype=dtype)
                gu = F.linear(x_e, w_gu, gu_bias[e])
                del w_gu
                act = _gpt_oss_swiglu_fwd(gu, alpha, limit)
                del gu
                w_d = quant_experts.dequant_mxfp4(d_blocks[e], d_scales[e], out_dtype=dtype)
                out_e = F.linear(act, w_d, d_bias[e])
                del w_d, act
                weighted = out_e * routing_weights[token_idx, top_k_pos, None]
                next_states.index_add_(0, token_idx, weighted.to(dtype))

        ctx.save_for_backward(
            hidden_states, router_indices, routing_weights,
            gu_blocks, gu_scales, gu_bias,
            d_blocks, d_scales, d_bias,
        )
        ctx.alpha = alpha
        ctx.limit = limit
        return next_states

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_x = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[2]
        if not (need_x or need_w):
            return (None,) * 11

        (
            hidden_states, router_indices, routing_weights,
            gu_blocks, gu_scales, gu_bias,
            d_blocks, d_scales, d_bias,
        ) = ctx.saved_tensors
        alpha = ctx.alpha
        limit = ctx.limit
        num_experts = gu_blocks.shape[0]
        dtype = hidden_states.dtype

        grad_x = torch.zeros_like(hidden_states) if need_x else None
        grad_w = torch.zeros_like(routing_weights) if need_w else None

        with torch.no_grad():
            expert_mask = F.one_hot(router_indices, num_classes=num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for row in expert_hit:
                e = int(row[0].item())
                top_k_pos, token_idx = torch.where(expert_mask[e])
                x_e = hidden_states[token_idx]
                dy_e = grad_out[token_idx]
                rw_e = routing_weights[token_idx, top_k_pos]

                w_gu = quant_experts.dequant_mxfp4(gu_blocks[e], gu_scales[e], out_dtype=dtype)
                gu = F.linear(x_e, w_gu, gu_bias[e])
                act = _gpt_oss_swiglu_fwd(gu, alpha, limit)
                w_d = quant_experts.dequant_mxfp4(d_blocks[e], d_scales[e], out_dtype=dtype)

                if need_w:
                    out_e = F.linear(act, w_d, d_bias[e])
                    gw_e = (dy_e.float() * out_e.float()).sum(dim=-1).to(routing_weights.dtype)
                    grad_w[token_idx, top_k_pos] = gw_e
                    del out_e

                if need_x:
                    d_out_e = (dy_e.float() * rw_e.float().unsqueeze(-1)).to(dtype)
                    d_act = d_out_e @ w_d
                    del d_out_e, w_d
                    d_gu = _gpt_oss_swiglu_bwd(d_act, gu, alpha, limit)
                    del d_act, gu
                    dx_e = d_gu @ w_gu
                    grad_x.index_add_(0, token_idx, dx_e.to(dtype))
                    del d_gu, dx_e
                else:
                    del w_d, gu
                del w_gu, act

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
