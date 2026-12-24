# SPDX-License-Identifier: MIT
"""Native frozen-NVFP4 / frozen-MXFP8 Inkling 2 loader for attention-only LoRA training.

Inkling 2 Small (594B) is 367 GB in its native NVFP4 (layers 0-39) + MXFP8 (layers 40-47)
release, but ~1.15 TB if dequantized to BF16. Because `spellbreaker distill` freezes all
384 routed experts per layer and only trains BF16 attention LoRA projections (< 1 GB
optimizer state), we never need BF16 copies of the experts in VRAM or on disk:

  - Every `layer.mlp.experts` module is replaced with `FrozenQuantizedInkling2Experts`,
    storing the release's exact `uint8` (NVFP4) or `float8_e4m3fn` (MXFP8) expert weights
    and block scales as frozen buffers (~18 GB total on Mini; ~367 GB total on Small).
  - Active experts run through `quant_moe`'s shared frozen-MoE autograd engine so peak
    scratch VRAM stays bounded and exact gradients flow through the native quantized
    forward pass back into the trainable attention LoRAs.
  - Across multiple GPUs (e.g. 2x B300 or 4x B200), layers are placed evenly by index with
    lightweight forward pre-hooks transferring activations across GPU boundaries.
"""

import json
import re
import threading
import time
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open

from . import quant_loader, quant_moe
from .quant_kernels import (
    _HAS_TRITON,
    _dequant_gather as _dequant_gather,
    _dequant_gather_mxfp8 as _dequant_gather_mxfp8,
    _dequant_gather_nvfp4 as _dequant_gather_nvfp4,
    tl,
    triton,
)


if _HAS_TRITON:

    @triton.jit
    def _softcapped_swiglu_fwd_kernel(
        gu_ptr,
        out_ptr,
        I,
        stride_gur,
        stride_or,
        s_g,
        s_u,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        ib = tl.program_id(1)
        i_offs = ib * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = i_offs < I
        base = gu_ptr + row * stride_gur
        g = tl.load(base + (2 * i_offs), mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base + (2 * i_offs + 1), mask=mask, other=0.0).to(tl.float32)
        gs = tl.extra.cuda.libdevice.tanh(g / s_g) * s_g
        us = tl.extra.cuda.libdevice.tanh(u / s_u) * s_u
        act = gs * tl.sigmoid(g) * us
        tl.store(out_ptr + row * stride_or + i_offs, act.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _softcapped_swiglu_bwd_kernel(
        gu_ptr,
        dact_ptr,
        dgu_ptr,
        I,
        stride_gur,
        stride_dar,
        stride_dgur,
        s_g,
        s_u,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        ib = tl.program_id(1)
        i_offs = ib * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = i_offs < I
        base = gu_ptr + row * stride_gur
        g = tl.load(base + (2 * i_offs), mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base + (2 * i_offs + 1), mask=mask, other=0.0).to(tl.float32)
        dact = tl.load(dact_ptr + row * stride_dar + i_offs, mask=mask, other=0.0).to(tl.float32)

        tg = tl.extra.cuda.libdevice.tanh(g / s_g)
        gs = tg * s_g
        sig = tl.sigmoid(g)
        tu = tl.extra.cuda.libdevice.tanh(u / s_u)
        us = tu * s_u
        dg = dact * us * sig * ((1.0 - tg * tg) + gs * (1.0 - sig))
        du = dact * (gs * sig) * (1.0 - tu * tu)

        dgu = tl.interleave(dg, du).to(dgu_ptr.dtype.element_ty)
        out_offs = ib * (2 * BLOCK_I) + tl.arange(0, 2 * BLOCK_I)
        tl.store(dgu_ptr + row * stride_dgur + out_offs, dgu, mask=out_offs < (2 * I))


def _softcapped_swiglu_fwd(gu: torch.Tensor, s_g: float, s_u: float) -> torch.Tensor:
    if _HAS_TRITON and gu.is_cuda and gu.shape[0] > 0:
        gu_c = gu.contiguous()
        M, I2 = gu_c.shape
        I = I2 // 2
        with torch.cuda.device(gu_c.device):
            out = torch.empty((M, I), dtype=gu_c.dtype, device=gu_c.device)
            BLOCK_I = min(1024, triton.next_power_of_2(max(64, I)))
            grid = (M, (I + BLOCK_I - 1) // BLOCK_I)
            _softcapped_swiglu_fwd_kernel[grid](
                gu_c, out, I, gu_c.stride(0), out.stride(0), float(s_g), float(s_u), BLOCK_I=BLOCK_I,
            )
        return out
    g = gu[..., 0::2].float()
    u = gu[..., 1::2].float()
    return (torch.tanh(g / s_g) * s_g * torch.sigmoid(g) * (torch.tanh(u / s_u) * s_u)).to(gu.dtype)


def _softcapped_swiglu_bwd(gu: torch.Tensor, dact: torch.Tensor, s_g: float, s_u: float) -> torch.Tensor:
    if _HAS_TRITON and gu.is_cuda and dact.is_cuda and gu.shape[0] > 0:
        gu_c = gu.contiguous()
        da_c = dact.contiguous()
        M, I2 = gu_c.shape
        I = I2 // 2
        with torch.cuda.device(gu_c.device):
            dgu = torch.empty((M, I2), dtype=gu_c.dtype, device=gu_c.device)
            BLOCK_I = min(1024, triton.next_power_of_2(max(64, I)))
            grid = (M, (I + BLOCK_I - 1) // BLOCK_I)
            _softcapped_swiglu_bwd_kernel[grid](
                gu_c, da_c, dgu, I, gu_c.stride(0), da_c.stride(0), dgu.stride(0),
                float(s_g), float(s_u), BLOCK_I=BLOCK_I,
            )
        return dgu
    g = gu[..., 0::2].float()
    u = gu[..., 1::2].float()
    tg = torch.tanh(g / s_g)
    gs = tg * s_g
    sig = torch.sigmoid(g)
    tu = torch.tanh(u / s_u)
    us = tu * s_u
    gs_sig = gs * sig
    dact_f = dact.float()
    dg = dact_f * us * sig * ((1.0 - tg * tg) + gs * (1.0 - sig))
    du = dact_f * gs_sig * (1.0 - tu * tu)
    return torch.stack((dg, du), dim=-1).flatten(-2).to(gu.dtype)


EXPERT_DEQUANT_CHUNK = 16
_EXPERT_CHUNK_CACHE: dict[int, tuple[float, int]] = {}
_EXPERT_CHUNK_TTL_S = 10.0


def _expert_dequant_chunk(device: torch.device, *, use_cache: bool = False) -> int:
    """Keep active-expert dequantization chunk at 16 unless free VRAM (including reusable
    caching-allocator headroom) on `device` is >= 40 GiB (capped at 32), while respecting
    explicit overrides of `EXPERT_DEQUANT_CHUNK`."""
    if EXPERT_DEQUANT_CHUNK != 16 or device.type != "cuda" or not torch.cuda.is_available():
        return EXPERT_DEQUANT_CHUNK
    idx = 0 if device.index is None else int(device.index)
    if use_cache:
        hit = _EXPERT_CHUNK_CACHE.get(idx)
        now = time.monotonic()
        if hit is not None and (now - hit[0]) < _EXPERT_CHUNK_TTL_S:
            return hit[1]
    try:
        free_b, _ = torch.cuda.mem_get_info(idx)
        cached_free = 0
        try:
            cached_free = max(0, int(torch.cuda.memory_reserved(idx)) - int(torch.cuda.memory_allocated(idx)))
        except Exception:
            cached_free = 0
        free_gib = (free_b + cached_free) / (1024**3)
    except Exception:
        free_gib = 0.0
    chunk = 32 if free_gib >= 40.0 else 16
    if use_cache:
        _EXPERT_CHUNK_CACHE[idx] = (time.monotonic(), chunk)
    return chunk


def _make_inkling2_spec(act_fn: nn.Module) -> quant_moe.TwoProjMoESpec:
    if hasattr(act_fn, "gate_softcap") and hasattr(act_fn, "up_softcap"):
        s_g = float(act_fn.gate_softcap.softcap)
        s_u = float(act_fn.up_softcap.softcap)

        def act_fwd(gu: torch.Tensor) -> torch.Tensor:
            return _softcapped_swiglu_fwd(gu, s_g, s_u)

        def act_bwd(dact: torch.Tensor, gu: torch.Tensor) -> torch.Tensor:
            return _softcapped_swiglu_bwd(gu, dact, s_g, s_u)
    else:

        def act_fwd(gu: torch.Tensor) -> torch.Tensor:
            return act_fn(gu[..., 0::2], gu[..., 1::2])

        def act_bwd(dact: torch.Tensor, gu: torch.Tensor) -> torch.Tensor:
            with torch.enable_grad():
                g_req = gu[..., 0::2].detach().requires_grad_(True)
                u_req = gu[..., 1::2].detach().requires_grad_(True)
                act_g = act_fn(g_req, u_req)
                dg, du = torch.autograd.grad(act_g, (g_req, u_req), dact)
            return torch.stack((dg, du), dim=-1).flatten(-2).to(gu.dtype)

    return quant_moe.TwoProjMoESpec(
        act_fwd=act_fwd,
        act_bwd=act_bwd,
        chunk_fn=lambda dev: _expert_dequant_chunk(dev, use_cache=True),
        strict_quant=False,
    )


class FrozenQuantizedInkling2Experts(nn.Module):
    """Drop-in replacement for `Inkling2Experts` / `Inkling2LoopExperts` holding frozen
    native NVFP4 or MXFP8 tensors directly from the release checkpoint."""

    def __init__(self, num_experts: int, act_fn: nn.Module):
        super().__init__()
        self.num_experts = int(num_experts)
        self.act_fn = act_fn
        self._moe_spec = _make_inkling2_spec(act_fn)
        # Registered as buffers when loaded from safetensors (zero trainable params).
        self.register_buffer("w13_weight", None, persistent=True)
        self.register_buffer("w13_weight_scale", None, persistent=True)
        self.register_buffer("w13_weight_amax", None, persistent=True)
        self.register_buffer("w13_weight_outer_scale_denominator", None, persistent=True)
        self.register_buffer("w13_weight_factor", None, persistent=False)
        self.register_buffer("w2_weight", None, persistent=True)
        self.register_buffer("w2_weight_scale", None, persistent=True)
        self.register_buffer("w2_weight_amax", None, persistent=True)
        self.register_buffer("w2_weight_outer_scale_denominator", None, persistent=True)
        self.register_buffer("w2_weight_factor", None, persistent=False)

    def load_quant_buffer(self, suffix: str, tensor: torch.Tensor) -> None:
        self.register_buffer(suffix, tensor.contiguous(), persistent=True)
        for prefix in ("w13_weight", "w2_weight"):
            amax = getattr(self, f"{prefix}_amax", None)
            denom = getattr(self, f"{prefix}_outer_scale_denominator", None)
            if amax is not None and denom is not None:
                self.register_buffer(
                    f"{prefix}_factor",
                    (amax.float() / denom.float().squeeze()).contiguous(),
                    persistent=False,
                )

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
        return quant_moe.run_frozen_two_proj_moe(
            hidden_states, top_k_index, top_k_weights,
            self.w13_weight, self.w13_weight_scale, self.w13_weight_factor,
            self.w2_weight, self.w2_weight_scale, self.w2_weight_factor,
            self.num_experts, self._moe_spec,
        )


# Exact key-renaming rules mirroring transformers' `inkling2_loop_text` + `inkling2_text` mapping.
# Supports both newer nested-attention transformers (`q_proj.linear`, `o_proj.gate_proj`) and
# flat-attention transformers (`109a7d19b`: `q_proj`, `gate_proj`).
# Note: `controllers.*` rules MUST run BEFORE `.attn.` -> `.self_attn.`.
_TEXT_RENAMES_COMMON: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"^model\.llm\.unembed\."), "lm_head."),
    (re.compile(r"^model\.llm\."), "model."),
    (re.compile(r"controllers\.attn\."), "q_message_gate."),
    (re.compile(r"controllers\.k\."), "k_message_gate."),
    (re.compile(r"controllers\.v\."), "v_message_gate."),
    (re.compile(r"controllers\.mlp\."), "mlp_message_gate."),
    (re.compile(r"_message_gate\.down_weight"), "_message_gate.down_proj.weight"),
    (re.compile(r"_message_gate\.gain_weight"), "_message_gate.message_gate_proj.weight"),
    (re.compile(r"_message_gate\.forget_weight"), "_message_gate.forget_gate_proj.weight"),
    (re.compile(r"embed\.weight$"), "embed_tokens.weight"),
    (re.compile(r"embed_norm\."), "embed_tokens.embed_norm."),
    (re.compile(r"mlp\.gate\.bias$"), "mlp.gate.e_score_correction_bias"),
    (re.compile(r"\.attn\."), ".self_attn."),
)
_TEXT_RENAMES_NESTED: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"self_attn\.wq_du"), "self_attn.q_proj.linear"),
    (re.compile(r"self_attn\.wk_dv"), "self_attn.k_proj.linear"),
    (re.compile(r"self_attn\.wv_dv"), "self_attn.v_proj.linear"),
    (re.compile(r"self_attn\.k_sconv\."), "self_attn.k_proj.sconv."),
    (re.compile(r"self_attn\.v_sconv\."), "self_attn.v_proj.sconv."),
    (re.compile(r"self_attn\.rel_logits_proj\."), "self_attn.relative_position_bias."),
    (re.compile(r"self_attn\.wr_du"), "self_attn.relative_position_bias.linear"),
    (re.compile(r"self_attn\.q_l2_clip\."), "self_attn.q_proj.norm."),
    (re.compile(r"self_attn\.rel_l2_clip\."), "self_attn.relative_position_bias.norm."),
    (re.compile(r"self_attn\.wo_ud"), "self_attn.o_proj.linear"),
    (re.compile(r"self_attn\.gate_attn"), "self_attn.o_proj.gate_proj"),
    (re.compile(r"self_attn\.attn_sink_proj"), "self_attn.sink_proj"),
)
_TEXT_RENAMES_FLAT: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"self_attn\.wq_du"), "self_attn.q_proj"),
    (re.compile(r"self_attn\.wk_dv"), "self_attn.k_proj"),
    (re.compile(r"self_attn\.wv_dv"), "self_attn.v_proj"),
    (re.compile(r"self_attn\.wr_du"), "self_attn.r_proj"),
    (re.compile(r"self_attn\.wo_ud"), "self_attn.o_proj"),
    (re.compile(r"self_attn\.gate_attn"), "self_attn.gate_proj"),
    (re.compile(r"self_attn\.attn_sink_proj"), "self_attn.sink_proj"),
)
_TEXT_RENAMES_TAIL: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"attn_sconv\."), "post_attention_convolution."),
    (re.compile(r"mlp_sconv\."), "post_mlp_convolution."),
    (re.compile(r"(convolution|sconv)\.weight(?!_)"), r"\1.conv1d.weight"),
    (re.compile(r"(convolution|sconv)\.static_w"), r"\1.static_weight"),
    (re.compile(r"(convolution|sconv)\.weight_proj"), r"\1.weight_proj.weight"),
    (re.compile(r"mlp_norm"), "post_attention_layernorm"),
    (re.compile(r"attn_norm"), "input_layernorm"),
    (re.compile(r"(q|k|v)_input_norm"), r"\1_input_layernorm"),
    (re.compile(r"attn_res\.mlp_queries\.(\d+)"), r"layers.\1.mlp_input.query"),
    (re.compile(r"attn_res\.output_query"), "final_input.query"),
)
_ATTN_QUERY_RE = re.compile(r"attn_res\.attn_queries\.(\d+)")
_EXPERT_RE = re.compile(r"^model\.llm\.layers\.(\d+)\.mlp\.experts\.(w(?:13|2)_weight(?:_scale|_amax|_outer_scale_denominator)?)$")


def remap_inkling2_text_key(src_key: str, *, nested_attn: bool = True) -> str | None:
    """Map a release checkpoint tensor name to its `Inkling2*ForCausalLM` state_dict key.
    Returns `None` for non-text (vision) tensors."""
    if src_key.startswith("model.visual."):
        return None
    k = src_key
    mid = _TEXT_RENAMES_NESTED if nested_attn else _TEXT_RENAMES_FLAT
    for rx, repl in _TEXT_RENAMES_COMMON + mid + _TEXT_RENAMES_TAIL:
        k = rx.sub(repl, k)
    m = _ATTN_QUERY_RE.search(k)
    if m:
        idx = int(m.group(1)) + 1
        k = _ATTN_QUERY_RE.sub(f"layers.{idx}.attention_input.query", k)
    return k


def is_quantized_inkling2_release(model_path: str) -> bool:
    """Whether `model_path` is a local native NVFP4/MXFP8 Inkling 2 release checkpoint."""
    p = Path(model_path)
    cfg_p = p / "config.json"
    if not cfg_p.is_file():
        return False
    cfg = json.loads(cfg_p.read_text())
    mtype = cfg.get("model_type") or ""
    if mtype not in ("inkling2", "inkling2_loop", "inkling2_text", "inkling2_loop_text"):
        return False
    return (p / "hf_quant_config.json").is_file()


_tensor_version = quant_loader.tensor_version
_move_tree = quant_loader.mv_tree


def _install_pipeline_hooks(model: nn.Module, layer_devices: list[torch.device],
                            head_device: torch.device) -> None:
    """Move activations across GPU boundaries when Inkling 2 layers span multiple GPUs."""
    quant_loader.install_cross_gpu_hooks(
        model, model.model.layers, layer_devices, head_device, extra_head_modules=("final_input",),
    )


def load_quantized_inkling2_for_training(model_path: str, dtype: torch.dtype = torch.bfloat16,
                                         devices: list[str] | None = None) -> nn.Module:
    """Load an Inkling 2 Mini or Small native NVFP4/MXFP8 release directly for BF16
    attention-only LoRA training without dequantizing experts to BF16."""
    from transformers import AutoConfig, AutoModelForCausalLM

    t0 = time.time()
    src = Path(model_path)
    full_cfg = AutoConfig.from_pretrained(model_path)
    text_cfg = full_cfg.get_text_config()
    text_cfg.use_cache = False

    devs = quant_loader.resolve_devices(devices)

    # Build text-only causal LM skeleton on meta device (0 MB allocated).
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(text_cfg, dtype=dtype)

    layer_devices = quant_loader.place_layers_uniform(len(model.model.layers), devs)
    embed_device = devs[0]
    head_device = devs[-1]

    # Replace every BF16 expert container with our frozen quantized expert wrapper.
    for layer in model.model.layers:
        orig_experts = layer.mlp.experts
        layer.mlp.experts = FrozenQuantizedInkling2Experts(orig_experts.num_experts, orig_experts.act_fn)

    def _target_dev_for(key: str) -> torch.device:
        m = re.match(r"^model\.layers\.(\d+)\.", key)
        if m:
            return layer_devices[int(m.group(1))]
        if key.startswith(("lm_head.", "model.norm.", "model.final_input.")):
            return head_device
        return embed_device

    shards, _weight_map, shard_keys_map = quant_loader.discover_shards(src)
    nested_attn = hasattr(model.model.layers[0].self_attn.o_proj, "linear")
    keep_fp32 = quant_loader.keep_fp32_patterns(model)

    def _needs_fp32(key: str) -> bool:
        return any(pat in key for pat in keep_fp32)

    def _src_key_dev(src_key: str) -> torch.device | None:
        em = _EXPERT_RE.match(src_key)
        if em:
            return layer_devices[int(em.group(1))]
        if src_key.endswith(("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries")):
            return embed_device
        dst_key = remap_inkling2_text_key(src_key, nested_attn=nested_attn)
        return _target_dev_for(dst_key) if dst_key is not None else None

    loaded_keys: set[str] = set()
    loop_msg_q: dict[str, torch.Tensor] = {}
    model_lock = threading.Lock()

    def _load_one_shard(shard: str) -> int:
        local_expert_bufs = 0
        open_dev = quant_loader.shard_open_device(shard_keys_map.get(shard), devs, _src_key_dev)
        with safe_open(str(src / shard), framework="pt", device=open_dev) as f:
            for src_key in f.keys():
                em = _EXPERT_RE.match(src_key)
                if em:
                    l_idx, suffix = int(em.group(1)), em.group(2)
                    t = f.get_tensor(src_key)
                    t_dev = layer_devices[l_idx]
                    if t.device != t_dev:
                        t = t.to(t_dev, non_blocking=(t_dev.type == "cuda"))
                    with model_lock:
                        model.model.layers[l_idx].mlp.experts.load_quant_buffer(suffix, t)
                    local_expert_bufs += 1
                    continue
                if src_key.endswith(("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries")):
                    t = f.get_tensor(src_key)
                    with model_lock:
                        loop_msg_q[src_key.rsplit(".", 1)[-1]] = t
                    continue
                dst_key = remap_inkling2_text_key(src_key, nested_attn=nested_attn)
                if dst_key is None:
                    continue
                t = f.get_tensor(src_key)
                if dst_key == "lm_head.weight" and hasattr(text_cfg, "unpadded_vocab_size"):
                    t = t[: text_cfg.unpadded_vocab_size].contiguous()
                dev = _target_dev_for(dst_key)
                if t.device != dev:
                    t = t.to(dev, non_blocking=(dev.type == "cuda"))
                target = quant_loader.prepare_meta_tensor(
                    model, dst_key, t, force_fp32=_needs_fp32(dst_key), tag="inkling2_quant",
                )
                with model_lock:
                    quant_loader.assign_tensor(*target)
                    loaded_keys.add(dst_key)
        return local_expert_bufs

    n_expert_bufs = sum(quant_loader.stream_shards(shards, _load_one_shard, devices=devs))

    if len(loop_msg_q) == 2:
        q = loop_msg_q["middle_cycle_cross_pass_queries"].unflatten(0, (-1, 2))
        kv = loop_msg_q["middle_cycle_cross_pass_kv_queries"].unflatten(0, (-1, 2))
        merged_msg = torch.stack([q[:, 0], kv[:, 0], kv[:, 1], q[:, 1]], dim=1).contiguous()
        quant_loader.set_param_or_buffer(
            model, "model.message_input.query", merged_msg.to(embed_device),
            force_fp32=_needs_fp32("model.message_input.query"), tag="inkling2_quant",
        )
        loaded_keys.add("model.message_input.query")

    # Materialize remaining meta buffers (e.g. rotary_emb.inv_freq) on embed_device.
    for mod_name, mod in model.named_modules():
        for b_name, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type == "meta":
                dev = _target_dev_for(f"{mod_name}.{b_name}")
                if b_name == "inv_freq" and hasattr(mod, "rope_init_fn"):
                    inv_freq, _ = mod.rope_init_fn(mod.config, dev)
                    mod._buffers[b_name] = inv_freq
                else:
                    mod._buffers[b_name] = torch.zeros(buf.shape, dtype=buf.dtype, device=dev)

    quant_loader.verify_no_meta_tensors(model, tag="inkling2_quant")
    _install_pipeline_hooks(model, layer_devices, head_device)
    model.eval()
    model.config.use_cache = False

    print(
        f"[distill/inkling2_quant] Loaded native quantized {model_path} ({type(model).__name__}, "
        f"{len(loaded_keys)} dense tensors + {n_expert_bufs} frozen quant expert buffers across "
        f"{len(devs)} device(s)) in {time.time() - t0:.1f}s{quant_loader.format_vram_summary()}",
        flush=True,
    )
    return model


is_quantized_release = is_quantized_inkling2_release
load_quantized_for_training = load_quantized_inkling2_for_training
