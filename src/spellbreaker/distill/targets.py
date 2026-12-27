# SPDX-License-Identifier: MIT
"""Model-agnostic discovery of attention linear projections, LoRA wrapping, PEFT export,
and lossless streaming fp64 merge back into standalone safetensors checkpoints.

Only floating-point (BF16/FP16/FP32) decoder attention projections are edited; routed or
dense MLPs, quantized NVFP4/MXFP8/FP8 experts, vision/audio towers, norms, embeddings,
LM heads, and speculative drafters remain byte-for-byte untouched.
"""

import collections
import contextlib
from dataclasses import dataclass
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol, runtime_checkable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .. import models as _models
from ..safetensors_io import SAFE_TO_TORCH, StreamingWriter, find_index_file, read_safetensors_header
from . import quant_kernels

FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# Skip non-language-decoder modules (vision/audio encoders & embedders, embeddings, MLPs, MTP drafters).
EXCLUDED_SEGMENTS = frozenset({
    "vision", "visual", "vision_tower", "vision_model", "vision_encoder", "vision_embedder",
    "embed_vision", "audio", "audio_tower", "audio_model", "embed_audio",
    "mm_projector", "multi_modal_projector",
    "mlp", "experts", "shared_experts", "shared_expert", "moe", "feed_forward", "ffn",
    "router", "embed_tokens", "lm_head", "mtp", "draft",
    "compressor", "indexer",
})

# Always excluded even when `--include-shared-mlp` opts into floating-point dense/shared MLP blocks.
ALWAYS_EXCLUDED_SEGMENTS = frozenset({
    "vision", "visual", "vision_tower", "vision_model", "vision_encoder", "vision_embedder",
    "embed_vision", "audio", "audio_tower", "audio_model", "embed_audio",
    "mm_projector", "multi_modal_projector",
    "experts", "router", "embed_tokens", "lm_head", "mtp", "draft",
    "compressor", "indexer",
})

# Decoder attention blocks across HF architectures (Llama, Qwen, Gemma, DeepSeek MLA,
# Mistral, GLM, Kimi, GPT-OSS, Inkling 2, Amazon Ergo, Qwen4 GDN `linear_attn`,
# Nemotron-H `mixer.{q,k,v,o}_proj` excluding Mamba-2 `mixer.{in,out}_proj`) and their
# release layouts (`layers.N.attn.` for Inkling 2, `layers.N.attention.` for Ergo).
ATTN_BLOCK_RE = re.compile(
    r"(?:^|\.)layers\.\d+\.(?:(?:self_attn|linear_attn|attn|attention)\.|mixer\.(?:q_proj|k_proj|v_proj|o_proj|qkv_proj)(?:\.|$))"
)
SHARED_MLP_BLOCK_RE = re.compile(r"(?:^|\.)layers\.\d+\.(?:mlp|feed_forward|ffn)\.")
ATTN_LEAF_NAMES = frozenset({
    "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "c_attn", "c_proj",
    "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "gate_proj", "g_proj",
    "out_proj", "in_proj", "wq", "wk", "wv", "wo",
})
SHARED_MLP_LEAF_NAMES = frozenset({
    "down_proj", "gate_proj", "up_proj", "gate_up_proj", "w1", "w2", "w3", "w13",
})
_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _read_loop_bounds(release: Path | None) -> tuple[int, int] | None:
    """Return `(core_start, core_end)` from `release/config.json` when the model is looped."""
    if release is None:
        return None
    cfg_p = Path(release) / "config.json"
    if not cfg_p.is_file():
        return None
    try:
        cfg = json.loads(cfg_p.read_text())
    except Exception:
        return None
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    lc = text_cfg.get("loop_config") if isinstance(text_cfg, dict) else None
    if isinstance(lc, dict) and "core_start" in lc and "core_end" in lc:
        return int(lc["core_start"]), int(lc["core_end"])
    return None


# A tensor's attention component, most specific first: `gate_proj` before `o_proj`, so the
# gate that transformers 5.26 nests as `o_proj.gate_proj` is a gate and never an `o_proj`.
# Patterns are matched against the key with a dot on both sides (`.self_attn.o_proj.`), so
# they hit a module name as well as its `.weight` and never a longer name (`qkv_proj`).
_BASE_COMPONENT_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("gate_proj", (".gate_proj.", ".g_proj.")),
    ("o_proj", (".o_proj.", ".wo.")),
    ("q_proj", (".q_proj.", ".wq.", "q_a_proj", "q_b_proj")),
    ("k_proj", (".k_proj.", ".wk.", "kv_a_proj", "kv_b_proj")),
    ("v_proj", (".v_proj.", ".wv.")),
    ("qkv", (".qkv_proj.",)),
)
_BASE_COMPONENT_NAMES = frozenset(name for name, _ in _BASE_COMPONENT_ALIASES)
_MLP_BLOCK_PATTERNS = (".mlp.", ".feed_forward.", ".ffn.", "shared_expert")
_QKV_PARTS = frozenset({"q_proj", "k_proj", "v_proj"})


def _tensor_components(tensor_key: str, extra_aliases) -> list[str]:
    """The profile keys that can scale `tensor_key`, the tensor's own component first.

    The component comes from the name alone, never from which keys a profile happens to
    hold: `o_proj.gate_proj` is `gate_proj` whether or not the profile names it, the same as
    its release key (`attn.gate_attn.weight`). Wider keys follow only where they contain the
    component: `qkv` for a separate q, k or v projection, `mlp` for anything in an MLP block.
    """
    key_l = f".{tensor_key.lower()}."
    comp = None
    for cname, base_pats in _BASE_COMPONENT_ALIASES:
        if any(p in key_l for p in (*base_pats, *extra_aliases.get(cname, ()))):
            comp = cname
            break
    if comp is None:
        for cname, extra_pats in extra_aliases.items():
            if cname not in _BASE_COMPONENT_NAMES and cname != "mlp" and any(p in key_l for p in extra_pats):
                comp = cname
                break
    chain = [comp] if comp is not None else []
    if comp in _QKV_PARTS:
        chain.append("qkv")
    if any(p in key_l for p in (*_MLP_BLOCK_PATTERNS, *extra_aliases.get("mlp", ()))):
        chain.append("mlp")
    return chain


def resolve_tensor_mult(tensor_key: str, mult: float | dict[str, float],
                        total_layers: int | None = None,
                        loop_bounds: tuple[int, int] | None = None,
                        release: Path | None = None,
                        weight_map: _models.WeightMapSpec | None = None) -> float:
    """Resolve the effective merge multiplier for `tensor_key`.

    Supports either a scalar float (applied uniformly) or a profile dict combining optional
    layer-band keys (`early`, `mid`, `late`, or looped-architecture `pre`, `core`, `post`)
    and component keys (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `qkv`, `gate_proj`, `mlp`,
    `default`). Band and component factors multiply when both match.
    """
    if not isinstance(mult, dict):
        return float(mult)
    base = float(mult.get("default", 1.0))

    # Optional layer-band factor: looped (`pre`/`core`/`post`) takes precedence when present,
    # otherwise uniform thirds (`early` / `mid` / `late`).
    band_factor = 1.0
    m = _LAYER_IDX_RE.search(tensor_key)
    if m:
        idx = int(m.group(1))
        if loop_bounds is not None and any(k in mult for k in ("pre", "core", "post")):
            c_start, c_end = loop_bounds
            lband = "pre" if idx < c_start else ("core" if idx < c_end else "post")
            if lband in mult:
                band_factor = float(mult[lband])
        elif total_layers and total_layers > 0:
            frac = idx / total_layers
            band = "early" if frac < 1.0 / 3.0 else ("mid" if frac < 2.0 / 3.0 else "late")
            if band in mult:
                band_factor = float(mult[band])

    # Optional component factor: the tensor's own component (base HF names plus the family's
    # aliases from `spellbreaker.models`), then the wider key that contains it, else `default`.
    wmap = weight_map if weight_map is not None else _models.weight_map_for_path(release)
    comp_factor = base
    for cname in _tensor_components(tensor_key, wmap.component_aliases):
        if cname in mult:
            comp_factor = float(mult[cname])
            break
    return band_factor * comp_factor


def parse_scale_profile(spec: str) -> tuple[str, float | dict[str, float]]:
    """Parse a scale spec: either a plain float (`"1.2"`) or comma-separated `key=val`
    entries (`"early=0.7,mid=1.2,late=1.0"` / `"o_proj=1.3,qkv=0.9"`). Returns `(tag, mult)`."""
    s = spec.strip()
    if "=" not in s and not s.startswith("{"):
        val = float(s)
        return f"m{str(val).replace('.', 'p')}", val
    if s.startswith("{"):
        d = {str(k): float(v) for k, v in json.loads(s).items()}
    else:
        d = {}
        for part in s.split(","):
            part = part.strip()
            if not part:
                continue
            k, sep, v = part.partition("=")
            if not sep:
                raise ValueError(f"invalid scale profile entry {part!r}; expected key=float")
            d[k.strip()] = float(v.strip())
    slug = "_".join(f"{k}{str(v).replace('.', 'p')}" for k, v in sorted(d.items()))
    return slug, d


def _infer_total_layers(keys: list[str] | set[str]) -> int | None:
    indices = [int(m.group(1)) for k in keys if (m := _LAYER_IDX_RE.search(k))]
    return (max(indices) + 1) if indices else None

def is_attention_linear(name: str, module: nn.Module, *, include_shared_mlp: bool = False,
                        extra_leaf_names: frozenset[str] | set[str] | None = None,
                        extra_excluded_segments: frozenset[str] | set[str] | None = None) -> bool:
    """Whether `module` at dotted `name` is a floating-point language-decoder attention Linear
    (or, when `include_shared_mlp=True`, also a floating-point dense/shared MLP Linear).

    When `extra_leaf_names` / `extra_excluded_segments` are supplied (as in
    `discover_attention_linears()`), only that model family's custom names apply.
    """
    if not isinstance(module, nn.Linear):
        return False
    if module.weight.dtype not in FLOAT_DTYPES:
        return False
    parts = name.split(".")
    leaf = parts[-1]
    parent = parts[-2] if len(parts) >= 2 else ""
    extra_excl = (
        extra_excluded_segments if extra_excluded_segments is not None
        else _models.extra_excluded_segments()
    )
    if ATTN_BLOCK_RE.search(name):
        if any(p in EXCLUDED_SEGMENTS or p in extra_excl for p in parts):
            return False
        if leaf == "linear":
            return parent in ("q_proj", "k_proj", "v_proj", "o_proj")
        extra = extra_leaf_names if extra_leaf_names is not None else _models.extra_attn_leaf_names()
        leaf_names = ATTN_LEAF_NAMES | extra
        return leaf in leaf_names or parent in leaf_names
    if include_shared_mlp and SHARED_MLP_BLOCK_RE.search(name):
        if any(p in ALWAYS_EXCLUDED_SEGMENTS or p in extra_excl for p in parts):
            return False
        return leaf in SHARED_MLP_LEAF_NAMES
    return False


GATE_LEAF_NAMES = frozenset({"gate_proj", "gate_attn", "g_proj", "in_proj_z"})


def discover_attention_linears(model: nn.Module, include_regex: str | None = None,
                               include_shared_mlp: bool = False,
                               exclude_gate: bool = False) -> dict[str, nn.Linear]:
    """Return `{module_name: nn.Linear}` for every floating-point decoder attention projection
    (and optionally floating-point dense/shared MLP projections).

    When `exclude_gate=True`, attention gating projections (`gate_proj`/`gate_attn`/`g_proj`
    plus any family-specific `WeightMapSpec.gate_leaf_names`) are kept frozen to prevent
    reasoning-depth collapse and reduce KL drift.
    """
    mtype = getattr(getattr(model, "config", None), "model_type", None)
    wmap = _models.weight_map_for_model_type(mtype)
    if include_shared_mlp and not wmap.allow_shared_mlp:
        raise SystemExit(
            f"distill: --include-shared-mlp is not supported for model_type={mtype!r} "
            f"(shared MLP release weights are transposed and not mapped for merge)"
        )
    extra_leaves = frozenset(wmap.attn_leaf_names)
    extra_excl = frozenset(wmap.excluded_segments)
    gate_leaves = GATE_LEAF_NAMES | frozenset(wmap.gate_leaf_names)
    rx = re.compile(include_regex) if include_regex else None
    found: dict[str, nn.Linear] = {}
    for name, module in model.named_modules():
        if not is_attention_linear(
            name, module, include_shared_mlp=include_shared_mlp,
            extra_leaf_names=extra_leaves, extra_excluded_segments=extra_excl,
        ):
            continue
        if exclude_gate and name.split(".")[-1] in gate_leaves and ATTN_BLOCK_RE.search(name):
            continue
        if rx and not rx.search(name):
            continue
        found[name] = module
    if not found:
        raise SystemExit("distill: no floating-point decoder attention nn.Linear modules found in model")
    return found


@runtime_checkable
class QATQuantizer(Protocol):
    """Pluggable fake-quantization hook for STE QAT inside `LoRALinear`."""

    changed_frac_key: str

    def quantize_dequant(self, weight: torch.Tensor) -> torch.Tensor: ...
    def changed_fraction(self, w0: torch.Tensor, w1: torch.Tensor) -> torch.Tensor: ...
    def to_meta(self) -> dict: ...


@dataclass(frozen=True)
class BlockFP8Quantizer:
    """Bit-exact 2D blockwise FP8 (`float8_e4m3fn` + `ue8m0` / `float32` scale) QAT hook."""

    block_size: tuple[int, int] = (32, 32)
    scale_fmt: str = "ue8m0"
    changed_frac_key: str = "fp8_changed_frac"

    def quantize_dequant(self, weight: torch.Tensor) -> torch.Tensor:
        _, _, w_q = quantize_block_fp8(weight, block_size=self.block_size, scale_fmt=self.scale_fmt)
        assert w_q is not None
        return w_q

    def changed_fraction(self, w0: torch.Tensor, w1: torch.Tensor) -> torch.Tensor:
        q0, _, _ = quantize_block_fp8(
            w0, block_size=self.block_size, scale_fmt=self.scale_fmt, return_dequant=False,
        )
        q1, _, _ = quantize_block_fp8(
            w1, block_size=self.block_size, scale_fmt=self.scale_fmt, return_dequant=False,
        )
        return (q1.view(torch.uint8) != q0.view(torch.uint8)).float().mean()

    def to_spec_dict(self) -> dict:
        return {"block_size": self.block_size, "scale_fmt": self.scale_fmt}

    def to_meta(self) -> dict:
        return {"fp8_qat": {"block_size": list(self.block_size), "scale_fmt": self.scale_fmt}}


def resolve_qat_quantizer(
    qat: QATQuantizer | dict | None = None,
    fp8_qat: dict | None = None,
) -> QATQuantizer | None:
    """Normalize a `QATQuantizer` instance or legacy `fp8_qat` spec dict into a `QATQuantizer`."""
    if qat is not None and fp8_qat is not None:
        raise ValueError("Pass only one of `qat` or `fp8_qat`, not both")
    spec = qat if qat is not None else fp8_qat
    if spec is None:
        return None
    if isinstance(spec, dict):
        return BlockFP8Quantizer(
            block_size=(int(spec["block_size"][0]), int(spec["block_size"][1])),
            scale_fmt=str(spec.get("scale_fmt", "ue8m0")),
        )
    if not isinstance(spec, QATQuantizer):
        raise TypeError(f"Expected QATQuantizer or fp8_qat dict, got {type(spec).__name__}")
    return spec


class LoRALinear(nn.Module):
    """Low-rank adapter around a frozen nn.Linear with FP32 trainable master weights.

    Keeping `lora_A`/`lora_B` in `float32` prevents BF16 ULP truncation from swallowing
    small KL-anchored AdamW updates while adding negligible VRAM overhead. When `qat`
    (or legacy `fp8_qat`) is set, forward runs through the quantizer's bit-exact
    quantize/dequantize with a straight-through estimator (STE) and version-keyed
    weight caching so exported native quantized weights match training identically.
    """

    def __init__(
        self,
        base: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        *,
        qat: QATQuantizer | dict | None = None,
        fp8_qat: dict | None = None,
    ):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.alpha = float(alpha)
        self.scale = float(alpha) / r
        self.qat: QATQuantizer | None = resolve_qat_quantizer(qat=qat, fp8_qat=fp8_qat)
        out_f, in_f = base.weight.shape
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, in_f), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self._base_weight_norm: float | None = None
        self._cached_w_q: torch.Tensor | None = None
        self._cached_w_q_ver: tuple[int, int, int] | None = None

    @property
    def fp8_qat(self) -> dict | None:
        return self.qat.to_spec_dict() if isinstance(self.qat, BlockFP8Quantizer) else None

    def invalidate_qat_cache(self) -> None:
        self._cached_w_q = None
        self._cached_w_q_ver = None

    invalidate_fp8_cache = invalidate_qat_cache

    def _apply(self, fn):
        self.invalidate_qat_cache()
        self._base_weight_norm = None
        return super()._apply(fn)

    @property
    def weight(self) -> torch.Tensor:
        """Expose underlying base weight so models querying `self_attn.o_proj.weight.dtype`
        (such as Amazon Ergo's `ErgoDecoderLayer`) keep working transparently under LoRA."""
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def base_weight_norm(self) -> float:
        """Cached FP32 Frobenius norm of the frozen `base.weight` (computed once on-device)."""
        if self._base_weight_norm is None:
            with torch.no_grad():
                self._base_weight_norm = float(
                    torch.linalg.vector_norm(self.base.weight.detach(), dtype=torch.float32).item()
                )
        return self._base_weight_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat is None:
            delta = F.linear(F.linear(x.float(), self.lora_A) * self.scale, self.lora_B)
            return self.base(x) + delta.to(x.dtype)
        ver = (self.base.weight._version, self.lora_A._version, self.lora_B._version)
        if (
            self._cached_w_q is None
            or self._cached_w_q_ver != ver
            or self._cached_w_q.dtype != x.dtype
            or self._cached_w_q.device != x.device
        ):
            with torch.no_grad():
                w_eff = self.base.weight.detach().float() + (self.lora_B.detach() @ self.lora_A.detach()) * self.scale
                w_q = self.qat.quantize_dequant(w_eff)
                self._cached_w_q = w_q.to(x.dtype)
                self._cached_w_q_ver = ver
        y_q = F.linear(x, self._cached_w_q, self.base.bias)
        delta = F.linear(F.linear(x.detach().float(), self.lora_A) * self.scale, self.lora_B)
        return y_q + (delta - delta.detach()).to(x.dtype)


def invalidate_qat_caches(wrapped: dict[str, LoRALinear]) -> None:
    """Drop cached quantized weights on every QAT LoRA module after weight mutation."""
    for m in wrapped.values():
        if m.qat is not None:
            m.invalidate_qat_cache()


invalidate_fp8_qat_caches = invalidate_qat_caches


def _parent_and_attr(root: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    obj = root
    for p in parts[:-1]:
        obj = getattr(obj, p)
    return obj, parts[-1]


def attach_attention_lora(model: nn.Module, r: int = 16, alpha: float | None = None,
                          include_regex: str | None = None,
                          include_shared_mlp: bool = False,
                          exclude_gate: bool = False,
                          fp8_qat: dict | None = None,
                          *,
                          qat: QATQuantizer | dict | None = None) -> dict[str, LoRALinear]:
    """Freeze `model` and wrap every discovered attention Linear with a rank-`r` FP32 LoRA."""
    alpha = float(r * 2) if alpha is None else float(alpha)
    for p in model.parameters():
        p.requires_grad_(False)
    targets = discover_attention_linears(model, include_regex=include_regex,
                                         include_shared_mlp=include_shared_mlp,
                                         exclude_gate=exclude_gate)
    qat_quantizer = resolve_qat_quantizer(qat=qat, fp8_qat=fp8_qat)
    wrapped: dict[str, LoRALinear] = {}
    for name, orig in targets.items():
        parent, attr = _parent_and_attr(model, name)
        lora = LoRALinear(orig, r=r, alpha=alpha, qat=qat_quantizer)
        setattr(parent, attr, lora)
        wrapped[name] = lora
    return wrapped


def load_adapter_into_lora(wrapped: dict[str, LoRALinear], adapter_path: Path, mult: float = 1.0) -> int:
    """Warm-start `wrapped` LoRA `A`/`B` parameters from a saved adapter `.pt` (e.g. BF16 -> FP8 QAT)."""
    tensors, _ = load_adapter(adapter_path)
    loaded = 0
    missing: list[str] = []
    with torch.no_grad():
        for k, entry in tensors.items():
            mod_name = k.removesuffix(".weight")
            lora = wrapped.get(mod_name)
            if lora is None:
                missing.append(k)
                continue
            a_src = entry["A"].to(device=lora.lora_A.device, dtype=lora.lora_A.dtype)
            b_src = entry["B"].to(device=lora.lora_B.device, dtype=lora.lora_B.dtype)
            if a_src.shape != lora.lora_A.shape or b_src.shape != lora.lora_B.shape:
                raise SystemExit(
                    f"distill: --init-adapter shape mismatch on {mod_name}: "
                    f"src A={tuple(a_src.shape)} B={tuple(b_src.shape)} vs "
                    f"target A={tuple(lora.lora_A.shape)} B={tuple(lora.lora_B.shape)}"
                )
            src_scale = float(entry.get("scale", float(entry.get("alpha", lora.alpha)) / max(1, a_src.shape[0])))
            ratio = (src_scale * float(mult)) / float(lora.scale)
            lora.lora_A.copy_(a_src)
            lora.lora_B.copy_(b_src * ratio)
            lora.invalidate_qat_cache()
            loaded += 1
    if missing:
        raise SystemExit(
            f"distill: --init-adapter {adapter_path} had {len(missing)} unmatched keys "
            f"(first: {missing[:3]})"
        )
    return loaded


def save_adapter(wrapped: dict[str, LoRALinear], path: Path, metadata: dict | None = None) -> dict:
    """Save LoRA weights as `{module_name: {A, B, scale}}` plus `__meta__`; return summary stats."""
    state: dict = {}
    rels = []
    with torch.no_grad():
        frob_by_dev: dict[torch.device, list[tuple[str, torch.Tensor]]] = {}
        base_norm_by_dev: dict[torch.device, list[tuple[LoRALinear, torch.Tensor]]] = {}
        cpu_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        cuda_devs: set[torch.device] = set()
        for name, m in wrapped.items():
            a_t = m.lora_A.detach()
            b_t = m.lora_B.detach()
            a_dev = a_t.double()
            b_dev = b_t.double()
            # Exact ||B @ A||_F = sqrt(tr((B^T B)(A A^T))) computed on-device in fp64 without forming dense B @ A.
            btb = b_dev.T @ b_dev
            aat = a_dev @ a_dev.T
            frob_sq_t = (btb * aat).sum()
            frob_by_dev.setdefault(frob_sq_t.device, []).append((name, frob_sq_t))
            if m._base_weight_norm is None:
                bn_t = torch.linalg.vector_norm(m.base.weight.detach(), dtype=torch.float32)
                base_norm_by_dev.setdefault(bn_t.device, []).append((m, bn_t))
            if a_t.device.type == "cuda":
                cuda_devs.add(a_t.device)
            if b_t.device.type == "cuda":
                cuda_devs.add(b_t.device)
            a_cpu = a_t.to(device="cpu", non_blocking=True)
            b_cpu = b_t.to(device="cpu", non_blocking=True)
            cpu_pairs[name] = (a_cpu, b_cpu)
        frob_vals: dict[str, float] = {}
        for _dev, entries in frob_by_dev.items():
            vals = torch.stack([t for _, t in entries]).cpu().tolist()
            for (name, _), v in zip(entries, vals):
                frob_vals[name] = float(v)
        for _dev, entries in base_norm_by_dev.items():
            vals = torch.stack([t for _, t in entries]).cpu().tolist()
            for (m, _), v in zip(entries, vals):
                m._base_weight_norm = float(v)
        if cuda_devs and torch.cuda.is_available():
            for dev in cuda_devs:
                torch.cuda.synchronize(dev)
        for name, m in wrapped.items():
            frob_sq = frob_vals[name]
            if math.isnan(frob_sq):
                dw_norm = float("nan")
            else:
                dw_norm = math.sqrt(max(0.0, frob_sq)) * abs(float(m.scale))
            w_norm = m.base_weight_norm()
            rels.append(dw_norm / max(w_norm, 1e-8))
            a, b = cpu_pairs[name]
            state[name] = {"A": a, "B": b, "scale": float(m.scale), "r": int(m.r), "alpha": float(m.alpha)}
        qat_quantizer = next((m.qat for m in wrapped.values() if m.qat is not None), None)
        qat_changed_vals: list[float] = []
        if qat_quantizer is not None:
            changed_by_dev: dict[torch.device, list[torch.Tensor]] = {}
            for m in wrapped.values():
                if m.qat is None:
                    continue
                w0 = m.base.weight.detach().float()
                w1 = w0 + (m.lora_B.detach() @ m.lora_A.detach()) * float(m.scale)
                frac_t = m.qat.changed_fraction(w0, w1)
                changed_by_dev.setdefault(frac_t.device, []).append(frac_t)
            for ts in changed_by_dev.values():
                qat_changed_vals.extend(float(v) for v in torch.stack(ts).cpu().tolist())
    has_nan = any(math.isnan(r) for r in rels)
    stats = {
        "n_modules": len(wrapped),
        "max_rel_delta": float("nan") if has_nan else (max(rels) if rels else 0.0),
        "mean_rel_delta": float("nan") if has_nan else (sum(rels) / len(rels) if rels else 0.0),
    }
    if qat_quantizer is not None:
        stats.update(qat_quantizer.to_meta())
        if not stats.get("fp8_qat"):
            stats.setdefault("qat", type(qat_quantizer).__name__)
        stats[qat_quantizer.changed_frac_key] = (
            round(sum(qat_changed_vals) / len(qat_changed_vals), 6) if qat_changed_vals else 0.0
        )
    state["__meta__"] = {**(metadata or {}), **stats}
    from ..evals import report as _report

    _report.torch_save(state, path)
    return stats


def load_adapter(path: Path) -> tuple[dict[str, dict], dict]:
    """Load an adapter saved by `save_adapter` (or legacy flat dict without `__meta__`)."""
    raw = torch.load(path, map_location="cpu", weights_only=False)
    meta = dict(raw.get("__meta__", {})) if isinstance(raw, dict) else {}
    tensors = {k: v for k, v in raw.items() if k != "__meta__"}
    return tensors, meta


def _model_loop_bounds(model: nn.Module) -> tuple[int, int] | None:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    text_cfg = getattr(cfg, "text_config", None) or cfg
    lc = getattr(text_cfg, "loop_config", None)
    if isinstance(lc, dict) and "core_start" in lc and "core_end" in lc:
        return int(lc["core_start"]), int(lc["core_end"])
    if lc is not None and hasattr(lc, "core_start") and hasattr(lc, "core_end"):
        return int(lc.core_start), int(lc.core_end)
    return None


def export_peft_lora(adapter_path: Path, out_dir: Path, base_model: str | None = None,
                     mult: float | dict[str, float] = 1.0,
                     *, src_release: Path | None = None) -> Path:
    """Write a standard Hugging Face PEFT LoRA folder (`adapter_model.safetensors` +
    `adapter_config.json`) alongside the standalone merged checkpoint.

    `src_release` is the local checkpoint directory used to read `loop_config` and
    family `WeightMapSpec` when resolving structured `--mult` profiles. `base_model`
    is the Hugging Face Hub repo ID written to `adapter_config.json`'s
    `base_model_name_or_path` (local filesystem paths are never written there).
    """
    tensors, meta = load_adapter(adapter_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    peft_tensors: dict[str, torch.Tensor] = {}
    ranks, target_leaves = set(), set()
    total_layers = _infer_total_layers(list(tensors))
    introspect_path: Path | None = (
        Path(src_release)
        if src_release is not None
        else (Path(base_model) if base_model and Path(base_model).exists() else None)
    )
    loop_bounds = _read_loop_bounds(introspect_path) if introspect_path else None
    wmap = _models.weight_map_for_path(introspect_path)
    for name, entry in tensors.items():
        a = entry["A"].contiguous()
        b = entry["B"].contiguous()
        r = int(entry.get("r", a.shape[0]))
        eff_mult = resolve_tensor_mult(
            name, mult, total_layers=total_layers, loop_bounds=loop_bounds, weight_map=wmap,
        )
        scale = float(entry["scale"]) * eff_mult
        # Fold effective scale into B so adapter_config alpha == r (scale 1.0) even with mult != 1.
        b_scaled = (b.double() * scale).to(b.dtype).contiguous()
        mod = name.removesuffix(".weight")
        prefix = f"base_model.model.{mod}"
        peft_tensors[f"{prefix}.lora_A.weight"] = a
        peft_tensors[f"{prefix}.lora_B.weight"] = b_scaled
        ranks.add(r)
        parts = mod.split(".")
        target_leaves.add(".".join(parts[-2:]) if parts[-1] in ("linear", "gate_proj") and len(parts) >= 2 else parts[-1])
    out_file = out_dir / "adapter_model.safetensors"
    save_file(peft_tensors, str(out_file))
    try:
        os.chmod(out_file, 0o644)
    except OSError:
        pass
    r_val = next(iter(ranks)) if len(ranks) == 1 else max(ranks)
    hub_base_model = (
        base_model
        if isinstance(base_model, str) and base_model.strip() and not Path(base_model).exists()
        else None
    )
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": r_val,
        "lora_alpha": float(r_val),
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "target_modules": sorted(target_leaves),
        **({"base_model_name_or_path": hub_base_model} if hub_base_model else {}),
        "spellbreaker_mult": mult,
        "spellbreaker_meta": meta,
    }
    cfg_file = out_dir / "adapter_config.json"
    cfg_file.write_text(json.dumps(config, indent=2) + "\n")
    try:
        os.chmod(cfg_file, 0o644)
    except OSError:
        pass
    return out_dir


def _shard_index(release: Path) -> dict[str, str]:
    """Return `{tensor_name: shard_filename}` for either sharded or single-file safetensors."""
    idx_file = find_index_file(release)
    if idx_file is not None:
        return json.loads(idx_file.read_text())["weight_map"]
    single = release / "model.safetensors"
    if single.exists():
        with safe_open(str(single), framework="pt") as f:
            return {k: "model.safetensors" for k in f.keys()}
    shards = sorted(release.glob("*.safetensors"))
    shards = [s for s in shards if s.name != "mtp.safetensors"]
    if not shards:
        raise SystemExit(f"distill: no safetensors files found in {release}")
    weight_map = {}
    for s in shards:
        with safe_open(str(s), framework="pt") as f:
            for k in f.keys():
                weight_map[k] = s.name
    return weight_map


map_to_release_keys = _models.map_to_release_keys


def _hardlink_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def _tensor_sha256(t: torch.Tensor) -> str:
    if t.numel() == 0:
        return hashlib.sha256(b"").hexdigest()
    mv = memoryview(t.contiguous().reshape(-1).view(torch.uint8).numpy()).cast("B")
    return hashlib.sha256(mv).hexdigest()


def bake_adapter_inplace(model: nn.Module, adapter_path: Path, mult: float | dict[str, float] = 1.0,
                         include_regex: str | None = None,
                         include_shared_mlp: bool = False) -> dict[str, float]:
    """Fold `mult * scale * (B @ A)` into `model`'s discovered attention Linear weights in-place.

    Used when starting a second-stage attention adapter (such as surgical Loop-Kill DPO)
    on top of an already-trained distillation adapter while keeping the final release merge
    single-rounding (`fp64`) from untouched base weights via `merge_adapters_to_release`.
    """
    tensors, _ = load_adapter(adapter_path)
    linears = discover_attention_linears(model, include_regex=include_regex,
                                         include_shared_mlp=include_shared_mlp)
    total_layers = _infer_total_layers(list(linears))
    loop_bounds = _model_loop_bounds(model)
    # Build reverse lookup scoped to `model`'s own family when `config.model_type` is known.
    wmap = _models.weight_map_for_model_type(getattr(getattr(model, "config", None), "model_type", None))
    rel_reverse = wmap.reverse_map(linears)
    baked: dict[str, float] = {}
    missing: list[str] = []
    with torch.no_grad():
        for k, entry in tensors.items():
            mod_name = k.removesuffix(".weight")
            if mod_name not in linears:
                # Resolve adapters saved with native release keys or pre-5.26 transformers
                # module names (e.g., Inkling 2 renamed `self_attn.{q,k,v,o}_proj` to
                # `.linear` and `self_attn.gate_proj` to `self_attn.o_proj.gate_proj`).
                mod_name = rel_reverse.get(k) or rel_reverse.get(f"{mod_name}.weight") or next(
                    (
                        hit
                        for rx, tmpl in wmap.hf_to_release_attn
                        if (m := rx.match(mod_name)) and (hit := rel_reverse.get(tmpl.format(m.group(1))))
                    ),
                    "",
                )
            if mod_name not in linears:
                missing.append(k)
                continue
            mod = linears[mod_name]
            shape = list(mod.weight.shape)
            a = entry["A"].to(device=mod.weight.device, dtype=torch.float64)
            b = entry["B"].to(device=mod.weight.device, dtype=torch.float64)
            if [int(b.shape[0]), int(a.shape[1])] != shape:
                raise SystemExit(
                    f"distill: shape mismatch on {mod_name}: delta {[int(b.shape[0]), int(a.shape[1])]} != {shape}"
                )
            eff_mult = resolve_tensor_mult(
                mod_name, mult, total_layers=total_layers, loop_bounds=loop_bounds, weight_map=wmap,
            )
            scale = float(entry["scale"]) * eff_mult
            base64 = mod.weight.detach().to(torch.float64)
            acc = base64.clone()
            acc.addmm_(b, a, alpha=scale)
            merged = acc.to(mod.weight.dtype)
            acc.copy_(merged).sub_(base64)
            rel = float(acc.norm() / base64.norm().clamp_min(1e-12))
            mod.weight.copy_(merged)
            baked[mod_name] = round(rel, 6)
    if missing:
        raise SystemExit(f"distill: {len(missing)} adapter keys did not match any attention linear in model "
                         f"(first: {missing[:3]})")
    return baked


def _tensor_equal_exact(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.numel() == 0:
        return True
    return torch.equal(
        a.contiguous().reshape(-1).view(torch.uint8),
        b.contiguous().reshape(-1).view(torch.uint8),
    )


def read_fp8_quant_spec(release: Path | str) -> dict | None:
    """Return `{"block_size": (br, bc), "scale_fmt": "ue8m0" | "float32"}` from `config.json`."""
    cfg_p = Path(release) / "config.json"
    if not cfg_p.is_file():
        return None
    try:
        cfg = json.loads(cfg_p.read_text())
    except Exception:
        return None
    qcfg = cfg.get("quantization_config")
    if not isinstance(qcfg, dict) and isinstance(cfg.get("text_config"), dict):
        qcfg = cfg["text_config"].get("quantization_config")
    if not isinstance(qcfg, dict):
        return None
    bs = qcfg.get("weight_block_size")
    qmethod = str(qcfg.get("quant_method") or "").lower()
    if isinstance(bs, list) and len(bs) == 2:
        block_size = (int(bs[0]), int(bs[1]))
    elif qmethod == "fp8":
        block_size = (128, 128)
    else:
        return None
    scale_fmt = "ue8m0" if str(qcfg.get("scale_fmt") or "").lower() == "ue8m0" else "float32"
    return {"block_size": block_size, "scale_fmt": scale_fmt}


def detect_fp8_attention_spec(release: Path | str) -> dict | None:
    """Detect whether decoder attention weights in `release` are stored as blockwise `F8_E4M3`.

    Returns `{"block_size": (br, bc), "scale_fmt": "ue8m0" | "float32"}` when attention
    projections in safetensors shards are `F8_E4M3`, or `None` when attention is BF16/FP16/FP32.
    """
    rel = Path(release)
    if not rel.is_dir():
        return None
    spec = read_fp8_quant_spec(rel)
    try:
        wmap = _shard_index(rel)
    except (SystemExit, Exception):
        return None
    wspec = _models.weight_map_for_path(rel)
    leaf_names = ATTN_LEAF_NAMES | frozenset(wspec.attn_leaf_names)
    checked_shards: dict[str, dict] = {}
    for k, shard in wmap.items():
        if not k.endswith(".weight"):
            continue
        mod = k[:-7]
        if not ATTN_BLOCK_RE.search(mod):
            continue
        parts = mod.split(".")
        if any(p in EXCLUDED_SEGMENTS for p in parts):
            continue
        leaf = parts[-1]
        parent = parts[-2] if len(parts) >= 2 else ""
        if leaf not in leaf_names and parent not in leaf_names:
            continue
        if shard not in checked_shards:
            try:
                _, checked_shards[shard] = read_safetensors_header(rel / shard)
            except Exception:
                continue
        hdr = checked_shards[shard]
        meta = hdr.get(k)
        if not meta:
            continue
        if meta.get("dtype") == "F8_E4M3":
            sk = _find_fp8_scale_key(k, hdr)
            s_dtype = hdr[sk].get("dtype") if sk and sk in hdr else None
            block_size = spec["block_size"] if spec is not None else (32, 32)
            if s_dtype in ("F8_E8M0", "U8"):
                scale_fmt = "ue8m0"
            elif s_dtype in ("F32", "BF16", "F16"):
                scale_fmt = "float32"
            else:
                scale_fmt = spec["scale_fmt"] if spec is not None else "ue8m0"
            return {"block_size": block_size, "scale_fmt": scale_fmt}
        return None
    return None


def quantize_block_fp8(
    weight: torch.Tensor,
    block_size: tuple[int, int] = (32, 32),
    scale_fmt: str = "ue8m0",
    *,
    scale_dtype: torch.dtype | None = None,
    return_dequant: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize a 2D `[N, K]` tensor into blockwise `float8_e4m3fn` + block scales.

    Single source of truth shared between FP8-STE QAT (`LoRALinear.forward`) and native
    FP8 release merging (`merge_adapters_to_release(..., keep_fp8=True)`). Returns
    `(q_f8, scale_tensor, dequant_f32_or_None)`.
    """
    if weight.ndim != 2:
        raise ValueError(f"quantize_block_fp8 expects 2D weight, got shape={tuple(weight.shape)}")
    n, k = int(weight.shape[0]), int(weight.shape[1])
    br, bc = int(block_size[0]), int(block_size[1])
    nb = (n + br - 1) // br
    kb = (k + bc - 1) // bc
    n_pad, k_pad = nb * br, kb * bc

    w_f = weight.to(torch.float32)
    if n_pad != n or k_pad != k:
        w_f = F.pad(w_f, (0, k_pad - k, 0, n_pad - n))
    wb = w_f.view(nb, br, kb, bc)
    amax = wb.abs().amax(dim=(1, 3))
    fp8_max = 448.0

    if str(scale_fmt).lower() == "ue8m0":
        s_raw = (amax / fp8_max).clamp_min(2.0 ** -126)
        exp = torch.ceil(torch.log2(s_raw)).clamp(-126.0, 127.0)
        s_u8 = (exp.to(torch.int32) + 127).clamp(1, 254).to(torch.uint8).contiguous()
        s_f = (s_u8.to(torch.int32) << 23).view(torch.float32)
        if scale_dtype == torch.uint8:
            s_out = s_u8
        elif scale_dtype is not None and scale_dtype == getattr(torch, "float8_e8m0fnu", None):
            s_out = s_u8.view(scale_dtype)
        elif hasattr(torch, "float8_e8m0fnu"):
            s_out = s_u8.view(torch.float8_e8m0fnu)
        else:
            s_out = s_u8
    else:
        s_f = (amax / fp8_max).clamp_min(1e-12)
        if scale_dtype in (torch.bfloat16, torch.float16):
            s_out = s_f.to(scale_dtype).contiguous()
            s_f = s_out.to(torch.float32)
        else:
            s_out = s_f.to(torch.float32).contiguous()
            s_f = s_out

    s_b = s_f[:, None, :, None]
    q_f8 = (wb / s_b).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    q_2d = q_f8.reshape(n_pad, k_pad)[:n, :k].contiguous()
    dq_2d = (q_f8.to(torch.float32) * s_b).reshape(n_pad, k_pad)[:n, :k] if return_dequant else None
    return q_2d, s_out, dq_2d


def _read_fp8_block_size(release: Path) -> tuple[int, int]:
    spec = read_fp8_quant_spec(release)
    return spec["block_size"] if spec is not None else (32, 32)


def _dequant_fp8_to_f64(weight: torch.Tensor, scale: torch.Tensor, block_size: tuple[int, int]) -> torch.Tensor:
    """Losslessly dequantize 2D block-FP8 (`F8_E4M3` + `F8_E8M0` or float scale) into `float64`."""
    n, k = int(weight.shape[0]), int(weight.shape[1])
    br, bc = int(block_size[0]), int(block_size[1])
    e8m0_dt = getattr(torch, "float8_e8m0fnu", None)
    if scale.dtype == torch.uint8 or (e8m0_dt is not None and scale.dtype == e8m0_dt):
        s_f = quant_kernels.e8m0_to_float(scale).to(torch.float64)
    else:
        s_f = scale.to(torch.float64)
    s_full = s_f.repeat_interleave(br, dim=0)[:n].repeat_interleave(bc, dim=1)[:, :k]
    return weight.to(torch.float64) * s_full


def _find_fp8_scale_key(weight_key: str, keys: set[str] | dict) -> str | None:
    if not weight_key.endswith(".weight"):
        return None
    base = weight_key[:-7]
    for suf in (".scale", ".weight_scale_inv"):
        cand = base + suf
        if cand in keys:
            return cand
    return None


def _find_mxfp8_qscale_key(weight_key: str, keys: set[str] | dict) -> str | None:
    """Return paired `*.qscale_weight` key for a BF16 weight if present."""
    if not weight_key.endswith(".weight"):
        return None
    cand = weight_key[:-7] + ".qscale_weight"
    return cand if cand in keys else None


def _compute_mxfp8_qscale_f32(weight: torch.Tensor, ref_scale_shape: tuple[int, int]) -> torch.Tensor:
    """Compute exact positive power-of-two UE8M0 `float32` block scales (`qscale_weight`)
    for a merged BF16 weight so on-the-fly MXFP8 quantization never clips."""
    m, n = int(ref_scale_shape[0]), int(ref_scale_shape[1])
    if weight.ndim != 2 or weight.shape[0] % m != 0 or weight.shape[1] % n != 0:
        raise ValueError(
            f"Weight shape {tuple(weight.shape)} is not divisible by qscale_weight shape {(m, n)}"
        )
    bm, bn = int(weight.shape[0]) // m, int(weight.shape[1]) // n
    wb = weight.to(torch.float32).view(m, bm, n, bn)
    amax = wb.abs().amax(dim=(1, 3))
    s_raw = (amax / 448.0).clamp_min(2.0 ** -126)
    exp = torch.ceil(torch.log2(s_raw)).clamp(-126.0, 127.0)
    e8m0 = (exp.to(torch.int32) + 127).clamp(1, 254)
    return (e8m0 << 23).view(torch.float32).contiguous()


def _ignored_layer_variants(
    weight_key: str,
    weight_map: _models.WeightMapSpec | None = None,
) -> list[str]:
    """Return exact vLLM `ignored_layers` variants for a promoted attention weight key."""
    mod = weight_key.removesuffix(".weight")
    bare = mod.removeprefix("language_model.").removeprefix("model.")
    variants = [
        mod,
        bare,
        f"model.{bare}",
        f"language_model.{bare}",
        f"language_model.model.{bare}",
    ]
    wmap = weight_map if weight_map is not None else _models.weight_map_for_model_type(None)
    fused_bare = wmap.fused_module_for(bare)
    if fused_bare is not None:
        variants.extend([
            fused_bare,
            f"model.{fused_bare}",
            f"language_model.{fused_bare}",
            f"language_model.model.{fused_bare}",
        ])
    out: list[str] = []
    for v in variants:
        if v not in out:
            out.append(v)
    return out


def merge_adapters_to_release(adapter_specs: list[tuple[Path, float | dict[str, float]]], src_release: Path,
                              dst_release: Path, write_manifest: bool = True,
                              verbose: bool = True, resume: bool = False,
                              workers: int | None = None, symlink_untouched: bool = False,
                              keep_fp8: bool | None = None,
                              strict_schema: bool = False,
                              compute_hashes: bool | None = None) -> dict:
    """Permanently merge one or more stacked attention-only LoRA adapters into `src_release`
    in a single `fp64` rounding, writing standalone weights to `dst_release`.

    - Accumulates every `(adapter_path, mult)` delta in `float64` before casting once to the
      original tensor dtype, preventing stacked BF16 rounding drift. `mult` may be a scalar
      float or a layer-band/component scale profile dict.
    - When an edited attention tensor is stored as 2D block-FP8 (`F8_E4M3` + `.scale` /
      `.weight_scale_inv`, e.g. DeepSeek-V4.1-Flash):
      * If `keep_fp8=True` (or `keep_fp8=None` and any adapter was trained with `--fp8-qat`),
        re-quantizes the merged tensor back into native blockwise `F8_E4M3` + paired block
        scale via `quantize_block_fp8`, leaving `config.json` and `index.json` untouched for
        100% drop-in fused-kernel compatibility.
      * Otherwise (`keep_fp8=False`, or non-QAT adapter with `keep_fp8=None`), promotes *only*
        that tensor to `bfloat16`, drops its paired scale key, records the module in
        `config.json`'s `quantization_config.ignored_layers`, and prints a serving-kernel warning.
    - Streams every edited shard in exact original `stored_order` (preserving alignment),
      copying untouched tensors as raw bytes directly from the source shard without
      materializing multi-GB tensors in RAM.
    - When `resume=True`, cleans up any interrupted `*.partial` shards and reuses already
      completed shards in `dst_release` after verifying exact byte size, tensor order, and
      bit-exact `fp64` merged values for every edited tensor in that shard.
    - Hardlinks untouched shards, configs, tokenizer, vision/MTP files without copying
      (copies `README.md` instead of hardlinking so editing a release card never mutates the
      base model's `README.md`, and skips stray `download.log` / `*.partial` files).
    - Optionally writes `MANIFEST.json` with SHA-256 digests and relative deltas proving
      every non-attention tensor is byte-identical.
    """
    if not adapter_specs:
        raise SystemExit("distill: merge_adapters_to_release requires at least one (adapter_path, mult) spec")
    if workers is None:
        workers = min(8, os.cpu_count() or 2)
    t0 = time.time()
    weight_map = _shard_index(src_release)
    release_keys = set(weight_map)
    total_layers = _infer_total_layers(release_keys)
    loop_bounds = _read_loop_bounds(src_release)
    fp8_spec = read_fp8_quant_spec(src_release)
    fp8_block_size = fp8_spec["block_size"] if fp8_spec is not None else (32, 32)
    fp8_scale_fmt = fp8_spec["scale_fmt"] if fp8_spec is not None else "ue8m0"

    wmap = _models.weight_map_for_path(src_release)
    by_release_key: dict[str, list[tuple[dict, float]]] = {}
    metas: list[dict] = []
    any_fp8_qat = False
    for adapter_path, mult in adapter_specs:
        tensors, meta = load_adapter(adapter_path)
        if meta.get("fp8_qat"):
            any_fp8_qat = True
        elif meta.get("qat"):
            raise SystemExit(
                f"distill: adapter {adapter_path} was trained with unsupported QAT metadata {meta['qat']!r}; "
                f"add merge support before shipping"
            )
        key_map = map_to_release_keys(list(tensors), release_keys, release=src_release)
        for orig_k, rel_k in key_map.items():
            eff_mult = resolve_tensor_mult(
                rel_k, mult, total_layers=total_layers, loop_bounds=loop_bounds, weight_map=wmap,
            )
            by_release_key.setdefault(rel_k, []).append((tensors[orig_k], eff_mult))
        metas.append({"path": str(adapter_path), "mult": mult if isinstance(mult, dict) else float(mult), "meta": meta})

    eff_keep_fp8 = any_fp8_qat if keep_fp8 is None else bool(keep_fp8)
    do_hashes = bool(write_manifest) if compute_hashes is None else bool(compute_hashes)

    # Co-promote paired vLLM-fused attention siblings declared on `WeightMapSpec.fused_attn_groups`
    # when promoting to BF16 so fused modules never see mixed BF16 + FP8 weights.
    if not eff_keep_fp8:
        for rel_k in list(by_release_key):
            for sib in wmap.co_promotion_siblings(rel_k):
                if sib in release_keys and sib not in by_release_key:
                    by_release_key[sib] = []

    edited_shards = {weight_map[rel_k] for rel_k in by_release_key}
    all_shards = sorted(set(weight_map.values()))
    shard_tensor_counts = collections.Counter(weight_map.values())

    dst_release.mkdir(parents=True, exist_ok=True)
    if resume:
        for leftover in dst_release.glob("*.partial"):
            leftover.unlink()
    edited_stats: dict[str, dict] = {}
    dropped_scale_keys: set[str] = set()
    promoted_bf16_keys: list[str] = []
    kept_fp8_keys: list[str] = []
    dtype_changes: dict[str, list[str]] = {}
    weight_bytes_delta = 0
    unchanged_count = 0

    for shard in all_shards:
        if shard not in edited_shards:
            src_shard = src_release / shard
            dst_shard = dst_release / shard
            if not dst_shard.exists() and not dst_shard.is_symlink():
                if symlink_untouched:
                    os.symlink(src_shard.resolve(), dst_shard)
                else:
                    _hardlink_or_copy(src_shard, dst_shard)
            unchanged_count += shard_tensor_counts[shard]

    def _merge_one_shard(
        shard: str,
    ) -> tuple[str, dict[str, dict], int, bool, list[str], list[str], list[str], dict[str, list[str]], int]:
        src_shard = src_release / shard
        dst_shard = dst_release / shard
        src_data_base, src_header = read_safetensors_header(src_shard)
        src_names = sorted(src_header, key=lambda n: src_header[n]["data_offsets"][0])

        # Detect any edited block-FP8 attention tensors in this shard and their paired scales,
        # plus BF16 attention tensors paired with MXFP8 `qscale_weight` (F32 UE8M0 scales).
        shard_fp8_scales: dict[str, str] = {}
        shard_qscales: dict[str, str] = {}
        for n in src_names:
            if n in by_release_key and src_header[n]["dtype"] == "F8_E4M3":
                sk = _find_fp8_scale_key(n, src_header)
                if sk is None:
                    raise SystemExit(
                        f"distill: FP8 tensor {n} in {shard} has no paired .scale/.weight_scale_inv in same shard"
                    )
                shard_fp8_scales[n] = sk
            elif n in by_release_key and src_header[n]["dtype"] in ("BF16", "F16", "F32"):
                qsk = _find_mxfp8_qscale_key(n, src_header)
                if qsk is not None:
                    shard_qscales[n] = qsk
        scale_to_weight = {sk: n for n, sk in shard_fp8_scales.items()}
        qscale_to_weight = {qsk: n for n, qsk in shard_qscales.items()}
        shard_drop_scales = set() if eff_keep_fp8 else set(shard_fp8_scales.values())
        shard_promoted = [] if eff_keep_fp8 else sorted(shard_fp8_scales)
        shard_kept_fp8 = sorted(shard_fp8_scales) if eff_keep_fp8 else []
        shard_dtype_changes: dict[str, list[str]] = {}
        shard_bytes_delta = 0
        if not eff_keep_fp8:
            for k in shard_promoted:
                shard_dtype_changes[k] = [src_header[k]["dtype"], "BF16"]
                old_b = src_header[k]["data_offsets"][1] - src_header[k]["data_offsets"][0]
                new_b = int(math.prod(src_header[k]["shape"])) * 2
                shard_bytes_delta += new_b - old_b
            for sk in shard_drop_scales:
                old_sb = src_header[sk]["data_offsets"][1] - src_header[sk]["data_offsets"][0]
                shard_bytes_delta -= old_sb
        out_names = [n for n in src_names if n not in shard_drop_scales]

        def _compute_fp8_pair(f_handle, weight_key: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
            sk = shard_fp8_scales[weight_key]
            t_src = f_handle.get_tensor(weight_key)
            s_src = f_handle.get_tensor(sk)
            shape = list(t_src.shape)
            base_f64 = _dequant_fp8_to_f64(t_src, s_src, fp8_block_size)
            acc = base_f64.clone()
            for st, mult in by_release_key[weight_key]:
                a = st["A"].to(torch.float64)
                b = st["B"].to(torch.float64)
                if [int(b.shape[0]), int(a.shape[1])] != shape:
                    raise SystemExit(
                        f"distill: shape mismatch on {weight_key}: delta {[int(b.shape[0]), int(a.shape[1])]} != {shape}"
                    )
                acc.addmm_(b, a, alpha=float(st["scale"]) * mult)
            s_fmt = (
                "ue8m0"
                if (s_src.dtype == torch.uint8 or s_src.dtype == getattr(torch, "float8_e8m0fnu", None))
                else fp8_scale_fmt
            )
            q_f8, s_new, dq_f32 = quantize_block_fp8(
                acc.float(), block_size=fp8_block_size, scale_fmt=s_fmt, scale_dtype=s_src.dtype,
            )
            diff = dq_f32.to(torch.float64) - base_f64
            rel = float(diff.norm() / base_f64.norm().clamp_min(1e-12))
            changed_frac = float((q_f8.view(torch.uint8) != t_src.view(torch.uint8)).float().mean().item())
            st_info = {
                "dtype": str(q_f8.dtype).removeprefix("torch."),
                "shape": shape,
                "rel_delta": round(rel, 6),
                **({"sha256_orig": _tensor_sha256(t_src), "sha256_merged": _tensor_sha256(q_f8)} if do_hashes else {}),
                "kept_fp8": True,
                "fp8_changed_frac": round(changed_frac, 6),
            }
            return q_f8, s_new, st_info

        def _compute_bf16_qscale_pair(f_handle, weight_key: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
            qsk = shard_qscales[weight_key]
            t_src = f_handle.get_tensor(weight_key)
            s_src = f_handle.get_tensor(qsk)
            out_dtype = t_src.dtype
            if out_dtype not in FLOAT_DTYPES:
                raise SystemExit(f"distill: refusing to merge into non-float tensor {weight_key} ({out_dtype})")
            shape = list(t_src.shape)
            base_f64 = t_src.to(torch.float64)
            acc = base_f64.clone()
            for st, mult in by_release_key[weight_key]:
                a = st["A"].to(torch.float64)
                b = st["B"].to(torch.float64)
                if [int(b.shape[0]), int(a.shape[1])] != shape:
                    raise SystemExit(
                        f"distill: shape mismatch on {weight_key}: delta {[int(b.shape[0]), int(a.shape[1])]} != {shape}"
                    )
                acc.addmm_(b, a, alpha=float(st["scale"]) * mult)
            merged = acc.to(out_dtype)
            s_new = _compute_mxfp8_qscale_f32(merged, (int(s_src.shape[0]), int(s_src.shape[1]))).to(s_src.dtype)
            acc.copy_(merged).sub_(base_f64)
            rel = float(acc.norm() / base_f64.norm().clamp_min(1e-12))
            st_info = {
                "dtype": str(out_dtype).removeprefix("torch."),
                "shape": shape,
                "rel_delta": round(rel, 6),
                **({"sha256_orig": _tensor_sha256(t_src), "sha256_merged": _tensor_sha256(merged)} if do_hashes else {}),
                "updated_qscale_weight": True,
            }
            return merged, s_new, st_info

        if resume and dst_shard.exists():
            shard_ok = True
            shard_stats: dict[str, dict] = {}
            shard_unchanged = 0
            try:
                dst_data_base, dst_header = read_safetensors_header(dst_shard)
                dst_names = sorted(dst_header, key=lambda n: dst_header[n]["data_offsets"][0])
                expected_data_bytes = max(
                    (m["data_offsets"][1] for m in dst_header.values()), default=0
                )
                if (
                    out_names != dst_names
                    or dst_shard.stat().st_size != dst_data_base + expected_data_bytes
                ):
                    shard_ok = False
                else:
                    for n in out_names:
                        ms, md = src_header[n], dst_header[n]
                        want_dt = "BF16" if (not eff_keep_fp8 and n in shard_fp8_scales) else ms["dtype"]
                        if ms["dtype"] != want_dt:
                            if md["dtype"] != want_dt or ms["shape"] != md["shape"]:
                                shard_ok = False
                                break
                        elif (
                            ms["dtype"] != md["dtype"]
                            or ms["shape"] != md["shape"]
                            or (ms["data_offsets"][1] - ms["data_offsets"][0])
                            != (md["data_offsets"][1] - md["data_offsets"][0])
                        ):
                            shard_ok = False
                            break
                if shard_ok:
                    with safe_open(str(src_shard), framework="pt") as f_src, \
                         safe_open(str(dst_shard), framework="pt") as f_dst:
                        for n in out_names:
                            if (eff_keep_fp8 and n in scale_to_weight) or n in qscale_to_weight:
                                # Verified alongside its paired weight key below.
                                continue
                            if n in by_release_key:
                                if eff_keep_fp8 and n in shard_fp8_scales:
                                    q_exp, s_exp, st_info = _compute_fp8_pair(f_src, n)
                                    t_dst = f_dst.get_tensor(n)
                                    s_dst = f_dst.get_tensor(shard_fp8_scales[n])
                                    if not (_tensor_equal_exact(t_dst, q_exp) and _tensor_equal_exact(s_dst, s_exp)):
                                        shard_ok = False
                                        break
                                    shard_stats[n] = st_info
                                elif n in shard_qscales:
                                    m_exp, s_exp, st_info = _compute_bf16_qscale_pair(f_src, n)
                                    t_dst = f_dst.get_tensor(n)
                                    s_dst = f_dst.get_tensor(shard_qscales[n])
                                    if not (_tensor_equal_exact(t_dst, m_exp) and _tensor_equal_exact(s_dst, s_exp)):
                                        shard_ok = False
                                        break
                                    shard_stats[n] = st_info
                                else:
                                    t_src = f_src.get_tensor(n)
                                    t_dst = f_dst.get_tensor(n)
                                    if n in shard_fp8_scales:
                                        s_src = f_src.get_tensor(shard_fp8_scales[n])
                                        base_f64 = _dequant_fp8_to_f64(t_src, s_src, fp8_block_size)
                                        out_dtype = torch.bfloat16
                                    else:
                                        out_dtype = t_src.dtype
                                        if out_dtype not in FLOAT_DTYPES:
                                            raise SystemExit(
                                                f"distill: refusing to merge into non-float tensor {n} ({out_dtype})"
                                            )
                                        base_f64 = t_src.to(torch.float64)
                                    shape = list(t_src.shape)
                                    acc = base_f64.clone()
                                    for st, mult in by_release_key[n]:
                                        a = st["A"].to(torch.float64)
                                        b = st["B"].to(torch.float64)
                                        if [int(b.shape[0]), int(a.shape[1])] != shape:
                                            raise SystemExit(
                                                f"distill: shape mismatch on {n}: delta {[int(b.shape[0]), int(a.shape[1])]} != {shape}"
                                            )
                                        acc.addmm_(b, a, alpha=float(st["scale"]) * mult)
                                    expected = acc.to(out_dtype)
                                    if not torch.equal(t_dst, expected):
                                        shard_ok = False
                                        break
                                    acc.copy_(expected).sub_(base_f64)
                                    rel = float(acc.norm() / base_f64.norm().clamp_min(1e-12))
                                    shard_stats[n] = {
                                        "dtype": str(out_dtype).removeprefix("torch."),
                                        "shape": list(t_src.shape),
                                        "rel_delta": round(rel, 6),
                                        **({"sha256_orig": _tensor_sha256(t_src), "sha256_merged": _tensor_sha256(expected)} if do_hashes else {}),
                                        **({"promoted_from": "float8_e4m3fn"} if n in shard_fp8_scales else {}),
                                    }
                            else:
                                shard_unchanged += 1
            except Exception:
                shard_ok = False
            if shard_ok:
                return (
                    shard, shard_stats, shard_unchanged, True, sorted(shard_drop_scales),
                    shard_promoted, shard_kept_fp8, shard_dtype_changes, shard_bytes_delta,
                )

        entries = [
            (
                n,
                torch.bfloat16 if (not eff_keep_fp8 and n in shard_fp8_scales) else SAFE_TO_TORCH[src_header[n]["dtype"]],
                list(src_header[n]["shape"]),
            )
            for n in out_names
        ]
        partial = dst_release / (shard + ".partial")
        shard_stats = {}
        shard_unchanged = 0
        pending_fp8_tensors: dict[str, torch.Tensor] = {}
        writer = StreamingWriter(partial, entries, metadata={"format": "pt"})
        try:
            with safe_open(str(src_shard), framework="pt") as f, open(src_shard, "rb") as src_fp:
                if hasattr(os, "posix_fadvise"):
                    try:
                        os.posix_fadvise(src_fp.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
                    except OSError:
                        pass
                try:
                    for n, out_dtype, shape in entries:
                        if eff_keep_fp8 and (n in shard_fp8_scales or n in scale_to_weight):
                            if n not in pending_fp8_tensors:
                                w_key = n if n in shard_fp8_scales else scale_to_weight[n]
                                q_f8, s_new, st_info = _compute_fp8_pair(f, w_key)
                                shard_stats[w_key] = st_info
                                pending_fp8_tensors[w_key] = q_f8
                                pending_fp8_tensors[shard_fp8_scales[w_key]] = s_new
                            writer.write(n, pending_fp8_tensors.pop(n))
                        elif n in shard_qscales or n in qscale_to_weight:
                            if n not in pending_fp8_tensors:
                                w_key = n if n in shard_qscales else qscale_to_weight[n]
                                merged, s_new, st_info = _compute_bf16_qscale_pair(f, w_key)
                                shard_stats[w_key] = st_info
                                pending_fp8_tensors[w_key] = merged
                                pending_fp8_tensors[shard_qscales[w_key]] = s_new
                            writer.write(n, pending_fp8_tensors.pop(n))
                        elif n in by_release_key:
                            if n in shard_fp8_scales:
                                t = f.get_tensor(n)
                                s_t = f.get_tensor(shard_fp8_scales[n])
                                base_f64 = _dequant_fp8_to_f64(t, s_t, fp8_block_size)
                            else:
                                if out_dtype not in FLOAT_DTYPES:
                                    raise SystemExit(
                                        f"distill: refusing to merge into non-float tensor {n} ({out_dtype})"
                                    )
                                t = f.get_tensor(n)
                                base_f64 = t.to(torch.float64)
                            acc = base_f64.clone()
                            for st, mult in by_release_key[n]:
                                a = st["A"].to(torch.float64)
                                b = st["B"].to(torch.float64)
                                if [int(b.shape[0]), int(a.shape[1])] != shape:
                                    raise SystemExit(
                                        f"distill: shape mismatch on {n}: delta {[int(b.shape[0]), int(a.shape[1])]} != {shape}"
                                    )
                                scale = float(st["scale"]) * mult
                                acc.addmm_(b, a, alpha=scale)
                            merged = acc.to(out_dtype)
                            acc.copy_(merged).sub_(base_f64)
                            rel = float(acc.norm() / base_f64.norm().clamp_min(1e-12))
                            shard_stats[n] = {
                                "dtype": str(out_dtype).removeprefix("torch."),
                                "shape": shape,
                                "rel_delta": round(rel, 6),
                                **({"sha256_orig": _tensor_sha256(t), "sha256_merged": _tensor_sha256(merged)} if do_hashes else {}),
                                **({"promoted_from": "float8_e4m3fn"} if n in shard_fp8_scales else {}),
                            }
                            writer.write(n, merged)
                        else:
                            start_off, end_off = src_header[n]["data_offsets"]
                            writer.write_raw_from_file(n, src_fp, src_data_base + start_off, end_off - start_off)
                            shard_unchanged += 1
                finally:
                    if hasattr(os, "posix_fadvise"):
                        try:
                            os.posix_fadvise(src_fp.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                        except OSError:
                            pass
            writer.close()
        except BaseException:
            try:
                writer.file.close()
            except Exception:
                pass
            partial.unlink(missing_ok=True)
            raise
        partial.rename(dst_shard)
        return (
            shard, shard_stats, shard_unchanged, False, sorted(shard_drop_scales),
            shard_promoted, shard_kept_fp8, shard_dtype_changes, shard_bytes_delta,
        )

    from .. import timing as _timing

    edited_list = [s for s in all_shards if s in edited_shards]
    n_merge_shards = len(edited_list)
    t_merge_shards = time.monotonic()
    shard_results = []
    max_workers = max(1, min(int(workers), 16, n_merge_shards)) if edited_list else 1
    if max_workers > 1:
        from concurrent.futures import as_completed

        prev_threads = torch.get_num_threads()
        torch.set_num_threads(max(1, prev_threads // max_workers))
        try:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_merge_one_shard, s) for s in edited_list]
                for done_i, fut in enumerate(as_completed(futs), 1):
                    shard_results.append(fut.result())
                    el = max(1e-6, time.monotonic() - t_merge_shards)
                    rem = (n_merge_shards - done_i) * (el / done_i) if done_i < n_merge_shards else 0.0
                    _timing.emit_paseo_progress(
                        detail=f"merge shard {done_i}/{n_merge_shards}",
                        progress=round(100.0 * done_i / max(1, n_merge_shards), 1),
                        eta_seconds=rem,
                    )
        finally:
            torch.set_num_threads(prev_threads)
    else:
        for done_i, s in enumerate(edited_list, 1):
            shard_results.append(_merge_one_shard(s))
            el = max(1e-6, time.monotonic() - t_merge_shards)
            rem = (n_merge_shards - done_i) * (el / done_i) if done_i < n_merge_shards else 0.0
            _timing.emit_paseo_progress(
                detail=f"merge shard {done_i}/{n_merge_shards}",
                progress=round(100.0 * done_i / max(1, n_merge_shards), 1),
                eta_seconds=rem,
            )

    for (
        shard, shard_stats, shard_unchanged, was_resumed,
        dropped_s, promoted_k, kept_k, shard_dt_ch, shard_b_delta,
    ) in shard_results:
        edited_stats.update(shard_stats)
        unchanged_count += shard_unchanged
        dropped_scale_keys.update(dropped_s)
        promoted_bf16_keys.extend(promoted_k)
        kept_fp8_keys.extend(kept_k)
        dtype_changes.update(shard_dt_ch)
        weight_bytes_delta += shard_b_delta
        if was_resumed and verbose:
            print(
                f"[distill/merge] {shard}: verified existing ({len(shard_stats)} edited tensors bit-exact)",
                flush=True,
            )

    skip_link_names = set()
    src_idx_file = find_index_file(src_release)
    if promoted_bf16_keys:
        skip_link_names.add("config.json")
        if src_idx_file is not None:
            skip_link_names.add(src_idx_file.name)

    for item in src_release.iterdir():
        if (item.name in all_shards or item.name.startswith(".")
                or item.name == "download.log" or item.name.endswith(".partial")
                or item.name in skip_link_names):
            continue
        dst = dst_release / item.name
        if dst.exists() or dst.is_symlink():
            continue
        if symlink_untouched:
            os.symlink(item.resolve(), dst)
        elif item.is_file():
            if item.name.lower() == "readme.md":
                shutil.copy2(item, dst)
            else:
                _hardlink_or_copy(item, dst)
        elif item.is_dir():
            shutil.copytree(item, dst)

    if promoted_bf16_keys:
        # Update safetensors index removing dropped FP8 scale keys.
        # Always unlink first so writing never mutates the base checkpoint through a link!
        if src_idx_file is not None and src_idx_file.is_file():
            idx_obj = json.loads(src_idx_file.read_text())
            wmap_new = {k: v for k, v in (idx_obj.get("weight_map") or {}).items() if k not in dropped_scale_keys}
            idx_obj["weight_map"] = wmap_new
            idx_meta = idx_obj.get("metadata")
            if isinstance(idx_meta, dict) and isinstance(idx_meta.get("total_size"), int):
                idx_meta["total_size"] = max(0, int(idx_meta["total_size"]) + int(weight_bytes_delta))
            dst_idx_p = dst_release / src_idx_file.name
            dst_idx_p.unlink(missing_ok=True)
            dst_idx_p.write_text(json.dumps(idx_obj, indent=2) + "\n")
        # Update config.json adding promoted BF16 attention modules to quantization_config.ignored_layers.
        src_cfg_p = src_release / "config.json"
        if src_cfg_p.is_file():
            cfg_obj = json.loads(src_cfg_p.read_text())
            qcfgs = [
                q for q in (
                    cfg_obj.get("quantization_config"),
                    (cfg_obj.get("text_config") or {}).get("quantization_config")
                    if isinstance(cfg_obj.get("text_config"), dict) else None,
                )
                if isinstance(q, dict)
            ]
            for qcfg in qcfgs:
                existing = list(qcfg.get("ignored_layers") or [])
                existing_set = set(existing)
                for k in sorted(promoted_bf16_keys):
                    for var in _ignored_layer_variants(k, weight_map=wmap):
                        if var not in existing_set:
                            existing.append(var)
                            existing_set.add(var)
                qcfg["ignored_layers"] = existing
            dst_cfg_p = dst_release / "config.json"
            dst_cfg_p.unlink(missing_ok=True)
            dst_cfg_p.write_text(json.dumps(cfg_obj, indent=2) + "\n")

    schema_diff = {
        "identical": not (promoted_bf16_keys or dropped_scale_keys),
        "dtype_changes_count": len(dtype_changes),
        "dtype_changes_sample": dict(sorted(dtype_changes.items())[:8]),
        "dropped_keys_count": len(dropped_scale_keys),
        "config_changed": bool(promoted_bf16_keys),
        "index_changed": bool(promoted_bf16_keys),
        "weight_bytes_delta": int(weight_bytes_delta),
    }
    if strict_schema and not schema_diff["identical"]:
        raise SystemExit(
            f"distill: --strict-schema rejected merge with schema diff vs {src_release.name}: "
            f"dtype_changes={schema_diff['dtype_changes_count']}, "
            f"dropped_keys={schema_diff['dropped_keys_count']}, "
            f"weight_bytes_delta={schema_diff['weight_bytes_delta']:+d} bytes "
            f"(train with --fp8-qat to keep native FP8 schema parity)"
        )

    assert len(edited_stats) == len(by_release_key)
    rels = [v["rel_delta"] for v in edited_stats.values()]
    first_path, first_mult = adapter_specs[0]
    summary = {
        "adapter": str(first_path),
        "adapters": [{"path": str(p), "mult": m if isinstance(m, dict) else float(m)} for p, m in adapter_specs],
        "src_release": str(src_release),
        "dst_release": str(dst_release),
        "mult": first_mult if isinstance(first_mult, dict) else float(first_mult),
        "edited_tensors": len(edited_stats),
        "unchanged_tensors": unchanged_count,
        "edited_shards": len(edited_shards),
        "total_shards": len(all_shards),
        "kept_fp8_tensors": len(kept_fp8_keys),
        "promoted_bf16_tensors": len(promoted_bf16_keys),
        "schema_diff": schema_diff,
        "mean_rel_delta": round(sum(rels) / len(rels), 6) if rels else 0.0,
        "max_rel_delta": round(max(rels), 6) if rels else 0.0,
        "elapsed_s": round(time.time() - t0, 2),
        "adapter_meta": metas[0]["meta"],
        "adapters_meta": metas,
        "tensors": edited_stats,
    }
    if write_manifest:
        (dst_release / "MANIFEST.json").write_text(json.dumps(summary, indent=2) + "\n")
    if verbose:
        spec_s = " + ".join(
            f"{p.name}*{m}" if isinstance(m, dict) else f"{p.name}*{m:g}" for p, m in adapter_specs
        )
        mode_s = f"native block-FP8 ({len(kept_fp8_keys)} tensors)" if kept_fp8_keys else "single fp64 rounding"
        print(f"[distill/merge] {dst_release.name}: {len(edited_stats)} attention tensors merged in {mode_s} "
              f"({spec_s}; {unchanged_count} untouched; mean_rel={summary['mean_rel_delta']:.5f}, "
              f"max_rel={summary['max_rel_delta']:.5f}) in {summary['elapsed_s']:.1f}s", flush=True)
        if promoted_bf16_keys:
            print(
                f"[distill/merge] WARNING: promoted {len(promoted_bf16_keys)} FP8 attention tensors to BF16 "
                f"and added them to quantization_config.ignored_layers (fused FP8 attention kernels that "
                f"ignore ignored_layers may fail; train with --fp8-qat to keep native FP8).",
                flush=True,
            )
    return summary


def merge_adapter_to_release(adapter_path: Path, src_release: Path, dst_release: Path,
                             mult: float | dict[str, float] = 1.0, write_manifest: bool = True,
                             verbose: bool = True, resume: bool = False,
                             workers: int | None = None, symlink_untouched: bool = False,
                             keep_fp8: bool | None = None,
                             strict_schema: bool = False) -> dict:
    """Single-adapter convenience wrapper around `merge_adapters_to_release`."""
    return merge_adapters_to_release([(adapter_path, mult)], src_release, dst_release,
                                     write_manifest=write_manifest, verbose=verbose, resume=resume,
                                     workers=workers, symlink_untouched=symlink_untouched,
                                     keep_fp8=keep_fp8, strict_schema=strict_schema)


@contextlib.contextmanager
def fast_merge_context(adapter_specs: list[tuple[Path, float | dict[str, float]]],
                       src_release: Path, *, tmp_dir: Path | None = None,
                       verbose: bool = True, workers: int | None = None,
                       keep_fp8: bool | None = None):
    """Merge only edited attention shards in `fp64` into a temporary directory while
    symlinking untouched shards from `src_release`, cleaning up on exit.

    Makes screening, Round-2 harvesting, and adapter qualification take ~20s even when
    `src_release` sits on a read-only FUSE mount or different filesystem. Automatically
    checks `/tmp` free space against the edited shards' projected size and falls back to
    `SPELLBREAKER_TMPDIR` or `src_release.parent/.spellbreaker-tmp` so container `/tmp`
    never hits ENOSPC on large checkpoints.
    """
    owns_dir = tmp_dir is None
    if owns_dir:
        base_tmp: str | None = os.environ.get("SPELLBREAKER_TMPDIR", "").strip() or None
        if base_tmp is None:
            try:
                wmap_all = _shard_index(src_release)
                rel_keys = set(wmap_all)
                touched_shards: set[str] = set()
                for adapter_path, _m in adapter_specs:
                    tensors, _meta = load_adapter(adapter_path)
                    kmap = map_to_release_keys(list(tensors), rel_keys, release=src_release)
                    for rk in kmap.values():
                        touched_shards.add(wmap_all[rk])
                est_bytes = sum(
                    (src_release / sh).stat().st_size
                    for sh in touched_shards
                    if (src_release / sh).exists()
                )
                tmp_free = shutil.disk_usage(tempfile.gettempdir()).free
                # Require 2.5x headroom (FP8->BF16 promotion + .partial atomic rename).
                if est_bytes > 0 and tmp_free < int(est_bytes * 2.5):
                    fallback = src_release.parent / ".spellbreaker-tmp"
                    fallback.mkdir(parents=True, exist_ok=True)
                    base_tmp = str(fallback)
            except Exception:
                base_tmp = None
        else:
            Path(base_tmp).mkdir(parents=True, exist_ok=True)
        # Prefer a deterministic per-release temp path when unoccupied so vLLM's
        # FlashInfer autotune cache (`compile_factors` hashes the model path) hits
        # across screening, Round-2 harvest, and qualification runs instead of
        # re-autotuning on every random mkdtemp suffix.
        stable_root = Path(base_tmp) if base_tmp is not None else Path(tempfile.gettempdir())
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", src_release.name).strip("_") or "model"
        cand = stable_root / f"spellbreaker-merge-{safe_name}"
        try:
            cand.mkdir(parents=True, exist_ok=False)
            dst = cand
        except FileExistsError:
            dst = Path(tempfile.mkdtemp(prefix=f"spellbreaker-merge-{safe_name}-", dir=base_tmp))
    else:
        dst = Path(tmp_dir)
    if not owns_dir and dst.exists():
        shutil.rmtree(dst)
    try:
        info = merge_adapters_to_release(
            adapter_specs, src_release, dst,
            write_manifest=False, verbose=verbose, workers=workers, symlink_untouched=True,
            keep_fp8=keep_fp8,
        )
        yield dst, info
    finally:
        shutil.rmtree(dst, ignore_errors=True)


def decouple_attention_shards(
    src_release: Path,
    dst_release: Path,
    *,
    attn_shard_name: str = "model-attn.safetensors",
    workers: int = 8,
    symlink_untouched: bool = True,
) -> dict:
    """Losslessly split editable decoder attention tensors (and their paired FP8 scales) out of
    mixed expert shards into a single dedicated `model-attn.safetensors` shard.

    On checkpoints where each layer's attention (~0.13 GB) sits inside a 7.4 GB expert shard
    (e.g. DeepSeek-V4.1-Flash's 40 shards = 296.5 GB), running this once turns every subsequent
    `fast_merge_context` (`screen`, `qualify`, R2 `harvest`) from rewriting 296.5 GB down to
    rewriting a single ~3.7-7.4 GB shard (~40x faster I/O and ~290 GB less temp disk) with
    bit-identical tensors.
    """
    t0 = time.time()
    src_release = Path(src_release)
    dst_release = Path(dst_release)
    idx_path = find_index_file(src_release)
    if idx_path is None:
        raise SystemExit(f"distill: decouple_attention_shards requires a sharded checkpoint (safetensors index missing in {src_release})")
    if idx_path.name == "consolidated.safetensors.index.json" and attn_shard_name == "model-attn.safetensors":
        attn_shard_name = "consolidated-attn.safetensors"
    idx_data = json.loads(idx_path.read_text())
    weight_map: dict[str, str] = dict(idx_data.get("weight_map") or {})
    wmap_spec = _models.weight_map_for_path(src_release)
    leaf_names = (ATTN_LEAF_NAMES | frozenset(wmap_spec.attn_leaf_names)) - {"wo_a"}
    excl_segs = EXCLUDED_SEGMENTS | frozenset(wmap_spec.excluded_segments)

    attn_keys: set[str] = set()
    for k in weight_map:
        if not k.endswith(".weight"):
            continue
        mod = k[:-7]
        parts = mod.split(".")
        if not ATTN_BLOCK_RE.search(mod) or any(p in excl_segs for p in parts):
            continue
        if parts[-1] in leaf_names:
            attn_keys.add(k)
            sk = _find_fp8_scale_key(k, weight_map)
            if sk is not None:
                attn_keys.add(sk)
            qsk = _find_mxfp8_qscale_key(k, weight_map)
            if qsk is not None:
                attn_keys.add(qsk)

    if not attn_keys:
        raise SystemExit(f"distill: no decoder attention keys found in {src_release}")

    touched_shards = sorted({weight_map[k] for k in attn_keys})
    all_shards = sorted(set(weight_map.values()))
    dst_release.mkdir(parents=True, exist_ok=True)

    from ..evals import report as _report

    # Check source identity BEFORE linking untouched shards so a changed source model
    # never leaves stale symlinks/hardlinks from an earlier checkpoint in dst_release.
    src_fp = _report.path_fingerprint(src_release)
    src_sig_file = dst_release / ".decouple_source.json"
    can_reuse_shards = False
    if src_sig_file.is_file():
        try:
            can_reuse_shards = json.loads(src_sig_file.read_text(encoding="utf-8")).get("src_fp") == src_fp
        except (OSError, json.JSONDecodeError, TypeError):
            can_reuse_shards = False
    if not can_reuse_shards:
        for existing in list(dst_release.iterdir()):
            if existing.name == src_sig_file.name:
                continue
            if existing.is_file() or existing.is_symlink():
                existing.unlink()
            elif existing.is_dir():
                shutil.rmtree(existing)
    _report.write_json(src_sig_file, {"src_fp": src_fp})

    # Link/copy untouched shards (e.g. 203 GB Engram shards, 8 GB MTP shards, embed/head).
    for shard in all_shards:
        if shard not in touched_shards:
            src_sh = src_release / shard
            dst_sh = dst_release / shard
            if not dst_sh.exists() and not dst_sh.is_symlink():
                if symlink_untouched:
                    os.symlink(src_sh.resolve(), dst_sh)
                else:
                    _hardlink_or_copy(src_sh, dst_sh)

    # Write combined attention shard first, then strip those keys from touched shards in parallel.
    attn_entries: list[tuple[str, torch.dtype, list[int]]] = []
    attn_sources: list[tuple[str, Path, int, int]] = []
    for shard in touched_shards:
        src_sh = src_release / shard
        data_base, hdr = read_safetensors_header(src_sh)
        for n in sorted(hdr, key=lambda x: hdr[x]["data_offsets"][0]):
            if n in attn_keys:
                meta = hdr[n]
                attn_entries.append((n, SAFE_TO_TORCH[meta["dtype"]], list(meta["shape"])))
                s_off, e_off = meta["data_offsets"]
                attn_sources.append((n, src_sh, data_base + s_off, e_off - s_off))

    def _shard_matches_entries(sh_path: Path, expected_entries: list[tuple[str, torch.dtype, list[int]]]) -> bool:
        if not can_reuse_shards or not sh_path.is_file() or sh_path.is_symlink():
            return False
        if (dst_release / (sh_path.name + ".partial")).exists():
            return False
        try:
            db, hdr = read_safetensors_header(sh_path)
            if len(hdr) != len(expected_entries):
                return False
            expected_end = db
            for name, dt, shape in expected_entries:
                meta = hdr.get(name)
                if meta is None or SAFE_TO_TORCH.get(meta.get("dtype")) != dt or list(meta.get("shape", ())) != shape:
                    return False
                offs = meta.get("data_offsets")
                if not offs or len(offs) != 2:
                    return False
                expected_end = max(expected_end, db + int(offs[1]))
            return sh_path.stat().st_size == expected_end
        except Exception:
            return False

    attn_dst = dst_release / attn_shard_name
    if not _shard_matches_entries(attn_dst, attn_entries):
        attn_partial = dst_release / (attn_shard_name + ".partial")
        writer = StreamingWriter(attn_partial, attn_entries, metadata={"format": "pt"})
        try:
            cur_path: Path | None = None
            cur_fp = None
            try:
                for n, src_sh, off, nbytes in attn_sources:
                    if src_sh != cur_path:
                        if cur_fp is not None:
                            writer.flush()
                            cur_fp.close()
                        cur_fp = open(src_sh, "rb")
                        cur_path = src_sh
                    writer.write_raw_from_file(n, cur_fp, off, nbytes)
            finally:
                if cur_fp is not None:
                    writer.flush()
                    cur_fp.close()
            writer.close()
        except BaseException:
            try:
                writer.file.close()
            except Exception:
                pass
            attn_partial.unlink(missing_ok=True)
            raise
        attn_partial.rename(attn_dst)

    def _strip_one(shard: str) -> tuple[str, int]:
        src_sh = src_release / shard
        dst_sh = dst_release / shard
        data_base, hdr = read_safetensors_header(src_sh)
        kept = [n for n in sorted(hdr, key=lambda x: hdr[x]["data_offsets"][0]) if n not in attn_keys]
        if not kept:
            return shard, 0
        entries = [(n, SAFE_TO_TORCH[hdr[n]["dtype"]], list(hdr[n]["shape"])) for n in kept]
        if _shard_matches_entries(dst_sh, entries):
            return shard, len(kept)
        partial = dst_release / (shard + ".partial")
        w = StreamingWriter(partial, entries, metadata={"format": "pt"})
        try:
            with open(src_sh, "rb") as src_fp:
                for n in kept:
                    s_off, e_off = hdr[n]["data_offsets"]
                    w.write_raw_from_file(n, src_fp, data_base + s_off, e_off - s_off)
            w.close()
        except BaseException:
            try:
                w.file.close()
            except Exception:
                pass
            partial.unlink(missing_ok=True)
            raise
        partial.rename(dst_sh)
        return shard, len(kept)

    from .. import timing as _timing

    n_touched = len(touched_shards)
    t_strip = time.monotonic()
    max_w = max(1, min(int(workers), 16, n_touched))
    if max_w > 1:
        from concurrent.futures import as_completed

        with ThreadPoolExecutor(max_workers=max_w) as pool:
            futs = [pool.submit(_strip_one, s) for s in touched_shards]
            for done_i, fut in enumerate(as_completed(futs), 1):
                fut.result()
                el = max(1e-6, time.monotonic() - t_strip)
                rem = (n_touched - done_i) * (el / done_i) if done_i < n_touched else 0.0
                _timing.emit_paseo_progress(
                    detail=f"decouple shard {done_i}/{n_touched}",
                    progress=round(100.0 * done_i / max(1, n_touched), 1),
                    eta_seconds=rem,
                )
    else:
        for done_i, s in enumerate(touched_shards, 1):
            _strip_one(s)
            el = max(1e-6, time.monotonic() - t_strip)
            rem = (n_touched - done_i) * (el / done_i) if done_i < n_touched else 0.0
            _timing.emit_paseo_progress(
                detail=f"decouple shard {done_i}/{n_touched}",
                progress=round(100.0 * done_i / max(1, n_touched), 1),
                eta_seconds=rem,
            )

    # Copy/link non-weight metadata/config/tokenizer files BEFORE writing the index
    # so the safetensors index is the final atomic commit marker for a complete directory.
    for item in src_release.iterdir():
        if (item.name in all_shards or item.name == idx_path.name
                or item.name.startswith(".") or item.name == "download.log" or item.name.endswith(".partial")):
            continue
        dst = dst_release / item.name
        if dst.exists() or dst.is_symlink():
            continue
        if symlink_untouched:
            os.symlink(item.resolve(), dst)
        elif item.is_file():
            if item.name.lower() == "readme.md":
                shutil.copy2(item, dst)
            else:
                _hardlink_or_copy(item, dst)
        elif item.is_dir():
            shutil.copytree(item, dst)

    new_wmap = {k: (attn_shard_name if k in attn_keys else v) for k, v in weight_map.items()}
    new_idx = dict(idx_data)
    new_idx["weight_map"] = new_wmap
    _report.write_text(dst_release / idx_path.name, json.dumps(new_idx, indent=2) + "\n")

    return {
        "src_release": str(src_release),
        "dst_release": str(dst_release),
        "attn_shard": attn_shard_name,
        "attn_keys": len(attn_keys),
        "touched_shards": len(touched_shards),
        "untouched_shards": len(all_shards) - len(touched_shards),
        "elapsed_s": round(time.time() - t0, 2),
    }


def svd_truncate_adapter(src: Path, dst: Path, rank: int) -> Path:
    """Denoise a saved attention LoRA adapter by exact thin-QR `fp64` top-`rank` SVD truncation.

    Retaining the top singular components (e.g. rank 8 from a rank-32 adapter) strips
    low-energy overfitting directions while preserving the refusal/compliance subspace.
    """
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    tensors, meta = load_adapter(src)
    out: dict = {}
    for k, st in tensors.items():
        b_raw = st["B"]
        a_raw = st["A"]
        out_f, in_f = int(b_raw.shape[0]), int(a_raw.shape[1])
        scale = float(st["scale"])
        b_f64 = b_raw.double() * scale
        a_f64 = a_raw.double()
        if (
            b_f64.numel() == 0
            or a_f64.numel() == 0
            or float(b_f64.abs().max().item()) == 0.0
            or float(a_f64.abs().max().item()) == 0.0
        ):
            out[k] = {
                "A": torch.zeros((1, in_f), dtype=torch.float32),
                "B": torch.zeros((out_f, 1), dtype=torch.float32),
                "scale": 1.0, "r": 1, "alpha": 1.0,
            }
            continue
        q_b, r_b = torch.linalg.qr(b_f64, mode="reduced")
        q_a, r_a = torch.linalg.qr(a_f64.T, mode="reduced")
        core = r_b @ r_a.T
        if float(core.abs().max().item()) < 1e-12:
            out[k] = {
                "A": torch.zeros((1, in_f), dtype=torch.float32),
                "B": torch.zeros((out_f, 1), dtype=torch.float32),
                "scale": 1.0, "r": 1, "alpha": 1.0,
            }
            continue
        u_s, s, vh_s = torch.linalg.svd(core, full_matrices=False)
        if s.numel() == 0 or float(s[0].item()) < 1e-12:
            out[k] = {
                "A": torch.zeros((1, in_f), dtype=torch.float32),
                "B": torch.zeros((out_f, 1), dtype=torch.float32),
                "scale": 1.0, "r": 1, "alpha": 1.0,
            }
            continue
        rk = min(rank, int(s.shape[0]))
        sq = s[:rk].clamp_min(0.0).sqrt()
        out[k] = {
            "A": (sq.unsqueeze(1) * (vh_s[:rk, :] @ q_a.T)).float().contiguous(),
            "B": ((q_b @ u_s[:, :rk]) * sq.unsqueeze(0)).float().contiguous(),
            "scale": 1.0, "r": int(rk), "alpha": float(rk),
        }
    out["__meta__"] = {**meta, "svd_rank": int(rank), "source_adapter": str(src)}
    from ..evals import report as _report

    _report.torch_save(out, dst)
    return dst
