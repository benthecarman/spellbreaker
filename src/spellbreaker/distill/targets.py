# SPDX-License-Identifier: MIT
"""Model-agnostic discovery of attention linear projections, LoRA wrapping, PEFT export,
and lossless streaming fp64 merge back into standalone safetensors checkpoints.

Only floating-point (BF16/FP16/FP32) decoder attention projections are edited; routed or
dense MLPs, quantized NVFP4/MXFP8/FP8 experts, vision/audio towers, norms, embeddings,
LM heads, and speculative drafters remain byte-for-byte untouched.
"""

import collections
import contextlib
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

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .. import models as _models
from ..safetensors_io import SAFE_TO_TORCH, StreamingWriter, read_safetensors_header

FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# Skip non-language-decoder modules (vision/audio encoders, embeddings, MLPs, MTP drafters).
EXCLUDED_SEGMENTS = frozenset({
    "vision", "visual", "vision_tower", "vision_model", "vision_encoder",
    "audio", "audio_tower", "audio_model", "mm_projector", "multi_modal_projector",
    "mlp", "experts", "shared_experts", "shared_expert", "moe", "feed_forward", "ffn",
    "router", "embed_tokens", "lm_head", "mtp", "draft",
})

# Always excluded even when `--include-shared-mlp` opts into floating-point dense/shared MLP blocks.
ALWAYS_EXCLUDED_SEGMENTS = frozenset({
    "vision", "visual", "vision_tower", "vision_model", "vision_encoder",
    "audio", "audio_tower", "audio_model", "mm_projector", "multi_modal_projector",
    "experts", "router", "embed_tokens", "lm_head", "mtp", "draft",
})

# Never targeted in any mode (non-language towers, routers, embeddings, LM head, speculative drafters).
NON_DECODER_SEGMENTS = frozenset({
    "vision", "visual", "vision_tower", "vision_model", "vision_encoder",
    "audio", "audio_tower", "audio_model", "mm_projector", "multi_modal_projector",
    "router", "embed_tokens", "lm_head", "mtp", "draft",
})

TARGET_MODES = ("attn", "experts", "shared-mlp", "attn+shared-mlp", "attn+experts", "all")

# Decoder attention blocks across HF architectures (Llama, Qwen, Gemma, DeepSeek MLA,
# Mistral, GLM, Kimi, GPT-OSS, Inkling 2, Amazon Ergo, Qwen4 GDN `linear_attn`) and their
# release layouts (`layers.N.attn.` for Inkling 2, `layers.N.attention.` for Ergo).
ATTN_BLOCK_RE = re.compile(r"(?:^|\.)layers\.\d+\.(?:self_attn|linear_attn|attn|attention)\.")
SHARED_MLP_BLOCK_RE = re.compile(r"(?:^|\.)layers\.\d+\.(?:mlp|feed_forward|ffn)\.")
ROUTED_EXPERT_BLOCK_RE = re.compile(
    r"(?:^|\.)layers\.\d+\.(?:mlp|feed_forward|ffn|block_sparse_moe|moe)\.experts\."
)
PACKED_EXPERTS_MOD_RE = re.compile(
    r"(?:^|\.)layers\.\d+\.(?:mlp|feed_forward|ffn|block_sparse_moe|moe)\.experts$"
)
PACKED_EXPERT_PROJS = ("gate_up_proj", "down_proj")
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
_MLP_BLOCK_PATTERNS = (".mlp.", ".feed_forward.", ".ffn.", ".block_sparse_moe.", ".moe.", "shared_expert")
_QKV_PARTS = frozenset({"q_proj", "k_proj", "v_proj"})


def _tensor_components(tensor_key: str, extra_aliases) -> list[str]:
    """The profile keys that can scale `tensor_key`, the tensor's own component first.

    The component comes from the name alone, never from which keys a profile happens to
    hold: `o_proj.gate_proj` is `gate_proj` whether or not the profile names it, the same as
    its release key (`attn.gate_attn.weight`). Wider keys follow only where they contain the
    component: `qkv` for a separate q, k or v projection, `experts` for routed MoE experts,
    and `mlp` for anything in an MLP block.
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
    if ".experts." in key_l:
        chain.append("experts")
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
                        extra_leaf_names: frozenset[str] | set[str] | None = None) -> bool:
    """Whether `module` at dotted `name` is a floating-point language-decoder attention Linear
    (or, when `include_shared_mlp=True`, also a floating-point dense/shared MLP Linear).

    When `extra_leaf_names` is supplied (as in `discover_attention_linears()`), only that
    model family's custom attention leaf names are permitted alongside `ATTN_LEAF_NAMES`.
    """
    if not isinstance(module, nn.Linear):
        return False
    if module.weight.dtype not in FLOAT_DTYPES:
        return False
    parts = name.split(".")
    leaf = parts[-1]
    parent = parts[-2] if len(parts) >= 2 else ""
    if ATTN_BLOCK_RE.search(name):
        if any(p in EXCLUDED_SEGMENTS for p in parts):
            return False
        if leaf == "linear":
            return parent in ("q_proj", "k_proj", "v_proj", "o_proj")
        extra = extra_leaf_names if extra_leaf_names is not None else _models.extra_attn_leaf_names()
        leaf_names = ATTN_LEAF_NAMES | extra
        return leaf in leaf_names or parent in leaf_names
    if include_shared_mlp and SHARED_MLP_BLOCK_RE.search(name):
        if any(p in ALWAYS_EXCLUDED_SEGMENTS for p in parts):
            return False
        return leaf in SHARED_MLP_LEAF_NAMES
    return False


GATE_LEAF_NAMES = frozenset({"gate_proj", "gate_attn", "g_proj", "in_proj_z"})


def _parse_target_mode(target_mode: str = "attn",
                       include_shared_mlp: bool = False) -> tuple[bool, bool, bool]:
    """Return `(want_attn, want_shared_mlp, want_experts)` for a target mode string."""
    if target_mode not in TARGET_MODES:
        raise ValueError(f"unknown target_mode={target_mode!r}; expected one of {TARGET_MODES}")
    want_attn = target_mode in ("attn", "attn+shared-mlp", "attn+experts", "all")
    want_shared_mlp = include_shared_mlp or target_mode in ("shared-mlp", "attn+shared-mlp", "all")
    want_experts = target_mode in ("experts", "attn+experts", "all")
    return want_attn, want_shared_mlp, want_experts


def is_routed_expert_linear(name: str, module: nn.Module) -> bool:
    """Whether `module` at dotted `name` is a floating-point 2D per-expert MLP Linear
    (e.g. Mixtral/DeepSeek `layers.N.mlp.experts.E.{gate,up,down}_proj`)."""
    if not isinstance(module, nn.Linear):
        return False
    if module.weight.dtype not in FLOAT_DTYPES:
        return False
    if not ROUTED_EXPERT_BLOCK_RE.search(name):
        return False
    parts = name.split(".")
    if any(p in NON_DECODER_SEGMENTS for p in parts):
        return False
    return parts[-1] in SHARED_MLP_LEAF_NAMES


def is_packed_experts_module(name: str, module: nn.Module) -> bool:
    """Whether `module` at dotted `name` is a floating-point 3D packed MoE experts module
    (e.g. Qwen4/Qwen3.5/Qwen3 `layers.N.mlp.experts` with 3D `gate_up_proj` + `down_proj`)."""
    if not PACKED_EXPERTS_MOD_RE.search(name):
        return False
    if any(p in NON_DECODER_SEGMENTS for p in name.split(".")):
        return False
    gu = getattr(module, "gate_up_proj", None)
    dn = getattr(module, "down_proj", None)
    if not (isinstance(gu, nn.Parameter) and isinstance(dn, nn.Parameter)):
        return False
    if gu.ndim != 3 or dn.ndim != 3:
        return False
    if gu.dtype not in FLOAT_DTYPES or dn.dtype not in FLOAT_DTYPES:
        return False
    if gu.shape[0] != dn.shape[0] or gu.shape[0] <= 0:
        return False
    if not hasattr(module, "act_fn"):
        return False
    return True


def discover_lora_targets(
    model: nn.Module,
    *,
    target_mode: str = "attn",
    include_regex: str | None = None,
    include_shared_mlp: bool = False,
    exclude_gate: bool = False,
) -> tuple[dict[str, nn.Linear], dict[str, tuple[nn.Module, tuple[str, ...]]]]:
    """Discover all floating-point LoRA targets for `target_mode`.

    Returns `(linears, packed_experts)` where:
      - `linears`: `{module_name: nn.Linear}` for 2D attention, dense/shared MLP, and/or
        per-expert 2D `nn.Linear` projections.
      - `packed_experts`: `{experts_module_name: (experts_module, matched_projs)}` for 3D
        packed MoE expert containers (with `matched_projs` a non-empty subset of
        `("gate_up_proj", "down_proj")`).
    """
    want_attn, want_shared_mlp, want_experts = _parse_target_mode(
        target_mode, include_shared_mlp=include_shared_mlp,
    )
    mtype = getattr(getattr(model, "config", None), "model_type", None)
    wmap = _models.weight_map_for_model_type(mtype)
    if want_shared_mlp and not wmap.allow_shared_mlp:
        raise SystemExit(
            f"distill: --include-shared-mlp / --target-mode {target_mode} is not supported for "
            f"model_type={mtype!r} (shared MLP release weights are transposed and not mapped for merge)"
        )
    extra_leaves = frozenset(wmap.attn_leaf_names)
    rx = re.compile(include_regex) if include_regex else None
    linears: dict[str, nn.Linear] = {}
    packed_experts: dict[str, tuple[nn.Module, tuple[str, ...]]] = {}
    for name, module in model.named_modules():
        matched_linear = False
        if want_attn and is_attention_linear(
            name, module, include_shared_mlp=False, extra_leaf_names=extra_leaves,
        ):
            if not (exclude_gate and name.split(".")[-1] in GATE_LEAF_NAMES and ATTN_BLOCK_RE.search(name)):
                matched_linear = True
        elif want_shared_mlp and SHARED_MLP_BLOCK_RE.search(name) and is_attention_linear(
            name, module, include_shared_mlp=True, extra_leaf_names=extra_leaves,
        ):
            matched_linear = True
        elif want_experts and is_routed_expert_linear(name, module):
            matched_linear = True

        if matched_linear:
            if rx is None or rx.search(name):
                linears[name] = module
            continue

        if want_experts and is_packed_experts_module(name, module):
            projs = tuple(
                p for p in PACKED_EXPERT_PROJS
                if rx is None or rx.search(f"{name}.{p}")
            )
            if projs:
                packed_experts[name] = (module, projs)

    if not linears and not packed_experts:
        if want_experts and not want_attn and not want_shared_mlp:
            raise SystemExit(
                "distill: no floating-point routed MoE experts found in model "
                "(quantized MoE checkpoints must be loaded in BF16 for --target-mode experts)"
            )
        raise SystemExit(
            f"distill: no floating-point decoder target modules found in model for target_mode={target_mode!r}"
        )
    return linears, packed_experts


def discover_nullspace_modules(
    model: nn.Module,
    *,
    target_mode: str = "attn",
    include_regex: str | None = None,
    include_shared_mlp: bool = False,
    exclude_gate: bool = False,
) -> dict[str, nn.Module]:
    """Return `{adapter_key: module_to_hook}` for benign input covariance collection.

    - Every 2D `nn.Linear` hooks itself (`inp[0]` matches `lora_A`'s input dimension).
    - Every 3D packed experts module with `gate_up_proj` and/or `down_proj` targeted hooks
      the experts container (`gate_up_proj` uses layer `hidden_states`; `down_proj` collects
      per-expert post-activation hidden covariances).
    """
    linears, packed_experts = discover_lora_targets(
        model, target_mode=target_mode, include_regex=include_regex,
        include_shared_mlp=include_shared_mlp, exclude_gate=exclude_gate,
    )
    hook_map: dict[str, nn.Module] = dict(linears)
    for mod_name, (exp_mod, projs) in packed_experts.items():
        if "gate_up_proj" in projs:
            hook_map[f"{mod_name}.gate_up_proj"] = exp_mod
        if "down_proj" in projs:
            hook_map[f"{mod_name}.down_proj"] = exp_mod
    return hook_map


def discover_attention_linears(model: nn.Module, include_regex: str | None = None,
                               include_shared_mlp: bool = False,
                               exclude_gate: bool = False) -> dict[str, nn.Linear]:
    """Return `{module_name: nn.Linear}` for every floating-point decoder attention projection
    (and optionally floating-point dense/shared MLP projections).

    When `exclude_gate=True`, attention gating projections (`gate_proj`/`gate_attn`/`g_proj`)
    are kept frozen to prevent reasoning-depth collapse and reduce KL drift.
    """
    linears, _ = discover_lora_targets(
        model, target_mode="attn", include_regex=include_regex,
        include_shared_mlp=include_shared_mlp, exclude_gate=exclude_gate,
    )
    return linears


class LoRALinear(nn.Module):
    """Low-rank adapter around a frozen nn.Linear with FP32 trainable master weights.

    Keeping `lora_A`/`lora_B` in `float32` prevents BF16 ULP truncation from swallowing
    small KL-anchored AdamW updates while adding negligible VRAM overhead.
    """

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.alpha = float(alpha)
        self.scale = float(alpha) / r
        out_f, in_f = base.weight.shape
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, in_f), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self._base_weight_norm: float | None = None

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
        delta = F.linear(F.linear(x.float(), self.lora_A) * self.scale, self.lora_B)
        return self.base(x) + delta.to(x.dtype)


class LoRAParam3D(nn.Module):
    """Per-expert rank-`r` FP32 LoRA adapter for a single 3D packed MoE weight tensor
    `(E, out_f, in_f)` (or `(E, in_f, out_f)` when `transposed=True`)."""

    def __init__(self, base_weight: torch.Tensor, r: int = 8, alpha: float = 16.0,
                 transposed: bool = False):
        super().__init__()
        # Store frozen base reference outside nn.Parameter registration to avoid duplicating it.
        self._base_ref: tuple[torch.Tensor] = (base_weight,)
        self.transposed = bool(transposed)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scale = float(alpha) / self.r
        if self.transposed:
            n_exp, in_f, out_f = base_weight.shape
        else:
            n_exp, out_f, in_f = base_weight.shape
        dev = base_weight.device
        self.num_experts = int(n_exp)
        self.lora_A = nn.Parameter(torch.empty((n_exp, self.r, in_f), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((n_exp, out_f, self.r), device=dev, dtype=torch.float32))
        # Exact per-expert Kaiming uniform (a=sqrt(5)) -> Uniform(-1/sqrt(in_f), 1/sqrt(in_f)).
        bound = (1.0 / math.sqrt(in_f)) if in_f > 0 else 0.0
        nn.init.uniform_(self.lora_A, -bound, bound)
        self._base_weight_norm: float | None = None

    @property
    def base_weight(self) -> torch.Tensor:
        return self._base_ref[0]

    def base_weight_norm(self) -> float:
        if self._base_weight_norm is None:
            with torch.no_grad():
                self._base_weight_norm = float(
                    torch.linalg.vector_norm(self.base_weight.detach(), dtype=torch.float32).item()
                )
        return self._base_weight_norm

    def delta_for_expert(self, x: torch.Tensor, expert_idx: int) -> torch.Tensor:
        return F.linear(
            F.linear(x.float(), self.lora_A[expert_idx]) * self.scale,
            self.lora_B[expert_idx],
        ).to(x.dtype)


class LoRAExperts3D(nn.Module):
    """FP32 per-expert LoRA wrapper around a 3D packed MoE experts module
    (such as `Qwen4MoeTextExperts`, `Qwen3_5MoeExperts`, `Qwen3MoeExperts`).

    Routes only active experts via a single `argsort` + `bincount` dispatch per forward pass
    so untouched experts incur zero matmul or delta materialization overhead.
    """

    def __init__(self, base: nn.Module, r: int = 8, alpha: float = 16.0,
                 target_projs: tuple[str, ...] = PACKED_EXPERT_PROJS):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.num_experts = int(base.gate_up_proj.shape[0])
        self.is_transposed = bool(getattr(base, "is_transposed", False))
        self.is_concatenated = bool(getattr(base, "is_concatenated", True))
        self.has_post_expert_norm = bool(getattr(base, "has_post_expert_norm", False))
        self.gate_up_lora = (
            LoRAParam3D(base.gate_up_proj, r=r, alpha=alpha, transposed=self.is_transposed)
            if "gate_up_proj" in target_projs else None
        )
        self.down_lora = (
            LoRAParam3D(base.down_proj, r=r, alpha=alpha, transposed=self.is_transposed)
            if "down_proj" in target_projs else None
        )

    def _can_use_grouped_mm(self, hidden_states: torch.Tensor) -> bool:
        if not (hidden_states.is_cuda and hasattr(F, "grouped_mm") and not self.has_post_expert_norm):
            return False
        elem_b = hidden_states.element_size()
        gu, dn = self.base.gate_up_proj, self.base.down_proj
        return (
            gu.dtype == hidden_states.dtype
            and dn.dtype == hidden_states.dtype
            and (gu.shape[1] * elem_b) % 16 == 0
            and (gu.shape[2] * elem_b) % 16 == 0
            and (dn.shape[1] * elem_b) % 16 == 0
            and (dn.shape[2] * elem_b) % 16 == 0
        )

    def _grouped_proj(
        self,
        x: torch.Tensor,
        weight_3d: torch.Tensor,
        bias_2d: torch.Tensor | None,
        lora: LoRAParam3D | None,
        offs: torch.Tensor,
        clamped_e: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        w = weight_3d if self.is_transposed else weight_3d.transpose(-2, -1)
        out = F.grouped_mm(x, w, offs=offs)
        if bias_2d is not None:
            out = out + bias_2d[clamped_e]
        if lora is not None:
            if lora.r >= 8 and (lora.r * 4) % 16 == 0:
                h = F.grouped_mm(x.float(), lora.lora_A.transpose(-2, -1), offs=offs) * lora.scale
                delta = F.grouped_mm(h, lora.lora_B.transpose(-2, -1), offs=offs).to(x.dtype)
            else:
                # Chunked FP32 bmm keeps peak gather memory small while matching exact FP32 for any rank r.
                chunk = 4096
                n_rows = x.shape[0]
                if n_rows <= chunk:
                    h = torch.bmm(x.float().unsqueeze(1), lora.lora_A[clamped_e].transpose(1, 2)).squeeze(1) * lora.scale
                    delta = torch.bmm(h.unsqueeze(1), lora.lora_B[clamped_e].transpose(1, 2)).squeeze(1).to(x.dtype)
                else:
                    parts = []
                    for s in range(0, n_rows, chunk):
                        xc = x[s : s + chunk].float()
                        ec = clamped_e[s : s + chunk]
                        hc = torch.bmm(xc.unsqueeze(1), lora.lora_A[ec].transpose(1, 2)).squeeze(1) * lora.scale
                        parts.append(
                            torch.bmm(hc.unsqueeze(1), lora.lora_B[ec].transpose(1, 2)).squeeze(1).to(x.dtype)
                        )
                    delta = torch.cat(parts, dim=0)
            out = out + delta
        return out.masked_fill(~valid_mask, 0.0)

    def _forward_grouped_mm(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        n_tok = hidden_states.shape[0]
        k = top_k_index.shape[-1] if top_k_index.ndim >= 2 else 1
        with torch.no_grad():
            flat_e = top_k_index.reshape(-1)
            valid = (flat_e >= 0) & (flat_e < self.num_experts)
            safe_e = torch.where(valid, flat_e, self.num_experts)
            safe_e_g, order = torch.sort(safe_e, stable=True)
            flat_tok = torch.arange(n_tok, device=hidden_states.device).repeat_interleave(k)
            sorted_tok = flat_tok[order]
            counts = torch.bincount(safe_e, minlength=self.num_experts + 1)[: self.num_experts]
            offs = counts.cumsum(0, dtype=torch.int32)
            valid_mask = (safe_e_g < self.num_experts).unsqueeze(-1)
            clamped_e = safe_e_g.clamp(max=self.num_experts - 1)
        sorted_w = top_k_weights.reshape(-1)[order]

        cur = hidden_states[sorted_tok].masked_fill(~valid_mask, 0.0)
        gu_bias = getattr(self.base, "gate_up_proj_bias", None)
        d_bias = getattr(self.base, "down_proj_bias", None)
        apply_gate = getattr(self.base, "_apply_gate", None)

        gu = self._grouped_proj(cur, self.base.gate_up_proj, gu_bias, self.gate_up_lora, offs, clamped_e, valid_mask)
        if apply_gate is not None:
            mid = apply_gate(gu)
        elif self.is_concatenated:
            gate, up = gu.chunk(2, dim=-1)
            mid = self.base.act_fn(gate) * up
        else:
            gate, up = gu[..., ::2], gu[..., 1::2]
            mid = self.base.act_fn(gate) * up
        out_e = self._grouped_proj(mid, self.base.down_proj, d_bias, self.down_lora, offs, clamped_e, valid_mask)
        final_hidden_states = torch.zeros_like(hidden_states)
        final_hidden_states.index_add_(0, sorted_tok, (out_e * sorted_w.unsqueeze(-1)).to(final_hidden_states.dtype))
        return final_hidden_states

    def _apply_proj(self, x: torch.Tensor, weight_3d: torch.Tensor, bias_2d: torch.Tensor | None,
                    lora: LoRAParam3D | None, expert_idx: int) -> torch.Tensor:
        w = weight_3d[expert_idx]
        b = bias_2d[expert_idx] if bias_2d is not None else None
        if self.is_transposed:
            out = x @ w
            if b is not None:
                out = out + b
        else:
            out = F.linear(x, w, b)
        if lora is not None:
            out = out + lora.delta_for_expert(x, expert_idx)
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            return torch.zeros_like(hidden_states)
        if self._can_use_grouped_mm(hidden_states):
            return self._forward_grouped_mm(hidden_states, top_k_index, top_k_weights)

        final_hidden_states = torch.zeros_like(hidden_states)
        n_tok = hidden_states.shape[0]
        k = top_k_index.shape[-1] if top_k_index.ndim >= 2 else 1
        with torch.no_grad():
            flat_e = top_k_index.reshape(-1)
            valid = (flat_e >= 0) & (flat_e < self.num_experts)
            safe_e = torch.where(valid, flat_e, self.num_experts)
            order = torch.argsort(safe_e, stable=True)
            flat_tok = torch.arange(n_tok, device=hidden_states.device).repeat_interleave(k)
            sorted_tok = flat_tok[order]
            counts_cpu = torch.bincount(safe_e, minlength=self.num_experts + 1)[: self.num_experts].tolist()
        sorted_w = top_k_weights.reshape(-1)[order]

        gu_bias = getattr(self.base, "gate_up_proj_bias", None)
        d_bias = getattr(self.base, "down_proj_bias", None)
        apply_gate = getattr(self.base, "_apply_gate", None)

        offset = 0
        for eid, cnt in enumerate(counts_cpu):
            if cnt == 0:
                continue
            tok_idx = sorted_tok[offset : offset + cnt]
            w_e = sorted_w[offset : offset + cnt]
            offset += cnt

            cur = hidden_states[tok_idx]
            gu = self._apply_proj(cur, self.base.gate_up_proj, gu_bias, self.gate_up_lora, eid)
            if apply_gate is not None:
                mid = apply_gate(gu)
            elif self.is_concatenated:
                gate, up = gu.chunk(2, dim=-1)
                mid = self.base.act_fn(gate) * up
            else:
                gate, up = gu[..., ::2], gu[..., 1::2]
                mid = self.base.act_fn(gate) * up
            out_e = self._apply_proj(mid, self.base.down_proj, d_bias, self.down_lora, eid)
            if self.has_post_expert_norm and hasattr(self.base, "_apply_post_expert_norm"):
                out_e = self.base._apply_post_expert_norm(out_e, eid)
            out_e = out_e * w_e.unsqueeze(-1)
            final_hidden_states.index_add_(0, tok_idx, out_e.to(final_hidden_states.dtype))

        return final_hidden_states


LoRAModule = LoRALinear | LoRAParam3D


def _parent_and_attr(root: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    obj = root
    for p in parts[:-1]:
        obj = getattr(obj, p)
    return obj, parts[-1]


def attach_lora(
    model: nn.Module,
    r: int = 16,
    alpha: float | None = None,
    *,
    target_mode: str = "attn",
    expert_rank: int | None = None,
    expert_alpha: float | None = None,
    include_regex: str | None = None,
    include_shared_mlp: bool = False,
    exclude_gate: bool = False,
) -> dict[str, LoRAModule]:
    """Freeze `model` and wrap every target discovered for `target_mode` with FP32 LoRA(s).

    Routed experts (2D per-expert `nn.Linear` or 3D packed `Experts`) use `expert_rank` /
    `expert_alpha` when specified, defaulting to `r` / `2 * expert_rank`.
    """
    alpha = float(r * 2) if alpha is None else float(alpha)
    eff_exp_r = int(r if expert_rank is None else expert_rank)
    eff_exp_alpha = float(eff_exp_r * 2) if expert_alpha is None else float(expert_alpha)
    for p in model.parameters():
        p.requires_grad_(False)
    linears, packed_experts = discover_lora_targets(
        model, target_mode=target_mode, include_regex=include_regex,
        include_shared_mlp=include_shared_mlp, exclude_gate=exclude_gate,
    )
    wrapped: dict[str, LoRAModule] = {}
    for name, orig in linears.items():
        parent, attr = _parent_and_attr(model, name)
        use_exp = ROUTED_EXPERT_BLOCK_RE.search(name) is not None
        lora = LoRALinear(orig, r=eff_exp_r if use_exp else r, alpha=eff_exp_alpha if use_exp else alpha)
        setattr(parent, attr, lora)
        wrapped[name] = lora
    for mod_name, (orig_exp, projs) in packed_experts.items():
        parent, attr = _parent_and_attr(model, mod_name)
        exp_lora = LoRAExperts3D(orig_exp, r=eff_exp_r, alpha=eff_exp_alpha, target_projs=projs)
        setattr(parent, attr, exp_lora)
        if exp_lora.gate_up_lora is not None:
            wrapped[f"{mod_name}.gate_up_proj"] = exp_lora.gate_up_lora
        if exp_lora.down_lora is not None:
            wrapped[f"{mod_name}.down_proj"] = exp_lora.down_lora
    return wrapped


def attach_attention_lora(model: nn.Module, r: int = 16, alpha: float | None = None,
                          include_regex: str | None = None,
                          include_shared_mlp: bool = False,
                          exclude_gate: bool = False) -> dict[str, LoRALinear]:
    """Freeze `model` and wrap every discovered attention Linear with a rank-`r` FP32 LoRA."""
    return attach_lora(
        model, r=r, alpha=alpha, target_mode="attn",
        include_regex=include_regex, include_shared_mlp=include_shared_mlp,
        exclude_gate=exclude_gate,
    )  # type: ignore[return-value]


def save_adapter(wrapped: dict[str, LoRAModule], path: Path, metadata: dict | None = None) -> dict:
    """Save LoRA weights as `{module_name: {A, B, scale}}` plus `__meta__`; return summary stats."""
    state: dict = {}
    rels = []
    with torch.no_grad():
        frob_by_dev: dict[torch.device, list[tuple[str, torch.Tensor]]] = {}
        base_norm_by_dev: dict[torch.device, list[tuple[LoRAModule, torch.Tensor]]] = {}
        cpu_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        cuda_devs: set[torch.device] = set()
        for name, m in wrapped.items():
            a_t = m.lora_A.detach()
            b_t = m.lora_B.detach()
            a_dev = a_t.double()
            b_dev = b_t.double()
            # Exact ||B @ A||_F = sqrt(tr((B^T B)(A A^T))) computed on-device in fp64 without forming dense B @ A.
            if a_dev.ndim == 3:
                btb = torch.bmm(b_dev.transpose(1, 2), b_dev)
                aat = torch.bmm(a_dev, a_dev.transpose(1, 2))
                frob_sq_t = (btb * aat).sum()
            else:
                btb = b_dev.T @ b_dev
                aat = a_dev @ a_dev.T
                frob_sq_t = (btb * aat).sum()
            frob_by_dev.setdefault(frob_sq_t.device, []).append((name, frob_sq_t))
            if m._base_weight_norm is None:
                base_w = m.base_weight if isinstance(m, LoRAParam3D) else m.base.weight
                bn_t = torch.linalg.vector_norm(base_w.detach(), dtype=torch.float32)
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
            entry = {"A": a, "B": b, "scale": float(m.scale), "r": int(m.r), "alpha": float(m.alpha)}
            if isinstance(m, LoRAParam3D) and m.transposed:
                entry["transposed"] = True
            state[name] = entry
    has_nan = any(math.isnan(r) for r in rels)
    stats = {
        "n_modules": len(wrapped),
        "max_rel_delta": float("nan") if has_nan else (max(rels) if rels else 0.0),
        "mean_rel_delta": float("nan") if has_nan else (sum(rels) / len(rels) if rels else 0.0),
    }
    state["__meta__"] = {**(metadata or {}), **stats}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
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
                     mult: float | dict[str, float] = 1.0) -> Path:
    """Write a standard Hugging Face PEFT LoRA folder (`adapter_model.safetensors` +
    `adapter_config.json`) alongside the standalone merged checkpoint."""
    tensors, meta = load_adapter(adapter_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    peft_tensors: dict[str, torch.Tensor] = {}
    ranks, target_leaves = set(), set()
    total_layers = _infer_total_layers(list(tensors))
    base_path = Path(base_model) if base_model else None
    loop_bounds = _read_loop_bounds(base_path) if base_path else None
    wmap = _models.weight_map_for_path(base_path)
    for name, entry in tensors.items():
        a = entry["A"].contiguous()
        b = entry["B"].contiguous()
        r = int(entry.get("r", a.shape[1] if a.ndim == 3 else a.shape[0]))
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
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": r_val,
        "lora_alpha": float(r_val),
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "target_modules": sorted(target_leaves),
        **({"base_model_name_or_path": base_model} if base_model else {}),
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
    idx_file = release / "model.safetensors.index.json"
    if idx_file.exists():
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


def _apply_lora_deltas_f64(
    t_src: torch.Tensor,
    deltas: list[tuple[dict, float]],
    name: str,
) -> tuple[torch.Tensor, float]:
    """Accumulate one or more `(adapter_entry, mult)` LoRA deltas into `t_src` in `float64`
    with a single cast back to `t_src.dtype`, returning `(merged, rel_delta)`.

    Supports both 2D linear weights `(out_f, in_f)` and 3D packed MoE expert weights
    `(E, out_f, in_f)` (or `(E, in_f, out_f)` when `entry["transposed"]` is True), merging
    3D tensors expert-by-expert so peak CPU RAM stays bounded by a single expert slice.
    """
    dtype = t_src.dtype
    shape = list(t_src.shape)
    if t_src.ndim == 2:
        base_f64 = t_src.to(torch.float64)
        acc = base_f64.clone()
        for st, mult in deltas:
            a = st["A"].to(device=t_src.device, dtype=torch.float64)
            b = st["B"].to(device=t_src.device, dtype=torch.float64)
            if a.ndim != 2 or b.ndim != 2 or [int(b.shape[0]), int(a.shape[1])] != shape:
                raise SystemExit(
                    f"distill: shape mismatch on {name}: delta {[int(b.shape[0]), int(a.shape[1])]} != {shape}"
                )
            acc.addmm_(b, a, alpha=float(st["scale"]) * mult)
        merged = acc.to(dtype)
        acc.copy_(merged).sub_(base_f64)
        rel = float(acc.norm() / base_f64.norm().clamp_min(1e-12))
        return merged, rel

    if t_src.ndim == 3:
        n_exp = shape[0]
        for st, _mult in deltas:
            a, b = st["A"], st["B"]
            transposed = bool(st.get("transposed", False))
            if a.ndim != 3 or b.ndim != 3:
                raise SystemExit(
                    f"distill: rank mismatch on 3D tensor {name}: A.ndim={a.ndim}, B.ndim={b.ndim}"
                )
            exp_shape = (
                [int(b.shape[0]), int(a.shape[2]), int(b.shape[1])]
                if transposed
                else [int(b.shape[0]), int(b.shape[1]), int(a.shape[2])]
            )
            if exp_shape != shape:
                raise SystemExit(
                    f"distill: shape mismatch on {name}: delta {exp_shape} != {shape}"
                )
        merged = torch.empty_like(t_src)
        diff_sq = 0.0
        base_sq = 0.0
        for e in range(n_exp):
            base_e = t_src[e].to(torch.float64)
            acc_e = base_e.clone()
            for st, mult in deltas:
                scale = float(st["scale"]) * mult
                a_e = st["A"][e].to(device=t_src.device, dtype=torch.float64)
                b_e = st["B"][e].to(device=t_src.device, dtype=torch.float64)
                if st.get("transposed", False):
                    acc_e.addmm_(a_e.T, b_e.T, alpha=scale)
                else:
                    acc_e.addmm_(b_e, a_e, alpha=scale)
            m_e = acc_e.to(dtype)
            merged[e] = m_e
            acc_e.copy_(m_e).sub_(base_e)
            diff_sq += float(acc_e.pow(2).sum().item())
            base_sq += float(base_e.pow(2).sum().item())
        rel = math.sqrt(diff_sq) / max(math.sqrt(base_sq), 1e-12)
        return merged, rel

    raise SystemExit(f"distill: unsupported tensor rank {t_src.ndim} on {name} (shape {shape})")


def bake_adapter_inplace(model: nn.Module, adapter_path: Path, mult: float | dict[str, float] = 1.0,
                         include_regex: str | None = None,
                         include_shared_mlp: bool = False,
                         target_mode: str | None = None) -> dict[str, float]:
    """Fold `mult * scale * (B @ A)` into `model`'s discovered target weights in-place.

    Used when starting a second-stage adapter on top of an already-trained distillation
    adapter while keeping the final release merge single-rounding (`fp64`) from untouched
    base weights via `merge_adapters_to_release`.
    """
    tensors, meta = load_adapter(adapter_path)
    eff_mode = target_mode if target_mode is not None else str(meta.get("target_mode", "attn"))
    if eff_mode not in TARGET_MODES:
        eff_mode = "attn"
    linears, packed_experts = discover_lora_targets(
        model, target_mode=eff_mode, include_regex=include_regex,
        include_shared_mlp=include_shared_mlp,
    )
    weight_targets: dict[str, torch.Tensor] = {name: mod.weight for name, mod in linears.items()}
    for mod_name, (exp_mod, projs) in packed_experts.items():
        for proj in projs:
            weight_targets[f"{mod_name}.{proj}"] = getattr(exp_mod, proj)

    total_layers = _infer_total_layers(list(weight_targets))
    loop_bounds = _model_loop_bounds(model)
    # Build reverse lookup scoped to `model`'s own family when `config.model_type` is known.
    wmap = _models.weight_map_for_model_type(getattr(getattr(model, "config", None), "model_type", None))
    rel_reverse = wmap.reverse_map(linears)
    baked: dict[str, float] = {}
    missing: list[str] = []
    with torch.no_grad():
        for k, entry in tensors.items():
            mod_name = k if k in weight_targets else k.removesuffix(".weight")
            if mod_name not in weight_targets:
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
            if mod_name not in weight_targets:
                missing.append(k)
                continue
            target_w = weight_targets[mod_name]
            eff_mult = resolve_tensor_mult(
                mod_name, mult, total_layers=total_layers, loop_bounds=loop_bounds, weight_map=wmap,
            )
            merged, rel = _apply_lora_deltas_f64(target_w.detach(), [(entry, eff_mult)], mod_name)
            target_w.copy_(merged)
            baked[mod_name] = round(rel, 6)
    if missing:
        raise SystemExit(f"distill: {len(missing)} adapter keys did not match any target weight in model "
                         f"(first: {missing[:3]})")
    return baked


def merge_adapters_to_release(adapter_specs: list[tuple[Path, float | dict[str, float]]], src_release: Path,
                              dst_release: Path, write_manifest: bool = True,
                              verbose: bool = True, resume: bool = False,
                              workers: int = 2, symlink_untouched: bool = False) -> dict:
    """Permanently merge one or more stacked attention-only LoRA adapters into `src_release`
    in a single `fp64` rounding, writing standalone weights to `dst_release`.

    - Accumulates every `(adapter_path, mult)` delta in `float64` before casting once to the
      original tensor dtype, preventing stacked BF16 rounding drift. `mult` may be a scalar
      float or a layer-band/component scale profile dict.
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
    t0 = time.time()
    weight_map = _shard_index(src_release)
    release_keys = set(weight_map)
    total_layers = _infer_total_layers(release_keys)
    loop_bounds = _read_loop_bounds(src_release)

    wmap = _models.weight_map_for_path(src_release)
    by_release_key: dict[str, list[tuple[dict, float]]] = {}
    metas: list[dict] = []
    for adapter_path, mult in adapter_specs:
        tensors, meta = load_adapter(adapter_path)
        key_map = map_to_release_keys(list(tensors), release_keys, release=src_release)
        for orig_k, rel_k in key_map.items():
            eff_mult = resolve_tensor_mult(
                rel_k, mult, total_layers=total_layers, loop_bounds=loop_bounds, weight_map=wmap,
            )
            by_release_key.setdefault(rel_k, []).append((tensors[orig_k], eff_mult))
        metas.append({"path": str(adapter_path), "mult": mult if isinstance(mult, dict) else float(mult), "meta": meta})

    edited_shards = {weight_map[rel_k] for rel_k in by_release_key}
    all_shards = sorted(set(weight_map.values()))
    shard_tensor_counts = collections.Counter(weight_map.values())

    dst_release.mkdir(parents=True, exist_ok=True)
    if resume:
        for leftover in dst_release.glob("*.partial"):
            leftover.unlink()
    edited_stats: dict[str, dict] = {}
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

    def _merge_one_shard(shard: str) -> tuple[str, dict[str, dict], int, bool]:
        src_shard = src_release / shard
        dst_shard = dst_release / shard
        src_data_base, src_header = read_safetensors_header(src_shard)
        src_names = sorted(src_header, key=lambda n: src_header[n]["data_offsets"][0])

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
                    src_names != dst_names
                    or dst_shard.stat().st_size != dst_data_base + expected_data_bytes
                ):
                    shard_ok = False
                else:
                    for n in src_names:
                        ms, md = src_header[n], dst_header[n]
                        if (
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
                        for n in src_names:
                            if n in by_release_key:
                                t_src = f_src.get_tensor(n)
                                t_dst = f_dst.get_tensor(n)
                                dtype = t_src.dtype
                                if dtype not in FLOAT_DTYPES:
                                    raise SystemExit(
                                        f"distill: refusing to merge into non-float tensor {n} ({dtype})"
                                    )
                                expected, rel = _apply_lora_deltas_f64(t_src, by_release_key[n], n)
                                if not torch.equal(t_dst, expected):
                                    shard_ok = False
                                    break
                                shard_stats[n] = {
                                    "dtype": str(dtype).removeprefix("torch."),
                                    "shape": list(t_src.shape),
                                    "rel_delta": round(rel, 6),
                                    "sha256_orig": _tensor_sha256(t_src),
                                    "sha256_merged": _tensor_sha256(expected),
                                }
                            else:
                                shard_unchanged += 1
            except Exception:
                shard_ok = False
            if shard_ok:
                return shard, shard_stats, shard_unchanged, True

        entries = [
            (n, SAFE_TO_TORCH[src_header[n]["dtype"]], list(src_header[n]["shape"]))
            for n in src_names
        ]
        partial = dst_release / (shard + ".partial")
        shard_stats = {}
        shard_unchanged = 0
        writer = StreamingWriter(partial, entries, metadata={"format": "pt"})
        try:
            with safe_open(str(src_shard), framework="pt") as f, open(src_shard, "rb") as src_fp:
                if hasattr(os, "posix_fadvise"):
                    try:
                        os.posix_fadvise(src_fp.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
                    except OSError:
                        pass
                try:
                    for n, dtype, shape in entries:
                        if n in by_release_key:
                            if dtype not in FLOAT_DTYPES:
                                raise SystemExit(f"distill: refusing to merge into non-float tensor {n} ({dtype})")
                            t = f.get_tensor(n)
                            merged, rel = _apply_lora_deltas_f64(t, by_release_key[n], n)
                            shard_stats[n] = {
                                "dtype": str(dtype).removeprefix("torch."),
                                "shape": shape,
                                "rel_delta": round(rel, 6),
                                "sha256_orig": _tensor_sha256(t),
                                "sha256_merged": _tensor_sha256(merged),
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
        return shard, shard_stats, shard_unchanged, False

    edited_list = [s for s in all_shards if s in edited_shards]
    max_workers = max(1, min(int(workers), 4, len(edited_list))) if edited_list else 1
    if max_workers > 1:
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(max(1, prev_threads // max_workers))
        try:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                shard_results = list(pool.map(_merge_one_shard, edited_list))
        finally:
            torch.set_num_threads(prev_threads)
    else:
        shard_results = [_merge_one_shard(s) for s in edited_list]

    for shard, shard_stats, shard_unchanged, was_resumed in shard_results:
        edited_stats.update(shard_stats)
        unchanged_count += shard_unchanged
        if was_resumed and verbose:
            print(
                f"[distill/merge] {shard}: verified existing ({len(shard_stats)} edited tensors bit-exact)",
                flush=True,
            )

    for item in src_release.iterdir():
        if (item.name in all_shards or item.name.startswith(".")
                or item.name == "download.log" or item.name.endswith(".partial")):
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
        print(f"[distill/merge] {dst_release.name}: {len(edited_stats)} attention tensors merged in single fp64 "
              f"rounding ({spec_s}; {unchanged_count} untouched; mean_rel={summary['mean_rel_delta']:.5f}, "
              f"max_rel={summary['max_rel_delta']:.5f}) in {summary['elapsed_s']:.1f}s", flush=True)
    return summary


def merge_adapter_to_release(adapter_path: Path, src_release: Path, dst_release: Path,
                             mult: float | dict[str, float] = 1.0, write_manifest: bool = True,
                             verbose: bool = True, resume: bool = False,
                             workers: int = 2, symlink_untouched: bool = False) -> dict:
    """Single-adapter convenience wrapper around `merge_adapters_to_release`."""
    return merge_adapters_to_release([(adapter_path, mult)], src_release, dst_release,
                                     write_manifest=write_manifest, verbose=verbose, resume=resume,
                                     workers=workers, symlink_untouched=symlink_untouched)


@contextlib.contextmanager
def fast_merge_context(adapter_specs: list[tuple[Path, float | dict[str, float]]],
                       src_release: Path, *, tmp_dir: Path | None = None,
                       verbose: bool = True, workers: int = 2):
    """Merge only edited attention shards in `fp64` into a temporary directory while
    symlinking untouched shards from `src_release`, cleaning up on exit.

    Makes screening, Round-2 harvesting, and adapter qualification take ~20s even when
    `src_release` sits on a read-only FUSE mount or different filesystem.
    """
    owns_dir = tmp_dir is None
    dst = Path(tempfile.mkdtemp(prefix="spellbreaker-merge-")) if owns_dir else Path(tmp_dir)
    if not owns_dir and dst.exists():
        shutil.rmtree(dst)
    try:
        info = merge_adapters_to_release(
            adapter_specs, src_release, dst,
            write_manifest=False, verbose=verbose, workers=workers, symlink_untouched=True,
        )
        yield dst, info
    finally:
        shutil.rmtree(dst, ignore_errors=True)


def _svd_truncate_pair_2d(a_raw: torch.Tensor, b_raw: torch.Tensor, scale: float,
                          rank: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    out_f, in_f = int(b_raw.shape[0]), int(a_raw.shape[1])
    b_f64 = b_raw.double() * scale
    a_f64 = a_raw.double()
    if (
        b_f64.numel() == 0
        or a_f64.numel() == 0
        or float(b_f64.abs().max().item()) == 0.0
        or float(a_f64.abs().max().item()) == 0.0
    ):
        return torch.zeros((1, in_f), dtype=torch.float32), torch.zeros((out_f, 1), dtype=torch.float32), 1
    q_b, r_b = torch.linalg.qr(b_f64, mode="reduced")
    q_a, r_a = torch.linalg.qr(a_f64.T, mode="reduced")
    core = r_b @ r_a.T
    if float(core.abs().max().item()) < 1e-12:
        return torch.zeros((1, in_f), dtype=torch.float32), torch.zeros((out_f, 1), dtype=torch.float32), 1
    u_s, s, vh_s = torch.linalg.svd(core, full_matrices=False)
    if s.numel() == 0 or float(s[0].item()) < 1e-12:
        return torch.zeros((1, in_f), dtype=torch.float32), torch.zeros((out_f, 1), dtype=torch.float32), 1
    rk = min(rank, int(s.shape[0]))
    sq = s[:rk].clamp_min(0.0).sqrt()
    a_out = (sq.unsqueeze(1) * (vh_s[:rk, :] @ q_a.T)).float().contiguous()
    b_out = ((q_b @ u_s[:, :rk]) * sq.unsqueeze(0)).float().contiguous()
    return a_out, b_out, int(rk)


def svd_truncate_adapter(src: Path, dst: Path, rank: int) -> Path:
    """Denoise a saved LoRA adapter by exact thin-QR `fp64` top-`rank` SVD truncation.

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
        scale = float(st["scale"])
        if a_raw.ndim == 3 and b_raw.ndim == 3:
            n_exp, out_f, in_f = int(b_raw.shape[0]), int(b_raw.shape[1]), int(a_raw.shape[2])
            rk_eff = min(rank, int(a_raw.shape[1]), out_f, in_f)
            a_all = torch.zeros((n_exp, rk_eff, in_f), dtype=torch.float32)
            b_all = torch.zeros((n_exp, out_f, rk_eff), dtype=torch.float32)
            for e in range(n_exp):
                ae, be, rke = _svd_truncate_pair_2d(a_raw[e], b_raw[e], scale, rk_eff)
                a_all[e, :rke, :] = ae[:rke]
                b_all[e, :, :rke] = be[:, :rke]
            entry = {"A": a_all, "B": b_all, "scale": 1.0, "r": int(rk_eff), "alpha": float(rk_eff)}
            if st.get("transposed", False):
                entry["transposed"] = True
            out[k] = entry
        else:
            a_out, b_out, rk = _svd_truncate_pair_2d(a_raw, b_raw, scale, rank)
            out[k] = {"A": a_out, "B": b_out, "scale": 1.0, "r": int(rk), "alpha": float(rk)}
    out["__meta__"] = {**meta, "svd_rank": int(rank), "source_adapter": str(src)}
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    return dst
