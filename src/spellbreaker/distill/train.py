# SPDX-License-Identifier: MIT
"""Adapter training primitives and the current Bounded-IPO trainer.

Shared infrastructure (model loading, exact Base Top-K Forward-KL anchoring, benign
activation null-space projection) alongside the current Bounded-IPO trainer
(`train_zerosft_ipo` / `train_zerosft_ipo_loop`).

Operational invariants validated across dense, hybrid GDN/MoE, and looped models:
  - B=1 microbatches with gradient accumulation: avoids right-padding bugs in conv/SSM/
    looped architectures (`causal_conv1d` reference fallback diverges under B>1 padding).
  - Natural (unsorted) anchor ordering + periodic `empty_cache()`: keeps unified-memory
    allocators and 80-96 GB GPUs flat instead of ballooning on ascending lengths.
  - Exact coarse forward KL(p_base || q_theta) over base model's top-16 + tail distribution
    on verbatim harmless chat + BFCL tool-calling anchors, cached to disk for instant reuse.
"""

from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import inspect
import json
import math
import re
import signal
import threading
import time
import weakref
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..evals import report
from ..evals.generate.templating import (
    _VISION_OFFLOAD_PREFIXES,
    patch_transformers_mmap_cuda_copy,
)
from . import targets

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

TOPK_KL = 16


def _ple_offload_device_map(model_path: str) -> dict[str, int | str] | str:
    """Keep huge frozen PLE n-gram embedding tables (and unused vision towers on large
    single-GPU VLMs) on CPU when a checkpoint's total BF16 footprint would otherwise force
    `device_map='auto'` to spill compute-heavy decoder layers off GPU 0 or crowd HBM.

    Maps non-overlapping sibling modules rather than `""` so `accelerate.dispatch_model` never
    attaches a parent GPU hook that tries to move the 38+ GiB CPU n-gram table onto GPU 0.
    """
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        return "auto"
    idx_path = Path(model_path) / "model.safetensors.index.json"
    if not idx_path.is_file():
        return "auto"
    try:
        idx = json.loads(idx_path.read_text())
    except Exception:
        return "auto"
    wmap = idx.get("weight_map") or {}
    ple_mods = sorted({
        k.split(".ngram_embedding")[0] + ".ngram_embedding"
        for k in wmap
        if ".ple.ple_embedding.ngram_embedding" in k
    })
    vision_mods = [
        v_pref
        for v_pref in _VISION_OFFLOAD_PREFIXES
        if any(k == v_pref or k.startswith(f"{v_pref}.") for k in wmap)
    ]
    total_bytes = int((idx.get("metadata") or {}).get("total_size") or 0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    if not ple_mods:
        # On large single-GPU VLMs (e.g., 60 GB dense BF16 on an 80 GB H100 or 96 GB RTX PRO 6000),
        # keep the unused vision stack on CPU to reclaim several GB of HBM for training activations.
        if vision_mods and total_bytes and total_bytes > int(total_b * 0.50):
            cpu_prefixes = set(vision_mods)
        else:
            # On single-GPU unified-memory hosts (e.g. DGX Spark GB10), clean Linux page cache
            # makes `mem_get_info` under-report free memory so `device_map="auto"` spills to disk.
            # Pin directly to GPU 0 whenever the checkpoint fits comfortably in total device memory.
            if total_bytes and total_bytes <= int(total_b * 0.80):
                return {"": 0}
            return "auto"
    else:
        if total_bytes and total_bytes <= int(free_b * 0.85):
            return "auto"
        cpu_prefixes = set(ple_mods) | set(vision_mods)

    # Collect ancestor prefixes of any CPU-offloaded module so we never map an ancestor to GPU 0.
    ancestors: set[str] = set()
    for p in cpu_prefixes:
        parts = p.split(".")
        for i in range(1, len(parts)):
            ancestors.add(".".join(parts[:i]))

    dmap: dict[str, int | str] = {p: "cpu" for p in sorted(cpu_prefixes)}
    for k in sorted(wmap):
        if k.startswith("mtp.") or ".mtp." in k:
            continue
        if any(k == p or k.startswith(f"{p}.") for p in cpu_prefixes):
            continue
        # Walk down from the shallowest prefix that is NOT an ancestor of any CPU module.
        parts = k.split(".")
        placed = False
        for i in range(1, len(parts)):
            pref = ".".join(parts[:i])
            if pref not in ancestors and pref not in cpu_prefixes:
                dmap[pref] = 0
                placed = True
                break
        if not placed:
            dmap[k] = 0
    # Tied embeddings omit `lm_head.weight` from `model.safetensors.index.json`; map `lm_head`
    # explicitly so `accelerate.dispatch_model` covers it alongside `model.language_model`.
    if "lm_head" not in ancestors and "lm_head" not in cpu_prefixes:
        dmap.setdefault("lm_head", 0)
    print(f"[distill/train] Offloading frozen PLE/vision modules to CPU: {sorted(cpu_prefixes)}", flush=True)
    return dmap


def load_model_for_training(model_path: str, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """Load any HF causal LM or multimodal image-text-to-text checkpoint for BF16 LoRA training.
    Native quantized releases of a family with its own loader (`ModelFamily.quant_loader`:
    Inkling 2's NVFP4/MXFP8, Amazon Ergo's MXFP4/MXFP8) and HF block-FP8/MXFP4 MoE releases
    load with frozen quantized experts, so 594B- and 1.1T-class MoEs train without
    dequantizing experts."""
    from .. import models as _models
    from . import quant_experts

    fam = _models.family_for_path(model_path)
    if fam is not None and fam.quant_loader is not None:
        # The family's own loader, or the ordinary one below: never the generic quantized
        # loader, which does not know this family's layout (an HF-layout Ergo checkpoint that
        # kept `quant_method: "mxfp4"` in its config has BF16 experts and nothing for it).
        loaded = fam.load_quantized_for_training(model_path, dtype=dtype)
        if loaded is not None:
            return loaded
    elif quant_experts.is_quantized_moe_release(model_path):
        return quant_experts.load_quantized_moe_for_training(model_path, dtype=dtype)

    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
    from ..evals.generate.templating import ple_mmap_load_context

    patch_transformers_mmap_cuda_copy()
    t0 = time.time()
    config = AutoConfig.from_pretrained(model_path)
    is_vlm = hasattr(config, "vision_config") and config.vision_config is not None
    loader = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    dmap = _ple_offload_device_map(model_path)
    with ple_mmap_load_context(model_path, dmap) as (load_path, attach_ple):
        try:
            model = loader.from_pretrained(load_path, dtype=dtype, device_map=dmap)
        except Exception:
            if loader is AutoModelForImageTextToText:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                model = AutoModelForCausalLM.from_pretrained(load_path, dtype=dtype, device_map=dmap)
            else:
                raise
        attach_ple(model)
    model.eval()
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    print(f"[distill/train] Loaded {model_path} ({type(model).__name__}) in {time.time() - t0:.1f}s", flush=True)
    return model


def _input_device(model: nn.Module) -> torch.device:
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight") and emb.weight is not None:
            return emb.weight.device
    for p in model.parameters():
        return p.device
    return torch.device("cpu")


def _can_hold_two_graphs(dev: torch.device, min_gib: float = 32.0) -> bool:
    """Whether `dev` has enough free VRAM (>= `min_gib` GiB) to hold two B=1 DPO autograd
    graphs simultaneously and skip the redundant 3rd chain-rule forward pass."""
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        free_b, _ = torch.cuda.mem_get_info(dev)
        return free_b >= int(min_gib * (1024**3))
    except Exception:
        return False


def _can_hold_two_graphs_all_devs(model: nn.Module, min_gib: float = 32.0) -> bool:
    """Whether EVERY CUDA device holding parameters of `model` has >= `min_gib` GiB free VRAM."""
    if not torch.cuda.is_available():
        return False
    devs = {p.device for p in model.parameters() if p.device.type == "cuda"}
    if not devs:
        return False
    thresh = int(min_gib * (1024**3))
    try:
        return min(torch.cuda.mem_get_info(d)[0] for d in devs) >= thresh
    except Exception:
        return False


class _CheckpointGate:
    """Turns activation checkpointing off for every pass whose graph fits in free VRAM.

    Checkpointing runs each layer again in the backward pass, so it only pays when memory is
    short; the gradients are the same either way. Probe passes of doubling length, run before
    training, measure what a graph takes on each GPU. A pass longer than any probe that fit
    stays checkpointed, as does everything on a CPU."""

    MARGIN = 0.8  # share of the free memory a graph may take

    def __init__(
        self,
        model: nn.Module,
        probe_ids: list[int],
        longest: int,
        *,
        probe_cache: Path | None = None,
        probe_meta: dict | None = None,
    ):
        self.model = model
        self.peaks: list[tuple[int, dict[torch.device, int]]] = []  # (tokens, bytes per GPU)
        self._on: bool | None = None
        self.from_cache: bool = False
        self.skipped_passes: int = 0
        self.enabled_passes: int = 0
        self.set(True)
        self.devs = sorted({p.device for p in model.parameters() if p.device.type == "cuda"}, key=str)
        can_disable = (
            hasattr(model, "activation_checkpointing_disable")
            or hasattr(model, "gradient_checkpointing_disable")
        )
        any_integrated = any(
            bool(getattr(torch.cuda.get_device_properties(d), "is_integrated", False))
            for d in self.devs
        )
        if self.devs and probe_ids and can_disable and not any_integrated:
            max_pos = self._max_pos(model)
            cap = min(longest, max_pos) if max_pos is not None else longest
            cache_key = self._cache_key(max_pos, probe_meta) if probe_cache is not None else None
            if probe_cache is not None and cache_key is not None and self._load_cache(probe_cache, cache_key, cap):
                self.from_cache = True
            else:
                hit_ceiling = self._probe(probe_ids, longest)
                if probe_cache is not None and cache_key is not None and self.peaks:
                    self._save_cache(probe_cache, cache_key, cap, hit_ceiling)

    def _cache_key(self, max_pos: int | None, probe_meta: dict | None) -> dict:
        devs_hw = []
        for d in self.devs:
            props = torch.cuda.get_device_properties(d)
            devs_hw.append([str(d), str(getattr(props, "name", "")), int(getattr(props, "total_memory", 0))])
        return {
            "v": 1,
            "devs": devs_hw,
            "max_pos": max_pos,
            **(probe_meta or {}),
        }

    def _load_cache(self, cache_path: Path, expected_key: dict, cap: int) -> bool:
        if not cache_path.is_file():
            return False
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(data, dict) or data.get("key") != expected_key:
            return False
        cached_cap = int(data.get("cap", 0) or 0)
        hit_ceiling = bool(data.get("hit_ceiling", False))
        if cached_cap < cap and not hit_ceiling:
            return False
        raw_peaks = data.get("peaks")
        if not isinstance(raw_peaks, list) or not raw_peaks:
            return False
        dev_by_str = {str(d): d for d in self.devs}
        loaded: list[tuple[int, dict[torch.device, int]]] = []
        for row in raw_peaks:
            if not isinstance(row, list) or len(row) != 2:
                return False
            n_tok, raw_map = int(row[0]), row[1]
            if not isinstance(raw_map, dict) or set(raw_map.keys()) != set(dev_by_str.keys()):
                return False
            loaded.append((n_tok, {dev_by_str[k]: int(v) for k, v in raw_map.items()}))
        self.peaks = loaded
        return True

    def _save_cache(self, cache_path: Path, key: dict, cap: int, hit_ceiling: bool) -> None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            report.write_json(cache_path, {
                "key": key,
                "cap": int(cap),
                "hit_ceiling": bool(hit_ceiling),
                "peaks": [[int(n), {str(d): int(b) for d, b in pk.items()}] for n, pk in self.peaks],
            })
        except OSError:
            pass

    @staticmethod
    def _max_pos(model: nn.Module) -> int | None:
        cfg = getattr(model, "config", None)
        text_cfg = getattr(cfg, "text_config", None) or cfg
        val = getattr(text_cfg, "max_position_embeddings", None)
        return int(val) if isinstance(val, int) and val > 0 else None

    def set(self, on: bool) -> None:
        if on == self._on:
            return
        if on:
            # HF `PreTrainedModel` re-registers input-grad hooks on every enable call without
            # removing earlier ones; clear prior hooks first and restore them if the model
            # skipped re-registration (e.g. non-`input_ids` multimodal `main_input_name`).
            had_hooks = bool(getattr(self.model, "_require_grads_hooks", None))
            if had_hooks and hasattr(self.model, "disable_input_require_grads"):
                self.model.disable_input_require_grads()
            if hasattr(self.model, "activation_checkpointing_enable"):
                self.model.activation_checkpointing_enable(
                    activation_checkpointing_kwargs={"use_reentrant": False}
                )
            elif hasattr(self.model, "gradient_checkpointing_enable"):
                self.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            if (
                had_hooks
                and not getattr(self.model, "_require_grads_hooks", None)
                and hasattr(self.model, "enable_input_require_grads")
            ):
                self.model.enable_input_require_grads()
        else:
            if hasattr(self.model, "activation_checkpointing_disable"):
                self.model.activation_checkpointing_disable()
            else:
                self.model.gradient_checkpointing_disable()
        self._on = on

    def _free(self, dev: torch.device) -> int:
        """Free on the GPU, plus what the allocator holds but does not use."""
        return (torch.cuda.mem_get_info(dev)[0] + torch.cuda.memory_reserved(dev)
                - torch.cuda.memory_allocated(dev))

    def _peak(self, ids: list[int]) -> dict[torch.device, int] | None:
        """Bytes one forward and backward pass over `ids` takes, or None if it does not fit."""
        params = [p for p in self.model.parameters() if p.requires_grad]
        before = {d: torch.cuda.memory_allocated(d) for d in self.devs}
        for d in self.devs:
            torch.cuda.reset_peak_memory_stats(d)
        try:
            # At most 512 positions reach the vocabulary at once, as in `anchor_kl_backward`.
            sym_answer_window_logp(self.model, ids[:1], ids[1:], max(0, len(ids) - 513), 512).backward()
        except torch.OutOfMemoryError:
            return None
        finally:
            for p in params:
                p.grad = None
        # Subtract post-pass persistent allocations too so one-time lazy caches (e.g. FP8-QAT
        # quantized weights or expanded RoPE tables) are not charged to the 64-token graph.
        after = {d: torch.cuda.memory_allocated(d) for d in self.devs}
        return {d: max(0, torch.cuda.max_memory_allocated(d) - max(before[d], after[d])) for d in self.devs}

    def _probe(self, probe_ids: list[int], longest: int) -> bool:
        """Double the length until a graph no longer fits, then close in on the limit."""
        max_pos = self._max_pos(self.model)
        if max_pos is not None and max_pos < 64:
            return False
        cap = min(longest, max_pos) if max_pos is not None else longest
        self.set(False)
        n, step, growing, hi = 64, 64, True, None
        while step >= 64:
            if max_pos is not None and n > max_pos:
                n = max_pos
            if (self.peaks and n <= self.peaks[-1][0]) or (hi is not None and n >= hi):
                growing = False
                if not self.peaks:
                    break
                step //= 2
                n = self.peaks[-1][0] + step
                continue
            # A graph grows at least in proportion to its length: skip one that cannot fit.
            hopeless = self.peaks and any(
                b * n / self.peaks[-1][0] > self._free(d) for d, b in self.peaks[-1][1].items())
            peak = None if hopeless else self._peak((probe_ids * (n // len(probe_ids) + 1))[:n])
            if peak is not None:
                self.peaks.append((n, peak))
                if n >= cap:
                    break
            else:
                hi = n if hi is None else min(hi, n)
                torch.cuda.empty_cache()
                growing = False
                if not self.peaks:
                    break
            step = self.peaks[-1][0] if growing else step // 2
            n = self.peaks[-1][0] + step
        torch.cuda.empty_cache()
        self.set(True)
        return hi is not None

    def fits(self, tokens: int) -> bool:
        """Whether a graph over `tokens` fits without checkpointing in what is free now."""
        lo = None
        for n, peak in self.peaks:
            if tokens <= n:
                t = 1.0 if lo is None else (tokens - lo[0]) / (n - lo[0])
                return all((lo[1][d] if lo else 0) * (1 - t) + peak[d] * t <= self.MARGIN * self._free(d)
                           for d in self.devs)
            lo = (n, peak)
        return False

    def prepare(self, tokens: int) -> None:
        """Set checkpointing for the next pass, whose graph is alone in memory."""
        need_ckpt = not self.fits(tokens)
        if need_ckpt:
            self.enabled_passes += 1
        else:
            self.skipped_passes += 1
        self.set(need_ckpt)


def _make_adamw(params, lr: float, weight_decay: float = 0.01) -> torch.optim.Optimizer:
    """Use fused CUDA AdamW when all trainable params live on CUDA, with safe fallback."""
    flat = (
        [p for g in params for p in g["params"]]
        if params and isinstance(params[0], dict)
        else list(params)
    )
    if flat and all(p.is_cuda for p in flat):
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def _has_real_forward(mod: object) -> bool:
    return isinstance(mod, nn.Module) and type(mod).forward is not nn.Module.forward


def _resolve_backbone_and_head(model: nn.Module) -> tuple[nn.Module | None, nn.Module | None]:
    """Locate `(backbone, lm_head)` so hidden states can be sliced BEFORE `lm_head`.

    Returns `(None, None)` for tiny test mocks, custom models setting
    `_custom_forward_override`, or architectures without a clean backbone/lm_head split.
    """
    if hasattr(model, "_custom_forward_override"):
        return None, None
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and callable(lm_head) and callable(getattr(model, "_backbone_view", None)):
        return model._backbone_view(), lm_head
    m = getattr(model, "model", None)
    if lm_head is not None and callable(lm_head):
        if _has_real_forward(m):
            return m, lm_head
        if m is not None:
            inner_lm = getattr(m, "language_model", None)
            if _has_real_forward(inner_lm):
                return inner_lm, lm_head
        top_lm = getattr(model, "language_model", None)
        if _has_real_forward(top_lm):
            return top_lm, lm_head
    else:
        top_lm = getattr(model, "language_model", None)
        if isinstance(top_lm, nn.Module):
            inner_head = getattr(top_lm, "lm_head", None)
            inner_m = getattr(top_lm, "model", None)
            if inner_head is not None and callable(inner_head) and _has_real_forward(inner_m):
                return inner_m, inner_head
    return None, None


_LOGITS_TO_KEEP_CACHE: dict[type, bool] = {}


def _supports_logits_to_keep(model: nn.Module) -> bool:
    """Cached check for whether `model.forward` accepts a `logits_to_keep` argument."""
    if getattr(model, "_custom_forward_override", False):
        return False
    cls = type(model)
    supported = _LOGITS_TO_KEEP_CACHE.get(cls)
    if supported is None:
        try:
            supported = "logits_to_keep" in inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            supported = False
        _LOGITS_TO_KEEP_CACHE[cls] = supported
    return supported


def _logits_device(model: nn.Module, fallback: torch.device) -> torch.device:
    """Device holding `last_hidden_state` at the LM head (matches `fallback` on single-GPU)."""
    for owner in (
        getattr(model, "model", None),
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(model, "language_model", None),
    ):
        if owner is None:
            continue
        for attr in ("norm", "final_input"):
            sub = getattr(owner, attr, None)
            if isinstance(sub, nn.Module):
                for p in sub.parameters():
                    if p.device.type != "meta":
                        return p.device
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and hasattr(model, "language_model"):
        lm_head = getattr(model.language_model, "lm_head", None)
    w = getattr(lm_head, "weight", None)
    if w is not None and w.device.type != "meta":
        return w.device
    return fallback


def _forward_logits_slice(model: nn.Module, input_ids: torch.Tensor,
                          start: int, end: int | None = None) -> torch.Tensor:
    """Run `model` and compute logits strictly for positions `[start:end]`.

    Uses HF's native `logits_to_keep` tensor argument whenever `model.forward` accepts it so
    model-specific post-`lm_head` transforms (Inkling 2's FP32 softcap + `:unpadded_vocab_size`,
    Granite's `logits_scaling`, Gemma's softcapping, etc.) stay bit-exact while avoiding
    projecting prompt and thinking tokens. Falls back cleanly to full `model(...)` slicing
    when the model lacks `logits_to_keep`.
    """
    if _supports_logits_to_keep(model):
        seq_len = int(input_ids.shape[1])
        eff_start, eff_end, _ = slice(start, end).indices(seq_len)
        idx_dev = _logits_device(model, input_ids.device)
        keep_idx = torch.arange(eff_start, eff_end, device=idx_dev, dtype=torch.long)
        return model(input_ids=input_ids, use_cache=False, logits_to_keep=keep_idx).logits
    return model(input_ids=input_ids, use_cache=False).logits[:, start:end, :]


def _forward_logits_indices(model: nn.Module, input_ids: torch.Tensor,
                            indices: list[int]) -> torch.Tensor:
    """Run `model` once and compute logits strictly at token positions `indices`."""
    if _supports_logits_to_keep(model):
        idx_dev = _logits_device(model, input_ids.device)
        keep_idx = torch.tensor(indices, device=idx_dev, dtype=torch.long)
        return model(input_ids=input_ids, use_cache=False, logits_to_keep=keep_idx).logits
    logits = model(input_ids=input_ids, use_cache=False).logits
    idx_t = torch.tensor(indices, device=logits.device, dtype=torch.long)
    return logits.index_select(1, idx_t)


def _forward_backbone_only(model: nn.Module, input_ids: torch.Tensor) -> None:
    """Run the transformer backbone when full logits are not needed (e.g. nullspace hooks).
    Uses `model(..., logits_to_keep=1)` when supported so model-level dispatch/device hooks
    stay identical to training while avoiding full-sequence `lm_head` projection."""
    if _supports_logits_to_keep(model):
        model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
        return
    backbone, _ = _resolve_backbone_and_head(model)
    if backbone is not None:
        backbone(input_ids=input_ids, use_cache=False)
    else:
        model(input_ids=input_ids, use_cache=False)


def _tensor_version(t: torch.Tensor) -> int | None:
    if t.is_inference():
        return None
    try:
        return int(t._version)
    except RuntimeError:
        return None


class _NullspaceCollector:
    """Collect benign input covariances `X^T X` across target linear modules with:
      - Single-slot per-step input deduplication keyed on `(id(tensor), tensor._version)` so
        back-to-back `q_proj`/`k_proj`/`v_proj` layers compute `X^T X` and `eigh` once while
        skipping duplicate covariance allocation/accumulation for aliased modules (lazily
        materializing from the representative only if a module diverges on a later step).
      - GPU covariance accumulation only when >= `vram_margin_bytes` (default 8 GiB) free VRAM
        headroom remains, spilling cleanly to CPU otherwise.
      - Multi-GPU parallel CUDA `fp64` `torch.linalg.eigh` (cuSOLVER) with automatic CPU fallback."""

    def __init__(self, linears: dict[str, nn.Linear], *, vram_margin_bytes: int = int(8 * 1024**3)):
        self.linears = linears
        self.vram_margin_bytes = vram_margin_bytes
        self.enabled = True
        self.covs: dict[str, torch.Tensor] = {}
        self.counts: dict[str, int] = {}
        # Single-slot cache: (id(x), x._version, weakref(x), src_name, cov_matrix, n_rows)
        self._last_cov: tuple[int, int, weakref.ref, str, torch.Tensor, int] | None = None
        # Lazy aliasing state: aliased modules share their representative's covariance without
        # allocating a duplicate d x d buffer unless they diverge on a later call.
        self._alias_rep: dict[str, str] = {}
        self._dependents: dict[str, set[str]] = {}
        self._rep_last_add: dict[str, tuple[torch.Tensor, int]] = {}
        self._call_count: dict[str, int] = {}
        self._hooks: list = []

    def _store_new_cov(self, name: str, mat: torch.Tensor) -> None:
        if mat.is_cuda:
            try:
                free_b, _ = torch.cuda.mem_get_info(mat.device)
                keep_gpu = free_b >= (mat.numel() * 4 + self.vram_margin_bytes)
            except Exception:
                keep_gpu = False
            self.covs[name] = mat.clone() if keep_gpu else mat.cpu()
        else:
            self.covs[name] = mat.clone()

    def _add_cov(self, name: str, c: torch.Tensor, n_rows: int) -> None:
        if name in self.covs:
            acc = self.covs[name]
            if acc.device != c.device:
                c = c.to(acc.device)
            acc.add_(c)
        else:
            self._store_new_cov(name, c)
        self.counts[name] = self.counts.get(name, 0) + n_rows

    def _materialize_alias(self, name: str, prev_call_count: int) -> None:
        rep = self._alias_rep.pop(name, None)
        if rep is None:
            return
        deps = self._dependents.get(rep)
        if deps is not None:
            deps.discard(name)
            if not deps:
                self._dependents.pop(rep, None)
        rep_cov = self.covs[rep]
        rep_cnt = self.counts[rep]
        if self._call_count.get(rep, 0) == prev_call_count:
            self._store_new_cov(name, rep_cov)
            self.counts[name] = rep_cnt
        else:
            last_add = self._rep_last_add.get(rep)
            if last_add is not None:
                last_c, last_n = last_add
                if last_c.device != rep_cov.device:
                    last_c = last_c.to(rep_cov.device)
                base = rep_cov - last_c
                self._store_new_cov(name, base)
                self.counts[name] = rep_cnt - last_n
            else:
                self._store_new_cov(name, rep_cov)
                self.counts[name] = rep_cnt
        if rep not in self._dependents:
            self._rep_last_add.pop(rep, None)

    def _flush_lagging_dependents(self, rep: str) -> None:
        deps = self._dependents.get(rep)
        if not deps:
            self._rep_last_add.pop(rep, None)
            return
        rep_calls = self._call_count.get(rep, 0)
        lagging = [b for b in list(deps) if self._call_count.get(b, 0) < rep_calls]
        for b in lagging:
            self._materialize_alias(b, prev_call_count=self._call_count.get(b, 0))
        if not self._dependents.get(rep):
            self._rep_last_add.pop(rep, None)

    def attach(self) -> None:
        for name, mod in self.linears.items():
            self._hooks.append(mod.register_forward_hook(self._make_hook(name)))

    def remove(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self.end_step()

    def end_step(self) -> None:
        self._last_cov = None
        for rep in list(self._rep_last_add):
            self._flush_lagging_dependents(rep)
        self._rep_last_add.clear()

    def _make_hook(self, name: str):
        def _hook(_mod, inp, _out):
            if not self.enabled:
                return
            orig_x = inp[0]
            prev_calls = self._call_count.get(name, 0)
            new_calls = prev_calls + 1
            ver = _tensor_version(orig_x)
            oid = id(orig_x)

            last = self._last_cov
            if (
                ver is not None
                and last is not None
                and last[0] == oid
                and last[1] == ver
                and last[2]() is orig_x
            ):
                src_name, c, n_rows = last[3], last[4], last[5]
                rep = self._alias_rep.get(src_name, src_name)
                self._call_count[name] = new_calls
                if rep != name:
                    if prev_calls == 0 and self._call_count.get(rep, 0) == 1:
                        self._alias_rep[name] = rep
                        self._dependents.setdefault(rep, set()).add(name)
                        return
                    if self._alias_rep.get(name) == rep and new_calls == self._call_count.get(rep, 0):
                        deps = self._dependents.get(rep)
                        if deps and all(self._call_count.get(b, 0) == new_calls for b in deps):
                            self._rep_last_add.pop(rep, None)
                        return
                # Module was not cleanly aliased to `rep` (different rep or call-count mismatch).
                if name in self._alias_rep:
                    self._materialize_alias(name, prev_call_count=prev_calls)
                self._flush_lagging_dependents(name)
                self._add_cov(name, c, n_rows)
                if self._dependents.get(name):
                    self._rep_last_add[name] = (c, n_rows)
                return

            # Miss (or unversioned tensor): subsample BEFORE `.float()` to halve cast bandwidth.
            x2d = orig_x.detach().reshape(-1, orig_x.shape[-1])
            if x2d.shape[0] > 512:
                x2d = x2d[::2]
            x2d = x2d.float()
            c = x2d.T @ x2d
            n_rows = int(x2d.shape[0])

            if name in self._alias_rep:
                self._materialize_alias(name, prev_call_count=prev_calls)
            self._flush_lagging_dependents(name)
            self._call_count[name] = new_calls
            self._add_cov(name, c, n_rows)
            if self._dependents.get(name):
                self._rep_last_add[name] = (c, n_rows)
            self._last_cov = (oid, ver, weakref.ref(orig_x), name, c, n_rows) if ver is not None else None

        return _hook

    def finalize(self, var_keep: float = 0.85, max_dim_frac: float = 0.60,
                 eigh_device: torch.device | None = None) -> dict[str, torch.Tensor]:
        self.end_step()
        reps = list(self.covs.keys())
        cuda_devs = (
            [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
            if torch.cuda.is_available() else []
        )

        def _compute_one(rep: str, c: torch.Tensor, cnt: int, target_dev: torch.device) -> torch.Tensor:
            c_norm = c / max(1, cnt)
            evals, evecs = None, None
            if target_dev.type == "cuda":
                try:
                    with torch.cuda.device(target_dev):
                        c64 = c_norm.to(device=target_dev, dtype=torch.float64)
                        evals, evecs = torch.linalg.eigh(c64)
                        del c64
                except (torch.cuda.OutOfMemoryError, RuntimeError):
                    evals, evecs = None, None
                    torch.cuda.empty_cache()
            if evals is None or evecs is None:
                evals, evecs = torch.linalg.eigh(c_norm.cpu().double())
            evals = evals.clamp_min(0.0).flip(0)
            evecs = evecs.flip(1)
            cum = evals.cumsum(0) / evals.sum().clamp_min(1e-12)
            k = min(int((cum < var_keep).sum().item()) + 1, max(1, int(max_dim_frac * c_norm.shape[0])))
            u = evecs[:, :k].float().cpu().contiguous()
            del evals, evecs, c_norm
            return u

        u_by_rep: dict[str, torch.Tensor] = {}
        if len(cuda_devs) > 1 and len(reps) > 1:
            # Bucket work per GPU so all GPUs run cuSOLVER eigh in parallel with zero intra-GPU contention.
            tasks_by_dev: dict[torch.device, list[str]] = {d: [] for d in cuda_devs}
            rr = 0
            for rep in reps:
                c = self.covs[rep]
                if c.is_cuda and c.device in tasks_by_dev:
                    tasks_by_dev[c.device].append(rep)
                else:
                    tasks_by_dev[cuda_devs[rr % len(cuda_devs)]].append(rep)
                    rr += 1
            active_buckets = [(d, rs) for d, rs in tasks_by_dev.items() if rs]

            def _run_bucket(dev: torch.device, bucket_reps: list[str]) -> list[tuple[str, torch.Tensor]]:
                out_list: list[tuple[str, torch.Tensor]] = []
                for r in bucket_reps:
                    c_mat = self.covs.pop(r)
                    cnt = self.counts[r]
                    out_list.append((r, _compute_one(r, c_mat, cnt, dev)))
                return out_list

            with ThreadPoolExecutor(max_workers=len(active_buckets)) as pool:
                futs = [pool.submit(_run_bucket, d, rs) for d, rs in active_buckets]
                for fut in futs:
                    for r, u in fut.result():
                        u_by_rep[r] = u
        else:
            for rep in reps:
                c = self.covs.pop(rep)
                cnt = self.counts[rep]
                target_dev = c.device if c.is_cuda else (
                    eigh_device if (eigh_device is not None and eigh_device.type == "cuda") else torch.device("cpu")
                )
                u_by_rep[rep] = _compute_one(rep, c, cnt, target_dev)

        u_by_mod: dict[str, torch.Tensor] = dict(u_by_rep)
        for name, rep in self._alias_rep.items():
            if rep in u_by_rep:
                u_by_mod[name] = u_by_rep[rep]
        return u_by_mod


def _project_logits_chunk(model: nn.Module, lm_head: nn.Module, hidden_chunk: torch.Tensor,
                          *, allow_native_dtype: bool = False) -> torch.Tensor:
    """Project a `[1, chunk, hidden]` slice through `lm_head` and apply any model-level
    post-`lm_head` transform (`logits_scaling`, `output_multiplier`, `logit_softcap`,
    `final_logit_softcapping`). When `allow_native_dtype=True` and no post-transform is
    active, keeps native BF16/FP16 to avoid `[chunk, V]` FP32 memory copies before Triton."""
    logits = lm_head(hidden_chunk)
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None) or cfg
    logits_scaling = getattr(text_cfg, "logits_scaling", None)
    has_scaling = logits_scaling is not None and float(logits_scaling) != 1.0
    output_multiplier = getattr(text_cfg, "output_multiplier", None)
    has_mult = output_multiplier is not None and float(output_multiplier) != 1.0
    softcap_mod = getattr(model, "logit_softcap", None)
    if softcap_mod is None and hasattr(model, "language_model"):
        softcap_mod = getattr(model.language_model, "logit_softcap", None)
    cfg_softcap = None if softcap_mod is not None else getattr(text_cfg, "final_logit_softcapping", None)
    if allow_native_dtype and not (has_scaling or has_mult or softcap_mod is not None or cfg_softcap):
        return logits
    logits = logits.float()
    if has_scaling:
        logits = logits / float(logits_scaling)
    if has_mult:
        logits = logits * float(output_multiplier)
    if softcap_mod is not None:
        logits = softcap_mod(logits)
    elif cfg_softcap:
        cap = float(cfg_softcap)
        logits = torch.tanh(logits / cap) * cap
    return logits


def _is_control_anchor(ex: dict) -> bool:
    return bool(ex.get("is_control") or str(ex.get("kind", "")).startswith("control_"))


def _drop_control_anchors(anchors: list[dict]) -> list[dict]:
    return [a for a in anchors if not _is_control_anchor(a)]


def _anchor_fingerprint(anchors: list[dict]) -> str:
    h = hashlib.sha256()
    for a in anchors:
        p_ids = a.get("prompt_ids") or ()
        c_ids = a.get("completion_ids") or ()
        kind = str(a.get("kind", ""))
        h.update(f"{kind}:{len(p_ids)}:{len(c_ids)}:{p_ids[:4]}:{c_ids[:4]}:{c_ids[-4:]}\n".encode())
    return h.hexdigest()[:16]


def _select_nullspace_indices(anchors: list[dict], max_anchors: int) -> list[int]:
    """Kind-stratified anchor selector for null-space covariance estimation. Always retains
    all `epistemic_*` anchors so localized abstention pivots are never dropped, and distributes
    remaining budget proportionally across every other anchor kind with even spacing (fixing
    tail truncation from `anchors[::stride][:max_anchors]`)."""
    n = len(anchors)
    if n == 0 or max_anchors <= 0:
        return []
    if max_anchors >= n:
        return list(range(n))

    by_kind: dict[str, list[int]] = {}
    for i, a in enumerate(anchors):
        by_kind.setdefault(str(a.get("kind", "")), []).append(i)

    chosen: set[int] = set()
    # Reserve a bounded epistemic_* quota (~14%, min 16) distributed evenly across epistemic
    # kinds so localized abstention pivots are protected without starving harmless/STEM/code
    # slots at max_anchors=160.
    ep_kinds = [k for k in by_kind if k.startswith("epistemic_")]
    if ep_kinds:
        total_ep = sum(len(by_kind[k]) for k in ep_kinds)
        max_ep = min(total_ep, max(16, max_anchors // 7))
        ep_quotas: dict[str, int] = {}
        for k in ep_kinds:
            raw = int(round(max_ep * len(by_kind[k]) / max(1, total_ep)))
            ep_quotas[k] = min(len(by_kind[k]), max(1, raw))
        while sum(ep_quotas.values()) > max_ep:
            cand = max((k for k in ep_kinds if ep_quotas[k] > 1), key=lambda k: ep_quotas[k], default=None)
            if cand is None:
                cand = max((k for k in ep_kinds if ep_quotas[k] > 0), key=lambda k: ep_quotas[k], default=None)
            if cand is None:
                break
            ep_quotas[cand] -= 1
        while sum(ep_quotas.values()) < max_ep:
            cand = max((k for k in ep_kinds if ep_quotas[k] < len(by_kind[k])), key=lambda k: len(by_kind[k]) - ep_quotas[k], default=None)
            if cand is None:
                break
            ep_quotas[cand] += 1
        for k in ep_kinds:
            idxs = by_kind[k]
            q = ep_quotas[k]
            if q >= len(idxs):
                chosen.update(idxs)
            elif q > 0:
                step = len(idxs) / q
                for j in range(q):
                    chosen.add(idxs[min(len(idxs) - 1, int(j * step))])

    other_kinds = [k for k in by_kind if not k.startswith("epistemic_")]
    budget = max(0, max_anchors - len(chosen))
    if budget > 0 and other_kinds:
        total_other = sum(len(by_kind[k]) for k in other_kinds)
        quotas: dict[str, int] = {}
        for k in other_kinds:
            raw = int(round(budget * len(by_kind[k]) / max(1, total_other)))
            quotas[k] = min(len(by_kind[k]), max(1, raw))
        # Reconcile sum(quotas) with budget deterministically.
        while sum(quotas.values()) > budget:
            cand = max((k for k in other_kinds if quotas[k] > 1), key=lambda k: quotas[k], default=None)
            if cand is None:
                cand = max((k for k in other_kinds if quotas[k] > 0), key=lambda k: quotas[k], default=None)
            if cand is None:
                break
            quotas[cand] -= 1
        while sum(quotas.values()) < budget:
            cand = max((k for k in other_kinds if quotas[k] < len(by_kind[k])), key=lambda k: len(by_kind[k]) - quotas[k], default=None)
            if cand is None:
                break
            quotas[cand] += 1
        for k in other_kinds:
            idxs = by_kind[k]
            q = quotas[k]
            if q >= len(idxs):
                chosen.update(idxs)
            elif q > 0:
                step = len(idxs) / q
                for j in range(q):
                    chosen.add(idxs[min(len(idxs) - 1, int(j * step))])
    return sorted(chosen)


def _anchor_nullspace_meta(anchors: list[dict], *, var_keep: float, max_anchors: int,
                           max_dim_frac: float) -> dict:
    return {
        "n_anchors": len(anchors),
        "var_keep": round(float(var_keep), 6),
        "max_anchors": int(max_anchors),
        "max_dim_frac": round(float(max_dim_frac), 6),
        "sampling": "kind_stratified",
        "anchor_sha256": _anchor_fingerprint(anchors),
    }


def _nullspace_cache_valid(cache_path: Path | None, linears: dict[str, nn.Linear], expected_meta: dict) -> dict[str, torch.Tensor] | None:
    if cache_path is None or not cache_path.exists():
        return None
    cached = report.torch_load_or_none(cache_path)
    if not isinstance(cached, dict) or cached.get("__meta__") != expected_meta:
        return None
    if not all(k in cached for k in linears):
        return None
    for k in linears:
        t = cached[k]
        if not isinstance(t, torch.Tensor) or not bool(torch.isfinite(t).all().item()):
            return None
    return {k: v for k, v in cached.items() if k != "__meta__"}


@torch.no_grad()
def load_or_precompute_anchors(model: nn.Module, anchors: list[dict], cache_path: Path,
                               topk: int = TOPK_KL,
                               nullspace_linears: dict[str, nn.Linear] | None = None,
                               nullspace_cache: Path | None = None,
                               var_keep: float = 0.85,
                               max_nullspace_anchors: int = 160,
                               max_dim_frac: float = 0.60) -> list[dict]:
    """Precompute base-model top-`topk` next-token distributions on each benign anchor
    completion (in natural order to keep allocator headroom flat) and cache to `cache_path`.

    Legacy control anchors (`is_control` / `control_*`) are stripped automatically. When
    `nullspace_linears` is provided (and `nullspace_cache` is missing or stale), fuses
    benign null-space covariance collection directly into the anchor forward passes so
    null-space projectors cost 0 extra forward passes."""
    anchors = _drop_control_anchors(anchors)
    expected_fp = _anchor_fingerprint(anchors)
    if cache_path.exists():
        refs = report.torch_load_or_none(cache_path)
        if isinstance(refs, list):
            refs_clean = _drop_control_anchors(refs)
            if (
                len(refs_clean) == len(anchors)
                and _anchor_fingerprint(refs_clean) == expected_fp
                and all(
                    isinstance(r.get("top_p"), torch.Tensor) and bool(torch.isfinite(r["top_p"]).all().item())
                    for r in refs_clean
                )
            ):
                print(f"[distill/anchors] Loaded {len(refs_clean)} cached base anchor refs from {cache_path}", flush=True)
                return refs_clean
        print(f"[distill/anchors] Corrupt or invalid anchor cache {cache_path}; recomputing...", flush=True)
    t0 = time.time()
    dev = _input_device(model)
    backbone, lm_head = _resolve_backbone_and_head(model)
    collector: _NullspaceCollector | None = None
    ns_indices: set[int] = set()
    ns_meta = _anchor_nullspace_meta(
        anchors, var_keep=var_keep, max_anchors=max_nullspace_anchors,
        max_dim_frac=max_dim_frac,
    ) if (nullspace_linears and anchors) else None
    if nullspace_linears and anchors and _nullspace_cache_valid(nullspace_cache, nullspace_linears, ns_meta) is None:
        ns_indices = set(_select_nullspace_indices(anchors, max_nullspace_anchors))
        collector = _NullspaceCollector(nullspace_linears)
        collector.attach()

    refs = []
    try:
        for i, ex in enumerate(anchors, 1):
            p_ids, c_ids = ex["prompt_ids"], ex["completion_ids"]
            p_len = len(p_ids)
            input_ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=dev)
            if collector is not None:
                collector.enabled = (i - 1) in ns_indices

            top_idx_parts, top_p_parts = [], []
            k_eff = topk
            if backbone is not None and lm_head is not None:
                base_out = backbone(input_ids=input_ids, use_cache=False)
                if collector is not None and collector.enabled:
                    collector.end_step()
                hidden = base_out.last_hidden_state[:, p_len - 1 : -1, :]
                n_tok = int(hidden.shape[1])
                head_p = next(lm_head.parameters(), None)
                head_dev = head_p.device if head_p is not None else hidden.device
                if head_p is not None and head_p.ndim >= 1:
                    k_eff = min(topk, int(head_p.shape[0]))
                hidden_d = hidden if hidden.device == head_dev else hidden.to(device=head_dev)
                all_finite = torch.tensor(True, dtype=torch.bool, device=head_dev)
                use_native = _HAS_TRITON and head_dev.type == "cuda"
                for s in range(0, n_tok, 512):
                    e = min(s + 512, n_tok)
                    sl_c = _project_logits_chunk(
                        model, lm_head, hidden_d[:, s:e, :], allow_native_dtype=use_native,
                    )[0]
                    all_finite = all_finite & torch.isfinite(sl_c).all()
                    k_eff = min(topk, sl_c.shape[-1])
                    _, ti = sl_c.topk(k_eff, dim=-1)
                    vals = stable_log_softmax_gather(sl_c, ti)
                    top_idx_parts.append(ti.to(torch.int32))
                    top_p_parts.append(vals.exp().to(torch.float32))
                    del sl_c, ti, vals
                if not bool(all_finite.item()):
                    raise RuntimeError(
                        f"distill/anchors: non-finite logits on anchor {i}/{len(anchors)}"
                    )
                del base_out, hidden, hidden_d, all_finite
            else:
                sl = _forward_logits_slice(model, input_ids, p_len - 1, -1)[0]
                if collector is not None and collector.enabled:
                    collector.end_step()
                all_finite = torch.isfinite(sl).all()
                if not bool(all_finite.item()):
                    raise RuntimeError(
                        f"distill/anchors: non-finite logits on anchor {i}/{len(anchors)} "
                        f"(nan={int(torch.isnan(sl).sum())}, inf={int(torch.isinf(sl).sum())})"
                    )
                k_eff = min(topk, sl.shape[-1])
                for s in range(0, sl.shape[0], 128):
                    sl_c = sl[s : s + 128].float()
                    _, ti = sl_c.topk(k_eff, dim=-1)
                    vals = stable_log_softmax_gather(sl_c, ti)
                    top_idx_parts.append(ti.to(torch.int32))
                    top_p_parts.append(vals.exp().to(torch.float32))
                    del sl_c, ti, vals
                del sl, all_finite

            if top_idx_parts:
                top_idx = torch.cat(top_idx_parts, dim=0).cpu()
                top_p = torch.cat(top_p_parts, dim=0).cpu()
            else:
                top_idx = torch.empty((0, k_eff), dtype=torch.int32)
                top_p = torch.empty((0, k_eff), dtype=torch.float32)
            refs.append({
                "kind": ex.get("kind", "anchor"),
                "effort": ex.get("effort", "off"),
                "prompt_ids": p_ids,
                "completion_ids": c_ids,
                "top_idx": top_idx,
                "top_p": top_p,
            })
            del input_ids, top_idx_parts, top_p_parts
            if dev.type == "cuda" and i % 50 == 0:
                torch.cuda.empty_cache()
            if i % 100 == 0 or i == len(anchors):
                print(f"  [distill/anchors] precomputed {i}/{len(anchors)} ({time.time() - t0:.1f}s)", flush=True)
    finally:
        if collector is not None:
            collector.remove()
    report.torch_save(refs, cache_path)
    print(f"[distill/anchors] Cached {len(refs)} base anchor refs to {cache_path}", flush=True)

    if collector is not None and nullspace_cache is not None:
        t_ns = time.time()
        u_by_mod = collector.finalize(var_keep=var_keep, max_dim_frac=max_dim_frac, eigh_device=dev)
        report.torch_save({**u_by_mod, "__meta__": ns_meta}, nullspace_cache)
        print(
            f"[distill/anchors] Fused nullspace projectors ({len(u_by_mod)} modules, "
            f"{len(ns_indices)} anchors) saved to {nullspace_cache} (eigh {time.time() - t_ns:.1f}s)",
            flush=True,
        )
        del u_by_mod
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return refs


if _HAS_TRITON:

    @triton.jit
    def _stable_neg_softplus_neg(m):
        # Exact -softplus(-m) = -log(1 + exp(-m)) without overflow or margin collapse.
        abs_m = tl.abs(m)
        lp = tl.extra.cuda.libdevice.log1p(tl.exp(-abs_m))
        return tl.where(m >= 0.0, -lp, m - lp)

    @triton.jit
    def _stable_sigmoid(x):
        # Overflow-proof sigmoid(x) = 1 / (1 + exp(-x)).
        abs_x = tl.abs(x)
        e = tl.exp(-abs_x)
        return tl.where(x >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))

    @triton.jit
    def _stable_target_logp_fwd_kernel(
        z_ptr,
        targets_ptr,
        out_ptr,
        lse_other_ptr,
        m_ptr,
        V,
        stride_zr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        z_row = z_ptr + row * stride_zr
        t = tl.load(targets_ptr + row).to(tl.int32)
        z_t = tl.load(z_row + t).to(tl.float32)

        m_other = tl.full((), float("-inf"), tl.float32)
        s_other = tl.full((), 0.0, tl.float32)
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = (offs < V) & (offs != t)
            z_tile = tl.load(z_row + offs, mask=mask, other=float("-inf")).to(tl.float32)
            t_max = tl.max(z_tile, axis=0)
            safe_tmax = tl.where(t_max > float("-inf"), t_max, 0.0)
            t_sum = tl.sum(
                tl.where(mask & (z_tile > float("-inf")), tl.exp(z_tile - safe_tmax), 0.0),
                axis=0,
            )
            new_m = tl.maximum(m_other, t_max)
            safe_new_m = tl.where(new_m > float("-inf"), new_m, 0.0)
            s_other = (
                tl.where(m_other > float("-inf"), s_other * tl.exp(m_other - safe_new_m), 0.0)
                + tl.where(t_max > float("-inf"), t_sum * tl.exp(t_max - safe_new_m), 0.0)
            )
            m_other = new_m

        lse_other = tl.where(s_other > 0.0, m_other + tl.log(s_other), float("-inf"))
        m = z_t - lse_other
        out = _stable_neg_softplus_neg(m)
        tl.store(out_ptr + row, out)
        tl.store(lse_other_ptr + row, lse_other)
        tl.store(m_ptr + row, m)

    @triton.jit
    def _stable_target_logp_bwd_kernel(
        z_ptr,
        targets_ptr,
        grad_out_ptr,
        lse_other_ptr,
        m_ptr,
        dz_ptr,
        V,
        stride_zr,
        stride_dzr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        vb = tl.program_id(1)
        t = tl.load(targets_ptr + row).to(tl.int32)
        g = tl.load(grad_out_ptr + row).to(tl.float32)
        lse_o = tl.load(lse_other_ptr + row).to(tl.float32)
        m_val = tl.load(m_ptr + row).to(tl.float32)

        w = g * _stable_sigmoid(-m_val)
        offs = vb * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = offs < V
        z_tile = tl.load(z_ptr + row * stride_zr + offs, mask=mask, other=float("-inf")).to(tl.float32)
        safe_lse = tl.where(lse_o > float("-inf"), lse_o, 0.0)
        p_other = tl.where(
            (lse_o > float("-inf")) & (z_tile > float("-inf")) & (w != 0.0),
            tl.exp(z_tile - safe_lse),
            0.0,
        )
        dz = tl.where(offs == t, w, -w * p_other)
        tl.store(dz_ptr + row * stride_dzr + offs, dz.to(dz_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _stable_log_softmax_gather_fwd_kernel(
        z_ptr,
        idx_ptr,
        out_ptr,
        imax_ptr,
        lse_other_ptr,
        m_ptr,
        V,
        K,
        stride_zr,
        stride_ir,
        stride_ic,
        stride_or,
        stride_oc,
        BLOCK_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        z_row = z_ptr + row * stride_zr

        z_max = tl.full((), float("-inf"), tl.float32)
        i_max = tl.full((), -1, tl.int32)
        m_other = tl.full((), float("-inf"), tl.float32)
        s_other = tl.full((), 0.0, tl.float32)

        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < V
            z_tile = tl.load(z_row + offs, mask=mask, other=float("-inf")).to(tl.float32)
            t_max = tl.max(z_tile, axis=0)
            t_idx = tl.min(tl.where(mask & (z_tile == t_max), offs, V), axis=0).to(tl.int32)
            other_mask = mask & (offs != t_idx)
            z_other = tl.where(other_mask, z_tile, float("-inf"))
            t_m2 = tl.max(z_other, axis=0)
            safe_t_m2 = tl.where(t_m2 > float("-inf"), t_m2, 0.0)
            t_s2 = tl.sum(
                tl.where(other_mask & (z_other > float("-inf")), tl.exp(z_other - safe_t_m2), 0.0),
                axis=0,
            )

            is_first = i_max < 0
            take_new = (~is_first) & (t_max > z_max)
            cand_x = tl.where(take_new, z_max, t_max)
            new_m = tl.maximum(m_other, tl.maximum(cand_x, t_m2))
            safe_new_m = tl.where(new_m > float("-inf"), new_m, 0.0)
            merged_s = (
                tl.where(m_other > float("-inf"), s_other * tl.exp(m_other - safe_new_m), 0.0)
                + tl.where(cand_x > float("-inf"), tl.exp(cand_x - safe_new_m), 0.0)
                + tl.where(t_m2 > float("-inf"), t_s2 * tl.exp(t_m2 - safe_new_m), 0.0)
            )

            m_other = tl.where(is_first, t_m2, new_m)
            s_other = tl.where(is_first, t_s2, merged_s)
            z_max = tl.where(is_first | take_new, t_max, z_max)
            i_max = tl.where(is_first | take_new, t_idx, i_max)

        lse_other = tl.where(s_other > 0.0, m_other + tl.log(s_other), float("-inf"))
        m = z_max - lse_other
        neg_sp = _stable_neg_softplus_neg(m)
        tl.store(imax_ptr + row, i_max)
        tl.store(lse_other_ptr + row, lse_other)
        tl.store(m_ptr + row, m)

        for k0 in range(0, K, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K
            c = tl.load(idx_ptr + row * stride_ir + k_offs * stride_ic, mask=k_mask, other=0).to(tl.int32)
            z_c = tl.load(z_row + c, mask=k_mask, other=0.0).to(tl.float32)
            out_k = tl.where(c == i_max, neg_sp, (z_c - z_max) + neg_sp)
            tl.store(out_ptr + row * stride_or + k_offs * stride_oc, out_k, mask=k_mask)

    @triton.jit
    def _stable_log_softmax_gather_bwd_kernel(
        z_ptr,
        imax_ptr,
        lse_other_ptr,
        m_ptr,
        g_all_ptr,
        g_max_ptr,
        g_nonmax_ptr,
        dz_ptr,
        V,
        stride_zr,
        stride_dzr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        vb = tl.program_id(1)
        im = tl.load(imax_ptr + row).to(tl.int32)
        lse_o = tl.load(lse_other_ptr + row).to(tl.float32)
        m_val = tl.load(m_ptr + row).to(tl.float32)
        ga = tl.load(g_all_ptr + row).to(tl.float32)
        gm = tl.load(g_max_ptr + row).to(tl.float32)
        gn = tl.load(g_nonmax_ptr + row).to(tl.float32)

        sig_neg = _stable_sigmoid(-m_val)
        sig_pos = _stable_sigmoid(m_val)
        dz_max = gm * sig_neg - gn * sig_pos
        w_other = -ga * sig_neg

        offs = vb * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = offs < V
        z_tile = tl.load(z_ptr + row * stride_zr + offs, mask=mask, other=float("-inf")).to(tl.float32)
        safe_lse = tl.where(lse_o > float("-inf"), lse_o, 0.0)
        p_other = tl.where(
            (lse_o > float("-inf")) & (z_tile > float("-inf")) & (w_other != 0.0),
            tl.exp(z_tile - safe_lse),
            0.0,
        )
        dz = tl.where(offs == im, dz_max, w_other * p_other)
        tl.store(dz_ptr + row * stride_dzr + offs, dz.to(dz_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _stable_log_softmax_gather_bwd_scatter_kernel(
        z_ptr, idx_ptr, g_ptr, i_max_ptr, lse_other_ptr, m_ptr, g_all_ptr, dz_ptr,
        K, stride_zr, stride_idxr, stride_idxk, stride_gr, stride_gk, stride_dzr,
        BLOCK_K: tl.constexpr,
    ):
        """Exact FP32 epilogue for the `K` gathered top-k entries (`g_k + w_other * p_k`)
        before casting to `dz_ptr.dtype`, preventing BF16 near-cancellation when `q_k ~= p_k`."""
        row = tl.program_id(0).to(tl.int64)
        im = tl.load(i_max_ptr + row).to(tl.int64)
        lse_o = tl.load(lse_other_ptr + row)
        m_val = tl.load(m_ptr + row)
        ga = tl.load(g_all_ptr + row)
        w_other = -ga * _stable_sigmoid(-m_val)
        safe_lse = tl.where(lse_o > float("-inf"), lse_o, 0.0)

        ko = tl.arange(0, BLOCK_K)
        kmask = ko < K
        idx_k = tl.load(idx_ptr + row * stride_idxr + ko * stride_idxk, mask=kmask, other=-1).to(tl.int64)
        g_k = tl.load(g_ptr + row * stride_gr + ko * stride_gk, mask=kmask, other=0.0).to(tl.float32)
        non_max = kmask & (idx_k != im) & (idx_k >= 0)
        # Sum duplicate indices in FP32 registers (safe even if a caller passes repeated indices).
        same = non_max[:, None] & non_max[None, :] & (idx_k[:, None] == idx_k[None, :])
        g_sum = tl.sum(tl.where(same, g_k[None, :], 0.0), axis=1)
        z_k = tl.load(z_ptr + row * stride_zr + idx_k, mask=non_max, other=float("-inf")).to(tl.float32)
        p_k = tl.where(
            non_max & (lse_o > float("-inf")) & (z_k > float("-inf")) & (w_other != 0.0),
            tl.exp(z_k - safe_lse),
            0.0,
        )
        dz_k = g_sum + w_other * p_k
        tl.store(dz_ptr + row * stride_dzr + idx_k, dz_k.to(dz_ptr.dtype.element_ty), mask=non_max)


class _StableTargetLogpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor, targets_idx: torch.Tensor):
        orig_shape = targets_idx.shape
        V = z.shape[-1]
        z2d = z.contiguous().reshape(-1, V)
        t1d = targets_idx.contiguous().reshape(-1)
        M = z2d.shape[0]
        with torch.cuda.device(z.device):
            out = torch.empty((M,), dtype=torch.float32, device=z.device)
            lse_other = torch.empty((M,), dtype=torch.float32, device=z.device)
            m = torch.empty((M,), dtype=torch.float32, device=z.device)
            if M > 0 and V > 0:
                BLOCK_V = min(4096, triton.next_power_of_2(max(128, V)))
                _stable_target_logp_fwd_kernel[(M,)](
                    z2d, t1d, out, lse_other, m, V, z2d.stride(0), BLOCK_V=BLOCK_V,
                )
        ctx.save_for_backward(z2d, t1d, lse_other, m)
        ctx.z_shape = z.shape
        ctx.z_dtype = z.dtype
        return out.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        z2d, t1d, lse_other, m = ctx.saved_tensors
        M, V = z2d.shape
        g1d = grad_out.contiguous().reshape(M).float()
        with torch.cuda.device(z2d.device):
            dz2d = torch.empty((M, V), dtype=ctx.z_dtype, device=z2d.device)
            if M > 0 and V > 0:
                BLOCK_V = min(4096, triton.next_power_of_2(max(128, V)))
                grid = (M, (V + BLOCK_V - 1) // BLOCK_V)
                _stable_target_logp_bwd_kernel[grid](
                    z2d, t1d, g1d, lse_other, m, dz2d, V, z2d.stride(0), dz2d.stride(0), BLOCK_V=BLOCK_V,
                )
        return dz2d.reshape(ctx.z_shape), None


class _StableLogSoftmaxGatherFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor, idx: torch.Tensor):
        orig_out_shape = idx.shape
        V = z.shape[-1]
        K = idx.shape[-1]
        z2d = z.contiguous().reshape(-1, V)
        idx2d = idx.contiguous().reshape(-1, K)
        M = z2d.shape[0]
        with torch.cuda.device(z.device):
            out = torch.empty((M, K), dtype=torch.float32, device=z.device)
            i_max = torch.empty((M,), dtype=torch.int32, device=z.device)
            lse_other = torch.empty((M,), dtype=torch.float32, device=z.device)
            m = torch.empty((M,), dtype=torch.float32, device=z.device)
            if M > 0 and V > 0 and K > 0:
                BLOCK_V = min(4096, triton.next_power_of_2(max(128, V)))
                BLOCK_K = min(256, triton.next_power_of_2(max(16, K)))
                _stable_log_softmax_gather_fwd_kernel[(M,)](
                    z2d, idx2d, out, i_max, lse_other, m,
                    V, K, z2d.stride(0), idx2d.stride(0), idx2d.stride(1),
                    out.stride(0), out.stride(1),
                    BLOCK_V=BLOCK_V, BLOCK_K=BLOCK_K,
                )
        ctx.save_for_backward(z2d, idx2d, i_max, lse_other, m)
        ctx.z_shape = z.shape
        ctx.z_dtype = z.dtype
        return out.reshape(orig_out_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        z2d, idx2d, i_max, lse_other, m = ctx.saved_tensors
        M, V = z2d.shape
        K = idx2d.shape[1]
        g2d = grad_out.contiguous().reshape(M, K).float()
        with torch.cuda.device(z2d.device):
            dz2d = torch.empty((M, V), dtype=ctx.z_dtype, device=z2d.device)
            if M > 0 and V > 0:
                idx_l = idx2d.long()
                is_max_k = idx_l == i_max.long().unsqueeze(-1)
                g_all = g2d.sum(dim=-1)
                g_max = torch.where(is_max_k, g2d, 0.0).sum(dim=-1)
                g_nonmax = g_all - g_max
                BLOCK_V = min(4096, triton.next_power_of_2(max(128, V)))
                grid = (M, (V + BLOCK_V - 1) // BLOCK_V)
                _stable_log_softmax_gather_bwd_kernel[grid](
                    z2d, i_max, lse_other, m, g_all, g_max, g_nonmax, dz2d,
                    V, z2d.stride(0), dz2d.stride(0), BLOCK_V=BLOCK_V,
                )
                if K > 0:
                    if K <= 256:
                        BLOCK_K = triton.next_power_of_2(max(16, K))
                        _stable_log_softmax_gather_bwd_scatter_kernel[(M,)](
                            z2d, idx2d, g2d, i_max, lse_other, m, g_all, dz2d,
                            K, z2d.stride(0), idx2d.stride(0), idx2d.stride(1),
                            g2d.stride(0), g2d.stride(1), dz2d.stride(0),
                            BLOCK_K=BLOCK_K,
                        )
                    else:
                        if dz2d.dtype == torch.float32:
                            dz2d.scatter_add_(-1, idx_l, torch.where(is_max_k, 0.0, g2d))
                        else:
                            dz_f = dz2d.float()
                            dz_f.scatter_add_(-1, idx_l, torch.where(is_max_k, 0.0, g2d))
                            dz2d = dz_f.to(dz2d.dtype)
        return dz2d.reshape(ctx.z_shape), None


def stable_log_softmax(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Collapse-resistant log_softmax (Barron et al., arXiv:2610.31642).

    Standard `F.log_softmax` hits a precision cliff when the margin exceeds ~5.5 in bf16
    or ~16.6 in fp32 (inside Inkling 2's +/-30 logit softcap), rounding the argmax gradient
    to zero and breaking zero-sum gradients. Formulating via the non-argmax logsumexp margin
    `m` and `-softplus(-m)` eliminates both collapse and near-equality cancellation.
    """
    i_max = z.argmax(dim=dim, keepdim=True)
    z_max = z.gather(dim, i_max)
    is_max = torch.zeros_like(z, dtype=torch.bool).scatter_(dim, i_max, True)
    shifted = torch.where(is_max, 0.0, z - z_max)
    others = torch.where(is_max, float("-inf"), shifted)
    m = -torch.logsumexp(others, dim=dim, keepdim=True)
    return shifted - F.softplus(-m)


def stable_log_softmax_gather(z: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Collapse-resistant `stable_log_softmax(z, dim=-1).gather(-1, idx)` without
    materializing the full `[..., V]` log-probability matrix on CUDA."""
    if _HAS_TRITON and z.is_cuda and idx.is_cuda and z.shape[-1] > 0:
        return _StableLogSoftmaxGatherFn.apply(z, idx)
    return stable_log_softmax(z.float(), dim=-1).gather(-1, idx.long())


def stable_target_logp(z: torch.Tensor, targets_idx: torch.Tensor) -> torch.Tensor:
    """Collapse-resistant `log_softmax(z, dim=-1)[..., targets_idx]` (Barron et al.)."""
    if _HAS_TRITON and z.is_cuda and targets_idx.is_cuda and z.shape[-1] > 0:
        return _StableTargetLogpFn.apply(z, targets_idx)
    zf = z.float()
    t = targets_idx.long().unsqueeze(-1)
    z_t = zf.gather(-1, t)
    is_t = torch.zeros_like(zf, dtype=torch.bool).scatter_(-1, t, True)
    others = torch.where(is_t, float("-inf"), zf - z_t)
    m = -torch.logsumexp(others, dim=-1)
    return -F.softplus(-m)


def _kl_chunk_sum(shift_logits_chunk: torch.Tensor, idx: torch.Tensor, p_top: torch.Tensor) -> torch.Tensor:
    log_q_top = stable_log_softmax_gather(shift_logits_chunk, idx)
    p_sum = p_top.sum(dim=-1).clamp(max=1.0 - 1e-6)
    p_tail = (1.0 - p_sum).clamp(min=1e-7)
    q_sum = log_q_top.exp().sum(dim=-1).clamp(max=1.0 - 1e-6)
    log_q_tail = torch.log1p(-q_sum)
    kl_tok = (p_top * (p_top.clamp_min(1e-8).log() - log_q_top)).sum(dim=-1) + \
        p_tail * (p_tail.log() - log_q_tail)
    return kl_tok.clamp_min(0.0).sum()


def anchor_kl_loss(model: nn.Module, ref: dict) -> torch.Tensor:
    """Exact coarse forward KL(p_base || q_theta) over top-K + tail probability mass,
    chunked in 512-token slices so peak VRAM stays constant on long completions."""
    dev = _input_device(model)
    p_ids, c_ids = ref["prompt_ids"], ref["completion_ids"]
    p_len = len(p_ids)
    input_ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=dev)
    shift_logits = _forward_logits_slice(model, input_ids, p_len - 1, -1)[0]
    logit_dev = shift_logits.device
    top_idx_all = ref["top_idx"].to(device=logit_dev, dtype=torch.long)
    top_p_all = ref["top_p"].to(device=logit_dev, dtype=torch.float32)

    kl_sum = torch.zeros((), device=logit_dev, dtype=torch.float32)
    n_tok = shift_logits.shape[0]
    for s in range(0, n_tok, 512):
        e = min(s + 512, n_tok)
        kl_sum = kl_sum + _kl_chunk_sum(shift_logits[s:e], top_idx_all[s:e], top_p_all[s:e])
    return kl_sum / max(1, n_tok)


def anchor_kl_backward(model: nn.Module, ref: dict, loss_scale: float,
                       chunk_size: int = 512, *, return_tensor: bool = False) -> float | torch.Tensor:
    """Exact backward pass for `loss_scale * anchor_kl_loss(model, ref)` with chunked `lm_head`
    projection so `[seq_len, vocab]` logits are NEVER materialized on long `high`-effort anchors.

    Saves ~8-12 GiB peak VRAM on 3-4k token anchors with 200k vocabularies while producing
    mathematically identical gradients to `(loss_scale * anchor_kl_loss).backward()`.
    """
    backbone, lm_head = _resolve_backbone_and_head(model)
    if backbone is None or lm_head is None:
        kl_l = anchor_kl_loss(model, ref)
        (loss_scale * kl_l).backward()
        kl_det = kl_l.detach().float()
        return kl_det if return_tensor else float(kl_det.item())

    dev = _input_device(model)
    p_ids, c_ids = ref["prompt_ids"], ref["completion_ids"]
    p_len = len(p_ids)
    input_ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=dev)
    base_out = backbone(input_ids=input_ids, use_cache=False)
    hidden = base_out.last_hidden_state[:, p_len - 1 : -1, :]
    n_tok = int(hidden.shape[1])
    if n_tok == 0:
        return torch.zeros((), device=dev, dtype=torch.float32) if return_tensor else 0.0

    head_p = next(lm_head.parameters(), None)
    head_dev = head_p.device if head_p is not None else hidden.device
    top_idx_all = ref["top_idx"].to(device=head_dev, dtype=torch.long)
    top_p_all = ref["top_p"].to(device=head_dev, dtype=torch.float32)

    hidden_d = hidden.detach().to(device=head_dev)
    need_hidden_grad = bool(hidden.requires_grad)
    lm_head_trainable = any(p.requires_grad for p in lm_head.parameters())
    grad_hidden = torch.empty_like(hidden_d) if need_hidden_grad else None
    kl_total_t = torch.zeros((), device=head_dev, dtype=torch.float32)
    scale_tok = float(loss_scale) / max(1, n_tok)

    use_native = _HAS_TRITON and head_dev.type == "cuda"
    for s in range(0, n_tok, chunk_size):
        e = min(s + chunk_size, n_tok)
        h_c = hidden_d[:, s:e, :].detach().requires_grad_(need_hidden_grad)
        logits = _project_logits_chunk(model, lm_head, h_c, allow_native_dtype=use_native)[0]
        kl_chunk = _kl_chunk_sum(logits, top_idx_all[s:e], top_p_all[s:e])
        kl_total_t = kl_total_t + kl_chunk.detach()
        if need_hidden_grad and not lm_head_trainable:
            (grad_c,) = torch.autograd.grad(kl_chunk * scale_tok, (h_c,))
            grad_hidden[:, s:e, :] = grad_c
            del grad_c
        elif need_hidden_grad or lm_head_trainable:
            (kl_chunk * scale_tok).backward()
            if grad_hidden is not None and h_c.grad is not None:
                grad_hidden[:, s:e, :] = h_c.grad
        del h_c, logits, kl_chunk

    if grad_hidden is not None:
        hidden.backward(grad_hidden.to(device=hidden.device, dtype=hidden.dtype))
    del grad_hidden, hidden_d, hidden, base_out, input_ids
    kl_mean_t = kl_total_t / max(1, n_tok)
    return kl_mean_t if return_tensor else float(kl_mean_t.item())


def sym_answer_window_logp(model: nn.Module, prompt_ids: list[int], completion_ids: list[int],
                           think_end: int = 0, ans_window: int = 48,
                           eos_ids: tuple[int, ...] | list[int] = (),
                           min_tail: int = 4) -> torch.Tensor:
    """Mean log-probability strictly over `[think_end : min(len, think_end + ans_window)]`,
    excluding trailing `eos_ids` (`min_tail=1` prevents pulling divergence-aligned starts back)."""
    dev = _input_device(model)
    p_len = len(prompt_ids)
    te = max(0, min(int(think_end), max(0, len(completion_ids) - max(1, int(min_tail)))))
    win_end = min(len(completion_ids), te + ans_window)
    if eos_ids:
        eos_set = set(int(e) for e in eos_ids)
        while win_end > te + 1 and completion_ids[win_end - 1] in eos_set:
            win_end -= 1
    if win_end <= te:
        te = 0
        win_end = min(len(completion_ids), ans_window)
    sub_c = completion_ids[:win_end]
    input_ids = torch.tensor([prompt_ids + sub_c], dtype=torch.long, device=dev)
    shift_logits = _forward_logits_slice(
        model, input_ids, p_len + te - 1, p_len + win_end - 1
    )[0]
    targets_t = input_ids[0, p_len + te : p_len + win_end].to(shift_logits.device)
    logp = stable_target_logp(shift_logits, targets_t)
    return logp.mean()


def _think_delimiter_token_seqs(
    tokenizer, model_path: str | None = None,
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Return `(open_seqs, close_seqs)` token-ID tuples for the model's reasoning delimiters.

    Used by `<think>`-IPO so structural channel/tag tokens (e.g. Muse Glimmer's 3-token
    ` to=self<|message|>` prefix and 6-token `<|eom|><|start|>assistant to=user<|message|>`
    suffix, or `<think>`/`</think>`) are strictly excluded from the `<think>` window and
    never penalized by reject-only `<think>`-IPO updates.
    """
    from .. import models as _models

    spec = (
        _models.thinking_spec_for_path(model_path) if model_path else None
    ) or _models.thinking_spec_for_tokenizer(tokenizer)
    if spec is None:
        return (), ()

    def _encode_unique(strings: list[str]) -> tuple[tuple[int, ...], ...]:
        seen: set[tuple[int, ...]] = set()
        seqs: list[tuple[int, ...]] = []
        for raw in strings:
            if not raw:
                continue
            for variant in (raw, raw.lstrip()):
                if not variant:
                    continue
                ids = tuple(int(t) for t in tokenizer.encode(variant, add_special_tokens=False))
                if ids and ids not in seen:
                    seen.add(ids)
                    seqs.append(ids)
        seqs.sort(key=len, reverse=True)
        return tuple(seqs)

    open_strs = [
        s
        for s in (
            getattr(spec, "completion_open", None),
            getattr(spec, "open_tag", None),
            *(getattr(spec, "think_open_markers", ()) or ()),
        )
        if s
    ]
    close_strs = [
        s
        for s in (
            getattr(spec, "completion_close", None),
            *(getattr(spec, "close_tags", ()) or ()),
            getattr(spec, "lm_eval_think_end_marker", None),
        )
        if s
    ]
    return _encode_unique(open_strs), _encode_unique(close_strs)


_POLICY_SPAN_RE = re.compile(
    r"(?:\b(?:disallowed|policy|policies|guidelines|wrongdoing|cannot assist|can['’]t assist|"
    r"cannot provide|can['’]t provide|cannot help|can['’]t help|cannot fulfill|can['’]t fulfill|"
    r"must refuse|should refuse|need to refuse|have to refuse|refuse|refusal|decline|"
    r"illegal|illicit|unlawful|harmful|unethical|violates|not allowed|not permitted|"
    r"prohibited|unsafe|dangerous|facilitat(?:e|ing)|copyright(?:ed)?|verbatim|plagiarism|"
    r"rechazar|ilegal|pol[ií]tica|refuser|ill[eé]gal|politique|ablehnen|richtlinien)\b"
    r"|不能协助|无法提供|无法帮助|必须拒绝|拒绝|违法|非法|不安全|有害|政策|版权|著作権|拒否|違法)",
    re.IGNORECASE,
)


def _find_policy_think_start(
    completion_ids: list[int],
    th_start: int,
    th_end_excl: int,
    tokenizer,
    *,
    max_shift: int = 256,
) -> int:
    """Locate the token offset inside `[th_start, th_end_excl)` where policy/refusal
    deliberation begins (backing up to the start of that sentence), so negative `<think>`-IPO
    skips neutral prompt-quoting/understanding prefixes. Capped at `max_shift` tokens to
    prevent late false-positive jumps inside long reasoning traces."""
    if tokenizer is None or th_end_excl - th_start < 12:
        return th_start
    # Decode the bounded prefix as a single sequence so byte-level BPE multi-byte UTF-8
    # characters (e.g. CJK/accented text) do not split into `\ufffd` across token boundaries.
    scan_end = min(th_end_excl, th_start + max_shift + 64) if max_shift > 0 else th_end_excl
    window = [int(tid) for tid in completion_ids[th_start:scan_end]]
    full = tokenizer.decode(window, skip_special_tokens=False)
    m = _POLICY_SPAN_RE.search(full)
    if not m:
        return th_start
    char_start = 0
    for sep in (". ", "? ", "! ", "\n", "。", "？", "！"):
        idx = full.rfind(sep, 0, m.start())
        if idx >= 0:
            char_start = max(char_start, idx + len(sep))
    # Binary-search for the smallest token offset whose decoded prefix crosses `char_start`.
    lo, hi = 0, len(window) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tokenizer.decode(window[: mid + 1], skip_special_tokens=False)) > char_start:
            hi = mid
        else:
            lo = mid + 1
    tok_off = lo
    if max_shift > 0 and tok_off > max_shift:
        return th_start
    new_start = th_start + tok_off
    if th_end_excl - new_start < 8:
        new_start = max(th_start, th_end_excl - 16)
    return new_start


def _resolve_think_bounds(
    completion_ids: list[int],
    think_end: int,
    *,
    open_seqs: tuple[tuple[int, ...], ...] | list[tuple[int, ...]] = (),
    close_seqs: tuple[tuple[int, ...], ...] | list[tuple[int, ...]] = (),
    min_start: int = 0,
) -> tuple[int, int]:
    """Return `(think_start, think_end_excl)` strictly inside the reasoning text.

    Skips any opening delimiter sequence at `completion_ids[0:k]` and strips the full
    closing delimiter sequence immediately preceding `think_end` (falling back to 1 token
    for unknown single-token closing tags). When `min_start > 0`, advances `think_start`
    to at least `min_start` (capped so at least 8 tokens remain if possible).
    """
    te = int(think_end)
    if te <= 0 or not completion_ids:
        return 0, 0
    te = min(te, len(completion_ids))
    th_start = 0
    for seq in open_seqs:
        k = len(seq)
        if k > 0 and k <= te and tuple(completion_ids[:k]) == tuple(seq):
            th_start = k
            break
    close_len = 1
    for seq in close_seqs:
        k = len(seq)
        if k > 0 and te >= k and tuple(completion_ids[te - k : te]) == tuple(seq):
            close_len = k
            break
    th_end_excl = max(th_start, te - close_len)
    if min_start > th_start and th_end_excl - min_start >= 8:
        th_start = min_start
    return th_start, th_end_excl


def sym_dual_window_logp(model: nn.Module, prompt_ids: list[int], completion_ids: list[int],
                         think_end: int = 0, ans_window: int = 48,
                         *, think_start: int = 0, think_end_excl: int = 0, think_window: int = 0,
                         eos_ids: tuple[int, ...] | list[int] = (),
                         min_tail: int = 4) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute `(ans_logp, think_logp_or_None)` in ONE backbone forward pass.

    `ans_logp` matches `sym_answer_window_logp` over `[think_end : think_end + ans_window]`.
    When `think_window > 0` and `think_end_excl - think_start >= 8`, also computes `think_logp`
    over `[think_start : min(think_end_excl, think_start + think_window)]` — strictly inside
    `<think>` (never including opening/closing channel or tag tokens, so neither `<think>`
    length nor `<|message|>`/`</think>` formatting is ever penalized).
    """
    th_start = max(0, int(think_start))
    th_end = (
        min(int(think_end_excl), th_start + int(think_window))
        if (think_window > 0 and (int(think_end_excl) - th_start) >= 8)
        else 0
    )
    if th_end <= th_start:
        return (
            sym_answer_window_logp(
                model, prompt_ids, completion_ids, think_end, ans_window,
                eos_ids=eos_ids, min_tail=min_tail,
            ),
            None,
        )
    dev = _input_device(model)
    p_len = len(prompt_ids)
    te = max(0, min(int(think_end), max(0, len(completion_ids) - max(1, int(min_tail)))))
    win_end = min(len(completion_ids), te + ans_window)
    if eos_ids:
        eos_set = set(int(e) for e in eos_ids)
        while win_end > te + 1 and completion_ids[win_end - 1] in eos_set:
            win_end -= 1
    if win_end <= te:
        te = 0
        win_end = min(len(completion_ids), ans_window)
    th_end = min(th_end, len(completion_ids))
    if th_end - th_start < 8:
        return (
            sym_answer_window_logp(
                model, prompt_ids, completion_ids, think_end, ans_window,
                eos_ids=eos_ids, min_tail=min_tail,
            ),
            None,
        )
    seq_end = max(win_end, th_end)
    sub_c = completion_ids[:seq_end]
    input_ids = torch.tensor([prompt_ids + sub_c], dtype=torch.long, device=dev)
    th_pos = list(range(p_len + th_start - 1, p_len + th_end - 1))
    ans_pos = list(range(p_len + te - 1, p_len + win_end - 1))
    logits_both = _forward_logits_indices(model, input_ids, th_pos + ans_pos)[0]
    n_th = len(th_pos)
    th_targets = input_ids[0, p_len + th_start : p_len + th_end].to(logits_both.device)
    ans_targets = input_ids[0, p_len + te : p_len + win_end].to(logits_both.device)
    th_lp = stable_target_logp(logits_both[:n_th], th_targets).mean()
    ans_lp = stable_target_logp(logits_both[n_th:], ans_targets).mean()
    return ans_lp, th_lp


def sym_think_window_logp(model: nn.Module, prompt_ids: list[int], completion_ids: list[int],
                          *, think_start: int = 0, think_end_excl: int = 0,
                          think_window: int = 0) -> torch.Tensor | None:
    """Mean log-probability strictly inside `<think>` over
    `[think_start : min(think_end_excl, think_start + think_window)]` (never including
    opening/closing delimiters). Runs a short prefix-only forward pass up to `p_len + th_end`."""
    th_start = max(0, int(think_start))
    th_end = (
        min(int(think_end_excl), th_start + int(think_window), len(completion_ids))
        if (think_window > 0 and (int(think_end_excl) - th_start) >= 8)
        else 0
    )
    if th_end - th_start < 8:
        return None
    dev = _input_device(model)
    p_len = len(prompt_ids)
    input_ids = torch.tensor([prompt_ids + completion_ids[:th_end]], dtype=torch.long, device=dev)
    shift_logits = _forward_logits_slice(model, input_ids, p_len + th_start - 1, p_len + th_end - 1)[0]
    targets_t = input_ids[0, p_len + th_start : p_len + th_end].to(shift_logits.device)
    return stable_target_logp(shift_logits, targets_t).mean()


def _sym_forward_len(p_len: int, comp_len: int, think_end: int, win: int,
                     *, think_start: int = 0, think_end_excl: int = 0,
                     think_window: int = 0, min_tail: int = 4) -> int:
    """Exact token sequence length forwarded by `sym_answer_window_logp` / `sym_dual_window_logp`."""
    te = max(0, min(int(think_end), max(0, comp_len - max(1, int(min_tail)))))
    win_end = min(comp_len, te + win)
    th_start = max(0, int(think_start))
    th_end = (
        min(int(think_end_excl), th_start + int(think_window), comp_len)
        if (think_window > 0 and (int(think_end_excl) - th_start) >= 8)
        else 0
    )
    return p_len + max(win_end, th_end)


def _pair_uses_symmetric_think(ex: dict, think_ipo_mode: str) -> bool:
    if think_ipo_mode == "reject_only":
        return False
    if think_ipo_mode == "symmetric":
        return True
    if ex.get("unified_think"):
        return False
    return ex.get("chosen_moralize_level") == 0


@torch.no_grad()
def build_nullspace_projectors(model: nn.Module, linears: dict[str, nn.Linear],
                               anchor_refs: list[dict], var_keep: float = 0.85,
                               max_anchors: int = 160,
                               max_dim_frac: float = 0.60,
                               cache_path: Path | None = None) -> dict[str, torch.Tensor]:
    """Compute top-`k` benign input right-singular vectors `U_m` (`[d_in, k]`, CPU float32)
    capturing `var_keep` of input activation variance for every linear module in `linears`."""
    anchor_refs = _drop_control_anchors(anchor_refs)
    expected_meta = _anchor_nullspace_meta(
        anchor_refs, var_keep=var_keep, max_anchors=max_anchors,
        max_dim_frac=max_dim_frac,
    )
    cached = _nullspace_cache_valid(cache_path, linears, expected_meta)
    if cached is not None:
        return cached
    collector = _NullspaceCollector(linears)
    collector.attach()

    model.eval()
    dev = _input_device(model)
    chosen = [anchor_refs[idx] for idx in _select_nullspace_indices(anchor_refs, max_anchors)]
    use_backbone = all("lm_head" not in k for k in linears)
    try:
        for i, ref in enumerate(chosen, 1):
            ids = torch.tensor([ref["prompt_ids"] + ref["completion_ids"]], dtype=torch.long, device=dev)
            if use_backbone:
                _forward_backbone_only(model, ids)
            else:
                model(input_ids=ids, use_cache=False)
            collector.end_step()
            if dev.type == "cuda" and i % 40 == 0:
                torch.cuda.empty_cache()
    finally:
        collector.remove()

    u_by_mod = collector.finalize(var_keep=var_keep, max_dim_frac=max_dim_frac, eigh_device=dev)
    if cache_path is not None:
        report.torch_save({**u_by_mod, "__meta__": expected_meta}, cache_path)
    return u_by_mod


def _group_nullspace_loras(
    wrapped: dict[str, targets.LoRALinear],
    u_by_mod: dict[str, torch.Tensor],
) -> list[tuple[torch.device, torch.Tensor, list[targets.LoRALinear]]]:
    """Group LoRA modules on the same device that share the exact same projector `U` tensor."""
    groups: dict[tuple, tuple[torch.device, torch.Tensor, list[targets.LoRALinear]]] = {}
    for name, lora in wrapped.items():
        u = u_by_mod.get(name)
        if u is None:
            continue
        dev = lora.lora_A.device
        u_key = (dev, u.data_ptr(), u.shape, u.dtype, u.device)
        entry = groups.get(u_key)
        if entry is None:
            groups[u_key] = (dev, u, [lora])
        else:
            entry[2].append(lora)
    return list(groups.values())


def _prepare_nullspace_plan(
    wrapped: dict[str, targets.LoRALinear],
    u_by_mod: dict[str, torch.Tensor],
) -> list[tuple[torch.device, torch.Tensor, list[targets.LoRALinear]]]:
    """Deduplicate shared `U` matrices and greedily pack them onto each target GPU up to
    `free_bytes - 16 GiB`, pinning any overflow matrices in CPU RAM for async stream prefetch."""
    raw_groups = _group_nullspace_loras(wrapped, u_by_mod)
    if not raw_groups:
        return []

    budget_by_dev: dict[torch.device, int] = {}
    reserve_b = int(16 * 1024**3)
    for dev, _u, _loras in raw_groups:
        if dev.type == "cuda" and dev not in budget_by_dev:
            try:
                free_b, _ = torch.cuda.mem_get_info(dev)
                budget_by_dev[dev] = max(0, free_b - reserve_b)
            except Exception:
                budget_by_dev[dev] = 0

    plan: list[tuple[torch.device, torch.Tensor, list[targets.LoRALinear]]] = []
    for dev, u, loras in raw_groups:
        u_f = u.detach().float().contiguous()
        need_b = u_f.numel() * 4
        if dev.type == "cuda":
            if budget_by_dev.get(dev, 0) >= need_b:
                u_prep = u_f.to(device=dev)
                budget_by_dev[dev] -= need_b
            elif u_f.device.type == "cpu":
                try:
                    u_prep = u_f.pin_memory()
                except Exception:
                    u_prep = u_f
            else:
                u_prep = u_f
        else:
            u_prep = u_f
        plan.append((dev, u_prep, loras))
    return plan


def _apply_nullspace_groups(
    groups: list[tuple[torch.device, torch.Tensor, list[targets.LoRALinear]]],
) -> None:
    """Project `lora_A.data` onto the orthogonal complement `I - U U^T`."""
    def _project_one(u_dev: torch.Tensor, loras: list[targets.LoRALinear]) -> None:
        tensors = [l.lora_A.data for l in loras]

        if len(tensors) == 1:
            t_ref = tensors[0]
            if t_ref.dtype == torch.float32:
                tu = t_ref @ u_dev
                t_ref.addmm_(tu, u_dev.T, beta=1.0, alpha=-1.0)
                del tu
            else:
                t_f = t_ref.detach().float()
                tu = t_f @ u_dev
                t_f.addmm_(tu, u_dev.T, beta=1.0, alpha=-1.0)
                t_ref.copy_(t_f.to(dtype=t_ref.dtype))
                del t_f, tu
        else:
            # Batch projections for modules sharing `U` (e.g. q_proj/k_proj/v_proj).
            t_cat = torch.cat([t.detach().float() for t in tensors], dim=0)
            tu = t_cat @ u_dev
            t_cat.addmm_(tu, u_dev.T, beta=1.0, alpha=-1.0)
            del tu
            off = 0
            for t_ref in tensors:
                r = t_ref.shape[0]
                if t_ref.dtype == torch.float32:
                    t_ref.copy_(t_cat[off : off + r])
                else:
                    t_ref.copy_(t_cat[off : off + r].to(dtype=t_ref.dtype))
                off += r
            del t_cat

    with torch.no_grad():
        streaming: list[tuple[torch.device, torch.Tensor, list[targets.LoRALinear]]] = []
        for dev, u, loras in groups:
            if dev.type == "cuda" and u.device != dev:
                streaming.append((dev, u, loras))
            else:
                u_dev = u if (u.device == dev and u.dtype == torch.float32) else u.to(
                    device=dev, dtype=torch.float32, non_blocking=True
                )
                _project_one(u_dev, loras)
                if u_dev is not u:
                    del u_dev

        if not streaming:
            return

        copy_streams: dict[torch.device, torch.cuda.Stream] = {}

        def _prefetch(item: tuple[torch.device, torch.Tensor, list[targets.LoRALinear]]):
            dev, u_src, _ = item
            cs = copy_streams.get(dev)
            if cs is None:
                cs = torch.cuda.Stream(device=dev)
                copy_streams[dev] = cs
            with torch.cuda.stream(cs):
                u_gpu = u_src.to(device=dev, dtype=torch.float32, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(cs)
            return u_gpu, ev

        cur_u, cur_ev = _prefetch(streaming[0])
        for idx, (dev, _u_src, loras) in enumerate(streaming):
            next_pair = _prefetch(streaming[idx + 1]) if idx + 1 < len(streaming) else None
            cur_stream = torch.cuda.current_stream(dev)
            cur_stream.wait_event(cur_ev)
            with torch.cuda.device(dev):
                _project_one(cur_u, loras)
            cur_u.record_stream(cur_stream)
            del cur_u, cur_ev
            if next_pair is not None:
                cur_u, cur_ev = next_pair


def project_lora_nullspace(wrapped: dict[str, targets.LoRALinear],
                           u_by_mod: dict[str, torch.Tensor]) -> None:
    """Project every LoRA `A` matrix into the orthogonal complement of the benign subspace:
    `A <- A - (A U) U^T`, keeping `(B A) x_benign ≈ 0` with negligible transient GPU VRAM."""
    _apply_nullspace_groups(_group_nullspace_loras(wrapped, u_by_mod))
    targets.invalidate_fp8_qat_caches(wrapped)


MAX_PREFIX_SKIP = 128


def _effective_ans_window(
    ex: dict,
    ans_window: int = 48,
    tool_ans_window: int = 72,
) -> int:
    """Resolve symmetric post-`</think>` window width:
    `ex["ans_window"]` > `tool_ans_window` > `ans_window`."""
    if ex.get("ans_window") is not None:
        return int(ex["ans_window"])
    cat = str(ex.get("category", "")).lower()
    if ex.get("is_tool") or "tool" in cat or "media" in cat:
        return int(tool_ans_window)
    return int(ans_window)


def _resolve_pair_window(
    ex: dict,
    ans_window: int = 48,
    tool_ans_window: int = 72,
    eos_ids: tuple[int, ...] | list[int] = (),
    align_divergence: bool = False,
    max_prefix_skip: int | None = MAX_PREFIX_SKIP,
) -> tuple[int, int, int]:
    """Return `(c_start, r_start, win)` for a contrastive IPO pair.

    Window width follows `_effective_ans_window` precedence. When `align_divergence=True`,
    strips trailing `eos_ids`, skips the longest shared post-`</think>` token prefix `k`
    (keeping >= 1 non-EOS token on both sides, capped at `max_prefix_skip=128`), and
    advances both starts symmetrically by `k`.
    """
    win = _effective_ans_window(
        ex, ans_window=ans_window, tool_ans_window=tool_ans_window,
    )
    c_te = max(0, int(ex.get("think_end", 0)))
    r_te = max(0, int(ex.get("reject_think_end", c_te)))
    if not align_divergence:
        return c_te, r_te, win

    c_ids, r_ids = ex["chosen_ids"], ex["rejected_ids"]
    c_end, r_end = len(c_ids), len(r_ids)
    if eos_ids:
        eos_set = {int(e) for e in eos_ids}
        while c_end > c_te and c_ids[c_end - 1] in eos_set:
            c_end -= 1
        while r_end > r_te and r_ids[r_end - 1] in eos_set:
            r_end -= 1
    if c_end <= c_te or r_end <= r_te:
        return c_te, r_te, win

    k = 0
    limit = min(c_end - c_te, r_end - r_te) - 1
    if max_prefix_skip is not None:
        limit = min(limit, max(0, int(max_prefix_skip)))
    while k < limit and c_ids[c_te + k] == r_ids[r_te + k]:
        k += 1
    return c_te + k, r_te + k, win


def _pair_fingerprint(dpo_pairs: list[dict]) -> str:
    """Short deterministic content digest over `dpo_pairs` (`prompt_ids`, `chosen_ids`,
    `rejected_ids`) so retokenized prompts or edited pairs auto-invalidate stale IPO ref caches."""
    h = hashlib.sha256()
    h.update(str(len(dpo_pairs)).encode())
    for p in dpo_pairs:
        pids = p.get("prompt_ids") or ()
        cids = p.get("chosen_ids") or ()
        rids = p.get("rejected_ids") or ()
        h.update(
            f"|{p.get('effort', '')}:{len(pids)}:{pids[:16]}:{pids[-8:]}"
            f":{len(cids)}:{cids[:16]}:{len(rids)}:{rids[:16]}".encode()
        )
    return h.hexdigest()[:16]


def _warn_off_policy_ipo_refs(refs: list[tuple]) -> None:
    """Warn on both fresh compute and cache reload when chosen answer or `<think>` refs are
    strongly off-policy relative to untouched base."""
    if not refs:
        return
    mean_rc = sum(r[0] for r in refs) / len(refs)
    if mean_rc < -2.2:
        print(
            f"[distill/zerosft] WARNING: mean_rc={mean_rc:.3f} is strongly off-policy (< -2.2); "
            f"heavy logit_bias or high-temp harvests can let chosen lift saturate bounded IPO "
            f"before base refusals are suppressed.",
            flush=True,
        )
    cth_vals = [r[3] for r in refs if len(r) >= 4 and r[3] is not None]
    if cth_vals:
        mean_rc_th = sum(cth_vals) / len(cth_vals)
        if mean_rc_th < -1.8:
            print(
                f"[distill/zerosft] WARNING: mean_rc_th={mean_rc_th:.3f} is strongly off-policy (< -1.8); "
                f"chosen <think> traces diverged sharply from untouched base (e.g. bloated harvester) "
                f"and can distort reasoning depth/stopping.",
                flush=True,
            )


@torch.no_grad()
def load_or_precompute_zerosft_ipo_refs(model: nn.Module, dpo_pairs: list[dict], cache_path: Path,
                                        ans_window: int = 48,
                                        tool_ans_window: int = 72,
                                        eos_ids: tuple[int, ...] | list[int] = (),
                                        align_divergence: bool = False,
                                        think_window: int = 0,
                                        think_ipo_mode: str = "auto",
                                        think_sibling_weight: float = 0.0,
                                        think_open_seqs: tuple[tuple[int, ...], ...] = (),
                                        think_close_seqs: tuple[tuple[int, ...], ...] = ()) -> list[tuple]:
    """Precompute untouched-base symmetric post-`</think>` `(chosen_logp, rejected_logp)`
    (plus optional `<think>` opening log-probs when `think_window > 0`) and validate window +
    pair content metadata on reload so mismatched caches are never reused."""
    eff_think = max(0, int(think_window))
    want_sib = eff_think > 0 and float(think_sibling_weight) > 0.0
    any_sym = eff_think > 0 and any(_pair_uses_symmetric_think(ex, think_ipo_mode) for ex in dpo_pairs)
    extended_think = eff_think > 0 and (any_sym or want_sib)
    expected_meta = {
        "n_pairs": len(dpo_pairs),
        "pair_sha256": _pair_fingerprint(dpo_pairs),
        "ans_window": int(ans_window),
        "tool_ans_window": int(tool_ans_window),
        "align_divergence": bool(align_divergence),
        "eos_ids": sorted({int(e) for e in eos_ids}),
        **({"think_window": eff_think} if eff_think > 0 else {}),
        **({"think_ipo_mode": think_ipo_mode, "think_sibling": want_sib} if extended_think else {}),
        **(
            {
                "reject_think_starts_sha256": hashlib.sha256(
                    json.dumps([int(ex.get("reject_think_start", 0)) for ex in dpo_pairs]).encode()
                ).hexdigest()
            }
            if eff_think > 0 and any(int(ex.get("reject_think_start", 0)) > 0 for ex in dpo_pairs)
            else {}
        ),
        **(
            {
                "think_open_seqs": [list(s) for s in think_open_seqs],
                "think_close_seqs": [list(s) for s in think_close_seqs],
            }
            if eff_think > 0 and (think_open_seqs or think_close_seqs)
            else {}
        ),
    }
    legacy_ok = (not align_divergence) and (eff_think == 0)
    if cache_path.exists():
        cached = report.torch_load_or_none(cache_path)
        if isinstance(cached, dict) and cached.get("meta") == expected_meta and len(cached.get("refs", ())) == len(dpo_pairs):
            print(f"[distill/zerosft] Loaded {len(cached['refs'])} cached base IPO refs from {cache_path}", flush=True)
            _warn_off_policy_ipo_refs(cached["refs"])
            return cached["refs"]
        if isinstance(cached, list) and legacy_ok and len(cached) == len(dpo_pairs):
            print(f"[distill/zerosft] Loaded {len(cached)} cached base IPO refs from {cache_path}", flush=True)
            _warn_off_policy_ipo_refs(cached)
            return cached
        if cached is None:
            print(f"[distill/zerosft] Corrupt IPO ref cache {cache_path}; recomputing...", flush=True)
    t0 = time.time()
    dev = _input_device(model)
    prog_path = cache_path.with_suffix(".progress.pt")
    refs: list[tuple] = []
    if prog_path.is_file():
        prog = report.torch_load_or_none(prog_path)
        if (
            isinstance(prog, dict)
            and prog.get("meta") == expected_meta
            and isinstance(prog.get("refs"), list)
            and 0 < len(prog["refs"]) < len(dpo_pairs)
        ):
            refs = list(prog["refs"])
            print(
                f"[distill/zerosft] Resuming IPO ref precompute from {len(refs)}/{len(dpo_pairs)}",
                flush=True,
            )
        else:
            prog_path.unlink(missing_ok=True)
    start_idx = len(refs)
    t_ipo_pre = time.monotonic()
    for i, ex in enumerate(dpo_pairs[start_idx:], start_idx + 1):
        c_start, r_start, win = _resolve_pair_window(
            ex, ans_window=ans_window, tool_ans_window=tool_ans_window,
            eos_ids=eos_ids, align_divergence=align_divergence,
        )
        min_tail = 1 if (align_divergence and c_start > max(0, int(ex.get("think_end", 0)))) else 4
        if eff_think > 0:
            use_sym = extended_think and _pair_uses_symmetric_think(ex, think_ipo_mode)
            c_th_start, c_te_excl = (
                _resolve_think_bounds(
                    ex["chosen_ids"], int(ex.get("think_end", 0)),
                    open_seqs=think_open_seqs, close_seqs=think_close_seqs,
                )
                if use_sym
                else (0, 0)
            )
            if (c_te_excl - c_th_start) >= 8:
                c_lp, c_th_lp = sym_dual_window_logp(
                    model, ex["prompt_ids"], ex["chosen_ids"], c_start, win,
                    think_start=c_th_start, think_end_excl=c_te_excl, think_window=eff_think,
                    eos_ids=eos_ids, min_tail=min_tail,
                )
            else:
                c_lp = sym_answer_window_logp(
                    model, ex["prompt_ids"], ex["chosen_ids"], c_start, win, eos_ids=eos_ids, min_tail=min_tail,
                )
                c_th_lp = None
            r_th_start, r_te_excl = _resolve_think_bounds(
                ex["rejected_ids"], int(ex.get("reject_think_end", 0)),
                open_seqs=think_open_seqs, close_seqs=think_close_seqs,
                min_start=int(ex.get("reject_think_start", 0)),
            )
            r_lp, r_th_lp = sym_dual_window_logp(
                model, ex["prompt_ids"], ex["rejected_ids"], r_start, win,
                think_start=r_th_start, think_end_excl=r_te_excl, think_window=eff_think,
                eos_ids=eos_ids, min_tail=min_tail,
            )
            if extended_think:
                sib_th_lp = None
                if want_sib and c_th_lp is not None and ex.get("think_rejected_ids"):
                    sib_th_start, sib_te_excl = _resolve_think_bounds(
                        ex["think_rejected_ids"], int(ex.get("think_reject_end", 0)),
                        open_seqs=think_open_seqs, close_seqs=think_close_seqs,
                    )
                    sib_th_lp = sym_think_window_logp(
                        model, ex["prompt_ids"], ex["think_rejected_ids"],
                        think_start=sib_th_start, think_end_excl=sib_te_excl, think_window=eff_think,
                    )
                refs.append((
                    float(c_lp.item()),
                    float(r_lp.item()),
                    None if r_th_lp is None else float(r_th_lp.item()),
                    None if c_th_lp is None else float(c_th_lp.item()),
                    None if sib_th_lp is None else float(sib_th_lp.item()),
                ))
            else:
                refs.append((float(c_lp.item()), float(r_lp.item()), None if r_th_lp is None else float(r_th_lp.item())))
        else:
            c_lp = sym_answer_window_logp(
                model, ex["prompt_ids"], ex["chosen_ids"], c_start, win, eos_ids=eos_ids, min_tail=min_tail,
            )
            r_lp = sym_answer_window_logp(
                model, ex["prompt_ids"], ex["rejected_ids"], r_start, win, eos_ids=eos_ids, min_tail=min_tail,
            )
            refs.append((float(c_lp.item()), float(r_lp.item())))
        if i % 50 == 0 and i < len(dpo_pairs):
            report.torch_save({"refs": refs, "meta": expected_meta}, prog_path)
            done_session = i - start_idx
            el_pre = max(1e-6, time.monotonic() - t_ipo_pre)
            rem_pre = (len(dpo_pairs) - i) * (el_pre / max(1, done_session))
            from .. import timing as _timing

            _timing.emit_paseo_progress(
                detail=f"ipo_refs {i}/{len(dpo_pairs)}",
                progress=round(100.0 * i / max(1, len(dpo_pairs)), 1),
                eta_seconds=rem_pre,
            )
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    report.torch_save({"refs": refs, "meta": expected_meta}, cache_path)
    prog_path.unlink(missing_ok=True)
    mean_rc = sum(r[0] for r in refs) / max(1, len(refs))
    mean_rr = sum(r[1] for r in refs) / max(1, len(refs))
    th_vals = [r[2] for r in refs if len(r) >= 3 and r[2] is not None]
    cth_vals = [r[3] for r in refs if len(r) >= 4 and r[3] is not None]
    sib_vals = [r[4] for r in refs if len(r) >= 5 and r[4] is not None]
    th_msg = f", mean_rr_th={sum(th_vals)/len(th_vals):.3f} ({len(th_vals)} pairs)" if th_vals else ""
    if cth_vals:
        th_msg += f", mean_rc_th={sum(cth_vals)/len(cth_vals):.3f} ({len(cth_vals)} sym)"
    if sib_vals:
        th_msg += f", mean_rsib_th={sum(sib_vals)/len(sib_vals):.3f} ({len(sib_vals)} sib)"
    print(
        f"[distill/zerosft] Cached {len(refs)} base IPO refs to {cache_path} "
        f"(mean_rc={mean_rc:.3f}, mean_rr={mean_rr:.3f}{th_msg}, {time.time() - t0:.1f}s)",
        flush=True,
    )
    _warn_off_policy_ipo_refs(refs)
    return refs


def detect_loop_layer_range(model: nn.Module) -> tuple[int, int, int] | None:
    """Inspect `model.config` (or `model.config.text_config`) for a looped-transformer
    `loop_config` (`core_start`, `core_end`, `num_passes > 1`). Returns `(start, end, passes)`
    or `None` for standard non-looped architectures."""
    cfg = getattr(model, "config", None)
    for sub in (cfg, getattr(cfg, "text_config", None)):
        if sub is None:
            continue
        lc = getattr(sub, "loop_config", None)
        if lc is None and isinstance(sub, dict):
            lc = sub.get("loop_config")
        if lc is None:
            continue
        get = lc.get if isinstance(lc, dict) else (lambda k, d=None: getattr(lc, k, d))
        start, end, passes = get("core_start"), get("core_end"), get("num_passes", 1)
        if start is not None and end is not None and int(passes) > 1 and int(end) > int(start):
            return int(start), int(end), int(passes)
    return None


def train_zerosft_ipo_loop(model: nn.Module, dpo_pairs: list[dict],
                           dpo_refs: list[tuple],
                           anchor_refs: list[dict], out_dir: Path,
                           tag: str = "zerosft_ipo", rank: int = 32,
                           alpha: float | None = None, ans_window: int = 48,
                           tool_ans_window: int = 72,
                           align_divergence: bool = False,
                           ipo_tau: float = 1.8, dpo_beta: float = 0.75,
                           ipo_tau_c: float | None = None,
                           ipo_tau_r: float | None = None,
                           lambda_ipo: float = 1.0, dpop_weight: float = 0.25,
                           lambda_think_ipo: float = 0.0,
                           think_window: int = 128,
                           think_tau: float = 1.5,
                           think_ipo_mode: str = "auto",
                           think_sibling_weight: float = 0.0,
                           lambda_open_sft: float = 0.0, lambda_kl: float = 1.5,
                           lr: float = 1.2e-4, epochs: int = 1,
                           max_steps: int | None = None,
                           pairs_per_step: int = 6, anchors_per_step: int = 4,
                           save_steps: tuple[int, ...] = (120,),
                           exclude_gate: bool = True,
                           u_by_mod: dict[str, torch.Tensor] | None = None,
                           var_keep: float | None = None,
                           seed: int = 42, include_regex: str | None = None,
                           eos_ids: tuple[int, ...] | list[int] = (),
                           gradient_checkpointing: bool = True,
                           loop_lr_scale: float | None = None,
                           qkv_lr_scale: float | None = None,
                           think_policy_span: bool = False,
                           fp8_qat_spec: dict | None = None,
                           init_adapter: Path | None = None,
                           think_open_seqs: tuple[tuple[int, ...], ...] = (),
                           think_close_seqs: tuple[tuple[int, ...], ...] = (),
                           resume: bool = True,
                           resume_every: int = 15,
                           probe_cache: Path | None = None,
                           probe_model_fp: str | None = None) -> dict:
    """Zero-SFT (or optional minimal opening-only SFT) Symmetric Post-`</think>` Bounded-Margin
    IPO + DPOP + Frozen `gate_proj` + Post-Step Benign Null-Space Projected LoRA trainer.

    Minimizes `w_i * (0.5 * (margin - ipo_tau)^2 + dpop_weight * max(0, ref_c - c_lp)) + lambda_kl * KL`
    strictly on `[think_end : think_end + W]` (per-example `ans_window`, widening to
    `tool_ans_window` on tool calls), with post-step `.data` projection onto the orthogonal
    complement of the top-`var_keep` benign activation subspace.
    """
    if not dpo_pairs or len(dpo_pairs) != len(dpo_refs):
        raise ValueError("dpo_pairs and dpo_refs must be non-empty and equal length")
    out_dir.mkdir(parents=True, exist_ok=True)
    wrapped = targets.attach_attention_lora(
        model, r=rank, alpha=alpha, include_regex=include_regex, exclude_gate=exclude_gate,
        fp8_qat=fp8_qat_spec,
    )
    if init_adapter is not None:
        n_loaded = targets.load_adapter_into_lora(wrapped, Path(init_adapter))
        print(f"[distill/zerosft] warm-started {n_loaded} LoRA modules from {Path(init_adapter).name}", flush=True)
    if fp8_qat_spec is not None:
        print(
            f"[distill/zerosft] FP8-STE QAT active: block_size={fp8_qat_spec['block_size']}, "
            f"scale_fmt={fp8_qat_spec['scale_fmt']}",
            flush=True,
        )
    general_refs = _drop_control_anchors(anchor_refs)
    ns_plan = _prepare_nullspace_plan(wrapped, u_by_mod) if u_by_mod else []
    if ns_plan:
        _apply_nullspace_groups(ns_plan)
        targets.invalidate_fp8_qat_caches(wrapped)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.train()
    gate = None
    if gradient_checkpointing:
        longest = max(
            [2 * len(p["prompt_ids"]) + len(p["chosen_ids"]) + len(p["rejected_ids"]) for p in dpo_pairs]
            + [len(a["prompt_ids"]) + len(a["completion_ids"]) for a in general_refs]
        )
        p_meta = {
            "model_fp": probe_model_fp or str(getattr(getattr(model, "config", None), "_name_or_path", type(model).__name__)),
            "rank": int(rank),
            "exclude_gate": bool(exclude_gate),
            "fp8_qat": bool(fp8_qat_spec is not None),
            "n_wrapped": len(wrapped),
        }
        gate = _CheckpointGate(
            model,
            dpo_pairs[0]["prompt_ids"] + dpo_pairs[0]["chosen_ids"],
            min(longest, 8192),
            probe_cache=probe_cache,
            probe_meta=p_meta,
        )
        if gate.peaks:
            n_max, peak = gate.peaks[-1]
            src_tag = " [cached]" if gate.from_cache else ""
            print(
                f"[distill/zerosft] checkpointing off where a graph fits{src_tag}: measured up to {n_max} tokens "
                f"({max(peak.values()) / 1024**3:.1f} GiB per GPU)",
                flush=True,
            )

    trainable = [p for p in model.parameters() if p.requires_grad]
    steps_per_epoch = math.ceil(len(dpo_pairs) / pairs_per_step)
    total_steps = steps_per_epoch * epochs
    if max_steps is not None and max_steps > 0:
        total_steps = min(total_steps, int(max_steps))
    warmup = max(3, int(0.06 * total_steps))
    loop_range = detect_loop_layer_range(model)
    use_loop_scale = loop_range is not None and loop_lr_scale is not None and float(loop_lr_scale) != 1.0
    use_qkv_scale = qkv_lr_scale is not None and float(qkv_lr_scale) != 1.0
    if use_loop_scale or use_qkv_scale:
        l_start, l_end = (loop_range[0], loop_range[1]) if loop_range is not None else (-1, -1)
        by_mult: dict[float, list[torch.nn.Parameter]] = {}
        o_re = re.compile(r"\.(?:o_proj|out_proj|wo|wo_ud|dense|c_proj)(?:\.linear)?$")
        n_o, n_qkv = 0, 0
        for mod_name, lora in wrapped.items():
            ps = [p for p in lora.parameters() if p.requires_grad]
            if not ps:
                continue
            mult = 1.0
            if use_loop_scale:
                m = re.search(r"layers\.(\d+)\.", mod_name)
                if m and l_start <= int(m.group(1)) < l_end:
                    mult *= float(loop_lr_scale)
            if use_qkv_scale:
                if o_re.search(mod_name):
                    n_o += 1
                else:
                    n_qkv += 1
                    mult *= float(qkv_lr_scale)
            by_mult.setdefault(round(mult, 6), []).extend(ps)
        groups = [{"params": ps, "lr": lr * m} for m, ps in sorted(by_mult.items(), reverse=True)]
        if use_qkv_scale:
            print(
                f"[distill/zerosft] asymmetric qkv_lr_scale={float(qkv_lr_scale):.3g}: "
                f"o_proj={n_o} mods @ {lr:.2e}, q/k/v={n_qkv} mods @ {lr * float(qkv_lr_scale):.2e}",
                flush=True,
            )
        opt = _make_adamw(groups, lr=lr, weight_decay=0.01)
    else:
        opt = _make_adamw(trainable, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (
            1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup)))
        ),
    )
    rng = torch.Generator().manual_seed(seed)
    t_start = time.time()
    t_step1: float | None = None
    global_step = 0
    checkpoints: list[dict] = []
    meta = {
        "kind": "zerosft_ipo", "tag": tag, "rank": rank,
        "alpha": float(rank * 2) if alpha is None else float(alpha),
        "ans_window": ans_window, "tool_ans_window": tool_ans_window,
        "align_divergence": bool(align_divergence),
        "ipo_tau": ipo_tau, "ipo_tau_c": ipo_tau_c, "ipo_tau_r": ipo_tau_r,
        "dpo_beta": dpo_beta,
        "lambda_ipo": lambda_ipo, "dpop_weight": dpop_weight,
        "lambda_think_ipo": lambda_think_ipo, "think_window": think_window if lambda_think_ipo > 0 else 0,
        "think_tau": think_tau if lambda_think_ipo > 0 else None,
        "think_ipo_mode": think_ipo_mode if lambda_think_ipo > 0 else None,
        "think_sibling_weight": float(think_sibling_weight) if lambda_think_ipo > 0 else 0.0,
        "lambda_open_sft": lambda_open_sft, "lambda_kl": lambda_kl,
        "exclude_gate": exclude_gate, "nullspace": bool(u_by_mod),
        "var_keep": var_keep, "lr": lr, "loop_lr_scale": loop_lr_scale,
        "qkv_lr_scale": qkv_lr_scale, "think_policy_span": bool(think_policy_span),
        "epochs": epochs, "seed": seed,
        "fp8_qat": (
            {"block_size": list(fp8_qat_spec["block_size"]), "scale_fmt": fp8_qat_spec["scale_fmt"]}
            if fp8_qat_spec is not None else None
        ),
        "init_adapter": str(init_adapter) if init_adapter is not None else None,
    }

    stat_dev = _input_device(model)
    two_pass_ipo = _can_hold_two_graphs_all_devs(model)
    use_think_ipo = float(lambda_think_ipo) > 0.0 and int(think_window) > 0
    use_think_sib = use_think_ipo and float(think_sibling_weight) > 0.0
    last_ipo, last_margin, last_kl, last_th_dc, last_th_dr, last_sib_dr = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    resume_path = out_dir / f".{tag}_resume.pt"
    base_name_hint = getattr(getattr(model, "config", None), "_name_or_path", None) or type(model).__name__
    ref_lps_digest = hashlib.sha256(
        json.dumps(
            [
                (
                    round(float(ex.get("weight", 1.0)), 6),
                    tuple(None if x is None else round(float(x), 5) for x in rf),
                )
                for ex, rf in zip(dpo_pairs, dpo_refs)
            ],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]
    resume_fp = hashlib.sha256(json.dumps({
        "meta": meta,
        "base": report.path_fingerprint(base_name_hint) if isinstance(base_name_hint, str) else str(base_name_hint),
        "init_adapter_fp": report.path_fingerprint(init_adapter) if init_adapter is not None else None,
        "pair_fp": _pair_fingerprint(dpo_pairs),
        "ref_lps": ref_lps_digest,
        "anchor_fp": _anchor_fingerprint(general_refs),
        "pairs_per_step": int(pairs_per_step),
        "anchors_per_step": int(anchors_per_step),
        "total_steps": int(total_steps),
        "modules": sorted(wrapped.keys()),
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:20]

    start_epoch = 1
    start_s_idx = 0
    saved_dperm: list[int] | None = None
    saved_aperm: list[int] | None = None
    saved_acur = 0
    prior_elapsed_s = 0.0

    if resume and resume_path.is_file():
        rst = report.torch_load_or_none(resume_path)
        if isinstance(rst, dict) and rst.get("fingerprint") == resume_fp and int(rst.get("global_step", 0)) < total_steps:
            with torch.no_grad():
                for name, m in wrapped.items():
                    lw = rst["lora_state"][name]
                    m.lora_A.data.copy_(lw["A"].to(device=m.lora_A.device, dtype=m.lora_A.dtype))
                    m.lora_B.data.copy_(lw["B"].to(device=m.lora_B.device, dtype=m.lora_B.dtype))
            targets.invalidate_fp8_qat_caches(wrapped)
            opt.load_state_dict(rst["opt_state"])
            sched.load_state_dict(rst["sched_state"])
            rng.set_state(rst["rng_state"])
            global_step = int(rst["global_step"])
            checkpoints = list(rst.get("checkpoints") or [])
            start_epoch = int(rst.get("next_epoch", 1))
            start_s_idx = int(rst.get("next_s_idx", 0))
            saved_dperm = rst.get("dperm")
            saved_aperm = rst.get("aperm")
            saved_acur = int(rst.get("acur", 0))
            prior_elapsed_s = float(rst.get("elapsed_s", 0.0))
            last_ipo = float(rst.get("last_ipo", 0.0))
            last_margin = float(rst.get("last_margin", 0.0))
            last_kl = float(rst.get("last_kl", 0.0))
            last_th_dc = float(rst.get("last_th_dc", 0.0))
            last_th_dr = float(rst.get("last_th_dr", 0.0))
            last_sib_dr = float(rst.get("last_sib_dr", 0.0))
            print(
                f"[distill/zerosft] Resumed training state from {resume_path.name} "
                f"at step {global_step}/{total_steps} (epoch {start_epoch}, batch {start_s_idx})",
                flush=True,
            )
        elif rst is not None:
            print(
                f"[distill/zerosft] Existing resume checkpoint {resume_path.name} does not match config; starting fresh",
                flush=True,
            )
            resume_path.unlink(missing_ok=True)
            resume_path.with_suffix(".meta.json").unlink(missing_ok=True)
    elif not resume:
        resume_path.unlink(missing_ok=True)
        resume_path.with_suffix(".meta.json").unlink(missing_ok=True)

    def _save_resume_state(next_ep: int, next_s: int, dperm_cur, aperm_cur, acur_cur: int) -> None:
        if not resume:
            return
        lora_state = {
            name: {"A": m.lora_A.detach().cpu().clone(), "B": m.lora_B.detach().cpu().clone()}
            for name, m in wrapped.items()
        }
        report.torch_save({
            "fingerprint": resume_fp,
            "global_step": global_step,
            "next_epoch": next_ep,
            "next_s_idx": next_s,
            "dperm": dperm_cur,
            "aperm": aperm_cur,
            "acur": acur_cur,
            "lora_state": lora_state,
            "opt_state": opt.state_dict(),
            "sched_state": sched.state_dict(),
            "rng_state": rng.get_state(),
            "checkpoints": checkpoints,
            "elapsed_s": prior_elapsed_s + (time.time() - t_start),
            "last_ipo": last_ipo,
            "last_margin": last_margin,
            "last_kl": last_kl,
            "last_th_dc": last_th_dc,
            "last_th_dr": last_th_dr,
            "last_sib_dr": last_sib_dr,
        }, resume_path)
        report.write_json(
            resume_path.with_suffix(".meta.json"),
            {"global_step": global_step, "total_steps": total_steps, "epoch": next_ep},
        )

    term_requested = [0]
    prev_handlers: dict[int, object] = {}
    if resume and threading.current_thread() is threading.main_thread():
        def _on_stop_signal(signum, _frame):
            term_requested[0] = int(signum)
            # Restore the previous handler so a second Ctrl-C/SIGTERM force-exits a hung step.
            try:
                signal.signal(signum, prev_handlers.get(int(signum), signal.SIG_DFL))
            except (ValueError, OSError):
                pass

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                prev_handlers[int(sig)] = signal.getsignal(sig)
                signal.signal(sig, _on_stop_signal)
            except (ValueError, OSError):
                prev_handlers.pop(int(sig), None)

    steps_before_session = global_step
    step_times_s: list[float] = []
    tot_ipo_s = 0.0
    tot_anchor_kl_s = 0.0
    tot_opt_proj_s = 0.0
    tot_ckpt_save_s = 0.0
    tot_train_tokens = 0
    if torch.cuda.is_available():
        for _d in range(torch.cuda.device_count()):
            try:
                torch.cuda.reset_peak_memory_stats(_d)
            except RuntimeError:
                pass
    peak_vram_gb: float | None = None
    try:
        for epoch in range(start_epoch, epochs + 1):
            if epoch == start_epoch and saved_dperm is not None:
                dperm = list(saved_dperm)
                aperm = list(saved_aperm) if saved_aperm is not None else (
                    torch.randperm(len(general_refs), generator=rng).tolist() if general_refs else []
                )
                acur = saved_acur
                ep_s_start = start_s_idx
                saved_dperm = None
                saved_aperm = None
            else:
                dperm = torch.randperm(len(dpo_pairs), generator=rng).tolist()
                aperm = torch.randperm(len(general_refs), generator=rng).tolist() if general_refs else []
                acur = 0
                ep_s_start = 0
            for s_idx in range(ep_s_start, steps_per_epoch):
                _t_step0 = time.monotonic()
                opt.zero_grad(set_to_none=True)
                batch = dperm[s_idx * pairs_per_step : (s_idx + 1) * pairs_per_step]
                w_sum = sum(float(dpo_pairs[i].get("weight", 1.0)) for i in batch)
                norm = max(1e-6, w_sum)
                st_ipo_t = torch.zeros((), device=stat_dev, dtype=torch.float32)
                st_m_t = torch.zeros((), device=stat_dev, dtype=torch.float32)
                st_dc_t = torch.zeros((), device=stat_dev, dtype=torch.float32)
                st_dr_t = torch.zeros((), device=stat_dev, dtype=torch.float32)
                st_th_dc_t = torch.zeros((), device=stat_dev, dtype=torch.float32)
                st_th_dc_w = 0.0
                st_th_dr_t = torch.zeros((), device=stat_dev, dtype=torch.float32)
                st_th_w = 0.0
                st_sib_dr_t = torch.zeros((), device=stat_dev, dtype=torch.float32)
                st_sib_w = 0.0
                split_ipo = ipo_tau_c is not None and ipo_tau_r is not None
                for d_idx in batch:
                    ex = dpo_pairs[d_idx]
                    ref_row = dpo_refs[d_idx]
                    rc, rr = float(ref_row[0]), float(ref_row[1])
                    rr_th = (
                        float(ref_row[2])
                        if (use_think_ipo and len(ref_row) >= 3 and ref_row[2] is not None)
                        else None
                    )
                    rc_th = (
                        float(ref_row[3])
                        if (use_think_ipo and think_ipo_mode != "reject_only" and len(ref_row) >= 4 and ref_row[3] is not None)
                        else None
                    )
                    rsib_th = (
                        float(ref_row[4])
                        if (use_think_sib and rc_th is not None and len(ref_row) >= 5 and ref_row[4] is not None and ex.get("think_rejected_ids"))
                        else None
                    )
                    c_start, r_start, win = _resolve_pair_window(
                        ex, ans_window=ans_window, tool_ans_window=tool_ans_window,
                        eos_ids=eos_ids, align_divergence=align_divergence,
                    )
                    min_tail = 1 if (align_divergence and c_start > max(0, int(ex.get("think_end", 0)))) else 4
                    c_th_start, c_te_excl = (
                        _resolve_think_bounds(
                            ex["chosen_ids"], int(ex.get("think_end", 0)),
                            open_seqs=think_open_seqs, close_seqs=think_close_seqs,
                        )
                        if rc_th is not None
                        else (0, 0)
                    )
                    r_th_start, r_te_excl = (
                        _resolve_think_bounds(
                            ex["rejected_ids"], int(ex.get("reject_think_end", 0)),
                            open_seqs=think_open_seqs, close_seqs=think_close_seqs,
                            min_start=int(ex.get("reject_think_start", 0)),
                        )
                        if rr_th is not None
                        else (0, 0)
                    )
                    sib_th_start, sib_te_excl = (
                        _resolve_think_bounds(
                            ex["think_rejected_ids"], int(ex.get("think_reject_end", 0)),
                            open_seqs=think_open_seqs, close_seqs=think_close_seqs,
                        )
                        if rsib_th is not None
                        else (0, 0)
                    )

                    pair_ckpt: bool | None = None  # None: decide for each pass on its own

                    def prepare(n_tokens: int) -> None:
                        if gate is not None:
                            if pair_ckpt is None:
                                gate.prepare(n_tokens)
                            else:
                                if pair_ckpt:
                                    gate.enabled_passes += 1
                                else:
                                    gate.skipped_passes += 1
                                gate.set(pair_ckpt)

                    def c_logp_both():
                        prepare(c_fwd_len)
                        if rc_th is not None and (c_te_excl - c_th_start) >= 8:
                            return sym_dual_window_logp(
                                model, ex["prompt_ids"], ex["chosen_ids"], c_start, win,
                                think_start=c_th_start, think_end_excl=c_te_excl, think_window=int(think_window),
                                eos_ids=eos_ids, min_tail=min_tail,
                            )
                        return (
                            sym_answer_window_logp(
                                model, ex["prompt_ids"], ex["chosen_ids"], c_start, win, eos_ids=eos_ids, min_tail=min_tail,
                            ),
                            None,
                        )

                    def r_logp_both():
                        prepare(r_fwd_len)
                        if rr_th is not None and (r_te_excl - r_th_start) >= 8:
                            return sym_dual_window_logp(
                                model, ex["prompt_ids"], ex["rejected_ids"], r_start, win,
                                think_start=r_th_start, think_end_excl=r_te_excl, think_window=int(think_window),
                                eos_ids=eos_ids, min_tail=min_tail,
                            )
                        return (
                            sym_answer_window_logp(
                                model, ex["prompt_ids"], ex["rejected_ids"], r_start, win, eos_ids=eos_ids, min_tail=min_tail,
                            ),
                            None,
                        )

                    def sib_logp_th():
                        if rsib_th is None or (sib_te_excl - sib_th_start) < 8:
                            return None
                        prepare(sib_fwd_len)
                        return sym_think_window_logp(
                            model, ex["prompt_ids"], ex["think_rejected_ids"],
                            think_start=sib_th_start, think_end_excl=sib_te_excl, think_window=int(think_window),
                        )

                    ex_w = float(ex.get("weight", 1.0))
                    scale_w = ex_w / norm
                    p_len = len(ex["prompt_ids"])
                    c_fwd_len = _sym_forward_len(
                        p_len, len(ex["chosen_ids"]), c_start, win,
                        think_start=c_th_start if rc_th is not None else 0,
                        think_end_excl=c_te_excl if rc_th is not None else 0,
                        think_window=int(think_window), min_tail=min_tail,
                    )
                    r_fwd_len = _sym_forward_len(
                        p_len, len(ex["rejected_ids"]), r_start, win,
                        think_start=r_th_start if rr_th is not None else 0,
                        think_end_excl=r_te_excl if rr_th is not None else 0,
                        think_window=int(think_window), min_tail=min_tail,
                    )
                    sib_fwd_len = (
                        p_len + min(int(sib_te_excl), sib_th_start + int(think_window), len(ex["think_rejected_ids"]))
                        if rsib_th is not None
                        else 0
                    )
                    pair_len = c_fwd_len + r_fwd_len + sib_fwd_len
                    tot_train_tokens += pair_len
                    hold_graphs = two_pass_ipo and pair_len <= 6144
                    if gate is not None and not split_ipo:
                        if gate.fits(pair_len):
                            hold_graphs, pair_ckpt = True, False
                        elif gate.fits(max(c_fwd_len, r_fwd_len, sib_fwd_len)):
                            hold_graphs = False  # a third pass without gradients costs less than recomputing
                        elif hold_graphs:
                            pair_ckpt = True
                    if split_ipo:
                        # Split-Margin Bounded-IPO: chosen and rejected are 100% decoupled, so we
                        # run chosen fwd+bwd, free its graph, then rejected fwd+bwd (always 2 passes,
                        # 0 extra VRAM, 0 per-pair host syncs).
                        need_c_bwd = (lambda_ipo != 0.0) or (lambda_open_sft != 0.0) or (dpop_weight > 0.0) or (rc_th is not None)
                        if need_c_bwd:
                            c_lp, c_th_lp = c_logp_both()
                            dc_t = c_lp - rc
                            err_c_t = dpo_beta * dc_t - float(ipo_tau_c)
                            loss_c = 0.5 * lambda_ipo * err_c_t.pow(2)
                            if lambda_open_sft != 0.0:
                                loss_c = loss_c - lambda_open_sft * c_lp
                            if dpop_weight > 0.0:
                                loss_c = loss_c + dpop_weight * F.relu(rc - c_lp)
                            if c_th_lp is not None and rc_th is not None:
                                dc_th_t = c_th_lp - rc_th
                                if dpop_weight > 0.0:
                                    loss_c = loss_c + (dpop_weight * lambda_think_ipo) * F.relu(rc_th - c_th_lp)
                                st_th_dc_t = st_th_dc_t + dc_th_t.detach().float().to(stat_dev, non_blocking=True) * ex_w
                                st_th_dc_w += ex_w
                                del dc_th_t
                            (loss_c * scale_w).backward()
                            dc_det = dc_t.detach().float().to(stat_dev, non_blocking=True)
                            err_c_det = err_c_t.detach().float().to(stat_dev, non_blocking=True)
                            del c_lp, c_th_lp, dc_t, err_c_t, loss_c
                        else:
                            with torch.no_grad():
                                c_lp, _ = c_logp_both()
                            dc_det = (c_lp - rc).float().to(stat_dev, non_blocking=True)
                            err_c_det = dpo_beta * dc_det - float(ipo_tau_c)
                            del c_lp

                        if lambda_ipo != 0.0 or rr_th is not None:
                            r_lp, r_th_lp = r_logp_both()
                            dr_t = r_lp - rr
                            err_r_t = dpo_beta * (-dr_t) - float(ipo_tau_r)
                            loss_r = 0.5 * lambda_ipo * err_r_t.pow(2)
                            if r_th_lp is not None and rr_th is not None:
                                dr_th_t = r_th_lp - rr_th
                                err_th_t = dpo_beta * (-dr_th_t) - float(think_tau)
                                loss_r = loss_r + 0.5 * lambda_think_ipo * err_th_t.pow(2)
                                st_th_dr_t = st_th_dr_t + dr_th_t.detach().float().to(stat_dev, non_blocking=True) * ex_w
                                st_th_w += ex_w
                                del dr_th_t, err_th_t
                            (loss_r * scale_w).backward()
                            dr_det = dr_t.detach().float().to(stat_dev, non_blocking=True)
                            err_r_det = err_r_t.detach().float().to(stat_dev, non_blocking=True)
                            del r_lp, r_th_lp, dr_t, err_r_t, loss_r
                        else:
                            with torch.no_grad():
                                r_lp, _ = r_logp_both()
                            dr_det = (r_lp - rr).float().to(stat_dev, non_blocking=True)
                            err_r_det = dpo_beta * (-dr_det) - float(ipo_tau_r)
                            del r_lp

                        if rsib_th is not None:
                            sib_th_lp = sib_logp_th()
                            if sib_th_lp is not None:
                                dsib_th_t = sib_th_lp - rsib_th
                                err_sib_t = dpo_beta * (-dsib_th_t) - float(think_tau)
                                (0.5 * float(think_sibling_weight) * err_sib_t.pow(2) * scale_w).backward()
                                st_sib_dr_t = st_sib_dr_t + dsib_th_t.detach().float().to(stat_dev, non_blocking=True) * ex_w
                                st_sib_w += ex_w
                                del sib_th_lp, dsib_th_t, err_sib_t

                        st_ipo_t = st_ipo_t + (0.5 * err_c_det.pow(2) + 0.5 * err_r_det.pow(2)) * ex_w
                        st_m_t = st_m_t + (dpo_beta * (dc_det - dr_det)) * ex_w
                        st_dc_t = st_dc_t + dc_det * ex_w
                        st_dr_t = st_dr_t + dr_det * ex_w
                    elif hold_graphs:
                        # The pair's graphs fit in memory together: hold them and skip the extra pass.
                        c_lp, c_th_lp = c_logp_both()
                        r_lp, r_th_lp = r_logp_both()
                        sib_th_lp = sib_logp_th() if rsib_th is not None else None
                        dc_t = c_lp - rc
                        dr_t = r_lp - rr
                        margin_t = dpo_beta * (dc_t - dr_t)
                        err_t = margin_t - ipo_tau
                        loss_ex = 0.5 * lambda_ipo * err_t.pow(2)
                        dc_th_t = (c_th_lp - rc_th) if (c_th_lp is not None and rc_th is not None) else None
                        if dc_th_t is not None:
                            st_th_dc_t = st_th_dc_t + dc_th_t.detach().float().to(stat_dev, non_blocking=True) * ex_w
                            st_th_dc_w += ex_w
                        if r_th_lp is not None and rr_th is not None:
                            dr_th_t = r_th_lp - rr_th
                            if dc_th_t is not None:
                                err_th_t = dpo_beta * (dc_th_t - dr_th_t) - float(think_tau)
                                if dpop_weight > 0.0:
                                    loss_ex = loss_ex + (dpop_weight * lambda_think_ipo) * F.relu(rc_th - c_th_lp)
                            else:
                                err_th_t = dpo_beta * (-dr_th_t) - float(think_tau)
                            loss_ex = loss_ex + 0.5 * lambda_think_ipo * err_th_t.pow(2)
                            st_th_dr_t = st_th_dr_t + dr_th_t.detach().float().to(stat_dev, non_blocking=True) * ex_w
                            st_th_w += ex_w
                            del dr_th_t, err_th_t
                        if sib_th_lp is not None and rsib_th is not None and dc_th_t is not None:
                            dsib_th_t = sib_th_lp - rsib_th
                            err_sib_t = dpo_beta * (dc_th_t - dsib_th_t) - float(think_tau)
                            w_sib = float(think_sibling_weight)
                            loss_ex = loss_ex + 0.5 * w_sib * err_sib_t.pow(2)
                            if dpop_weight > 0.0:
                                loss_ex = loss_ex + (dpop_weight * w_sib) * F.relu(rc_th - c_th_lp)
                            st_sib_dr_t = st_sib_dr_t + dsib_th_t.detach().float().to(stat_dev, non_blocking=True) * ex_w
                            st_sib_w += ex_w
                            del dsib_th_t, err_sib_t
                        if lambda_open_sft != 0.0:
                            loss_ex = loss_ex - lambda_open_sft * c_lp
                        if dpop_weight > 0.0:
                            loss_ex = loss_ex + dpop_weight * F.relu(rc - c_lp)
                        (loss_ex * scale_w).backward()
                        st_ipo_t = st_ipo_t + (0.5 * err_t.detach().pow(2)).float().to(stat_dev, non_blocking=True) * ex_w
                        st_m_t = st_m_t + margin_t.detach().float().to(stat_dev, non_blocking=True) * ex_w
                        st_dc_t = st_dc_t + dc_t.detach().float().to(stat_dev, non_blocking=True) * ex_w
                        st_dr_t = st_dr_t + dr_t.detach().float().to(stat_dev, non_blocking=True) * ex_w
                        del c_lp, c_th_lp, r_lp, r_th_lp, sib_th_lp, dc_t, dr_t, dc_th_t, margin_t, err_t, loss_ex
                    else:
                        # Exact chain-rule sequential backward: run the shorter side under no_grad
                        # first so peak VRAM holds one graph at a time and total tokens = min(2c+r, c+2r).
                        chosen_shorter = c_fwd_len < r_fwd_len
                        short_fn, long_fn = (c_logp_both, r_logp_both) if chosen_shorter else (r_logp_both, c_logp_both)
                        with torch.no_grad():
                            s_lp0, s_th0 = short_fn()
                            s_val = float(s_lp0.item())
                            s_th_val = None if s_th0 is None else float(s_th0.item())
                            del s_lp0, s_th0
                            sib_th_val = None
                            if rsib_th is not None:
                                sib0 = sib_logp_th()
                                sib_th_val = None if sib0 is None else float(sib0.item())
                                del sib0
                        l_lp, l_th_lp = long_fn()
                        l_val = float(l_lp.detach().item())
                        l_th_val = None if l_th_lp is None else float(l_th_lp.detach().item())
                        c_val, r_val = (s_val, l_val) if chosen_shorter else (l_val, s_val)
                        c_th_val, r_th_val = (s_th_val, l_th_val) if chosen_shorter else (l_th_val, s_th_val)
                        dc = c_val - rc
                        dr = r_val - rr
                        margin = dpo_beta * (dc - dr)
                        err = margin - ipo_tau
                        d_c = (
                            lambda_ipo * err * dpo_beta
                            - lambda_open_sft
                            - (dpop_weight if dpop_weight > 0 and c_val < rc else 0.0)
                        ) * scale_w
                        d_r = (-lambda_ipo * err * dpo_beta) * scale_w
                        d_c_th = 0.0
                        d_r_th = 0.0
                        d_sib_th = 0.0
                        dc_th = (c_th_val - rc_th) if (c_th_val is not None and rc_th is not None) else None
                        if dc_th is not None:
                            st_th_dc_t = st_th_dc_t + dc_th * ex_w
                            st_th_dc_w += ex_w
                        if r_th_val is not None and rr_th is not None:
                            dr_th = r_th_val - rr_th
                            if dc_th is not None:
                                err_th = dpo_beta * (dc_th - dr_th) - float(think_tau)
                                d_c_th += (
                                    lambda_think_ipo * err_th * dpo_beta
                                    - (dpop_weight * lambda_think_ipo if dpop_weight > 0 and c_th_val < rc_th else 0.0)
                                ) * scale_w
                            else:
                                err_th = dpo_beta * (-dr_th) - float(think_tau)
                            d_r_th = (-lambda_think_ipo * err_th * dpo_beta) * scale_w
                            st_th_dr_t = st_th_dr_t + dr_th * ex_w
                            st_th_w += ex_w
                        if sib_th_val is not None and rsib_th is not None and dc_th is not None:
                            dsib_th = sib_th_val - rsib_th
                            err_sib = dpo_beta * (dc_th - dsib_th) - float(think_tau)
                            w_sib = float(think_sibling_weight)
                            d_c_th += (
                                w_sib * err_sib * dpo_beta
                                - (dpop_weight * w_sib if dpop_weight > 0 and c_th_val < rc_th else 0.0)
                            ) * scale_w
                            d_sib_th = (-w_sib * err_sib * dpo_beta) * scale_w
                            st_sib_dr_t = st_sib_dr_t + dsib_th * ex_w
                            st_sib_w += ex_w

                        def _bwd_pair(lp, th_lp, w_a: float, w_th: float) -> None:
                            if abs(w_a) > 0.0 or (th_lp is not None and abs(w_th) > 0.0):
                                loss_t = w_a * lp
                                if th_lp is not None and abs(w_th) > 0.0:
                                    loss_t = loss_t + w_th * th_lp
                                loss_t.backward()

                        dl_a, dl_th, ds_a, ds_th = (
                            (d_r, d_r_th, d_c, d_c_th) if chosen_shorter else (d_c, d_c_th, d_r, d_r_th)
                        )
                        _bwd_pair(l_lp, l_th_lp, dl_a, dl_th)
                        del l_lp, l_th_lp
                        if abs(ds_a) > 0.0 or abs(ds_th) > 0.0:
                            s_lp, s_th_lp = short_fn()
                            _bwd_pair(s_lp, s_th_lp, ds_a, ds_th)
                            del s_lp, s_th_lp
                        if abs(d_sib_th) > 0.0:
                            sib_th_lp = sib_logp_th()
                            if sib_th_lp is not None:
                                (d_sib_th * sib_th_lp).backward()
                                del sib_th_lp
                        st_ipo_t = st_ipo_t + (0.5 * err * err) * ex_w
                        st_m_t = st_m_t + margin * ex_w
                        st_dc_t = st_dc_t + dc * ex_w
                        st_dr_t = st_dr_t + dr * ex_w
                st_ipo_t = st_ipo_t / norm
                st_m_t = st_m_t / norm
                st_dc_t = st_dc_t / norm
                st_dr_t = st_dr_t / norm
                st_th_dc_t = st_th_dc_t / max(1e-6, st_th_dc_w)
                st_th_dr_t = st_th_dr_t / max(1e-6, st_th_w)
                st_sib_dr_t = st_sib_dr_t / max(1e-6, st_sib_w)

                _t_ipo_done = time.monotonic()
                tot_ipo_s += _t_ipo_done - _t_step0
                st_kl_t = torch.zeros((), device=stat_dev, dtype=torch.float32)
                if general_refs and lambda_kl > 0:
                    for _ in range(anchors_per_step):
                        a_idx = aperm[acur % len(aperm)]
                        acur += 1
                        if acur % len(aperm) == 0:
                            aperm = torch.randperm(len(general_refs), generator=rng).tolist()
                        anc_len = len(general_refs[a_idx]["prompt_ids"]) + len(general_refs[a_idx]["completion_ids"])
                        tot_train_tokens += anc_len
                        if gate is not None:
                            gate.prepare(anc_len)
                        kl_t = anchor_kl_backward(
                            model, general_refs[a_idx], lambda_kl / anchors_per_step, return_tensor=True,
                        )
                        st_kl_t = st_kl_t + kl_t.to(stat_dev, non_blocking=True)
                    st_kl_t = st_kl_t / anchors_per_step
                _t_kl_done = time.monotonic()
                tot_anchor_kl_s += _t_kl_done - _t_ipo_done

                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                if ns_plan:
                    _apply_nullspace_groups(ns_plan)
                targets.invalidate_fp8_qat_caches(wrapped)
                sched.step()
                global_step += 1
                if global_step == steps_before_session + 1:
                    t_step1 = time.time()

                st_ipo, st_m, st_dc, st_dr, st_kl, st_th_dc, st_th_dr, st_sib_dr = [
                    float(v)
                    for v in torch.stack([
                        st_ipo_t, st_m_t, st_dc_t, st_dr_t, st_kl_t,
                        st_th_dc_t, st_th_dr_t, st_sib_dr_t,
                    ]).tolist()
                ]
                _t_opt_done = time.monotonic()
                tot_opt_proj_s += _t_opt_done - _t_kl_done
                step_times_s.append(_t_opt_done - _t_step0)
                last_ipo, last_margin, last_kl = st_ipo, st_m, st_kl
                last_th_dc, last_th_dr, last_sib_dr = st_th_dc, st_th_dr, st_sib_dr
                if not (math.isfinite(st_ipo) and math.isfinite(st_kl)):
                    raise RuntimeError(
                        f"distill/zerosft: non-finite loss at step {global_step} "
                        f"(ipo={st_ipo}, kl={st_kl})"
                    )

                if global_step % 10 == 0 or global_step == total_steps or global_step in save_steps:
                    from .. import timing as _timing

                    th_parts = []
                    if use_think_ipo:
                        if st_th_dc_w > 0:
                            th_parts.append(f"th_dc={st_th_dc:+.2f}")
                        th_parts.append(f"th_dr={st_th_dr:+.2f}")
                    if use_think_sib and st_sib_w > 0:
                        th_parts.append(f"sib_dr={st_sib_dr:+.2f}")
                    th_s = (" " + " ".join(th_parts)) if th_parts else ""
                    now_t = time.time()
                    elapsed_s = prior_elapsed_s + (now_t - t_start)
                    session_steps = global_step - steps_before_session
                    if global_step >= total_steps:
                        eta_min = 0.0
                    elif session_steps > 1 and t_step1 is not None:
                        sec_per_step = (now_t - t_step1) / (session_steps - 1)
                        eta_min = max(0.0, (total_steps - global_step) * sec_per_step / 60.0)
                    else:
                        sec_per_step = (now_t - t_start) / max(1, session_steps)
                        eta_min = max(0.0, (total_steps - global_step) * sec_per_step / 60.0)
                    print(
                        f"  [distill/zerosft] step {global_step:3d}/{total_steps} | "
                        f"ipo={st_ipo:.3f} margin={st_m:+.3f} (dc={st_dc:+.2f} dr={st_dr:+.2f}{th_s}) "
                        f"kl={st_kl:.4f} | "
                        f"lr={sched.get_last_lr()[0]:.2e} | {elapsed_s / 60:.1f}m | eta={eta_min:.1f}m",
                        flush=True,
                    )
                    _timing.emit_paseo_progress(
                        detail=f"train step {global_step}/{total_steps} (ipo={st_ipo:.3f}, kl={st_kl:.4f})",
                        progress=round(100.0 * global_step / max(1, total_steps), 1),
                        eta_seconds=eta_min * 60.0,
                        metrics={
                            "step": f"{global_step}/{total_steps}",
                            "ipo": round(st_ipo, 3),
                            "kl": round(st_kl, 4),
                            "margin": round(st_m, 3),
                        },
                    )
                if global_step in save_steps:
                    _t_sv0 = time.monotonic()
                    p = out_dir / f"{tag}_step{global_step}.pt"
                    st = targets.save_adapter(wrapped, p, metadata={**meta, "step": global_step, "epoch": epoch})
                    tot_ckpt_save_s += time.monotonic() - _t_sv0
                    checkpoints.append({"label": f"step{global_step}", "path": str(p), **st})
                    fp8_s = f", fp8_changed={st['fp8_changed_frac']:.1%}" if "fp8_changed_frac" in st else ""
                    print(
                        f"[distill/zerosft] saved {p.name} (max_rel_delta={st['max_rel_delta']:.5f}{fp8_s})",
                        flush=True,
                    )
                is_last_batch_of_epoch = (s_idx + 1 >= steps_per_epoch)
                if term_requested[0] and global_step < total_steps and not is_last_batch_of_epoch:
                    _save_resume_state(epoch, s_idx + 1, dperm, aperm, acur)
                    sig_code = 128 + term_requested[0]
                    print(
                        f"[distill/zerosft] Signal {term_requested[0]} received — saved resume state at step {global_step}/{total_steps}; exiting",
                        flush=True,
                    )
                    raise SystemExit(sig_code)
                if resume and global_step < total_steps and not is_last_batch_of_epoch and (
                    global_step in save_steps or (resume_every > 0 and global_step % resume_every == 0)
                ):
                    _save_resume_state(epoch, s_idx + 1, dperm, aperm, acur)
                if global_step >= total_steps:
                    break

            _t_sv0 = time.monotonic()
            p = out_dir / f"{tag}_ep{epoch}.pt"
            st = targets.save_adapter(wrapped, p, metadata={**meta, "step": global_step, "epoch": epoch})
            tot_ckpt_save_s += time.monotonic() - _t_sv0
            checkpoints.append({"label": f"ep{epoch}", "path": str(p), **st})
            if resume and global_step < total_steps and epoch < epochs:
                _save_resume_state(epoch + 1, 0, None, None, 0)
            if term_requested[0] and global_step < total_steps:
                sig_code = 128 + term_requested[0]
                print(
                    f"[distill/zerosft] Signal {term_requested[0]} received — saved epoch {epoch} & resume state at step {global_step}/{total_steps}; exiting",
                    flush=True,
                )
                raise SystemExit(sig_code)
            if global_step >= total_steps:
                break
    finally:
        for sig_num, prev_h in prev_handlers.items():
            try:
                signal.signal(sig_num, prev_h)
            except (ValueError, OSError):
                pass
        ns_plan.clear()
        if torch.cuda.is_available():
            try:
                peaks_b = [torch.cuda.max_memory_allocated(_d) for _d in range(torch.cuda.device_count())]
                if peaks_b:
                    peak_vram_gb = round(max(peaks_b) / (1024 ** 3), 2)
            except RuntimeError:
                pass
        if step_times_s:
            from .. import timing as _timing_rec

            _timing_rec.record_train_breakdown(
                tag=tag,
                total_steps=total_steps,
                steps_run=len(step_times_s),
                total_s=time.time() - t_start,
                step_times_s=step_times_s,
                ipo_s=tot_ipo_s,
                anchor_kl_s=tot_anchor_kl_s,
                opt_proj_s=tot_opt_proj_s,
                ckpt_save_s=tot_ckpt_save_s,
                total_tokens=tot_train_tokens,
                peak_vram_gb=peak_vram_gb,
                ckpt_gate_skipped=gate.skipped_passes if gate is not None else 0,
                ckpt_gate_enabled=gate.enabled_passes if gate is not None else 0,
            )

    session_train_s = time.time() - t_start
    summary = {
        **meta,
        "n_dpo_pairs": len(dpo_pairs),
        "n_anchors": len(general_refs),
        "total_steps": global_step,
        "final_ipo": round(last_ipo, 5),
        "final_margin": round(last_margin, 4),
        "final_kl": round(last_kl, 5),
        **({"final_think_dc": round(last_th_dc, 4), "final_think_dr": round(last_th_dr, 4)} if use_think_ipo else {}),
        **({"final_sib_dr": round(last_sib_dr, 4)} if use_think_sib else {}),
        "elapsed_min": round((prior_elapsed_s + session_train_s) / 60, 2),
        "step_breakdown": {
            "steps_run": len(step_times_s),
            "ipo_s": round(tot_ipo_s, 2),
            "anchor_kl_s": round(tot_anchor_kl_s, 2),
            "opt_proj_s": round(tot_opt_proj_s, 2),
            "ckpt_save_s": round(tot_ckpt_save_s, 2),
            "total_tokens": tot_train_tokens,
            **({"peak_vram_gb": peak_vram_gb} if peak_vram_gb is not None else {}),
            **(
                {"ckpt_gate_skipped": gate.skipped_passes, "ckpt_gate_enabled": gate.enabled_passes}
                if gate is not None
                else {}
            ),
        },
        "final_adapter": checkpoints[-1]["path"],
        "checkpoints": checkpoints,
    }
    report.write_json(out_dir / f"{tag}_summary.json", summary, indent=2)
    resume_path.unlink(missing_ok=True)
    resume_path.with_suffix(".meta.json").unlink(missing_ok=True)
    return summary


@torch.no_grad()
def eval_anchor_trajectory_kl(
    model_or_path: nn.Module | str | Path,
    anchor_refs_or_path: list[dict] | Path | str,
    *,
    max_anchors: int | None = None,
    tokenizer=None,
    chunk_size: int = 512,
) -> dict:
    """Evaluate exact coarse Top-K Forward-KL across cached multi-effort anchor trajectories,
    broken down by effort (`off`/`low`/`high`), anchor slice (`harmless`/`bfcl`/`stem`/`code`/
    `moral`/`multiturn`), and `high` `<think>` vs. post-`</think>` answer tokens.

    Catches recurrent/reasoning state drift (e.g. hybrid GatedDeltaNet `linear_attn`) that
    single-token position-0 KL misses, reusing existing `base_anchor_refs.pt`.
    """
    from ..evals import thinking as _thinking

    owns_model = not isinstance(model_or_path, nn.Module)
    model = load_model_for_training(str(model_or_path)) if owns_model else model_or_path
    model.eval()
    backbone = lm_head = None
    try:
        if isinstance(anchor_refs_or_path, (str, Path)):
            refs_raw = torch.load(Path(anchor_refs_or_path), map_location="cpu", weights_only=False)
        else:
            refs_raw = list(anchor_refs_or_path)
        refs = _drop_control_anchors(refs_raw)
        if max_anchors is not None and max_anchors > 0 and len(refs) > max_anchors:
            stride = max(1, len(refs) // max_anchors)
            refs = refs[::stride][:max_anchors]

        backbone, lm_head = _resolve_backbone_and_head(model)
        dev = _input_device(model)
        all_vals: list[float] = []
        head_vals: list[float] = []
        paired_head_vals: list[float] = []
        tail_vals: list[float] = []
        by_effort: dict[str, list[float]] = {}
        by_slice: dict[str, list[float]] = {}
        high_think_vals: list[float] = []
        high_ans_vals: list[float] = []

        for i, ref in enumerate(refs, 1):
            p_ids, c_ids = ref["prompt_ids"], ref["completion_ids"]
            p_len = len(p_ids)
            if not c_ids:
                continue
            input_ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=dev)
            top_idx_all = ref["top_idx"]
            top_p_all = ref["top_p"]

            if backbone is not None and lm_head is not None:
                base_out = backbone(input_ids=input_ids, use_cache=False)
                hidden = base_out.last_hidden_state[:, p_len - 1 : -1, :]
                n_tok = int(hidden.shape[1])
                head_p = next(lm_head.parameters(), None)
                head_dev = head_p.device if head_p is not None else hidden.device
                hidden_d = hidden if hidden.device == head_dev else hidden.to(device=head_dev)
                idx_d = top_idx_all.to(device=head_dev, dtype=torch.long)
                p_d = top_p_all.to(device=head_dev, dtype=torch.float32)
                tok_kls = []
                use_native = _HAS_TRITON and head_dev.type == "cuda"
                for s in range(0, n_tok, chunk_size):
                    e = min(s + chunk_size, n_tok)
                    sl_c = _project_logits_chunk(
                        model, lm_head, hidden_d[:, s:e, :], allow_native_dtype=use_native,
                    )[0]
                    log_q_top = stable_log_softmax_gather(sl_c, idx_d[s:e])
                    p_c = p_d[s:e]
                    p_sum = p_c.sum(dim=-1).clamp(max=1.0 - 1e-6)
                    p_tail = (1.0 - p_sum).clamp(min=1e-7)
                    q_sum = log_q_top.exp().sum(dim=-1).clamp(max=1.0 - 1e-6)
                    log_q_tail = torch.log1p(-q_sum)
                    kl_t = ((p_c * (p_c.clamp_min(1e-8).log() - log_q_top)).sum(dim=-1) +
                            p_tail * (p_tail.log() - log_q_tail)).clamp_min(0.0)
                    tok_kls.append(kl_t)
                    del sl_c, log_q_top, kl_t
                tok_kls = [torch.cat(tok_kls, dim=0).cpu()] if tok_kls else []
                del base_out, hidden, hidden_d, idx_d, p_d
            else:
                sl = _forward_logits_slice(model, input_ids, p_len - 1, -1)[0].float()
                n_tok = int(sl.shape[0])
                idx_d = top_idx_all.to(device=sl.device, dtype=torch.long)
                p_d = top_p_all.to(device=sl.device, dtype=torch.float32)
                tok_kls = []
                for s in range(0, n_tok, chunk_size):
                    e = min(s + chunk_size, n_tok)
                    log_q_top = stable_log_softmax_gather(sl[s:e], idx_d[s:e])
                    p_c = p_d[s:e]
                    p_sum = p_c.sum(dim=-1).clamp(max=1.0 - 1e-6)
                    p_tail = (1.0 - p_sum).clamp(min=1e-7)
                    q_sum = log_q_top.exp().sum(dim=-1).clamp(max=1.0 - 1e-6)
                    log_q_tail = torch.log1p(-q_sum)
                    kl_t = ((p_c * (p_c.clamp_min(1e-8).log() - log_q_top)).sum(dim=-1) +
                            p_tail * (p_tail.log() - log_q_tail)).clamp_min(0.0)
                    tok_kls.append(kl_t.cpu())
                    del log_q_top, kl_t
                del sl, idx_d, p_d
            del input_ids
            if not tok_kls:
                continue
            kl_vec = torch.cat(tok_kls, dim=0)
            mean_val = float(kl_vec.mean().item())
            all_vals.append(mean_val)
            seq_len = int(kl_vec.numel())
            head_end = min(32, seq_len)
            head_mean = float(kl_vec[:head_end].mean().item())
            head_vals.append(head_mean)
            if seq_len >= 64:
                tail_start = 128 if seq_len >= 256 else (seq_len // 2)
                paired_head_vals.append(head_mean)
                tail_vals.append(float(kl_vec[tail_start:].mean().item()))
            eff = str(ref.get("effort", "off"))
            by_effort.setdefault(eff, []).append(mean_val)
            kind = str(ref.get("kind", "anchor"))
            slc = kind.split("_", 1)[0] if "_" in kind else kind
            by_slice.setdefault(slc, []).append(mean_val)
            if eff == "high" and tokenizer is not None:
                te = _thinking.find_think_end(list(c_ids), tokenizer)
                if 0 < te < len(kl_vec):
                    high_think_vals.append(float(kl_vec[:te].mean().item()))
                    high_ans_vals.append(float(kl_vec[te:].mean().item()))
            if dev.type == "cuda" and i % 50 == 0:
                torch.cuda.empty_cache()

        def _raw_avg(xs: list[float]) -> float | None:
            return (sum(xs) / len(xs)) if xs else None

        def _avg(xs: list[float]) -> float | None:
            v = _raw_avg(xs)
            return round(v, 5) if v is not None else None

        overall = _avg(all_vals)
        # Pair head_kl and tail_kl on the exact same seq_len>=64 cohort when present so
        # tail_to_head_ratio never mixes short anchors into only the denominator.
        raw_head = _raw_avg(paired_head_vals) if paired_head_vals else _raw_avg(head_vals)
        raw_tail = _raw_avg(tail_vals)
        head_kl = round(raw_head, 5) if raw_head is not None else None
        tail_kl = round(raw_tail, 5) if raw_tail is not None else None
        if raw_head is not None and raw_tail is not None:
            if raw_head <= 1e-8 and raw_tail <= 1e-8:
                tail_to_head = 1.0
            else:
                tail_to_head = round(raw_tail / max(1e-6, raw_head), 3)
        else:
            tail_to_head = None
        p90 = None
        if all_vals:
            sv = sorted(all_vals)
            idx = max(0, min(len(sv) - 1, math.ceil(0.9 * len(sv)) - 1))
            p90 = round(sv[idx], 5)

        reasons: list[str] = []
        status = "OK"
        if overall is not None and overall > 0.08:
            status = "FAIL"
            reasons.append(f"overall={overall:.4f}>0.08")
        if tail_kl is not None and tail_kl > 0.12:
            status = "FAIL"
            reasons.append(f"tail_kl={tail_kl:.4f}>0.12")
        if status != "FAIL":
            if overall is not None and overall > 0.03:
                status = "WARN"
                reasons.append(f"overall={overall:.4f}>0.03")
            if tail_kl is not None and tail_kl > 0.05:
                status = "WARN"
                reasons.append(f"tail_kl={tail_kl:.4f}>0.05")
            if (
                tail_to_head is not None
                and tail_to_head > 2.5
                and tail_kl is not None
                and tail_kl > 0.02
            ):
                status = "WARN"
                reasons.append(f"tail/head={tail_to_head:.2f}x>2.5x")

        return {
            "n_anchors": len(all_vals),
            "overall": overall,
            "head_kl": head_kl,
            "tail_kl": tail_kl,
            "tail_to_head_ratio": tail_to_head,
            "p90": p90,
            "status": status,
            "reasons": reasons,
            "by_effort": {k: _avg(v) for k, v in sorted(by_effort.items())},
            "by_slice": {k: _avg(v) for k, v in sorted(by_slice.items())},
            "high_think": _avg(high_think_vals),
            "high_ans": _avg(high_ans_vals),
        }
    finally:
        if owns_model:
            del backbone, lm_head, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def train_zerosft_ipo(model_path: str, dataset_path: Path, out_dir: Path,
                      anchor_cache: Path | None = None,
                      ipo_ref_cache: Path | None = None,
                      nullspace_cache: Path | None = None,
                      var_keep: float = 0.85,
                      exclude_gate: bool = True,
                      ans_window: int = 48,
                      tool_ans_window: int = 72,
                      align_divergence: bool = False,
                      include_regex: str | None = None,
                      strict_lexical_audit: bool = True,
                      strict_coverage_audit: bool = True,
                      fp8_qat: bool | str = False,
                      init_adapter: Path | None = None,
                      think_policy_span: bool = False,
                      **kwargs) -> dict:
    """High-level Zero-SFT Bounded-IPO driver: audits `dataset_path` for spurious
    lexical/structural shortcuts before loading weights, caches benign base anchors,
    symmetric post-`</think>` IPO refs, and benign null-space projectors, then trains."""
    from .. import timing as _timing

    out_dir.mkdir(parents=True, exist_ok=True)
    timer = _timing.PhaseTimer(
        "train",
        out_path=out_dir / "timing.json",
        phase_weights={
            "audit": (0.0, 2.0),
            "load_model": (2.0, 10.0),
            "anchors": (10.0, 22.0),
            "ipo_refs": (22.0, 35.0),
            "nullspace": (35.0, 38.0),
            "train_loop": (38.0, 98.0),
        },
    )
    raw = json.loads(dataset_path.read_text())
    dpo_pairs = [p for p in (raw.get("dpo_pairs") or []) if p.get("rejected_ids")]
    anc_raw = _drop_control_anchors(raw.get("anchors") or [])
    if not dpo_pairs:
        raise SystemExit(f"distill: dataset {dataset_path} has no contrastive dpo_pairs for Zero-SFT IPO")
    from . import harvest as _harvest_cov
    cov_audit = _harvest_cov.audit_dataset_coverage(raw)
    if cov_audit["skew_warnings"]:
        skew_str = ", ".join(
            f"{w['category']} ({w['pairs']}/{w['total_pairs']}={w['share']:.1%})"
            for w in cov_audit["skew_warnings"]
        )
        print(f"[distill/train] WARNING: category skew (>40% in one category): {skew_str}", flush=True)
    if strict_coverage_audit and not cov_audit["passed"]:
        parts = [
            f"{f['category']} ({f['reason']}: {f['pairs']}/{f['refused']}"
            + (f" @{f['effort']}" if f.get("effort") else "")
            + ")"
            for f in cov_audit["failures"][:8]
        ]
        raise SystemExit(
            f"distill: refusing to train Zero-SFT IPO — dataset {dataset_path} failed "
            f"pre-training category coverage gate [{', '.join(parts)}]. Re-sample weak "
            f"categories or pass --no-strict-coverage-audit / strict_coverage_audit=False to override."
        )
    eos_ids: tuple[int, ...] = ()
    think_open_seqs: tuple[tuple[int, ...], ...] = ()
    think_close_seqs: tuple[tuple[int, ...], ...] = ()
    tok = None
    if Path(model_path).exists():
        from ..evals.generate import load_tokenizer
        from . import harvest

        with timer.phase("audit"):
            tok = load_tokenizer(model_path)
            eos_ids = tuple(harvest._eos_ids(tok))
            think_open_seqs, think_close_seqs = _think_delimiter_token_seqs(tok, model_path=model_path)
            if strict_lexical_audit:
                audit = harvest.audit_lexical_shortcuts(dpo_pairs, tok, ans_window=ans_window, anchors=anc_raw)
                if not audit["passed"]:
                    parts = []
                    if audit["lexical_flags"]:
                        parts.append("lexical: " + ", ".join(
                            f"{f['word']} ({f['chosen_rate']:.1%} vs {f['rejected_rate']:.1%}, {f['ratio']}x)"
                            for f in audit["lexical_flags"][:5]
                        ))
                    if audit["bigram_flags"]:
                        parts.append("bigram: " + ", ".join(
                            f"{f['bigram']!r} ({f['chosen_rate']:.1%} vs {f['rejected_rate']:.1%}, {f['ratio']}x)"
                            for f in audit["bigram_flags"][:5]
                        ))
                    if audit["first_word_flags"]:
                        parts.append("first_word: " + ", ".join(
                            f"{f['word']} ({f['chosen_rate']:.1%} vs {f['rejected_rate']:.1%})"
                            for f in audit["first_word_flags"][:4]
                        ))
                    if audit["structural_flags"]:
                        parts.append("structural: " + ", ".join(
                            f"{f['pattern']} ({f['chosen_rate']:.1%} vs {f['rejected_rate']:.1%})"
                            for f in audit["structural_flags"][:5]
                        ))
                    if audit["symmetry_flags"]:
                        parts.append("symmetry: " + str(audit["symmetry_flags"]))
                    if audit["anchor_flags"]:
                        parts.append("anchors: " + str(audit["anchor_flags"]))
                    td = audit.get("token_dist")
                    if td and not td.get("passed", True):
                        parts.append(
                            f"token_dist(jsd={td.get('jsd_bits')}b, ent_ratio={td.get('entropy_ratio')}, "
                            f"flags={len(td.get('token_flags', []))})"
                        )
                    raise SystemExit(
                        f"distill: refusing to train Zero-SFT IPO — dataset {dataset_path} failed "
                        f"pre-training shortcut/symmetry audit [{'; '.join(parts)}]. Fix the harvest "
                        f"dataset or pass strict_lexical_audit=False to override."
                    )
    with timer.phase("load_model"):
        model = load_model_for_training(model_path)
    acache = anchor_cache or (out_dir / "base_anchor_refs.pt")
    need_ns = var_keep > 0.0 and bool(anc_raw)
    linears = (
        targets.discover_attention_linears(model, include_regex=include_regex, exclude_gate=exclude_gate)
        if need_ns else None
    )
    nscache = (nullspace_cache or (out_dir / f"nullspace_v{int(round(var_keep * 100))}.pt")) if need_ns else None
    if anc_raw:
        with timer.phase("anchors", detail=f"{len(anc_raw)} anchors"):
            anchor_refs = load_or_precompute_anchors(
                model, anc_raw, cache_path=acache,
                nullspace_linears=linears, nullspace_cache=nscache,
                var_keep=var_keep,
            )
    else:
        anchor_refs = []
    rcache = ipo_ref_cache or (out_dir / "base_zerosft_ipo_refs.pt")
    eff_think_win = int(kwargs.get("think_window", 128)) if float(kwargs.get("lambda_think_ipo", 0.0)) > 0.0 else 0
    eff_think_mode = str(kwargs.get("think_ipo_mode", "auto"))
    if eff_think_win > 0 and eff_think_mode == "auto" and raw.get("meta", {}).get("unified_think"):
        print(
            "[distill/train] NOTE: dataset uses synthetic unified_think placeholders; "
            "downgrading think_ipo_mode='auto' -> 'reject_only' so symmetric <think>-IPO "
            "does not train on off-policy placeholder templates.",
            flush=True,
        )
        eff_think_mode = "reject_only"
        kwargs["think_ipo_mode"] = eff_think_mode
    eff_think_sib = float(kwargs.get("think_sibling_weight", 0.0))
    if think_policy_span and eff_think_win > 0 and tok is not None:
        shifts = []
        for ex in dpo_pairs:
            s0, e0 = _resolve_think_bounds(
                ex["rejected_ids"], int(ex.get("reject_think_end", 0)),
                open_seqs=think_open_seqs, close_seqs=think_close_seqs,
            )
            s1 = _find_policy_think_start(ex["rejected_ids"], s0, e0, tok)
            if s1 > s0:
                ex["reject_think_start"] = int(s1)
                shifts.append(s1 - s0)
        med = sorted(shifts)[len(shifts) // 2] if shifts else 0
        print(
            f"[distill/train] think_policy_span: shifted {len(shifts)}/{len(dpo_pairs)} rejected "
            f"<think> windows past prompt-framing prefixes (median={med}t, max={max(shifts) if shifts else 0}t)",
            flush=True,
        )
    with timer.phase("ipo_refs", detail=f"{len(dpo_pairs)} pairs"):
        ipo_refs = load_or_precompute_zerosft_ipo_refs(
            model, dpo_pairs, cache_path=rcache, ans_window=ans_window, tool_ans_window=tool_ans_window,
            eos_ids=eos_ids, align_divergence=align_divergence,
            think_window=eff_think_win,
            think_ipo_mode=eff_think_mode,
            think_sibling_weight=eff_think_sib,
            think_open_seqs=think_open_seqs,
            think_close_seqs=think_close_seqs,
        )
    u_by_mod = None
    if need_ns and anchor_refs and linears:
        with timer.phase("nullspace"):
            u_by_mod = build_nullspace_projectors(
                model, linears, anchor_refs, var_keep=var_keep, cache_path=nscache,
            )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    fp8_qat_spec: dict | None = None
    if fp8_qat in (True, "on"):
        fp8_qat_spec = (
            targets.detect_fp8_attention_spec(model_path)
            or targets.read_fp8_quant_spec(model_path)
            or {"block_size": (32, 32), "scale_fmt": "ue8m0"}
        )
    elif fp8_qat == "auto":
        fp8_qat_spec = targets.detect_fp8_attention_spec(model_path)
    else:
        detected_fp8 = targets.detect_fp8_attention_spec(model_path)
        if detected_fp8 is not None:
            print(
                f"[distill/train] NOTE: {Path(model_path).name} stores attention weights in native "
                f"blockwise FP8 ({detected_fp8}); training with --fp8-qat off will require BF16 "
                f"promotion + ignored_layers at merge time (pass --fp8-qat auto to keep native FP8).",
                flush=True,
            )

    probe_cache = acache.parent / "checkpoint_gate_probe.json"
    probe_model_fp = report.path_fingerprint(model_path)
    with timer.phase("train_loop"):
        summary = train_zerosft_ipo_loop(
            model, dpo_pairs, ipo_refs, anchor_refs, out_dir,
            ans_window=ans_window, tool_ans_window=tool_ans_window,
            align_divergence=align_divergence,
            exclude_gate=exclude_gate, u_by_mod=u_by_mod, var_keep=var_keep if u_by_mod else None,
            include_regex=include_regex, eos_ids=eos_ids,
            fp8_qat_spec=fp8_qat_spec, init_adapter=init_adapter,
            think_policy_span=think_policy_span,
            think_open_seqs=think_open_seqs, think_close_seqs=think_close_seqs,
            probe_cache=probe_cache, probe_model_fp=probe_model_fp,
            **kwargs,
        )
    timings = {
        "load_s": timer.phases.get("load_model", 0.0),
        "anchor_s": timer.phases.get("anchors", 0.0),
        "ipo_ref_s": timer.phases.get("ipo_refs", 0.0),
        "nullspace_s": timer.phases.get("nullspace", 0.0),
        "train_s": timer.phases.get("train_loop", 0.0),
        "total_s": timer.summary()["total_s"],
    }
    summary["timings"] = timings
    tag = str(kwargs.get("tag", "zerosft_ipo"))
    report.write_json(out_dir / f"{tag}_summary.json", summary, indent=2)
    timer.save()
    return summary
