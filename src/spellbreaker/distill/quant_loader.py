# SPDX-License-Identifier: MIT
"""Shared multi-GPU placement, cross-GPU hooks, meta-tensor assignment, and shard streaming.

Provides composable loading primitives reused by quantized training loaders:
  - Shard streaming & meta checks: all 5 loaders (`quant_experts`, `inkling2_quant`,
    `ergo_quant`, `deepseek_v41_quant`, `nemochonk_quant`).
  - Cross-GPU pipeline hooks & device placement: `quant_experts`, `inkling2_quant`, `ergo_quant`.
  - Meta-tensor assignment & shard discovery: `inkling2_quant`, `ergo_quant`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from typing import Callable, TypeVar
import weakref

import torch
import torch.nn as nn

from ..safetensors_io import find_index_file

_T = TypeVar("_T")


def resolve_devices(devices: list[str] | None = None) -> list[torch.device]:
    """Resolve explicit device strings or auto-discover all visible CUDA GPUs (or CPU)."""
    if devices is not None:
        return [torch.device(d) for d in devices]
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return [torch.device(f"cuda:{i}") for i in range(n_gpu)] if n_gpu > 0 else [torch.device("cpu")]


def place_layers_weighted(
    weights: list[float],
    n_devices: int,
    *,
    embed_weight: float = 0.0,
    head_weight: float = 0.0,
) -> list[int]:
    """Assign each layer to a device index in order by cumulative weight midpoint."""
    if n_devices <= 1 or not weights:
        return [0] * len(weights)
    share = (embed_weight + sum(weights) + head_weight) / n_devices
    placed: list[int] = []
    start = embed_weight
    for w in weights:
        placed.append(min(n_devices - 1, int((start + w / 2.0) / share)))
        start += w
    return placed


def place_layers_uniform(num_layers: int, devices: list[torch.device]) -> list[torch.device]:
    """Assign `num_layers` evenly across `devices` in layer order."""
    if not devices or num_layers <= 0:
        return []
    return [devices[(i * len(devices)) // num_layers] for i in range(num_layers)]


def tensor_version(t: torch.Tensor) -> int | None:
    if t.is_inference():
        return None
    try:
        return int(t._version)
    except RuntimeError:
        return None


def mv_tree(
    v,
    dev: torch.device,
    cache: dict[int, tuple[weakref.ref, int, torch.Tensor]] | None = None,
):
    """Recursively move tensors inside tuples, lists, and dicts to `dev`, short-circuiting
    tensors already on `dev` and caching non-grad broadcast tensors per target GPU."""
    if isinstance(v, torch.Tensor):
        if v.device == dev:
            return v
        if cache is not None and not v.requires_grad:
            ver = tensor_version(v)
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
        return tuple(mv_tree(x, dev, cache) for x in v)
    if isinstance(v, list):
        return [mv_tree(x, dev, cache) for x in v]
    if isinstance(v, dict):
        return {k: mv_tree(val, dev, cache) for k, val in v.items()}
    return v


def install_cross_gpu_hooks(
    model: nn.Module,
    layers: nn.ModuleList,
    layer_devices: list[torch.device],
    head_device: torch.device,
    *,
    embed_device: torch.device | None = None,
    extra_head_modules: tuple[str, ...] = (),
) -> None:
    """Install multi-GPU transfer pre-hooks skipping the embedding device's prefix layers and
    caching non-grad broadcast kwargs (`position_embeddings`, `attention_mask`) per target GPU.

    `embed_device` is where the embeddings (and so the first layer's inputs) live; it defaults
    to the first layer's device. `extra_head_modules` names backbone attributes (e.g. Inkling 2's
    `final_input`) that gather cross-GPU residual history and always need a boundary hook.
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
                return mv_tree(args, dev, dev_cache), mv_tree(kwargs, dev, dev_cache)
            new_args = (
                args if (len(args) == 1 and isinstance(args[0], torch.Tensor) and args[0].device == dev)
                else mv_tree(args, dev, dev_cache)
            )
            new_kwargs = mv_tree(kwargs, dev, dev_cache) if kwargs else kwargs
            return new_args, new_kwargs

        return _hook

    for i, (layer, target_dev) in enumerate(zip(layers, layer_devices)):
        prev_dev = embed_dev if i == 0 else layer_devices[i - 1]
        is_boundary = target_dev != prev_dev
        if not is_boundary and target_dev == embed_dev:
            continue
        layer.register_forward_pre_hook(_make_hook(target_dev, is_boundary=is_boundary), with_kwargs=True)

    backbone = getattr(model, "model", model)
    for attr in extra_head_modules:
        sub = getattr(backbone, attr, None)
        if sub is not None:
            sub.register_forward_pre_hook(_make_hook(head_device, is_boundary=True), with_kwargs=True)

    if head_device != layer_devices[-1]:
        if hasattr(backbone, "norm") and backbone.norm is not None:
            backbone.norm.register_forward_pre_hook(_make_hook(head_device, is_boundary=True), with_kwargs=True)
        if hasattr(model, "lm_head") and model.lm_head is not None:
            model.lm_head.register_forward_pre_hook(_make_hook(head_device, is_boundary=True), with_kwargs=True)


def prepare_meta_tensor(
    root: nn.Module,
    dotted: str,
    tensor: torch.Tensor,
    *,
    force_fp32: bool = False,
    check_shape: bool = False,
    tag: str = "quant_loader",
) -> tuple[nn.Module, str, bool, torch.Tensor]:
    """Resolve target `(module, leaf, is_param)` and cast `tensor` outside `model_lock`."""
    parts = dotted.split(".")
    mod = root
    for p in parts[:-1]:
        mod = getattr(mod, p)
    leaf = parts[-1]
    if leaf in mod._parameters:
        orig, is_param = mod._parameters[leaf], True
    elif leaf in mod._buffers:
        orig, is_param = mod._buffers[leaf], False
    else:
        raise KeyError(f"{tag}: unexpected target key {dotted}")
    if orig is not None:
        if check_shape and tuple(tensor.shape) != tuple(orig.shape):
            raise ValueError(
                f"{tag}: shape mismatch for {dotted}: checkpoint {tuple(tensor.shape)} != model {tuple(orig.shape)}"
            )
        if force_fp32:
            target_dtype = torch.float32
        elif orig.dtype.is_floating_point:
            target_dtype = orig.dtype
        else:
            target_dtype = tensor.dtype
        tensor = tensor.to(dtype=target_dtype)
    elif force_fp32:
        tensor = tensor.to(dtype=torch.float32)
    return mod, leaf, is_param, tensor


def assign_tensor(mod: nn.Module, leaf: str, is_param: bool, tensor: torch.Tensor) -> None:
    if is_param:
        mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    else:
        mod._buffers[leaf] = tensor


def set_param_or_buffer(
    root: nn.Module,
    dotted: str,
    tensor: torch.Tensor,
    *,
    force_fp32: bool = False,
    check_shape: bool = False,
    tag: str = "quant_loader",
) -> None:
    assign_tensor(*prepare_meta_tensor(root, dotted, tensor, force_fp32=force_fp32, check_shape=check_shape, tag=tag))


def keep_fp32_patterns(model: nn.Module) -> tuple[str, ...]:
    """Collect `_keep_in_fp32_modules[_strict]` patterns declared on a transformers model."""
    return tuple(
        list(getattr(model, "_keep_in_fp32_modules_strict", None) or [])
        + list(getattr(model, "_keep_in_fp32_modules", None) or [])
    )


def discover_shards(
    src: Path,
    *,
    skip_names: tuple[str, ...] = ("mtp.safetensors",),
) -> tuple[list[str], dict[str, str] | None, dict[str, list[str]]]:
    """Return `(shards, weight_map, keys_by_shard)` for a safetensors checkpoint directory."""
    idx_file = find_index_file(src)
    weight_map: dict[str, str] | None = None
    keys_by_shard: dict[str, list[str]] = {}
    if idx_file is not None:
        weight_map = json.loads(idx_file.read_text())["weight_map"]
        for k, sh in weight_map.items():
            keys_by_shard.setdefault(sh, []).append(k)
        shards = sorted(keys_by_shard)
    elif (src / "model.safetensors").is_file():
        shards = ["model.safetensors"]
    else:
        shards = sorted(p.name for p in src.glob("*.safetensors") if p.name not in skip_names)
    return shards, weight_map, keys_by_shard


def shard_open_device(
    keys: list[str] | None,
    devices: list[torch.device],
    dev_for_key: Callable[[str], torch.device | None],
) -> str:
    """Pick the direct `safe_open(..., device=...)` target when all tensors in a shard share one GPU."""
    if len(devices) == 1:
        return str(devices[0])
    if not keys:
        return "cpu"
    target_devs: set[torch.device] = set()
    for k in keys:
        d = dev_for_key(k)
        if d is not None:
            target_devs.add(d)
    return str(next(iter(target_devs))) if len(target_devs) == 1 else "cpu"


def stream_shards(
    items: list[_T],
    worker_fn: Callable[[_T], object],
    *,
    devices: list[torch.device],
    max_workers: int | None = None,
) -> list:
    """Run `worker_fn` across shards in a thread pool and synchronize all CUDA target devices."""
    if len(items) > 1:
        workers = (
            min(max(4, len(devices) * 2), len(items), 16)
            if max_workers is None
            else max(1, min(max_workers, len(items)))
        )
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(worker_fn, items))
        else:
            results = [worker_fn(it) for it in items]
    else:
        results = [worker_fn(it) for it in items]

    for dev in devices:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    return results


def drop_page_cache(path: Path) -> None:
    """Advise the OS to evict `path` from page cache so multi-hundred-GB loads don't pressure host RAM."""
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            fd = os.open(str(path), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass


def verify_no_meta_tensors(model: nn.Module, *, tag: str, check_buffers: bool = False) -> None:
    """Raise `RuntimeError` if any parameter (or buffer when `check_buffers=True`) stayed on `meta`."""
    meta_params = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if meta_params:
        raise RuntimeError(f"{tag}: {len(meta_params)} parameters left on meta device (first: {meta_params[:5]})")
    if check_buffers:
        meta_bufs = [n for n, b in model.named_buffers() if b is not None and b.device.type == "meta"]
        if meta_bufs:
            raise RuntimeError(f"{tag}: {len(meta_bufs)} buffers left on meta device (first: {meta_bufs[:5]})")


def format_vram_summary() -> str:
    """Return a concise ` | VRAM: gpu0=...` string when CUDA is available, else `""`."""
    if not torch.cuda.is_available():
        return ""
    return " | VRAM: " + ", ".join(
        f"gpu{i}={torch.cuda.memory_allocated(i) / 2**30:.1f}GiB" for i in range(torch.cuda.device_count())
    )
