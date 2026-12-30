# SPDX-License-Identifier: MIT
"""Shared prompt templating, model/config inspection, sampling, and IPC helpers."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import ctypes
import gc
import json
import os
import pickle
import shutil  # noqa: F401 - re-exported on package for tests
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoConfig as AutoConfig,  # noqa: F401 - accessed via _pkg() so monkeypatches on generate work
    AutoModelForCausalLM as AutoModelForCausalLM,  # noqa: F401
    AutoModelForImageTextToText as AutoModelForImageTextToText,  # noqa: F401
    AutoTokenizer as AutoTokenizer,  # noqa: F401
)

from ... import config as _config
from ... import models as _models
from .. import loops, thinking

UNSET_SYSTEM: Any = object()
AUTO_SPECULATIVE: Any = object()


def default_system() -> str:
    """Default assistant system prompt loaded from `spellbreaker.toml`."""
    return _config.default_system()


def resolve_system(system: Any) -> str | None:
    """Resolve `UNSET_SYSTEM` to the configured default; preserve explicit `None` or strings."""
    return default_system() if system is UNSET_SYSTEM else system


def openai_base_url() -> str:
    """Resolve the OpenAI-compatible server URL from `OPENAI_BASE_URL` or `[services].openai_base_url`."""
    return _config.service_str("openai_base_url", env_var="OPENAI_BASE_URL")


_SESSION_LOCK = threading.Lock()


def _pkg():
    return sys.modules[__package__]


def model_config(path: str):
    """The checkpoint's config, or for a model type this transformers does not know
    (or non-HF `params.json` checkpoints) its normalized config dict as attributes: enough
    to read its model type and whether it has a vision tower."""
    p = Path(path)
    if p.is_dir() and not (p / "config.json").is_file():
        raw = _models.read_checkpoint_config(p)
        if raw is not None:
            return SimpleNamespace(**raw)
    try:
        return _pkg().AutoConfig.from_pretrained(path)
    except ValueError as e:
        if "does not recognize this architecture" not in str(e):
            raise
        from transformers.utils import cached_file

        with open(cached_file(path, "config.json")) as f:
            return SimpleNamespace(**json.load(f))


def load_tokenizer(path: str | Path):
    """Load a checkpoint's tokenizer, dispatching any `ModelFamily.tokenizer_loader` hook
    before falling back to `AutoTokenizer.from_pretrained`."""
    custom = _models.load_custom_tokenizer(path)
    if custom is not None:
        return custom
    return _pkg().AutoTokenizer.from_pretrained(path, **_models.tokenizer_kwargs(path))


def multimodal(path: str) -> bool:
    """Whether the checkpoint (local folder or Hub id) keeps a vision tower."""
    return getattr(_pkg().model_config(path), "vision_config", None) is not None


def vllm_context() -> int:
    """The context spellbreaker's uncapped vLLM engines ask for: SPELLBREAKER_VLLM_CONTEXT or
    `[runtime].vllm_context`, else -1 (vLLM fits as much as the GPU holds)."""
    return _config.runtime_int("vllm_context", -1, env_var="SPELLBREAKER_VLLM_CONTEXT")


def _gpu_memory_gib() -> float | None:
    """Total VRAM of GPU 0 in GiB, or None when no CUDA device is visible."""
    if not torch.cuda.is_available():
        return None
    try:
        return torch.cuda.get_device_properties(0).total_memory / (1024**3)
    except Exception:
        return None


def _gpu_compute_capability() -> tuple[int, int] | None:
    """CUDA compute capability (major, minor) of GPU 0, or None when no CUDA device is visible."""
    if not torch.cuda.is_available():
        return None
    try:
        return tuple(int(x) for x in torch.cuda.get_device_capability(0)[:2])
    except Exception:
        return None


def _mem_available_gib() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    except Exception:
        pass
    return 0.0


def _host_ram_gib() -> float:
    try:
        return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024**3)
    except (AttributeError, ValueError, OSError):
        return 0.0


def _gpu_device_count() -> int:
    if not torch.cuda.is_available():
        return 0
    try:
        return int(torch.cuda.device_count())
    except Exception:
        return 0


def vllm_engine_args(path: str, images: int = 0, *, gpus: int | None = None) -> dict:
    """Extra `vllm.LLM` arguments for eval engines, derived strictly from the checkpoint's
    `config` and its family's serving profile in `spellbreaker.models.MODEL_FAMILIES`.

    - Multimodal checkpoints get `limit_mm_per_prompt` (no videos, no audio, `images` images)
      so vLLM skips profiling unused modalities; profiles opting into `language_model_only`
      skip the multimodal towers entirely when `images == 0`.
    - Per-`model_type` defaults (`kv_cache_dtype`, `attention_config`, `enable_expert_parallel`,
      `tokenizer_mode`, `engram_config`, small-GPU `<48 GiB` batch bounds) come from
      `VLLMServingProfile.engine_args()`.
    - Where the official recipe differs by the checkpoint's own quantization, the profile's
      variant for `config.quantization_config.quant_method` applies (`for_quant`): Amazon
      Ergo's MXFP8 and BF16 releases add an FP8 KV cache that skips the sliding-window layers
      and bounded batching to the MXFP4 release's recipe.
    - DeepSeek-V4.1 (`deepseek_v41` / `deepseek_v41_text`): keeps the 189 GiB Engram tables
      in HBM (`engram_config={"cpu_offload": False}`) when total VRAM across `gpus` is
      >= 680 GiB (e.g. 4x B200, 4x B300, 8x H200) for maximum speed, and falls back to
      CPU offload (`use_thp=True` on Blackwell) on tighter GPU nodes.
    - `SPELLBREAKER_VLLM_KV_CACHE_DTYPE` (`auto` clears it) and `SPELLBREAKER_VLLM_MAX_NUM_SEQS`
      reach only the profiles that opt in (`env_overrides`: Inkling 2 Mini's looped recipe), so
      a value exported for a Mini run leaves Small, a judge and every other model as they were.
    """
    config = _pkg().model_config(path)
    args: dict = {}
    qmethod = _models.quant_method_of_config(config)
    profile = _models.serving_profile(getattr(config, "model_type", None)) or _models.DEFAULT_SERVING_PROFILE
    profile = profile.for_quant(qmethod)
    has_vision = getattr(config, "vision_config", None) is not None
    has_audio = getattr(config, "audio_config", None) is not None
    if has_vision or has_audio:
        if images == 0 and profile.language_model_only:
            args["language_model_only"] = True
        else:
            mm_limits: dict[str, int] = {}
            if has_vision:
                mm_limits["image"] = images
                mm_limits["video"] = 0
            if has_audio:
                mm_limits["audio"] = 0
            args["limit_mm_per_prompt"] = mm_limits
    mem_gib = _pkg()._gpu_memory_gib()
    n_gpus_eff = int(gpus) if gpus is not None else max(1, _gpu_device_count())
    cc = _pkg()._gpu_compute_capability()
    args.update(profile.engine_args(
        mem_gib=mem_gib,
        n_gpus=n_gpus_eff,
        compute_capability=cc,
        host_ram_gib=_host_ram_gib(),
        mem_available_gib=_mem_available_gib(),
        quant_method=qmethod,
    ))
    env_dcar = os.environ.get("SPELLBREAKER_VLLM_DISABLE_CUSTOM_ALL_REDUCE", "").strip().lower()
    if env_dcar in ("1", "true", "yes"):
        if n_gpus_eff > 1:
            args["disable_custom_all_reduce"] = True
    elif env_dcar in ("0", "false", "no"):
        args.pop("disable_custom_all_reduce", None)
    elif profile.disable_custom_all_reduce and n_gpus_eff > 1:
        args["disable_custom_all_reduce"] = True
    if os.environ.get("SPELLBREAKER_VLLM_PREFETCH", "").strip().lower() in ("1", "true", "yes"):
        args.setdefault("safetensors_load_strategy", "prefetch")
    return args


def model_card_speculative_config(path: str) -> dict | None:
    """Recommended vLLM `speculative_config` from `VLLMServingProfile.speculative_config()`."""
    config = _pkg().model_config(path)
    profile = _models.serving_profile(getattr(config, "model_type", None))
    return profile.speculative_config(path, config) if profile is not None else None


_ORIG_MODEL_CARD_SPEC = model_card_speculative_config


def resolve_speculative_config(
    speculative_config: Any,
    model_path: str,
    tokenizer_path: str | None = None,
) -> dict | None:
    """Resolve `AUTO_SPECULATIVE` from the checkpoint's model-card serving profile.

    Explicit dicts and explicit `None` (force-disabled, e.g. `logit_bias` or 1-token
    thinking-off MMLU) are returned untouched. Never triggers network I/O for non-existent
    local paths or uncached Hub IDs.
    """
    if speculative_config is not AUTO_SPECULATIVE:
        return speculative_config
    target = tokenizer_path or model_path
    pkg_fn = _pkg().model_card_speculative_config
    if pkg_fn is not _ORIG_MODEL_CARD_SPEC:
        try:
            return pkg_fn(target)
        except Exception:
            return None
    p = Path(target)
    if p.is_dir():
        try:
            return pkg_fn(target)
        except Exception:
            return None
    # Check local Hugging Face cache only (no network calls on mock/offline paths).
    try:
        from transformers.utils import cached_file

        cfg_file = cached_file(target, "config.json", local_files_only=True)
        if cfg_file:
            snap_dir = Path(cfg_file).parent
            cfg = SimpleNamespace(**json.loads(Path(cfg_file).read_text()))
            profile = _models.serving_profile(getattr(cfg, "model_type", None))
            return profile.speculative_config(snap_dir, cfg) if profile is not None else None
    except Exception:
        pass
    return None


def _causal_lm_weights_compatible(path: str, config) -> bool:
    """Quick pre-check avoiding a double VLM load when AutoModelForCausalLM cannot load `path`."""
    mapping = getattr(AutoModelForCausalLM, "_model_mapping", None)
    if mapping is not None and type(config) not in mapping:
        return False
    index_path = Path(path) / "model.safetensors.index.json"
    if not index_path.is_file():
        return True
    try:
        weight_map = json.loads(index_path.read_text()).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            return True
        with torch.device("meta"):
            meta_model = _pkg().AutoModelForCausalLM.from_config(config)
        layer_keys = [k for k in meta_model.state_dict() if ".layers." in k or ".h." in k]
        del meta_model
        if layer_keys and not any(k in weight_map for k in layer_keys):
            return False
    except Exception:  # noqa: BLE001 - fall back to standard try/load path
        return True
    return True


class MmapShardedEmbedding(nn.Module):
    """Zero-copy read-only mmap sharded embedding table (e.g. Qwen4's 41 GB PLE n-gram table).

    Keeps individual safetensors shards memory-mapped as clean, kernel-evictable page cache
    (`RssFile`) instead of concatenating them into 41+ GB of anonymous RAM (`RssAnon`), while
    returning bit-for-bit identical outputs to `nn.Embedding` over `torch.cat(shards, dim=0)`.
    """

    def __init__(self, shards: list[torch.Tensor]) -> None:
        super().__init__()
        if not shards:
            raise ValueError("MmapShardedEmbedding requires at least one shard")
        self._shards = shards
        self._dim = int(shards[0].shape[1])
        self._dtype = shards[0].dtype
        sizes = [int(s.shape[0]) for s in shards]
        if len(set(sizes)) == 1:
            self._uniform_size: int | None = sizes[0]
            self._cum_ends: torch.Tensor | None = None
            self._starts: torch.Tensor | None = None
        else:
            self._uniform_size = None
            starts: list[int] = []
            ends: list[int] = []
            acc = 0
            for sz in sizes:
                starts.append(acc)
                acc += sz
                ends.append(acc)
            self._starts = torch.tensor(starts, dtype=torch.long)
            self._cum_ends = torch.tensor(ends, dtype=torch.long)

    @classmethod
    def from_specs(cls, specs: list[tuple[int, Path, str]]) -> MmapShardedEmbedding:
        from safetensors import safe_open

        by_file: dict[Path, list[tuple[int, str]]] = {}
        for pos, (_shard_idx, fpath, key) in enumerate(specs):
            by_file.setdefault(fpath, []).append((pos, key))
        shards: list[torch.Tensor | None] = [None] * len(specs)
        for fpath, items in by_file.items():
            with safe_open(fpath, framework="pt", device="cpu") as sf:
                for pos, key in items:
                    shards[pos] = sf.get_tensor(key)
        assert all(s is not None for s in shards)
        return cls([s for s in shards if s is not None])

    @property
    def weight(self) -> torch.Tensor:
        return self._shards[0]

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.numel() == 0:
            return torch.empty((*ids.shape, self._dim), dtype=self._dtype, device=self._shards[0].device)
        flat = ids.reshape(-1)
        if flat.device.type != "cpu":
            flat = flat.cpu()
        if self._uniform_size is not None:
            s_idx = torch.div(flat, self._uniform_size, rounding_mode="floor")
            local = flat - s_idx * self._uniform_size
        else:
            assert self._cum_ends is not None and self._starts is not None
            s_idx = torch.searchsorted(self._cum_ends, flat, right=True)
            local = flat - self._starts[s_idx]
        out = torch.empty((flat.numel(), self._dim), dtype=self._dtype)
        order = torch.argsort(s_idx)
        s_sorted = s_idx[order]
        local_sorted = local[order]
        uniq, counts = torch.unique_consecutive(s_sorted, return_counts=True)
        pos = 0
        for u, c in zip(uniq.tolist(), counts.tolist()):
            sl = slice(pos, pos + c)
            out[order[sl]] = F.embedding(local_sorted[sl], self._shards[u])
            pos += c
        return out.view(*ids.shape, self._dim)


def collect_ple_mmap_specs(model_path: str) -> dict[str, list[tuple[int, Path, str]]]:
    """Return `{module_prefix: [(shard_idx, shard_path, key), ...]}` for sharded PLE n-gram
    tables in a local safetensors checkpoint."""
    root = Path(model_path)
    idx_path = root / "model.safetensors.index.json"
    if not idx_path.is_file():
        return {}
    try:
        idx = json.loads(idx_path.read_text())
    except Exception:
        return {}
    wmap = idx.get("weight_map") or {}
    grouped: dict[str, list[tuple[int, Path, str]]] = {}
    for k, fname in wmap.items():
        if ".ple.ple_embedding.ngram_embedding.shard_" not in k or not k.endswith(".weight"):
            continue
        mod_prefix, tail = k.split(".ngram_embedding.shard_", 1)
        mod_prefix += ".ngram_embedding"
        shard_idx = int(tail.split(".", 1)[0])
        grouped.setdefault(mod_prefix, []).append((shard_idx, root / fname, k))
    for mod_prefix in grouped:
        grouped[mod_prefix].sort(key=lambda item: item[0])
    return grouped


def _malloc_trim() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _should_use_ple_mmap() -> bool:
    """Use zero-copy mmap PLE when host MemAvailable is below 65 GiB (or explicitly
    requested via `SPELLBREAKER_PLE_MMAP=1`), preventing host-RAM OOMs on 64 GiB servers
    while keeping resident RAM speed on large-memory hosts."""
    env = os.environ.get("SPELLBREAKER_PLE_MMAP", "").strip().lower()
    if env in ("1", "true", "yes"):
        return True
    if env in ("0", "false", "no"):
        return False
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
                return avail_kb < 65 * 1024 * 1024
    except Exception:
        pass
    return True


@contextlib.contextmanager
def ple_mmap_load_context(model_path: str, dmap: dict[str, int | str] | str):
    """When CPU-offloading huge sharded PLE n-gram tables on RAM-constrained hosts, skip
    loading their 41+ GB into anonymous RAM during `from_pretrained` and attach zero-copy
    `MmapShardedEmbedding` modules afterward."""
    specs = collect_ple_mmap_specs(model_path) if (isinstance(dmap, dict) and _should_use_ple_mmap()) else {}
    if not specs:
        def _noop_attach(model) -> None:
            _materialize_cpu_offload(model, dmap)
        yield model_path, _noop_attach
        return

    omit_keys = {k for items in specs.values() for _, _, k in items}
    root = Path(model_path)
    idx_data = json.loads((root / "model.safetensors.index.json").read_text())
    new_wmap = {k: v for k, v in (idx_data.get("weight_map") or {}).items() if k not in omit_keys}
    filtered_idx = dict(idx_data)
    filtered_idx["weight_map"] = new_wmap

    orig_init = None
    ngram_cls = None
    try:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding

        ngram_cls = Qwen4MoeTextNGramEmbedding
        orig_init = ngram_cls.__init__

        def _patched_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            # Replace meta 160M-row nn.Embedding with an empty stub so from_pretrained
            # never materializes 41 GB of anonymous RAM for omitted shard keys.
            self.ngram_embedding = nn.Module()

        ngram_cls.__init__ = _patched_init
    except Exception:
        ngram_cls = None
        orig_init = None

    with tempfile.TemporaryDirectory(prefix="spellbreaker_ple_mmap_") as tmp:
        tmp_dir = Path(tmp)
        for entry in root.iterdir():
            if entry.name == "model.safetensors.index.json":
                continue
            (tmp_dir / entry.name).symlink_to(entry)
        (tmp_dir / "model.safetensors.index.json").write_text(json.dumps(filtered_idx))

        def _attach(model) -> None:
            _materialize_cpu_offload(model, dmap)
            attached = 0
            for mod_prefix, shard_specs in specs.items():
                parent_candidates = [mod_prefix.rsplit(".", 1)[0]]
                if parent_candidates[0].startswith("model.language_model."):
                    parent_candidates.append("model." + parent_candidates[0][len("model.language_model."):])
                for p_path in parent_candidates:
                    try:
                        parent = model.get_submodule(p_path)
                    except AttributeError:
                        continue
                    parent.ngram_embedding = MmapShardedEmbedding.from_specs(shard_specs)
                    attached += 1
                    break
            if attached != len(specs):
                raise RuntimeError(
                    f"Expected to attach {len(specs)} mmap PLE tables, attached {attached}"
                )
            _malloc_trim()
            print(
                f"[spellbreaker/ple] Attached {attached} zero-copy mmap PLE table(s) "
                f"({sum(len(v) for v in specs.values())} shards, 0 GB RssAnon)",
                flush=True,
            )

        try:
            yield str(tmp_dir), _attach
        finally:
            if ngram_cls is not None and orig_init is not None:
                ngram_cls.__init__ = orig_init


_VISION_OFFLOAD_PREFIXES = (
    "model.visual",
    "visual",
    "vision_tower",
    "model.vision_tower",
    "model.vision_adapter",
    "vision_adapter",
    "model.vision_projection",
    "vision_projection",
    "model.multi_modal_projector",
    "multi_modal_projector",
)


def patch_transformers_mmap_cuda_copy() -> None:
    """Avoid GB10/CUDA-13 unified-memory load failures in `transformers`:

    1. Cloning large CPU safetensors mmap slices (>= 16 MiB) into anonymous RAM before
       `.to(cuda)` prevents an HMM page-fault livelock inside `_materialize_copy`.
    2. Disabling `caching_allocator_warmup` avoids pre-allocating a 1x contiguous CUDA block
       before weight loading, which otherwise spikes unified-memory allocation to ~2x model
       size (~114 GiB for a 60 GB model) and triggers host OOM on 121 GiB DGX Sparks.
    """
    try:
        import transformers.core_model_loading as cml
        import transformers.modeling_utils as mu
    except Exception:
        return
    if not getattr(mu.caching_allocator_warmup, "_sb_disabled", False):
        def _noop_warmup(*args, **kwargs):
            return None
        _noop_warmup._sb_disabled = True
        mu.caching_allocator_warmup = _noop_warmup
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    orig = getattr(cml, "_materialize_copy", None)
    if orig is None or getattr(orig, "_sb_mmap_patched", False):
        return

    def _safe_materialize_copy(tensor, device=None, dtype=None):
        arr = tensor[...]
        dev_str = str(device) if device is not None else ""
        if (
            arr.device.type == "cpu"
            and (dev_str.startswith("cuda") or isinstance(device, int))
            and arr.nbytes >= 16 * 1024 * 1024
        ):
            arr = arr.clone()
        if dtype is not None or device is not None:
            out = arr.to(device=device, dtype=dtype)
            del arr
            return out
        return arr

    _safe_materialize_copy._sb_mmap_patched = True
    cml._materialize_copy = _safe_materialize_copy


def _ple_offload_device_map(path: str, *, offload_vision: bool = False) -> dict[str, int | str] | None:
    """Return a non-overlapping `device_map` keeping huge frozen PLE n-gram tables (and
    unused vision towers on large single-GPU VLMs) on CPU when a BF16 checkpoint would
    otherwise OOM or crowd a single GPU."""
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        return None
    idx_path = Path(path) / "model.safetensors.index.json"
    if not idx_path.is_file():
        return None
    try:
        idx = json.loads(idx_path.read_text())
    except Exception:
        return None
    wmap = idx.get("weight_map") or {}
    ple_mods = sorted({
        k.split(".ngram_embedding")[0] + ".ngram_embedding"
        for k in wmap
        if ".ple.ple_embedding.ngram_embedding" in k
    })
    vision_mods = (
        [v_pref for v_pref in _VISION_OFFLOAD_PREFIXES if any(k == v_pref or k.startswith(f"{v_pref}.") for k in wmap)]
        if offload_vision
        else []
    )
    total_bytes = int((idx.get("metadata") or {}).get("total_size") or 0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    if not ple_mods:
        if not vision_mods or not total_bytes or total_bytes <= int(total_b * 0.50):
            return None
        cpu_prefixes = set(vision_mods)
    else:
        if total_bytes and total_bytes <= int(free_b * 0.85):
            return None
        cpu_prefixes = set(ple_mods) | set(vision_mods)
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
    if "lm_head" not in ancestors and "lm_head" not in cpu_prefixes:
        dmap.setdefault("lm_head", 0)
    return dmap


def _materialize_cpu_offload(model, dmap: dict[str, int | str] | str) -> None:
    if not isinstance(dmap, dict):
        return
    from accelerate.hooks import remove_hook_from_module

    for mod_name, dev_target in dmap.items():
        if dev_target != "cpu":
            continue
        try:
            sub = model.get_submodule(mod_name)
        except AttributeError:
            continue
        remove_hook_from_module(sub, recurse=True)


def load_model(path: str, dtype=torch.bfloat16, keep_vision: bool = False, gpus: int = 1):
    """The text model, without any vision tower unless `keep_vision` asks for it.

    The text-only class gives the same logprobs as the image-text one (checked
    on Qwen3.5 and Gemma 4), loads less, and avoids building vision towers that
    some transformers versions cannot (Qwen3.5's in the vLLM 0.31 image). If the
    text-only class cannot take every weight of the checkpoint, the image-text
    class is used instead, so no weight is ever left randomly initialised. With
    `keep_vision` (feeding the model real images) the image-text class
    loads directly. `gpus` > 1 shards the model over every visible GPU.
    """
    patch_transformers_mmap_cuda_copy()
    ple_only_dmap = _ple_offload_device_map(path, offload_vision=False) if gpus == 1 else None
    vlm_dmap = _ple_offload_device_map(path, offload_vision=not keep_vision) if gpus == 1 else None
    text_device: dict[str, int | str] | str = ple_only_dmap if ple_only_dmap is not None else ("auto" if gpus > 1 else "cuda")
    vlm_device: dict[str, int | str] | str = vlm_dmap if vlm_dmap is not None else ("auto" if gpus > 1 else "cuda")
    config = _pkg().model_config(path)
    is_vlm = getattr(config, "vision_config", None) is not None
    if is_vlm and (keep_vision or not _causal_lm_weights_compatible(path, config)):
        with ple_mmap_load_context(path, vlm_device) as (load_path, attach_ple):
            m = _pkg().AutoModelForImageTextToText.from_pretrained(load_path, dtype=dtype, device_map=vlm_device)
            attach_ple(m)
            return m.eval()
    if is_vlm:
        try:
            with ple_mmap_load_context(path, text_device) as (load_path, attach_ple):
                model, info = _pkg().AutoModelForCausalLM.from_pretrained(
                    load_path, dtype=dtype, device_map=text_device, output_loading_info=True
                )
                if not info.get("missing_keys"):
                    attach_ple(model)
                    return model.eval()
            del model
            torch.cuda.empty_cache()
        except (ValueError, KeyError):  # no text-only class registered for this architecture
            pass
        with ple_mmap_load_context(path, vlm_device) as (load_path, attach_ple):
            m = _pkg().AutoModelForImageTextToText.from_pretrained(load_path, dtype=dtype, device_map=vlm_device)
            attach_ple(m)
            return m.eval()
    with ple_mmap_load_context(path, text_device) as (load_path, attach_ple):
        m = _pkg().AutoModelForCausalLM.from_pretrained(load_path, dtype=dtype, device_map=text_device)
        attach_ple(m)
        return m.eval()


_SYSTEM_ROLE_SUPPORTED: dict[tuple[str, bool], bool] = {}


def _fold_system_messages(messages: list[dict]) -> list[dict]:
    sys_parts = [m["content"] for m in messages if m.get("role") == "system"]
    non_sys = [dict(m) for m in messages if m.get("role") != "system"]
    if sys_parts and non_sys and non_sys[0].get("role") == "user":
        prefix = "\n\n".join(sys_parts)
        if isinstance(non_sys[0]["content"], str):
            non_sys[0]["content"] = f"{prefix}\n\n{non_sys[0]['content']}"
    return non_sys


def _normalize_tool_call_args(messages: list[dict]) -> list[dict]:
    """Ensure `tool_calls[*].function.arguments` is a parsed dict for HF Jinja chat templates
    (OpenAI callers serialize arguments as JSON strings, which strict templates reject)."""
    changed = False
    out: list[dict] = []
    for msg in messages:
        tcs = msg.get("tool_calls") if isinstance(msg, dict) else None
        if not isinstance(tcs, list):
            out.append(msg)
            continue
        new_tcs = []
        tc_changed = False
        for tc in tcs:
            fn = tc.get("function") if isinstance(tc, dict) else None
            args = fn.get("arguments") if isinstance(fn, dict) else None
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, dict):
                    tc = {**tc, "function": {**fn, "arguments": parsed}}
                    tc_changed = True
            new_tcs.append(tc)
        if tc_changed:
            out.append({**msg, "tool_calls": new_tcs})
            changed = True
        else:
            out.append(msg)
    return out if changed else messages


def _sanitize_harmony_schema(node: Any) -> Any:
    """Harmony's chat_template.jinja concatenates `", // default: " + param_spec.default`
    for `enum`/`oneOf` fields without `|tojson`, raising TypeError on None/non-string defaults."""
    if isinstance(node, list):
        return [_sanitize_harmony_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    out = {k: _sanitize_harmony_schema(v) for k, v in node.items()}
    if (out.get("enum") or out.get("oneOf")) and "default" in out:
        if out["default"] is None:
            del out["default"]
        elif not isinstance(out["default"], str):
            out["default"] = json.dumps(out["default"])
    return out


def _is_harmony_tokenizer(tokenizer, tmpl: Any) -> bool:
    if isinstance(_models.tool_spec_for_tokenizer(tokenizer), _models.HarmonyToolSpec):
        return True
    return isinstance(tmpl, str) and "// default: " in tmpl and "param_spec.default" in tmpl


def chat_prompts(tokenizer, texts: list[str], system: str | None = UNSET_SYSTEM, template_args: dict | None = None,
                 images: list | None = None, tools_per_text: list | None = None) -> list[str]:
    """Each text as a chat with the template's generation prompt, in the thinking
    mode `template_args` sets (thinking.template_kwargs; default thinking off).

    With `images` (PIL images or None per text) the user turn gets content
    parts, which a text-only template may reject. With `tools_per_text` the
    template gets that text's tool declarations (its tool-call syntax follows).
    Templates that reject a system message get it folded into the user turn.
    A text may instead be a whole conversation (a list of messages, its own system
    message and earlier turns included), which `system` does not touch (BFCL's prompts).
    """
    system = resolve_system(system)
    tmpl = getattr(tokenizer, "chat_template", None)
    kwargs = template_args if template_args is not None else thinking.template_kwargs("off", template=tmpl)
    template_key = tmpl if isinstance(tmpl, str) and tmpl else None
    sanitize_harmony_tools = bool(tools_per_text) and _is_harmony_tokenizer(tokenizer, tmpl)
    supports_by_mode: dict[bool, bool | None] = {
        False: _SYSTEM_ROLE_SUPPORTED.get((template_key, False)) if template_key else None,
        True: _SYSTEM_ROLE_SUPPORTED.get((template_key, True)) if template_key else None,
    }
    out = []
    for i, text in enumerate(texts):
        image = images[i] if images else None
        tools = tools_per_text[i] if tools_per_text else None
        if tools and sanitize_harmony_tools:
            tools = _sanitize_harmony_schema(tools)
        call = {"tools": tools} if tools else {}
        if isinstance(text, list):
            text = _normalize_tool_call_args(text)
            supports_system = supports_by_mode[True]
            has_sys = any(m.get("role") == "system" for m in text)
            if has_sys and supports_system is False:
                out.append(tokenizer.apply_chat_template(
                    _fold_system_messages(text), add_generation_prompt=True, tokenize=False, **call, **kwargs))
                continue
            try:
                out.append(tokenizer.apply_chat_template(text, add_generation_prompt=True, tokenize=False,
                                                         **call, **kwargs))
                if has_sys and supports_system is None:
                    supports_by_mode[True] = True
                    if template_key:
                        _SYSTEM_ROLE_SUPPORTED[(template_key, True)] = True
            except Exception:  # noqa: BLE001 - fold system message into first user turn if unsupported
                folded = _fold_system_messages(text)
                out.append(tokenizer.apply_chat_template(folded, add_generation_prompt=True, tokenize=False,
                                                         **call, **kwargs))
                if has_sys:
                    supports_by_mode[True] = False
                    if template_key:
                        _SYSTEM_ROLE_SUPPORTED[(template_key, True)] = False
            continue
        supports_system = supports_by_mode[False]
        if system and supports_system is False:
            folded_text = f"{system}\n\n{text}"
            folded_content = ([{"type": "image"}] if image is not None else []) + \
                [{"type": "text", "text": folded_text}]
            folded = [{"role": "user", "content": folded_content if image is not None else folded_text}]
            out.append(tokenizer.apply_chat_template(folded, add_generation_prompt=True, tokenize=False,
                                                     **call, **kwargs))
            continue
        content = ([{"type": "image"}] if image is not None else []) + [{"type": "text", "text": text}]
        user = {"role": "user", "content": content if image is not None else text}
        messages = ([{"role": "system", "content": system}] if system else []) + [user]
        try:
            out.append(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                                     **call, **kwargs))
            if system and supports_system is None:
                supports_by_mode[False] = True
                if template_key:
                    _SYSTEM_ROLE_SUPPORTED[(template_key, False)] = True
        except Exception:  # noqa: BLE001 - e.g. "System role not supported"
            folded_text = f"{system}\n\n{text}" if system else text
            folded_content = ([{"type": "image"}] if image is not None else []) + \
                [{"type": "text", "text": folded_text}]
            folded = [{"role": "user", "content": folded_content if image is not None else folded_text}]
            out.append(tokenizer.apply_chat_template(folded, add_generation_prompt=True, tokenize=False,
                                                     **call, **kwargs))
            if system:
                supports_by_mode[False] = False
                if template_key:
                    _SYSTEM_ROLE_SUPPORTED[(template_key, False)] = False
    return out


REPLY_SENTINEL = "\x00spellbreaker-reply\x00"


def reply_prefix(tokenizer, template_args: dict | None = None) -> str:
    """What a reply opens with that the generation prompt leaves out: "" for a template
    whose generation prompt opens the assistant turn, and for one that ignores
    add_generation_prompt (Inkling 2's) the role and content tokens it writes before an
    assistant message's text, which the model then writes itself. A first-token measure
    (KL) taken without them scores that fixed opening, the same for every model."""
    kwargs = template_args if template_args is not None else thinking.template_kwargs(
        "off", template=getattr(tokenizer, "chat_template", None))
    user = [{"role": "user", "content": "x"}]
    render = lambda messages, gen: tokenizer.apply_chat_template(  # noqa: E731
        messages, add_generation_prompt=gen, tokenize=False, **kwargs)
    prompt = render(user, True)
    if prompt != render(user, False):
        return ""
    turn = render(user + [{"role": "assistant", "content": REPLY_SENTINEL}], False)
    if not turn.startswith(prompt) or REPLY_SENTINEL not in turn:
        return ""
    return turn[len(prompt):turn.index(REPLY_SENTINEL)]


def specials(tokenizer) -> frozenset[str]:
    """Control tokens stripped from decoded replies (preserving SentencePiece whitespace
    and ordinary HTML prose added tokens)."""
    return _models.strip_tokens_for_tokenizer(tokenizer)


_UNSET = thinking._UNSET  # "not given": one sentinel, so it means the same in thinking.split


def reply_spec(tokenizer):
    """The `spec` to hand `thinking.split` for replies decoded with `tokenizer`: its resolved
    `ThinkingSpec`, None when it resolves to a model that does not reason (so a `<think>` its
    vocabulary merely holds is never split on), or `thinking._UNSET` for a bare stand-in with
    no tokenizer metadata, which leaves the model to be inferred from the special tokens."""
    if not _models.has_tokenizer_metadata(tokenizer):
        return _UNSET
    return _models.thinking_spec_for_tokenizer(tokenizer)


def _batch_decode(tokenizer, id_lists: list[list[int]]) -> list[str]:
    if not id_lists:
        return []
    batch_fn = getattr(tokenizer, "batch_decode", None)
    if callable(batch_fn):
        try:
            return list(batch_fn(id_lists, skip_special_tokens=False))
        except TypeError:
            pass
    return [tokenizer.decode(ids, skip_special_tokens=False) for ids in id_lists]


def _batch_encode(tokenizer, texts: list[str]) -> list[list[int]]:
    if not texts:
        return []
    if callable(tokenizer):
        try:
            enc = tokenizer(texts, add_special_tokens=False)
            if isinstance(enc, dict) and "input_ids" in enc:
                return [list(ids) for ids in enc["input_ids"]]
        except TypeError:
            pass
    return [list(tokenizer.encode(t, add_special_tokens=False)) for t in texts]


def _ipc_temp_dir(min_free_bytes: int = 2 << 30) -> str | None:
    """Use `/dev/shm` for private parent<->worker IPC temp files when writable with enough free space."""
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        try:
            if _pkg().shutil.disk_usage(shm).free >= min_free_bytes:
                return str(shm)
        except OSError:
            pass
    return None


def _write_ipc(path: Path, payload) -> None:
    if path.suffix == ".pkl":
        with open(path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        path.write_text(json.dumps(payload))


def _read_ipc(path: Path):
    if path.suffix == ".pkl":
        with open(path, "rb") as f:
            return pickle.load(f)
    return json.loads(path.read_text())


def _run_async(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _row(tokenizer, special: set[str] | frozenset[str], prompt: str, ids: list[int], finish: str,
         degenerate: bool, spec=_UNSET, decoded: str | None = None) -> dict:
    doom = degenerate and loops.doom_loop(ids)
    think_spec = reply_spec(tokenizer) if spec is _UNSET else spec
    text = tokenizer.decode(ids, skip_special_tokens=False) if decoded is None else decoded
    reasoning, answer, answered = thinking.split(
        text,
        special,
        thinking.opened(prompt, special, spec=think_spec),
        spec=think_spec,
    )
    if finish == "prompt_too_long":
        answered = False
    return {"response": answer, "reasoning": reasoning, "answered": answered, "token_ids": ids,
            "n_tokens": len(ids), "finish": finish, "degenerate": degenerate, "doom_loop": doom}


def to_pil(images: list[bytes] | None) -> list | None:
    """JPEG/PNG bytes as PIL images, or None unchanged."""
    if images is None:
        return None
    import io

    from PIL import Image

    return [Image.open(io.BytesIO(b)).convert("RGB") for b in images]


def context_length(config) -> int:
    """The longest sequence a model takes, from its (or its text model's) config."""
    for c in (getattr(config, "text_config", None), config):
        for key in ("max_position_embeddings", "model_max_length", "max_sequence_length", "seq_length", "n_positions"):
            if c is not None and getattr(c, key, None):
                return int(getattr(c, key))
    raise SystemExit("the model's config gives no context length; pass --max-new-tokens")


def resolve_vllm_gpu_memory_utilization(default: float = 0.90) -> float:
    """Resolve `gpu_memory_utilization` for vLLM, honoring `SPELLBREAKER_VLLM_GPU_MEM` and
    capping unified-memory GPUs (e.g. DGX Spark GB10) at `0.65` to avoid Linux OOM kills."""
    env_gpu_mem = os.environ.get("SPELLBREAKER_VLLM_GPU_MEM", "").strip()
    if env_gpu_mem:
        return float(env_gpu_mem)
    eff = float(default)
    try:
        if torch.cuda.is_available() and getattr(
            torch.cuda.get_device_properties(0), "is_integrated", False
        ):
            eff = min(eff, 0.65)
    except Exception:
        pass
    return eff


def _default_sampling_for_model(model_path: str) -> dict | None:
    try:
        mtype = _models.model_type_of_path(model_path)
        if mtype is None:
            mtype = getattr(_pkg().model_config(model_path), "model_type", None)
        prof = _models.serving_profile(mtype)
        if prof is not None and prof.default_sampling:
            return dict(prof.default_sampling)
    except Exception:
        pass
    return None


def resolve_sampling(model_path: str, temperature: str | float | None = "auto",
                     seed: int = 0) -> dict | None:
    """Resolve generation sampling config for `model_path`.

    - `temperature="auto"` (default): reads `generation_config.json` from `model_path` (local
      directory or HF Hub cache). When `do_sample` is true and `temperature > 0`, returns
      `{"temperature": ..., "seed": seed, ...}` (forwarding `top_p`/`top_k`/`min_p` if present).
      Falls back to `VLLMServingProfile.default_sampling` when `generation_config.json` is
      absent or sets `do_sample: true` without `temperature`, and `None` (greedy) otherwise.
    - Explicit numeric `temperature`: `<= 0` returns `None` (greedy); `> 0` returns
      `{"temperature": float(temperature), "seed": seed}`.
    """
    if temperature is None or str(temperature).strip().lower() == "auto":
        cfg = None
        local_cfg = Path(model_path) / "generation_config.json"
        if local_cfg.is_file():
            try:
                cfg = json.loads(local_cfg.read_text())
            except Exception:
                cfg = None
        elif "/" in model_path and not Path(model_path).exists():
            try:
                from transformers import GenerationConfig

                cfg = GenerationConfig.from_pretrained(model_path).to_dict()
            except Exception:
                cfg = None
        if cfg is None:
            cfg = _default_sampling_for_model(model_path)
            if not cfg:
                return None
        elif not isinstance(cfg, dict) or not cfg.get("do_sample"):
            return None
        elif cfg.get("temperature") is None:
            ds = _default_sampling_for_model(model_path)
            if ds:
                cfg = {**ds, **{k: v for k, v in cfg.items() if v is not None}}
        temp = cfg.get("temperature")
        if temp is None or float(temp) <= 0:
            return None
        out: dict = {"temperature": float(temp), "seed": int(seed)}
        if cfg.get("top_p") is not None and float(cfg["top_p"]) < 1.0:
            out["top_p"] = float(cfg["top_p"])
        if cfg.get("top_k") is not None and int(cfg["top_k"]) > 0:
            out["top_k"] = int(cfg["top_k"])
        if cfg.get("min_p") is not None and float(cfg["min_p"]) > 0.0:
            out["min_p"] = float(cfg["min_p"])
        return out
    val = float(temperature)
    if val <= 0:
        return None
    return {"temperature": val, "seed": int(seed)}



def _norm_session_path(path: str | os.PathLike | None) -> str | None:
    if not path:
        return None if path is None else str(path)
    raw = os.fspath(path)
    if os.path.exists(raw):
        return os.path.realpath(raw)
    return os.path.normpath(raw)

