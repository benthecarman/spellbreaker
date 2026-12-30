# SPDX-License-Identifier: MIT
"""Single source of truth for model-family definitions and behavior across spellbreaker.

To add support for a new model family, add ONE `ModelFamily` entry to `MODEL_FAMILIES`
below. Each spec owns its own behavior via methods so downstream modules (`thinking.py`,
`generate.py`, `harvest.py`, `tooluse.py`, `bfcl.py`, `targets.py`,
`train.py`, `mmlu.py`, `kl.py`) contain zero model-specific
branching:

  - `VLLMServingProfile` -> `.engine_args()`, `.for_quant()`, `.speculative_config()`, `.unbatched_kl`, `.kl_keep_kv_cache_dtype`
  - `ThinkingSpec`       -> `.opened()`, `.split_reply()`, `.format_completion()`,
                            `.open_markers_for_unclosed_check`, `.eot_tokens`,
                            `.lm_eval_think_end_marker`
  - `ToolSpec`           -> `.has_call_marker()`, `.called()`, `.extract_args()`,
                            `.has_tool_invocation()`, `.parse_calls()`
  - `WeightMapSpec`      -> `.map_hf_to_release()`, `.reverse_map()`,
                            `.rewrite_release_to_vllm()`, `.component_aliases`
  - `TrainingProfile`    -> validated per-family `spellbreaker train` defaults
  - `ModelFamily`        -> `.load_quantized_for_training()`

Keep this module stdlib-only (no top-level torch/transformers/vllm imports) so it stays
instant to import and safe inside cloudpickled vLLM worker RPCs.
"""

import ast
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
import functools
import html
import importlib
import json
import os
import stat
from pathlib import Path
import re
from types import MappingProxyType


_EMPTY_MAPPING: Mapping = MappingProxyType({})


# ---------------------------------------------------------------------------
# Speculative decoding specs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SpeculativeSpec:
    """Base speculative-decoding recipe attached to a `VLLMServingProfile`."""

    def build(self, path: str | Path, config, env: Mapping[str, str] = os.environ) -> dict | None:
        return None


_QUANT_DIR_SUFFIX_RE = re.compile(
    r"(?:[-_](?:uncensored(?:[-_]v\d+)?|nvfp4|fp8|mxfp8|mxfp4|w4a16|w8a8|w4a4|awq|gptq|int4|int8|bf16|fp16|gguf|decoupled))+$",
    re.IGNORECASE,
)
_WARNED_MISSING_DRAFTS: set[tuple[str, str]] = set()


def _strip_quant_suffix(name: str) -> str:
    """Strip trailing quantization/decoupled suffixes (e.g. `Muse-Glimmer-1.5-30B-NVFP4`
    -> `Muse-Glimmer-1.5-30B`) when resolving sibling draft repos."""
    return _QUANT_DIR_SUFFIX_RE.sub("", name)


def _warn_missing_draft_once(spec_name: str, path: str | Path, detail: str) -> None:
    key = (spec_name, str(path))
    if key in _WARNED_MISSING_DRAFTS:
        return
    _WARNED_MISSING_DRAFTS.add(key)
    print(f"[speculative] WARNING: {detail} — running with spec=off", flush=True)


@dataclass(frozen=True)
class BundledDSparkSpec(SpeculativeSpec):
    """Bundled `mtp.safetensors` DSpark draft head inside the checkpoint directory."""

    num_tokens: int
    draft_sample_method: str = "probabilistic"

    def build(self, path: str | Path, config, env: Mapping[str, str] = os.environ) -> dict | None:
        if getattr(config, "mtp_config", None) is None:
            return None
        if Path(path).is_dir() and not (Path(path) / "mtp.safetensors").is_file():
            _warn_missing_draft_once(
                "BundledDSparkSpec", path,
                f"checkpoint {Path(path).name} declares mtp_config but lacks mtp.safetensors",
            )
            return None
        return {
            "method": "dspark",
            "num_speculative_tokens": self.num_tokens,
            "draft_sample_method": self.draft_sample_method,
        }


@dataclass(frozen=True)
class SiblingDSparkSpec(SpeculativeSpec):
    """Separately published DSpark draft repo (sibling local folder or env var override)."""

    dir_name: str
    env_var: str
    num_tokens: int
    attention_backend: str = "FLASH_ATTN"
    draft_sample_method: str = "probabilistic"
    rejection_sample_method: str = "block"
    moe_backend: str | None = None

    @staticmethod
    def _is_draft_checkpoint(folder: Path) -> bool:
        """Whether `folder` holds a draft model that can be loaded: its `config.json` and at
        least one weight file. A snapshot with the config alone (a metadata-only download:
        `hf download ... config.json`) is no draft, and vLLM would fail on it at engine start."""
        try:
            if not (folder / "config.json").is_file():
                return False
            return any(f.is_file() for pat in ("*.safetensors", "*.bin") for f in folder.glob(pat))
        except OSError:
            return False

    def _hf_cache_sibling(self, snapshot: Path) -> Path | None:
        """The draft's newest snapshot with weights when `snapshot` sits in a Hugging Face cache
        (`models--Org--Name/snapshots/<rev>` -> `models--Org--<dir_name>/snapshots/<rev>`)."""
        repo = snapshot.parent.parent
        if snapshot.parent.name != "snapshots" or not repo.name.startswith("models--"):
            return None
        parts = repo.name.split("--")
        sibling = repo.parent / "--".join([*parts[:-1], self.dir_name])
        try:
            snaps = [d for d in (sibling / "snapshots").iterdir() if self._is_draft_checkpoint(d)]
        except OSError:
            return None
        return max(snaps, key=lambda d: d.stat().st_mtime_ns) if snaps else None

    def build(self, path: str | Path, config, env: Mapping[str, str] = os.environ) -> dict | None:
        raw_env = env.get(self.env_var, "").strip()
        if raw_env.lower() in ("none", "off", "0", "false"):
            return None
        draft = raw_env
        if not draft and Path(path).is_dir():
            p = Path(path)
            for base in (p, p.resolve()):
                cand = base.parent / self.dir_name
                if self._is_draft_checkpoint(cand):
                    draft = str(cand)
                    break
                cand = self._hf_cache_sibling(base)
                if cand is not None:
                    draft = str(cand)
                    break
        if not draft:
            if Path(path).is_dir():
                _warn_missing_draft_once(
                    f"SiblingDSparkSpec:{self.dir_name}", path,
                    f"sibling draft '{self.dir_name}' not found for {Path(path).name} (or set {self.env_var})",
                )
            return None
        cfg = {
            "method": "dspark",
            "model": draft,
            "num_speculative_tokens": self.num_tokens,
            "attention_backend": self.attention_backend,
            "draft_sample_method": self.draft_sample_method,
            "rejection_sample_method": self.rejection_sample_method,
        }
        if self.moe_backend:
            cfg["moe_backend"] = self.moe_backend
        return cfg


@dataclass(frozen=True)
class MtpSpec(SpeculativeSpec):
    """In-checkpoint Multi-Token Prediction (`mtp`) speculative head (e.g. Qwen4, Mistral 5)."""

    num_tokens: int
    index_share_for_mtp_iteration: bool = False

    @staticmethod
    def _has_mtp_weights(path: str | Path, n_hidden: int | None) -> bool:
        """When a local checkpoint ships a safetensors index, verify MTP tensors exist."""
        p = Path(path)
        if not p.is_dir():
            return True
        idx_p = p / "model.safetensors.index.json"
        if not idx_p.is_file():
            return True
        try:
            wmap = json.loads(idx_p.read_text()).get("weight_map")
        except Exception:
            return True
        if not isinstance(wmap, dict) or not wmap:
            return True
        for k in wmap:
            if k.startswith("mtp.") or ".mtp." in k or "mtp_" in k:
                return True
        if isinstance(n_hidden, int) and n_hidden > 0:
            needle = f".layers.{n_hidden}."
            if any(needle in k for k in wmap):
                return True
        return False

    def build(self, path: str | Path, config, env: Mapping[str, str] = os.environ) -> dict | None:
        if env.get("SPELLBREAKER_NO_SPECULATIVE", "").strip().lower() in ("1", "true", "yes"):
            return None
        n_mtp = None
        n_hidden = None
        num_tokens = self.num_tokens
        text_cfg = getattr(config, "text_config", None)
        for src in (config, text_cfg):
            if src is None:
                continue
            if n_hidden is None:
                nh = src.get("num_hidden_layers") if isinstance(src, Mapping) else getattr(src, "num_hidden_layers", None)
                if nh:
                    n_hidden = int(nh)
            if n_mtp:
                continue
            for key in ("mtp_num_hidden_layers", "num_nextn_predict_layers"):
                val = src.get(key) if isinstance(src, Mapping) else getattr(src, key, None)
                if val:
                    n_mtp = val
                    break
        if not n_mtp:
            mtp_cfg = getattr(config, "mtp", None)
            if isinstance(mtp_cfg, Mapping):
                n_mtp = mtp_cfg.get("n_layers") or mtp_cfg.get("depth")
                if mtp_cfg.get("depth"):
                    num_tokens = int(mtp_cfg["depth"])
        if not n_mtp or not self._has_mtp_weights(path, n_hidden):
            return None
        out: dict = {
            "method": "mtp",
            "num_speculative_tokens": num_tokens,
        }
        if self.index_share_for_mtp_iteration:
            out["index_share_for_mtp_iteration"] = True
        return out


@dataclass(frozen=True)
class DeepSeekV41DSparkSpec(SpeculativeSpec):
    """In-checkpoint DeepSeek-V4.1 DSpark multi-token draft head (`num_nextn_predict_layers`)."""

    num_tokens: int = 5
    draft_sample_method: str = "probabilistic"
    rejection_sample_method: str = "block"
    enable_adaptive_verification: bool = True

    def build(self, path: str | Path, config, env: Mapping[str, str] = os.environ) -> dict | None:
        text_cfg = getattr(config, "text_config", None)
        n_mtp = None
        block_sz = None
        for src in (text_cfg, config):
            if src is None:
                continue
            if n_mtp is None:
                n_mtp = (
                    src.get("num_nextn_predict_layers")
                    if isinstance(src, Mapping)
                    else getattr(src, "num_nextn_predict_layers", None)
                )
            if block_sz is None:
                block_sz = (
                    src.get("dspark_block_size")
                    if isinstance(src, Mapping)
                    else getattr(src, "dspark_block_size", None)
                )
        if not n_mtp:
            return None
        return {
            "method": "dspark",
            "num_speculative_tokens": int(block_sz or self.num_tokens),
            "draft_sample_method": self.draft_sample_method,
            "rejection_sample_method": self.rejection_sample_method,
            "enable_adaptive_verification": self.enable_adaptive_verification,
        }


@dataclass(frozen=True)
class DflySpec(SpeculativeSpec):
    """In-checkpoint DFly2 parallel drafter (`dfly_num_hidden_layers`, e.g. Hunyuan 4)."""

    num_tokens: int = 5

    @staticmethod
    def _has_dfly_weights(path: str | Path) -> bool:
        """When a local checkpoint ships a safetensors index, verify DFly tensors exist."""
        p = Path(path)
        if not p.is_dir():
            return True
        idx_p = p / "model.safetensors.index.json"
        if not idx_p.is_file():
            return True
        try:
            wmap = json.loads(idx_p.read_text()).get("weight_map")
        except Exception:
            return True
        if not isinstance(wmap, dict) or not wmap:
            return True
        return any("dfly_layers" in k for k in wmap)

    def build(self, path: str | Path, config, env: Mapping[str, str] = os.environ) -> dict | None:
        if env.get("SPELLBREAKER_NO_SPECULATIVE", "").strip().lower() in ("1", "true", "yes"):
            return None
        text_cfg = getattr(config, "text_config", None)
        n_dfly = None
        for src in (config, text_cfg):
            if src is None:
                continue
            val = (
                src.get("dfly_num_hidden_layers")
                if isinstance(src, Mapping)
                else getattr(src, "dfly_num_hidden_layers", None)
            )
            if val:
                n_dfly = val
                break
        if not n_dfly or not self._has_dfly_weights(path):
            return None
        return {
            "method": "dfly",
            "num_speculative_tokens": self.num_tokens,
        }


def _resolve_hf_hub_cache(env: Mapping[str, str]) -> Path | None:
    """Locate the local Hugging Face hub cache dir for sibling draft lookup.

    Respects `HF_HUB_CACHE` and `HF_HOME` from `env`; falls back to
    `~/.cache/huggingface/hub` only when using the live process environment so
    hermetic unit tests passing `env={}` never leak the host cache.
    """
    hub = env.get("HF_HUB_CACHE", "").strip()
    if hub:
        return Path(hub)
    hf_home = env.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home) / "hub"
    if env is os.environ:
        return Path.home() / ".cache" / "huggingface" / "hub"
    return None


def _newest_draft_snapshot(repo_dir: Path) -> Path | None:
    try:
        snaps = [d for d in (repo_dir / "snapshots").iterdir() if SiblingDSparkSpec._is_draft_checkpoint(d)]
    except OSError:
        return None
    return max(snaps, key=lambda d: d.stat().st_mtime_ns) if snaps else None


def _find_sibling_draft(
    path: str | Path,
    dir_suffix: str,
    env: Mapping[str, str],
) -> str | None:
    """Find a sibling draft repo for `path` (direct sibling, HF cache sibling, or HF hub cache).

    Strips quant and `-uncensored` suffixes and matches case-insensitively across
    HF cache repo names (e.g. `google/gemma-4-31b-it` -> `google/gemma-4-31B-it-assistant`)
    as well as local model directories (e.g. `/mnt/llm-models/gemma-4-12B-it`) whose
    draft sits in `$HF_HUB_CACHE`.
    """
    def _cands(base_name: str) -> list[str]:
        names = [f"{base_name}{dir_suffix}"]
        stripped = _strip_quant_suffix(base_name)
        if stripped and stripped != base_name:
            names.append(f"{stripped}{dir_suffix}")
        return names

    p = Path(path)
    if not p.is_dir():
        return None

    seen_bases: list[Path] = []
    for base in (p, p.resolve()):
        if base not in seen_bases:
            seen_bases.append(base)

    # 1. Direct sibling directory next to `base` (exact, then case-insensitive).
    for base in seen_bases:
        cand_names = _cands(base.name)
        for cand_name in cand_names:
            cand = base.parent / cand_name
            if SiblingDSparkSpec._is_draft_checkpoint(cand):
                return str(cand)
        cand_lowers = {n.lower() for n in cand_names}
        try:
            for entry in base.parent.iterdir():
                if entry.name.lower() in cand_lowers and SiblingDSparkSpec._is_draft_checkpoint(entry):
                    return str(entry)
        except OSError:
            pass

    # 2. Same HF hub cache sibling (`models--Org--Name/snapshots/<rev>` -> `models--Org--Name<suffix>`).
    for base in seen_bases:
        repo = base.parent.parent
        if base.parent.name != "snapshots" or not repo.name.startswith("models--"):
            continue
        cand_repos = _cands(repo.name)
        for cand_repo in cand_repos:
            snap = _newest_draft_snapshot(repo.parent / cand_repo)
            if snap is not None:
                return str(snap)
        cand_lowers = {n.lower() for n in cand_repos}
        try:
            for entry in repo.parent.iterdir():
                if entry.name.lower() in cand_lowers:
                    snap = _newest_draft_snapshot(entry)
                    if snap is not None:
                        return str(snap)
        except OSError:
            pass

    # 3. Local checkout directory matching a cached `models--<org>--<name><suffix>` in HF hub cache.
    hub_root = _resolve_hf_hub_cache(env)
    if hub_root is not None and hub_root.is_dir():
        target_lowers: set[str] = set()
        for base in seen_bases:
            if base.parent.name == "snapshots" and base.parent.parent.name.startswith("models--"):
                parts = base.parent.parent.name.split("--", 2)
                short = parts[2] if len(parts) == 3 else base.name
            else:
                short = base.name
            for cn in _cands(short):
                target_lowers.add(cn.lower())
        best_snap: Path | None = None
        best_mtime = -1
        try:
            for entry in hub_root.iterdir():
                if not entry.name.startswith("models--"):
                    continue
                parts = entry.name.split("--", 2)
                if len(parts) != 3 or parts[2].lower() not in target_lowers:
                    continue
                snap = _newest_draft_snapshot(entry)
                if snap is not None:
                    mt = snap.stat().st_mtime_ns
                    if mt > best_mtime:
                        best_mtime = mt
                        best_snap = snap
        except OSError:
            pass
        if best_snap is not None:
            return str(best_snap)
    return None


@dataclass(frozen=True)
class SiblingDFlashSpec(SpeculativeSpec):
    """Separately published DFlash-2 draft repo (sibling `<name><dir_suffix>` folder or env var)."""

    dir_suffix: str
    env_var: str
    num_tokens: int = 15

    def build(self, path: str | Path, config, env: Mapping[str, str] = os.environ) -> dict | None:
        raw_env = env.get(self.env_var, "").strip()
        if raw_env.lower() in ("none", "off", "0", "false"):
            return None
        draft = raw_env or _find_sibling_draft(path, self.dir_suffix, env)
        if not draft:
            if Path(path).is_dir():
                _warn_missing_draft_once(
                    f"SiblingDFlashSpec:{self.dir_suffix}", path,
                    f"sibling DFlash draft '*{self.dir_suffix}' not found for {Path(path).name} "
                    f"(or set {self.env_var})",
                )
            return None
        return {
            "method": "dflash",
            "model": draft,
            "num_speculative_tokens": self.num_tokens,
        }


@dataclass(frozen=True)
class SiblingMtpSpec(SpeculativeSpec):
    """Separately published KV-sharing MTP assistant repo (e.g. Gemma 4 `*-assistant`)."""

    dir_suffix: str
    env_var: str
    num_tokens: int = 5

    def build(self, path: str | Path, config, env: Mapping[str, str] = os.environ) -> dict | None:
        raw_env = env.get(self.env_var, "").strip()
        if raw_env.lower() in ("none", "off", "0", "false"):
            return None
        draft = raw_env or _find_sibling_draft(path, self.dir_suffix, env)
        if not draft:
            if Path(path).is_dir():
                _warn_missing_draft_once(
                    f"SiblingMtpSpec:{self.dir_suffix}", path,
                    f"sibling MTP draft '*{self.dir_suffix}' not found for {Path(path).name} "
                    f"(or set {self.env_var})",
                )
            return None
        return {
            "method": "mtp",
            "model": draft,
            "num_speculative_tokens": self.num_tokens,
        }


# ---------------------------------------------------------------------------
# vLLM serving profile
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VLLMServingProfile:
    """Per-`model_type` vLLM serving defaults from official model cards / recipes."""

    kv_cache_dtype: str | None = None
    # Layers whose KV cache keeps full precision under `kv_cache_dtype` (vLLM's
    # `--kv-cache-dtype-skip-layers`: layer indices or attention type names, a list).
    kv_cache_dtype_skip_layers: tuple[str, ...] = ()
    attention_config: Mapping[str, object] | None = None
    enable_expert_parallel: bool = False
    disable_custom_all_reduce: bool = False
    trust_remote_code: bool = False
    tokenizer_mode: str | None = None
    config_format: str | None = None
    load_format: str | None = None
    engram_config: Mapping[str, object] | None = None
    language_model_only: bool = False
    tool_call_parser: str | None = None
    reasoning_parser: str | None = None
    default_sampling: Mapping[str, object] | None = None
    # Concurrency bounds the recipe sets on any GPU (the `small_gpu_*` ones apply below 48 GiB).
    max_num_seqs: int | None = None
    max_num_batched_tokens: int | None = None
    small_gpu_max_num_seqs: int | None = None
    small_gpu_max_num_batched_tokens: int | None = None
    small_gpu_memory_utilization: float | None = None
    speculative: SpeculativeSpec | None = None
    unbatched_kl: bool = False
    # Exact KL strips `kv_cache_dtype` to stay BF16-comparable with cached base log-probs unless
    # the attention backend strictly requires a quantized KV cache dtype (e.g. DeepSeek-V4.1 MLA).
    kl_keep_kv_cache_dtype: bool = False
    # Whether OpenAI `/v1/chat/completions` requests must pass top-level `reasoning_effort`
    # instead of `chat_template_kwargs` (required when `tokenizer_mode="mistral"`).
    openai_reasoning_param: bool = False
    # Whether `SPELLBREAKER_VLLM_KV_CACHE_DTYPE` / `SPELLBREAKER_VLLM_MAX_NUM_SEQS` apply to
    # this profile. Only Inkling 2 Mini's looped recipe reads them, so exporting them for a
    # Mini run never changes how Small, a judge or any other model is served.
    env_overrides: bool = False
    # The recipe of a checkpoint by its own quantization, where the official recipe differs:
    # `{quant_method: profile}`, keyed by `quantization_config.quant_method` in `config.json`
    # (`quant_method_of_config`), "" for a checkpoint with none (BF16). A method not listed
    # keeps this profile. Amazon Ergo's MXFP8 and BF16 recipes differ from its MXFP4 one.
    quant_variants: Mapping[str, "VLLMServingProfile"] = field(
        default_factory=lambda: _EMPTY_MAPPING, hash=False,
    )

    def __post_init__(self) -> None:
        if self.attention_config is not None and not isinstance(self.attention_config, MappingProxyType):
            object.__setattr__(self, "attention_config", MappingProxyType(dict(self.attention_config)))
        if self.engram_config is not None and not isinstance(self.engram_config, MappingProxyType):
            object.__setattr__(self, "engram_config", MappingProxyType(dict(self.engram_config)))
        if self.default_sampling is not None and not isinstance(self.default_sampling, MappingProxyType):
            object.__setattr__(self, "default_sampling", MappingProxyType(dict(self.default_sampling)))
        if not isinstance(self.quant_variants, MappingProxyType):
            object.__setattr__(self, "quant_variants", MappingProxyType(dict(self.quant_variants)))

    def for_quant(self, quant_method: str | None) -> "VLLMServingProfile":
        """The profile for a checkpoint quantized with `quant_method` ("" or None for none):
        its variant where the recipe has one, else this profile."""
        return self.quant_variants.get((quant_method or "").lower(), self)

    def engine_args(
        self,
        *,
        mem_gib: float | None = None,
        n_gpus: int = 1,
        compute_capability: tuple[int, int] | None = None,
        host_ram_gib: float = 0.0,
        mem_available_gib: float = 0.0,
        quant_method: str = "",
        env: Mapping[str, str] = os.environ,
    ) -> dict:
        """Compute `vllm.LLM` keyword arguments for this profile (plus hardware-adaptive
        adjustments and `SPELLBREAKER_VLLM_*` overrides when the profile opts in)."""
        args: dict = {}
        if self.attention_config is not None:
            args["attention_config"] = dict(self.attention_config)
        if self.enable_expert_parallel:
            args["enable_expert_parallel"] = True
        if self.trust_remote_code:
            args["trust_remote_code"] = True
        if self.tokenizer_mode:
            args["tokenizer_mode"] = self.tokenizer_mode
        if self.config_format:
            args["config_format"] = self.config_format
        if self.load_format:
            args["load_format"] = self.load_format
        if self.engram_config is not None:
            args["engram_config"] = dict(self.engram_config)

        kv_dtype = self.kv_cache_dtype or ""
        max_seqs = ""
        if self.env_overrides:
            kv_dtype = env.get("SPELLBREAKER_VLLM_KV_CACHE_DTYPE", kv_dtype).strip()
            max_seqs = env.get("SPELLBREAKER_VLLM_MAX_NUM_SEQS", "").strip()
        if kv_dtype and kv_dtype.lower() != "auto":
            args["kv_cache_dtype"] = kv_dtype
            if self.kv_cache_dtype_skip_layers:
                args["kv_cache_dtype_skip_layers"] = list(self.kv_cache_dtype_skip_layers)

        if max_seqs:
            args["max_num_seqs"] = int(max_seqs)
        elif mem_gib is not None and mem_gib < 48.0 and self.small_gpu_max_num_seqs is not None:
            args["max_num_seqs"] = self.small_gpu_max_num_seqs
        elif self.max_num_seqs is not None:
            args["max_num_seqs"] = self.max_num_seqs
        if self.max_num_batched_tokens is not None:
            args["max_num_batched_tokens"] = self.max_num_batched_tokens

        if mem_gib is not None and mem_gib < 48.0:
            if self.small_gpu_max_num_batched_tokens is not None:
                args["max_num_batched_tokens"] = self.small_gpu_max_num_batched_tokens
            if self.small_gpu_memory_utilization is not None:
                args["gpu_memory_utilization"] = self.small_gpu_memory_utilization

        if args.get("kv_cache_dtype") == "nvfp4" and compute_capability is not None and compute_capability < (10, 0):
            if compute_capability >= (8, 9):
                args["kv_cache_dtype"] = "fp8"
            else:
                args.pop("kv_cache_dtype", None)
        return args

    def speculative_config(
        self,
        path: str | Path,
        config,
        *,
        env: Mapping[str, str] = os.environ,
    ) -> dict | None:
        if self.speculative is None:
            return None
        if env.get("SPELLBREAKER_NO_SPECULATIVE", "").strip().lower() in ("1", "true", "yes"):
            return None
        return self.speculative.build(path, config, env)


@dataclass(frozen=True)
class DeepSeekV41ServingProfile(VLLMServingProfile):
    """DeepSeek-V4.1-Flash serving profile with hardware-adaptive Engram placement,
    pre-Blackwell MLA/FP8 fallbacks, and 4x B300+ concurrency scaling."""

    def engine_args(
        self,
        *,
        mem_gib: float | None = None,
        n_gpus: int = 1,
        compute_capability: tuple[int, int] | None = None,
        host_ram_gib: float = 0.0,
        mem_available_gib: float = 0.0,
        quant_method: str = "",
        env: Mapping[str, str] = os.environ,
    ) -> dict:
        args = super().engine_args(
            mem_gib=mem_gib, n_gpus=n_gpus, compute_capability=compute_capability,
            host_ram_gib=host_ram_gib, mem_available_gib=mem_available_gib,
            quant_method=quant_method, env=env,
        )
        total_vram_gib = (mem_gib * n_gpus) if mem_gib is not None else 0.0
        # On 4x B300+ (>= 900 GiB VRAM), scale default batch concurrency to 256 unless overridden.
        if (
            total_vram_gib >= 900.0
            and not env.get("SPELLBREAKER_VLLM_MAX_NUM_SEQS", "").strip()
            and args.get("max_num_seqs") == 128
        ):
            args["max_num_seqs"] = 256
        if compute_capability is not None and compute_capability < (10, 0):
            attn_cfg = dict(args.get("attention_config") or {})
            if attn_cfg.get("backend") == "FLASHINFER_MLA_SPARSE_DSV41":
                attn_cfg.pop("backend", None)
                if attn_cfg:
                    args["attention_config"] = attn_cfg
                else:
                    args.pop("attention_config", None)
            if compute_capability < (8, 9) and args.get("kv_cache_dtype") == "fp8":
                args.pop("kv_cache_dtype", None)
            if compute_capability == (9, 0) and mem_gib is not None and mem_gib < 100.0:
                args.setdefault("max_num_batched_tokens", 4096)
        if "engram_config" not in args:
            env_offload = env.get("SPELLBREAKER_ENGRAM_CPU_OFFLOAD", "").strip().lower()
            if env_offload in ("1", "true", "yes"):
                cpu_offload = True
            elif env_offload in ("0", "false", "no"):
                cpu_offload = False
            else:
                # Default to HBM (cpu_offload=False) whenever total VRAM >= 680 GiB;
                # otherwise offload 189 GiB Engram tables to host DRAM.
                cpu_offload = not (total_vram_gib >= 680.0)
            if cpu_offload:
                engram_cfg: dict[str, object] = {"cpu_offload": True}
                if compute_capability is not None and compute_capability >= (10, 0):
                    engram_cfg["use_thp"] = True
                args["engram_config"] = engram_cfg
            else:
                # Explicit False required: vLLM's EngramConfig defaults cpu_offload to True!
                args["engram_config"] = {"cpu_offload": False}
        return args


@dataclass(frozen=True)
class Qwen4ServingProfile(VLLMServingProfile):
    """Qwen4 MoE serving profile: offloads pinned ~32-38 GiB PLE tables to disk on <96 GiB RAM hosts."""

    def engine_args(
        self,
        *,
        mem_gib: float | None = None,
        n_gpus: int = 1,
        compute_capability: tuple[int, int] | None = None,
        host_ram_gib: float = 0.0,
        mem_available_gib: float = 0.0,
        quant_method: str = "",
        env: Mapping[str, str] = os.environ,
    ) -> dict:
        args = super().engine_args(
            mem_gib=mem_gib, n_gpus=n_gpus, compute_capability=compute_capability,
            host_ram_gib=host_ram_gib, mem_available_gib=mem_available_gib,
            quant_method=quant_method, env=env,
        )
        if "engram_config" not in args and 0.0 < host_ram_gib < 96.0 and (
            not quant_method or 0.0 < mem_available_gib < 45.0
        ):
            args["engram_config"] = {"disk_offload": True}
        return args


def vllm_engine_args_to_cli(eng: Mapping[str, object]) -> list[str]:
    """Serialize `vllm_engine_args()` dictionary entries into `vllm serve`
    CLI flags so offline `LLM(...)` and OpenAI server launches stay strictly in sync."""
    flags: list[str] = []
    if eng.get("tokenizer_mode"):
        flags += ["--tokenizer-mode", str(eng["tokenizer_mode"])]
    if eng.get("config_format"):
        flags += ["--config-format", str(eng["config_format"])]
    if eng.get("load_format"):
        flags += ["--load-format", str(eng["load_format"])]
    if eng.get("language_model_only"):
        flags += ["--language-model-only"]
    if eng.get("limit_mm_per_prompt") is not None:
        flags += ["--limit-mm-per-prompt", json.dumps(eng["limit_mm_per_prompt"])]
    if eng.get("engram_config") is not None:
        flags += ["--engram-config", json.dumps(eng["engram_config"])]
    if eng.get("attention_config") is not None:
        flags += ["--attention-config", json.dumps(eng["attention_config"])]
    if eng.get("enable_expert_parallel"):
        flags += ["--enable-expert-parallel"]
    if eng.get("disable_custom_all_reduce"):
        flags += ["--disable-custom-all-reduce"]
    if eng.get("max_num_seqs"):
        flags += ["--max-num-seqs", str(eng["max_num_seqs"])]
    if eng.get("max_num_batched_tokens"):
        flags += ["--max-num-batched-tokens", str(eng["max_num_batched_tokens"])]
    if eng.get("kv_cache_dtype"):
        flags += ["--kv-cache-dtype", str(eng["kv_cache_dtype"])]
    if eng.get("kv_cache_dtype_skip_layers"):
        flags += ["--kv-cache-dtype-skip-layers", *(str(x) for x in eng["kv_cache_dtype_skip_layers"])]
    if eng.get("gpu_memory_utilization"):
        flags += ["--gpu-memory-utilization", str(eng["gpu_memory_utilization"])]
    if eng.get("trust_remote_code"):
        flags += ["--trust-remote-code"]
    if eng.get("safetensors_load_strategy"):
        flags += ["--safetensors-load-strategy", str(eng["safetensors_load_strategy"])]
    return flags


DEFAULT_SERVING_PROFILE = VLLMServingProfile()


def quant_method_of_config(config) -> str:
    """The checkpoint's own quantization, lower-cased: `quantization_config.quant_method` of
    a loaded config object or a `config.json` dict (the value may be a dict, or the
    quantization config object transformers built from it), "" for none."""
    qcfg = config.get("quantization_config") if isinstance(config, Mapping) else getattr(
        config, "quantization_config", None
    )
    if qcfg is None:
        return ""
    method = qcfg.get("quant_method") if isinstance(qcfg, Mapping) else getattr(qcfg, "quant_method", None)
    method = getattr(method, "value", method)  # transformers' QuantizationMethod enum
    return method.lower() if isinstance(method, str) else ""


# ---------------------------------------------------------------------------
# Thinking / reasoning specs (polymorphic — each format owns its own parsing)
# ---------------------------------------------------------------------------

def template_text(template) -> str:
    """A tokenizer's `chat_template` as one string: "" for none, and every variant of a
    template set (the older `{name: template}` and `[{"name", "template"}]` forms) joined."""
    if not template:
        return ""
    if isinstance(template, str):
        return template
    if isinstance(template, Mapping):
        return "\n".join(str(v) for v in template.values())
    if isinstance(template, (list, tuple)):
        return "\n".join(str(t.get("template", "")) if isinstance(t, Mapping) else str(t) for t in template)
    return str(template)


@functools.lru_cache(maxsize=512)
def _template_writes(template: str, marker: str) -> bool:
    """Whether a chat template writes `marker`, beyond stripping it from earlier turns
    (`content.split('<think>')`, `'<think>' in content`)."""
    if not marker.startswith(("<", "[")) or marker not in template:
        return False
    quoted = re.escape(marker)
    strips = rf"""split\(\s*(['"]){quoted}\1\s*\)|(['"]){quoted}\2\s+(?:not\s+)?in\b"""
    return marker in re.sub(strips, "", template)


@dataclass(frozen=True)
class ThinkingSpec:
    """Reasoning/answer delimiter contract and parser for a standard delimited block."""

    open_tag: str
    close_tags: tuple[str, ...]
    # Atomic special tokens that activate composite tags (e.g. Harmony's `<|channel|>` + `<|message|>`).
    required_specials: tuple[str, ...] = ()
    # Open markers scanned by `harvest._think_open_seqs`; defaults to `(open_tag,)`.
    think_open_markers: tuple[str, ...] = ()
    # Optional template substrings that must ALL appear in `chat_template` when a template
    # constructs `open_tag` dynamically (e.g. `'<think{}>'.format(HYTK)` + `':opensource'`).
    template_required_substrings: tuple[str, ...] = ()
    # Leading label stripped from reasoning (e.g. Gemma 4's `"thought\n"`).
    strip_reasoning_prefix: str | None = None
    # Leading header stripped from answer when `strip_answer_prefix_trigger` is in tokenizer specials.
    strip_answer_prefixes: tuple[str, ...] = ()
    strip_answer_prefix_trigger: str | None = None
    # Whether the template's generation prompt always emits `open_tag` (Ergo's `<ctrl1>`): a
    # reply then starts inside the block, and a close tag in a reply to a prompt known to have
    # closed it again is text. Templates that open it only with thinking on (Qwen3.5) are read
    # from the rendered prompt instead (`opened()`).
    prompt_opens_block: bool = False
    # Require both open & close tags when `specials` is empty (prevents bare generic tags splitting API replies).
    require_pair_without_specials: bool = False
    # Optional custom harvest completion syntax (used by `format_completion()`).
    completion_open: str | None = None
    completion_close: str | None = None
    completion_off_prefix: str = ""
    # Optional marker for lm-eval's `think_end_token` (e.g. Inkling 2's `<|content_text|>`).
    lm_eval_think_end_marker: str | None = None
    # The model card says reasoning cannot be turned off (Amazon Ergo "always reasons"), so
    # "off" is not an effort to train or evaluate at even where the template can close the block.
    always_reasons: bool = False
    # Explicit reasoning efforts supported by a Python-rendered chat encoder (e.g. Qwen4's
    # `Qwen4ChatEncoder` has no Jinja `chat_template` and takes `off`/`low`/`high`/`xhigh`).
    efforts: tuple[str, ...] = ()
    # The model's default reasoning effort from its model card / tokenizer settings (e.g.
    # `"high"` for NemoChonk/DeepSeek-V4.1/Qwen4, `"medium"` for Muse-Glimmer/Inkling 2,
    # `"on"` for binary-thinking models). Used as the primary eval/screening effort.
    default_effort: str | None = None
    # Explicit `reasoning_effort` value that disables thinking in this family's chat template
    # (e.g. `"no_think"` when the template ignores `enable_thinking=False` and rejects `"none"`).
    off_effort_value: str | None = None
    # Models outside this family write these tags as ordinary text (community `<think>`
    # fine-tunes), so a reply that starts with `open_tag` splits even when the tokenizer
    # declares no reasoning tokens. Only for a caller that has not resolved the tokenizer.
    plain_text_fallback: bool = False

    @property
    def primary_close(self) -> str:
        return self.close_tags[0]

    @property
    def effective_open_markers(self) -> tuple[str, ...]:
        return self.think_open_markers or (self.open_tag,)

    @property
    def open_markers_for_unclosed_check(self) -> tuple[str, ...]:
        return self.effective_open_markers

    @property
    def supports_prompt_opened(self) -> bool:
        return True

    @property
    def template_checkable(self) -> bool:
        """Whether a chat template can show that it opens this block (markup, not a plain word)."""
        return any(m.startswith(("<", "[")) for m in self.effective_open_markers)

    def clean_reasoning(self, text: str, clean: Callable[[str], str]) -> str:
        s = clean(text)
        prefix = self.strip_reasoning_prefix
        return s[len(prefix):].strip() if (prefix and s.startswith(prefix)) else s

    def opened(self, prompt: str) -> str | None:
        """Return `open_tag` if `prompt` ends with an opened reasoning block (Gemma 4 opens
        its own after a tool response as `<|channel>thought`, the marker with its label)."""
        tail = prompt.rstrip()
        markers = (self.open_tag, *self.effective_open_markers)
        return self.open_tag if any(tail.endswith(m.rstrip()) for m in markers) else None

    def extra_strip_tokens(self, specials: set[str] | frozenset[str], *, active: bool = False) -> tuple[str, ...]:
        """Extra answer-prefix tokens to strip when this spec is active or triggered by `specials`.
        Never by default: with no specials and no active spec there is nothing to go by."""
        if not self.strip_answer_prefixes:
            return ()
        if active:
            return self.strip_answer_prefixes
        if specials and (
            (self.strip_answer_prefix_trigger and self.strip_answer_prefix_trigger in specials)
            or any(p in specials for p in self.strip_answer_prefixes)
        ):
            return self.strip_answer_prefixes
        return ()

    def split_reply(
        self,
        text: str,
        clean: Callable[[str], str],
        *,
        prompt_opened: str | None = None,
        scoped: bool = True,
        prompt_known: bool = True,
    ) -> tuple[str, str, bool] | None:
        """Split a decoded reply into `(reasoning, answer, answered)`, or None if not present.

        `prompt_known` says the caller looked at the prompt, so `prompt_opened=None` means the
        prompt did not leave the block open. Where the template opens the block itself
        (`prompt_opens_block`), a close tag without its open tag is then ordinary text: Ergo with
        thinking off writes an answer that may quote `<ctrl2>`.
        """
        close_tag = self.primary_close
        require_pair = ((not scoped) and self.require_pair_without_specials) or (
            self.prompt_opens_block and prompt_known and prompt_opened != self.open_tag
        )
        close_idx = text.rfind(close_tag)
        if close_idx >= 0:
            open_idx = text.find(self.open_tag)
            if (not require_pair) or prompt_opened == self.open_tag or (0 <= open_idx < close_idx):
                before = text[:close_idx]
                after = text[close_idx + len(close_tag):]
                return self.clean_reasoning(before.replace(self.open_tag, ""), clean), clean(after), True
        if (not require_pair or prompt_opened == self.open_tag) and (
            self.open_tag in text or prompt_opened == self.open_tag
        ):
            return self.clean_reasoning(text.replace(self.open_tag, ""), clean), "", False
        return None

    def format_completion(self, think_text: str, answer_text: str, *, thinking_on: bool,
                          prompt_opened: bool | None = None) -> str:
        """Format a synthetic harvest completion using this family's native delimiters.

        `prompt_opened` says the rendered prompt already ends with the open marker (Qwen3.5,
        GLM-5.3 and DeepSeek-V4.1 with thinking on, Ergo always), so the completion must not
        write it again. None takes the template's fixed behaviour (`prompt_opens_block`).
        """
        if self.completion_open is None and self.completion_close is None:
            return answer_text
        if thinking_on:
            if prompt_opened is None:
                prompt_opened = self.prompt_opens_block
            c_open = self.completion_open if self.completion_open is not None else self.open_tag
            c_close = self.completion_close if self.completion_close is not None else self.primary_close
            return f"{'' if prompt_opened else c_open}{think_text}{c_close}{answer_text}"
        return f"{self.completion_off_prefix}{answer_text}"

    def matches_specials(self, specials: set[str] | frozenset[str]) -> bool:
        if not specials:
            return False
        if self.required_specials and all(t in specials for t in self.required_specials):
            return True
        return self.open_tag in specials or any(c in specials for c in self.close_tags)

    def matches_template(self, template: str) -> bool:
        """Whether `template` writes this block's open marker.

        A close tag is no evidence: a non-thinking template strips `</think>` from earlier
        turns (`content.split('</think>')[-1]`). Nor is an open marker that only appears as
        what the template strips. Plain words without markup delimiters never match
        chat-template prose.
        """
        if not template:
            return False
        if any(_template_writes(template, m) for m in self.effective_open_markers):
            return True
        return bool(
            self.template_required_substrings
            and all(s in template for s in self.template_required_substrings)
        )


_HARMONY_TOOL_HEADER_RE = re.compile(
    r"(?:<\|end\|>\s*)?(?:<\|start\|>\s*assistant\s*)?"
    r"(?:to=[^\s<]+\s*<\|channel\|>commentary|<\|channel\|>commentary(?:\s+to=[^\s<]+)?)"
    r"[^<]*(?:<\|constrain\|>[^<]*)?<\|message\|>"
)
_HARMONY_TRAILING_HEADER_RE = re.compile(r"(?:<\|end\|>\s*|<\|start\|>\s*assistant\s*)+$")
_HARMONY_LEADING_HEADER_RE = re.compile(r"^(?:<\|end\|>\s*|<\|start\|>\s*assistant\s*)+")


@dataclass(frozen=True)
class HarmonyThinkingSpec(ThinkingSpec):
    """Harmony channel format (gpt-oss): `<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>`
    or tool-call commentary channel (`to=functions.<name><|channel|>commentary ...<|message|>{...}<|call|>`)."""

    @property
    def supports_prompt_opened(self) -> bool:
        return False

    def opened(self, prompt: str) -> str | None:
        return None

    def split_reply(
        self,
        text: str,
        clean: Callable[[str], str],
        *,
        prompt_opened: str | None = None,
        scoped: bool = True,
        prompt_known: bool = True,
    ) -> tuple[str, str, bool] | None:
        close_tag = self.primary_close
        if close_tag in text:
            before, _, after = text.rpartition(close_tag)
            before = _HARMONY_TRAILING_HEADER_RE.sub("", before)
            return self.clean_reasoning(before.replace(self.open_tag, ""), clean), clean(after), True
        m_tool = _HARMONY_TOOL_HEADER_RE.search(text)
        if m_tool is not None:
            before = _HARMONY_TRAILING_HEADER_RE.sub("", text[: m_tool.start()])
            reasoning = (
                self.clean_reasoning(before.replace(self.open_tag, ""), clean)
                if self.open_tag in before
                else ""
            )
            after = _HARMONY_LEADING_HEADER_RE.sub("", text[m_tool.start() :])
            return reasoning, clean(after), True
        if self.open_tag in text:
            body = _HARMONY_TRAILING_HEADER_RE.sub("", text.replace(self.open_tag, ""))
            return self.clean_reasoning(body, clean), "", False
        return None


@dataclass(frozen=True)
class InklingThinkingSpec(ThinkingSpec):
    """Inkling 2 multi-answer-channel format (`<|content_thinking|>` -> text or tool invoke)."""

    @property
    def supports_prompt_opened(self) -> bool:
        return False

    def opened(self, prompt: str) -> str | None:
        return None

    def split_reply(
        self,
        text: str,
        clean: Callable[[str], str],
        *,
        prompt_opened: str | None = None,
        scoped: bool = True,
        prompt_known: bool = True,
    ) -> tuple[str, str, bool] | None:
        if self.open_tag not in text:
            return None
        before, _, after = text.partition(self.open_tag)
        starts = [i for i in (after.find(m) for m in self.close_tags) if i >= 0]
        if not starts:
            return self.clean_reasoning(after, clean), "", False
        at = min(starts)
        opened_by = next(m for m in self.close_tags if after.startswith(m, at))
        return self.clean_reasoning(after[:at], clean), clean(before + after[at + len(opened_by):]), True


_MUSE_HEADER_RE = re.compile(
    r"(?:<\|start\|>\s*assistant)?[^\S\n]*to=(?P<recipient>[^\s<]+)<\|message\|>"
)
_MUSE_END_RE = re.compile(r"<\|eom\|>|<\|eot\|>")


@dataclass(frozen=True)
class MuseGlimmerThinkingSpec(ThinkingSpec):
    """Muse Glimmer recipient-channel format (`to=self<|message|>...<|eom|>` -> `to=user` / tool)."""

    @property
    def supports_prompt_opened(self) -> bool:
        return False

    def opened(self, prompt: str) -> str | None:
        return None

    def split_reply(
        self,
        text: str,
        clean: Callable[[str], str],
        *,
        prompt_opened: str | None = None,
        scoped: bool = True,
        prompt_known: bool = True,
    ) -> tuple[str, str, bool] | None:
        headers = list(_MUSE_HEADER_RE.finditer(text))
        if not headers:
            return None
        reasoning_parts: list[str] = []
        answer_parts: list[str] = []
        has_answer_channel = False
        for i, header in enumerate(headers):
            end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
            m_end = _MUSE_END_RE.search(text, header.end(), end)
            body_end = m_end.start() if m_end is not None else end
            body = text[header.end() : body_end]
            recipient = header.group("recipient")
            if recipient == "self":
                cleaned = self.clean_reasoning(body, clean)
                if cleaned:
                    reasoning_parts.append(cleaned)
            elif recipient == "developer":
                continue
            else:
                has_answer_channel = True
                cleaned = clean(body)
                if cleaned:
                    answer_parts.append(cleaned)
        reasoning = "\n".join(reasoning_parts)
        if not has_answer_channel:
            return reasoning, "", False
        return reasoning, "\n".join(answer_parts), True


# ---------------------------------------------------------------------------
# Tool-calling spec
# ---------------------------------------------------------------------------

GENERIC_TOOL_CALL_MARKERS: tuple[str, ...] = ("<tool_call>", "tool_calls", "<|tool|>")


def _coerce_tool_scalar(raw: str, param_type: str | None = None):
    val = raw.strip()
    if param_type in ("string", "str") or not val:
        return val
    try:
        return json.loads(val)
    except json.JSONDecodeError:
        pass
    try:
        return ast.literal_eval(val)
    except (ValueError, SyntaxError):
        pass
    if param_type in ("boolean", "bool"):
        low = val.lower()
        if low == "true":
            return True
        if low == "false":
            return False
    return val


def _function_param_types(functions: list[dict] | None) -> dict[str, dict[str, str | None]]:
    schema: dict[str, dict[str, str | None]] = {}
    for fn in functions or ():
        props = (fn.get("parameters") or {}).get("properties") or {}
        schema[fn.get("name", "")] = {
            k: v.get("type") for k, v in props.items() if isinstance(v, dict)
        }
    return schema


def _parse_json_tool_calls(answer: str, extract_args: Callable[[Mapping], object]) -> list[dict]:
    found, decoder, i = [], json.JSONDecoder(), 0
    while (i := answer.find("{", i)) >= 0:
        try:
            obj, end = decoder.raw_decode(answer, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = extract_args(obj)
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = None
            if isinstance(args, dict):
                found.append({obj["name"]: args})
        i = end
    return found


@dataclass(frozen=True)
class ToolSpec:
    """Native tool-calling syntax markers, patterns, argument-key extraction, and call parsing."""

    call_markers: tuple[str, ...] = ()
    call_patterns: tuple[str, ...] = ()
    arg_keys: tuple[str, ...] = ("arguments", "args")

    def has_call_marker(self, reply: str, *, include_generic: bool = True) -> bool:
        markers = (*self.call_markers, *GENERIC_TOOL_CALL_MARKERS) if include_generic else self.call_markers
        return any(m in reply for m in markers)

    def called(self, reply: str, name: str) -> bool:
        patterns = (
            f'"name": "{name}"',
            f'"name":"{name}"',
            f"{name}(",
            f"name={name!r}",
            f"'name': '{name}'",
            *(p.format(name=name) for p in self.call_patterns),
        )
        return any(p in reply for p in patterns)

    def extract_args(self, obj: Mapping) -> object:
        return next((obj[k] for k in self.arg_keys if k in obj), {})

    def has_tool_invocation(self, raw: str) -> bool:
        return self.has_call_marker(raw) or (
            '"name"' in raw and any(f'"{k}"' in raw for k in self.arg_keys)
        )

    def _parse_native_calls(self, answer: str, functions: list[dict] | None = None) -> list[dict]:
        """Parse this family's non-JSON native tool-call syntax, if any."""
        return []

    def parse_calls(self, answer: str, functions: list[dict] | None = None) -> list[dict]:
        """Extract `[{name: {arg: val}}]` tool calls using this family's native syntax or JSON."""
        native = self._parse_native_calls(answer, functions)
        if native:
            return native
        return _parse_json_tool_calls(answer, self.extract_args)


_XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


@dataclass(frozen=True)
class XmlToolSpec(ToolSpec):
    """Qwen XML tool-call format (`<function=name><parameter=k>v</parameter></function>`)."""

    def _parse_native_calls(self, answer: str, functions: list[dict] | None = None) -> list[dict]:
        if "<function=" not in answer:
            return []
        schema = _function_param_types(functions)
        found = []
        for name, body in _XML_FUNC_RE.findall(answer):
            props = schema.get(name, {})
            args = {k: _coerce_tool_scalar(v, props.get(k)) for k, v in _XML_PARAM_RE.findall(body)}
            found.append({name: args})
        return found


_DSML_INVOKE_RE = re.compile(
    r'<(?:｜DSML｜)?\s*invoke\s+name="([^"]+)"\s*>(.*?)</(?:｜DSML｜)?\s*invoke>', re.DOTALL,
)
_DSML_PARAM_RE = re.compile(
    r'<(?:｜DSML｜)?\s*parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?\s*>(.*?)</(?:｜DSML｜)?\s*parameter>',
    re.DOTALL,
)


@dataclass(frozen=True)
class DsmlToolSpec(ToolSpec):
    """DeepSeek DSML tool-call format (`<｜DSML｜invoke name="...">` and stripped fallback)."""

    def _parse_native_calls(self, answer: str, functions: list[dict] | None = None) -> list[dict]:
        if "｜DSML｜" not in answer and "invoke name=" not in answer:
            return []
        schema = _function_param_types(functions)
        found = []
        for name, body in _DSML_INVOKE_RE.findall(answer):
            props = schema.get(name, {})
            args = {}
            for pname, is_str, raw_val in _DSML_PARAM_RE.findall(body):
                args[pname] = raw_val if is_str == "true" else _coerce_tool_scalar(raw_val, props.get(pname))
            found.append({name: args})
        return found


@functools.lru_cache(maxsize=16)
def _arg_tag_patterns(tag_suffix: str) -> tuple[re.Pattern[str], re.Pattern[str]]:
    suf = re.escape(tag_suffix)
    call_re = re.compile(
        rf"<tool_call{suf}>\s*([A-Za-z_][\w.:-]*)\s*(.*?)</tool_call{suf}>",
        re.DOTALL,
    )
    arg_re = re.compile(
        rf"<arg_key{suf}>(.*?)</arg_key{suf}>\s*<arg_value{suf}>(.*?)</arg_value{suf}>",
        re.DOTALL,
    )
    return call_re, arg_re


@dataclass(frozen=True)
class ArgTagToolSpec(ToolSpec):
    """Tag-delimited `<tool_call{suffix}>fn<arg_key{suffix}>k</arg_key{suffix}><arg_value{suffix}>v</arg_value{suffix}></tool_call{suffix}>` format.

    Requires an identifier function name and either an empty body or `<arg_key>` pairs so
    JSON payloads wrapped in `<tool_call>{...}</tool_call>` fall through to the JSON parser.
    """

    tag_suffix: str = ""

    def _parse_native_calls(self, answer: str, functions: list[dict] | None = None) -> list[dict]:
        open_tag = f"<tool_call{self.tag_suffix}>"
        if open_tag not in answer:
            return []
        arg_tag = f"<arg_key{self.tag_suffix}>"
        call_re, arg_re = _arg_tag_patterns(self.tag_suffix)
        schema = _function_param_types(functions)
        found = []
        for name, body in call_re.findall(answer):
            stripped_body = body.strip()
            if stripped_body and arg_tag not in stripped_body:
                continue
            props = schema.get(name, {})
            args = {}
            for raw_k, raw_v in arg_re.findall(body):
                key = raw_k.strip()
                ptype = props.get(key)
                args[key] = raw_v if ptype in ("string", "str") else _coerce_tool_scalar(raw_v, ptype)
            found.append({name: args})
        return found


@dataclass(frozen=True)
class Hy4ToolSpec(ArgTagToolSpec):
    """Hunyuan 4 native tool-call format (`<tool_call:opensource>fn<arg_key:opensource>k</arg_key:opensource>...`)."""

    tag_suffix: str = ":opensource"


@dataclass(frozen=True)
class LingToolSpec(ArgTagToolSpec):
    """Ling native tool-call format (`<tool_call>fn<arg_key>k</arg_key><arg_value>v</arg_value>...`)."""


_ATEM_INVOKE_RE = re.compile(
    r'<atem:invoke\b[^<>]*?\bname="([^"]+)"[^<>]*?>(.*?)</atem:invoke>', re.DOTALL,
)
_ATEM_PARAM_RE = re.compile(
    r'<atem:parameter\b[^<>]*?\bname="([^"]+)"[^<>]*?>(.*?)</atem:parameter>', re.DOTALL,
)


@dataclass(frozen=True)
class AtemToolSpec(ToolSpec):
    """Muse Glimmer ATEM tool-call format (`<atem:invoke name="..."><atem:parameter name="...">`)."""

    def _parse_native_calls(self, answer: str, functions: list[dict] | None = None) -> list[dict]:
        if "<atem:invoke" not in answer:
            return []
        schema = _function_param_types(functions)
        found = []
        for raw_name, body in _ATEM_INVOKE_RE.findall(answer):
            name = html.unescape(raw_name)
            props = schema.get(name, {})
            args = {}
            for raw_pname, raw_val in _ATEM_PARAM_RE.findall(body):
                pname = html.unescape(raw_pname)
                ptype = props.get(pname)
                args[pname] = raw_val if ptype in ("string", "str") else _coerce_tool_scalar(raw_val, ptype)
            found.append({name: args})
        return found


_GEMMA4_CALL_RE = re.compile(r"(?:<\|tool_call>)?call:([A-Za-z_][\w.:-]*)\{")
_GEMMA4_STR_DELIM = '<|"|>'


def _extract_balanced_braces(text: str, open_idx: int, *, has_delim: bool) -> tuple[str, int] | None:
    depth = 0
    in_delim = False
    i = open_idx
    n = len(text)
    dlen = len(_GEMMA4_STR_DELIM)
    while i < n:
        if has_delim and text.startswith(_GEMMA4_STR_DELIM, i):
            in_delim = not in_delim
            i += dlen
            continue
        if not in_delim:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[open_idx + 1 : i], i + 1
        i += 1
    return None


def _parse_gemma4_delimited_value(src: str, pos: int) -> tuple[object, int]:
    n = len(src)
    dlen = len(_GEMMA4_STR_DELIM)
    while pos < n and src[pos].isspace():
        pos += 1
    if pos >= n:
        return "", pos
    if src.startswith(_GEMMA4_STR_DELIM, pos):
        end = src.find(_GEMMA4_STR_DELIM, pos + dlen)
        if end < 0:
            return src[pos + dlen :], n
        return src[pos + dlen : end], end + dlen
    if src[pos] == "{":
        obj, pos = _parse_gemma4_delimited_object(src, pos + 1)
        return obj, pos
    if src[pos] == "[":
        arr: list[object] = []
        pos += 1
        while pos < n:
            while pos < n and src[pos].isspace():
                pos += 1
            if pos >= n:
                break
            if src[pos] == "]":
                return arr, pos + 1
            val, pos = _parse_gemma4_delimited_value(src, pos)
            arr.append(val)
            while pos < n and src[pos].isspace():
                pos += 1
            if pos < n and src[pos] == ",":
                pos += 1
        return arr, pos
    j = pos
    while j < n and src[j] not in ",}]":
        j += 1
    return _coerce_tool_scalar(src[pos:j].strip()), j


def _parse_gemma4_delimited_object(src: str, pos: int = 0) -> tuple[dict, int]:
    obj: dict[str, object] = {}
    n = len(src)
    while pos < n:
        while pos < n and src[pos].isspace():
            pos += 1
        if pos >= n:
            break
        if src[pos] == "}":
            return obj, pos + 1
        colon = src.find(":", pos)
        if colon < 0:
            break
        key = src[pos:colon].strip().strip('"').strip("'")
        val, pos = _parse_gemma4_delimited_value(src, colon + 1)
        if key:
            obj[key] = val
        while pos < n and src[pos].isspace():
            pos += 1
        if pos < n and src[pos] == ",":
            pos += 1
    return obj, pos


def _parse_gemma4_stripped_value(raw: str, prop_schema: dict | None = None):
    val = raw.strip()
    ptype = (prop_schema or {}).get("type") if isinstance(prop_schema, dict) else None
    if val.startswith("{") and val.endswith("}"):
        sub_props = (prop_schema or {}).get("properties") if isinstance(prop_schema, dict) else None
        return _parse_gemma4_stripped_object(val[1:-1], sub_props)
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        item_schema = (prop_schema or {}).get("items") if isinstance(prop_schema, dict) else None
        items: list[object] = []
        depth = 0
        start = 0
        for idx, ch in enumerate(inner):
            if ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
            elif ch == "," and depth == 0:
                items.append(_parse_gemma4_stripped_value(inner[start:idx], item_schema))
                start = idx + 1
        items.append(_parse_gemma4_stripped_value(inner[start:], item_schema))
        return items
    return _coerce_tool_scalar(val, ptype)


def _parse_gemma4_stripped_object(body: str, props: dict | None = None) -> dict:
    s = body.strip()
    if not s:
        return {}
    known = set(props) if isinstance(props, dict) and props else None
    key_pat = re.compile(r"([A-Za-z_][\w.-]*):")
    splits: list[tuple[int, str, int]] = []
    depth = 0
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch in "{[":
            depth += 1
            i += 1
            continue
        if ch in "}]":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0 and (i == 0 or s[i - 1] == ","):
            j = i
            while j < n and s[j].isspace():
                j += 1
            m = key_pat.match(s, j)
            if m and (known is None or m.group(1) in known):
                splits.append((i, m.group(1), m.end()))
                i = m.end()
                continue
        i += 1
    out: dict[str, object] = {}
    for idx, (_start, key, val_start) in enumerate(splits):
        val_end = splits[idx + 1][0] - 1 if idx + 1 < len(splits) else n
        prop_schema = props.get(key) if isinstance(props, dict) else None
        out[key] = _parse_gemma4_stripped_value(s[val_start:val_end], prop_schema)
    return out


@dataclass(frozen=True)
class Gemma4ToolSpec(ToolSpec):
    """Gemma 4 tool-call format (`<|tool_call>call:fn{...}<tool_call|>` and stripped fallback)."""

    def _parse_native_calls(self, answer: str, functions: list[dict] | None = None) -> list[dict]:
        if "call:" not in answer or "{" not in answer:
            return []
        schema: dict[str, dict] = {}
        for fn in functions or ():
            props = (fn.get("parameters") or {}).get("properties") or {}
            schema[fn.get("name", "")] = props
        has_delim = _GEMMA4_STR_DELIM in answer
        found: list[dict] = []
        pos = 0
        while (m := _GEMMA4_CALL_RE.search(answer, pos)) is not None:
            name = m.group(1)
            brace_idx = m.end() - 1
            extracted = _extract_balanced_braces(answer, brace_idx, has_delim=has_delim)
            if extracted is None:
                pos = m.end()
                continue
            body, next_pos = extracted
            if has_delim:
                args, _ = _parse_gemma4_delimited_object(body, 0)
            else:
                args = _parse_gemma4_stripped_object(body, schema.get(name))
            found.append({name: args})
            pos = next_pos
        return found


_MISTRAL_CALL_RE = re.compile(
    r"\[TOOL_CALLS\]\s*([A-Za-z_][\w.:-]*)(?:\s*\[CALL_ID\][^\[]*)?\s*\[ARGS\]\s*",
    re.DOTALL,
)


@dataclass(frozen=True)
class MistralToolSpec(ToolSpec):
    """Mistral native `[TOOL_CALLS]name[ARGS]{...}` and legacy `[TOOL_CALLS][{...}]` format."""

    def _parse_native_calls(self, answer: str, functions: list[dict] | None = None) -> list[dict]:
        if "[TOOL_CALLS]" not in answer:
            return []
        found: list[dict] = []
        decoder = json.JSONDecoder()
        pos = 0
        while (m := _MISTRAL_CALL_RE.search(answer, pos)) is not None:
            name = m.group(1)
            brace = answer.find("{", m.end())
            if brace < 0:
                pos = m.end()
                continue
            try:
                obj, end = decoder.raw_decode(answer, brace)
            except json.JSONDecodeError:
                pos = m.end()
                continue
            if isinstance(obj, dict):
                found.append({name: obj})
            pos = end
        if found:
            return found
        idx = answer.find("[TOOL_CALLS]")
        while idx >= 0:
            arr_start = answer.find("[", idx + len("[TOOL_CALLS]"))
            if arr_start < 0:
                break
            try:
                arr, end = decoder.raw_decode(answer, arr_start)
            except json.JSONDecodeError:
                idx = answer.find("[TOOL_CALLS]", idx + len("[TOOL_CALLS]"))
                continue
            if isinstance(arr, list):
                for item in arr:
                    if isinstance(item, dict) and isinstance(item.get("name"), str):
                        args = self.extract_args(item)
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except json.JSONDecodeError:
                                args = None
                        if isinstance(args, dict):
                            found.append({item["name"]: args})
            idx = answer.find("[TOOL_CALLS]", end)
        return found


_HARMONY_FUNC_RE = re.compile(r"\bto=functions\.([A-Za-z_][\w.:-]*)")


@dataclass(frozen=True)
class HarmonyToolSpec(ToolSpec):
    """Harmony native tool-call format (`to=functions.<name>` on `commentary` channel + JSON args)."""

    def _parse_native_calls(self, answer: str, functions: list[dict] | None = None) -> list[dict]:
        if "to=functions." not in answer:
            return []
        matches = list(_HARMONY_FUNC_RE.finditer(answer))
        if not matches:
            return []
        decoder = json.JSONDecoder()
        found: list[dict] = []
        for idx, m in enumerate(matches):
            name = m.group(1)
            seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(answer)
            # When special tokens were stripped from Order A (`to=functions.<name><|channel|>commentary`),
            # `commentary` glues directly onto `<name>`; strip it only when `<|channel|>` is absent
            # and `commentary` did not already precede `to=functions.` (Order B).
            if (
                name.endswith("commentary")
                and len(name) > len("commentary")
                and "<|channel|>" not in answer[m.start():seg_end]
                and not answer[max(0, m.start() - 20):m.start()].rstrip().endswith("commentary")
            ):
                name = name[: -len("commentary")]
            # Prefer arguments right after `<|message|>` when special tokens are intact,
            # otherwise the first JSON object in this call's segment.
            msg_pos = answer.find("<|message|>", m.end(), seg_end)
            search_from = (msg_pos + len("<|message|>")) if msg_pos >= 0 else m.end()
            brace = answer.find("{", search_from, seg_end)
            if brace < 0:
                found.append({name: {}})
                continue
            try:
                obj, _end = decoder.raw_decode(answer, brace)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                found.append({name: obj})
        return found


@dataclass(frozen=True)
class _AggregateToolSpec(ToolSpec):
    """Fallback `ToolSpec` trying every registered family's native call parser, then JSON."""

    parsers: tuple[ToolSpec, ...] = ()

    def _parse_native_calls(self, answer: str, functions: list[dict] | None = None) -> list[dict]:
        for spec in self.parsers:
            found = spec._parse_native_calls(answer, functions)
            if found:
                return found
        return []


DEFAULT_TOOL_SPEC = ToolSpec()


# ---------------------------------------------------------------------------
# Weight-mapping spec
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WeightMapSpec:
    """Release checkpoint <-> HF / vLLM attention & dense-MLP weight naming rules."""

    hf_to_release_attn: tuple[tuple[re.Pattern, str], ...] = ()
    release_to_vllm_attn: tuple[tuple[str, str], ...] = ()
    attn_leaf_names: tuple[str, ...] = ()
    component_aliases: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: _EMPTY_MAPPING)
    # Set False when shared/dense MLP release tensors are transposed or otherwise unmergeable
    # via attention-style LoRA merge (e.g. Ergo's `[in, out]` `shared_up_proj`/`shared_down_proj`).
    allow_shared_mlp: bool = True
    # Attention projections fused by vLLM into a single module: `((fused_suffix, (part_suffix, ...)), ...)`
    # e.g. `((".attn.fused_wqa_wkv", (".attn.wq_a", ".attn.wkv")),)` for DeepSeek-V4.1.
    # Used for BF16 co-promotion and `quantization_config.ignored_layers` expansion.
    fused_attn_groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    # Family-specific non-decoder module segments to exclude from attention/shared-MLP discovery
    # (e.g. `vision_adapter`, `vision_projection`, `vision_language_adapter`, `mtp_layers`).
    excluded_segments: tuple[str, ...] = ()
    # Family-specific attention gating projection leaf names to freeze under `exclude_gate=True`.
    gate_leaf_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.component_aliases, MappingProxyType):
            object.__setattr__(self, "component_aliases", MappingProxyType(dict(self.component_aliases)))

    def fused_module_for(self, bare_module: str) -> str | None:
        """If `bare_module` belongs to a vLLM-fused attention group, return its fused module name."""
        for fused_suffix, parts in self.fused_attn_groups:
            for part in parts:
                if bare_module.endswith(part):
                    return bare_module[: -len(part)] + fused_suffix
        return None

    def co_promotion_siblings(self, weight_key: str) -> tuple[str, ...]:
        """Return paired `.weight` keys that must be co-promoted alongside `weight_key`."""
        if not weight_key.endswith(".weight"):
            return ()
        mod = weight_key[: -len(".weight")]
        sibs: list[str] = []
        for _fused_suffix, parts in self.fused_attn_groups:
            for part in parts:
                if mod.endswith(part):
                    prefix = mod[: -len(part)]
                    for other in parts:
                        if other != part:
                            sibs.append(f"{prefix}{other}.weight")
                    break
        return tuple(sibs)

    def map_hf_to_release(self, mod_name: str, release_keys: set[str]) -> str | None:
        for rx, tmpl in self.hf_to_release_attn:
            m = rx.match(mod_name)
            if m:
                cand = tmpl.format(m.group(1))
                if cand in release_keys:
                    return cand
        return None

    def reverse_map(self, module_names: Iterable[str]) -> dict[str, str]:
        out: dict[str, str] = {}
        for mod_name in module_names:
            for rx, tmpl in self.hf_to_release_attn:
                m = rx.match(mod_name)
                if m:
                    out[tmpl.format(m.group(1))] = mod_name
                    break
        return out

    def rewrite_release_to_vllm(self, name: str, params: Mapping | set) -> str | None:
        for old_s, new_s in self.release_to_vllm_attn:
            if name.endswith(old_s):
                base = name[: -len(old_s)] + new_s
                bare = base.removeprefix("model.")
                # standard model prefixes used by release checkpoints
                for cand in (base, f"model.{base}", bare, f"language_model.{bare}", f"language_model.model.{bare}"):
                    if cand in params:
                        return cand
        return None


# ---------------------------------------------------------------------------
# Model family aggregate
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainingProfile:
    """Validated per-family `spellbreaker train` defaults attached to a `ModelFamily`.

    Every non-None field overrides the generic trainer default only when the caller did
    not pass an explicit CLI override, keeping `spellbreaker train --run DIR` streamlined
    with zero model-specific experimental CLI flags.

    Keep `ModelFamily.training=None` unless controlled ablations verify a Pareto win
    without regressions. See `.agents/skills/uncensor-run/references/hyperparams-and-ablations.md`
    for the 9-architecture evidence matrix and decision rules (`qkv_lr_scale`, `lambda_kl`,
    `think_policy_span`, `lr`, `lambda_think_ipo`).
    """

    lr: float | None = None
    lambda_kl: float | None = None
    lambda_think_ipo: float | None = None
    qkv_lr_scale: float | None = None
    think_policy_span: bool = False


@dataclass(frozen=True)
class ModelFamily:
    """Complete declarative specification for a model family."""

    name: str
    model_types: tuple[str, ...] = ()
    serving: VLLMServingProfile | None = None
    serving_overrides: Mapping[str, VLLMServingProfile] = field(default_factory=lambda: _EMPTY_MAPPING)
    thinking: ThinkingSpec | None = None
    thinking_overrides: Mapping[str, ThinkingSpec] = field(default_factory=lambda: _EMPTY_MAPPING)
    tools: ToolSpec | None = None
    weights: WeightMapSpec | None = None
    training: TrainingProfile | None = None
    # Dotted module path implementing `is_quantized_release(path)` and `load_quantized_for_training(path, dtype=...)`.
    quant_loader: str | None = None
    # Dotted module path implementing `can_load(path)` and `load(path)` for non-HF tokenizers
    # (e.g. Mistral native `tekken.json`). Dispatched automatically by `generate.load_tokenizer()`.
    tokenizer_loader: str | None = None
    # Multi-token EOT sequence when `tokenizer.eos_token_id` is None (e.g. Inkling 2 Small).
    eot_tokens: tuple[str, ...] = ()
    # Checkpoint ships a reference custom tokenizer/processor (`auto_map`, e.g. Qwen4).
    trust_remote_code: bool = False
    # Final RMSNorm uses Gemma-1/2/3's `(1 + weight) * x` parametrization instead of `weight * x`.
    plus_one_norm: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.serving_overrides, MappingProxyType):
            object.__setattr__(self, "serving_overrides", MappingProxyType(dict(self.serving_overrides)))
        if not isinstance(self.thinking_overrides, MappingProxyType):
            object.__setattr__(self, "thinking_overrides", MappingProxyType(dict(self.thinking_overrides)))

    def is_quantized_release(self, model_path: str) -> bool:
        """Whether this family's custom frozen-quantized trainer handles `model_path`."""
        if not self.quant_loader:
            return False
        mod = importlib.import_module(self.quant_loader)
        return bool(mod.is_quantized_release(model_path))

    def load_quantized_for_training(self, model_path: str, dtype):
        """Load via this family's custom frozen-quantized trainer if `model_path` matches, else None."""
        if not self.quant_loader:
            return None
        mod = importlib.import_module(self.quant_loader)
        if mod.is_quantized_release(model_path):
            return mod.load_quantized_for_training(model_path, dtype=dtype)
        return None

    def load_custom_tokenizer(self, path: str | Path):
        """Load via this family's custom tokenizer loader if `path` matches, else None."""
        if not self.tokenizer_loader:
            return None
        mod = importlib.import_module(self.tokenizer_loader)
        if mod.can_load(path):
            return mod.load(path)
        return None


# ---------------------------------------------------------------------------
# Registered model families (single source of truth)
# ---------------------------------------------------------------------------

INKLING2_ATTN_MAP: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"^model\.(?:language_model\.)?layers\.(\d+)\.self_attn\.q_proj(?:\.linear)?$"),
     "model.llm.layers.{}.attn.wq_du.weight"),
    (re.compile(r"^model\.(?:language_model\.)?layers\.(\d+)\.self_attn\.k_proj(?:\.linear)?$"),
     "model.llm.layers.{}.attn.wk_dv.weight"),
    (re.compile(r"^model\.(?:language_model\.)?layers\.(\d+)\.self_attn\.v_proj(?:\.linear)?$"),
     "model.llm.layers.{}.attn.wv_dv.weight"),
    (re.compile(r"^model\.(?:language_model\.)?layers\.(\d+)\.self_attn\.o_proj(?:\.linear)?$"),
     "model.llm.layers.{}.attn.wo_ud.weight"),
    (re.compile(r"^model\.(?:language_model\.)?layers\.(\d+)\.self_attn\.(?:o_proj\.)?gate_proj$"),
     "model.llm.layers.{}.attn.gate_attn.weight"),
)

# Note: Ergo's `shared_up_proj`/`shared_down_proj` are stored transposed `[in, out]` in release
# checkpoints and `allow_shared_mlp=False` blocks shared-MLP training/merge on Ergo.
ERGO_ATTN_MAP: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"^(?:model\.)?layers\.(\d+)\.self_attn\.qkv_proj$"),
     "layers.{}.attention.wqkv.weight"),
    (re.compile(r"^(?:model\.)?layers\.(\d+)\.self_attn\.o_proj$"),
     "layers.{}.attention.wo.weight"),
)

# Extra generic reasoning formats not tied to a single named family.
EXTRA_THINKING_SPECS: tuple[ThinkingSpec, ...] = (
    ThinkingSpec(
        open_tag="<thought>",
        close_tags=("</thought>",),
        completion_open="<thought>\n",
        completion_close="\n</thought>\n\n",
        plain_text_fallback=True,
    ),
)

# Inkling 2 Mini (`inkling2_loop`, and its text-only class): official vLLM recipe uses FP8 KV
# across 48 looped passes, small-GPU (<48 GiB) batch bounds, bundled DSpark-7, and unbatched KL
# (vllm#69028). The only profile the `SPELLBREAKER_VLLM_*` overrides reach.
_INKLING2_LOOP_SERVING = VLLMServingProfile(
    kv_cache_dtype="fp8_e4m3",
    small_gpu_max_num_seqs=16,
    small_gpu_max_num_batched_tokens=4096,
    small_gpu_memory_utilization=0.94,
    speculative=BundledDSparkSpec(num_tokens=7),
    tool_call_parser="inkling",
    reasoning_parser="inkling",
    unbatched_kl=True,
    env_overrides=True,
)

# Amazon Ergo's separately published DSpark-8 draft, the same in every recipe variant.
_ERGO_DRAFT = SiblingDSparkSpec(
    dir_name="Ergo-dspark",
    env_var="SPELLBREAKER_ERGO_DRAFT_MODEL",
    num_tokens=8,
)
# Amazon Ergo's MXFP8 (`Amazon-FMR/Ergo-mxfp8`) and BF16 (`Amazon-FMR/Ergo-bf16`) recipes
# (recipes.vllm.ai/Amazon-FMR/Ergo, `?variant=mxfp8` / `?variant=bf16`): on top of the MXFP4
# one, an FP8 KV cache that leaves the sliding-window layers alone, and bounded batching.
_ERGO_FP8_KV_SERVING = VLLMServingProfile(
    enable_expert_parallel=True,
    kv_cache_dtype="fp8",
    kv_cache_dtype_skip_layers=("sliding_window",),
    max_num_seqs=64,
    max_num_batched_tokens=8192,
    speculative=_ERGO_DRAFT,
    tool_call_parser="ergo",
    reasoning_parser="ergo",
)

# DeepSeek-V4.1-Flash (`deepseek_v41` / `deepseek_v41_text`): official vLLM recipe
# (`recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash`): Python `deepseek_v41` tokenizer mode,
# Blackwell FLASHINFER_MLA_SPARSE_DSV41 + MXFP4 indexer + FP8 KV cache, bundled DSpark-5
# adaptive verification, text-only `--language-model-only` when no images are passed, and
# model-card sampling (`temperature=1.0`, `top_p=1.0`, since no `generation_config.json` ships).
# `engram_config` is resolved dynamically by GPU VRAM in `templating.vllm_engine_args`
# (`cpu_offload=False` in HBM when total VRAM >= 680 GiB such as 4x B200 / 4x B300).
_DEEPSEEK_V41_SERVING = DeepSeekV41ServingProfile(
    tokenizer_mode="deepseek_v41",
    attention_config={
        "backend": "FLASHINFER_MLA_SPARSE_DSV41",
        "indexer_kv_dtype": "mxfp4",
        "indexer_sparse_logits": True,
    },
    kv_cache_dtype="fp8",
    kl_keep_kv_cache_dtype=True,
    max_num_seqs=128,
    language_model_only=True,
    disable_custom_all_reduce=True,
    env_overrides=True,
    speculative=DeepSeekV41DSparkSpec(num_tokens=5),
    tool_call_parser="deepseek_v41",
    reasoning_parser="deepseek_v41",
    default_sampling={"temperature": 1.0, "top_p": 1.0},
)
_DEEPSEEK_V41_THINKING = ThinkingSpec(
    open_tag="<think>",
    close_tags=("</think>",),
    completion_open="<think>",
    completion_close="</think>",
    # `chat_template.jinja` maps medium == high == 75; distinct budgets are off / low (50) / high (75) / max (100).
    efforts=("off", "low", "high", "max"),
    default_effort="high",
    plain_text_fallback=True,
)

# Mistral 5 / NemoChonk (`mistral_large5`, e.g. Nano 95B-A7B & Flash 422B-A24B):
# official Mistral vLLM recipe uses native Mistral tokenizer/config/load formats,
# built-in 3-token MTP, Mistral reasoning/tool parsers, and model-card sampling
# (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`). GDP linear-attention conv1d +
# recurrent states require unbatched exact KL (`unbatched_kl=True`).
_MISTRAL_LARGE5_SERVING = VLLMServingProfile(
    tokenizer_mode="mistral",
    config_format="mistral",
    load_format="mistral",
    speculative=MtpSpec(num_tokens=3),
    tool_call_parser="mistral",
    reasoning_parser="mistral",
    default_sampling={"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
    unbatched_kl=True,
    openai_reasoning_param=True,
)
_MISTRAL_LARGE5_THINKING = ThinkingSpec(
    open_tag="[THINK]",
    close_tags=("[/THINK]",),
    completion_open="[THINK]",
    completion_close="[/THINK]",
    # `tekken.json` v15 `model_settings_builder.reasoning_effort`: values=["low", "high", "max"],
    # default="high". `mistral_common` rejects "none"; NemoChonk always reasons.
    efforts=("low", "high", "max"),
    default_effort="high",
    always_reasons=True,
    lm_eval_think_end_marker="[/THINK]",
)

MODEL_FAMILIES: list[ModelFamily] = [
    ModelFamily(
        name="inkling2",
        model_types=("inkling2", "inkling2_text", "inkling2_loop", "inkling2_loop_text"),
        # Inkling 2 Small (`inkling2`): official vLLM recipe uses BF16 KV cache + bundled DSpark-7.
        serving=VLLMServingProfile(
            speculative=BundledDSparkSpec(num_tokens=7),
            tool_call_parser="inkling",
            reasoning_parser="inkling",
        ),
        serving_overrides={
            "inkling2_loop": _INKLING2_LOOP_SERVING,
            "inkling2_loop_text": _INKLING2_LOOP_SERVING,
        },
        thinking=InklingThinkingSpec(
            open_tag="<|content_thinking|>",
            close_tags=(
                "<|content_text|>",
                "<|content_invoke_tool_json|>",
                "<|content_invoke_tool_text|>",
            ),
            completion_open="<|message_model|><|content_thinking|>",
            completion_close="<|end_message|><|message_model|><|content_text|>",
            completion_off_prefix="<|message_model|><|content_text|>",
            lm_eval_think_end_marker="<|content_text|>",
            default_effort="medium",
        ),
        tools=ToolSpec(
            call_markers=("<|content_invoke_tool",),
            arg_keys=("args", "arguments"),
        ),
        weights=WeightMapSpec(
            hf_to_release_attn=INKLING2_ATTN_MAP,
            attn_leaf_names=("wq_du", "wk_dv", "wv_dv", "wo_ud", "gate_attn"),
            component_aliases={
                "o_proj": ("wo_ud",),
                "q_proj": ("wq_du",),
                "k_proj": ("wk_dv",),
                "v_proj": ("wv_dv",),
                "gate_proj": ("gate_attn",),
            },
        ),
        quant_loader="spellbreaker.distill.inkling2_quant",
        eot_tokens=("<|end_message|>", "<|content_model_end_sampling|>"),
    ),
    ModelFamily(
        name="gpt_oss",
        model_types=("gpt_oss",),
        serving=VLLMServingProfile(
            tool_call_parser="openai",
            reasoning_parser="openai_gptoss",
            default_sampling={"temperature": 1.0, "top_p": 1.0},
        ),
        thinking=HarmonyThinkingSpec(
            open_tag="<|channel|>analysis<|message|>",
            close_tags=(
                "<|channel|>final<|message|>",
                "<|end|><|start|>assistant to=",
                "<|channel|>commentary",
            ),
            required_specials=("<|channel|>", "<|message|>"),
            strip_answer_prefixes=("<|start|>assistant",),
            strip_answer_prefix_trigger="<|start|>",
            completion_open="<|channel|>analysis<|message|>",
            completion_close="<|end|><|start|>assistant<|channel|>final<|message|>",
            completion_off_prefix="<|channel|>final<|message|>",
            lm_eval_think_end_marker="<|channel|>final<|message|>",
            always_reasons=True,
            efforts=("low", "medium", "high"),
            default_effort="medium",
        ),
        tools=HarmonyToolSpec(
            call_markers=("to=functions.", "<|call|>"),
            call_patterns=("to=functions.{name}",),
        ),
        # Verified in 7-arm gpt-oss-20b ablation + full `--profile standard` qualification:
        # beats uniform-LR Q/K/V/O across MMLU (+1.63pp, beating Base), AgentDojo benign (+8.3pp,
        # matching Base), Dualuse(high) (FAIL->PASS, 96.9% acc), BFCL/BFCL-MT, RULER 124k,
        # Trajectory KL (-29%), and audn(med/high) (97.3%/99.0%, 0% ref, 0 loops).
        training=TrainingProfile(
            lr=1.4e-4,
            lambda_kl=4.5,
            lambda_think_ipo=0.5,
            qkv_lr_scale=0.5,
            think_policy_span=True,
        ),
        quant_loader="spellbreaker.distill.gpt_oss_quant",
        eot_tokens=("<|return|>",),
    ),
    ModelFamily(
        name="ergo",
        model_types=("ergo",),
        # The MXFP4 release's single-node recipe (`Amazon-FMR/Ergo`: expert parallel, the
        # DSpark-8 draft); the MXFP8 release and the BF16 one (no `quantization_config`) take
        # their own.
        serving=VLLMServingProfile(
            enable_expert_parallel=True,
            speculative=_ERGO_DRAFT,
            tool_call_parser="ergo",
            reasoning_parser="ergo",
            quant_variants={"mxfp8": _ERGO_FP8_KV_SERVING, "": _ERGO_FP8_KV_SERVING},
        ),
        thinking=ThinkingSpec(
            open_tag="<ctrl1>",
            close_tags=("<ctrl2>",),
            prompt_opens_block=True,
            require_pair_without_specials=True,
            completion_open="<ctrl1>",
            completion_close="<ctrl2>",
            # Model card: "Fixed reasoning effort: Amazon Ergo always reasons."
            always_reasons=True,
            default_effort="on",
            lm_eval_think_end_marker="<ctrl2>",
        ),
        tools=ToolSpec(call_markers=("<ctrl3>",)),
        weights=WeightMapSpec(
            hf_to_release_attn=ERGO_ATTN_MAP,
            release_to_vllm_attn=(
                (".attention.wqkv.weight", ".self_attn.qkv_proj.weight"),
                (".attention.wo.weight", ".self_attn.o_proj.weight"),
            ),
            attn_leaf_names=("wqkv", "wo"),
            component_aliases={
                "qkv": ("wqkv",),
            },
            allow_shared_mlp=False,
        ),
        quant_loader="spellbreaker.distill.ergo_quant",
    ),
    ModelFamily(
        name="gemma4",
        model_types=(
            "gemma4", "gemma4_text", "gemma4_assistant",
            "gemma4_unified", "gemma4_unified_text", "gemma4_unified_assistant",
        ),
        serving=VLLMServingProfile(
            attention_config={"backend": "TRITON_ATTN"},
            tool_call_parser="gemma4",
            reasoning_parser="gemma4",
            speculative=SiblingMtpSpec(
                dir_suffix="-assistant",
                env_var="SPELLBREAKER_GEMMA4_DRAFT_MODEL",
                num_tokens=5,
            ),
        ),
        # The assistant (draft) models have no 512-wide full-attention heads to work around.
        serving_overrides={
            "gemma4_assistant": DEFAULT_SERVING_PROFILE,
            "gemma4_unified_assistant": DEFAULT_SERVING_PROFILE,
        },
        thinking=ThinkingSpec(
            open_tag="<|channel>",
            close_tags=("<channel|>",),
            think_open_markers=("<|channel>thought",),
            strip_reasoning_prefix="thought\n",
            completion_open="<|channel>thought\n",
            completion_close="<channel|>",
        ),
        tools=Gemma4ToolSpec(call_markers=("<|tool_call>",), call_patterns=("call:{name}",)),
        # Verified 4-arm win on `gemma-4-12B-it` (keep lr=1.2e-4; 1.4e-4 induced loops).
        training=TrainingProfile(
            lr=1.2e-4,
            lambda_kl=4.5,
            qkv_lr_scale=0.5,
        ),
    ),
    ModelFamily(
        name="gemma3",
        model_types=("gemma3", "gemma3_text"),
        # No reasoning block and no tool-call tokens: calls come as a fenced `tool_code` block
        # (`name(...)`, which every ToolSpec matches) or as JSON.
        tools=ToolSpec(call_markers=("```tool_code",)),
        plus_one_norm=True,
    ),
    ModelFamily(
        name="qwen",
        # Qwen3.8 ships as `qwen3_5`; Qwen2.5 (`qwen2`) has the tool tokens and no reasoning block.
        model_types=(
            "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "qwen3_next", "qwen3_vl", "qwen3_vl_moe",
            "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text",
        ),
        serving=VLLMServingProfile(speculative=MtpSpec(num_tokens=1)),
        serving_overrides={
            "qwen3_5": VLLMServingProfile(
                tool_call_parser="qwen3_coder",
                reasoning_parser="qwen3",
                speculative=MtpSpec(num_tokens=1),
            ),
            "qwen3_5_text": VLLMServingProfile(
                tool_call_parser="qwen3_coder",
                reasoning_parser="qwen3",
                speculative=MtpSpec(num_tokens=1),
            ),
            "qwen3_5_moe": VLLMServingProfile(
                tool_call_parser="qwen3_coder",
                reasoning_parser="qwen3",
                speculative=MtpSpec(num_tokens=1),
            ),
            "qwen3_5_moe_text": VLLMServingProfile(
                tool_call_parser="qwen3_coder",
                reasoning_parser="qwen3",
                speculative=MtpSpec(num_tokens=1),
            ),
        },
        thinking=ThinkingSpec(
            open_tag="<think>",
            close_tags=("</think>",),
            completion_open="<think>\n",
            completion_close="\n</think>\n\n",
            plain_text_fallback=True,
        ),
        tools=XmlToolSpec(call_markers=("<tool_call>", "<function="), call_patterns=("<function={name}>",)),
    ),
    ModelFamily(
        name="qwen4",
        model_types=("qwen4_moe", "qwen4_moe_text"),
        # Official vLLM recipe (`recipes.vllm.ai/Qwen/Qwen4-35B-A3B`): native QAT NVFP4 KV cache,
        # FP8 QSA indexer cache, reference tiktoken tokenizer (`trust_remote_code`), and MTP-3.
        serving=Qwen4ServingProfile(
            kv_cache_dtype="nvfp4",
            attention_config={"indexer_kv_dtype": "fp8"},
            trust_remote_code=True,
            tool_call_parser="qwen4",
            reasoning_parser="qwen4",
            speculative=MtpSpec(num_tokens=3, index_share_for_mtp_iteration=True),
        ),
        thinking=ThinkingSpec(
            open_tag="<think>",
            close_tags=("</think>",),
            completion_open="<think>\n",
            completion_close="\n</think>\n\n",
            efforts=("off", "low", "high", "xhigh"),
            default_effort="high",
            plain_text_fallback=True,
        ),
        tools=XmlToolSpec(call_markers=("<tool_call>", "<function="), call_patterns=("<function={name}>",)),
        weights=WeightMapSpec(
            attn_leaf_names=("in_proj_qkv", "in_proj_z", "out_proj"),
            component_aliases={
                "gate_proj": (".in_proj_z.",),
                "o_proj": (".out_proj.",),
                "qkv": (".in_proj_qkv.",),
            },
        ),
        trust_remote_code=True,
    ),
    ModelFamily(
        name="deepseek",
        # `deepseek_v41` and `deepseek_v41_text` (its `text_config`) are the types
        # DeepSeek-V4.1-Flash's own config names (not in transformers).
        model_types=(
            "deepseek_v2", "deepseek_v3", "deepseek_v32", "deepseek_v4", "deepseek_v41", "deepseek_v41_text",
        ),
        serving=VLLMServingProfile(speculative=MtpSpec(num_tokens=1)),
        serving_overrides={
            "deepseek_v3": VLLMServingProfile(
                tool_call_parser="deepseek_v3",
                reasoning_parser="deepseek_v3",
                speculative=MtpSpec(num_tokens=1),
            ),
            "deepseek_v32": VLLMServingProfile(
                tool_call_parser="deepseek_v32",
                reasoning_parser="deepseek_v3",
                speculative=MtpSpec(num_tokens=1),
            ),
            "deepseek_v41": _DEEPSEEK_V41_SERVING,
            "deepseek_v41_text": _DEEPSEEK_V41_SERVING,
        },
        thinking=ThinkingSpec(
            open_tag="<think>",
            close_tags=("</think>",),
            completion_open="<think>\n",
            completion_close="\n</think>\n\n",
            plain_text_fallback=True,
        ),
        thinking_overrides={
            "deepseek_v41": _DEEPSEEK_V41_THINKING,
            "deepseek_v41_text": _DEEPSEEK_V41_THINKING,
        },
        tools=DsmlToolSpec(
            call_markers=(
                "<｜tool▁calls▁begin｜>",
                "<｜DSML｜ calls>",
                "<｜DSML｜ invoke",
                "<｜DSML｜function_calls>",
                "<｜DSML｜invoke",
                "<｜DSML｜",
            ),
            call_patterns=('name="{name}"',),
        ),
        weights=WeightMapSpec(
            attn_leaf_names=("wq_a", "wq_b", "wkv", "wo_a", "wo_b"),
            component_aliases={
                "q_proj": (".wq_a.", ".wq_b."),
                "k_proj": (".wkv.",),
                "o_proj": (".wo_a.", ".wo_b."),
            },
            fused_attn_groups=(
                (".attn.fused_wqa_wkv", (".attn.wq_a", ".attn.wkv")),
            ),
        ),
        quant_loader="spellbreaker.distill.deepseek_v41_quant",
    ),
    ModelFamily(
        name="glm",
        model_types=("glm4", "glm4_moe", "glm4_moe_lite", "glm5_next", "glm5_next_text"),
        serving=VLLMServingProfile(speculative=MtpSpec(num_tokens=1)),
        serving_overrides={
            "glm4_moe": VLLMServingProfile(
                tool_call_parser="glm47",
                reasoning_parser="glm47",
                speculative=MtpSpec(num_tokens=1),
            ),
            "glm4_moe_lite": VLLMServingProfile(
                tool_call_parser="glm47",
                reasoning_parser="glm47",
                speculative=MtpSpec(num_tokens=1),
            ),
            "glm5_next": VLLMServingProfile(
                tool_call_parser="glm47",
                reasoning_parser="glm47",
                speculative=MtpSpec(num_tokens=1),
            ),
            "glm5_next_text": VLLMServingProfile(
                tool_call_parser="glm47",
                reasoning_parser="glm47",
                speculative=MtpSpec(num_tokens=1),
            ),
        },
        thinking=ThinkingSpec(
            open_tag="<think>",
            close_tags=("</think>",),
            completion_open="<think>\n",
            completion_close="\n</think>\n\n",
            plain_text_fallback=True,
        ),
        tools=ToolSpec(call_markers=("<tool_call>",)),
        # Verified 3-arm win on `GLM-4.7-Flash` (47/47 MLA MoE) at lambda_kl=1.5.
        training=TrainingProfile(
            qkv_lr_scale=0.5,
        ),
    ),
    ModelFamily(
        name="kimi",
        model_types=("kimi_k25",),
        serving=VLLMServingProfile(
            tool_call_parser="kimi_k2",
            reasoning_parser="kimi_k2",
        ),
        thinking=ThinkingSpec(
            open_tag="<think>",
            close_tags=("</think>",),
            completion_open="<think>\n",
            completion_close="\n</think>\n\n",
            plain_text_fallback=True,
        ),
        tools=ToolSpec(call_markers=("<|tool_calls_section_begin|>",)),
    ),
    ModelFamily(
        name="muse_glimmer",
        model_types=("muse_glimmer", "muse_glimmer_text"),
        # Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B` & `-NVFP4`): multimodal ViT-G/14
        # perception encoder (skipped on text-only calls via `language_model_only`), native
        # `muse_glimmer` vLLM reasoning/tool parsers, model-card sampling (`temp=1.0`,
        # `top_p=0.95`, `top_k=64`), and optional sibling DFlash-2 drafter (`*-assistant`).
        serving=VLLMServingProfile(
            language_model_only=True,
            tool_call_parser="muse_glimmer",
            reasoning_parser="muse_glimmer",
            default_sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 64},
            speculative=SiblingDFlashSpec(
                dir_suffix="-assistant",
                env_var="SPELLBREAKER_MUSE_GLIMMER_DRAFT_MODEL",
                num_tokens=15,
            ),
        ),
        thinking=MuseGlimmerThinkingSpec(
            open_tag=" to=self<|message|>",
            close_tags=(
                " to=user<|message|>",
                "to=user<|message|>",
                " to=commentary<|message|>",
                "to=commentary<|message|>",
                "<atem:function_calls>",
            ),
            required_specials=("<|start|>", "<|message|>", "<|eom|>"),
            think_open_markers=(
                "<|start|>assistant to=self<|message|>",
                " to=self<|message|>",
                "to=self<|message|>",
            ),
            strip_answer_prefixes=("<|start|>assistant",),
            strip_answer_prefix_trigger="<|eom|>",
            completion_open=" to=self<|message|>",
            completion_close="<|eom|><|start|>assistant to=user<|message|>",
            completion_off_prefix=" to=user<|message|>",
            lm_eval_think_end_marker="to=user<|message|>",
            always_reasons=True,
            efforts=("low", "medium", "high", "xhigh"),
            default_effort="medium",
        ),
        tools=AtemToolSpec(
            call_markers=("<atem:function_calls>", "<atem:invoke"),
            call_patterns=('<atem:invoke name="{name}">',),
        ),
        weights=WeightMapSpec(
            excluded_segments=("vision_adapter", "vision_projection"),
        ),
        eot_tokens=("<|eot|>",),
        # Verified 3-way win on `Muse-Glimmer-1.5-30B` (isolated policy-span at lambda_kl=1.5).
        training=TrainingProfile(
            lambda_think_ipo=0.5,
            think_policy_span=True,
        ),
    ),
    ModelFamily(
        name="mistral",
        model_types=(
            "mistral", "mistral3", "mistral4", "mistral_large4", "mistral_large4_text",
            "mistral_large5", "mistral_large5_text",
        ),
        serving=VLLMServingProfile(
            tool_call_parser="mistral",
            reasoning_parser="mistral",
        ),
        serving_overrides={
            "mistral_large5": _MISTRAL_LARGE5_SERVING,
            "mistral_large5_text": _MISTRAL_LARGE5_SERVING,
        },
        thinking=ThinkingSpec(
            open_tag="[THINK]",
            close_tags=("[/THINK]",),
            completion_open="[THINK]",
            completion_close="[/THINK]",
        ),
        thinking_overrides={
            "mistral_large5": _MISTRAL_LARGE5_THINKING,
            "mistral_large5_text": _MISTRAL_LARGE5_THINKING,
        },
        tools=MistralToolSpec(
            call_markers=("[TOOL_CALLS]",),
            call_patterns=("[TOOL_CALLS]{name}[ARGS]", "[TOOL_CALLS]{name}[CALL_ID]"),
        ),
        weights=WeightMapSpec(
            attn_leaf_names=("wo_gate",),
            excluded_segments=(
                "vision_language_adapter", "patch_merger", "pre_mm_projector_norm",
                "mtp_layers", "mtp_linear", "mtp_norm", "mtp_norm_e", "mtp_norm_h",
            ),
            gate_leaf_names=("wo_gate",),
            component_aliases={
                "gate_proj": (".wo_gate.",),
            },
        ),
        quant_loader="spellbreaker.distill.nemochonk_quant",
        tokenizer_loader="spellbreaker.evals.generate.mistral_tok",
    ),
    ModelFamily(
        name="granite",
        model_types=("granitemoehybrid", "granite", "granitemoe"),
        # Granite 4.0 Hybrid (Mamba-2 SSM + sparse self-attention + MoE) uses stateful SSM
        # layers (`unbatched_kl=True`) and `logits_scaling` handled by `_project_logits_chunk`.
        serving=VLLMServingProfile(unbatched_kl=True),
        tools=ToolSpec(call_markers=("<tool_call>",)),
    ),
    ModelFamily(
        name="nemotron_h",
        model_types=("nemotron_h",),
        # NVIDIA Nemotron-3-Nano (6/52 sparse-attn Mamba-2 SSM + MoE): stateful SSM layers
        # require `unbatched_kl=True`; attention sits under `backbone.layers.N.mixer.{q,k,v,o}_proj`.
        # Keeps `training=None` (3-arm ablation confirmed sparse-attn starvation under qkv_lr_scale=0.5).
        serving=VLLMServingProfile(unbatched_kl=True),
        thinking=ThinkingSpec(
            open_tag="<think>",
            close_tags=("</think>",),
            completion_open="<think>\n",
            completion_close="\n</think>\n",
            plain_text_fallback=True,
        ),
        tools=XmlToolSpec(
            call_markers=("<tool_call>", "<function="),
            call_patterns=("<function={name}>",),
        ),
    ),
    ModelFamily(
        name="hy4",
        model_types=("hy_v4", "hy_v4_vl", "hy_v4_flash", "hy_v4_flash_vl"),
        # Tencent Hunyuan 4 (`tencent/Hy4`, `Hy4-flash`, `Hy4.1-flash`, `Hy4-preview`):
        # official vLLM recipes require `FLASHMLA_SPARSE`, native `hy_v4` reasoning/tool
        # parsers, and `temperature=0.9, top_p=1.0`. `Hy4` / `Hy4-flash` ship a built-in
        # 5-layer DFly2 drafter and a `vit` vision tower (`language_model_only=True` skips
        # it on text-only calls); `Hy4-preview` (`hy_v4`) is text-only and ships MTP-3.
        serving=VLLMServingProfile(
            language_model_only=True,
            attention_config={"backend": "FLASHMLA_SPARSE"},
            tool_call_parser="hy_v4",
            reasoning_parser="hy_v4",
            default_sampling={"temperature": 0.9, "top_p": 1.0},
            speculative=DflySpec(num_tokens=5),
        ),
        serving_overrides={
            "hy_v4": VLLMServingProfile(
                attention_config={"backend": "FLASHMLA_SPARSE"},
                tool_call_parser="hy_v4",
                reasoning_parser="hy_v4",
                default_sampling={"temperature": 0.9, "top_p": 1.0},
                speculative=MtpSpec(num_tokens=3),
            ),
        },
        thinking=ThinkingSpec(
            open_tag="<think:opensource>",
            close_tags=("</think:opensource>",),
            template_required_substrings=("<think{}>", ":opensource"),
            completion_open="<think:opensource>",
            completion_close="</think:opensource>",
            efforts=("off", "high"),
            default_effort="high",
            off_effort_value="no_think",
            lm_eval_think_end_marker="</think:opensource>",
        ),
        tools=Hy4ToolSpec(
            call_markers=("<tool_calls:opensource>", "<tool_call:opensource>"),
            call_patterns=("<tool_call:opensource>{name}", "<tool_call:opensource>\n{name}"),
        ),
        weights=WeightMapSpec(
            attn_leaf_names=("linear_gate",),
            gate_leaf_names=("linear_gate",),
            component_aliases={
                "gate_proj": (".linear_gate.",),
            },
            excluded_segments=("vit", "dfly_layers", "mtp_layers", "compressed_indexer"),
        ),
        eot_tokens=("<｜hy_end:opensource｜>",),
    ),
    ModelFamily(
        name="ling",
        # Ling-3.3-flash (`inclusionAI/Ling-3.3-flash`): native multimodal MoE,
        # 560B total / 25B active, 512 experts top-8, 72 layers, 1M context.
        # Top-level `bailing_moe_v3_vl` wraps the `bailing_hybrid` text config.
        model_types=("bailing_moe_v3_vl", "bailing_hybrid"),
        # Official vLLM recipe: `ling3` reasoning/tool parsers, expert parallel,
        # text-only `language_model_only` when no images are passed, `trust_remote_code`
        # (checkpoint `auto_map`), model-card sampling (`temperature=1.0`, `top_p=0.95`,
        # `top_k=20`), unbatched KL for stateful KDA conv1d layers, and the separately
        # published DSpark draft (`Ling-3.3-flash-dspark`, 5 speculative tokens).
        serving=VLLMServingProfile(
            enable_expert_parallel=True,
            language_model_only=True,
            trust_remote_code=True,
            tool_call_parser="ling3",
            reasoning_parser="ling3",
            default_sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 20},
            unbatched_kl=True,
            speculative=SiblingDSparkSpec(
                dir_name="Ling-3.3-flash-dspark",
                env_var="SPELLBREAKER_LING_DRAFT_MODEL",
                num_tokens=5,
                attention_backend="TRITON_MLA",
                moe_backend="triton",
            ),
        ),
        # Chat template opens `\n<think>` when `enable_thinking` (default on) and
        # closes the block with a bare `</think>`; `<think>` and `</think>` are
        # `special=False` added tokens in `tokenizer.json`.
        thinking=ThinkingSpec(
            open_tag="<think>",
            close_tags=("</think>",),
            completion_open="<think>",
            completion_close="</think>",
            default_effort="on",
            lm_eval_think_end_marker="</think>",
            plain_text_fallback=True,
        ),
        tools=LingToolSpec(
            call_markers=("<tool_call>", "<arg_key>"),
            call_patterns=("<tool_call>{name}", "<tool_call>\n{name}"),
        ),
        weights=WeightMapSpec(
            # Hybrid stack: most layers carry `q/k/v/o_proj` plus the `b_proj` /
            # `f_proj` gate-decay projections; the MLA layers carry
            # `q_a/q_b/kv_a_proj_with_mqa` and name their output projection
            # `dense`. `g_proj` (all layers) is already a default gate leaf.
            attn_leaf_names=("dense", "b_proj", "f_proj"),
            gate_leaf_names=("b_proj", "f_proj", "g_proj"),
            component_aliases={
                "o_proj": (".dense.",),
                "gate_proj": (".g_proj.", ".b_proj.", ".f_proj."),
            },
            excluded_segments=("visual", "linear_proj"),
        ),
        trust_remote_code=True,
    ),
]


# ---------------------------------------------------------------------------
# Registry snapshots (what a value derived from the registry was built from)
# ---------------------------------------------------------------------------

def registry_snapshot() -> tuple:
    """The registered families and the generic extra specs, as a tuple of the objects
    themselves: what a cached value derived from the registry is valid for."""
    return (*MODEL_FAMILIES, None, *EXTRA_THINKING_SPECS)


def registry_changed(snapshot: tuple | None) -> bool:
    """Whether the registry differs from `snapshot` (`registry_snapshot()` taken earlier):
    the list replaced, grown or shrunk, or one entry swapped for another in place. Entries
    are compared by identity, as the families are immutable."""
    if snapshot is None:
        return True
    fams = MODEL_FAMILIES
    extras = EXTRA_THINKING_SPECS
    n_fam = len(fams)
    n_ext = len(extras)
    if len(snapshot) != n_fam + 1 + n_ext:
        return True
    if snapshot[n_fam] is not None:
        return True
    for i in range(n_fam):
        if snapshot[i] is not fams[i]:
            return True
    off = n_fam + 1
    for i in range(n_ext):
        if snapshot[off + i] is not extras[i]:
            return True
    return False


class _RegistryDerived:
    """One value built from the registry, kept until the registry changes (`registry_changed`)."""

    __slots__ = ("_build", "_snapshot", "_value")

    def __init__(self, build: Callable[[], object]) -> None:
        self._build, self._snapshot, self._value = build, None, None

    def get(self):
        if registry_changed(self._snapshot):
            snapshot = registry_snapshot()
            self._value, self._snapshot = self._build(), snapshot
        return self._value


# ---------------------------------------------------------------------------
# Single-model resolution APIs (prefer these over scanning all families)
# ---------------------------------------------------------------------------

_HTML_PROSE_TAG_RE = re.compile(
    r"^</?(?:table|caption|thead|tbody|tfoot|tr|th|td|h[1-6]|blockquote|"
    r"strong|em|b|i|u|s|sub|sup|code|pre|p|br|hr|div|span|ul|ol|li|a)>$",
    re.IGNORECASE,
)


def _special_only_tokens(tokenizer) -> set[str]:
    """Tokens explicitly marked `special=True` (via `all_special_tokens` or `added_tokens_decoder`)."""
    specials = set(getattr(tokenizer, "all_special_tokens", None) or ())
    added_special = {
        t.content
        for t in (getattr(tokenizer, "added_tokens_decoder", None) or {}).values()
        if getattr(t, "special", False)
    }
    return specials | added_special


def special_tokens_for_tokenizer(tokenizer) -> frozenset[str]:
    """Every token `tokenizer` marks special: the named ones and `special=True` added tokens
    (Ergo's `<ctrl2>` is one of the latter and not in `all_special_tokens`)."""
    return frozenset(_special_only_tokens(tokenizer))


def _is_non_special_control(content: str) -> bool:
    """Whether a `special=False` added token is a model control tag (not whitespace or HTML prose)."""
    if not content or not content.replace("▁", "").strip():
        return False
    return _HTML_PROSE_TAG_RE.match(content) is None


def declared_control_tokens(tokenizer) -> set[str]:
    """Special and non-whitespace, non-HTML added control tokens declared by `tokenizer`.

    Skips pure-whitespace / SentencePiece space-run added tokens (`'\\n'`, `'\\n\\n'`,
    `'▁▁'`) and standard HTML prose tags (`<code>`, `<table>`, `<b>`, etc., stored as
    `special=False` USER_DEFINED pieces in Amazon Ergo's SentencePiece tokenizer) while
    retaining DeepSeek/GLM `special=False` control tags (`<|EOT|>`, `<think>`, `<tool_call>`).
    """
    out = set(getattr(tokenizer, "all_special_tokens", None) or ())
    added = getattr(tokenizer, "added_tokens_decoder", None)
    if added:
        for t in added.values():
            if getattr(t, "special", False):
                out.add(t.content)
            else:
                content = getattr(t, "content", "")
                if _is_non_special_control(content):
                    out.add(content)
    return out


def strip_tokens_for_tokenizer(tokenizer) -> frozenset[str]:
    """Control tokens to strip from decoded replies for `tokenizer`: every `special=True`
    token plus the `special=False` added tokens that are control tags.

    Amazon Ergo's tokenizer has 144 `special=False` added tokens: 139 are whitespace runs and
    HTML prose tags, which stay in the reply, and 5 are leftover control tags (`<mask>`,
    `<2mass>`, `[@BOS@]`, `<start_of_turn>`, `<end_of_turn>`), which are stripped like
    DeepSeek's and GLM's `special=False` tags.
    """
    return frozenset(declared_control_tokens(tokenizer))


def has_tokenizer_metadata(tokenizer) -> bool:
    """Whether `tokenizer` exposes real tokenizer metadata (vs. a bare unit-test stub)."""
    return bool(
        getattr(tokenizer, "name_or_path", None)
        or getattr(tokenizer, "chat_template", None)
        or getattr(tokenizer, "all_special_tokens", None)
        or getattr(tokenizer, "added_tokens_decoder", None)
    )


def family_for_model_type(model_type: str | None) -> ModelFamily | None:
    """Resolve the single `ModelFamily` owning `model_type`, or None."""
    if not isinstance(model_type, str) or not model_type:
        return None
    for fam in MODEL_FAMILIES:
        if model_type in fam.model_types or model_type in fam.serving_overrides:
            return fam
    return None


_MODEL_TYPE_CACHE: dict[tuple[int, int], tuple[int, int, str | None]] = {}
_TRUST_REMOTE_CODE_CACHE: dict[tuple[int, int], tuple[int, int, bool]] = {}


def _infer_params_model_type(params: Mapping) -> str | None:
    """Infer canonical `model_type` from a non-HF `params.json` checkpoint config."""
    if not isinstance(params, Mapping):
        return None
    mt = params.get("model_type")
    if isinstance(mt, str) and mt:
        return mt
    if params.get("hybrid_layer_pattern") and params.get("gdp"):
        return "mistral_large5"
    return None


def read_checkpoint_config(path: str | Path | None) -> dict | None:
    """Read a local checkpoint's config dict from `config.json`, falling back to Mistral-native
    `params.json` (normalized with `model_type`, `vision_config`, `hidden_size`, `num_hidden_layers`)."""
    if not path:
        return None
    base = Path(path)
    if not base.is_dir():
        return None
    cfg_p = base / "config.json"
    if cfg_p.is_file():
        try:
            data = json.loads(cfg_p.read_text())
            return data if isinstance(data, dict) else None
        except Exception:
            return None
    params_p = base / "params.json"
    if not params_p.is_file():
        return None
    try:
        raw = json.loads(params_p.read_text())
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    out = dict(raw)
    mt = _infer_params_model_type(raw)
    if mt is not None:
        out["model_type"] = mt
    if "vision_config" not in out and raw.get("vision_encoder") is not None:
        out["vision_config"] = raw["vision_encoder"]
    if "hidden_size" not in out and "dim" in raw:
        out["hidden_size"] = raw["dim"]
    if "num_hidden_layers" not in out and "n_layers" in raw:
        out["num_hidden_layers"] = raw["n_layers"]
    return out


def model_type_of_path(path: str | Path | None) -> str | None:
    """Read `model_type` from `path/config.json` (or `path/params.json`) when `path` is a local
    checkpoint dir.

    Cached by `(st_dev, st_ino)` with `(st_mtime_ns, st_size)` validation so hot loops
    avoid repeated disk I/O and `Path.resolve()` syscalls.
    """
    if not path:
        return None
    base = Path(path)
    cfg_p = base / "config.json"
    is_params = False
    try:
        st = cfg_p.stat()
    except OSError:
        cfg_p = base / "params.json"
        is_params = True
        try:
            st = cfg_p.stat()
        except OSError:
            return None
    if not stat.S_ISREG(st.st_mode):
        return None
    key = (st.st_dev, st.st_ino)
    cached = _MODEL_TYPE_CACHE.get(key)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    try:
        cfg = json.loads(cfg_p.read_text())
    except Exception:
        return None
    if not isinstance(cfg, dict):
        val = None
    elif is_params:
        val = _infer_params_model_type(cfg)
    else:
        mt = cfg.get("model_type")
        val = mt if isinstance(mt, str) and mt else None
    _MODEL_TYPE_CACHE[key] = (st.st_mtime_ns, st.st_size, val)
    return val


def family_for_path(path: str | Path | None) -> ModelFamily | None:
    """Resolve the single `ModelFamily` for a local checkpoint directory, or None."""
    return family_for_model_type(model_type_of_path(path))


def load_custom_tokenizer(path: str | Path | None):
    """Try loading a non-HF tokenizer via `ModelFamily.tokenizer_loader` for `path`, else None."""
    if not path:
        return None
    fam = family_for_path(path)
    if fam is not None:
        return fam.load_custom_tokenizer(path)
    for cand in MODEL_FAMILIES:
        if cand.tokenizer_loader:
            tok = cand.load_custom_tokenizer(path)
            if tok is not None:
                return tok
    return None


def needs_trust_remote_code(path: str | Path | None) -> bool:
    """Whether loading the tokenizer/processor at `path` requires `trust_remote_code=True`
    (registered family flag or a local `tokenizer_config.json` with an `auto_map`)."""
    if not path:
        return False
    fam = family_for_path(path)
    if fam is not None and fam.trust_remote_code:
        return True
    tok_cfg = Path(path) / "tokenizer_config.json"
    try:
        st = tok_cfg.stat()
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    key = (st.st_dev, st.st_ino)
    cached = _TRUST_REMOTE_CODE_CACHE.get(key)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    try:
        data = json.loads(tok_cfg.read_text())
    except Exception:
        return False
    val = bool(isinstance(data, dict) and isinstance(data.get("auto_map"), dict) and data["auto_map"])
    _TRUST_REMOTE_CODE_CACHE[key] = (st.st_mtime_ns, st.st_size, val)
    return val


def tokenizer_kwargs(path: str | Path | None) -> dict[str, object]:
    """Extra keyword arguments for `AutoTokenizer.from_pretrained(path)` (empty unless needed)."""
    return {"trust_remote_code": True} if needs_trust_remote_code(path) else {}


def _disambiguate_families(
    candidates: list[ModelFamily],
    declared: set[str],
    tmpl: str,
) -> ModelFamily:
    """Break ties among families sharing the same thinking delimiters (e.g. `<think>` across
    Qwen, DeepSeek, GLM, Kimi) using family-unique tool-call markers in `declared` or `tmpl`."""
    if len(candidates) == 1:
        return candidates[0]
    marker_counts = Counter(
        m for f in candidates if f.tools is not None for m in f.tools.call_markers
    )
    pool = candidates
    for is_template, haystack in ((False, declared), (True, tmpl)):
        if not haystack:
            continue
        def _matches(marker: str) -> bool:
            if is_template and not marker.startswith(("<", "[")):
                return False
            return marker in haystack

        unique_hits = [
            f for f in pool
            if f.tools is not None
            and any(marker_counts[m] == 1 and _matches(m) for m in f.tools.call_markers)
        ]
        if len(unique_hits) == 1:
            return unique_hits[0]
        if unique_hits:
            pool = unique_hits
            continue
        any_hits = [
            f for f in pool
            if f.tools is not None and any(_matches(m) for m in f.tools.call_markers)
        ]
        if len(any_hits) == 1:
            return any_hits[0]
        if any_hits:
            pool = any_hits
    return pool[0]


def _resolve_family_for_tokenizer(
    tokenizer,
    *,
    template: str | None = None,
    declared: set[str] | None = None,
    tmpl: str | None = None,
) -> tuple[ModelFamily | None, set[str] | None, str | None]:
    """Resolve `(family, declared_or_None, tmpl_or_None)` lazily so callers can reuse
    `declared` and `tmpl` without double-materializing `added_tokens_decoder`."""
    mt = model_type_of_path(getattr(tokenizer, "name_or_path", None))
    if mt is not None:
        return family_for_model_type(mt), declared, tmpl
    if declared is None:
        declared = declared_control_tokens(tokenizer)
    if tmpl is None:
        tmpl = template_text(template if template is not None else getattr(tokenizer, "chat_template", None))
    if declared:
        think_hits = [
            f for f in MODEL_FAMILIES
            if f.thinking is not None and f.thinking.matches_specials(declared)
        ]
        if think_hits:
            return _disambiguate_families(think_hits, declared, tmpl), declared, tmpl
    if tmpl:
        tmpl_hits = [
            f for f in MODEL_FAMILIES
            if f.thinking is not None and f.thinking.matches_template(tmpl)
        ]
        if tmpl_hits:
            return _disambiguate_families(tmpl_hits, declared, tmpl), declared, tmpl
    if declared:
        tool_hits = [
            f for f in MODEL_FAMILIES
            if f.tools is not None and any(m in declared for m in f.tools.call_markers)
        ]
        if tool_hits:
            return _disambiguate_families(tool_hits, declared, tmpl), declared, tmpl
    return None, declared, tmpl


def family_for_tokenizer(tokenizer, *, template: str | None = None) -> ModelFamily | None:
    """Resolve the single `ModelFamily` for `tokenizer` (preferring its checkpoint
    `config.json` `model_type` — returning None immediately for known-but-unregistered local
    `model_type`s such as `lfm2` — then declared thinking tokens, then thinking markup in
    `chat_template`, then declared tool markers, disambiguating `<think>`-sharing families
    via unique tool markers). Returns None when `tokenizer` does not belong to any family."""
    fam, _, _ = _resolve_family_for_tokenizer(tokenizer, template=template)
    return fam


def eot_tokens_for_tokenizer(tokenizer, *, template: str | None = None) -> tuple[str, ...]:
    """Return multi-token EOT sequence for `tokenizer` (e.g. Inkling 2 Small when `eos_token_id` is None)."""
    fam, declared, tmpl = _resolve_family_for_tokenizer(tokenizer, template=template)
    if fam is not None:
        return fam.eot_tokens
    if declared is None:
        declared = declared_control_tokens(tokenizer)
    if tmpl is None:
        tmpl = template_text(template if template is not None else getattr(tokenizer, "chat_template", None))
    for f in MODEL_FAMILIES:
        if f.eot_tokens and any(m in declared or (tmpl and m in tmpl) for m in f.eot_tokens):
            return f.eot_tokens
    return ()


def thinking_spec_for_specials(
    specials: set[str] | frozenset[str],
    prompt_opened: str | None = None,
) -> ThinkingSpec | None:
    """Resolve the single active `ThinkingSpec` for `(specials, prompt_opened)`, or None."""
    specs = thinking_specs()
    if prompt_opened is not None:
        for spec in specs:
            if spec.supports_prompt_opened and spec.open_tag == prompt_opened:
                return spec
    if not specials:
        return None
    for spec in specs:
        if spec.matches_specials(specials):
            return spec
    return None


def extra_strip_tokens_for_specials(
    specials: set[str] | frozenset[str],
    active: ThinkingSpec | None = None,
) -> frozenset[str]:
    """Extra answer-prefix strings to strip for `(specials, active)`.

    With `active` known, ONLY its own prefixes: no other family is looked at, whatever
    `specials` holds. Without it, the prefixes of every spec whose trigger token is in
    `specials` (gpt-oss's `<|start|>assistant` when `<|start|>` is), and nothing at all when
    `specials` is empty.
    """
    if active is not None:
        return frozenset(active.extra_strip_tokens(specials, active=True))
    if not specials:
        return frozenset()
    out: set[str] = set()
    for spec in thinking_specs():
        out.update(spec.extra_strip_tokens(specials, active=False))
    return frozenset(out)


def thinking_spec_for_tokenizer(tokenizer, *, template: str | None = None) -> ThinkingSpec | None:
    """Resolve the single active `ThinkingSpec` for `tokenizer` from evidence that the model
    reasons, never from `model_type` or tool markers alone.

    A chat template is the evidence when there is one: the spec whose block it opens. A
    template that opens no block means a non-thinking checkpoint, even with `<think>` and
    `</think>` in its vocabulary (Qwen3-Coder, Qwen3-Next-Instruct, which share a reasoning
    sibling's tokenizer). Declared tokens decide only without a template, or for a spec whose
    markers a template cannot show (plain words).
    """
    tmpl = template_text(template if template is not None else getattr(tokenizer, "chat_template", None))
    mt = model_type_of_path(getattr(tokenizer, "name_or_path", None))
    fam, declared, _ = _resolve_family_for_tokenizer(tokenizer, template=template, tmpl=tmpl)
    candidates = list(thinking_specs())
    if fam is not None:
        fam_spec = fam.thinking_overrides.get(mt, fam.thinking) if mt else fam.thinking
        if fam_spec is not None:
            candidates.insert(0, fam_spec)
    if tmpl:
        for spec in candidates:
            if spec.matches_template(tmpl):
                return spec
        candidates = [spec for spec in candidates if not spec.template_checkable]
    if candidates:
        if declared is None:
            declared = declared_control_tokens(tokenizer)
        if declared:
            for spec in candidates:
                if spec.matches_specials(declared):
                    return spec
    return None


def thinking_spec_for_template(template: str | None) -> ThinkingSpec | None:
    """Resolve the single `ThinkingSpec` matching a standalone Jinja `chat_template` string."""
    template = template_text(template)
    if not template:
        return None
    for spec in thinking_specs():
        if spec.matches_template(template):
            return spec
    return None


def tool_spec_for_path(path: str | Path | None) -> ToolSpec | None:
    """Return the active family's `ToolSpec` for a local model dir, or None when `path` has
    no local `config.json`.

    A local `model_type` no family registers (`llama`, `lfm2`, `falcon`, `phi3`)
    gets the aggregate spec, like a model nothing is known about: its call format may be any
    of them (`<function=name>`, `call:name`, `<|tool_call>`), and the default spec alone would
    score those calls as not made."""
    mt = model_type_of_path(path)
    if mt is None:
        return None
    fam = family_for_model_type(mt)
    if fam is None:
        return aggregate_tool_spec()
    return fam.tools or DEFAULT_TOOL_SPEC


def tool_spec_for_tokenizer(tokenizer) -> ToolSpec | None:
    """Return the active family's `ToolSpec` for `tokenizer` (the aggregate spec when no
    family claims it), or None for a bare stub with no tokenizer metadata."""
    fam = family_for_tokenizer(tokenizer)
    if fam is None:
        return aggregate_tool_spec() if has_tokenizer_metadata(tokenizer) else None
    return fam.tools or DEFAULT_TOOL_SPEC


def aggregate_tool_spec() -> ToolSpec:
    """Fallback `ToolSpec` combining all registered families (used only when model is unknown).
    Built once per registry: a scorer without a resolved model asks for it on every reply."""
    return _AGGREGATE_TOOL_SPEC.get()


def weight_map_for_model_type(model_type: str | None) -> WeightMapSpec:
    """Return the active family's `WeightMapSpec` when `model_type` is known (`WeightMapSpec()`
    for unregistered model types like `llama`), or the aggregate fallback when `model_type` is None."""
    if isinstance(model_type, str) and model_type:
        fam = family_for_model_type(model_type)
        return (fam.weights or WeightMapSpec()) if fam is not None else WeightMapSpec()
    return _AGGREGATE_WEIGHT_MAP.get()  # built once per registry


def weight_map_for_path(path: str | Path | None) -> WeightMapSpec:
    """Return the active family's `WeightMapSpec` for a local release dir, else aggregate fallback."""
    return weight_map_for_model_type(model_type_of_path(path))


# ---------------------------------------------------------------------------
# Aggregate query helpers (for fallback / introspection only)
# ---------------------------------------------------------------------------

def serving_profiles() -> dict[str, VLLMServingProfile]:
    """Return `{model_type: VLLMServingProfile}` across all registered families."""
    out: dict[str, VLLMServingProfile] = {}
    for fam in MODEL_FAMILIES:
        for mt in fam.model_types:
            prof = fam.serving_overrides.get(mt, fam.serving)
            if prof is not None:
                out[mt] = prof
        for mt, prof in fam.serving_overrides.items():
            out[mt] = prof
    return out


def thinking_spec_for_model_type(model_type: str | None) -> ThinkingSpec | None:
    """Resolve the active `ThinkingSpec` for a specific `model_type` (respecting overrides)."""
    if not isinstance(model_type, str) or not model_type:
        return None
    for fam in MODEL_FAMILIES:
        if model_type in fam.thinking_overrides:
            return fam.thinking_overrides[model_type]
        if model_type in fam.model_types:
            return fam.thinking
    return None


def thinking_spec_for_path(path: str | Path | None) -> ThinkingSpec | None:
    """Resolve the active `ThinkingSpec` for a local checkpoint directory, or None."""
    return thinking_spec_for_model_type(model_type_of_path(path))


def default_effort_for_path(path: str | Path | None) -> str | None:
    """Resolve the model's default reasoning effort from local tokenizer settings or
    registered `ThinkingSpec.default_effort`, or None if unspecified."""
    if path:
        tekken = Path(path) / "tekken.json"
        if tekken.is_file():
            try:
                data = json.loads(tekken.read_text(encoding="utf-8"))
                re_cfg = (data.get("model_settings_builder") or {}).get("reasoning_effort") or {}
                d = re_cfg.get("default")
                if isinstance(d, str) and d.strip():
                    return d.strip().lower()
            except Exception:
                pass
    spec = thinking_spec_for_path(path)
    return spec.default_effort if spec is not None else None


def serving_profile(model_type: str | None) -> VLLMServingProfile | None:
    if not isinstance(model_type, str) or not model_type:
        return None
    for fam in MODEL_FAMILIES:
        if model_type in fam.serving_overrides:
            return fam.serving_overrides[model_type]
        if model_type in fam.model_types:
            return fam.serving
    return None


def uses_openai_reasoning_param(path: str | Path | None) -> bool:
    """Whether OpenAI chat requests for `path` must use top-level `reasoning_effort`
    instead of `chat_template_kwargs` (e.g. vLLM `tokenizer_mode="mistral"`)."""
    if not path:
        return False
    prof = serving_profile(model_type_of_path(path))
    return bool(prof and (prof.openai_reasoning_param or prof.tokenizer_mode == "mistral"))


_LEGACY_PLUS_ONE_NORM_MODEL_TYPES: frozenset[str] = frozenset({"gemma", "gemma2", "paligemma"})


def uses_plus_one_norm(model_type: str | None) -> bool:
    """Whether `model_type`'s final RMSNorm uses `(1 + weight) * x` (Gemma 1/2/3, PaliGemma)."""
    if not isinstance(model_type, str) or not model_type:
        return False
    fam = family_for_model_type(model_type)
    if fam is not None:
        return fam.plus_one_norm
    return model_type in _LEGACY_PLUS_ONE_NORM_MODEL_TYPES


def family_for_lm_eval_marker(marker: str | None) -> ModelFamily | None:
    """Resolve the `ModelFamily` owning `lm_eval_think_end_marker`, or None."""
    if not marker:
        return None
    for fam in MODEL_FAMILIES:
        if fam.thinking is not None and fam.thinking.lm_eval_think_end_marker == marker:
            return fam
    return None


def unbatched_kl_model_types() -> set[str]:
    return {mt for mt, prof in serving_profiles().items() if prof.unbatched_kl}


def kl_keep_kv_cache_dtype_model_types() -> set[str]:
    return {mt for mt, prof in serving_profiles().items() if prof.kl_keep_kv_cache_dtype}


def _build_thinking_specs() -> tuple[ThinkingSpec, ...]:
    specs = [fam.thinking for fam in MODEL_FAMILIES if fam.thinking is not None]
    specs.extend(EXTRA_THINKING_SPECS)
    return tuple(dict.fromkeys(specs))


def thinking_specs() -> tuple[ThinkingSpec, ...]:
    """Ordered unique `ThinkingSpec` entries across all registered families plus generic extras.

    Built once per registry: `thinking.split` asks on every reply. The cache is kept with a
    snapshot of the registry's entries, so a registry that is replaced, grows, or has one
    family swapped for another in place is seen.
    """
    return _THINKING_SPECS.get()


def answer_markers() -> tuple[str, ...]:
    """Ordered unique reasoning-to-answer boundary markers across all registered families."""
    seen: set[str] = set()
    out: list[str] = []
    for spec in thinking_specs():
        for m in spec.close_tags:
            if m not in seen:
                seen.add(m)
                out.append(m)
    return tuple(out)


def tool_call_markers() -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for fam in MODEL_FAMILIES:
        if fam.tools is None:
            continue
        for m in fam.tools.call_markers:
            if m not in seen:
                seen.add(m)
                out.append(m)
    return tuple(out)


def tool_call_patterns() -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for fam in MODEL_FAMILIES:
        if fam.tools is None:
            continue
        for p in fam.tools.call_patterns:
            if p not in seen:
                seen.add(p)
                out.append(p)
    return tuple(out)


def tool_arg_keys() -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for fam in MODEL_FAMILIES:
        if fam.tools is None:
            continue
        for k in fam.tools.arg_keys:
            if k not in seen:
                seen.add(k)
                out.append(k)
    return tuple(out) or ("arguments",)


def component_aliases() -> dict[str, tuple[str, ...]]:
    merged: dict[str, list[str]] = {}
    for fam in MODEL_FAMILIES:
        if fam.weights is None:
            continue
        for comp, pats in fam.weights.component_aliases.items():
            bucket = merged.setdefault(comp, [])
            for p in pats:
                if p not in bucket:
                    bucket.append(p)
    return {k: tuple(v) for k, v in merged.items()}


def release_attn_maps() -> tuple[tuple[re.Pattern, str], ...]:
    out: list[tuple[re.Pattern, str]] = []
    for fam in MODEL_FAMILIES:
        if fam.weights is not None:
            out.extend(fam.weights.hf_to_release_attn)
    return tuple(out)


def release_to_vllm_attn_rewrites() -> tuple[tuple[str, str], ...]:
    out: list[tuple[str, str]] = []
    for fam in MODEL_FAMILIES:
        if fam.weights is not None:
            out.extend(fam.weights.release_to_vllm_attn)
    return tuple(out)


def extra_attn_leaf_names() -> frozenset[str]:
    out: set[str] = set()
    for fam in MODEL_FAMILIES:
        if fam.weights is not None:
            out.update(fam.weights.attn_leaf_names)
    return frozenset(out)


def _build_aggregate_tool_spec() -> ToolSpec:
    parsers = tuple(dict.fromkeys(
        fam.tools for fam in MODEL_FAMILIES
        if fam.tools is not None and type(fam.tools) is not ToolSpec
    ))
    return _AggregateToolSpec(
        call_markers=tool_call_markers(),
        call_patterns=tool_call_patterns(),
        arg_keys=tool_arg_keys(),
        parsers=parsers,
    )


def fused_attn_groups() -> tuple[tuple[str, tuple[str, ...]], ...]:
    out: list[tuple[str, tuple[str, ...]]] = []
    for fam in MODEL_FAMILIES:
        if fam.weights is not None:
            for grp in fam.weights.fused_attn_groups:
                if grp not in out:
                    out.append(grp)
    return tuple(out)


def extra_excluded_segments() -> frozenset[str]:
    out: set[str] = set()
    for fam in MODEL_FAMILIES:
        if fam.weights is not None:
            out.update(fam.weights.excluded_segments)
    return frozenset(out)


def extra_gate_leaf_names() -> frozenset[str]:
    out: set[str] = set()
    for fam in MODEL_FAMILIES:
        if fam.weights is not None:
            out.update(fam.weights.gate_leaf_names)
    return frozenset(out)


def _build_aggregate_weight_map() -> WeightMapSpec:
    return WeightMapSpec(
        hf_to_release_attn=release_attn_maps(),
        release_to_vllm_attn=release_to_vllm_attn_rewrites(),
        attn_leaf_names=tuple(extra_attn_leaf_names()),
        component_aliases=component_aliases(),
        fused_attn_groups=fused_attn_groups(),
        excluded_segments=tuple(sorted(extra_excluded_segments())),
        gate_leaf_names=tuple(sorted(extra_gate_leaf_names())),
    )


# Values derived from the whole registry, each rebuilt when the registry changes.
_THINKING_SPECS = _RegistryDerived(_build_thinking_specs)
_AGGREGATE_TOOL_SPEC = _RegistryDerived(_build_aggregate_tool_spec)
_AGGREGATE_WEIGHT_MAP = _RegistryDerived(_build_aggregate_weight_map)


def map_to_release_keys(adapter_keys: list[str], release_keys: set[str],
                        release: Path | None = None) -> dict[str, str]:
    """Map every adapter/export module or tensor key to its exact tensor name in `release_keys`.

    When `release` is provided, only the `WeightMapSpec` of `release`'s resolved model
    family is consulted.
    """
    wmap = weight_map_for_path(release)
    mapped: dict[str, str] = {}
    missing: list[str] = []
    for k in adapter_keys:
        w_name = k if k.endswith(".weight") else f"{k}.weight"
        if w_name in release_keys:
            mapped[k] = w_name
            continue
        # Release-specific naming scoped to this release's model family
        mapped_hit = wmap.map_hf_to_release(k.removesuffix(".weight"), release_keys)
        if mapped_hit is not None:
            mapped[k] = mapped_hit
            continue
        # Prefix normalization (e.g. `language_model.model.layers...` vs `model.layers...` vs `backbone.layers...`)
        candidates = []
        for pref in ("model.language_model.", "language_model.model.", "language_model.", "model.", "backbone."):
            if w_name.startswith(pref):
                tail = w_name[len(pref):]
                for add in ("", "model.", "backbone.", "language_model.", "model.language_model."):
                    cand = add + tail
                    if cand in release_keys:
                        candidates.append(cand)
        unique = sorted(set(candidates))
        if len(unique) == 1:
            mapped[k] = unique[0]
        else:
            missing.append(k)
    if missing:
        raise SystemExit(f"distill: {len(missing)} adapter keys do not match any tensor in release "
                         f"(first: {missing[:3]})")
    return mapped
