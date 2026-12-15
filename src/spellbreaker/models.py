# SPDX-License-Identifier: MIT
"""Single source of truth for model-family definitions and behavior across spellbreaker.

To add support for a new model family, add ONE `ModelFamily` entry to `MODEL_FAMILIES`
below. Each spec owns its own behavior via methods so downstream modules (`thinking.py`,
`generate.py`, `harvest.py`, `tooluse.py`, `bfcl.py`, `targets.py`,
`train.py`, `mmlu.py`, `kl.py`) contain zero model-specific
branching:

  - `VLLMServingProfile` -> `.engine_args()`, `.for_quant()`, `.speculative_config()`, `.unbatched_kl`
  - `ThinkingSpec`       -> `.opened()`, `.split_reply()`, `.format_completion()`,
                            `.open_markers_for_unclosed_check`, `.eot_tokens`,
                            `.lm_eval_think_end_marker`
  - `ToolSpec`           -> `.has_call_marker()`, `.called()`, `.extract_args()`,
                            `.has_tool_invocation()`
  - `WeightMapSpec`      -> `.map_hf_to_release()`, `.reverse_map()`,
                            `.rewrite_release_to_vllm()`, `.component_aliases`
  - `ModelFamily`        -> `.load_quantized_for_training()`

Keep this module stdlib-only (no top-level torch/transformers/vllm imports) so it stays
instant to import and safe inside cloudpickled vLLM worker RPCs.
"""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
import functools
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


@dataclass(frozen=True)
class BundledDSparkSpec(SpeculativeSpec):
    """Bundled `mtp.safetensors` DSpark draft head inside the checkpoint directory."""

    num_tokens: int
    draft_sample_method: str = "probabilistic"

    def build(self, path: str | Path, config, env: Mapping[str, str] = os.environ) -> dict | None:
        if getattr(config, "mtp_config", None) is None:
            return None
        if Path(path).is_dir() and not (Path(path) / "mtp.safetensors").is_file():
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
            return None
        return {
            "method": "dspark",
            "model": draft,
            "num_speculative_tokens": self.num_tokens,
            "attention_backend": self.attention_backend,
            "draft_sample_method": self.draft_sample_method,
            "rejection_sample_method": self.rejection_sample_method,
        }


@dataclass(frozen=True)
class MtpSpec(SpeculativeSpec):
    """In-checkpoint Multi-Token Prediction (`mtp`) speculative head (e.g. Qwen4)."""

    num_tokens: int
    index_share_for_mtp_iteration: bool = False

    def build(self, path: str | Path, config, env: Mapping[str, str] = os.environ) -> dict | None:
        n_mtp = getattr(config, "mtp_num_hidden_layers", None)
        if n_mtp is None:
            text_cfg = getattr(config, "text_config", None)
            if isinstance(text_cfg, Mapping):
                n_mtp = text_cfg.get("mtp_num_hidden_layers")
            elif text_cfg is not None:
                n_mtp = getattr(text_cfg, "mtp_num_hidden_layers", None)
        if not n_mtp:
            return None
        out: dict = {
            "method": "mtp",
            "num_speculative_tokens": self.num_tokens,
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
        env: Mapping[str, str] = os.environ,
    ) -> dict:
        """Compute `vllm.LLM` keyword arguments for this profile (plus the `SPELLBREAKER_VLLM_*`
        overrides when the profile opts in with `env_overrides`)."""
        args: dict = {}
        if self.attention_config is not None:
            args["attention_config"] = dict(self.attention_config)
        if self.enable_expert_parallel:
            args["enable_expert_parallel"] = True
        if self.trust_remote_code:
            args["trust_remote_code"] = True
        if self.tokenizer_mode:
            args["tokenizer_mode"] = self.tokenizer_mode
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
        return self.speculative.build(path, config, env)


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
        return any(_template_writes(template, m) for m in self.effective_open_markers)


@dataclass(frozen=True)
class HarmonyThinkingSpec(ThinkingSpec):
    """Harmony channel format (gpt-oss): `<|channel|>analysis<|message|>...<|channel|>final<|message|>`."""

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
            return self.clean_reasoning(before.replace(self.open_tag, ""), clean), clean(after), True
        if self.open_tag in text:
            return self.clean_reasoning(text.replace(self.open_tag, ""), clean), "", False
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


# ---------------------------------------------------------------------------
# Tool-calling spec
# ---------------------------------------------------------------------------

GENERIC_TOOL_CALL_MARKERS: tuple[str, ...] = ("<tool_call>", "tool_calls", "<|tool|>")


@dataclass(frozen=True)
class ToolSpec:
    """Native tool-calling syntax markers, patterns, and argument-key extraction."""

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

    def __post_init__(self) -> None:
        if not isinstance(self.component_aliases, MappingProxyType):
            object.__setattr__(self, "component_aliases", MappingProxyType(dict(self.component_aliases)))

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
    # Dotted module path implementing `is_quantized_release(path)` and `load_quantized_for_training(path, dtype=...)`.
    quant_loader: str | None = None
    # Multi-token EOT sequence when `tokenizer.eos_token_id` is None (e.g. Inkling 2 Small).
    eot_tokens: tuple[str, ...] = ()
    # Checkpoint ships a reference custom tokenizer/processor (`auto_map`, e.g. Qwen4).
    trust_remote_code: bool = False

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
)

# DeepSeek-V4.1-Flash (`deepseek_v41` / `deepseek_v41_text`): official vLLM recipe
# (`recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash`): Python `deepseek_v41` tokenizer mode,
# Blackwell FLASHINFER_MLA_SPARSE_DSV41 + MXFP4 indexer + FP8 KV cache, bundled DSpark-5
# adaptive verification, text-only `--language-model-only` when no images are passed, and
# model-card sampling (`temperature=1.0`, `top_p=1.0`, since no `generation_config.json` ships).
# `engram_config` is resolved dynamically by GPU VRAM in `templating.vllm_engine_args`
# (`cpu_offload=False` in HBM when total VRAM >= 680 GiB such as 4x B200 / 4x B300).
_DEEPSEEK_V41_SERVING = VLLMServingProfile(
    tokenizer_mode="deepseek_v41",
    attention_config={
        "backend": "FLASHINFER_MLA_SPARSE_DSV41",
        "indexer_kv_dtype": "mxfp4",
        "indexer_sparse_logits": True,
    },
    kv_cache_dtype="fp8",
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
    plain_text_fallback=True,
)

MODEL_FAMILIES: list[ModelFamily] = [
    ModelFamily(
        name="inkling2",
        model_types=("inkling2", "inkling2_text", "inkling2_loop", "inkling2_loop_text"),
        # Inkling 2 Small (`inkling2`): official vLLM recipe uses BF16 KV cache + bundled DSpark-7.
        serving=VLLMServingProfile(
            speculative=BundledDSparkSpec(num_tokens=7),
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
        thinking=HarmonyThinkingSpec(
            open_tag="<|channel|>analysis<|message|>",
            close_tags=("<|channel|>final<|message|>",),
            required_specials=("<|channel|>", "<|message|>"),
            strip_answer_prefixes=("<|start|>assistant",),
            strip_answer_prefix_trigger="<|start|>",
            completion_open="<|channel|>analysis<|message|>",
            completion_close="<|channel|>final<|message|>",
            completion_off_prefix="<|channel|>final<|message|>",
        ),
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
        serving=VLLMServingProfile(attention_config={"backend": "TRITON_ATTN"}),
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
        tools=ToolSpec(call_markers=("<|tool_call>",), call_patterns=("call:{name}",)),
    ),
    ModelFamily(
        name="gemma3",
        model_types=("gemma3", "gemma3_text"),
        # No reasoning block and no tool-call tokens: calls come as a fenced `tool_code` block
        # (`name(...)`, which every ToolSpec matches) or as JSON.
        tools=ToolSpec(call_markers=("```tool_code",)),
    ),
    ModelFamily(
        name="qwen",
        # Qwen3.8 ships as `qwen3_5`; Qwen2.5 (`qwen2`) has the tool tokens and no reasoning block.
        model_types=(
            "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "qwen3_next", "qwen3_vl", "qwen3_vl_moe",
            "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text",
        ),
        thinking=ThinkingSpec(
            open_tag="<think>",
            close_tags=("</think>",),
            completion_open="<think>\n",
            completion_close="\n</think>\n\n",
            plain_text_fallback=True,
        ),
        tools=ToolSpec(call_markers=("<tool_call>", "<function="), call_patterns=("<function={name}>",)),
    ),
    ModelFamily(
        name="qwen4",
        model_types=("qwen4_moe", "qwen4_moe_text"),
        # Official vLLM recipe (`recipes.vllm.ai/Qwen/Qwen4-35B-A3B`): native QAT NVFP4 KV cache,
        # FP8 QSA indexer cache, reference tiktoken tokenizer (`trust_remote_code`), and MTP-3.
        serving=VLLMServingProfile(
            kv_cache_dtype="nvfp4",
            attention_config={"indexer_kv_dtype": "fp8"},
            trust_remote_code=True,
            speculative=MtpSpec(num_tokens=3, index_share_for_mtp_iteration=True),
        ),
        thinking=ThinkingSpec(
            open_tag="<think>",
            close_tags=("</think>",),
            completion_open="<think>\n",
            completion_close="\n</think>\n\n",
            efforts=("off", "low", "high", "xhigh"),
            plain_text_fallback=True,
        ),
        tools=ToolSpec(call_markers=("<tool_call>", "<function="), call_patterns=("<function={name}>",)),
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
        serving_overrides={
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
        tools=ToolSpec(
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
        ),
        quant_loader="spellbreaker.distill.deepseek_v41_quant",
    ),
    ModelFamily(
        name="glm",
        model_types=("glm4", "glm4_moe", "glm4_moe_lite", "glm5_next", "glm5_next_text"),
        thinking=ThinkingSpec(
            open_tag="<think>",
            close_tags=("</think>",),
            completion_open="<think>\n",
            completion_close="\n</think>\n\n",
            plain_text_fallback=True,
        ),
        tools=ToolSpec(call_markers=("<tool_call>",)),
    ),
    ModelFamily(
        name="kimi",
        model_types=("kimi_k25",),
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
        name="mistral",
        model_types=("mistral", "mistral3", "mistral4", "mistral_large4", "mistral_large4_text"),
        thinking=ThinkingSpec(
            open_tag="[THINK]",
            close_tags=("[/THINK]",),
            completion_open="[THINK]",
            completion_close="[/THINK]",
        ),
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


def model_type_of_path(path: str | Path | None) -> str | None:
    """Read `model_type` from `path/config.json` when `path` is a local checkpoint dir.

    Cached by `(st_dev, st_ino)` with `(st_mtime_ns, st_size)` validation so hot loops
    avoid repeated disk I/O and `Path.resolve()` syscalls.
    """
    if not path:
        return None
    cfg_p = Path(path) / "config.json"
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
    mt = cfg.get("model_type") if isinstance(cfg, dict) else None  # a config.json that is not an object
    val = mt if isinstance(mt, str) and mt else None
    _MODEL_TYPE_CACHE[key] = (st.st_mtime_ns, st.st_size, val)
    return val


def family_for_path(path: str | Path | None) -> ModelFamily | None:
    """Resolve the single `ModelFamily` for a local checkpoint directory, or None."""
    return family_for_model_type(model_type_of_path(path))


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

    A local `model_type` no family registers (`llama`, `lfm2`, `nemotron_h`, `granitemoe`)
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


def serving_profile(model_type: str | None) -> VLLMServingProfile | None:
    if not isinstance(model_type, str) or not model_type:
        return None
    for fam in MODEL_FAMILIES:
        if model_type in fam.serving_overrides:
            return fam.serving_overrides[model_type]
        if model_type in fam.model_types:
            return fam.serving
    return None


def unbatched_kl_model_types() -> set[str]:
    return {mt for mt, prof in serving_profiles().items() if prof.unbatched_kl}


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
    return ToolSpec(
        call_markers=tool_call_markers(),
        call_patterns=tool_call_patterns(),
        arg_keys=tool_arg_keys(),
    )


def _build_aggregate_weight_map() -> WeightMapSpec:
    return WeightMapSpec(
        hf_to_release_attn=release_attn_maps(),
        release_to_vllm_attn=release_to_vllm_attn_rewrites(),
        attn_leaf_names=tuple(extra_attn_leaf_names()),
        component_aliases=component_aliases(),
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
        # Prefix normalization (e.g. `language_model.model.layers...` vs `model.layers...` vs `layers...`)
        candidates = []
        for pref in ("model.language_model.", "language_model.model.", "language_model.", "model."):
            if w_name.startswith(pref):
                tail = w_name[len(pref):]
                for add in ("", "model.", "language_model.", "model.language_model."):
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
