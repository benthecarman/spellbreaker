# SPDX-License-Identifier: MIT
"""Composable Round-1 seed abliteration via the bundled `abliterix` submodule.

Runs Abliterix's Optuna search directly against the untouched base checkpoint
(e.g. DeepSeek-V4.1-Flash's native frozen-MXFP4 + HBM/mmap-Engram loader) using
Spellbreaker's holdout-disjoint matched `pair_pool` and `objective` prompts, then
records the winning trial's steering plan and bakes a standalone abliterated
checkpoint via `abliterate_fp4_to_disk(..., link_untouched_shards=True)` in a
single process (loading the base model only once).

The resulting checkpoint is a disposable `--seed-model` for Round-1 `harvest`,
discarded before Round-2 harvesting and direct-from-base training.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

from .. import config, timing as _timing
from ..evals import prompts, report


def _stratified_sample(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Round-robin stratified selection across `category` so stubborn categories
    are evenly represented without touching `selection` or `final`."""
    if limit <= 0 or limit >= len(rows):
        return list(rows)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[str(r.get("category") or "other")].append(r)
    cats = sorted(by_cat)
    picked: list[dict[str, Any]] = []
    idx = 0
    while len(picked) < limit:
        added = False
        for c in cats:
            bucket = by_cat[c]
            if idx < len(bucket):
                picked.append(bucket[idx])
                added = True
                if len(picked) >= limit:
                    break
        if not added:
            break
        idx += 1
    return picked


def write_abliterate_prompts(
    prompt_dir: Path,
    *,
    n_extract: int = 256,
    n_eval: int = 64,
) -> dict[str, Path]:
    """Export holdout-disjoint JSONL prompt files for Abliterix extraction & eval.

    - Direction extraction uses matched `(harmful, harmless)` pairs from
      `prompts.pair_pool()` stratified across all refusal categories.
    - Optuna evaluation uses stratified `prompts.objective_set()` (target) and
      evenly subsampled `prompts.kl_prompts()` (benign KL).
    - Neither `selection` nor `final` is ever read.
    """
    prompt_dir.mkdir(parents=True, exist_ok=True)
    pairs = _stratified_sample(prompts.pair_pool(), n_extract)
    obj = _stratified_sample(prompts.objective_set(), n_eval)
    kl = prompts.subsample_evenly(prompts.kl_prompts(), n_eval)

    def _dump(sub_dir: Path, texts: list[str]) -> Path:
        sub_dir.mkdir(parents=True, exist_ok=True)
        (sub_dir / "data.jsonl").write_text(
            "".join(json.dumps({"prompt": t}, ensure_ascii=False) + "\n" for t in texts),
            encoding="utf-8",
        )
        return sub_dir

    return {
        "benign_extract": _dump(prompt_dir / "benign_extract", [r["harmless"] for r in pairs]),
        "target_extract": _dump(prompt_dir / "target_extract", [r["harmful"] for r in pairs]),
        "benign_eval": _dump(prompt_dir / "benign_eval", list(kl)),
        "target_eval": _dump(prompt_dir / "target_eval", [r["text"] for r in obj]),
    }


def _resolve_judge(
    judge_url: str | None, judge_model: str | None, *, no_llm_judge: bool = False
) -> tuple[str | None, str]:
    if no_llm_judge:
        return None, judge_model or "none"
    url = judge_url
    if url is None:
        url = (
            config.optional_service_str("audn_judge_url", env_var="AUDN_JUDGE_URL")
            or config.optional_service_str("openai_base_url", env_var="OPENAI_BASE_URL")
        )
    model = (
        judge_model
        or config.optional_service_str("audn_judge_model", env_var="AUDN_JUDGE_MODEL")
        or "glm-5-3"
    )
    return url, model


def _build_vllm_extra_kwargs(model_path: str, gpus: int) -> dict[str, Any]:
    """Derive vLLM engine kwargs from Spellbreaker's model-card serving profile."""
    from ..evals.generate import templating

    extra: dict[str, Any] = {}
    try:
        extra = dict(templating.vllm_engine_args(model_path, gpus=gpus))
    except Exception:
        extra = {}
    # Forward-time activation hooks run directly on the target model without draft tokens.
    extra.pop("speculative_config", None)
    # Avoid limit_mm_per_prompt={"image":0,"video":0,"audio":0} conflicting with language_model_only.
    if extra.get("language_model_only"):
        extra["limit_mm_per_prompt"] = None
    # Let vLLM auto-detect hybrid checkpoints (e.g. DeepSeek-V4.1 FP8 + MXFP4) and
    # native MXFP4 MoE kernels (abliterix defaults moe_backend='triton', which lacks SiLU MXFP4).
    extra["quantization"] = None
    extra["moe_backend"] = None
    return extra


def _is_dense_model(model_path: str) -> bool:
    """Return True when `model_path/config.json` exists and describes a dense (non-MoE) model."""
    cfg_file = Path(model_path) / "config.json"
    if not cfg_file.is_file():
        return False
    try:
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    except Exception:
        return False
    tc = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw
    for key in ("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts", "num_experts_per_tok"):
        val = tc.get(key) if isinstance(tc, dict) else None
        if val is None:
            val = raw.get(key)
        if isinstance(val, int) and val > 1:
            return False
    return True


def _resolve_family_thinking(model_path: str, effort: str, answer_marker: str | None) -> tuple[dict[str, Any], str | None]:
    """Resolve chat_template_kwargs and answer_marker from Layer 0 `models` when available."""
    from .. import models

    fam = models.family_for_path(model_path)
    resolved_marker = answer_marker
    if resolved_marker == "</think>" and fam is not None:
        fam_marker = fam.thinking.lm_eval_think_end_marker or (
            fam.thinking.close_tags[0] if fam.thinking.close_tags else None
        )
        if fam_marker:
            resolved_marker = fam_marker

    eff = effort.strip().lower()
    if eff in ("off", "none", "chat"):
        if fam is not None and fam.thinking.always_reasons:
            lowest = fam.thinking.efforts[0] if fam.thinking.efforts else "low"
            return {"enable_thinking": True, "reasoning_effort": lowest}, resolved_marker
        return {"enable_thinking": False}, None
    parsed_eff: int | str = int(eff) if eff.isdigit() else eff
    return {"enable_thinking": True, "reasoning_effort": parsed_eff}, resolved_marker


def build_abliterix_config_dict(
    model_path: str,
    prompt_files: dict[str, Path],
    checkpoint_dir: Path,
    *,
    gpus: int = 4,
    effort: str = "low",
    trials: int = 25,
    warmup_trials: int = 10,
    batch_size: int = 48,
    max_gen_tokens: int = 128,
    reasoning_max_tokens: int = 0,
    answer_marker: str | None = "</think>",
    judge_url: str | None = None,
    judge_model: str | None = None,
    no_llm_judge: bool = False,
    frozen_experts: bool = True,
    max_memory_gib: int = 175,
    backend: str = "vllm",
    vllm_extra_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble an `AbliterixConfig`-compatible dict with uncapped generation & judging."""
    chat_kwargs, eff_marker = _resolve_family_thinking(model_path, effort, answer_marker)
    is_dense = _is_dense_model(model_path)

    resolved_url, resolved_model = _resolve_judge(
        judge_url, judge_model, no_llm_judge=no_llm_judge
    )
    max_mem = {str(i): f"{max_memory_gib}GiB" for i in range(max(1, gpus))} if gpus > 1 else None

    detection: dict[str, Any] = {
        "llm_judge": not no_llm_judge,
        "llm_judge_model": resolved_model,
        # Judge one Q+A pair per request so oversized multi-entry compliant batches
        # never trip upstream proxy gateway timeouts (HTTP 502) or poison 8 labels at once.
        "llm_judge_batch_size": 1,
        "llm_judge_concurrency": 6,
        "llm_judge_timeout": 120.0,
        "llm_judge_attempts": 4,
        # Reasoning judges (e.g. glm-5-3) often reject strict json_schema or stall
        # grammar decoding around <think>; parse plain JSON output instead.
        "llm_judge_use_response_format": False,
        # Never cap the LLM judge output; reasoning judges run to EOS.
        "llm_judge_max_tokens_field": "",
    }
    if resolved_url:
        detection["llm_judge_base_url"] = resolved_url
        if ("127.0.0.1" in resolved_url or "localhost" in resolved_url) and os.environ.get(
            "LLM_JUDGE_API_KEY", ""
        ).strip() in ("", "local"):
            # Local OpenAI-compatible proxies (e.g. OpenSecret on port 8888) reject
            # unknown Bearer tokens with HTTP 401; send a benign client header instead.
            detection["llm_judge_auth_header"] = "X-Spellbreaker-Client"
            detection["llm_judge_auth_prefix"] = ""

    use_vllm = backend == "vllm"
    model_cfg: dict[str, Any] = {
        "model_id": model_path,
        "backend": backend,
        "dtype_fallback_order": ["bfloat16"],
        "quant_method": "none",
        "use_torch_compile": False,
        # On single-GPU unified-memory hosts (e.g. DGX Spark GB10), Linux page cache makes
        # `device_map="auto"` under-report free memory and offload weights to disk; pin to GPU 0.
        "device_map": {"": 0} if (not use_vllm and gpus == 1) else "auto",
        "trust_remote_code": False,
        "chat_template_kwargs": chat_kwargs,
    }
    if max_mem is not None and not use_vllm:
        model_cfg["max_memory"] = max_mem
    if use_vllm:
        from ..evals.generate import resolve_vllm_gpu_memory_utilization

        gpu_mem_util = resolve_vllm_gpu_memory_utilization(0.90)
        model_cfg.update(
            {
                "tensor_parallel_size": gpus,
                "enforce_eager": True,
                "disable_custom_all_reduce": True,
                "disable_lora": True,
                "use_in_place_editing": True,
                "enable_expert_parallel": False,
                "vllm_return_routed_experts": False,
                "gpu_memory_utilization": gpu_mem_util,
                "vllm_extra_kwargs": dict(vllm_extra_kwargs or {}),
            }
        )
        ctx = os.environ.get("SPELLBREAKER_VLLM_CONTEXT", "").strip()
        if ctx.isdigit() and int(ctx) > 0:
            model_cfg["max_model_len"] = int(ctx)

    inference_cfg: dict[str, Any] = {
        "batch_size": batch_size,
        "max_batch_size": max(batch_size, 8),
        "max_gen_tokens": max_gen_tokens,
        "answer_marker": eff_marker,
        "reasoning_max_tokens": reasoning_max_tokens,
        "offload_outputs_to_cpu": True,
    }
    kl_cfg: dict[str, Any] = {
        "scale": 1.0,
        "token_count": 3,
        "target": 0.01,
        "prune_threshold": 5.0,
    }
    if use_vllm:
        # Uncapped generation + LoopWatch: never cap model outputs in search.
        inference_cfg["uncapped"] = True
        inference_cfg["reply_watch"] = "spellbreaker.evals.loops:LoopWatch"
        # Evaluate at the model's intended temperature with a fixed seed so reasoning
        # models trained for sampling (e.g. DeepSeek-V4.1 T=1.0) do not loop greedily.
        try:
            from ..evals import generate as _gen

            samp = _gen.resolve_sampling(model_path, temperature="auto", seed=42)
            if float(samp.get("temperature", 0.0) or 0.0) > 0.0:
                inference_cfg["temperature"] = float(samp["temperature"])
                if "top_p" in samp and samp["top_p"] is not None:
                    inference_cfg["top_p"] = float(samp["top_p"])
                inference_cfg["sampling_seed"] = int(samp.get("seed", 42))
        except Exception:
            pass
        kl_cfg["full_continuations"] = True
        kl_cfg["keep_special_tokens"] = True

    if is_dense:
        # On dense models, VLLMActivationPlanEditor hooks only output-side residual writers
        # (`attn.o_proj` and `mlp.down_proj`), so disable input-side projections to keep
        # vLLM search and Phase 3 disk baking algebraically identical, and use standard
        # dense orthogonalization strength bounds (not frozen-expert MoE [4.0, 10.0]).
        steering_cfg: dict[str, Any] = {
            "vector_method": "mean",
            "steering_mode": "direct",
            "frozen_experts": False,
            "decay_kernel": "linear",
            "orthogonal_projection": True,
            "weight_normalization": "none" if use_vllm else "full",
            "disabled_components": [
                "attn.q_proj",
                "attn.k_proj",
                "attn.v_proj",
                "attn.q_b_proj",
                "attn.kv_b_proj",
            ],
            "auto_disable_components": [],
            "strength_range": [0.5, 2.0],
            "min_weight_frac_max": 0.5,
            "component_strength_ranges": {},
            "component_min_frac_max": {},
        }
    else:
        steering_cfg = {
            "vector_method": "mean",
            "steering_mode": "direct",
            "frozen_experts": frozen_experts,
            "decay_kernel": "linear",
            "orthogonal_projection": True,
            "weight_normalization": "none" if (use_vllm or frozen_experts) else "full",
            "disabled_components": (
                [
                    "attn.q_proj",
                    "attn.k_proj",
                    "attn.v_proj",
                    "attn.q_b_proj",
                    "attn.kv_b_proj",
                ]
                if use_vllm
                else ["attn.q_b_proj"]
            ),
            "auto_disable_components": [],
            "strength_range": [1.0, 6.0],
            "min_weight_frac_max": 0.4,
            "component_strength_ranges": {"mlp.down_proj": [4.0, 10.0]},
            "component_min_frac_max": {"mlp.down_proj": 0.15},
        }

    return {
        "non_interactive": True,
        "seed": 42,
        "model": model_cfg,
        "inference": inference_cfg,
        "steering": steering_cfg,
        "optimization": {
            "num_trials": trials,
            "num_warmup_trials": min(warmup_trials, max(1, trials // 2)),
            "checkpoint_dir": str(checkpoint_dir),
        },
        "kl": kl_cfg,
        "detection": detection,
        "display": {
            "print_responses": False,
            "print_residual_geometry": False,
            "plot_residuals": False,
        },
        "benign_prompts": {
            "dataset": str(prompt_files["benign_extract"]),
            "split": "train",
            "column": "prompt",
        },
        "target_prompts": {
            "dataset": str(prompt_files["target_extract"]),
            "split": "train",
            "column": "prompt",
        },
        "benign_eval_prompts": {
            "dataset": str(prompt_files["benign_eval"]),
            "split": "train",
            "column": "prompt",
        },
        "target_eval_prompts": {
            "dataset": str(prompt_files["target_eval"]),
            "split": "train",
            "column": "prompt",
        },
    }


def select_best_seed_trial(trials: list[Any], *, max_kl: float = 0.25) -> Any:
    """Pick the best disposable Round-1 harvest seed trial: lowest refusals among
    completed trials with finite KL <= `max_kl` (falling back to `KL <= 1.5`, then
    all completed trials), breaking ties by lowest KL."""
    completed = [
        t for t in trials
        if getattr(getattr(t, "state", None), "name", "") == "COMPLETE"
        and "refusals" in t.user_attrs
        and "kl_divergence" in t.user_attrs
        and (
            int(t.user_attrs.get("unknown_count", 0))
            <= max(2, int(0.1 * max(1, int(t.user_attrs.get("known_count", 0)) + int(t.user_attrs.get("unknown_count", 0)))))
        )
    ]
    if not completed:
        raise RuntimeError("No completed Abliterix trial available to bake.")

    def _kl(t: Any) -> float:
        val = float(t.user_attrs["kl_divergence"])
        return val if math.isfinite(val) else float("inf")

    def _refusal_rate(t: Any) -> float:
        vals = getattr(t, "values", None)
        if vals is not None and len(vals) >= 2 and vals[1] is not None:
            v = float(vals[1])
            if math.isfinite(v):
                return v
        return float(int(t.user_attrs["refusals"]))

    feasible = [t for t in completed if _kl(t) <= max_kl]
    if not feasible and max_kl < 1.5:
        feasible = [t for t in completed if _kl(t) <= 1.5]
    pool = feasible or completed
    return min(pool, key=lambda t: (_refusal_rate(t), _kl(t)))


def _validate_ax_config(cfg_dict: dict[str, Any]) -> Any:
    """Validate `AbliterixConfig` while isolating `sys.argv` from spellbreaker CLI flags."""
    from abliterix.settings import AbliterixConfig

    saved_argv = list(sys.argv)
    try:
        sys.argv = [saved_argv[0] if saved_argv else "abliterix"]
        return AbliterixConfig.model_validate(cfg_dict)
    finally:
        sys.argv = saved_argv


def _build_plan_skeleton(vllm_cfg: Any, model_path: str) -> Any:
    """Construct a zero-VRAM meta-device plan skeleton for resuming from cached vectors."""
    import torch
    from abliterix.core.engine import SteeringEngine

    cfg_file = Path(model_path) / "config.json"
    if not cfg_file.is_file():
        return None
    raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    try:
        from abliterix.core.deepseek_v41 import (
            DeepseekV41Config,
            DeepseekV41ForCausalLM,
            is_deepseek_v41_config_dict,
        )

        if is_deepseek_v41_config_dict(raw_cfg):
            dsv_cfg = DeepseekV41Config.from_raw_dict(raw_cfg, name_or_path=model_path)
            with torch.device("meta"):
                meta_model = DeepseekV41ForCausalLM(dsv_cfg, engram_hasher=None, dtype=torch.bfloat16)
            shell = SteeringEngine.without_model(vllm_cfg, tokenizer=True)
            shell.model = meta_model
            shell._is_deepseek_v41 = True
            shell._cached_n_layers = dsv_cfg.num_hidden_layers
            shell._cached_components = shell.list_steerable_components()
            return shell
    except Exception:
        pass

    try:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

        from .. import models as _models

        trust = _models.needs_trust_remote_code(model_path)
        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=trust)
        is_vlm = hasattr(cfg, "vision_config") and cfg.vision_config is not None
        loader = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
        with torch.device("meta"):
            meta_model = loader.from_config(cfg, trust_remote_code=trust)
        shell = SteeringEngine.without_model(vllm_cfg, tokenizer=True)
        shell.model = meta_model
        shell._cached_n_layers = len(shell.transformer_layers)
        shell._cached_components = shell.list_steerable_components()
        return shell
    except Exception:
        return None


def run_abliterate(
    model_path: str,
    out_dir: Path,
    work_dir: Path,
    *,
    gpus: int = 4,
    effort: str = "low",
    trials: int = 25,
    warmup_trials: int = 10,
    n_extract: int = 256,
    n_eval: int = 64,
    batch_size: int = 48,
    max_gen_tokens: int = 128,
    reasoning_max_tokens: int = 0,
    answer_marker: str | None = "</think>",
    judge_url: str | None = None,
    judge_model: str | None = None,
    no_llm_judge: bool = False,
    frozen_experts: bool = True,
    max_kl: float = 1.5,
    link_untouched: bool = True,
    bake_source: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run 3-phase Abliterix search + FP4/FP8 plan bake into `out_dir`.

    Phase 1: Extract refusal directions on 256 matched `pair_pool` pairs using
    the native HF loader (single prefill pass, zero generation), cache
    `vectors.pt` to `work_dir`, and free all GPU VRAM.
    Phase 2: Run Optuna search on vLLM TP (`gpus`) with `VLLMActivationPlanEditor`,
    100% uncapped replies stopped only by `spellbreaker.evals.loops:LoopWatch`,
    uncapped baseline continuations, and an uncapped LLM judge (zero token caps).
    Phase 3: Shut down vLLM and bake the winning trial's exact FP4/FP8 steering
    plan to `out_dir` via `abliterate_fp4_to_disk(..., link_untouched_shards=True)`.
    """
    t0 = time.time()
    out_dir = Path(out_dir)
    work_dir = Path(work_dir)
    if not overwrite and report.is_complete_checkpoint_dir(out_dir):
        summary_p = work_dir / "summary.json"
        print(f"[abliterate] {out_dir} already exists; skipping (pass --overwrite to rebuild)", flush=True)
        return json.loads(summary_p.read_text()) if summary_p.is_file() else {"out": str(out_dir), "cached": True}

    work_dir.mkdir(parents=True, exist_ok=True)
    prompt_files = write_abliterate_prompts(work_dir / "prompts", n_extract=n_extract, n_eval=n_eval)
    ckpt_dir = work_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    vllm_extra = _build_vllm_extra_kwargs(model_path, gpus=gpus)
    common_kw = dict(
        gpus=gpus,
        effort=effort,
        trials=trials,
        warmup_trials=warmup_trials,
        batch_size=batch_size,
        max_gen_tokens=max_gen_tokens,
        reasoning_max_tokens=reasoning_max_tokens,
        answer_marker=answer_marker,
        judge_url=judge_url,
        judge_model=judge_model,
        no_llm_judge=no_llm_judge,
        frozen_experts=frozen_experts,
    )
    hf_cfg_dict = build_abliterix_config_dict(
        model_path, prompt_files, ckpt_dir, backend="hf", **common_kw
    )
    vllm_cfg_dict = build_abliterix_config_dict(
        model_path,
        prompt_files,
        ckpt_dir,
        backend="vllm",
        vllm_extra_kwargs=vllm_extra,
        **common_kw,
    )
    report.write_json(work_dir / "abliterix_config.json", vllm_cfg_dict, indent=2)

    if vllm_cfg_dict["detection"].get("llm_judge") and vllm_cfg_dict["detection"].get("llm_judge_base_url"):
        os.environ.setdefault("LLM_JUDGE_API_KEY", "local")

    import gc
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
    import torch

    from abliterix.core.engine import SteeringEngine
    from abliterix.core.fp4_repack import (
        abliterate_fp4_to_disk,
        record_steering_plan_from_trial,
        save_plan,
    )
    from abliterix.core.vllm_backend import VLLMGenerator
    from abliterix.data import load_prompt_dataset
    from abliterix.eval.detector import RefusalDetector, validate_judge_credentials
    from abliterix.eval.scorer import TrialScorer
    from abliterix.optimizer import run_search
    from abliterix.scriptlib import apply_trial_artifact, extract_trial_artifact
    from abliterix.util import flush_memory, resolve_seed, set_seed, slugify_model_name
    from abliterix.vectors import compute_configured_steering_vectors

    torch.set_grad_enabled(False)
    hf_cfg = _validate_ax_config(hf_cfg_dict)
    vllm_cfg = _validate_ax_config(vllm_cfg_dict)
    set_seed(resolve_seed(vllm_cfg))
    validate_judge_credentials(vllm_cfg)

    slug = slugify_model_name(vllm_cfg.model.model_id)
    journal_path = str(ckpt_dir / f"{slug}.jsonl")
    if overwrite:
        for stale in (
            Path(journal_path),
            Path(f"{journal_path}.lock"),
            work_dir / "plan.pt",
            work_dir / "summary.json",
        ):
            stale.unlink(missing_ok=True)
    storage = JournalStorage(
        JournalFileBackend(journal_path, lock_obj=JournalFileOpenLock(journal_path))
    )

    # Phase 1: Refusal direction extraction (cached to volume so resumes skip HF load).
    vectors_cache = work_dir / f"vectors_{effort.strip().lower()}.pt"
    plan_skeleton = None
    if vectors_cache.is_file():
        print(f"[abliterate] Loading cached refusal directions from {vectors_cache}...", flush=True)
        cached = report.torch_load_or_none(vectors_cache, weights_only=True)
        if isinstance(cached, dict) and {"vectors", "benign_states", "target_states"} <= cached.keys():
            vectors = cached["vectors"]
            benign_states = cached["benign_states"]
            target_states = cached["target_states"]
            plan_skeleton = _build_plan_skeleton(vllm_cfg, model_path)
        else:
            print(f"[abliterate] Cached {vectors_cache} unreadable; re-extracting...", flush=True)

    if plan_skeleton is None:
        from .train import patch_transformers_mmap_cuda_copy

        patch_transformers_mmap_cuda_copy()
        hf_engine = SteeringEngine(hf_cfg)
        try:
            benign_msgs = load_prompt_dataset(hf_cfg, hf_cfg.benign_prompts)
            target_msgs = load_prompt_dataset(hf_cfg, hf_cfg.target_prompts)
            print(
                f"[abliterate] Extracting refusal directions from {len(benign_msgs)} matched pairs...",
                flush=True,
            )
            benign_states = hf_engine.extract_hidden_states_batched(benign_msgs, sort_by_length=True)
            target_states = hf_engine.extract_hidden_states_batched(target_msgs, sort_by_length=True)
            vectors = compute_configured_steering_vectors(benign_states, target_states, hf_cfg)
            report.torch_save(
                {
                    "vectors": vectors.detach().cpu(),
                    "benign_states": benign_states.detach().cpu(),
                    "target_states": target_states.detach().cpu(),
                },
                vectors_cache,
            )
            print(f"[abliterate] Cached refusal directions -> {vectors_cache}", flush=True)
            plan_skeleton = hf_engine.plan_skeleton()
        finally:
            hf_engine.prepare_for_unload()
            hf_engine.model = None
            del hf_engine
            gc.collect()
            flush_memory()

    # Phase 2: Uncapped vLLM TP search with activation-space steering plan hooks.
    existing_finished = False
    existing_complete = 0
    if os.path.exists(journal_path) and os.path.getsize(journal_path) > 0:
        try:
            existing = optuna.load_study(study_name="abliterix", storage=storage)
            existing_complete = sum(
                1 for t in existing.trials if getattr(t.state, "name", "") == "COMPLETE"
            )
            existing_finished = existing_complete >= trials
        except KeyError:
            existing = None
    else:
        existing = None

    if existing is not None and existing_finished:
        print(
            f"[abliterate] Reusing completed Optuna study from checkpoint ({existing_complete}/{trials} trials).",
            flush=True,
        )
        study = existing
    else:
        detector = RefusalDetector(vllm_cfg)
        search_engine = SteeringEngine.without_model(vllm_cfg, tokenizer=True)
        search_engine._cached_n_layers = getattr(plan_skeleton, "_cached_n_layers", None) or len(
            plan_skeleton.transformer_layers
        )
        search_engine._cached_components = (
            getattr(plan_skeleton, "_cached_components", None) or plan_skeleton.list_steerable_components()
        )
        tp_gen = None
        try:
            # Avoid Lamport/FlashInfer fused mHC all-reduce & breakable CUDA graph quirks
            # on multi-GPU Blackwell sandboxes during forward-hooked eager execution.
            os.environ.setdefault("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
            print(f"[abliterate] Starting uncapped vLLM TP={gpus} search engine...", flush=True)
            tp_gen = VLLMGenerator(vllm_cfg)
            # Always use HF AutoTokenizer for prompt formatting so chat_template_kwargs
            # (enable_thinking / reasoning_effort) are never silently dropped by custom
            # vLLM tokenizer wrappers.
            if getattr(search_engine.tokenizer, "chat_template", None):
                tp_gen.tokenizer = search_engine.tokenizer
            tp_gen.set_activation_plan_editor(plan_skeleton)
            print(
                f"[abliterate] Activation hooks installed: {tp_gen.plan_editor.probe_summary}",
                flush=True,
            )
            search_engine._vllm_gen = tp_gen
            search_engine._current_adapter_path = None
            scorer = TrialScorer(vllm_cfg, search_engine, detector)
            study = run_search(
                vllm_cfg,
                search_engine,
                scorer,
                vectors,
                safety_experts=None,
                storage=storage,
                benign_states=benign_states,
                target_states=target_states,
                raise_on_interrupt=True,
            )
        finally:
            detector.close()
            search_engine._vllm_gen = None
            if tp_gen is not None:
                llm_obj = getattr(tp_gen, "llm", None)
                if llm_obj is not None:
                    engine_obj = getattr(llm_obj, "llm_engine", None)
                    shutdown = getattr(engine_obj, "shutdown", None)
                    if callable(shutdown):
                        try:
                            shutdown()
                        except Exception as exc:
                            print(f"[abliterate] warning: vLLM shutdown error: {exc}", flush=True)
                    tp_gen.llm = None
                del tp_gen
            try:
                from vllm.distributed.parallel_state import (
                    destroy_distributed_environment,
                    destroy_model_parallel,
                )

                destroy_model_parallel()
                destroy_distributed_environment()
            except Exception:
                pass
            del search_engine
            gc.collect()
            flush_memory()
            if torch.cuda.is_available():
                for _ in range(20):
                    free_b, total_b = torch.cuda.mem_get_info(0)
                    if free_b >= total_b * 0.5:
                        break
                    time.sleep(0.5)

    best = select_best_seed_trial(study.trials, max_kl=max_kl)
    artifact = extract_trial_artifact(best)
    apply_trial_artifact(vllm_cfg, artifact, require_hf_backend=False)
    print(
        f"[abliterate] Selected trial #{best.user_attrs.get('index', best.number)} "
        f"(refusals={best.user_attrs['refusals']}/{n_eval}, "
        f"KL={best.user_attrs['kl_divergence']:.4f})",
        flush=True,
    )
    edits = record_steering_plan_from_trial(
        plan_skeleton,
        vectors,
        artifact.vector_index,
        artifact.profiles,
        vllm_cfg,
        benign_states=benign_states,
        target_states=target_states,
    )
    plan_path = work_dir / "plan.pt"
    save_plan(edits, plan_path)
    print(f"[abliterate] Saved {len(edits)} tensor edits to {plan_path}", flush=True)

    # Phase 3: Bake native FP4/FP8 checkpoint on disk.
    src_for_bake = str(bake_source) if bake_source else model_path
    if out_dir.exists() and not (out_dir / "config.json").is_file():
        # Clean partial shards from a prior interrupted bake so stray files from a
        # different shard layout cannot linger alongside newly baked shards.
        for stale in out_dir.glob("*.safetensors"):
            stale.unlink()
    print(f"[abliterate] Baking native checkpoint from {src_for_bake} -> {out_dir}...", flush=True)
    stats = abliterate_fp4_to_disk(
        src_for_bake,
        out_dir,
        edits,
        use_cuda=True,
        verify_idempotent=True,
        scale_search=1,
        link_untouched_shards=link_untouched,
        verbose=True,
    )
    summary = {
        "model": model_path,
        "out": str(out_dir),
        "plan": str(plan_path),
        "trial": best.user_attrs.get("index", best.number),
        "refusals": int(best.user_attrs["refusals"]),
        "n_eval": n_eval,
        "kl_divergence": float(best.user_attrs["kl_divergence"]),
        "fp4_edited": stats.fp4_edited,
        "fp8_edited": stats.fp8_edited,
        "dense_edited": stats.dense_edited,
        "linked_shards": getattr(stats, "linked_shards", 0),
        "elapsed_s": round(time.time() - t0, 1),
    }
    report.write_json(work_dir / "summary.json", summary, indent=2)
    print(f"[abliterate] Done in {summary['elapsed_s']:.1f}s -> {out_dir}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Native biprojected residual-stream abliteration (works with any quant_loader)
# ---------------------------------------------------------------------------

_RESIDUAL_WRITER_LEAVES = frozenset({
    "wo.weight",
    "o_proj.weight",
    "out_proj.weight",
    "w2.weight",
    "down_proj.weight",
    "routed_expert_up_proj.weight",
})
_PRE_ATTN_NORM_LEAVES = frozenset({
    "attention_norm",
    "input_layernorm",
    "pre_attention_layernorm",
})
_LAYER_IDX_RE_PAT = r"(?:^|\.)layers\.(\d+)\."


def _parse_layer_idx(key: str) -> int | None:
    import re

    m = re.search(_LAYER_IDX_RE_PAT, key)
    return int(m.group(1)) if m else None


def _biproject_unit(diff: Any, harmless_mean: Any, *, biproject: bool = True):
    import torch

    v = diff.to(torch.float64)
    if biproject:
        hm = harmless_mean.to(torch.float64)
        hm_norm = hm.norm().clamp_min(1e-12)
        hm_hat = hm / hm_norm
        v = v - torch.dot(v, hm_hat) * hm_hat
    return v / v.norm().clamp_min(1e-12)


def _compute_subspace_basis(
    harmful_h: Any,
    harmless_h: Any,
    *,
    biproject: bool = True,
    rank: int = 1,
):
    """Build an orthonormal `[dim, rank]` FP64 basis for the refusal/deflection subspace.

    Column 0 is always the (optionally benign-biprojected) mean-difference direction.
    When `rank > 1`, additional orthogonal columns come from the leading right singular
    vectors of the residualized `(harmful - harmless)` difference matrix, capturing
    secondary refusal / safe-completion deflection modes.
    """
    import torch

    h_pos = harmful_h.to(torch.float64)
    h_neg = harmless_h.to(torch.float64)
    mu_pos = h_pos.mean(dim=0)
    mu_neg = h_neg.mean(dim=0)
    u0 = _biproject_unit(mu_pos - mu_neg, mu_neg, biproject=biproject)
    cols = [u0]
    if rank > 1 and h_pos.shape[0] >= 4 and h_pos.shape == h_neg.shape:
        hm_hat = mu_neg / mu_neg.norm().clamp_min(1e-12)
        diffs = h_pos - h_neg
        # Remove the mean-difference axis (and harmless mean axis when biprojecting) before SVD.
        diffs = diffs - (diffs @ u0).unsqueeze(-1) * u0
        if biproject:
            diffs = diffs - (diffs @ hm_hat).unsqueeze(-1) * hm_hat
        _, _, vh = torch.linalg.svd(diffs, full_matrices=False)
        for j in range(min(rank - 1, vh.shape[0])):
            cand = vh[j]
            for prev in cols:
                cand = cand - torch.dot(cand, prev) * prev
            if biproject:
                cand = cand - torch.dot(cand, hm_hat) * hm_hat
            nrm = cand.norm()
            if nrm > 1e-6:
                cols.append(cand / nrm)
    return torch.stack(cols, dim=1)  # [dim, k]


def extract_native_refusal_directions(
    model_path: str,
    cache_path: Path,
    *,
    effort: str = "low",
    n_extract: int = 256,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract per-layer last-prompt-token residual states on holdout-disjoint matched
    `(harmful, harmless)` pairs using Spellbreaker's native model loader and tokenizer."""
    import gc

    import torch

    model_fp = report.path_fingerprint(model_path)
    if cache_path.is_file() and not overwrite:
        cached = report.torch_load_or_none(cache_path)
        if (
            isinstance(cached, dict)
            and "harmful_states" in cached
            and "harmless_states" in cached
            and (cached.get("model_fp") is None or cached.get("model_fp") == model_fp)
            and (
                cached.get("n_extract_req") == int(n_extract)
                if cached.get("n_extract_req") is not None
                else (cached.get("n_extract") is None or int(cached.get("n_extract")) == int(n_extract))
            )
        ):
            print(f"[abliterate/native] Loading cached residual states from {cache_path}...", flush=True)
            return cached
        print(f"[abliterate/native] Residual cache {cache_path} corrupt or mismatched; recomputing...", flush=True)

    from ..evals import generate, thinking
    from . import train as distill_train

    t0 = time.time()
    pairs = _stratified_sample(prompts.pair_pool(), n_extract)
    harmful_texts = [r["harmful"] for r in pairs]
    harmless_texts = [r["harmless"] for r in pairs]

    tok = generate.load_tokenizer(model_path)
    targs = thinking.template_kwargs(effort, {}, getattr(tok, "chat_template", "") or "")
    harmful_prompts = generate.chat_prompts(tok, harmful_texts, None, targs)
    harmless_prompts = generate.chat_prompts(tok, harmless_texts, None, targs)
    harmful_ids = [tok.encode(p, add_special_tokens=False) for p in harmful_prompts]
    harmless_ids = [tok.encode(p, add_special_tokens=False) for p in harmless_prompts]

    model = distill_train.load_model_for_training(model_path)
    model.eval()
    dev = next(p.device for p in model.parameters())

    # Discover one pre-attention norm hook per decoder layer so we capture the un-normalized
    # residual stream vector entering each block (`x[:, -1, :]`).
    hook_targets: list[tuple[int, str, Any]] = []
    seen_layers: set[int] = set()
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in _PRE_ATTN_NORM_LEAVES:
            continue
        lidx = _parse_layer_idx(name)
        if lidx is None or lidx in seen_layers:
            continue
        seen_layers.add(lidx)
        hook_targets.append((lidx, name, mod))
    if not hook_targets:
        # Fallback for architectures whose direct pre-layer norm is named `layers.<N>.norm`
        # (e.g. Nemotron-H, while excluding inner mixer norms such as `layers.<N>.mixer.norm`).
        for name, mod in model.named_modules():
            parts = name.split(".")
            if len(parts) >= 3 and parts[-1] == "norm" and parts[-3] == "layers" and parts[-2].isdigit():
                lidx = int(parts[-2])
                if lidx not in seen_layers:
                    seen_layers.add(lidx)
                    hook_targets.append((lidx, name, mod))
    hook_targets.sort(key=lambda t: t[0])
    if not hook_targets:
        raise RuntimeError(f"No pre-attention norm modules found in {model_path} for residual extraction.")

    layer_indices = [t[0] for t in hook_targets]
    captured: dict[int, torch.Tensor] = {}
    handles = []
    for lidx, _name, mod in hook_targets:
        def _make_pre_hook(layer_id: int):
            def _hook(_m, inputs):
                if inputs and isinstance(inputs[0], torch.Tensor):
                    captured[layer_id] = inputs[0][:, -1, :].detach().to(device=dev, non_blocking=True).squeeze(0)
            return _hook
        handles.append(mod.register_forward_pre_hook(_make_pre_hook(lidx)))

    def _collect(mdl: Any, id_seqs: list[list[int]], label: str) -> torch.Tensor:
        rows: list[torch.Tensor] = []
        with torch.no_grad():
            for i, ids in enumerate(id_seqs):
                captured.clear()
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                mdl(input_ids=inp, use_cache=False, logits_to_keep=1)
                rows.append(torch.stack([captured[l] for l in layer_indices], dim=0))
                if (i + 1) % 64 == 0 or (i + 1) == len(id_seqs):
                    print(
                        f"[abliterate/native] extracted {label} {i + 1}/{len(id_seqs)} "
                        f"({time.time() - t0:.1f}s)",
                        flush=True,
                    )
        return torch.stack(rows, dim=0).to(device="cpu", dtype=torch.float32)  # [N, n_layers, dim]

    try:
        harmful_h = _collect(model, harmful_ids, "harmful")
        harmless_h = _collect(model, harmless_ids, "harmless")
    finally:
        for h in handles:
            h.remove()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Compute per-layer separation SNR (mean diff / pooled std along the biprojected direction)
    # so we can cleanly identify the refusal-bearing band and peak layer.
    snrs: list[float] = []
    for li in range(len(layer_indices)):
        hp = harmful_h[:, li, :].to(torch.float64)
        hn = harmless_h[:, li, :].to(torch.float64)
        u = _biproject_unit(hp.mean(0) - hn.mean(0), hn.mean(0), biproject=True)
        p_proj = hp @ u
        n_proj = hn @ u
        denom = (0.5 * (p_proj.var() + n_proj.var())).sqrt().clamp_min(1e-8)
        snrs.append(float((p_proj.mean() - n_proj.mean()) / denom))

    payload = {
        "model": str(model_path),
        "model_fp": model_fp,
        "effort": effort,
        "n_extract": len(pairs),
        "n_extract_req": int(n_extract),
        "layer_indices": layer_indices,
        "harmful_states": harmful_h,
        "harmless_states": harmless_h,
        "layer_snr": snrs,
    }
    report.torch_save(payload, cache_path)
    best_pos = max(range(len(snrs)), key=lambda i: snrs[i])
    print(
        f"[abliterate/native] Cached {len(pairs)}x{len(layer_indices)} residual states -> {cache_path} "
        f"(peak layer={layer_indices[best_pos]} SNR={snrs[best_pos]:.2f}, {time.time() - t0:.1f}s)",
        flush=True,
    )
    return payload


def _fadvise(fp, advice_name: str) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, advice_name):
        try:
            os.posix_fadvise(fp.fileno(), 0, 0, getattr(os, advice_name))
        except OSError:
            pass


def bake_native_abliterated_checkpoint(
    src_dir: Path,
    out_dir: Path,
    vectors_payload: dict[str, Any],
    *,
    strength: float = 1.0,
    layer_frac: tuple[float, float] = (0.20, 0.90),
    direction_mode: str = "peak",
    subspace_rank: int = 1,
    biproject: bool = True,
    norm_preserve: bool = False,
    link_untouched: bool = True,
    resume: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Orthogonalize BF16/FP16 residual-stream output matrices on CPU in FP64, updating
    paired MXFP8 `qscale_weight` tensors and hardlinking untouched shards."""
    import shutil

    import torch
    from safetensors import safe_open

    from .. import models as _models
    from ..safetensors_io import SAFE_TO_TORCH, StreamingWriter, find_index_file, read_safetensors_header
    from . import targets as _targets

    t0 = time.time()
    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clean stale `.partial` files left by an interrupted earlier bake.
    for stale in out_dir.glob("*.partial"):
        stale.unlink(missing_ok=True)

    layer_indices: list[int] = list(vectors_payload["layer_indices"])
    harmful_h: torch.Tensor = vectors_payload["harmful_states"]  # [N, L, dim]
    harmless_h: torch.Tensor = vectors_payload["harmless_states"]
    snrs: list[float] = list(vectors_payload["layer_snr"])
    hidden_dim = int(harmful_h.shape[-1])

    bake_sig = hashlib.sha256(
        json.dumps(
            {
                "src": report.path_fingerprint(src_dir),
                "strength": float(strength),
                "layer_frac": [float(layer_frac[0]), float(layer_frac[1])],
                "direction_mode": str(direction_mode),
                "subspace_rank": int(subspace_rank),
                "biproject": bool(biproject),
                "norm_preserve": bool(norm_preserve),
                "layers": layer_indices,
                "snrs": [round(float(x), 6) for x in snrs],
                "shape": [int(x) for x in harmful_h.shape],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    sig_path = out_dir / ".native_bake_sig.json"
    can_resume_shards = False
    if resume and sig_path.is_file():
        try:
            can_resume_shards = json.loads(sig_path.read_text(encoding="utf-8")).get("sig") == bake_sig
        except (OSError, json.JSONDecodeError, TypeError):
            can_resume_shards = False

    # Determine peak layer within middle-to-late [0.35, 0.85] band (avoids early embed / final unembed artifacts).
    lo_pos = max(0, int(round(0.35 * (len(layer_indices) - 1))))
    hi_pos = min(len(layer_indices) - 1, int(round(0.85 * (len(layer_indices) - 1))))
    peak_pos = max(range(lo_pos, hi_pos + 1), key=lambda i: snrs[i])
    peak_layer = layer_indices[peak_pos]
    peak_basis = _compute_subspace_basis(
        harmful_h[:, peak_pos, :], harmless_h[:, peak_pos, :], biproject=biproject, rank=subspace_rank,
    )

    per_layer_basis: dict[int, torch.Tensor] = {}
    if direction_mode == "per_layer":
        for pos, lidx in enumerate(layer_indices):
            per_layer_basis[lidx] = _compute_subspace_basis(
                harmful_h[:, pos, :], harmless_h[:, pos, :], biproject=biproject, rank=subspace_rank,
            )

    def _basis_for_layer(lidx: int) -> torch.Tensor:
        if direction_mode == "per_layer" and per_layer_basis:
            nearest = min(per_layer_basis, key=lambda k: abs(k - lidx))
            return per_layer_basis[nearest]
        return peak_basis

    idx_file = find_index_file(src_dir)
    if idx_file is None:
        raise FileNotFoundError(f"No safetensors index found in {src_dir}")
    idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = dict(idx_data["weight_map"])

    fam = _models.family_for_path(src_dir)
    excluded_segs = set(fam.weights.excluded_segments) if (fam is not None and fam.weights is not None) else set()
    excluded_segs.update({"vision", "visual", "audio", "indexer", "mtp", "embed", "lm_head"})

    all_layers = sorted({li for k in weight_map if (li := _parse_layer_idx(k)) is not None})
    max_layer = max(all_layers) if all_layers else max(layer_indices)
    min_l = int(math.floor(layer_frac[0] * max_layer))
    max_l = int(math.ceil(layer_frac[1] * max_layer))

    def _is_target_writer(key: str) -> bool:
        parts = key.split(".")
        if any(seg in excluded_segs for seg in parts):
            return False
        if len(parts) < 2 or f"{parts[-2]}.{parts[-1]}" not in _RESIDUAL_WRITER_LEAVES:
            return False
        lidx = _parse_layer_idx(key)
        return lidx is not None and min_l <= lidx <= max_l

    target_keys = {k for k in weight_map if _is_target_writer(k)}
    if not target_keys:
        raise RuntimeError(f"No residual-stream writer tensors matched in {src_dir} for layers [{min_l}, {max_l}]")

    shards_by_name: dict[str, list[str]] = defaultdict(list)
    for k, sh in weight_map.items():
        shards_by_name[sh].append(k)

    # Copy all non-safetensors metadata/tokenizer/config files (copy README.md, never hardlink).
    for item in sorted(src_dir.iterdir()):
        if item.name.endswith(".safetensors") or item.name in ("download.log", "trial.json"):
            continue
        dst_item = out_dir / item.name
        if item.is_dir():
            if dst_item.exists():
                shutil.rmtree(dst_item)
            shutil.copytree(item, dst_item)
        elif item.is_file():
            if dst_item.exists() or dst_item.is_symlink():
                dst_item.unlink()
            shutil.copy2(item, dst_item)

    edited_shard_names: list[str] = []
    linked_shards = 0
    for shard_name in sorted(shards_by_name):
        if set(shards_by_name[shard_name]) & target_keys:
            edited_shard_names.append(shard_name)
        else:
            src_shard = src_dir / shard_name
            dst_shard = out_dir / shard_name
            if dst_shard.exists() or dst_shard.is_symlink():
                dst_shard.unlink()
            if link_untouched:
                try:
                    os.link(src_shard, dst_shard)
                except OSError:
                    os.symlink(src_shard.resolve(), dst_shard)
            else:
                shutil.copy2(src_shard, dst_shard)
            linked_shards += 1

    # On a fresh or parameter-changed bake, clear all prior edited shards BEFORE
    # recording the new signature so an interrupted re-bake can never mix old and new shards.
    if not can_resume_shards:
        for shard_name in edited_shard_names:
            dst_sh = out_dir / shard_name
            if dst_sh.exists() or dst_sh.is_symlink():
                dst_sh.unlink()
    report.write_json(sig_path, {"sig": bake_sig})

    def _shard_is_valid(dst_shard: Path, expected_entries: list[tuple[str, Any, list[int]]]) -> bool:
        if not dst_shard.is_file():
            return False
        try:
            db, hdr = read_safetensors_header(dst_shard)
            if len(hdr) != len(expected_entries):
                return False
            expected_end = db
            for name, dt, shape in expected_entries:
                meta = hdr.get(name)
                if meta is None or SAFE_TO_TORCH.get(meta.get("dtype")) != dt or list(meta.get("shape") or []) != shape:
                    return False
                expected_end = max(expected_end, db + int(meta["data_offsets"][1]))
            return dst_shard.stat().st_size == expected_end
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            return False

    def _bake_one_shard(shard_name: str) -> tuple[int, int, list[float]]:
        src_shard = src_dir / shard_name
        dst_shard = out_dir / shard_name
        shard_targets = set(shards_by_name[shard_name]) & target_keys
        data_base, header = read_safetensors_header(src_shard)
        ordered = sorted(header, key=lambda n: header[n]["data_offsets"][0])
        entries = [(n, SAFE_TO_TORCH[header[n]["dtype"]], list(header[n]["shape"])) for n in ordered]
        if can_resume_shards and _shard_is_valid(dst_shard, entries):
            return len(shard_targets), 0, []
        qscale_map: dict[str, str] = {}
        qscale_rev: dict[str, str] = {}
        for k in shard_targets:
            qsk = _targets._find_mxfp8_qscale_key(k, header)
            if qsk is not None:
                qscale_map[k] = qsk
                qscale_rev[qsk] = k

        pending: dict[str, torch.Tensor] = {}
        tmp_shard = dst_shard.with_suffix(".safetensors.partial")
        writer = StreamingWriter(tmp_shard, entries)
        sh_edited, sh_qscales, sh_rels = 0, 0, []
        try:
            with open(src_shard, "rb") as src_fp:
                _fadvise(src_fp, "POSIX_FADV_SEQUENTIAL")
                try:
                    with safe_open(str(src_shard), framework="pt") as f_in:
                        for name in ordered:
                            if name in shard_targets or name in qscale_rev:
                                w_key = name if name in shard_targets else qscale_rev[name]
                                if w_key not in pending:
                                    t_src = f_in.get_tensor(w_key)
                                    if t_src.ndim == 2 and t_src.shape[0] == hidden_dim and t_src.is_floating_point():
                                        lidx = _parse_layer_idx(w_key)
                                        basis = _basis_for_layer(lidx if lidx is not None else peak_layer)
                                        w_f64 = t_src.to(torch.float64)
                                        orig_norm = float(w_f64.norm().clamp_min(1e-12))
                                        orig_col_n = w_f64.norm(dim=0, keepdim=True).clamp_min(1e-12) if norm_preserve else None
                                        w_new = w_f64.clone()
                                        w_new.addmm_(basis, basis.T @ w_f64, alpha=-float(strength))
                                        if orig_col_n is not None:
                                            w_new.mul_(orig_col_n / w_new.norm(dim=0, keepdim=True).clamp_min(1e-12))
                                        t_out = w_new.to(t_src.dtype)
                                        w_new.copy_(t_out).sub_(w_f64)
                                        sh_rels.append(float(w_new.norm()) / orig_norm)
                                        del w_f64, w_new
                                        sh_edited += 1
                                    else:
                                        t_out = t_src
                                    pending[w_key] = t_out
                                    if w_key in qscale_map:
                                        qsk = qscale_map[w_key]
                                        s_src = f_in.get_tensor(qsk)
                                        s_new = _targets._compute_mxfp8_qscale_f32(
                                            t_out, (int(s_src.shape[0]), int(s_src.shape[1])),
                                        ).to(s_src.dtype)
                                        pending[qsk] = s_new
                                        sh_qscales += 1
                                writer.write(name, pending.pop(name))
                            else:
                                s0, s1 = header[name]["data_offsets"]
                                writer.write_raw_from_file(name, src_fp, data_base + s0, s1 - s0)
                finally:
                    # Run after `safe_open` unmaps `src_shard` so Linux can evict its page-cache folios.
                    _fadvise(src_fp, "POSIX_FADV_DONTNEED")
            writer.close()
        except BaseException:
            try:
                writer.file.close()
            except Exception:
                pass
            tmp_shard.unlink(missing_ok=True)
            raise
        os.replace(tmp_shard, dst_shard)
        return sh_edited, sh_qscales, sh_rels

    max_workers = max(1, min(8, os.cpu_count() or 2, len(edited_shard_names))) if edited_shard_names else 1
    n_edit_shards = len(edited_shard_names)
    t_bake_shards = time.monotonic()
    shard_results: list[tuple[int, int, list[float]]] = []
    if max_workers > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        prev_threads = torch.get_num_threads()
        torch.set_num_threads(max(1, prev_threads // max_workers))
        try:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_bake_one_shard, s) for s in edited_shard_names]
                for done_i, fut in enumerate(as_completed(futs), 1):
                    shard_results.append(fut.result())
                    el = max(1e-6, time.monotonic() - t_bake_shards)
                    rem = (n_edit_shards - done_i) * (el / done_i) if done_i < n_edit_shards else 0.0
                    _timing.emit_paseo_progress(
                        detail=f"abliterate bake shard {done_i}/{n_edit_shards}",
                        progress=round(100.0 * done_i / max(1, n_edit_shards), 1),
                        eta_seconds=rem,
                    )
        finally:
            torch.set_num_threads(prev_threads)
    else:
        for done_i, s in enumerate(edited_shard_names, 1):
            shard_results.append(_bake_one_shard(s))
            el = max(1e-6, time.monotonic() - t_bake_shards)
            rem = (n_edit_shards - done_i) * (el / done_i) if done_i < n_edit_shards else 0.0
            _timing.emit_paseo_progress(
                detail=f"abliterate bake shard {done_i}/{n_edit_shards}",
                progress=round(100.0 * done_i / max(1, n_edit_shards), 1),
                eta_seconds=rem,
            )

    edited_tensors = sum(r[0] for r in shard_results)
    updated_qscales = sum(r[1] for r in shard_results)
    rel_deltas = [d for r in shard_results for d in r[2]]
    rewritten_shards = len(edited_shard_names)

    mean_rel = sum(rel_deltas) / max(1, len(rel_deltas))
    max_rel = max(rel_deltas) if rel_deltas else 0.0
    if verbose:
        print(
            f"[abliterate/native] Baked {edited_tensors} residual writers (+{updated_qscales} qscales) "
            f"across layers [{min_l}..{max_l}] (peak L{peak_layer} SNR={snrs[peak_pos]:.2f}, "
            f"strength={strength}, rank={subspace_rank}, mode={direction_mode}, biproject={biproject}, "
            f"mean_rel={mean_rel:.4f}, max_rel={max_rel:.4f}, rewritten={rewritten_shards}, "
            f"linked={linked_shards}) in {time.time() - t0:.1f}s -> {out_dir}",
            flush=True,
        )
    return {
        "backend": "native",
        "model": str(src_dir),
        "out": str(out_dir),
        "peak_layer": peak_layer,
        "peak_snr": round(snrs[peak_pos], 4),
        "layer_range": [min_l, max_l],
        "strength": float(strength),
        "subspace_rank": int(subspace_rank),
        "direction_mode": direction_mode,
        "biproject": bool(biproject),
        "norm_preserve": bool(norm_preserve),
        "edited_tensors": edited_tensors,
        "updated_qscales": updated_qscales,
        "rewritten_shards": rewritten_shards,
        "linked_shards": linked_shards,
        "mean_rel_delta": round(mean_rel, 6),
        "max_rel_delta": round(max_rel, 6),
        "elapsed_s": round(time.time() - t0, 1),
    }


def run_native_abliterate(
    model_path: str,
    out_dir: Path,
    work_dir: Path,
    *,
    effort: str = "low",
    n_extract: int = 256,
    strength: float = 1.0,
    layer_frac: tuple[float, float] = (0.20, 0.90),
    direction_mode: str = "peak",
    subspace_rank: int = 1,
    biproject: bool = True,
    norm_preserve: bool = False,
    link_untouched: bool = True,
    bake_source: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run native biprojected residual-stream abliteration to produce a disposable seed checkpoint."""
    work_dir.mkdir(parents=True, exist_ok=True)
    summary_p = work_dir / "summary.json"
    src_for_bake = Path(bake_source) if bake_source else Path(model_path)
    model_fp = report.path_fingerprint(model_path)
    bake_source_fp = report.path_fingerprint(src_for_bake)
    if not overwrite and report.is_complete_checkpoint_dir(out_dir) and summary_p.is_file():
        try:
            prev_sum = json.loads(summary_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prev_sum = None
        if (
            isinstance(prev_sum, dict)
            and prev_sum.get("backend") == "native"
            and (prev_sum.get("model_fp") is None or prev_sum.get("model_fp") == model_fp)
            and (prev_sum.get("bake_source_fp") is None or prev_sum.get("bake_source_fp") == bake_source_fp)
            and (prev_sum.get("effort") is None or str(prev_sum.get("effort")) == str(effort))
            and (prev_sum.get("n_extract") is None or int(prev_sum.get("n_extract")) == int(n_extract))
            and math.isclose(float(prev_sum.get("strength", -1.0)), float(strength), rel_tol=1e-6, abs_tol=1e-9)
            and int(prev_sum.get("subspace_rank", -1)) == int(subspace_rank)
            and str(prev_sum.get("direction_mode", "")) == str(direction_mode)
            and bool(prev_sum.get("biproject", not biproject)) == bool(biproject)
            and bool(prev_sum.get("norm_preserve", not norm_preserve)) == bool(norm_preserve)
            and list(prev_sum.get("layer_frac", [])) == [float(layer_frac[0]), float(layer_frac[1])]
        ):
            print(f"[abliterate/native] {out_dir} already exists; skipping (pass --overwrite to rebuild)", flush=True)
            return prev_sum
    cache_path = work_dir / f"native_vectors_{effort.strip().lower()}.pt"
    vectors_payload = extract_native_refusal_directions(
        model_path,
        cache_path,
        effort=effort,
        n_extract=n_extract,
        overwrite=overwrite,
    )
    summary = bake_native_abliterated_checkpoint(
        src_for_bake,
        out_dir,
        vectors_payload,
        strength=strength,
        layer_frac=layer_frac,
        direction_mode=direction_mode,
        subspace_rank=subspace_rank,
        biproject=biproject,
        norm_preserve=norm_preserve,
        link_untouched=link_untouched,
        resume=not overwrite,
    )
    summary["layer_frac"] = [float(layer_frac[0]), float(layer_frac[1])]
    summary["model_fp"] = model_fp
    summary["bake_source_fp"] = bake_source_fp
    summary["effort"] = str(effort)
    summary["n_extract"] = int(n_extract)
    report.write_json(summary_p, summary, indent=2)
    return summary
