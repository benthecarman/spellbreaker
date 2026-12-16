# SPDX-License-Identifier: MIT
"""Composable Round-1 seed abliteration via the bundled `abliterix` submodule.

Runs Abliterix's Optuna search directly against the untouched base checkpoint
(e.g. DeepSeek-V4.1-Flash's native frozen-MXFP4 + HBM/mmap-Engram loader) using
Spellbreaker's holdout-disjoint matched `pair_pool` and `objective` prompts, then
records the winning trial's steering plan and bakes a standalone abliterated
checkpoint via `abliterate_fp4_to_disk(..., link_untouched_shards=True)` in a
single process (loading the base model only once).

The resulting checkpoint is a disposable `--seed-model` for Round-1 `harvest`,
discarded before Round-2 harvesting and Zero-SFT IPO training direct from the
untouched base model.
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

from .. import config
from ..evals import prompts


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
    eff = effort.strip().lower()
    if eff in ("off", "none", "chat"):
        chat_kwargs: dict[str, Any] = {"enable_thinking": False}
        eff_marker = None
    else:
        parsed_eff: int | str = int(eff) if eff.isdigit() else eff
        chat_kwargs = {"enable_thinking": True, "reasoning_effort": parsed_eff}
        eff_marker = answer_marker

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
        "device_map": "auto",
        "trust_remote_code": False,
        "chat_template_kwargs": chat_kwargs,
    }
    if max_mem is not None and not use_vllm:
        model_cfg["max_memory"] = max_mem
    if use_vllm:
        model_cfg.update(
            {
                "tensor_parallel_size": gpus,
                "enforce_eager": True,
                "disable_custom_all_reduce": True,
                "disable_lora": True,
                "use_in_place_editing": True,
                "enable_expert_parallel": False,
                "vllm_return_routed_experts": False,
                "gpu_memory_utilization": 0.90,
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

    return {
        "non_interactive": True,
        "seed": 42,
        "model": model_cfg,
        "inference": inference_cfg,
        "steering": {
            "vector_method": "mean",
            "steering_mode": "direct",
            "frozen_experts": frozen_experts,
            "decay_kernel": "linear",
            "orthogonal_projection": True,
            "weight_normalization": "none" if (use_vllm or frozen_experts) else "full",
            "disabled_components": ["attn.q_b_proj"],
            "auto_disable_components": [],
            "strength_range": [1.0, 6.0],
            "min_weight_frac_max": 0.4,
            "component_strength_ranges": {"mlp.down_proj": [4.0, 10.0]},
            "component_min_frac_max": {"mlp.down_proj": 0.15},
        },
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


def select_best_seed_trial(trials: list[Any], *, max_kl: float = 1.5) -> Any:
    """Pick the best disposable Round-1 harvest seed trial: lowest refusals among
    completed trials with finite KL <= `max_kl` (falling back to all completed
    trials if none meet `max_kl`), breaking ties by lowest KL."""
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


def _build_deepseek_v41_plan_skeleton(vllm_cfg: Any, model_path: str) -> Any:
    """Construct a zero-VRAM meta-device DeepSeek-V4.1 plan skeleton for resuming from cached vectors."""
    import torch
    from abliterix.core.deepseek_v41 import (
        DeepseekV41Config,
        DeepseekV41ForCausalLM,
        is_deepseek_v41_config_dict,
    )
    from abliterix.core.engine import SteeringEngine

    cfg_file = Path(model_path) / "config.json"
    if not cfg_file.is_file():
        return None
    raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    if not is_deepseek_v41_config_dict(raw_cfg):
        return None
    dsv_cfg = DeepseekV41Config.from_raw_dict(raw_cfg, name_or_path=model_path)
    with torch.device("meta"):
        meta_model = DeepseekV41ForCausalLM(dsv_cfg, engram_hasher=None, dtype=torch.bfloat16)
    shell = SteeringEngine.without_model(vllm_cfg, tokenizer=True)
    shell.model = meta_model
    shell._is_deepseek_v41 = True
    shell._cached_n_layers = dsv_cfg.num_hidden_layers
    shell._cached_components = shell.list_steerable_components()
    return shell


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
    if (out_dir / "config.json").is_file() and not overwrite:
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
    (work_dir / "abliterix_config.json").write_text(json.dumps(vllm_cfg_dict, indent=2), encoding="utf-8")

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
        cached = torch.load(vectors_cache, map_location="cpu", weights_only=True)
        vectors = cached["vectors"]
        benign_states = cached["benign_states"]
        target_states = cached["target_states"]
        plan_skeleton = _build_deepseek_v41_plan_skeleton(vllm_cfg, model_path)

    if plan_skeleton is None:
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
            torch.save(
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
    (work_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[abliterate] Done in {summary['elapsed_s']:.1f}s -> {out_dir}", flush=True)
    return summary
