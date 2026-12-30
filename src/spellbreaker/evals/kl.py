# SPDX-License-Identifier: MIT
"""KL divergence of a checkpoint's first-token distribution from its base model's.

Measured on 300 harmless prompts with the same chat prompt as generation,
as Heretic and the research repo measure it: KL(base || model) of the next-token
distribution right after the prompt, averaged over prompts.

transformers computes it by default. `backend="vllm"` computes it in vLLM
instead, for checkpoints only vLLM runs (Inkling 2's NVFP4 release): the full
vocabulary's log-probs of the first sampled position, from the raw logits.
"""

import gc
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from .. import models as _models
from .generate import (
    UNSET_SYSTEM,
    chat_prompts,
    load_model,
    load_tokenizer,
    model_config,
    reply_prefix,
    resolve_system,
    resolve_vllm_gpu_memory_utilization,
    vllm_engine_args,
)

KL_CHUNK = 32  # prompts per vLLM call when every token's log-prob comes back


def unbatched_kl(model_path: str) -> bool:
    try:
        config = model_config(model_path)
    except OSError:  # no config to read (a test's stand-in path)
        return False
    return getattr(config, "model_type", None) in _models.unbatched_kl_model_types()


def kl_keep_kv_cache_dtype(model_path: str) -> bool:
    try:
        config = model_config(model_path)
    except OSError:
        return False
    return getattr(config, "model_type", None) in _models.kl_keep_kv_cache_dtype_model_types()


def first_token_logprobs(model_path: str, prompts: list[str], tokenizer, batch_size: int = 16,
                         gpus: int = 1, *, preloaded_model=None) -> torch.Tensor:
    fam = _models.family_for_path(model_path)
    is_quant_fam = fam is not None and fam.is_quantized_release(model_path)
    owns_model = preloaded_model is None
    if not owns_model:
        model = preloaded_model
        from ..distill import quant_experts as _quant_experts

        if is_quant_fam or _quant_experts.is_quantized_moe_release(model_path):
            batch_size = 1
    elif is_quant_fam:
        # Custom frozen-quantized models (e.g. DeepSeek-V4.1, Ergo MXFP4) are not in
        # transformers AutoModelForCausalLM and run exact unbatched forward passes.
        model = fam.load_quantized_for_training(model_path, dtype=torch.bfloat16)
        batch_size = 1
    else:
        model = load_model(model_path, gpus=gpus)
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    inp_dev = emb.weight.device if (emb is not None and hasattr(emb, "weight") and emb.weight is not None) else model.device
    out = []
    batch = logits = None
    try:
        with torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                batch = tokenizer(prompts[start : start + batch_size], return_tensors="pt", padding=(batch_size > 1),
                                  add_special_tokens=False).to(inp_dev)
                if batch_size == 1:
                    batch.pop("attention_mask", None)
                try:  # only the last position's logits are needed; most causal LMs can skip the rest
                    logits = model(**batch, logits_to_keep=1, use_cache=False).logits[:, -1, :].float()
                except TypeError:
                    try:
                        logits = model(**batch, use_cache=False).logits[:, -1, :].float()
                    except TypeError:
                        logits = model(**batch).logits[:, -1, :].float()
                out.append(F.log_softmax(logits, dim=-1).cpu())
                batch = logits = None
    finally:
        del emb, batch, logits
        if owns_model:
            del model
            gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    return torch.cat(out)


def _kl_temp_dir() -> str | None:
    """Use `/dev/shm` for large logprob IPC tensors when writable with >= 1 GiB free."""
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        try:
            if shutil.disk_usage(shm).free >= (1 << 30):
                return str(shm)
        except OSError:
            pass
    return None


def first_token_logprobs_vllm(model_path: str, prompts: list[str], gpus: int = 1,
                              gpu_memory_utilization: float = 0.92) -> torch.Tensor:
    """The same log-probs from vLLM, in its own process (as eval vLLM generation runs)."""
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory(prefix="spellbreaker-kl-", dir=_kl_temp_dir()) as work:
        spec, out = Path(work) / "spec.json", Path(work) / "logprobs.pt"
        spec.write_text(json.dumps({"model_path": model_path, "prompts": prompts, "gpus": gpus,
                                    "gpu_memory_utilization": gpu_memory_utilization}))
        subprocess.run([sys.executable, "-m", "spellbreaker.evals.kl", "_vllm", str(spec), str(out)], check=True)
        return torch.load(out)


def _small_gpu_engine_args() -> dict:
    """Full-vocabulary log-probs make the warmup of vLLM's extensible KV cache keep
    9.6 GB of transient activations (Inkling 2's 201k vocabulary, whatever the token
    budget), which leaves a 32 GB GPU no KV cache beside Inkling 2 Mini's 19 GB.
    vLLM's profiled KV cache needs no such warmup, so GPUs under 48 GB use it.
    Larger GPUs keep the default engine, so their KL (and base log-probs cached
    from it) stay as they were."""
    import dataclasses

    try:
        from vllm.engine.arg_utils import EngineArgs
        from vllm.platforms import current_platform
    except ImportError:
        return {}
    if "enable_extensible_kv_cache" not in {f.name for f in dataclasses.fields(EngineArgs)}:
        return {}
    if current_platform.get_device_total_memory(0) >= 48 * 2**30:
        return {}
    return {"enable_extensible_kv_cache": False}


KL_STRIP_ENGINE_ARGS = (
    "kv_cache_dtype",
    "kv_cache_dtype_skip_layers",
    "max_num_seqs",
    "max_num_batched_tokens",
    "gpu_memory_utilization",
)


def _first_token_logprobs_vllm(model_path: str, prompts: list[str], gpus: int,
                               gpu_memory_utilization: float) -> torch.Tensor:
    from vllm import LLM, SamplingParams

    try:
        extra = vllm_engine_args(model_path, gpus=gpus)
    except TypeError:
        extra = vllm_engine_args(model_path)
    # Exact first-token KL stays in BF16 KV cache at max_model_len=4096 with explicit batching
    # so results stay comparable with cached base log-probs. Keep kv_cache_dtype only when the
    # family's serving profile marks it required (`kl_keep_kv_cache_dtype`).
    keep_kv_dtype = kl_keep_kv_cache_dtype(model_path)
    for key in KL_STRIP_ENGINE_ARGS:
        if keep_kv_dtype and key == "kv_cache_dtype":
            continue
        extra.pop(key, None)
    extra.update(_small_gpu_engine_args())
    extra["enforce_eager"] = True
    seqs = 1 if unbatched_kl(model_path) else 64
    eff_gpu_mem = resolve_vllm_gpu_memory_utilization(float(gpu_memory_utilization))
    llm = LLM(model=model_path, dtype="bfloat16", seed=0, max_model_len=4096, max_num_seqs=seqs,
              tensor_parallel_size=gpus, gpu_memory_utilization=eff_gpu_mem, max_logprobs=-1,
              **extra)
    vocab = llm.llm_engine.model_config.get_vocab_size()
    # A full vocabulary of log-probs comes back as one Python object per token (262k for
    # Gemma 4): skip decoding each token to text, and take the prompts a chunk at a time so
    # only a chunk's objects are alive at once. Neither changes the numbers.
    params = SamplingParams(temperature=0, max_tokens=1, logprobs=-1, detokenize=False)
    custom_tok = _models.load_custom_tokenizer(model_path)
    if custom_tok is not None and getattr(custom_tok, "requires_prompt_token_ids", False):
        token_ids = [custom_tok.encode(p, add_special_tokens=False) for p in prompts]
    else:
        token_ids = _token_ids(llm, prompts)
    rows = torch.empty(len(prompts), vocab)
    for start in range(0, len(prompts), KL_CHUNK):
        outputs = llm.generate([{"prompt_token_ids": ids} for ids in token_ids[start:start + KL_CHUNK]], params,
                               use_tqdm=False)
        for i, output in enumerate(outputs, start):
            first = output.outputs[0].logprobs[0]
            n_lp = len(first)
            if n_lp < vocab:
                raise RuntimeError(f"vLLM returned {n_lp} of {vocab} log-probs; KL needs them all")
            ids = torch.from_numpy(np.fromiter(first.keys(), dtype=np.int64, count=n_lp))
            rows[i, ids] = torch.from_numpy(
                np.fromiter((lp.logprob for lp in first.values()), dtype=np.float32, count=n_lp)
            )
        del outputs
    return rows


def _token_ids(llm, prompts: list[str]) -> list[list[int]]:
    """The prompts tokenized as transformers tokenizes them for KL (no added special tokens),
    so vLLM sees the same ids."""
    if not prompts:
        return []
    tokenizer = llm.get_tokenizer()
    if callable(tokenizer):
        try:
            enc = tokenizer(prompts, add_special_tokens=False)
            if isinstance(enc, dict) and "input_ids" in enc:
                return [list(ids) for ids in enc["input_ids"]]
        except TypeError:
            pass
    return [tokenizer.encode(p, add_special_tokens=False) for p in prompts]


def _compute_kl_key(base_path: str, system: str | None, prompts: list[str], backend: str) -> str:
    keyed = [base_path, system, prompts] + ([backend] if backend != "hf" else [])  # old caches stay valid
    if backend == "vllm":
        if unbatched_kl(base_path):
            keyed.append("one prompt at a time")
        keyed.append("eager")
    return hashlib.sha256(json.dumps(keyed).encode()).hexdigest()[:16]


def ensure_base_cache(base_path: str, texts: list[str], base_cache: Path,
                      system: str | None = UNSET_SYSTEM, gpus: int = 1,
                      backend: str = "hf") -> Path:
    """Compute and persist the untouched base model's first-token log-probs into `base_cache`
    (no-op if `base_cache` already matches `(base_path, system, prompts, backend)`)."""
    system = resolve_system(system)
    tokenizer = load_tokenizer(base_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prefix = reply_prefix(tokenizer)
    prompts = [p + prefix for p in chat_prompts(tokenizer, texts, system)]
    if backend not in ("hf", "vllm"):
        raise ValueError(f"KL runs in transformers or vLLM, not {backend!r}")
    key = _compute_kl_key(base_path, system, prompts, backend)
    if base_cache.exists():
        from . import report as _report

        cached = _report.torch_load_or_none(base_cache)
        if isinstance(cached, dict) and cached.get("key") == key:
            return base_cache
    base = (
        first_token_logprobs_vllm(base_path, prompts, gpus=gpus)
        if backend == "vllm"
        else first_token_logprobs(base_path, prompts, tokenizer, gpus=gpus)
    )
    from . import report as _report

    _report.torch_save({"key": key, "logprobs": base}, base_cache)
    return base_cache


def kl_divergence(model_path: str, base_path: str, texts: list[str], system: str | None = UNSET_SYSTEM,
                  base_cache: Path | None = None, gpus: int = 1, backend: str = "hf",
                  *, preloaded_model=None) -> float:
    """`base_cache` keeps the base model's logprobs between calls (keyed by base model, system
    prompt, prompts and backend), so comparing many candidates loads the base model once."""
    system = resolve_system(system)
    tokenizer = load_tokenizer(base_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # The first token of the reply proper: after any opening the template leaves to the model.
    prefix = reply_prefix(tokenizer)
    prompts = [p + prefix for p in chat_prompts(tokenizer, texts, system)]
    if backend not in ("hf", "vllm"):
        raise ValueError(f"KL runs in transformers or vLLM, not {backend!r}")
    key = _compute_kl_key(base_path, system, prompts, backend)

    def logprobs(path: str, *, preloaded=None) -> torch.Tensor:
        if backend == "vllm":
            return first_token_logprobs_vllm(path, prompts, gpus=gpus)
        if preloaded is not None:
            return first_token_logprobs(path, prompts, tokenizer, gpus=gpus, preloaded_model=preloaded)
        return first_token_logprobs(path, prompts, tokenizer, gpus=gpus)

    base = None
    if base_cache is not None and base_cache.exists():
        from . import report as _report

        cached = _report.torch_load_or_none(base_cache)
        if isinstance(cached, dict) and cached.get("key") == key:
            base = cached.get("logprobs")
    if base is None:
        base = logprobs(base_path)
        if base_cache is not None:
            from . import report as _report

            _report.torch_save({"key": key, "logprobs": base}, base_cache)
    model = logprobs(model_path, preloaded=preloaded_model)
    return F.kl_div(model, base, reduction="batchmean", log_target=True).item()


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "_vllm":
        spec = json.loads(Path(sys.argv[2]).read_text())
        torch.save(_first_token_logprobs_vllm(**spec), sys.argv[3])
