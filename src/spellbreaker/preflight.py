# SPDX-License-Identifier: MIT
"""Zero-GPU preflight audit for onboarding or validating a model checkpoint.

Checks:
  1. Model family registration, config model_type / text_config.model_type
  2. Attention tensor dtypes (BF16 vs native blockwise F8_E4M3 + scale_fmt) and leaves
  3. generation_config.json sampling defaults (warns on do_sample=False)
  4. Tokenizer strip_tokens survival for '\\n', '\\n\\n', '<code>', '<table>'
  5. Optional installed vLLM model-loader grep for unguarded .weight_scale/.scale/permute_on_load
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from . import models
from .safetensors_io import read_safetensors_header

_VLLM_KERNEL_RE = re.compile(
    r"\.(?:weight_scale(?:_inv)?|scale)\b|permute_on_load|ignored_layers|UnquantizedLinearMethod|fused_wqa_wkv"
)

_PROBE_TRY = """
import sys
import torch
from vllm import LLM, SamplingParams
from spellbreaker.evals.generate import vllm_engine_args
model, length, gpus = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
if gpus <= 0:
    gpus = max(1, torch.cuda.device_count())
extra = vllm_engine_args(model, gpus=gpus)
extra.setdefault("max_num_seqs", 128)
extra.setdefault("gpu_memory_utilization", 0.92)
if gpus > 1:
    extra["tensor_parallel_size"] = gpus
llm = LLM(model=model, dtype="bfloat16", seed=0, max_model_len=length, **extra)
llm.generate(["Say hello."], SamplingParams(temperature=0, max_tokens=16))
"""

_KV_CEILING_PATTERNS = (
    re.compile(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", re.IGNORECASE),
    re.compile(r"maximum number of tokens that can be stored in KV cache\s*\(([0-9,]+)\)", re.IGNORECASE),
    re.compile(r"max_model_len\s*\(\d+\)\s*is larger than the maximum number of tokens.*?\(([0-9,]+)\)", re.IGNORECASE),
)


def audit_checkpoint(model_dir: Path | str) -> dict:
    """Run zero-GPU onboarding/serving sanity checks on a local checkpoint directory."""
    from .distill import targets
    from .evals import generate

    model_dir = Path(model_dir)
    report: dict = {"model_dir": str(model_dir), "warnings": []}

    cfg = models.read_checkpoint_config(model_dir) or {}
    mtype = cfg.get("model_type")
    text_mtype = (cfg.get("text_config") or {}).get("model_type") if isinstance(cfg.get("text_config"), dict) else None
    report["model_type"] = mtype
    report["text_model_type"] = text_mtype
    fam = models.family_for_path(model_dir)
    report["family"] = fam.name if fam is not None else None
    if fam is None:
        report["warnings"].append(f"Unregistered model_type={mtype!r} (text={text_mtype!r}) in models.py")

    fp8_attn = targets.detect_fp8_attention_spec(model_dir)
    report["fp8_attention_spec"] = fp8_attn
    if fp8_attn is not None:
        report["warnings"].append(
            f"Attention weights are native blockwise FP8 ({fp8_attn}) — use --fp8-qat (default 'auto') "
            f"to keep schema-identical native FP8 for fused vendor kernels."
        )

    # Scan attention tensor dtypes & leaves from shard headers in parallel.
    wmap = targets._shard_index(model_dir)
    wspec = models.weight_map_for_path(model_dir)
    leaf_names = targets.ATTN_LEAF_NAMES | frozenset(wspec.attn_leaf_names)
    attn_keys: list[tuple[str, str, str]] = []
    for k, sh in wmap.items():
        if not k.endswith(".weight"):
            continue
        mod = k[:-7]
        if not targets.ATTN_BLOCK_RE.search(mod):
            continue
        parts = mod.split(".")
        if any(p in targets.EXCLUDED_SEGMENTS for p in parts):
            continue
        leaf = parts[-1]
        parent = parts[-2] if len(parts) >= 2 else ""
        if leaf not in leaf_names and parent not in leaf_names:
            continue
        attn_keys.append((k, sh, leaf))

    unique_shards = sorted({sh for _, sh, _ in attn_keys})
    hdr_cache: dict[str, dict] = {}
    if len(unique_shards) > 1:
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 2, len(unique_shards))) as pool:
            for sh, (_, hdr) in zip(unique_shards, pool.map(lambda s: read_safetensors_header(model_dir / s), unique_shards)):
                hdr_cache[sh] = hdr
    elif unique_shards:
        sh = unique_shards[0]
        _, hdr_cache[sh] = read_safetensors_header(model_dir / sh)

    attn_dtypes: collections.Counter[str] = collections.Counter()
    attn_leaves: collections.Counter[str] = collections.Counter()
    for k, sh, leaf in attn_keys:
        dt = hdr_cache[sh].get(k, {}).get("dtype", "UNKNOWN")
        attn_dtypes[dt] += 1
        attn_leaves[leaf] += 1
    report["attention_dtypes"] = dict(attn_dtypes)
    report["attention_leaves"] = dict(attn_leaves)
    if len(attn_dtypes) > 1:
        report["warnings"].append(f"Mixed attention weight dtypes in checkpoint: {dict(attn_dtypes)}")

    # generation_config.json check
    gcfg_p = model_dir / "generation_config.json"
    if gcfg_p.is_file():
        gcfg = json.loads(gcfg_p.read_text(encoding="utf-8"))
        report["generation_config"] = {
            k: gcfg.get(k) for k in ("do_sample", "temperature", "top_p", "top_k") if k in gcfg
        }
        if gcfg.get("do_sample") is False:
            report["warnings"].append("generation_config.json sets do_sample=False (verify model card sampling!)")
    else:
        report["generation_config"] = None

    # Tokenizer prose survival, effort detection & serving defaults
    from . import config as _cfg
    from .distill import run_state as _run_state
    from .evals import thinking as _thinking

    cfg_p = _cfg.configured_path()
    report["config_path"] = str(cfg_p) if cfg_p is not None else None
    report["should_decouple"] = _run_state.should_decouple(str(model_dir))
    report["default_abliterate_backend"] = _run_state.default_abliterate_backend(str(model_dir))
    try:
        report["vllm_engine_args"] = generate.vllm_engine_args(str(model_dir), gpus=1)
    except Exception as exc:
        report["vllm_engine_args_error"] = f"{type(exc).__name__}: {exc}"

    try:
        tok = generate.load_tokenizer(str(model_dir))
        tmpl = _thinking.chat_template_of(str(model_dir))
        efforts = _thinking.detect_efforts(tmpl, tokenizer_path=str(model_dir))
        report["efforts"] = list(efforts)
        report["default_effort"] = _thinking.default_effort(efforts, tokenizer_path=str(model_dir), template=tmpl)
        stripped = models.strip_tokens_for_tokenizer(tok)
        bad_stripped = [s for s in ("\n", "\n\n", "<code>", "<table>") if s in stripped]
        report["tokenizer_bad_stripped"] = bad_stripped
        if bad_stripped:
            report["warnings"].append(f"strip_tokens_for_tokenizer would strip prose tokens: {bad_stripped}")
    except Exception as exc:
        report["tokenizer_error"] = f"{type(exc).__name__}: {exc}"

    # Installed vLLM model-loader kernel grep (when vllm is present in this env)
    vllm_hits: list[str] = []
    spec = importlib.util.find_spec("vllm")
    if spec is not None and spec.submodule_search_locations:
        vllm_root = Path(spec.submodule_search_locations[0])
        needle = re.sub(r"[^a-z0-9]+", "", str(mtype or "").lower())
        if needle:
            for sdir in (vllm_root / "models", vllm_root / "model_executor" / "models"):
                if not sdir.is_dir():
                    continue
                for py in sorted(sdir.rglob("*.py")):
                    norm_p = re.sub(r"[^a-z0-9]+", "", str(py.relative_to(sdir)).lower())
                    if needle[:8] not in norm_p:
                        continue
                    try:
                        for lineno, line in enumerate(py.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                            if _VLLM_KERNEL_RE.search(line):
                                vllm_hits.append(f"{py.relative_to(vllm_root)}:{lineno}: {line.strip()[:120]}")
                    except OSError:
                        pass
    report["vllm_kernel_hits"] = vllm_hits[:40]
    return report


def cmd_preflight(args: argparse.Namespace) -> None:
    rep = audit_checkpoint(Path(args.checkpoint))
    print(json.dumps(rep, indent=2))
    if getattr(args, "fail_on_warnings", False) and rep["warnings"]:
        raise SystemExit(1)


def _native_max_position(model: str) -> int | None:
    """Read native `max_position_embeddings` / `max_seq_len` when no `rope_scaling` overrides it."""
    cfg = models.read_checkpoint_config(model)
    if not isinstance(cfg, dict):
        return None
    sub = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    if sub.get("rope_scaling") or cfg.get("rope_scaling"):
        return None
    for key in ("max_position_embeddings", "max_seq_len", "n_positions"):
        val = sub.get(key) or cfg.get(key)
        if isinstance(val, int) and val > 0:
            return val
    return None


def _parse_kv_ceiling(output: str) -> int | None:
    """Extract vLLM's reported KV-cache token ceiling (a strict upper bound before CUDA graphs)."""
    ceilings: list[int] = []
    for pat in _KV_CEILING_PATTERNS:
        for m in pat.finditer(output):
            val = int(m.group(1).replace(",", ""))
            if val > 0:
                ceilings.append(val)
    return min(ceilings) if ceilings else None


def probe_context(model: str, lengths: list[int] | None = None, *, gpus: int = 0) -> int:
    """Find the largest verified context length a model's vLLM engine starts and generates with.

    Tries candidate lengths largest-first in isolated child processes (vLLM holds GPU VRAM until
    process exit), clamping default candidates to native `max_position_embeddings` (when no
    `rope_scaling` is present) and skipping any candidate above vLLM's reported KV-cache ceiling.
    """
    if lengths:
        candidates = [int(n) for n in lengths]
    else:
        candidates = [1 << k for k in range(20, 14, -1)]
        native_max = _native_max_position(model)
        if native_max is not None:
            filtered = [n for n in candidates if n <= native_max]
            if native_max not in filtered:
                filtered.insert(0, native_max)
            candidates = sorted(set(filtered), reverse=True)

    kv_ceiling: int | None = None
    for length in candidates:
        if kv_ceiling is not None and length > kv_ceiling:
            print(f"{length}: skipped (> reported KV cache ceiling {kv_ceiling})", flush=True)
            continue
        run = subprocess.run(
            [sys.executable, "-c", _PROBE_TRY, model, str(length), str(gpus)],
            capture_output=True, text=True,
        )
        combined = run.stdout + "\n" + run.stderr
        kv = [line for line in combined.splitlines() if "GPU KV cache size" in line]
        print(
            f"{length}: {'starts' if run.returncode == 0 else 'does not start'}"
            + (f" ({kv[-1].split('] ')[-1]})" if kv else ""),
            flush=True,
        )
        if run.returncode == 0:
            print(length)
            return length
        reported = _parse_kv_ceiling(combined)
        if reported is not None:
            kv_ceiling = reported if kv_ceiling is None else min(kv_ceiling, reported)
    raise SystemExit("no length started")


def cmd_probe_context(args: argparse.Namespace) -> None:
    probe_context(args.model, args.lengths or None, gpus=args.gpus)
