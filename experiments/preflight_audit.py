#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU preflight audit for onboarding a new upstream model checkpoint.

Checks:
  1. Model family registration, config.json model_type / text_config.model_type, quantization_config
  2. Attention tensor dtypes (BF16 vs blockwise F8_E4M3 + scale_fmt) and fused siblings
  3. generation_config.json sampling defaults (warns on do_sample=False)
  4. Tokenizer strip_tokens survival for '\\n' and '<code>'
  5. Optional installed vLLM model-loader grep for unguarded .weight_scale/.scale/permute_on_load

Usage:
  CUDA_VISIBLE_DEVICES="" uv run python experiments/preflight_audit.py /path/to/checkpoint
"""

from __future__ import annotations

import collections
import importlib.util
import json
import re
import sys
from pathlib import Path

from spellbreaker import models
from spellbreaker.distill import targets
from spellbreaker.safetensors_io import read_safetensors_header

_VLLM_KERNEL_RE = re.compile(
    r"\.(?:weight_scale(?:_inv)?|scale)\b|permute_on_load|ignored_layers|UnquantizedLinearMethod|fused_wqa_wkv"
)


def audit_checkpoint(model_dir: Path) -> dict:
    report: dict = {"model_dir": str(model_dir), "warnings": []}
    cfg_p = model_dir / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
    mtype = cfg.get("model_type")
    text_mtype = (cfg.get("text_config") or {}).get("model_type") if isinstance(cfg.get("text_config"), dict) else None
    report["model_type"] = mtype
    report["text_model_type"] = text_mtype
    fam = models.family_for_model(model_dir)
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

    # Scan attention tensor dtypes & fused siblings from shard headers
    wmap = targets._shard_index(model_dir)
    wspec = models.weight_map_for_path(model_dir)
    leaf_names = targets.ATTN_LEAF_NAMES | frozenset(wspec.attn_leaf_names)
    attn_dtypes: collections.Counter[str] = collections.Counter()
    attn_leaves: collections.Counter[str] = collections.Counter()
    hdr_cache: dict[str, dict] = {}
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
        if sh not in hdr_cache:
            _, hdr_cache[sh] = read_safetensors_header(model_dir / sh)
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

    # Tokenizer prose survival check
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(model_dir), **models.tokenizer_kwargs(str(model_dir)))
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
            search_dirs = [vllm_root / "models", vllm_root / "model_executor" / "models"]
            for sdir in search_dirs:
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


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: preflight_audit.py /path/to/checkpoint", file=sys.stderr)
        return 2
    rep = audit_checkpoint(Path(args[0]))
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
