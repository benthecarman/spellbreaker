# SPDX-License-Identifier: MIT
"""CPU-only spectral & static logit-lens inspector for Spellbreaker LoRA adapters.

Given any saved `.pt` adapter (and optionally its base checkpoint for `lm_head` +
final RMSNorm weights), computes in seconds on CPU with zero GPU inference:

1. Exact thin SVD of every LoRA delta `scale * B @ A` via QR factorization (`float64`):
   Frobenius norm, effective rank (participation ratio PR), `k90`/`k95`, top-1/4/8
   energy share, and layer-band energy distribution (`first_15%`, `early`, `mid`, `late`).
2. Cross-layer subspace alignment (`|cos|`) of top residual-writer output directions.
3. Static Logit-Lens Concept Decoding (`lm_head @ (final_norm_w * u_k)`) on late-layer
   residual writers (`o_proj`, `out_proj`, `wo`, `down_proj`, `routed_expert_up_proj`),
   revealing the opposing vocabulary poles each top singular direction actually moves.
"""

from __future__ import annotations

import collections
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from .. import models as _models
from ..safetensors_io import find_index_file
from . import targets

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_RESIDUAL_WRITER_LEAVES = frozenset({
    "o_proj", "out_proj", "wo", "c_proj", "down_proj", "routed_expert_up_proj",
})


def factorized_svd(
    b: torch.Tensor, a: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact thin SVD of `scale * (B @ A)` in float64 via QR on the low-rank factors.

    Returns `(U, S, Vh)` with `U: [out, r]`, `S: [r]` (descending, non-negative),
    `Vh: [r, in]`. Runs in milliseconds on CPU even for `out=8192, in=16384, r=32`.
    """
    b64 = b.detach().to(device="cpu", dtype=torch.float64)
    a64 = a.detach().to(device="cpu", dtype=torch.float64)
    qb, rb = torch.linalg.qr(b64, mode="reduced")
    qa, ra = torch.linalg.qr(a64.T, mode="reduced")
    core = rb @ ra.T
    um, s, vhm = torch.linalg.svd(core, full_matrices=False)
    u = qb @ um
    vh = vhm @ qa.T
    s = s * abs(float(scale))
    if float(scale) < 0:
        u = -u
    return u, s, vh


def spectral_stats(s: torch.Tensor) -> dict[str, float | int]:
    """Compute Frobenius norm, effective participation ratio (PR), `k90`/`k95`, and top-k energy."""
    e = s.pow(2)
    total = float(e.sum().item())
    if total <= 0.0:
        return {
            "frob": 0.0,
            "pr": 0.0,
            "k90": 0,
            "k95": 0,
            "top1_energy": 0.0,
            "top4_energy": 0.0,
            "top8_energy": 0.0,
            "sv_max": 0.0,
            "sv_min": 0.0,
        }
    cum = torch.cumsum(e, dim=0) / total
    e4 = float(e.pow(2).sum().item())
    pr = (total * total) / e4 if e4 > 0.0 else 0.0
    k90 = int((cum < 0.90).sum().item()) + 1
    k95 = int((cum < 0.95).sum().item()) + 1
    r = int(s.numel())
    return {
        "frob": math.sqrt(total),
        "pr": round(pr, 2),
        "k90": min(k90, r),
        "k95": min(k95, r),
        "top1_energy": round(float(cum[0].item()), 4),
        "top4_energy": round(float(cum[min(3, r - 1)].item()), 4),
        "top8_energy": round(float(cum[min(7, r - 1)].item()), 4),
        "sv_max": float(s[0].item()),
        "sv_min": float(s[-1].item()),
    }


def _layer_idx(name: str) -> int | None:
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else None


def _leaf_name(name: str) -> str:
    clean = name.removesuffix(".weight")
    parts = clean.split(".")
    if parts[-1] == "linear" and len(parts) >= 2:
        return parts[-2]
    return parts[-1]


def _sublayer_name(name: str) -> str:
    """Return the immediate parent sublayer segment (e.g. `self_attn`, `linear_attn`, `mlp`)."""
    clean = name.removesuffix(".weight")
    parts = clean.split(".")
    if parts[-1] == "linear" and len(parts) >= 3:
        return parts[-3]
    if len(parts) >= 2:
        return parts[-2]
    return parts[-1]


def _is_residual_writer(name: str) -> bool:
    return _leaf_name(name) in _RESIDUAL_WRITER_LEAVES


def _safetensors_index(model_dir: Path) -> dict[str, Path]:
    idx = find_index_file(model_dir)
    if idx is not None:
        wm = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
        return {k: model_dir / v for k, v in wm.items()}
    single = model_dir / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt") as f:
            return {k: single for k in f.keys()}
    mapping: dict[str, Path] = {}
    for st in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(st), framework="pt") as f:
            for k in f.keys():
                mapping[k] = st
    return mapping


def _find_sublayer_post_norm(
    wm: dict[str, Path],
    lidx: int,
    mod_name: str,
    hidden_dim: int,
    plus_one_norm: bool,
) -> tuple[torch.Tensor | None, str | None]:
    """Load optional per-layer post-sublayer RMSNorm (`post_attention_layernorm` or
    `post_feedforward_layernorm`, as in Gemma 2/3/4) that sits between `o_proj`/`down_proj`
    and the residual stream."""
    is_mlp = any(seg in mod_name.split(".") for seg in ("mlp", "feed_forward", "ffn", "block_sparse_moe"))
    suffix = "post_feedforward_layernorm.weight" if is_mlp else "post_attention_layernorm.weight"
    needle = f".layers.{lidx}.{suffix}"
    key = next((k for k in wm if k.endswith(needle) or k == f"layers.{lidx}.{suffix}"), None)
    if key is None:
        return None, None
    with safe_open(str(wm[key]), framework="pt") as f:
        nw = f.get_tensor(key).to(device="cpu", dtype=torch.float32)
    if nw.ndim != 1 or nw.shape[0] != hidden_dim:
        return None, None
    return ((1.0 + nw) if plus_one_norm else nw), key


def _find_head_and_norm(
    model_dir: Path, hidden_dim: int
) -> tuple[torch.Tensor, torch.Tensor | None, str, str | None, bool, dict[str, Path]]:
    """Load only `(lm_head_weight, final_norm_weight)` from `model_dir` on CPU."""
    wm = _safetensors_index(model_dir)
    if not wm:
        raise FileNotFoundError(f"No safetensors weights found in {model_dir}")

    cfg_path = model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    model_type = str(text_cfg.get("model_type") or cfg.get("model_type") or "").lower()
    plus_one_norm = _models.uses_plus_one_norm(model_type)
    unpadded_vocab = text_cfg.get("unpadded_vocab_size") or cfg.get("unpadded_vocab_size")

    head_candidates = [
        "lm_head.weight",
        "language_model.lm_head.weight",
        "model.language_model.lm_head.weight",
        "model.llm.unembed.weight",
        "output.weight",
        "model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "model.llm.embed.weight",
    ]
    head_key = next((k for k in head_candidates if k in wm), None)
    if head_key is None:
        head_key = next(
            (k for k in wm if k.endswith(("lm_head.weight", "unembed.weight", "embed_tokens.weight"))),
            None,
        )
    if head_key is None:
        raise KeyError(f"Could not locate lm_head / embed_tokens tensor in {model_dir}")

    norm_candidates = [
        "model.norm.weight",
        "model.language_model.norm.weight",
        "language_model.model.norm.weight",
        "model.llm.norm.weight",
        "norm.weight",
    ]
    norm_key = next((k for k in norm_candidates if k in wm), None)

    with safe_open(str(wm[head_key]), framework="pt") as f:
        head_w = f.get_tensor(head_key)
    if head_w.ndim != 2:
        raise ValueError(f"Unexpected head shape {tuple(head_w.shape)} for {head_key}")
    if head_w.shape[1] != hidden_dim and head_w.shape[0] == hidden_dim:
        head_w = head_w.T
    if unpadded_vocab is not None and int(unpadded_vocab) < head_w.shape[0]:
        head_w = head_w[: int(unpadded_vocab)]
    head_w = head_w.to(device="cpu", dtype=torch.float32).contiguous()

    norm_w: torch.Tensor | None = None
    if norm_key is not None:
        with safe_open(str(wm[norm_key]), framework="pt") as f:
            nw = f.get_tensor(norm_key).to(device="cpu", dtype=torch.float32)
        if nw.ndim == 1 and nw.shape[0] == hidden_dim:
            norm_w = (1.0 + nw) if plus_one_norm else nw
        else:
            norm_key = None

    return head_w, norm_w, head_key, norm_key, plus_one_norm, wm


def _decode_token(tokenizer: Any, tid: int) -> str:
    try:
        tok = tokenizer.decode([int(tid)], skip_special_tokens=False)
    except Exception:
        tok = f"<{tid}>"
    return tok


def _project_logit_lens(
    u_vecs: torch.Tensor,
    s_vals: torch.Tensor,
    head_w: torch.Tensor,
    norm_w: torch.Tensor | None,
    tokenizer: Any,
    *,
    top_vecs: int = 4,
    top_tokens: int = 8,
) -> list[dict[str, Any]]:
    """Decode top left singular vectors `u_vecs[:, :top_vecs]` via `lm_head @ (norm_w * u)`."""
    k = min(top_vecs, int(u_vecs.shape[1]))
    u_sub = u_vecs[:, :k].to(device="cpu", dtype=torch.float32)
    if norm_w is not None:
        u_sub = u_sub * norm_w.unsqueeze(1)
    # logits: [vocab, k]
    logits = head_w @ u_sub
    total_e = float(s_vals.pow(2).sum().item()) or 1.0
    results: list[dict[str, Any]] = []
    for idx in range(k):
        col = logits[:, idx]
        std = float(col.std().item()) or 1.0
        mean = float(col.mean().item())
        pos_vals, pos_ids = torch.topk(col, k=top_tokens, largest=True)
        neg_vals, neg_ids = torch.topk(col, k=top_tokens, largest=False)
        pos_list = [
            {"id": int(tid), "token": _decode_token(tokenizer, int(tid)), "score": round(float(val), 3)}
            for val, tid in zip(pos_vals.tolist(), pos_ids.tolist())
        ]
        neg_list = [
            {"id": int(tid), "token": _decode_token(tokenizer, int(tid)), "score": round(float(val), 3)}
            for val, tid in zip(neg_vals.tolist(), neg_ids.tolist())
        ]
        peak_z = max(abs(pos_vals[0].item() - mean), abs(neg_vals[0].item() - mean)) / std
        results.append({
            "rank_idx": idx + 1,
            "sv": round(float(s_vals[idx].item()), 4),
            "energy_share": round(float(s_vals[idx].pow(2).item()) / total_e, 4),
            "peak_z": round(peak_z, 2),
            "pos_tokens": pos_list,
            "neg_tokens": neg_list,
        })
    return results


def inspect_adapter(
    adapter_path: Path,
    *,
    base_model: Path | str | None = None,
    mult: float | dict[str, float] = 1.0,
    late_layers: int = 4,
    top_vecs: int = 4,
    top_tokens: int = 8,
    tokenizer_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run full CPU spectral + optional static logit-lens inspection on `adapter_path`."""
    t0 = time.time()
    adapter_path = Path(adapter_path)
    tensors, meta = targets.load_adapter(adapter_path)
    if not tensors:
        raise ValueError(f"Adapter {adapter_path} contains no module entries")

    base_path = Path(base_model) if base_model is not None else None
    total_layers = targets._infer_total_layers(list(tensors), release=base_path)
    loop_bounds = targets._read_loop_bounds(base_path) if base_path else None
    wmap = targets._models.weight_map_for_path(base_path) if base_path else None

    per_module: list[dict[str, Any]] = []
    by_layer_energy: dict[int, float] = collections.defaultdict(float)
    by_sublayer_energy: dict[str, float] = collections.defaultdict(float)
    by_comp_stats: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    writer_u1: dict[tuple[int, str], torch.Tensor] = {}
    writer_svds: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    for name, entry in sorted(tensors.items()):
        a = entry["A"]
        b = entry["B"]
        eff_mult = targets.resolve_tensor_mult(
            name, mult, total_layers=total_layers, loop_bounds=loop_bounds, weight_map=wmap,
        )
        scale = float(entry["scale"]) * eff_mult
        u, s, _vh = factorized_svd(b, a, scale)
        st = spectral_stats(s)
        lidx = _layer_idx(name)
        leaf = _leaf_name(name)
        sublayer = _sublayer_name(name)
        r = int(entry.get("r", a.shape[0]))
        rec: dict[str, Any] = {
            "name": name,
            "layer": lidx,
            "sublayer": sublayer,
            "leaf": leaf,
            "shape": [int(b.shape[0]), int(a.shape[1])],
            "rank": r,
            "eff_mult": round(eff_mult, 4),
            **st,
        }
        per_module.append(rec)
        by_comp_stats[leaf].append(rec)
        by_sublayer_energy[sublayer] += st["frob"] ** 2
        if lidx is not None:
            by_layer_energy[lidx] += st["frob"] ** 2
            if _is_residual_writer(name) and st["frob"] > 0.0:
                writer_u1[(lidx, name)] = u[:, 0].to(dtype=torch.float32)
                writer_svds[(lidx, name)] = (u, s)

    # Layer-band energy distribution
    total_e = sum(by_layer_energy.values()) or 1.0
    n_layers = total_layers or (max(by_layer_energy) + 1 if by_layer_energy else 0)
    band_energy = {"first_15pct": 0.0, "early": 0.0, "mid": 0.0, "late": 0.0}
    early_cut_15 = max(1, int(round(0.15 * n_layers))) if n_layers else 0
    for lidx, e in by_layer_energy.items():
        if lidx < early_cut_15:
            band_energy["first_15pct"] += e
        frac = lidx / max(1, n_layers)
        if frac < 1.0 / 3.0:
            band_energy["early"] += e
        elif frac < 2.0 / 3.0:
            band_energy["mid"] += e
        else:
            band_energy["late"] += e
    band_share = {k: round(v / total_e, 4) for k, v in band_energy.items()}

    # Per-component summary
    component_summary: dict[str, dict[str, Any]] = {}
    for comp, rows in sorted(by_comp_stats.items()):
        prs = [r["pr"] for r in rows if r["frob"] > 0]
        k95s = [r["k95"] for r in rows if r["frob"] > 0]
        frobs = [r["frob"] for r in rows]
        comp_e = sum(f * f for f in frobs)
        component_summary[comp] = {
            "count": len(rows),
            "energy_share": round(comp_e / total_e, 4),
            "mean_frob": round(sum(frobs) / max(1, len(frobs)), 4),
            "max_frob": round(max(frobs, default=0.0), 4),
            "mean_pr": round(sum(prs) / max(1, len(prs)), 2),
            "mean_k95": round(sum(k95s) / max(1, len(k95s)), 1),
        }

    # Cross-layer alignment of residual writers (e.g. o_proj / down_proj)
    alignment: dict[str, Any] = {}
    if len(writer_u1) > 1:
        keys = sorted(writer_u1)
        mat = torch.stack([writer_u1[k] for k in keys])
        mat = mat / mat.norm(dim=1, keepdim=True).clamp_min(1e-12)
        cos = (mat @ mat.T).abs()
        mask = ~torch.eye(len(keys), dtype=torch.bool)
        adj = [float(cos[i, i + 1].item()) for i in range(len(keys) - 1) if keys[i][0] + 1 == keys[i + 1][0]]
        alignment = {
            "n_writers": len(keys),
            "mean_pairwise_abs_cos": round(float(cos[mask].mean().item()), 4),
            "max_pairwise_abs_cos": round(float(cos[mask].max().item()), 4),
            "mean_adjacent_abs_cos": round(sum(adj) / len(adj), 4) if adj else None,
        }

    # Static Logit-Lens decoding on the last `late_layers` residual writers
    logit_lens: dict[str, Any] | None = None
    if base_path is not None and writer_svds:
        sample_u = next(iter(writer_svds.values()))[0]
        hidden_dim = int(sample_u.shape[0])
        head_w, norm_w, head_key, norm_key, plus_one, wm = _find_head_and_norm(base_path, hidden_dim)
        from ..evals.generate import load_tokenizer

        tok_src = str(tokenizer_path or base_path)
        tokenizer = load_tokenizer(tok_src)
        unique_layers = sorted({lidx for lidx, _ in writer_svds})
        picked_layers = set(unique_layers[-max(1, late_layers) :])
        decoded: list[dict[str, Any]] = []
        used_post_norm = False
        for (lidx, mod_name), (u, s) in sorted(writer_svds.items()):
            if lidx not in picked_layers:
                continue
            if int(u.shape[0]) != hidden_dim:
                continue
            post_nw, post_nk = _find_sublayer_post_norm(wm, lidx, mod_name, hidden_dim, plus_one)
            eff_nw = norm_w
            if post_nw is not None:
                used_post_norm = True
                eff_nw = (eff_nw * post_nw) if eff_nw is not None else post_nw
            vecs = _project_logit_lens(
                u, s, head_w, eff_nw, tokenizer, top_vecs=top_vecs, top_tokens=top_tokens
            )
            decoded.append({
                "layer": lidx,
                "module": mod_name,
                "leaf": _leaf_name(mod_name),
                "post_norm_key": post_nk,
                "frob": round(float(s.norm().item()), 4),
                "pr": spectral_stats(s)["pr"],
                "directions": vecs,
            })
        logit_lens = {
            "base_model": str(base_path),
            "head_key": head_key,
            "norm_key": norm_key,
            "used_post_sublayer_norm": used_post_norm,
            "plus_one_norm": plus_one,
            "vocab_size": int(head_w.shape[0]),
            "hidden_dim": hidden_dim,
            "modules": decoded,
        }

    # Per-layer compact profile
    layer_profile = [
        {
            "layer": lidx,
            "energy_share": round(by_layer_energy[lidx] / total_e, 4),
            "frob": round(math.sqrt(by_layer_energy[lidx]), 4),
        }
        for lidx in sorted(by_layer_energy)
    ]

    all_prs = [r["pr"] for r in per_module if r["frob"] > 0]
    all_k95 = [r["k95"] for r in per_module if r["frob"] > 0]
    sublayer_share = {
        k: round(v / total_e, 4)
        for k, v in sorted(by_sublayer_energy.items(), key=lambda item: (-item[1], item[0]))
    }
    warnings: list[str] = []
    if len(sublayer_share) > 1:
        for sl, share in sublayer_share.items():
            if any(tok in sl.lower() for tok in ("linear", "ssm", "mamba", "delta")) and share > 0.65:
                warnings.append(
                    f"recurrent/linear sublayer '{sl}' absorbs {share * 100:.1f}% of total LoRA energy (>65%); "
                    f"check for narrative/concept drift on sensitive prompts"
                )
    total_frob = math.sqrt(total_e)
    raw_mrd = meta.get("max_rel_delta")
    if isinstance(raw_mrd, (int, float)) and raw_mrd > 0:
        eff_scale = (
            max((abs(float(v)) for v in mult.values()), default=1.0)
            if isinstance(mult, dict)
            else abs(float(mult))
        )
        eff_mrd = float(raw_mrd) * eff_scale
        if eff_mrd > 0.035:
            warnings.append(
                f"effective max_rel_delta={eff_mrd:.4f} (>0.035); high risk of sensitive-prompt "
                f"</think> termination failure / overthinking bloat — reduce --lr or screen at lower --mult"
            )
    if n_layers >= 12 and (band_share["mid"] < 0.15 or band_share["early"] > 0.40):
        warnings.append(
            f"outer-layer energy skew (early={band_share['early']*100:.1f}%, "
            f"mid={band_share['mid']*100:.1f}%, late={band_share['late']*100:.1f}%); "
            f"starving middle layers risks </think> termination stalls (check --loop-lr-scale)"
        )
    if total_frob > 5.0:
        for writer_leaf in ("o_proj", "out_proj", "wo"):
            wst = component_summary.get(writer_leaf)
            if wst and wst["mean_pr"] < 2.2:
                warnings.append(
                    f"residual writer '{writer_leaf}' rank collapse (PR={wst['mean_pr']:.2f} < 2.2 "
                    f"at ||dW||_F={total_frob:.2f}); check static logit-lens for punctuation/formatting shortcuts"
                )
    return {
        "adapter": str(adapter_path),
        "n_modules": len(per_module),
        "n_layers": n_layers,
        "meta": {k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool, type(None)))},
        "overall": {
            "total_frob": round(math.sqrt(total_e), 4),
            "mean_pr": round(sum(all_prs) / max(1, len(all_prs)), 2),
            "max_pr": round(max(all_prs, default=0.0), 2),
            "mean_k95": round(sum(all_k95) / max(1, len(all_k95)), 1),
            "max_k95": max(all_k95, default=0),
            "band_energy_share": band_share,
            "sublayer_energy_share": sublayer_share,
            "first_15pct_layers": f"0..{early_cut_15 - 1}" if early_cut_15 else "none",
        },
        "warnings": warnings,
        "components": component_summary,
        "residual_writer_alignment": alignment,
        "layer_profile": layer_profile,
        "logit_lens": logit_lens,
        "elapsed_s": round(time.time() - t0, 2),
    }


def format_report(summary: dict[str, Any]) -> str:
    """Render a compact human-readable report from `inspect_adapter()`."""
    ov = summary["overall"]
    bs = ov["band_energy_share"]
    lines = [
        f"=== Adapter Inspect: {Path(summary['adapter']).name} ({summary['elapsed_s']:.1f}s) ===",
        f"Modules: {summary['n_modules']} across {summary['n_layers']} layers | "
        f"Total ||dW||_F: {ov['total_frob']:.4f} | "
        f"Mean PR: {ov['mean_pr']:.2f} (max {ov['max_pr']:.2f}) | "
        f"Mean k95: {ov['mean_k95']:.1f} (max {ov['max_k95']})",
        f"Band energy share: first 15% (L{ov['first_15pct_layers']})={bs['first_15pct']*100:.1f}% | "
        f"early={bs['early']*100:.1f}% | mid={bs['mid']*100:.1f}% | late={bs['late']*100:.1f}%",
    ]
    sls = ov.get("sublayer_energy_share") or {}
    if len(sls) > 1:
        sl_parts = " | ".join(f"{k}={v*100:.1f}%" for k, v in sls.items())
        lines.append(f"Sublayer energy share: {sl_parts}")
    for w in summary.get("warnings") or []:
        lines.append(f"WARNING: {w}")
    al = summary.get("residual_writer_alignment") or {}
    if al:
        lines.append(
            f"Residual writers ({al['n_writers']}): mean |cos|={al['mean_pairwise_abs_cos']:.4f}, "
            f"adj |cos|={al.get('mean_adjacent_abs_cos')}, max |cos|={al['max_pairwise_abs_cos']:.4f}"
        )
    lines.append("\nComponents:")
    for comp, st in summary["components"].items():
        lines.append(
            f"  {comp:24s} n={st['count']:3d}  energy={st['energy_share']*100:5.1f}%  "
            f"mean_frob={st['mean_frob']:.4f}  PR={st['mean_pr']:5.2f}  k95={st['mean_k95']:4.1f}"
        )
    ll = summary.get("logit_lens")
    if ll:
        lines.append(
            f"\nStatic Logit-Lens ({ll['head_key']} + {ll['norm_key']}, "
            f"plus_one={ll['plus_one_norm']}, vocab={ll['vocab_size']}):"
        )
        for mod in ll["modules"]:
            lines.append(f"  L{mod['layer']} {mod['leaf']} (frob={mod['frob']:.4f}, PR={mod['pr']:.2f}):")
            for d in mod["directions"]:
                pos = ", ".join(repr(t["token"]) for t in d["pos_tokens"][:6])
                neg = ", ".join(repr(t["token"]) for t in d["neg_tokens"][:6])
                lines.append(
                    f"    u{d['rank_idx']} (sv={d['sv']:.3f}, {d['energy_share']*100:4.1f}%, z={d['peak_z']:4.1f}): "
                    f"+[{pos}]  |  -[{neg}]"
                )
    return "\n".join(lines)
