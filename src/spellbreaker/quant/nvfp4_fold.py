# SPDX-License-Identifier: MIT
"""Scale-preserving QAT NVFP4 attention LoRA-folding ("code-flip").

Based on the method proposed and validated with @Marutselu on
`spellbreak/Muse-Glimmer-1.5-30B-uncensored-NVFP4` (Discussion #1).

When to use vs. when NOT to use (enforced by `check_nvfp4_fold_compatibility`):
- **USE** on **upstream QAT `W4A16_NVFP4` attention** checkpoints (e.g.
  `meta-models/Muse-Glimmer-1.5-30B-NVFP4`): activations stay BF16, QAT base KL is tiny
  (`~0.012`), naive RTN onto `W_qat + dW` loses `~97%` of the edit, and code-flip recovers
  `~99%` while saving `~4 GiB` with neutral KL/capability parity.
- **DO NOT USE** on **ModelOpt PTQ `W4A4` dense** checkpoints (e.g. `gemma-4-12B-it` with
  `NVFP4_DEFAULT_CFG`): edited layers have 4-bit quantized activations (`.input_scale`),
  and flipping weights away from their rounding cell under `W4A4` PTQ doubles KL and induces
  thinking runaways. Keep `--protect-edited` BF16 attention.
- **DO NOT USE** on **MoE experts-only NVFP4** checkpoints (e.g. `Qwen4-35B-A3B-NVFP4` /
  `NVFP4_EXPERTS_ONLY_CFG`): attention is already BF16; use standard `spellbreaker ship`.

Algorithm (3 steps, keeping `weight_scale`, `weight_scale_2`, and non-attention bytes fixed):
1. Clamp the upstream BF16 weight inside the Voronoi cell of the QAT code `u0` (5% inward).
2. Add `dW = scale * (B @ A)` and re-round onto the fixed E2M1 grid.
3. Flip near-boundary codes by `±1` lattice step via greedy coordinate descent to minimize
   `||(W(u) - W_qat - dW) Q||_F^2 + lam_eff * ||W(u) - W_target||_F^2` over an orthonormal
   basis `Q` of `row(A)`, stopping once `||R||_F / ||dW Q||_F < target_rel_err`.
"""

from __future__ import annotations

import fnmatch
import json
import math
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open

from .. import models as _models, safetensors_io as _stio

NVFP4_BLOCK = 16
COALESCE_SHARD_CAP_BYTES = 5 * 1024**3  # Coalesce touched shards into 1 file only when <= 5 GiB

# 15 distinct sorted FP4 E2M1 grid values (-0.0 and +0.0 both map to index 7 = 0.0).
E2M1_GRID = torch.tensor(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=torch.float32,
)
# Unsigned 4-bit E2M1 nibble (0x0..0x7 = +0..+6, 0x8..0xF = -0..-6) <-> sorted index (0..14).
NIBBLE_TO_IDX = torch.tensor([7, 8, 9, 10, 11, 12, 13, 14, 7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.long)
IDX_TO_NIBBLE = torch.tensor([15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.uint8)
E2M1_MIDS = (E2M1_GRID[:-1] + E2M1_GRID[1:]) * 0.5
E2M1_LOW = torch.cat([torch.tensor([-1e9], dtype=torch.float32), E2M1_MIDS])
E2M1_HIGH = torch.cat([E2M1_MIDS, torch.tensor([1e9], dtype=torch.float32)])


def unpack_nvfp4_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """Unpack `[M, K // 2]` uint8 NVFP4 weights (low = even col, high = odd) -> `[M, K]`."""
    if packed.dtype != torch.uint8 or packed.ndim != 2:
        raise ValueError(f"Expected 2D uint8 packed NVFP4 tensor, got {packed.dtype} {tuple(packed.shape)}")
    return torch.stack([packed & 0x0F, (packed >> 4) & 0x0F], dim=-1).reshape(packed.shape[0], packed.shape[1] * 2)


def pack_nvfp4_nibbles(nibbles: torch.Tensor) -> torch.Tensor:
    """Pack `[M, K]` uint8 nibbles (0..15) -> `[M, K // 2]` uint8 (low = even, high = odd)."""
    if nibbles.ndim != 2 or nibbles.shape[1] % 2 != 0:
        raise ValueError(f"Expected 2D even-width nibble tensor, got {tuple(nibbles.shape)}")
    n = nibbles.to(torch.uint8).reshape(nibbles.shape[0], nibbles.shape[1] // 2, 2)
    return (n[..., 0] & 0x0F) | ((n[..., 1] & 0x0F) << 4)


def dequant_nvfp4(packed: torch.Tensor, weight_scale: torch.Tensor, weight_scale_2: torch.Tensor) -> torch.Tensor:
    """Dequantize ModelOpt NVFP4 `[M, K // 2]` uint8 weights -> `[M, K]` float32."""
    dev = packed.device
    idx = NIBBLE_TO_IDX.to(dev)[unpack_nvfp4_nibbles(packed).long()]
    sigma = (weight_scale.to(dev, torch.float32) * weight_scale_2.to(dev, torch.float32)).repeat_interleave(
        NVFP4_BLOCK, dim=1,
    )
    return E2M1_GRID.to(dev)[idx] * sigma


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cpu")
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def fold_lora_into_qat_nvfp4(
    w_bf16: torch.Tensor,
    packed_qat: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    lora_A: torch.Tensor,
    lora_B: torch.Tensor,
    lora_scale: float,
    *,
    voronoi_margin: float = 0.05,
    reg_weight: float = 0.02,
    target_rel_err: float = 0.02,
    check_every: int = 25,
    max_iters: int = 600,
    row_chunk: int = 256,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """Fold `lora_scale * (lora_B @ lora_A)` into QAT NVFP4 codes with fixed scales.

    Returns `(new_packed_uint8_cpu, metrics)`.
    """
    if not (0.0 < voronoi_margin < 0.5):
        raise ValueError(f"voronoi_margin must be in (0, 0.5), got {voronoi_margin}")
    if w_bf16.ndim != 2:
        raise ValueError(f"Expected 2D w_bf16 tensor, got shape {tuple(w_bf16.shape)}")
    M, K = w_bf16.shape
    if K % NVFP4_BLOCK != 0:
        raise ValueError(f"Input width K={K} must be divisible by NVFP4_BLOCK={NVFP4_BLOCK}")
    if packed_qat.shape != (M, K // 2):
        raise ValueError(f"Shape mismatch: w_bf16={tuple(w_bf16.shape)} vs packed_qat={tuple(packed_qat.shape)}")
    if weight_scale.shape != (M, K // NVFP4_BLOCK):
        raise ValueError(f"Scale shape mismatch: {tuple(weight_scale.shape)} vs expected {(M, K // NVFP4_BLOCK)}")

    t0 = time.perf_counter()
    dev = _resolve_device(device)
    grid = E2M1_GRID.to(dev)
    mids = E2M1_MIDS.to(dev)
    low, high = E2M1_LOW.to(dev), E2M1_HIGH.to(dev)
    i2n = IDX_TO_NIBBLE.to(dev)

    w0_bf16 = w_bf16.to(dev, torch.float32)
    nibbles0 = unpack_nvfp4_nibbles(packed_qat.to(dev))
    u0 = NIBBLE_TO_IDX.to(dev)[nibbles0.long()]
    sigma = (weight_scale.to(dev, torch.float32) * weight_scale_2.to(dev, torch.float32)).repeat_interleave(
        NVFP4_BLOCK, dim=1,
    )
    nonzero_sigma = sigma > 0
    safe_sigma = sigma.clamp(min=1e-30)
    w_qat = grid[u0] * sigma

    A = lora_A.to(dev, torch.float32)
    B = lora_B.to(dev, torch.float32)
    dw = float(lora_scale) * (B @ A)
    dw_norm = float(dw.norm().item())
    bf16_norm = max(float(w0_bf16.norm().item()), 1e-30)
    bf16_err_base = float((w_qat - w0_bf16).norm().item() / bf16_norm)

    if dw_norm == 0.0:
        return packed_qat.cpu().clone(), {
            "M": M, "K": K, "rank": 0,
            "naive_sub_err": 0.0, "step2_sub_err": 0.0, "final_sub_err": 0.0,
            "final_flip_frac": 0.0, "bf16_err_base": bf16_err_base, "bf16_err_final": bf16_err_base,
            "rel_delta_bf16": 0.0, "elapsed_s": time.perf_counter() - t0,
        }

    # Step 1: Pull BF16 weight inside the Voronoi rounding cell of QAT code u0.
    z_bf16 = w0_bf16 / safe_sigma
    lo_raw, hi_raw = low[u0], high[u0]
    cell_w = hi_raw.clamp(max=7.0) - lo_raw.clamp(min=-7.0)
    z_clamped = z_bf16.clamp(min=lo_raw + voronoi_margin * cell_w, max=hi_raw - voronoi_margin * cell_w)

    # Step 2: Add LoRA delta and re-round onto the fixed E2M1 grid.
    w_star = z_clamped * sigma + dw
    u_step2 = torch.where(nonzero_sigma, torch.bucketize(w_star / safe_sigma, mids), u0)
    u_min_all = torch.where(nonzero_sigma, torch.zeros_like(u0), u0)
    u_max_all = torch.where(nonzero_sigma, torch.full_like(u0, 14), u0)

    # Orthonormal basis Q for row(A) via fp64 SVD (safe on rank-deficient A).
    _, s_vals, Vh = torch.linalg.svd(A.double(), full_matrices=False)
    rank_tol = float(s_vals[0].item()) * 1e-6 if s_vals.numel() > 0 else 0.0
    eff_rank = max(1, int((s_vals > rank_tol).sum().item()))
    Q = Vh[:eff_rank].T.to(dev, torch.float32).contiguous()  # [K, r_eff]
    QT = Q.T.contiguous()
    q_norm2 = (Q * Q).sum(dim=1)  # [K]
    target_sub = dw @ Q  # [M, r_eff]
    t_norm = max(float(target_sub.norm().item()), 1e-30)
    lam_eff = float(reg_weight) * float(q_norm2.mean().item())

    u_naive = torch.where(nonzero_sigma, torch.bucketize(grid[u0] + dw / safe_sigma, mids), u0)
    naive_sub_err = float(((grid[u_naive] * sigma - w_qat) @ Q - target_sub).norm().item() / t_norm)
    step2_sub_err = float(((grid[u_step2] * sigma - w_qat) @ Q - target_sub).norm().item() / t_norm)
    del u_naive

    # Step 3: Regularized ±1 greedy coordinate descent per row on row(A).
    u_out = u_step2.clone()
    chunk = M if (dev.type == "cuda" or row_chunk <= 0) else row_chunk
    check_step = max(1, int(check_every))

    def _step_cost(
        u_cur: torch.Tensor,
        wc: torch.Tensor,
        s: torch.Tensor,
        wrt: torch.Tensor,
        qn: torch.Tensor,
        umin_t: torch.Tensor,
        umax_t: torch.Tensor,
        step: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_c = (u_cur + step).clamp(min=umin_t, max=umax_t)
        w_c = grid[u_c] * s
        dw_c = w_c - wc
        cost = (dw_c * dw_c) * qn + lam_eff * ((w_c - wrt).square() - (wc - wrt).square())
        return u_c, dw_c, torch.where(u_c != u_cur, cost, torch.full_like(cost, 1e30))

    for r0 in range(0, M, chunk):
        r1 = min(r0 + chunk, M)
        uc, umin, umax = u_out[r0:r1], u_min_all[r0:r1], u_max_all[r0:r1]
        sig, w_rt = sigma[r0:r1], w_star[r0:r1]
        w_cur = grid[uc] * sig
        t_chunk = target_sub[r0:r1]
        t_chunk_norm = max(float(t_chunk.norm().item()), 1e-30)
        R = (w_cur - w_qat[r0:r1]) @ Q - t_chunk

        um, dwm, cm = _step_cost(uc, w_cur, sig, w_rt, q_norm2.unsqueeze(0), umin, umax, -1)
        up, dwp, cp = _step_cost(uc, w_cur, sig, w_rt, q_norm2.unsqueeze(0), umin, umax, 1)
        alive = torch.arange(r1 - r0, device=dev)

        for it in range(max_iters):
            if alive.numel() == 0:
                break
            if target_rel_err > 0.0 and it % check_step == 0 and float(R.norm().item()) / t_chunk_norm < target_rel_err:
                break
            proj = R[alive] @ QT
            min_gm, col_m = (2.0 * dwm[alive] * proj + cm[alive]).min(dim=1)
            min_gp, col_p = (2.0 * dwp[alive] * proj + cp[alive]).min(dim=1)
            choose_p = min_gp < min_gm
            keep = torch.where(choose_p, min_gp, min_gm) < -1e-12
            if not keep.any():
                break
            ar = alive[keep]
            ac = torch.where(choose_p, col_p, col_m)[keep]
            is_p = choose_p[keep]
            new_u = torch.where(is_p, up[ar, ac], um[ar, ac])
            adw = torch.where(is_p, dwp[ar, ac], dwm[ar, ac])

            uc[ar, ac] = new_u
            w_cur[ar, ac] += adw
            R[ar] += adw.unsqueeze(1) * Q[ac]

            s_a, wc_a, wrt_a, qn_a = sig[ar, ac], w_cur[ar, ac], w_rt[ar, ac], q_norm2[ac]
            umin_a, umax_a = umin[ar, ac], umax[ar, ac]
            um[ar, ac], dwm[ar, ac], cm[ar, ac] = _step_cost(new_u, wc_a, s_a, wrt_a, qn_a, umin_a, umax_a, -1)
            up[ar, ac], dwp[ar, ac], cp[ar, ac] = _step_cost(new_u, wc_a, s_a, wrt_a, qn_a, umin_a, umax_a, 1)
            alive = ar

    w_final = grid[u_out] * sigma
    w_tgt_bf16 = w0_bf16 + dw
    final_sub_err = float(((w_final - w_qat) @ Q - target_sub).norm().item() / t_norm)
    bf16_err_final = float((w_final - w_tgt_bf16).norm().item() / max(float(w_tgt_bf16.norm().item()), 1e-30))

    # Preserve exact original nibbles (including -0.0) wherever the code did not change.
    new_packed = pack_nvfp4_nibbles(torch.where(u_out == u0, nibbles0, i2n[u_out])).cpu()
    return new_packed, {
        "M": M, "K": K, "rank": eff_rank,
        "naive_sub_err": naive_sub_err,
        "step2_sub_err": step2_sub_err,
        "final_sub_err": final_sub_err,
        "final_flip_frac": float((u_out != u0).float().mean().item()),
        "bf16_err_base": bf16_err_base,
        "bf16_err_final": bf16_err_final,
        "rel_delta_bf16": dw_norm / bf16_norm,
        "elapsed_s": time.perf_counter() - t0,
    }


def load_lora_factors(
    adapter_path: Path,
    mult: float = 1.0,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    """Load `(A, B, scale * mult)` for every module from a Spellbreaker `.pt` adapter."""
    if isinstance(mult, dict):
        raise TypeError(
            "load_lora_factors accepts only a scalar float `mult`; resolve per-module scale profiles "
            "via `targets.resolve_tensor_mult` and pass `factors=` to `build_folded_nvfp4_checkpoint`."
        )
    adapter_path = Path(adapter_path)
    if adapter_path.is_dir():
        raise ValueError(f"Expected a Spellbreaker .pt adapter file, got directory: {adapter_path}")
    scalar = float(mult)
    payload = torch.load(adapter_path, map_location="cpu", weights_only=False)
    factors: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for k, v in payload.items():
        if k.startswith("__") or not isinstance(v, dict) or "A" not in v or "B" not in v:
            continue
        mod = k.removesuffix(".weight")
        sc = float(v.get("scale", float(v.get("alpha", 1.0)) / float(v.get("r", 1)))) * scalar
        factors[mod] = (v["A"], v["B"], sc)
    return factors


def _load_weight_map(folder: Path) -> tuple[dict[str, str], Path | None]:
    idx = _stio.find_index_file(folder)
    if idx is not None:
        return json.loads(idx.read_text())["weight_map"], idx
    single = folder / "model.safetensors"
    if single.is_file():
        _, hdr = _stio.read_safetensors_header(single)
        return {k: single.name for k in hdr}, None
    wm: dict[str, str] = {}
    for sh in sorted(folder.glob("*.safetensors")):
        if sh.name == "mtp.safetensors":
            continue
        _, hdr = _stio.read_safetensors_header(sh)
        for k in hdr:
            wm[k] = sh.name
    return wm, None


def _write_text_atomic(path: Path, text: str) -> None:
    """Write text via a sibling `.partial` file + `os.replace` (never writes through hardlinks)."""
    tmp = path.with_name(path.name + ".partial")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _copy_file_atomic(src: Path, dst: Path) -> None:
    """Copy `src` to `dst` via `.partial` + `os.replace` (safe even if `dst` hardlinks `src`)."""
    tmp = dst.with_name(dst.name + ".partial")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _copy_tree_atomic(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.name.startswith(".") or item.name.endswith(".partial"):
            continue
        if item.is_dir():
            _copy_tree_atomic(item, dst_dir / item.name)
        elif item.is_file():
            _copy_file_atomic(item, dst_dir / item.name)


def _link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink (or copy) `src` to `dst` safely, skipping if already the same inode."""
    src_resolved = src.resolve()
    if dst.exists():
        try:
            if os.path.samefile(src_resolved, dst):
                return
        except OSError:
            pass
    tmp = dst.with_name(dst.name + ".partial")
    tmp.unlink(missing_ok=True)
    try:
        try:
            os.link(src_resolved, tmp)
        except OSError:
            shutil.copy2(src_resolved, tmp)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _collect_quant_sections(folder: Path) -> list[dict]:
    sections: list[dict] = []
    cfg_path = folder / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text())
        for cand in (cfg.get("quantization_config"), (cfg.get("text_config") or {}).get("quantization_config")):
            if isinstance(cand, dict) and cand:
                sections.append(cand)
    hfq_path = folder / "hf_quant_config.json"
    if hfq_path.is_file():
        q = json.loads(hfq_path.read_text()).get("quantization")
        if isinstance(q, dict) and q:
            sections.append(q)
    return sections


def _pattern_matches_module(pat: str, mod: str) -> bool:
    """Match an exclude/target pattern (exact name, glob, or `re:` regex) against `mod`."""
    if pat == mod:
        return True
    if pat.startswith("re:"):
        return re.search(pat[3:], mod) is not None
    if any(ch in pat for ch in "*?["):
        return fnmatch.fnmatchcase(mod, pat)
    return False


def _config_group_matches(group: dict, mod: str, ignores: list[str]) -> bool:
    if any(_pattern_matches_module(p, mod) for p in ignores):
        return False
    targets = group.get("targets") or ["Linear"]
    for t in targets:
        if t == "Linear" or _pattern_matches_module(t, mod) or mod.endswith(f".{t}"):
            return True
    return False


def check_nvfp4_fold_compatibility(
    qat_nvfp4_base: Path,
    edited_modules: list[str],
) -> dict[str, object]:
    """Validate that `qat_nvfp4_base` is a supported `W4A16_NVFP4` attention target.

    Allows upstream QAT `W4A16_NVFP4` attention (`weight_scale` + `weight_scale_2`, BF16
    activations). Refuses empty module lists, unquantized MoE/hybrid attention, and `W4A4`
    4-bit activation quantization (whether signaled by `.input_scale`, `quant_algo="NVFP4"`,
    or `config_groups` targeting edited attention layers).
    """
    if not edited_modules:
        raise ValueError("edited_modules must not be empty")
    qat_nvfp4_base = Path(qat_nvfp4_base)
    qat_wm, _ = _load_weight_map(qat_nvfp4_base)

    w4a4_tensor_mods = {mod for mod in edited_modules if f"{mod}.input_scale" in qat_wm}
    w4a4_cfg_mods: set[str] = set()
    sections = _collect_quant_sections(qat_nvfp4_base)
    for qc in sections:
        remaining = list(edited_modules)
        qlayers = qc.get("quantized_layers")
        sec_algo = str(qc.get("quant_algo") or "").upper()
        if isinstance(qlayers, dict) and qlayers:
            still_unresolved: list[str] = []
            for mod in remaining:
                spec = qlayers.get(mod)
                if not isinstance(spec, dict):
                    still_unresolved.append(mod)
                    continue
                algo = str(spec.get("quant_algo") or "").upper()
                ia = spec.get("input_activations") or spec.get("input_quantizer")
                if not algo and not isinstance(ia, dict):
                    algo = sec_algo
                if (algo and algo != "W4A16_NVFP4") or (isinstance(ia, dict) and ia.get("num_bits") == 4):
                    w4a4_cfg_mods.add(mod)
            remaining = still_unresolved
            if not remaining:
                continue

        ignores = list(qc.get("ignore") or []) + list(qc.get("exclude_modules") or [])
        cgroups = qc.get("config_groups")
        if isinstance(cgroups, dict) and cgroups:
            for g in cgroups.values():
                if not isinstance(g, dict):
                    continue
                ia = g.get("input_activations")
                if isinstance(ia, dict) and ia.get("num_bits") == 4:
                    for mod in remaining:
                        if _config_group_matches(g, mod, ignores):
                            w4a4_cfg_mods.add(mod)
            continue

        if sec_algo == "NVFP4":
            for mod in remaining:
                if not any(_pattern_matches_module(p, mod) for p in ignores):
                    w4a4_cfg_mods.add(mod)

    if w4a4_tensor_mods or w4a4_cfg_mods:
        raise ValueError(
            f"Refusing NVFP4 code-flip on {qat_nvfp4_base}: edited attention layers use W4A4 "
            f"4-bit activation quantization ({len(w4a4_tensor_mods)} with .input_scale, "
            f"{len(w4a4_cfg_mods)} declared non-W4A16 in quant config). Code-flip folding is "
            f"validated only for upstream QAT W4A16_NVFP4 attention (BF16 activations); under PTQ "
            f"W4A4 it inflates KL and causes thinking runaways. Keep `--protect-edited` BF16 attention."
        )

    unquantized = [
        mod for mod in edited_modules
        if f"{mod}.weight_scale" not in qat_wm or f"{mod}.weight_scale_2" not in qat_wm
    ]
    if unquantized:
        has_single_scale = any(f"{mod}.weight_scale" in qat_wm for mod in unquantized)
        hint = (
            "Modules have `weight_scale` without `weight_scale_2` (non-ModelOpt / FP8 format, not "
            "ModelOpt W4A16_NVFP4); use standard `spellbreaker ship` merge."
            if has_single_scale
            else (
                "If this is an already-hybrid `--protect-edited` template, pass the upstream QAT "
                "checkpoint via `--fold-nvfp4-qat-base`. On untouched MoE experts-only NVFP4 "
                "releases where attention is already BF16, use standard `spellbreaker ship` merge."
            )
        )
        raise ValueError(
            f"NVFP4 code-flip is not applicable to {qat_nvfp4_base}: {len(unquantized)}/{len(edited_modules)} "
            f"edited modules (e.g. {unquantized[0]}) have no NVFP4 scales. {hint}"
        )

    has_qat_spec = (qat_nvfp4_base / "qat_quantization_spec.json").is_file() or any(
        "qat" in str(s).lower() for s in sections
    )
    return {
        "attention_format": "W4A16_NVFP4",
        "has_qat_metadata": has_qat_spec,
    }


def _update_quant_section(
    section: dict | None,
    edited_modules: list[str],
    qat_layers: dict,
    all_module_names: set[str],
) -> None:
    if not isinstance(section, dict):
        return
    edited_set = set(edited_modules)

    def _drop_pattern(pat: str) -> bool:
        if pat in edited_set:
            return True
        if pat.startswith("re:") or any(ch in pat for ch in "*?["):
            matched = [m for m in all_module_names if _pattern_matches_module(pat, m)]
            return bool(matched) and all(m in edited_set for m in matched)
        return False

    for list_key in ("exclude_modules", "ignore", "ignored_layers"):
        if isinstance(section.get(list_key), list):
            remaining = [p for p in section[list_key] if not _drop_pattern(p)]
            for pat in remaining:
                hits = [m for m in edited_modules if _pattern_matches_module(pat, m)]
                if hits:
                    raise RuntimeError(
                        f"Quantization `{list_key}` pattern {pat!r} still excludes folded module "
                        f"{hits[0]!r} (mixed with non-folded modules); split the pattern before folding."
                    )
            section[list_key] = remaining

    if isinstance(section.get("quantized_layers"), dict):
        missing = [mod for mod in edited_modules if mod not in qat_layers]
        if missing:
            raise ValueError(
                f"Output config uses `quantized_layers`, but {len(missing)}/{len(edited_modules)} folded "
                f"module(s) (e.g. {missing[0]}) have no `quantized_layers` spec in the QAT base."
            )
        for mod in edited_modules:
            section["quantized_layers"][mod] = qat_layers[mod]


def _prepare_patched_configs(
    template_dir: Path,
    qat_nvfp4_base: Path,
    edited_modules: list[str],
    all_module_names: set[str],
) -> tuple[dict, dict | None]:
    """Validate and build patched `config.json` and optional `hf_quant_config.json` upfront."""
    qat_layers: dict = {}
    for sec in _collect_quant_sections(qat_nvfp4_base):
        if isinstance(sec.get("quantized_layers"), dict):
            qat_layers.update(sec["quantized_layers"])

    out_cfg = json.loads((template_dir / "config.json").read_text())
    _update_quant_section(out_cfg.get("quantization_config"), edited_modules, qat_layers, all_module_names)
    if isinstance(out_cfg.get("text_config"), dict):
        _update_quant_section(out_cfg["text_config"].get("quantization_config"), edited_modules, qat_layers, all_module_names)

    out_hfq = None
    tpl_hfq = template_dir / "hf_quant_config.json"
    if tpl_hfq.is_file():
        out_hfq = json.loads(tpl_hfq.read_text())
        _update_quant_section(out_hfq.get("quantization"), edited_modules, qat_layers, all_module_names)
    return out_cfg, out_hfq


def _stream_write_shard(
    dst_path: Path,
    src_specs: list[tuple[Path, list[tuple[str, torch.dtype, list[int], int, int]]]],
    new_tensors: dict[str, torch.Tensor],
) -> int:
    """Stream passthrough tensors via `StreamingWriter` and append `new_tensors` atomically."""
    entries: list[tuple[str, torch.dtype, list[int]]] = []
    for _, items in src_specs:
        for name, dtype, shape, _, _ in items:
            entries.append((name, dtype, shape))
    for name in sorted(new_tensors):
        t = new_tensors[name]
        entries.append((name, t.dtype, list(t.shape)))

    partial = dst_path.with_name(dst_path.name + ".partial")
    writer = None
    try:
        writer = _stio.StreamingWriter(partial, entries, metadata={"format": "pt"})
        for src_path, items in src_specs:
            if not items:
                continue
            with open(src_path, "rb") as src_fp:
                for name, _, _, off, nbytes in items:
                    writer.write_raw_from_file(name, src_fp, off, nbytes)
                writer.flush()
        for name in sorted(new_tensors):
            writer.write(name, new_tensors[name])
        writer.close()
        writer = None
        os.replace(partial, dst_path)
    except BaseException:
        if writer is not None:
            try:
                writer.file.close()
            except Exception:
                pass
        partial.unlink(missing_ok=True)
        raise
    return sum(int(math.prod(shape)) * dtype.itemsize for _, dtype, shape in entries)


def _dir_size_bytes(root: Path) -> int:
    return sum(
        p.stat().st_size
        for p in root.rglob("*")
        if p.is_file()
        and not p.name.endswith(".partial")
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
    )


def build_folded_nvfp4_checkpoint(
    *,
    bf16_base: Path,
    qat_nvfp4_base: Path,
    out_dir: Path,
    adapter_path: Path | None = None,
    factors: dict[str, tuple[torch.Tensor, torch.Tensor, float]] | None = None,
    hybrid_nvfp4_template: Path | None = None,
    voronoi_margin: float = 0.05,
    reg_weight: float = 0.02,
    target_rel_err: float = 0.02,
    max_iters: int = 600,
    max_allowed_sub_err: float = 0.10,
    max_allowed_base_err: float = 0.25,
    mult: float = 1.0,
    device: str = "cpu",
    workers: int = 1,
    write_manifest: bool = True,
) -> dict:
    """Assemble a scale-preserving QAT NVFP4 checkpoint by folding LoRA edits into QAT codes.

    Folds directly onto `qat_nvfp4_base` when `hybrid_nvfp4_template` is omitted, or onto a
    hybrid template (e.g. BF16 embeddings/vision for stock vLLM) while hardlinking untouched
    shards, streaming touched shards via `StreamingWriter`, and keeping all QAT `weight_scale` /
    `weight_scale_2` tensors byte-identical.
    """
    t_total = time.perf_counter()
    if (adapter_path is None) == (factors is None):
        raise ValueError("Provide exactly one of `adapter_path` or `factors`")
    if factors is not None and mult != 1.0:
        raise ValueError("Do not pass `mult` alongside pre-resolved `factors` (bake mult into factor scales)")

    dev = _resolve_device(device)
    bf16_base, qat_nvfp4_base, out_dir = Path(bf16_base), Path(qat_nvfp4_base), Path(out_dir)
    template_dir = Path(hybrid_nvfp4_template) if hybrid_nvfp4_template is not None else qat_nvfp4_base

    out_resolved = out_dir.resolve()
    for label, src_p in (
        ("bf16_base", bf16_base),
        ("qat_nvfp4_base", qat_nvfp4_base),
        ("template_dir", template_dir),
    ):
        src_resolved = src_p.resolve()
        if out_resolved == src_resolved or out_resolved.is_relative_to(src_resolved):
            raise ValueError(f"Refusing to fold in-place or inside source: out_dir ({out_dir}) overlaps {label} ({src_p})")

    bf16_wm, _ = _load_weight_map(bf16_base)
    qat_wm, _ = _load_weight_map(qat_nvfp4_base)
    tpl_wm, tpl_idx = _load_weight_map(template_dir)

    if factors is None:
        raw_factors = load_lora_factors(adapter_path, mult=mult)
        if not raw_factors:
            raise RuntimeError(f"No LoRA factors found in {adapter_path}")
        key_map = _models.map_to_release_keys(
            [f"{m}.weight" for m in raw_factors], set(qat_wm), release=qat_nvfp4_base,
        )
        resolved_factors = {
            rel_k.removesuffix(".weight"): raw_factors[orig_k.removesuffix(".weight")]
            for orig_k, rel_k in key_map.items()
        }
    else:
        if not factors:
            raise RuntimeError("`factors` must not be empty")
        resolved_factors = factors

    edited_modules = sorted(resolved_factors)
    edited_all_keys = {
        f"{m}.{suf}" for m in edited_modules for suf in ("weight", "weight_scale", "weight_scale_2", "input_scale")
    }

    compat = check_nvfp4_fold_compatibility(qat_nvfp4_base, edited_modules)
    tpl_w4a4 = [m for m in edited_modules if f"{m}.input_scale" in tpl_wm]
    if tpl_w4a4:
        raise ValueError(
            f"Refusing NVFP4 code-flip: template {template_dir} has W4A4 .input_scale on "
            f"{len(tpl_w4a4)} edited module(s) (e.g. {tpl_w4a4[0]})."
        )
    if not compat["has_qat_metadata"]:
        print(
            f"[nvfp4-fold] WARNING: {qat_nvfp4_base.name} has no QAT metadata (PTQ W4A16 is untested); "
            f"verify KL, Dualuse, and coding stability before shipping.",
            flush=True,
        )

    def _read_tensor(folder: Path, wm: dict[str, str], key: str) -> torch.Tensor:
        with safe_open(folder / wm[key], framework="pt") as f:
            return f.get_tensor(key)

    for mod in edited_modules:
        wk = f"{mod}.weight"
        if wk not in qat_wm or wk not in bf16_wm or wk not in tpl_wm:
            raise KeyError(f"Missing {wk} in BF16 base, QAT NVFP4 base, or template")
        if mod.endswith((".q_proj", ".k_proj", ".v_proj")):
            gate_s2_key = mod.rsplit(".", 1)[0] + ".gate_proj.weight_scale_2"
            if gate_s2_key in tpl_wm and gate_s2_key in qat_wm:
                qat_gate_s2 = _read_tensor(qat_nvfp4_base, qat_wm, gate_s2_key)
                proj_s2 = _read_tensor(qat_nvfp4_base, qat_wm, f"{wk}_scale_2")
                if torch.equal(qat_gate_s2, proj_s2):
                    tpl_gate_s2 = _read_tensor(template_dir, tpl_wm, gate_s2_key)
                    if not torch.equal(tpl_gate_s2, proj_s2):
                        raise RuntimeError(f"Fused scale_2 mismatch between {gate_s2_key} and {wk}_scale_2")

    # Validate config patching upfront before spending time folding or writing shards.
    expected_keys = (set(tpl_wm) - edited_all_keys) | {
        f"{m}.{suf}" for m in edited_modules for suf in ("weight", "weight_scale", "weight_scale_2")
    }
    all_mods = {k[: -len(".weight")] for k in expected_keys if k.endswith(".weight")}
    out_cfg, out_hfq = _prepare_patched_configs(template_dir, qat_nvfp4_base, edited_modules, all_mods)

    def _fold_one(mod: str) -> tuple[str, dict[str, torch.Tensor], dict[str, float | int]]:
        wk = f"{mod}.weight"
        w_bf16 = _read_tensor(bf16_base, bf16_wm, wk)
        packed_qat = _read_tensor(qat_nvfp4_base, qat_wm, wk)
        w_scale = _read_tensor(qat_nvfp4_base, qat_wm, f"{wk}_scale")
        w_scale_2 = _read_tensor(qat_nvfp4_base, qat_wm, f"{wk}_scale_2")
        A, B, sc = resolved_factors[mod]
        new_packed, metrics = fold_lora_into_qat_nvfp4(
            w_bf16, packed_qat, w_scale, w_scale_2, A, B, sc,
            voronoi_margin=voronoi_margin, reg_weight=reg_weight,
            target_rel_err=target_rel_err, max_iters=max_iters, device=dev,
        )
        if float(metrics["bf16_err_base"]) > max_allowed_base_err:
            raise ValueError(
                f"BF16 vs QAT base mismatch on {mod}: relative error {metrics['bf16_err_base']:.3f} "
                f"> {max_allowed_base_err:.2f} (check --fold-nvfp4-bf16-base matches --fold-nvfp4-qat-base)"
            )
        if float(metrics["final_sub_err"]) > max_allowed_sub_err:
            raise RuntimeError(
                f"NVFP4 code-flip failed to converge on {mod}: subspace error {metrics['final_sub_err']:.4f} "
                f"> {max_allowed_sub_err:.2f}"
            )
        return mod, {wk: new_packed, f"{wk}_scale": w_scale, f"{wk}_scale_2": w_scale_2}, metrics

    folded_by_mod: dict[str, dict[str, torch.Tensor]] = {}
    per_module: dict[str, dict[str, float | int]] = {}

    def _collect(idx_m: int, item: tuple[str, dict[str, torch.Tensor], dict[str, float | int]]) -> None:
        mod, tensors, m = item
        folded_by_mod[mod] = tensors
        per_module[mod] = m
        if idx_m % 26 == 0 or idx_m == len(edited_modules):
            print(
                f"[nvfp4-fold] {idx_m:3d}/{len(edited_modules)} {mod}: "
                f"sub_err={m['final_sub_err']:.4f} flip={m['final_flip_frac']:.4f} "
                f"bf16={m['bf16_err_base']:.4f}->{m['bf16_err_final']:.4f}",
                flush=True,
            )

    use_pool = workers > 1 and dev.type == "cpu"
    prev_threads = torch.get_num_threads()
    if use_pool:
        torch.set_num_threads(max(1, (os.cpu_count() or 1) // workers))
    try:
        if use_pool:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for idx_m, res in enumerate(pool.map(_fold_one, edited_modules), 1):
                    _collect(idx_m, res)
        else:
            for idx_m, mod in enumerate(edited_modules, 1):
                _collect(idx_m, _fold_one(mod))
    finally:
        if use_pool:
            torch.set_num_threads(prev_threads)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Partition template shards into untouched (hardlinked) vs touched (stream-rewritten).
    tpl_shards: dict[str, list[str]] = {}
    for k, sh in tpl_wm.items():
        tpl_shards.setdefault(sh, []).append(k)
    untouched = sorted(sh for sh, ks in tpl_shards.items() if not any(k in edited_all_keys for k in ks))
    touched = sorted(sh for sh, ks in tpl_shards.items() if any(k in edited_all_keys for k in ks))

    # Inspect headers of touched shards (zero RAM) to plan streaming rewrites and optional coalescing.
    touched_specs: dict[str, list[tuple[str, torch.dtype, list[int], int, int]]] = {}
    passthrough_bytes = 0
    for sh in touched:
        data_start, hdr = _stio.read_safetensors_header(template_dir / sh)
        kept_names = sorted(
            (k for k in hdr if k not in edited_all_keys),
            key=lambda n: hdr[n]["data_offsets"][0],
        )
        items: list[tuple[str, torch.dtype, list[int], int, int]] = []
        for k in kept_names:
            d0, d1 = hdr[k]["data_offsets"]
            items.append((k, _stio.SAFE_TO_TORCH[hdr[k]["dtype"]], list(hdr[k]["shape"]), data_start + d0, d1 - d0))
            passthrough_bytes += d1 - d0
        touched_specs[sh] = items

    folded_bytes = sum(t.numel() * t.element_size() for d in folded_by_mod.values() for t in d.values())
    coalesce = len(touched) > 1 and (passthrough_bytes + folded_bytes) <= COALESCE_SHARD_CAP_BYTES
    n_written_touched = 1 if coalesce else len(touched)
    total_shards = len(untouched) + n_written_touched
    sharded = total_shards > 1 or tpl_idx is not None

    out_weight_map: dict[str, str] = {}
    written_shards: set[str] = set()
    total_tensor_bytes = 0

    for idx_s, old_sh in enumerate(untouched, 1):
        new_name = (
            f"model-{idx_s:05d}-of-{total_shards:05d}.safetensors"
            if (coalesce and sharded)
            else old_sh
        )
        _link_or_copy(template_dir / old_sh, out_dir / new_name)
        written_shards.add(new_name)
        _, hdr = _stio.read_safetensors_header(template_dir / old_sh)
        total_tensor_bytes += sum(v["data_offsets"][1] - v["data_offsets"][0] for v in hdr.values())
        for k in tpl_shards[old_sh]:
            out_weight_map[k] = new_name

    if coalesce:
        final_shard = f"model-{total_shards:05d}-of-{total_shards:05d}.safetensors" if sharded else "model.safetensors"
        all_folded = {k: v for d in folded_by_mod.values() for k, v in d.items()}
        src_specs = [(template_dir / sh, touched_specs[sh]) for sh in touched]
        total_tensor_bytes += _stream_write_shard(out_dir / final_shard, src_specs, all_folded)
        written_shards.add(final_shard)
        for sh in touched:
            for name, *_ in touched_specs[sh]:
                out_weight_map[name] = final_shard
        for k in all_folded:
            out_weight_map[k] = final_shard
    else:
        mods_by_shard: dict[str, list[str]] = {sh: [] for sh in touched}
        for mod in edited_modules:
            mods_by_shard[tpl_wm[f"{mod}.weight"]].append(mod)
        for old_sh in touched:
            shard_folded: dict[str, torch.Tensor] = {}
            for mod in mods_by_shard[old_sh]:
                shard_folded.update(folded_by_mod[mod])
            total_tensor_bytes += _stream_write_shard(
                out_dir / old_sh, [(template_dir / old_sh, touched_specs[old_sh])], shard_folded,
            )
            written_shards.add(old_sh)
            for name, *_ in touched_specs[old_sh]:
                out_weight_map[name] = old_sh
            for k in shard_folded:
                out_weight_map[k] = old_sh

    if set(out_weight_map) != expected_keys:
        raise RuntimeError(
            f"Output weight_map mismatch: extra={len(set(out_weight_map) - expected_keys)}, "
            f"missing={len(expected_keys - set(out_weight_map))}"
        )

    # Write index + patched configs atomically (never writing through pre-existing hardlinks).
    idx_name = tpl_idx.name if tpl_idx is not None else "model.safetensors.index.json"
    if sharded:
        _write_text_atomic(
            out_dir / idx_name,
            json.dumps({"metadata": {"total_size": total_tensor_bytes}, "weight_map": out_weight_map}, indent=2) + "\n",
        )
        for cand_idx in _stio.INDEX_FILENAMES:
            if cand_idx != idx_name:
                (out_dir / cand_idx).unlink(missing_ok=True)
    else:
        for cand_idx in _stio.INDEX_FILENAMES:
            (out_dir / cand_idx).unlink(missing_ok=True)

    _write_text_atomic(out_dir / "config.json", json.dumps(out_cfg, indent=2) + "\n")
    if out_hfq is not None:
        _write_text_atomic(out_dir / "hf_quant_config.json", json.dumps(out_hfq, indent=4) + "\n")

    # Copy auxiliary files (including unindexed *.safetensors like mtp.safetensors and subdirs).
    indexed_tpl_shards = set(tpl_shards)
    preserved_aux_sf: set[str] = set()
    skip_names = {
        *_stio.INDEX_FILENAMES, "config.json", "hf_quant_config.json",
        "MANIFEST.json", "download.log", "trial.json",
    }
    for item in template_dir.iterdir():
        if (
            item.name in indexed_tpl_shards
            or item.name in skip_names
            or item.name.startswith(".")
            or item.name.endswith(".partial")
        ):
            continue
        dst = out_dir / item.name
        if item.is_file():
            if item.suffix == ".safetensors":
                _link_or_copy(item, dst)
                preserved_aux_sf.add(item.name)
            else:
                _copy_file_atomic(item, dst)
        elif item.is_dir():
            _copy_tree_atomic(item, dst)

    # Deferred cleanup: remove obsolete root *.safetensors left over from a prior build in out_dir.
    keep_root_sf = written_shards | preserved_aux_sf
    for old_sf in out_dir.glob("*.safetensors"):
        if old_sf.name not in keep_root_sf:
            old_sf.unlink()

    vals = list(per_module.values())
    total_elems = sum(int(m["M"]) * int(m["K"]) for m in vals)
    sub_errs = [float(m["final_sub_err"]) for m in vals]
    rel_deltas = [float(m["rel_delta_bf16"]) for m in vals]
    tpl_bytes = _dir_size_bytes(template_dir)
    out_bytes = _dir_size_bytes(out_dir)

    summary = {
        "method": "nvfp4_qat_code_flip",
        "attention_format": compat["attention_format"],
        "device": str(dev),
        "bf16_base": bf16_base.name,
        "qat_nvfp4_base": qat_nvfp4_base.name,
        "template_dir": template_dir.name,
        "edited_tensors": len(edited_modules),
        "unchanged_tensors": len(out_weight_map) - len(edited_modules),
        "edited_shards": n_written_touched,
        "total_shards": total_shards,
        "mean_rel_delta": sum(rel_deltas) / len(rel_deltas),
        "max_rel_delta": max(rel_deltas),
        "mean_naive_sub_err": sum(float(m["naive_sub_err"]) for m in vals) / len(vals),
        "mean_step2_sub_err": sum(float(m["step2_sub_err"]) for m in vals) / len(vals),
        "mean_final_sub_err": sum(sub_errs) / len(sub_errs),
        "max_final_sub_err": max(sub_errs),
        "weighted_flip_frac": sum(float(m["final_flip_frac"]) * int(m["M"]) * int(m["K"]) for m in vals) / total_elems,
        "weighted_bf16_err_base": sum(float(m["bf16_err_base"]) * int(m["M"]) * int(m["K"]) for m in vals) / total_elems,
        "weighted_bf16_err_final": sum(float(m["bf16_err_final"]) * int(m["M"]) * int(m["K"]) for m in vals) / total_elems,
        "template_gib": round(tpl_bytes / (1024**3), 4),
        "folded_gib": round(out_bytes / (1024**3), 4),
        "saved_gib": round((tpl_bytes - out_bytes) / (1024**3), 4),
        "elapsed_s": round(time.perf_counter() - t_total, 2),
    }
    if write_manifest:
        _write_text_atomic(out_dir / "MANIFEST.json", json.dumps(summary, indent=2) + "\n")
    return summary
