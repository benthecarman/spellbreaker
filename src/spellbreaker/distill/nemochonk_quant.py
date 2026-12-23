# SPDX-License-Identifier: MIT
"""Native frozen-MXFP4 Mistral 5 / NemoChonk loader for attention-only LoRA training.

Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95.2B total / 6.7B active)
and Flash (422B / 24B) ship Mistral-native checkpoints (`params.json`, `tekken.json`,
`consolidated.safetensors.index.json`) with:
  - Packed OCP MXFP4 routed MoE experts (`layers.{i}.experts.{e}.w{1,2}.{weight,weight_scale}`:
    48.2 GB on Nano, kept frozen in uint8 on GPU via `quant_kernels` / `quant_moe`'s fused
    Triton MXFP4 grouped GEMM forward/backward kernels).
  - Hybrid 72-sublayer trunk (`hybrid_layer_pattern`):
      * `M`: Gated DeltaProduct (GDP) linear-attention sublayers (32 on Nano, BF16 weights,
        with `wo_gate` frozen by `targets.GATE_LEAF_NAMES`).
      * `*`: Sparse MQA full-attention sublayers (8 on Nano, NoPE + DSA indexer, BF16 weights
        paired with `qscale_weight` updated on merge by `targets.merge_adapters_to_release`).
      * `-`: Clamped ReLU² dense FFN sublayers (4 on Nano, at separate sublayer indices).
      * `E`: Shortcut latent MoE sublayers (28 on Nano, co-located under the preceding mixer's
        sublayer index, 512 routed experts top-10 + 1 shared expert).
  - 3-stream wide residual connections (`WideResidualConnection` / `WideResidualReadout`).
  - Pixtral vision encoder (3.3 GB) and 3-token MTP drafter (1.9 GB), both skipped during
    text-only training so Nano fits comfortably on a single 96 GB GPU (~54 GiB frozen weights).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint
from safetensors import safe_open
from safetensors.torch import save_file

from .. import models as _models
from ..safetensors_io import SAFE_TO_TORCH, StreamingWriter, find_index_file, read_safetensors_header
from . import quant_loader, quant_moe, targets

_EXPERT_KEY_RE = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.(w[12])\.(weight|weight_scale)$")
_SKIP_PREFIXES = (
    "vision_encoder.",
    "vision_language_adapter.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "mm_embeddings.",
    "mtp_",
)


# ---------------------------------------------------------------------------
# Hybrid layer pattern & config
# ---------------------------------------------------------------------------

def parse_hybrid_layer_pattern(pattern: str) -> list[dict[str, Any]]:
    """Parse Mistral 5's `hybrid_layer_pattern` into decoder blocks, preserving exact
    checkpoint sublayer indices.

    In Mistral consolidated checkpoints:
      - Mixer sublayers (`M` GDP or `*` Sparse MQA) live at their pattern index `mixer_idx`.
      - Dense FFNs (`-`) live at their own pattern index `ffn_idx = mixer_idx + 1`.
      - MoE FFNs (`E`) are co-located under `mixer_idx` in the checkpoint (no `layers.{mixer_idx+1}.*`).
    """
    blocks: list[dict[str, Any]] = []
    for idx, sym in enumerate(pattern):
        if sym in ("M", "*"):
            blocks.append({
                "block_idx": len(blocks),
                "mixer_idx": idx,
                "mixer_type": "linear_attention" if sym == "M" else "full_attention",
                "ffn_idx": None,
                "ffn_type": "none",
            })
        elif sym in ("-", "E") and blocks and blocks[-1]["ffn_type"] == "none":
            blocks[-1]["ffn_type"] = "dense" if sym == "-" else "moe"
            blocks[-1]["ffn_idx"] = idx if sym == "-" else blocks[-1]["mixer_idx"]
        else:
            raise ValueError(f"Invalid symbol {sym!r} at index {idx} in hybrid_layer_pattern {pattern!r}")
    return blocks


@dataclass(frozen=True)
class NemoChonkConfig:
    dim: int = 3072
    n_layers: int = 72
    head_dim: int = 256
    hidden_dim: int = 12288
    n_heads: int = 16
    n_kv_heads: int = 1
    vocab_size: int = 262144
    norm_eps: float = 1e-5
    max_position_embeddings: int = 1048576
    hybrid_layer_pattern: str = ""
    squared_relu_tanh_clamp_scale: float = 16.0
    unemb_logits_in_fp32: bool = True
    # Wide residual
    num_residual_streams: int = 3
    wide_residual_max_forget: float = 0.1
    # GDP linear attention
    gdp_n_qk_heads: int = 24
    gdp_n_v_heads: int = 24
    gdp_qk_head_dim: int = 128
    gdp_v_head_dim: int = 64
    gdp_conv_kernel_size: int = 4
    gdp_num_householder: int = 3
    gdp_decay_lower_bound: float | None = None
    # DSA sparse MQA indexer
    dsa_topk: int = 2048
    dsa_n_heads: int = 4
    dsa_head_dim: int = 128
    dsa_norm_eps: float = 1e-6
    dsa_sharing: tuple[str, ...] = ()
    # Latent shortcut MoE
    num_experts: int = 512
    num_experts_per_tok: int = 10
    routed_scale: float = 3.16
    expert_hidden_dim: int = 4096
    num_shared_experts: int = 1
    expert_latent_dim: int = 768
    use_load_balancing_bias: bool = True
    router_bias_space: str = "score"
    model_type: str = "mistral_large5"
    use_cache: bool = False

    @property
    def hidden_size(self) -> int:
        return self.dim

    @property
    def num_hidden_layers(self) -> int:
        return self.n_layers

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> NemoChonkConfig:
        gdp = raw.get("gdp") or {}
        decay = gdp.get("decay") or {}
        dsa = raw.get("dsa") or {}
        moe = raw.get("moe") or {}
        res = (raw.get("residual") or {}).get("wide_residual") or {}
        ret = res.get("retention") or {}
        sharing_raw = dsa.get("sharing")
        if isinstance(sharing_raw, str):
            sharing = tuple(s.strip() for s in sharing_raw.split(",") if s.strip())
        elif isinstance(sharing_raw, (list, tuple)):
            sharing = tuple(str(s) for s in sharing_raw)
        else:
            sharing = ()
        lb = decay.get("lower_bound")
        return cls(
            dim=int(raw.get("dim", 3072)),
            n_layers=int(raw.get("n_layers", len(raw.get("hybrid_layer_pattern", "")) or 72)),
            head_dim=int(raw.get("head_dim", 256)),
            hidden_dim=int(raw.get("hidden_dim", 12288)),
            n_heads=int(raw.get("n_heads", 16)),
            n_kv_heads=int(raw.get("n_kv_heads", 1)),
            vocab_size=int(raw.get("vocab_size", 262144)),
            norm_eps=float(raw.get("norm_eps", 1e-5)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 1048576)),
            hybrid_layer_pattern=str(raw.get("hybrid_layer_pattern", "")),
            squared_relu_tanh_clamp_scale=float(raw.get("squared_relu_tanh_clamp_scale", 16.0)),
            unemb_logits_in_fp32=bool(raw.get("unemb_logits_in_fp32", True)),
            num_residual_streams=int(res.get("num_residuals", 3)),
            wide_residual_max_forget=float(ret.get("max_forget", 0.1)),
            gdp_n_qk_heads=int(gdp.get("n_qk_heads", 24)),
            gdp_n_v_heads=int(gdp.get("n_v_heads", 24)),
            gdp_qk_head_dim=int(gdp.get("qk_head_dim", 128)),
            gdp_v_head_dim=int(gdp.get("v_head_dim", 64)),
            gdp_conv_kernel_size=int(gdp.get("conv_kernel_size", 4)),
            gdp_num_householder=int(gdp.get("num_householder", 3)),
            gdp_decay_lower_bound=float(lb) if lb is not None else None,
            dsa_topk=int(dsa.get("topk", 2048)),
            dsa_n_heads=int(dsa.get("n_heads", 4)),
            dsa_head_dim=int(dsa.get("head_dim", 128)),
            dsa_norm_eps=float(dsa.get("norm_eps", 1e-6)),
            dsa_sharing=sharing,
            num_experts=int(moe.get("num_experts", 512)),
            num_experts_per_tok=int(moe.get("num_experts_per_tok", 10)),
            routed_scale=float(moe.get("routed_scale", 3.16)),
            expert_hidden_dim=int(moe.get("expert_hidden_dim", 4096)),
            num_shared_experts=int(moe.get("num_shared_experts", 1)),
            expert_latent_dim=int(moe.get("expert_latent_dim", 768)),
            use_load_balancing_bias=bool(moe.get("use_load_balancing_bias", True)),
            router_bias_space=str(moe.get("router_bias_space", "score")),
        )


# ---------------------------------------------------------------------------
# Norms, activations, and 3-stream Wide Residual primitives
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv * self.weight.float()).to(self.weight.dtype)


class WideResidualReadout(nn.Module):
    """Weighted sigmoid-mixed read across `S` wide residual streams `[B, T, S, H]` -> `[B, T, H]`."""

    def __init__(self, num_streams: int, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.read_logit = nn.Parameter(torch.zeros(num_streams, dtype=dtype), requires_grad=False)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        # Match Mistral's `_fused_wide_read_rms_norm_kernel`: sigmoid in FP32, rounded to stream dtype.
        factor = torch.sigmoid(self.read_logit.float()).to(streams.dtype).float()
        mix = (streams.float() * factor.view(1, 1, -1, 1)).sum(dim=-2)
        return mix.to(streams.dtype)


class WideResidualConnection(nn.Module):
    """Read/write wide-residual stream connector matching Mistral Large 5."""

    def __init__(self, num_streams: int, max_forget: float, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.max_forget = float(max_forget)
        self.read_logit = nn.Parameter(torch.zeros(num_streams, dtype=dtype), requires_grad=False)
        self.write_logit = nn.Parameter(torch.zeros(num_streams, dtype=dtype), requires_grad=False)
        self.retention_logit = nn.Parameter(torch.zeros(num_streams, dtype=dtype), requires_grad=False)

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        factor = torch.sigmoid(self.read_logit.float()).to(streams.dtype).float()
        return (streams.float() * factor.view(1, 1, -1, 1)).sum(dim=-2).to(streams.dtype)

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        write_w = (torch.sigmoid(self.write_logit.float()) * 2.0).view(1, 1, -1, 1)
        retention = (1.0 - self.max_forget * torch.sigmoid(-self.retention_logit.float())).view(1, 1, -1, 1)
        out = streams.float() * retention + update.float().unsqueeze(-2) * write_w
        return out.to(streams.dtype)


def clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """Mistral 5 tanh-clamped squared ReLU: `relu(scale * tanh(x / scale))^2`."""
    clamped = (clamp_scale * torch.tanh(x.float() / clamp_scale)).to(x.dtype)
    return F.relu(clamped).square()


def _clamped_relu2_bwd(dact: torch.Tensor, u: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    uf = u.float()
    t = torch.tanh(uf / clamp_scale)
    c = clamp_scale * t
    pos = c > 0.0
    # d(c^2)/du = 2 * c * (1 - tanh(u/s)^2) for u > 0, else 0.
    grad = torch.where(pos, 2.0 * c * (1.0 - t * t), torch.zeros_like(c))
    return (dact.float() * grad).to(u.dtype)


# ---------------------------------------------------------------------------
# Gated DeltaProduct (GDP) linear-attention sublayer
# ---------------------------------------------------------------------------

def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _gated_delta_rule_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Exact differentiable Gated Delta Rule over `[B, S, H, Dk]` / `[B, S, H, Dv]`.

    Matches FLA `chunk_gated_delta_rule(..., use_qk_l2norm_in_kernel=True)` step-for-step:
      S_t = S_{t-1} * exp(g_t)
      v_delta = (v_t - S_t @ k_t) * beta_t
      S_t = S_t + v_delta ⊗ k_t
      o_t = S_t @ (q_t * Dk^-0.5)
    """
    bsz, steps, n_heads, dk = q.shape
    dv = v.shape[-1]
    scale = dk ** -0.5
    qf = _l2norm(q).float() * scale
    kf = _l2norm(k).float()
    vf = v.float()
    gf = torch.exp(g.float())  # [B, S, H]
    bf = beta.float()  # [B, S, H]

    state = qf.new_zeros((bsz, n_heads, dv, dk))
    outs: list[torch.Tensor] = []
    for t in range(steps):
        qt = qf[:, t]  # [B, H, Dk]
        kt = kf[:, t]  # [B, H, Dk]
        vt = vf[:, t]  # [B, H, Dv]
        gt = gf[:, t].unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
        bt = bf[:, t].unsqueeze(-1)  # [B, H, 1]

        state = state * gt
        pred = torch.einsum("bhvk,bhk->bhv", state, kt)
        delta = (vt - pred) * bt
        state = state + torch.einsum("bhv,bhk->bhvk", delta, kt)
        ot = torch.einsum("bhvk,bhk->bhv", state, qt)
        outs.append(ot)
    return torch.stack(outs, dim=1).to(v.dtype)


def _gated_delta_rule_chunked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact differentiable chunked WY Gated Delta Rule (`[B, S, H, Dk]` / `[B, S, H, Dv]`).

    Mathematically identical to `_gated_delta_rule_recurrent` (max diff ~1 BF16 ULP on forward
    and analytical gradients) while replacing the O(S) Python token loop with batched cuBLAS
    triangular solves and O(S / chunk_size) chunk updates (~30-60x faster on long sequences).
    """
    bsz, steps, n_heads, dk = q.shape
    dv = v.shape[-1]
    scale = dk ** -0.5
    qf = (_l2norm(q).float() * scale).transpose(1, 2)  # [B, H, S, Dk]
    kf = _l2norm(k).float().transpose(1, 2)            # [B, H, S, Dk]
    vf = v.float().transpose(1, 2)                     # [B, H, S, Dv]
    gf = g.float().transpose(1, 2)                     # [B, H, S]
    bf = beta.float().transpose(1, 2)                  # [B, H, S]

    c_eff = min(chunk_size, max(1, steps))
    pad = (-steps) % c_eff
    if pad:
        qf = F.pad(qf, (0, 0, 0, pad))
        kf = F.pad(kf, (0, 0, 0, pad))
        vf = F.pad(vf, (0, 0, 0, pad))
        gf = F.pad(gf, (0, pad))
        bf = F.pad(bf, (0, pad))

    n_chunks = (steps + pad) // c_eff
    qc = qf.view(bsz, n_heads, n_chunks, c_eff, dk)
    kc = kf.view(bsz, n_heads, n_chunks, c_eff, dk)
    vc = vf.view(bsz, n_heads, n_chunks, c_eff, dv)
    gc = gf.view(bsz, n_heads, n_chunks, c_eff)
    bc = bf.view(bsz, n_heads, n_chunks, c_eff)

    g_cum = gc.cumsum(dim=-1)  # [B, H, N, C]
    tril_mask = torch.tril(torch.ones((c_eff, c_eff), dtype=torch.bool, device=q.device))
    strict_tril = torch.tril(torch.ones((c_eff, c_eff), dtype=torch.bool, device=q.device), diagonal=-1)

    g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
    decay_causal = torch.exp(g_diff.masked_fill(~tril_mask, 0.0)) * tril_mask
    decay_strict = decay_causal * strict_tril

    k_beta = kc * bc.unsqueeze(-1)
    v_beta = vc * bc.unsqueeze(-1)

    eye = torch.eye(c_eff, dtype=torch.float32, device=q.device)
    m_mat = eye + torch.matmul(k_beta, kc.transpose(-1, -2)) * decay_strict

    rhs = torch.cat([k_beta * torch.exp(g_cum).unsqueeze(-1), v_beta], dim=-1)
    sol = torch.linalg.solve_triangular(m_mat, rhs, upper=False, unitriangular=True)
    w_mat, u0 = sol.split([dk, dv], dim=-1)

    attn_intra = torch.matmul(qc, kc.transpose(-1, -2)) * decay_causal
    q_decay = qc * torch.exp(g_cum).unsqueeze(-1)
    g_end = g_cum[..., -1]
    k_end_decay = kc * torch.exp(g_end.unsqueeze(-1) - g_cum).unsqueeze(-1)
    state_decay = torch.exp(g_end).unsqueeze(-1).unsqueeze(-1)

    state = qf.new_zeros((bsz, n_heads, dk, dv))
    out_chunks: list[torch.Tensor] = []
    for i in range(n_chunks):
        u_i = u0[:, :, i] - torch.matmul(w_mat[:, :, i], state)
        o_i = torch.matmul(q_decay[:, :, i], state) + torch.matmul(attn_intra[:, :, i], u_i)
        out_chunks.append(o_i)
        state = state * state_decay[:, :, i] + torch.matmul(k_end_decay[:, :, i].transpose(-1, -2), u_i)

    out = torch.cat(out_chunks, dim=2)[:, :, :steps, :].transpose(1, 2)
    return out.to(v.dtype)


class NemoChonkGDPAttention(nn.Module):
    """Gated DeltaProduct (GDP) linear-attention sublayer (`layers.{i}.attention.*`).

    Exposes `wq`, `wk`, `wv`, `wo` as trainable attention `nn.Linear`s and `wo_gate`
    (frozen via `targets.GATE_LEAF_NAMES`), plus `w_decay`, `w_beta`, depthwise conv1d
    weights, `A_log`, `dt_bias`, and `o_norm` (`RMSNormGated` with `norm_before_gate=False`).
    """

    def __init__(self, cfg: NemoChonkConfig, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.n_qk_heads = cfg.gdp_n_qk_heads
        self.n_v_heads = cfg.gdp_n_v_heads
        self.qk_head_dim = cfg.gdp_qk_head_dim
        self.v_head_dim = cfg.gdp_v_head_dim
        self.num_householder = cfg.gdp_num_householder
        self.conv_kernel_size = cfg.gdp_conv_kernel_size
        self.decay_lower_bound = cfg.gdp_decay_lower_bound
        self.rms_norm_eps = cfg.norm_eps

        q_dim = self.n_qk_heads * self.qk_head_dim
        k_dim = q_dim * self.num_householder
        v_dim = self.n_v_heads * self.v_head_dim * self.num_householder
        out_dim = self.n_v_heads * self.v_head_dim

        self.wq = nn.Linear(cfg.dim, q_dim, bias=False, dtype=dtype)
        self.wk = nn.Linear(cfg.dim, k_dim, bias=False, dtype=dtype)
        self.wv = nn.Linear(cfg.dim, v_dim, bias=False, dtype=dtype)
        self.wo_gate = nn.Linear(cfg.dim, out_dim, bias=False, dtype=dtype)
        self.wo = nn.Linear(out_dim, cfg.dim, bias=False, dtype=dtype)

        self.w_decay = nn.Linear(cfg.dim, self.n_v_heads, bias=False, dtype=dtype)
        self.w_beta = nn.Linear(cfg.dim, self.n_v_heads * self.num_householder, bias=False, dtype=dtype)

        self.q_conv1d_weight = nn.Parameter(torch.empty(q_dim, self.conv_kernel_size, dtype=dtype), requires_grad=False)
        self.k_conv1d_weight = nn.Parameter(torch.empty(k_dim, self.conv_kernel_size, dtype=dtype), requires_grad=False)
        self.v_conv1d_weight = nn.Parameter(torch.empty(v_dim, self.conv_kernel_size, dtype=dtype), requires_grad=False)

        self.A_log = nn.Parameter(torch.zeros(self.n_v_heads, dtype=dtype), requires_grad=False)
        self.dt_bias = nn.Parameter(torch.zeros(self.n_v_heads, dtype=dtype), requires_grad=False)
        self.o_norm_weight = nn.Parameter(torch.ones(out_dim, dtype=dtype), requires_grad=False)

    def _causal_conv_silu(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C], weight: [C, K]
        _, seqlen, ch = x.shape
        conv_dt = x.dtype if x.is_cuda else torch.float32
        xt = x.to(conv_dt).transpose(1, 2)  # [B, C, T]
        w = weight.to(conv_dt).unsqueeze(1)  # [C, 1, K]
        y = F.conv1d(xt, w, bias=None, padding=self.conv_kernel_size - 1, groups=ch)[..., :seqlen]
        return F.silu(y.transpose(1, 2)).to(x.dtype)

    def _rms_norm_gated_post(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        # Mistral GDP uses `RMSNormGated(group_size=v_head_dim, norm_before_gate=False, activation="silu")`:
        # multiply by silu(gate) first, then RMSNorm per value head group.
        gated = x.float() * F.silu(gate.float())
        bsz, seqlen, _ = gated.shape
        g = gated.view(bsz, seqlen, self.n_v_heads, self.v_head_dim)
        inv = torch.rsqrt(g.pow(2).mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        w = self.o_norm_weight.float().view(1, 1, self.n_v_heads, self.v_head_dim)
        return (g * inv * w).reshape(bsz, seqlen, -1).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self._causal_conv_silu(self.wq(x), self.q_conv1d_weight)
        k = self._causal_conv_silu(self.wk(x), self.k_conv1d_weight)
        v = self._causal_conv_silu(self.wv(x), self.v_conv1d_weight)
        gate = self.wo_gate(x)

        decay_logits = self.w_decay(x).float()
        beta_logits = self.w_beta(x).float()

        g_tok = -torch.exp(self.A_log.float()) * F.softplus(decay_logits + self.dt_bias.float())
        if self.decay_lower_bound is not None:
            g_tok = g_tok.clamp_min(self.decay_lower_bound)
        beta_tok = torch.sigmoid(beta_logits).view(bsz, seqlen, self.n_v_heads, self.num_householder)

        p = self.num_householder
        q = q.view(bsz, seqlen, self.n_qk_heads, self.qk_head_dim)
        k = k.view(bsz, seqlen, self.n_qk_heads, p, self.qk_head_dim)
        v = v.view(bsz, seqlen, self.n_v_heads, p, self.v_head_dim)
        if self.n_qk_heads != self.n_v_heads:
            rep = self.n_v_heads // self.n_qk_heads
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)

        # Expand `p` Householder updates per token into `seqlen * p` steps:
        # only step 0 applies token decay `g_tok`; only step `p-1` reads with `q`.
        exp_q = q.new_zeros((bsz, seqlen, p, self.n_v_heads, self.qk_head_dim))
        exp_q[:, :, -1] = q
        exp_g = g_tok.new_zeros((bsz, seqlen, p, self.n_v_heads))
        exp_g[:, :, 0] = g_tok
        exp_k = k.permute(0, 1, 3, 2, 4).reshape(bsz, seqlen * p, self.n_v_heads, self.qk_head_dim)
        exp_v = v.permute(0, 1, 3, 2, 4).reshape(bsz, seqlen * p, self.n_v_heads, self.v_head_dim)
        exp_beta = beta_tok.permute(0, 1, 3, 2).reshape(bsz, seqlen * p, self.n_v_heads)

        out_steps = _gated_delta_rule_chunked(
            exp_q.reshape(bsz, seqlen * p, self.n_v_heads, self.qk_head_dim),
            exp_k,
            exp_v,
            exp_g.reshape(bsz, seqlen * p, self.n_v_heads),
            exp_beta,
        )
        out = out_steps.view(bsz, seqlen, p, self.n_v_heads, self.v_head_dim)[:, :, -1]
        out = out.reshape(bsz, seqlen, self.n_v_heads * self.v_head_dim)
        return self.wo(self._rms_norm_gated_post(out, gate))


# ---------------------------------------------------------------------------
# Sparse MQA + DSA lightning indexer sublayer
# ---------------------------------------------------------------------------

class NemoChonkIndexer(nn.Module):
    """DSA lightning indexer (NoPE). Named `indexer` so `targets.EXCLUDED_SEGMENTS` freezes it."""

    def __init__(self, cfg: NemoChonkConfig, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.n_heads = cfg.dsa_n_heads
        self.head_dim = cfg.dsa_head_dim
        self.topk = cfg.dsa_topk
        self.weights_scale = (self.head_dim ** -0.5) * (self.n_heads ** -0.5)

        self.q_input_norm = nn.LayerNorm(cfg.dim, eps=cfg.dsa_norm_eps, dtype=dtype)
        self.wq_b = nn.Linear(cfg.dim, self.n_heads * self.head_dim, bias=False, dtype=dtype)
        self.wk = nn.Linear(cfg.dim, self.head_dim, bias=False, dtype=dtype)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=cfg.dsa_norm_eps, dtype=dtype)
        self.weights_proj = nn.Linear(cfg.dim, self.n_heads, bias=False, dtype=dtype)

    @torch.no_grad()
    def topk_indices(self, x: torch.Tensor) -> torch.Tensor:
        """Return causal top-k key indices `[B, T, min(T, topk)]`."""
        bsz, seqlen, _ = x.shape
        q = self.wq_b(self.q_input_norm(x)).view(bsz, seqlen, self.n_heads, self.head_dim).float()
        k = self.k_norm(self.wk(x)).float()  # [B, T, D]
        w = self.weights_proj(x).float() * self.weights_scale  # [B, T, H]
        # scores[b, t, s] = sum_h w[b, t, h] * relu(q[b, t, h] · k[b, s])
        dots = torch.einsum("bthd,bsd->bths", q, k)
        scores = (F.relu(dots) * w.unsqueeze(-1)).sum(dim=2)  # [B, T, T]
        causal = torch.triu(torch.ones((seqlen, seqlen), dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0), float("-inf"))
        k_eff = min(self.topk, seqlen)
        return torch.topk(scores, k=k_eff, dim=-1).indices


class NemoChonkSparseMQAAttention(nn.Module):
    """Sparse MQA full-attention sublayer (NoPE, `layers.{i}.attention.*`)."""

    def __init__(self, cfg: NemoChonkConfig, *, has_indexer: bool = True, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.topk = cfg.dsa_topk
        self.scaling = self.head_dim ** -0.5

        self.wq = nn.Linear(cfg.dim, self.n_heads * self.head_dim, bias=False, dtype=dtype)
        self.wk = nn.Linear(cfg.dim, self.n_kv_heads * self.head_dim, bias=False, dtype=dtype)
        self.wv = nn.Linear(cfg.dim, self.n_kv_heads * self.head_dim, bias=False, dtype=dtype)
        self.wo = nn.Linear(self.n_heads * self.head_dim, cfg.dim, bias=False, dtype=dtype)
        self.indexer = NemoChonkIndexer(cfg, dtype=dtype) if has_indexer else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.wq(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        if self.indexer is None or seqlen <= self.topk:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling)
        else:
            idx = self.indexer.topk_indices(x)  # [B, T, topk]
            # Build exact causal sparse mask over the selected top-k positions.
            mask = torch.full((bsz, 1, seqlen, seqlen), float("-inf"), dtype=q.dtype, device=q.device)
            src = torch.zeros_like(idx, dtype=q.dtype).unsqueeze(1)
            mask.scatter_(-1, idx.unsqueeze(1), src)
            causal = torch.triu(torch.ones((seqlen, seqlen), dtype=torch.bool, device=q.device), diagonal=1)
            mask = mask.masked_fill(causal.view(1, 1, seqlen, seqlen), float("-inf"))
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False, scale=self.scaling)

        out = out.transpose(1, 2).reshape(bsz, seqlen, self.n_heads * self.head_dim)
        return self.wo(out)


# ---------------------------------------------------------------------------
# Dense FFN & Frozen MXFP4 Latent Shortcut MoE
# ---------------------------------------------------------------------------

class NemoChonkDenseFFN(nn.Module):
    """Non-gated Clamped ReLU² FFN (`w1`, `w2`)."""

    def __init__(self, in_dim: int, hidden_dim: int, clamp_scale: float, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.clamp_scale = float(clamp_scale)
        self.w1 = nn.Linear(in_dim, hidden_dim, bias=False, dtype=dtype)
        self.w2 = nn.Linear(hidden_dim, in_dim, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(clamped_relu2(self.w1(x), self.clamp_scale))


class NemoChonkLatentMoE(nn.Module):
    """Shortcut latent MoE with 512 frozen MXFP4 routed experts + 1 BF16 shared expert."""

    def __init__(self, cfg: NemoChonkConfig, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        self.routed_scale = cfg.routed_scale
        self.router_bias_space = cfg.router_bias_space
        self.clamp_scale = cfg.squared_relu_tanh_clamp_scale
        clamp_scale = float(cfg.squared_relu_tanh_clamp_scale)
        self._moe_spec = quant_moe.TwoProjMoESpec(
            act_fwd=lambda u: clamped_relu2(u, clamp_scale),
            act_bwd=lambda dact, u: _clamped_relu2_bwd(dact, u, clamp_scale),
            strict_quant=True,
        )

        self.shortcut_moe_reader = WideResidualReadout(cfg.num_residual_streams, dtype=dtype)
        self.shortcut_moe_pre_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps, dtype=dtype)
        self.gate = nn.Linear(cfg.dim, cfg.num_experts, bias=False, dtype=dtype)
        self.router_biases = (
            nn.Parameter(torch.zeros(cfg.num_experts, dtype=torch.float32), requires_grad=False)
            if cfg.use_load_balancing_bias
            else None
        )
        self.routed_expert_down_proj = nn.Linear(cfg.dim, cfg.expert_latent_dim, bias=False, dtype=dtype)
        self.routed_expert_norm = RMSNorm(cfg.expert_latent_dim, eps=cfg.norm_eps, dtype=dtype)
        self.routed_expert_up_proj = nn.Linear(cfg.expert_latent_dim, cfg.dim, bias=False, dtype=dtype)
        self.shared_experts = NemoChonkDenseFFN(
            cfg.dim, cfg.expert_hidden_dim * cfg.num_shared_experts, cfg.squared_relu_tanh_clamp_scale, dtype=dtype,
        )

        # Populated on target device during `load_quantized_for_training`:
        # w1_packed: [E0, width0, expert_latent_dim // 2] uint8
        # w1_scale:  [E0, width0, expert_latent_dim // 32] uint8
        # w2_packed: [E0, expert_latent_dim, width0 // 2] uint8
        # w2_scale:  [E0, expert_latent_dim, width0 // 32] uint8
        # Optional second bucket when exact-zero dead-neuron compaction uses a 2-bucket split:
        # w{1,2}_{packed,scale}_hi + expert_bucket[E] (0 or 1) + expert_slot[E] (0..E_b-1).
        self.register_buffer("w1_packed", None, persistent=False)
        self.register_buffer("w1_scale", None, persistent=False)
        self.register_buffer("w2_packed", None, persistent=False)
        self.register_buffer("w2_scale", None, persistent=False)
        self.register_buffer("w1_packed_hi", None, persistent=False)
        self.register_buffer("w1_scale_hi", None, persistent=False)
        self.register_buffer("w2_packed_hi", None, persistent=False)
        self.register_buffer("w2_scale_hi", None, persistent=False)
        self.register_buffer("expert_bucket", None, persistent=False)
        self.register_buffer("expert_slot", None, persistent=False)

    def read_shortcut(self, streams: torch.Tensor) -> torch.Tensor:
        return self.shortcut_moe_pre_norm(self.shortcut_moe_reader(streams))

    def forward(self, ffn_input: torch.Tensor, shortcut: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = ffn_input.shape
        sc_flat = shortcut.reshape(-1, dim)
        logits = F.linear(sc_flat.float(), self.gate.weight.float())
        scores = torch.sigmoid(logits)
        if self.router_biases is not None:
            bias = self.router_biases.float()
            keys = (logits + bias) if self.router_bias_space == "logit" else (scores + bias)
        else:
            keys = scores
        topk_ids = torch.topk(keys, k=self.top_k, dim=-1).indices
        topk_w = scores.gather(1, topk_ids)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)) * self.routed_scale

        routed_in = self.routed_expert_down_proj(sc_flat)
        if self.expert_bucket is None:
            routed = quant_moe.run_frozen_two_proj_moe(
                routed_in, topk_ids, topk_w,
                self.w1_packed, self.w1_scale, None,
                self.w2_packed, self.w2_scale, None,
                self.w1_packed.shape[0], self._moe_spec,
            )
        else:
            b = self.expert_bucket[topk_ids]
            slot = self.expert_slot[topk_ids]
            n_lo = int(self.w1_packed.shape[0])
            n_hi = int(self.w1_packed_hi.shape[0])
            ids_lo = torch.where(b == 0, slot, torch.full_like(slot, n_lo))
            ids_hi = torch.where(b == 1, slot, torch.full_like(slot, n_hi))
            r_lo = quant_moe.run_frozen_two_proj_moe(
                routed_in, ids_lo, topk_w,
                self.w1_packed, self.w1_scale, None,
                self.w2_packed, self.w2_scale, None,
                n_lo, self._moe_spec,
            )
            r_hi = quant_moe.run_frozen_two_proj_moe(
                routed_in, ids_hi, topk_w,
                self.w1_packed_hi, self.w1_scale_hi, None,
                self.w2_packed_hi, self.w2_scale_hi, None,
                n_hi, self._moe_spec,
            )
            routed = r_lo + r_hi
        routed = self.routed_expert_up_proj(self.routed_expert_norm(routed)).view(bsz, seqlen, dim)
        shared = self.shared_experts(ffn_input)
        return routed + shared


# ---------------------------------------------------------------------------
# Sublayer containers & top-level training model
# ---------------------------------------------------------------------------

class NemoChonkSublayerHolder(nn.Module):
    """Holds all tensors belonging to one checkpoint sublayer index `layers.{idx}.*`.

    Keeping the exact checkpoint sublayer index in `model.layers[str(idx)]` makes every
    attention linear's dotted module name (`layers.{idx}.attention.{wq,wk,wv,wo,wo_gate}`)
    match the consolidated safetensors checkpoint key 1-to-1 with zero translation.
    """

    def __init__(self) -> None:
        super().__init__()
        self.attention_norm: RMSNorm | None = None
        self.attention_connection: WideResidualConnection | None = None
        self.attention: NemoChonkGDPAttention | NemoChonkSparseMQAAttention | None = None
        self.ffn_norm: RMSNorm | None = None
        self.ffn_connection: WideResidualConnection | None = None
        self.ffn: NemoChonkDenseFFN | None = None
        self.moe: NemoChonkLatentMoE | None = None


class _FP32LogitsLMHead(nn.Module):
    """BF16-stored unembedding head with FP32 matmul when `unemb_logits_in_fp32=True`."""

    def __init__(self, hidden_size: int, vocab_size: int, unemb_fp32: bool = True, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.unemb_fp32 = bool(unemb_fp32)
        self.weight = nn.Parameter(torch.empty((vocab_size, hidden_size), dtype=dtype), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.unemb_fp32:
            return F.linear(x.float(), self.weight.float())
        return F.linear(x.to(self.weight.dtype), self.weight)


class NemoChonkModelForTraining(nn.Module):
    """Full Mistral 5 / NemoChonk text model for frozen-expert LoRA training."""

    def __init__(self, cfg: NemoChonkConfig, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.config = cfg
        self.dtype = dtype
        self.blocks = parse_hybrid_layer_pattern(cfg.hybrid_layer_pattern)
        self._grad_ckpt = False
        self._grad_ckpt_kwargs: dict[str, Any] = {"use_reentrant": False}

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.dim, dtype=dtype)
        self.embed_tokens.weight.requires_grad_(False)

        self.layers = nn.ModuleDict()
        for blk in self.blocks:
            m_idx = blk["mixer_idx"]
            m_key = str(m_idx)
            holder = NemoChonkSublayerHolder()
            holder.attention_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps, dtype=dtype)
            holder.attention_connection = WideResidualConnection(
                cfg.num_residual_streams, cfg.wide_residual_max_forget, dtype=dtype,
            )
            if blk["mixer_type"] == "linear_attention":
                holder.attention = NemoChonkGDPAttention(cfg, dtype=dtype)
            else:
                has_idx = True
                if cfg.dsa_sharing and m_idx < len(cfg.dsa_sharing):
                    has_idx = cfg.dsa_sharing[m_idx] == "full"
                holder.attention = NemoChonkSparseMQAAttention(cfg, has_indexer=has_idx, dtype=dtype)

            if blk["ffn_type"] == "moe":
                holder.ffn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps, dtype=dtype)
                holder.ffn_connection = WideResidualConnection(
                    cfg.num_residual_streams, cfg.wide_residual_max_forget, dtype=dtype,
                )
                holder.moe = NemoChonkLatentMoE(cfg, dtype=dtype)
            self.layers[m_key] = holder

            if blk["ffn_type"] == "dense":
                f_idx = blk["ffn_idx"]
                f_holder = NemoChonkSublayerHolder()
                f_holder.ffn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps, dtype=dtype)
                f_holder.ffn_connection = WideResidualConnection(
                    cfg.num_residual_streams, cfg.wide_residual_max_forget, dtype=dtype,
                )
                f_holder.ffn = NemoChonkDenseFFN(
                    cfg.dim, cfg.hidden_dim, cfg.squared_relu_tanh_clamp_scale, dtype=dtype,
                )
                self.layers[str(f_idx)] = f_holder

        self.wide_residual_readout = WideResidualReadout(cfg.num_residual_streams, dtype=dtype)
        self.norm = RMSNorm(cfg.dim, eps=cfg.norm_eps, dtype=dtype)
        self.lm_head = _FP32LogitsLMHead(cfg.dim, cfg.vocab_size, unemb_fp32=cfg.unemb_logits_in_fp32, dtype=dtype)

        # Freeze all base weights; `targets.attach_attention_lora` attaches trainable FP32 LoRA.
        for p in self.parameters():
            p.requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return self.embed_tokens.weight.device

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict | None = None) -> None:
        self._grad_ckpt = True
        self._grad_ckpt_kwargs = dict(gradient_checkpointing_kwargs or {"use_reentrant": False})

    def gradient_checkpointing_disable(self) -> None:
        self._grad_ckpt = False

    def enable_input_require_grads(self) -> None:
        def _make_grads(_module, _inp, output):
            if isinstance(output, torch.Tensor) and not output.requires_grad:
                output.requires_grad_(True)
        self.embed_tokens.register_forward_hook(_make_grads)

    def _run_block(self, blk: dict[str, Any], streams: torch.Tensor) -> torch.Tensor:
        m_holder: NemoChonkSublayerHolder = self.layers[str(blk["mixer_idx"])]  # type: ignore[assignment]
        dev = m_holder.attention_norm.weight.device  # type: ignore[union-attr]
        if streams.device != dev:
            streams = streams.to(dev)

        # Shortcut MoE reads pre-attention residual streams at block entry (matches vLLM `model.py`).
        shortcut = m_holder.moe.read_shortcut(streams) if m_holder.moe is not None else None

        attn_in = m_holder.attention_norm(m_holder.attention_connection.read(streams))  # type: ignore[misc,union-attr]
        attn_out = m_holder.attention(attn_in)  # type: ignore[misc]
        streams = m_holder.attention_connection.write(streams, attn_out)  # type: ignore[union-attr]

        if blk["ffn_type"] == "moe":
            assert m_holder.moe is not None and shortcut is not None
            ffn_in = m_holder.ffn_norm(m_holder.ffn_connection.read(streams))  # type: ignore[misc,union-attr]
            ffn_out = m_holder.moe(ffn_in, shortcut)
            streams = m_holder.ffn_connection.write(streams, ffn_out)  # type: ignore[union-attr]
        elif blk["ffn_type"] == "dense":
            f_holder: NemoChonkSublayerHolder = self.layers[str(blk["ffn_idx"])]  # type: ignore[assignment]
            f_dev = f_holder.ffn_norm.weight.device  # type: ignore[union-attr]
            if streams.device != f_dev:
                streams = streams.to(f_dev)
            ffn_in = f_holder.ffn_norm(f_holder.ffn_connection.read(streams))  # type: ignore[misc,union-attr]
            ffn_out = f_holder.ffn(ffn_in)  # type: ignore[misc]
            streams = f_holder.ffn_connection.write(streams, ffn_out)  # type: ignore[union-attr]
        return streams

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb_dev = self.embed_tokens.weight.device
        if input_ids.device != emb_dev:
            input_ids = input_ids.to(emb_dev)
        h = self.embed_tokens(input_ids)  # [B, T, H]
        # Repeat across `num_residual_streams` wide streams: [B, T, S, H]
        streams = h.unsqueeze(-2).expand(-1, -1, self.config.num_residual_streams, -1).contiguous()
        for blk in self.blocks:
            if self._grad_ckpt and torch.is_grad_enabled():
                streams = _grad_checkpoint(self._run_block, blk, streams, **self._grad_ckpt_kwargs)
            else:
                streams = self._run_block(blk, streams)
        norm_dev = self.norm.weight.device
        if streams.device != norm_dev:
            streams = streams.to(norm_dev)
        return self.norm(self.wide_residual_readout(streams))

    def _backbone_view(self):
        parent = self

        class _View:
            def __call__(self, input_ids: torch.Tensor, **_kw):
                return SimpleNamespace(last_hidden_state=parent.forward_hidden(input_ids))

        return _View()

    def forward(
        self,
        input_ids: torch.Tensor,
        use_cache: bool = False,
        logits_to_keep: int | torch.Tensor | None = None,
        **_kwargs,
    ):
        _ = use_cache
        h = self.forward_hidden(input_ids)
        if logits_to_keep is not None:
            if isinstance(logits_to_keep, int):
                h = h[:, :0, :] if logits_to_keep == 0 else h[:, -logits_to_keep:, :]
            else:
                idx = logits_to_keep.to(device=h.device, dtype=torch.long)
                h = h.index_select(1, idx)
        head_dev = self.lm_head.weight.device
        if h.device != head_dev:
            h = h.to(head_dev)
        return SimpleNamespace(logits=self.lm_head(h))


# ---------------------------------------------------------------------------
# Checkpoint detection & parallel shard loader
# ---------------------------------------------------------------------------

def is_quantized_release(model_path: str) -> bool:
    """Whether `model_path` is a local Mistral 5 / NemoChonk native checkpoint (`params.json`)."""
    p = Path(model_path)
    params_p = p / "params.json"
    if not params_p.is_file():
        return False
    try:
        raw = json.loads(params_p.read_text())
    except Exception:
        return False
    if not (isinstance(raw, dict) and raw.get("hybrid_layer_pattern") and raw.get("gdp")):
        return False
    return (
        (p / "consolidated.safetensors.index.json").is_file()
        or (p / "model.safetensors.index.json").is_file()
        or any(p.glob("*.safetensors"))
    )


def _assign_sublayer_tensor(
    model: NemoChonkModelForTraining,
    key: str,
    tensor: torch.Tensor,
    dev: torch.device,
    dtype: torch.dtype,
) -> bool:
    """Assign one non-expert checkpoint tensor onto `model` at `dev`. Returns True if consumed."""
    if key.endswith(".qscale_weight"):
        # BF16 weights are stored directly alongside FP32 `qscale_weight`; training runs BF16 directly
        # and `targets.merge_adapters_to_release` recomputes valid UE8M0 `qscale_weight` on merge.
        return True
    if key == "tok_embeddings.weight":
        model.embed_tokens.weight = nn.Parameter(tensor.to(device=dev, dtype=dtype), requires_grad=False)
        return True
    if key == "norm.weight":
        model.norm.weight = nn.Parameter(tensor.to(device=dev, dtype=dtype), requires_grad=False)
        return True
    if key == "output.weight":
        model.lm_head.weight = nn.Parameter(tensor.to(device=dev, dtype=dtype), requires_grad=False)
        return True
    if key == "wide_residual_readout.read_logit":
        model.wide_residual_readout.read_logit = nn.Parameter(tensor.to(device=dev, dtype=dtype), requires_grad=False)
        return True

    if not key.startswith("layers."):
        return False
    parts = key.split(".", 2)
    if len(parts) < 3 or parts[1] not in model.layers:
        return False
    holder: NemoChonkSublayerHolder = model.layers[parts[1]]  # type: ignore[assignment]
    rest = parts[2]
    t = tensor.to(device=dev, dtype=torch.float32 if rest == "router_biases" else dtype)

    # Attention norms & wide-residual connections
    if rest == "attention_norm.weight":
        holder.attention_norm.weight = nn.Parameter(t, requires_grad=False)  # type: ignore[union-attr]
        return True
    if rest == "attention_connection.reader.read_logit":
        holder.attention_connection.read_logit = nn.Parameter(t, requires_grad=False)  # type: ignore[union-attr]
        return True
    if rest == "attention_connection.writer.write_logit":
        holder.attention_connection.write_logit = nn.Parameter(t, requires_grad=False)  # type: ignore[union-attr]
        return True
    if rest == "attention_connection.writer.discount.retention_logit":
        holder.attention_connection.retention_logit = nn.Parameter(t, requires_grad=False)  # type: ignore[union-attr]
        return True

    # FFN norms & wide-residual connections
    if rest == "ffn_norm.weight":
        holder.ffn_norm.weight = nn.Parameter(t, requires_grad=False)  # type: ignore[union-attr]
        return True
    if rest == "ffn_connection.reader.read_logit":
        holder.ffn_connection.read_logit = nn.Parameter(t, requires_grad=False)  # type: ignore[union-attr]
        return True
    if rest == "ffn_connection.writer.write_logit":
        holder.ffn_connection.write_logit = nn.Parameter(t, requires_grad=False)  # type: ignore[union-attr]
        return True
    if rest == "ffn_connection.writer.discount.retention_logit":
        holder.ffn_connection.retention_logit = nn.Parameter(t, requires_grad=False)  # type: ignore[union-attr]
        return True

    # Attention weights (GDP or Sparse MQA)
    if rest.startswith("attention."):
        attn = holder.attention
        assert attn is not None
        sub = rest[len("attention."):]
        if sub == "decay.A_log":
            attn.A_log = nn.Parameter(t, requires_grad=False)  # type: ignore[union-attr]
            return True
        if sub == "decay.dt_bias":
            attn.dt_bias = nn.Parameter(t, requires_grad=False)  # type: ignore[union-attr]
            return True
        if sub == "q_conv1d.weight":
            attn.q_conv1d_weight = nn.Parameter(t, requires_grad=False)  # type: ignore[union-attr]
            return True
        if sub == "k_conv1d.weight":
            attn.k_conv1d_weight = nn.Parameter(t, requires_grad=False)  # type: ignore[union-attr]
            return True
        if sub == "v_conv1d.weight":
            attn.v_conv1d_weight = nn.Parameter(t, requires_grad=False)  # type: ignore[union-attr]
            return True
        if sub == "o_norm.weight":
            attn.o_norm_weight = nn.Parameter(t, requires_grad=False)  # type: ignore[union-attr]
            return True
        if sub.endswith(".weight") and sub[:-7] in ("wq", "wk", "wv", "wo", "wo_gate", "w_decay", "w_beta"):
            getattr(attn, sub[:-7]).weight = nn.Parameter(t, requires_grad=False)
            return True
        if sub.startswith("indexer."):
            idx_mod = getattr(attn, "indexer", None)
            if idx_mod is None:
                return True
            isub = sub[len("indexer."):]
            mod_name, _, leaf = isub.rpartition(".")
            sub_mod = getattr(idx_mod, mod_name)
            setattr(sub_mod, leaf, nn.Parameter(t, requires_grad=False))
            return True
        return False

    # Dense FFN (`layers.{i}.ffn.ffn.w{1,2}.weight`)
    if rest in ("ffn.ffn.w1.weight", "ffn.ffn.w2.weight"):
        assert holder.ffn is not None
        leaf = rest.split(".")[2]
        getattr(holder.ffn, leaf).weight = nn.Parameter(t, requires_grad=False)
        return True

    # Latent shortcut MoE non-expert weights
    moe = holder.moe
    if moe is not None:
        if rest == "shortcut_moe_reader.read_logit":
            moe.shortcut_moe_reader.read_logit = nn.Parameter(t, requires_grad=False)
            return True
        if rest == "shortcut_moe_pre_norm.weight":
            moe.shortcut_moe_pre_norm.weight = nn.Parameter(t, requires_grad=False)
            return True
        if rest == "gate.weight":
            moe.gate.weight = nn.Parameter(t, requires_grad=False)
            return True
        if rest == "router_biases":
            moe.router_biases = nn.Parameter(t, requires_grad=False)
            return True
        if rest == "routed_expert_down_proj.weight":
            moe.routed_expert_down_proj.weight = nn.Parameter(t, requires_grad=False)
            return True
        if rest == "routed_expert_norm.weight":
            moe.routed_expert_norm.weight = nn.Parameter(t, requires_grad=False)
            return True
        if rest == "routed_expert_up_proj.weight":
            moe.routed_expert_up_proj.weight = nn.Parameter(t, requires_grad=False)
            return True
        if rest == "shared_experts.w1.weight":
            moe.shared_experts.w1.weight = nn.Parameter(t, requires_grad=False)
            return True
        if rest == "shared_experts.w2.weight":
            moe.shared_experts.w2.weight = nn.Parameter(t, requires_grad=False)
            return True
    return False


def _choose_devices() -> list[torch.device]:
    """Select target CUDA device(s) or CPU.

    When multiple GPUs are visible with heavily asymmetric VRAM (e.g. 96 GB RTX PRO 6000 +
    32 GB RTX 5090), keep single-GPU placement on the largest GPU if it has >= 72 GiB total
    VRAM (Nano frozen text weights are ~54 GiB), otherwise shard across all visible GPUs.
    """
    if not torch.cuda.is_available():
        return [torch.device("cpu")]
    n = torch.cuda.device_count()
    if n == 1:
        return [torch.device("cuda:0")]
    mems = [torch.cuda.get_device_properties(i).total_memory / (1024 ** 3) for i in range(n)]
    best_idx = max(range(n), key=lambda i: mems[i])
    if mems[best_idx] >= 72.0 and min(mems) < 0.6 * mems[best_idx]:
        return [torch.device(f"cuda:{best_idx}")]
    return [torch.device(f"cuda:{i}") for i in range(n)]


_E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
_E2M1_LUT = torch.cat([_E2M1_POS, -_E2M1_POS])
_E2M1_MID = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)


def _exact_zero_w2_live_indices(w2_packed: torch.Tensor) -> torch.Tensor:
    """Return sorted 1D int64 indices of neurons whose `w2` column has at least one non-zero
    E2M1 nibble. Neurons with all-zero `w2` columns contribute exact 0 to forward & backward."""
    lo_nz = ((w2_packed & 0x07) != 0).any(dim=0)
    hi_nz = (((w2_packed >> 4) & 0x07) != 0).any(dim=0)
    live = torch.empty(w2_packed.shape[1] * 2, dtype=torch.bool)
    live[0::2] = lo_nz
    live[1::2] = hi_nz
    return torch.nonzero(live, as_tuple=False).squeeze(-1)


def _dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize OCP MXFP4 `[M, K//2]` uint8 + `[M, K//32]` E8M0 uint8 into `[M, K]` float32."""
    m, half = packed.shape
    lut = _E2M1_LUT.to(packed.device)
    vals = torch.empty((m, half * 2), dtype=torch.float32, device=packed.device)
    vals[:, 0::2] = lut[(packed & 0x0F).long()]
    vals[:, 1::2] = lut[((packed >> 4) & 0x0F).long()]
    scale_f = torch.pow(2.0, scale.to(torch.float32) - 127.0)
    vals.view(m, scale.shape[1], 32).mul_(scale_f.unsqueeze(-1))
    return vals


def _pack_mxfp4_fp32(vals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack `[M, K]` float32 (`K % 32 == 0`) into OCP MXFP4 (`[M, K//2]`, `[M, K//32]` uint8)."""
    m, k = vals.shape
    blocks = vals.view(m, k // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    nz = amax > 0
    exp = torch.zeros_like(amax, dtype=torch.int32)
    if nz.any():
        exp[nz] = torch.ceil(torch.log2(amax[nz] / 6.0)).to(torch.int32)
    sc_u8 = torch.where(nz, (exp + 127).clamp(0, 254), torch.zeros_like(exp)).to(torch.uint8)
    inv_scale = torch.where(
        nz,
        torch.pow(2.0, -(sc_u8.to(torch.float32) - 127.0)),
        torch.zeros_like(amax),
    )
    scaled = blocks * inv_scale.unsqueeze(-1)
    sign = (scaled < 0).to(torch.uint8) << 3
    mids = _E2M1_MID.to(vals.device)
    mag_code = torch.bucketize(scaled.abs(), mids).to(torch.uint8)  # 0..7
    nib = (sign | mag_code).view(m, k)
    packed = nib[:, 0::2] | (nib[:, 1::2] << 4)
    return packed.contiguous(), sc_u8.contiguous()


def _dequant_pack_mxfp4_w2(
    w2_packed: torch.Tensor,
    w2_scale: torch.Tensor,
    live_idx: torch.Tensor,
    target_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize `w2` (`[lat, inter]`), gather `live_idx` columns, zero-pad to `target_width`
    (multiple of 32), and re-pack into OCP MXFP4 (`[lat, target_width//2]`, `[lat, target_width//32]`)."""
    vals = _dequant_mxfp4(w2_packed, w2_scale)
    lat = vals.shape[0]
    n_live = int(live_idx.numel())
    out_f = torch.zeros((lat, target_width), dtype=torch.float32, device=w2_packed.device)
    if n_live > 0:
        out_f[:, :n_live] = vals[:, live_idx]
    return _pack_mxfp4_fp32(out_f)


def _align_up(n: int, align: int = 64) -> int:
    return max(align, ((n + align - 1) // align) * align)


def _plan_layer_compaction(
    live_counts: list[int],
    orig_width: int,
    *,
    align: int = 64,
) -> dict[str, Any]:
    """Choose optimal lossless compaction plan (`stock`, `1bucket`, or `2bucket`) for a MoE layer
    given each expert's exact count of non-zero `w2` columns."""
    n_exp = len(live_counts)
    stock_cost = n_exp * orig_width
    aligned = [_align_up(c, align) for c in live_counts]
    w_max = min(orig_width, max(aligned, default=orig_width))
    one_cost = n_exp * w_max

    best_w_lo = w_max
    best_two_cost = one_cost
    for cand in sorted(set(aligned)):
        if cand >= w_max:
            continue
        n_lo = sum(1 for a in aligned if a <= cand)
        n_hi = n_exp - n_lo
        if n_lo == 0 or n_hi == 0:
            continue
        c2 = n_lo * cand + n_hi * w_max
        if c2 < best_two_cost:
            best_two_cost = c2
            best_w_lo = cand

    if best_two_cost < 0.92 * one_cost and best_two_cost < 0.95 * stock_cost:
        bucket = [0 if a <= best_w_lo else 1 for a in aligned]
        slot = [0] * n_exp
        c0 = c1 = 0
        for e, b in enumerate(bucket):
            if b == 0:
                slot[e] = c0
                c0 += 1
            else:
                slot[e] = c1
                c1 += 1
        return {
            "mode": "2bucket",
            "w_lo": best_w_lo,
            "w_hi": w_max,
            "n_lo": c0,
            "n_hi": c1,
            "bucket": bucket,
            "slot": slot,
            "saved_frac": 1.0 - best_two_cost / max(1, stock_cost),
        }
    if one_cost < 0.95 * stock_cost:
        return {
            "mode": "1bucket",
            "w_lo": w_max,
            "saved_frac": 1.0 - one_cost / max(1, stock_cost),
        }
    return {"mode": "stock", "w_lo": orig_width, "saved_frac": 0.0}


def load_quantized_for_training(
    model_path: str,
    dtype: torch.dtype = torch.bfloat16,
    *,
    compact_dead_neurons: bool | None = None,
) -> NemoChonkModelForTraining:
    """Load Mistral 5 / NemoChonk for LoRA training with frozen
    packed MXFP4 routed experts and BF16 attention projections.

    When `compact_dead_neurons` is enabled (default `True`, override via
    `SPELLBREAKER_NEMOCHONK_COMPACT_DEAD=0`), scans `w2.weight` for exact-zero neuron columns
    and compacts sparse MoE layers losslessly (0 live neurons dropped) using optimal 1-bucket
    or 2-bucket MXFP4 buffers. On NemoChonk-Flash-422B this saves ~34 GiB of VRAM.
    """
    t0 = time.time()
    rel = Path(model_path)
    raw = json.loads((rel / "params.json").read_text())
    cfg = NemoChonkConfig.from_dict(raw)
    weight_map = targets._shard_index(rel)
    devices = _choose_devices()
    if compact_dead_neurons is None:
        compact_dead_neurons = os.environ.get("SPELLBREAKER_NEMOCHONK_COMPACT_DEAD", "1") != "0"

    with torch.device("meta"):
        model = NemoChonkModelForTraining(cfg, dtype=dtype)

    # Assign each sublayer index to a target device (proportional to block order).
    n_blocks = max(1, len(model.blocks))
    sublayer_dev: dict[int, torch.device] = {}
    moe_layers: list[int] = []
    for blk in model.blocks:
        dev_i = min(len(devices) - 1, (blk["block_idx"] * len(devices)) // n_blocks)
        dev = devices[dev_i]
        sublayer_dev[blk["mixer_idx"]] = dev
        if blk["ffn_idx"] is not None:
            sublayer_dev[blk["ffn_idx"]] = dev
        if blk["ffn_type"] == "moe":
            moe_layers.append(blk["mixer_idx"])

    # Group checkpoint keys by shard, skipping vision and MTP tensors.
    by_shard: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        if k.startswith(_SKIP_PREFIXES):
            continue
        by_shard.setdefault(sh, []).append(k)
    shards = sorted(by_shard)
    max_w = min(4, len(shards)) if shards else 1

    # Detect actual per-layer routed expert widths (supports pre-pruned checkpoints too) and
    # optionally scan `w2.weight` for exact-zero dead neuron columns.
    layer_orig_width: dict[int, int] = {m: cfg.expert_hidden_dim for m in moe_layers}
    live_idx_map: dict[tuple[int, int], torch.Tensor] = {}
    live_counts_by_layer: dict[int, list[int]] = {m: [cfg.expert_hidden_dim] * cfg.num_experts for m in moe_layers}
    scan_lock = threading.Lock()

    if moe_layers:
        def _scan_shard(shard: str) -> None:
            local_widths: dict[int, int] = {}
            local_live: list[tuple[int, int, torch.Tensor]] = []
            with safe_open(str(rel / shard), framework="pt", device="cpu") as sf:
                for k in by_shard[shard]:
                    m = _EXPERT_KEY_RE.match(k)
                    if m is None or m.group(3) != "w2" or m.group(4) != "weight":
                        continue
                    l_idx = int(m.group(1))
                    e_idx = int(m.group(2))
                    if l_idx not in layer_orig_width:
                        continue
                    sl = sf.get_slice(k)
                    orig_w = int(sl.get_shape()[1]) * 2
                    local_widths[l_idx] = orig_w
                    if compact_dead_neurons:
                        t = sf.get_tensor(k)
                        l_ids = _exact_zero_w2_live_indices(t)
                        local_live.append((l_idx, e_idx, l_ids))
            with scan_lock:
                layer_orig_width.update(local_widths)
                for l_idx, e_idx, l_ids in local_live:
                    live_idx_map[(l_idx, e_idx)] = l_ids
                    live_counts_by_layer[l_idx][e_idx] = int(l_ids.numel())

        if max_w > 1:
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                list(pool.map(_scan_shard, shards))
        else:
            for s in shards:
                _scan_shard(s)

    layer_plans: dict[int, dict[str, Any]] = {}
    stock_bytes_total = 0
    alloc_bytes_total = 0
    compacted_layers = 0
    e_total, lat = cfg.num_experts, cfg.expert_latent_dim
    bytes_per_neuron = (lat // 2 + lat // 32) + (lat // 2 + lat // 32)

    for m_idx in moe_layers:
        orig_w = layer_orig_width[m_idx]
        stock_bytes_total += e_total * orig_w * bytes_per_neuron
        plan = (
            _plan_layer_compaction(live_counts_by_layer[m_idx], orig_w, align=64)
            if compact_dead_neurons
            else {"mode": "stock", "w_lo": orig_w, "saved_frac": 0.0}
        )
        layer_plans[m_idx] = plan
        dev = sublayer_dev[m_idx]
        moe = model.layers[str(m_idx)].moe
        assert moe is not None
        if plan["mode"] == "2bucket":
            compacted_layers += 1
            n_lo, w_lo = plan["n_lo"], plan["w_lo"]
            n_hi, w_hi = plan["n_hi"], plan["w_hi"]
            moe.w1_packed = torch.zeros((n_lo, w_lo, lat // 2), dtype=torch.uint8, device=dev)
            moe.w1_scale = torch.zeros((n_lo, w_lo, lat // 32), dtype=torch.uint8, device=dev)
            moe.w2_packed = torch.zeros((n_lo, lat, w_lo // 2), dtype=torch.uint8, device=dev)
            moe.w2_scale = torch.zeros((n_lo, lat, w_lo // 32), dtype=torch.uint8, device=dev)
            moe.w1_packed_hi = torch.zeros((n_hi, w_hi, lat // 2), dtype=torch.uint8, device=dev)
            moe.w1_scale_hi = torch.zeros((n_hi, w_hi, lat // 32), dtype=torch.uint8, device=dev)
            moe.w2_packed_hi = torch.zeros((n_hi, lat, w_hi // 2), dtype=torch.uint8, device=dev)
            moe.w2_scale_hi = torch.zeros((n_hi, lat, w_hi // 32), dtype=torch.uint8, device=dev)
            moe.expert_bucket = torch.tensor(plan["bucket"], dtype=torch.int8, device=dev)
            moe.expert_slot = torch.tensor(plan["slot"], dtype=torch.int32, device=dev)
            alloc_bytes_total += (n_lo * w_lo + n_hi * w_hi) * bytes_per_neuron
        else:
            w_lo = plan["w_lo"]
            if plan["mode"] == "1bucket":
                compacted_layers += 1
                moe.w1_packed = torch.zeros((e_total, w_lo, lat // 2), dtype=torch.uint8, device=dev)
                moe.w1_scale = torch.zeros((e_total, w_lo, lat // 32), dtype=torch.uint8, device=dev)
                moe.w2_packed = torch.zeros((e_total, lat, w_lo // 2), dtype=torch.uint8, device=dev)
                moe.w2_scale = torch.zeros((e_total, lat, w_lo // 32), dtype=torch.uint8, device=dev)
            else:
                moe.w1_packed = torch.empty((e_total, w_lo, lat // 2), dtype=torch.uint8, device=dev)
                moe.w1_scale = torch.empty((e_total, w_lo, lat // 32), dtype=torch.uint8, device=dev)
                moe.w2_packed = torch.empty((e_total, lat, w_lo // 2), dtype=torch.uint8, device=dev)
                moe.w2_scale = torch.empty((e_total, lat, w_lo // 32), dtype=torch.uint8, device=dev)
            alloc_bytes_total += e_total * w_lo * bytes_per_neuron

    # Staging dict for compacted w2 pairs if weight and weight_scale ever span two shards.
    w2_stage: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
    stage_lock = threading.Lock()

    def _copy_compacted_w2(l_idx: int, e_idx: int, w_t: torch.Tensor, s_t: torch.Tensor) -> None:
        plan = layer_plans[l_idx]
        moe = model.layers[str(l_idx)].moe
        assert moe is not None
        l_ids = live_idx_map[(l_idx, e_idx)]
        if plan["mode"] == "2bucket":
            b = plan["bucket"][e_idx]
            slot = plan["slot"][e_idx]
            target_w = plan["w_lo"] if b == 0 else plan["w_hi"]
            p_buf = moe.w2_packed if b == 0 else moe.w2_packed_hi
            s_buf = moe.w2_scale if b == 0 else moe.w2_scale_hi
        else:
            slot = e_idx
            target_w = plan["w_lo"]
            p_buf = moe.w2_packed
            s_buf = moe.w2_scale
        p_new, s_new = _dequant_pack_mxfp4_w2(w_t, s_t, l_ids, target_w)
        p_buf[slot].copy_(p_new, non_blocking=True)
        s_buf[slot].copy_(s_new, non_blocking=True)

    def _load_shard(shard: str) -> int:
        loaded = 0
        with safe_open(str(rel / shard), framework="pt", device="cpu") as sf:
            for k in by_shard[shard]:
                m = _EXPERT_KEY_RE.match(k)
                if m is not None:
                    l_idx = int(m.group(1))
                    e_idx = int(m.group(2))
                    proj = m.group(3)
                    kind = m.group(4)
                    moe = model.layers[str(l_idx)].moe
                    assert moe is not None
                    t = sf.get_tensor(k)
                    if t.dtype != torch.uint8:
                        raise ValueError(f"Expected uint8 MXFP4 tensor for {k}, got {t.dtype}")
                    plan = layer_plans[l_idx]
                    if plan["mode"] == "stock":
                        buf_name = f"{proj}_{'packed' if kind == 'weight' else 'scale'}"
                        getattr(moe, buf_name)[e_idx].copy_(t, non_blocking=True)
                    elif proj == "w1":
                        l_ids = live_idx_map[(l_idx, e_idx)]
                        if plan["mode"] == "2bucket":
                            b = plan["bucket"][e_idx]
                            slot = plan["slot"][e_idx]
                            buf = (
                                (moe.w1_packed if kind == "weight" else moe.w1_scale)
                                if b == 0
                                else (moe.w1_packed_hi if kind == "weight" else moe.w1_scale_hi)
                            )
                        else:
                            slot = e_idx
                            buf = moe.w1_packed if kind == "weight" else moe.w1_scale
                        if l_ids.numel() > 0:
                            buf[slot, : int(l_ids.numel())].copy_(t[l_ids], non_blocking=True)
                    else:
                        pair = None
                        with stage_lock:
                            ent = w2_stage.setdefault((l_idx, e_idx), {})
                            ent[kind] = t
                            if "weight" in ent and "weight_scale" in ent:
                                pair = (ent["weight"], ent["weight_scale"])
                                del w2_stage[(l_idx, e_idx)]
                        if pair is not None:
                            _copy_compacted_w2(l_idx, e_idx, pair[0], pair[1])
                    loaded += 1
                    continue
                if k.startswith("layers."):
                    l_idx = int(k.split(".", 2)[1])
                    dev = sublayer_dev.get(l_idx, devices[0])
                elif k in ("norm.weight", "output.weight", "wide_residual_readout.read_logit"):
                    dev = devices[-1]
                else:
                    dev = devices[0]
                t = sf.get_tensor(k)
                if _assign_sublayer_tensor(model, k, t, dev, dtype):
                    loaded += 1
        return loaded

    total_loaded = sum(quant_loader.stream_shards(shards, _load_shard, devices=devices, max_workers=4))

    if w2_stage:
        raise RuntimeError(f"nemochonk_quant: {len(w2_stage)} incomplete w2 weight/scale expert pairs")
    quant_loader.verify_no_meta_tensors(model, tag="nemochonk_quant")

    model.eval()
    saved_gib = (stock_bytes_total - alloc_bytes_total) / (1024 ** 3)
    compact_msg = (
        f" | compacted {compacted_layers}/{len(moe_layers)} MoE layers (-{saved_gib:.2f} GiB)"
        if compacted_layers > 0
        else ""
    )
    print(
        f"[distill/nemochonk] Loaded {model_path} ({total_loaded} tensors across {len(shards)} shards "
        f"onto {[str(d) for d in devices]}{compact_msg}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return model


# ---------------------------------------------------------------------------
# Pruned 1xB300 vLLM working-copy builder (`ml5_mxfp4_pruned_v1`)
# ---------------------------------------------------------------------------

# Verified 128-aligned single-bucket widths for the 16 sparse early MoE blocks of
# `mistralai/NemoChonk-Flash-422B-A24B-Preview` (-34.07 GiB VRAM; 20 late MoE layers
# L42..L86 and MTP experts untouched; compatible with `ml5_pruned_mxfp4.patch`).
FLASH_PRUNED_WIDTHS_BY_BLOCK: dict[int, int] = {
    3: 2560,   # L05
    4: 5248,   # L07
    5: 6144,   # L09
    7: 1920,   # L12
    8: 5760,   # L14
    9: 1792,   # L16
    11: 4224,  # L19
    12: 2304,  # L21
    13: 3712,  # L23
    15: 3328,  # L26
    16: 3072,  # L28
    17: 4224,  # L30
    19: 6656,  # L33
    20: 6656,  # L35
    21: 6272,  # L37
    23: 7040,  # L40
}


def _prune_mxfp4_expert_relu2(
    w1_packed: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scale: torch.Tensor,
    target_width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prune one MXFP4 Clamped-ReLU² expert from `orig_width` to `target_width` (multiple of 32).

    Ranks neurons by data-free cubic ReLU² output-energy proxy `||w1_row||_2^4 * ||w2_col||_2^2`
    (exact-zero `w2` columns score 0 and are always dropped first). Keeps `w1` rows byte-exact
    in packed uint8 MXFP4 without re-quantization and re-packs the matching `w2` columns.
    """
    orig_width = int(w1_packed.shape[0])
    if target_width >= orig_width:
        return w1_packed, w1_scale, w2_packed, w2_scale
    w1_f = _dequant_mxfp4(w1_packed, w1_scale)
    w2_f = _dequant_mxfp4(w2_packed, w2_scale)
    w1_n2 = (w1_f * w1_f).sum(dim=1)
    w2_n2 = (w2_f * w2_f).sum(dim=0)
    energy = (w1_n2 * w1_n2) * w2_n2
    keep_idx = torch.topk(energy, k=target_width, largest=True, sorted=False).indices.sort().values
    w1_p_new = w1_packed[keep_idx].contiguous()
    w1_s_new = w1_scale[keep_idx].contiguous()
    w2_p_new, w2_s_new = _pack_mxfp4_fp32(w2_f[:, keep_idx].contiguous())
    return w1_p_new, w1_s_new, w2_p_new, w2_s_new


def _stream_raw_shard(
    dst_path: Path,
    keys: list[str],
    src_release: Path,
    weight_map: dict[str, str],
    header_cache: dict[str, tuple[int, dict[str, Any]]],
) -> None:
    """Stream raw tensor bytes for `keys` from `src_release` into `dst_path` with atomic rename."""
    entries: list[tuple[str, torch.dtype, list[int]]] = []
    sources: list[tuple[str, Path, int, int]] = []
    # Group by source shard + offset order for sequential disk reads.
    ordered = sorted(
        keys,
        key=lambda k: (weight_map[k], header_cache[weight_map[k]][1][k]["data_offsets"][0]),
    )
    for k in ordered:
        sh = weight_map[k]
        data_base, hdr = header_cache[sh]
        meta = hdr[k]
        entries.append((k, SAFE_TO_TORCH[meta["dtype"]], list(meta["shape"])))
        s_off, e_off = meta["data_offsets"]
        sources.append((k, src_release / sh, data_base + s_off, e_off - s_off))

    partial = dst_path.with_name(dst_path.name + ".partial")
    writer = StreamingWriter(partial, entries, metadata={"format": "pt"})
    try:
        cur_path: Path | None = None
        cur_fp = None
        try:
            for k, src_sh, off, nbytes in sources:
                if src_sh != cur_path:
                    if cur_fp is not None:
                        writer.flush()
                        cur_fp.close()
                    cur_fp = open(src_sh, "rb")
                    cur_path = src_sh
                writer.write_raw_from_file(k, cur_fp, off, nbytes)
        finally:
            if cur_fp is not None:
                writer.flush()
                cur_fp.close()
        writer.close()
    except BaseException:
        try:
            writer.file.close()
        except Exception:
            pass
        partial.unlink(missing_ok=True)
        raise
    partial.rename(dst_path)


def build_pruned_vllm_working_copy(
    src_release: Path,
    dst_release: Path,
    *,
    widths_by_block: dict[int, int] | None = None,
    reuse_experts_from: Path | None = None,
    workers: int = 4,
    verify_reuse_samples: int = 16,
) -> dict[str, Any]:
    """Build a `ml5_mxfp4_pruned_v1` vLLM working copy of NemoChonk-Flash that fits on 1x B300
    while keeping BF16 dense/attention weights 100% untouched and attention shards pre-decoupled.

    Produces Mistral-native `consolidated*.safetensors` shards:
      - `consolidated-attn.safetensors`: all editable decoder attention tensors (+ `qscale_weight`),
        so `targets.fast_merge_context` rewrites only ~4.5 GiB in ~8s per adapter merge.
      - `consolidated-dense.safetensors`: all remaining non-routed-expert BF16 tensors.
      - `consolidated-experts-pruned-L{idx:02d}.safetensors`: pruned early MoE layers.
      - `consolidated-experts-untouched-{g:02d}.safetensors`: untouched late MoE + MTP experts.

    When `reuse_experts_from` points to an already-built working copy whose routed MXFP4 experts
    are byte-identical to `src_release` (e.g. a pure BF16 abliterated seed like OBLITERATUS),
    verifies sample untouched expert tensors byte-for-byte, symlinks all `consolidated-experts-*`
    shards, and streams only `consolidated-attn.safetensors` + `consolidated-dense.safetensors`.
    """
    t0 = time.time()
    src_release = Path(src_release)
    dst_release = Path(dst_release)
    params_path = src_release / "params.json"
    if not params_path.is_file():
        raise SystemExit(f"prune-nemochonk: params.json missing in {src_release}")
    params = json.loads(params_path.read_text())
    cfg = NemoChonkConfig.from_dict(params)
    blocks = parse_hybrid_layer_pattern(cfg.hybrid_layer_pattern)

    idx_path = find_index_file(src_release)
    if idx_path is None:
        raise SystemExit(f"prune-nemochonk: safetensors index missing in {src_release}")
    idx_data = json.loads(idx_path.read_text())
    weight_map: dict[str, str] = dict(idx_data.get("weight_map") or {})

    # Resolve block_id -> raw checkpoint mixer_idx -> target pruned width.
    if widths_by_block is None:
        widths_by_block = dict(FLASH_PRUNED_WIDTHS_BY_BLOCK)
    block_by_id = {b["block_idx"]: b for b in blocks}
    pruned_by_layer: dict[int, int] = {}
    pruned_blocks_meta: dict[str, list[list[int]]] = {}
    for blk_id, w in sorted(widths_by_block.items()):
        if blk_id not in block_by_id:
            raise SystemExit(f"prune-nemochonk: block_id {blk_id} not in hybrid_layer_pattern ({len(blocks)} blocks)")
        blk = block_by_id[blk_id]
        if blk["ffn_type"] != "moe":
            raise SystemExit(f"prune-nemochonk: block_id {blk_id} is {blk['ffn_type']}, not moe")
        if w <= 0 or w % 128 != 0 or w > cfg.expert_hidden_dim:
            raise SystemExit(
                f"prune-nemochonk: block {blk_id} width {w} must be a positive multiple of 128 <= {cfg.expert_hidden_dim}"
            )
        pruned_by_layer[int(blk["mixer_idx"])] = int(w)
        pruned_blocks_meta[str(blk_id)] = [[int(cfg.num_experts), int(w)]]

    # Partition all keys into: attention, dense, pruned experts (per layer), untouched experts.
    wmap_spec = _models.weight_map_for_path(src_release)
    leaf_names = (targets.ATTN_LEAF_NAMES | frozenset(wmap_spec.attn_leaf_names)) - {"wo_a"}
    excl_segs = targets.EXCLUDED_SEGMENTS | frozenset(wmap_spec.excluded_segments)
    attn_keys: set[str] = set()
    for k in weight_map:
        if not k.endswith(".weight"):
            continue
        mod = k[:-7]
        parts = mod.split(".")
        if not targets.ATTN_BLOCK_RE.search(mod) or any(p in excl_segs for p in parts):
            continue
        if parts[-1] in leaf_names:
            attn_keys.add(k)
            sk = targets._find_fp8_scale_key(k, weight_map)
            if sk is not None:
                attn_keys.add(sk)
            qsk = targets._find_mxfp8_qscale_key(k, weight_map)
            if qsk is not None:
                attn_keys.add(qsk)

    pruned_expert_keys: dict[int, list[str]] = {l_idx: [] for l_idx in pruned_by_layer}
    untouched_expert_keys: list[str] = []
    dense_keys: list[str] = []

    for k in weight_map:
        if k in attn_keys:
            continue
        m = _EXPERT_KEY_RE.match(k)
        if m is not None:
            l_idx = int(m.group(1))
            if l_idx in pruned_expert_keys:
                pruned_expert_keys[l_idx].append(k)
            else:
                untouched_expert_keys.append(k)
        elif ".experts." in k:
            untouched_expert_keys.append(k)
        else:
            dense_keys.append(k)

    # Read safetensors headers once for fast zero-copy raw streaming.
    all_src_shards = sorted(set(weight_map.values()))
    header_cache: dict[str, tuple[int, dict[str, Any]]] = {
        sh: read_safetensors_header(src_release / sh) for sh in all_src_shards
    }

    dst_release.mkdir(parents=True, exist_ok=True)
    new_weight_map: dict[str, str] = {}

    # 1. Attention shard (`consolidated-attn.safetensors`) + dense shard (`consolidated-dense.safetensors`).
    attn_shard = "consolidated-attn.safetensors"
    dense_shard = "consolidated-dense.safetensors"
    if not (dst_release / attn_shard).is_file():
        _stream_raw_shard(dst_release / attn_shard, sorted(attn_keys), src_release, weight_map, header_cache)
    for k in attn_keys:
        new_weight_map[k] = attn_shard

    if dense_keys:
        if not (dst_release / dense_shard).is_file():
            _stream_raw_shard(dst_release / dense_shard, sorted(dense_keys), src_release, weight_map, header_cache)
        for k in dense_keys:
            new_weight_map[k] = dense_shard

    # 2. Expert shards: either reuse via symlinks after byte-exact spot-check, or build fresh.
    if reuse_experts_from is not None:
        reuse_dir = Path(reuse_experts_from)
        reuse_idx_path = find_index_file(reuse_dir)
        if reuse_idx_path is None:
            raise SystemExit(f"prune-nemochonk: --reuse-experts-from index missing in {reuse_dir}")
        reuse_wmap: dict[str, str] = json.loads(reuse_idx_path.read_text()).get("weight_map") or {}
        # Spot-check untouched expert tensors byte-for-byte against `reuse_experts_from`.
        if untouched_expert_keys and verify_reuse_samples > 0:
            step = max(1, len(untouched_expert_keys) // verify_reuse_samples)
            sample_keys = sorted(untouched_expert_keys)[::step][:verify_reuse_samples]
            for sk in sample_keys:
                if sk not in reuse_wmap:
                    raise SystemExit(f"prune-nemochonk: key {sk} missing from --reuse-experts-from {reuse_dir}")
                with safe_open(str(src_release / weight_map[sk]), framework="pt", device="cpu") as sf_a, \
                        safe_open(str(reuse_dir / reuse_wmap[sk]), framework="pt", device="cpu") as sf_b:
                    ta, tb = sf_a.get_tensor(sk), sf_b.get_tensor(sk)
                    if ta.shape != tb.shape or ta.dtype != tb.dtype or not torch.equal(ta, tb):
                        raise SystemExit(
                            f"prune-nemochonk: expert tensor {sk} differs from --reuse-experts-from {reuse_dir}; "
                            f"refusing to symlink mismatched experts"
                        )
        all_exp_keys = [k for ks in pruned_expert_keys.values() for k in ks] + untouched_expert_keys
        linked_shards: set[str] = set()
        for k in all_exp_keys:
            if k not in reuse_wmap:
                raise SystemExit(f"prune-nemochonk: expert key {k} missing from --reuse-experts-from {reuse_dir}")
            sh = reuse_wmap[k]
            new_weight_map[k] = sh
            if sh not in linked_shards:
                linked_shards.add(sh)
                dst_sh = dst_release / sh
                if not dst_sh.exists() and not dst_sh.is_symlink():
                    os.symlink((reuse_dir / sh).resolve(), dst_sh)
        reused = True
    else:
        reused = False
        # 2a. Pruned MoE layers: one shard per layer (`consolidated-experts-pruned-L{idx:02d}.safetensors`).
        def _build_pruned_layer(item: tuple[int, int]) -> tuple[int, str, float]:
            l_idx, target_w = item
            lt0 = time.time()
            sh_name = f"consolidated-experts-pruned-L{l_idx:02d}.safetensors"
            dst_sh = dst_release / sh_name
            if dst_sh.is_file():
                return l_idx, sh_name, 0.0
            keys = pruned_expert_keys[l_idx]
            by_src: dict[str, list[str]] = {}
            for k in keys:
                by_src.setdefault(weight_map[k], []).append(k)
            # Load raw expert tensors for this layer and prune each expert in place.
            stage: dict[int, dict[str, torch.Tensor]] = {}
            out_tensors: dict[str, torch.Tensor] = {}
            for src_sh in sorted(by_src):
                with safe_open(str(src_release / src_sh), framework="pt", device="cpu") as sf:
                    for k in by_src[src_sh]:
                        m = _EXPERT_KEY_RE.match(k)
                        assert m is not None
                        e_idx = int(m.group(2))
                        slot = f"{m.group(3)}.{m.group(4)}"
                        ent = stage.setdefault(e_idx, {})
                        ent[slot] = sf.get_tensor(k)
                        if len(ent) == 4:
                            w1_p, w1_s, w2_p, w2_s = _prune_mxfp4_expert_relu2(
                                ent["w1.weight"], ent["w1.weight_scale"],
                                ent["w2.weight"], ent["w2.weight_scale"],
                                target_w,
                            )
                            out_tensors[f"layers.{l_idx}.experts.{e_idx}.w1.weight"] = w1_p
                            out_tensors[f"layers.{l_idx}.experts.{e_idx}.w1.weight_scale"] = w1_s
                            out_tensors[f"layers.{l_idx}.experts.{e_idx}.w2.weight"] = w2_p
                            out_tensors[f"layers.{l_idx}.experts.{e_idx}.w2.weight_scale"] = w2_s
                            del stage[e_idx]
            if stage:
                raise RuntimeError(f"prune-nemochonk: incomplete expert tensors on layer {l_idx}: {len(stage)}")
            partial = dst_sh.with_name(dst_sh.name + ".partial")
            try:
                save_file(out_tensors, str(partial), metadata={"format": "pt"})
            except BaseException:
                partial.unlink(missing_ok=True)
                raise
            partial.rename(dst_sh)
            dt = time.time() - lt0
            print(
                f"[prune-nemochonk] L{l_idx:02d} -> width={target_w} ({len(out_tensors)} tensors) in {dt:.1f}s",
                flush=True,
            )
            return l_idx, sh_name, dt

        items = sorted(pruned_by_layer.items())
        max_w = max(1, min(int(workers), len(items))) if items else 1
        if max_w > 1:
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                layer_results = list(pool.map(_build_pruned_layer, items))
        else:
            layer_results = [_build_pruned_layer(it) for it in items]
        for l_idx, sh_name, _ in layer_results:
            for k in pruned_expert_keys[l_idx]:
                new_weight_map[k] = sh_name

        # 2b. Untouched late MoE + MTP experts: group by source shard and raw-stream unchanged.
        untouched_by_src: dict[str, list[str]] = {}
        for k in untouched_expert_keys:
            untouched_by_src.setdefault(weight_map[k], []).append(k)
        untouched_jobs = [
            (f"consolidated-experts-untouched-{i:02d}.safetensors", ks)
            for i, (_src_sh, ks) in enumerate(sorted(untouched_by_src.items()), 1)
        ]

        def _write_untouched(job: tuple[str, list[str]]) -> str:
            sh_name, ks = job
            dst_sh = dst_release / sh_name
            if not dst_sh.is_file():
                _stream_raw_shard(dst_sh, ks, src_release, weight_map, header_cache)
            return sh_name

        if untouched_jobs:
            uw = max(1, min(int(workers), len(untouched_jobs)))
            if uw > 1:
                with ThreadPoolExecutor(max_workers=uw) as pool:
                    list(pool.map(_write_untouched, untouched_jobs))
            else:
                for j in untouched_jobs:
                    _write_untouched(j)
            for sh_name, ks in untouched_jobs:
                for k in ks:
                    new_weight_map[k] = sh_name

    # 3. Write updated `params.json` (`mxfp4_pruned_experts`) + `consolidated.safetensors.index.json`.
    new_params = dict(params)
    new_params["mxfp4_pruned_experts"] = {
        "format": "ml5_mxfp4_pruned_v1",
        "blocks": pruned_blocks_meta,
    }
    (dst_release / "params.json").write_text(json.dumps(new_params, indent=2) + "\n")

    new_idx = dict(idx_data)
    new_idx["weight_map"] = dict(sorted(new_weight_map.items()))
    (dst_release / "consolidated.safetensors.index.json").write_text(json.dumps(new_idx, indent=2) + "\n")

    # 4. Copy non-shard metadata files (`tekken.json`, `README.md`, etc.) without hardlinking README.
    skip_names = set(all_src_shards) | {idx_path.name, "params.json", "download.log"}
    for item in src_release.iterdir():
        if item.name in skip_names or item.name.startswith(".") or item.name.endswith(".partial"):
            continue
        dst = dst_release / item.name
        if dst.exists() or dst.is_symlink():
            continue
        if item.is_file():
            shutil.copy2(item, dst)
        elif item.is_dir():
            shutil.copytree(item, dst)

    elapsed = round(time.time() - t0, 2)
    summary = {
        "src_release": str(src_release),
        "dst_release": str(dst_release),
        "pruned_layers": len(pruned_by_layer),
        "attn_keys": len(attn_keys),
        "dense_keys": len(dense_keys),
        "untouched_expert_keys": len(untouched_expert_keys),
        "reused_experts_from": str(reuse_experts_from) if reused else None,
        "elapsed_s": elapsed,
    }
    print(f"[prune-nemochonk] built {dst_release} in {elapsed:.1f}s ({json.dumps(summary)})", flush=True)
    return summary


def cmd_prune_nemochonk(args) -> None:
    """CLI handler for `spellbreaker prune-nemochonk`."""
    build_pruned_vllm_working_copy(
        Path(args.src),
        Path(args.dst),
        reuse_experts_from=Path(args.reuse_experts_from) if args.reuse_experts_from else None,
        workers=int(args.workers),
    )
