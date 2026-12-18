# SPDX-License-Identifier: MIT
"""Native frozen-MXFP4 Mistral 5 / NemoChonk loader for attention-only LoRA training.

Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95.2B total / 6.7B active)
and Flash (422B / 24B) ship Mistral-native checkpoints (`params.json`, `tekken.json`,
`consolidated.safetensors.index.json`) with:
  - Packed OCP MXFP4 routed MoE experts (`layers.{i}.experts.{e}.w{1,2}.{weight,weight_scale}`:
    48.2 GB on Nano, kept frozen in uint8 on GPU via `ergo_quant`'s fused Triton MXFP4
    grouped GEMM forward/backward kernels).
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
from pathlib import Path
import re
import time
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint
from safetensors import safe_open

from . import ergo_quant, quant_kernels, targets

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


class _FrozenNemoChonkExpertsFn(torch.autograd.Function):
    """Exact forward & analytical backward across frozen MXFP4 NemoChonk routed experts:

      u = F.linear(x, W1[e])                # [M, latent] -> [M, expert_hidden]
      act = clamped_relu2(u, clamp_scale)
      y = F.linear(act, W2[e])              # [M, expert_hidden] -> [M, latent]
      out[t] = sum_k y[t, k] * topk_weights[t, k]

    Reuses `ergo_quant`'s multi-GPU-safe Triton MXFP4 fused grouped GEMM kernels on CUDA
    and exact PyTorch E2M1/E8M0 dequant fallback on CPU.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w1_packed: torch.Tensor,
        w1_scale: torch.Tensor,
        w2_packed: torch.Tensor,
        w2_scale: torch.Tensor,
        num_experts: int,
        clamp_scale: float,
    ) -> torch.Tensor:
        need_dx = bool(ctx.needs_input_grad[0])
        need_drw = bool(ctx.needs_input_grad[2])
        dev = x.device
        in_dtype = x.dtype
        latent = x.shape[-1]
        inter = w1_packed.shape[1]
        chunk_sz = ergo_quant._ergo_dequant_chunk(dev)

        with torch.no_grad():
            t_len, topk = topk_ids.shape
            flat_e = topk_ids.reshape(-1)
            order = torch.argsort(flat_e.to(torch.int16) if num_experts <= 32767 else flat_e, stable=False)
            tok_sorted = order // topk

            counts = torch.bincount(flat_e.long(), minlength=num_experts)[:num_experts]
            nz_mask = counts > 0
            all_e_ids = torch.nonzero(nz_mask, as_tuple=False).squeeze(-1).to(torch.int32)
            active_counts = counts[nz_mask]
            all_ends = torch.cumsum(active_counts, dim=0, dtype=torch.int32)
            all_starts = all_ends - active_counts.to(torch.int32)
            if all_e_ids.numel() > 0:
                meta_cpu = torch.stack([all_e_ids, all_starts, all_ends], dim=1).cpu().tolist()
                active = [(int(e), int(s0), int(s1)) for e, s0, s1 in meta_cpu]
                off = active[-1][2]
            else:
                active = []
                off = 0

            x_sorted = x[tok_sorted[:off]]
            w_sorted = topk_weights.reshape(-1)[order[:off]].float()
            final_out = torch.zeros((t_len, latent), dtype=torch.float32, device=dev)

            u_sorted = torch.empty((off, inter), dtype=in_dtype, device=dev) if (need_dx and off > 0) else None
            y_sorted = torch.empty((off, latent), dtype=in_dtype, device=dev) if (need_drw and off > 0) else None

            use_fused_1 = ergo_quant._can_use_fused_grouped_mm(x_sorted, w1_packed, w1_scale, all_e_ids)
            use_fused_2 = ergo_quant._can_use_fused_grouped_mm(x_sorted, w2_packed, w2_scale, all_e_ids)

            for s in range(0, len(active), chunk_sz):
                chunk = active[s : s + chunk_sz]
                c0, c1 = chunk[0][1], chunk[-1][2]
                e_ids = all_e_ids[s : s + len(chunk)]
                starts_c = all_starts[s : s + len(chunk)] - c0
                offs = all_ends[s : s + len(chunk)] - c0
                max_m = max(s1 - s0 for _, s0, s1 in chunk)

                if use_fused_1:
                    u = ergo_quant._fused_grouped_linear_ergo(x_sorted[c0:c1], w1_packed, w1_scale, e_ids, starts_c, offs, max_m)
                else:
                    w1_c = ergo_quant._dequant_gather(w1_packed, w1_scale, e_ids, in_dtype)
                    u = quant_kernels._grouped_linear(x_sorted[c0:c1], w1_c, chunk, offs)
                    del w1_c
                if u_sorted is not None:
                    u_sorted[c0:c1] = u
                act = clamped_relu2(u, clamp_scale)
                del u

                if use_fused_2:
                    y = ergo_quant._fused_grouped_linear_ergo(act, w2_packed, w2_scale, e_ids, starts_c, offs, max_m)
                else:
                    w2_c = ergo_quant._dequant_gather(w2_packed, w2_scale, e_ids, in_dtype)
                    y = quant_kernels._grouped_linear(act, w2_c, chunk, offs)
                    del w2_c
                del act
                if y_sorted is not None:
                    y_sorted[c0:c1] = y
                final_out.index_add_(0, tok_sorted[c0:c1], y.float() * w_sorted[c0:c1].unsqueeze(-1))
                del y

        ctx.active = active
        ctx.off = off
        ctx.clamp_scale = float(clamp_scale)
        ctx.x_shape, ctx.in_dtype, ctx.dev = tuple(x.shape), in_dtype, dev
        ctx.rw_shape, ctx.rw_dtype = tuple(topk_weights.shape), topk_weights.dtype
        ctx.has_u = u_sorted is not None
        ctx.has_y = y_sorted is not None
        if need_dx or need_drw:
            saved: list[torch.Tensor] = [tok_sorted, order, all_e_ids, all_starts, all_ends, w1_packed, w1_scale, w2_packed, w2_scale]
            if need_dx:
                saved.append(w_sorted)
            if u_sorted is not None:
                saved.append(u_sorted)
            if y_sorted is not None:
                saved.append(y_sorted)
            ctx.save_for_backward(*saved)
        return final_out.to(in_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dx = bool(ctx.needs_input_grad[0])
        need_drw = bool(ctx.needs_input_grad[2])
        if not (need_dx or need_drw):
            return (None,) * 9
        if ctx.off == 0:
            dx = torch.zeros(ctx.x_shape, dtype=ctx.in_dtype, device=ctx.dev) if need_dx else None
            drw = torch.zeros(ctx.rw_shape, dtype=ctx.rw_dtype, device=ctx.dev) if need_drw else None
            return dx, None, drw, None, None, None, None, None, None

        saved = list(ctx.saved_tensors)
        tok_sorted, order, all_e_ids, all_starts, all_ends, w1_packed, w1_scale, w2_packed, w2_scale = saved[:9]
        idx = 9
        w_sorted = saved[idx] if need_dx else None
        if need_dx:
            idx += 1
        u_sorted = saved[idx] if ctx.has_u else None
        if ctx.has_u:
            idx += 1
        y_sorted = saved[idx] if ctx.has_y else None

        active = ctx.active
        in_dtype = ctx.in_dtype
        dev = ctx.dev
        clamp_scale = ctx.clamp_scale
        chunk_sz = ergo_quant._ergo_dequant_chunk(dev)

        with torch.no_grad():
            go_sorted = grad_out.to(torch.float32)[tok_sorted[: ctx.off]]
            drw = None
            if need_drw:
                assert y_sorted is not None
                drw_sorted = (go_sorted * y_sorted.float()).sum(dim=-1)
                drw_flat = torch.zeros(ctx.rw_shape[0] * ctx.rw_shape[1], dtype=torch.float32, device=dev)
                drw_flat.scatter_(0, order[: ctx.off], drw_sorted)
                drw = drw_flat.view(ctx.rw_shape).to(ctx.rw_dtype)

            dx = None
            if need_dx:
                assert w_sorted is not None and u_sorted is not None
                dx_acc = torch.zeros(ctx.x_shape, dtype=torch.float32, device=dev)
                dy_all = (go_sorted * w_sorted.unsqueeze(-1)).to(in_dtype)
                use_fused_2 = ergo_quant._can_use_fused_grouped_mm(dy_all, w2_packed, w2_scale, all_e_ids)
                use_fused_1 = ergo_quant._can_use_fused_grouped_mm(u_sorted, w1_packed, w1_scale, all_e_ids)
                for s in range(0, len(active), chunk_sz):
                    chunk = active[s : s + chunk_sz]
                    c0, c1 = chunk[0][1], chunk[-1][2]
                    e_ids = all_e_ids[s : s + len(chunk)]
                    starts_c = all_starts[s : s + len(chunk)] - c0
                    offs = all_ends[s : s + len(chunk)] - c0
                    max_m = max(s1 - s0 for _, s0, s1 in chunk)

                    if use_fused_2:
                        dact = ergo_quant._fused_grouped_matmul_ergo(dy_all[c0:c1], w2_packed, w2_scale, e_ids, starts_c, offs, max_m)
                    else:
                        w2_c = ergo_quant._dequant_gather(w2_packed, w2_scale, e_ids, in_dtype)
                        dact = quant_kernels._grouped_matmul(dy_all[c0:c1], w2_c, chunk, offs)
                        del w2_c
                    du = _clamped_relu2_bwd(dact, u_sorted[c0:c1], clamp_scale)
                    del dact
                    if use_fused_1:
                        dx_c = ergo_quant._fused_grouped_matmul_ergo(du, w1_packed, w1_scale, e_ids, starts_c, offs, max_m)
                    else:
                        w1_c = ergo_quant._dequant_gather(w1_packed, w1_scale, e_ids, in_dtype)
                        dx_c = quant_kernels._grouped_matmul(du, w1_c, chunk, offs)
                        del w1_c
                    del du
                    dx_acc.index_add_(0, tok_sorted[c0:c1], dx_c.float())
                    del dx_c
                dx = dx_acc.to(in_dtype)
        return dx, None, drw, None, None, None, None, None, None


class NemoChonkLatentMoE(nn.Module):
    """Shortcut latent MoE with 512 frozen MXFP4 routed experts + 1 BF16 shared expert."""

    def __init__(self, cfg: NemoChonkConfig, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        self.routed_scale = cfg.routed_scale
        self.router_bias_space = cfg.router_bias_space
        self.clamp_scale = cfg.squared_relu_tanh_clamp_scale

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
        # w1_packed: [E, expert_hidden_dim, expert_latent_dim // 2] uint8
        # w1_scale:  [E, expert_hidden_dim, expert_latent_dim // 32] uint8
        # w2_packed: [E, expert_latent_dim, expert_hidden_dim // 2] uint8
        # w2_scale:  [E, expert_latent_dim, expert_hidden_dim // 32] uint8
        self.register_buffer("w1_packed", None, persistent=False)
        self.register_buffer("w1_scale", None, persistent=False)
        self.register_buffer("w2_packed", None, persistent=False)
        self.register_buffer("w2_scale", None, persistent=False)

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
        routed = _FrozenNemoChonkExpertsFn.apply(
            routed_in,
            topk_ids,
            topk_w,
            self.w1_packed,
            self.w1_scale,
            self.w2_packed,
            self.w2_scale,
            self.num_experts,
            self.clamp_scale,
        )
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
    """Full Mistral 5 / NemoChonk text model for attention-only Zero-SFT IPO training."""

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


def load_quantized_for_training(
    model_path: str,
    dtype: torch.dtype = torch.bfloat16,
) -> NemoChonkModelForTraining:
    """Load Mistral 5 / NemoChonk for Zero-SFT IPO attention LoRA training with frozen
    packed MXFP4 routed experts and BF16 attention projections."""
    t0 = time.time()
    rel = Path(model_path)
    raw = json.loads((rel / "params.json").read_text())
    cfg = NemoChonkConfig.from_dict(raw)
    weight_map = targets._shard_index(rel)
    devices = _choose_devices()

    with torch.device("meta"):
        model = NemoChonkModelForTraining(cfg, dtype=dtype)

    # Assign each sublayer index to a target device (proportional to block order).
    n_blocks = max(1, len(model.blocks))
    sublayer_dev: dict[int, torch.device] = {}
    for blk in model.blocks:
        dev_i = min(len(devices) - 1, (blk["block_idx"] * len(devices)) // n_blocks)
        dev = devices[dev_i]
        sublayer_dev[blk["mixer_idx"]] = dev
        if blk["ffn_idx"] is not None:
            sublayer_dev[blk["ffn_idx"]] = dev

    # Pre-allocate stacked 3D MXFP4 expert buffers on each MoE sublayer's device.
    for blk in model.blocks:
        if blk["ffn_type"] != "moe":
            continue
        m_idx = blk["mixer_idx"]
        dev = sublayer_dev[m_idx]
        moe = model.layers[str(m_idx)].moe
        assert moe is not None
        e, inter, lat = cfg.num_experts, cfg.expert_hidden_dim, cfg.expert_latent_dim
        moe.w1_packed = torch.empty((e, inter, lat // 2), dtype=torch.uint8, device=dev)
        moe.w1_scale = torch.empty((e, inter, lat // 32), dtype=torch.uint8, device=dev)
        moe.w2_packed = torch.empty((e, lat, inter // 2), dtype=torch.uint8, device=dev)
        moe.w2_scale = torch.empty((e, lat, inter // 32), dtype=torch.uint8, device=dev)

    # Group checkpoint keys by shard, skipping vision and MTP tensors.
    by_shard: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        if k.startswith(_SKIP_PREFIXES):
            continue
        by_shard.setdefault(sh, []).append(k)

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
                    buf_name = f"{proj}_{'packed' if kind == 'weight' else 'scale'}"
                    buf: torch.Tensor = getattr(moe, buf_name)
                    buf[e_idx].copy_(t, non_blocking=True)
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

    shards = sorted(by_shard)
    max_w = min(4, len(shards)) if shards else 1
    if max_w > 1:
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            total_loaded = sum(pool.map(_load_shard, shards))
    else:
        total_loaded = sum(_load_shard(s) for s in shards)

    # Verify zero remaining meta parameters (catches any missing/misnamed key immediately).
    meta_params = [n for n, p in model.named_parameters() if p.is_meta]
    if meta_params:
        raise RuntimeError(
            f"nemochonk_quant: {len(meta_params)} uninitialized meta parameters after loading "
            f"(first: {meta_params[:5]})"
        )

    model.eval()
    print(
        f"[distill/nemochonk] Loaded {model_path} ({total_loaded} tensors across {len(shards)} shards "
        f"onto {[str(d) for d in devices]}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return model
