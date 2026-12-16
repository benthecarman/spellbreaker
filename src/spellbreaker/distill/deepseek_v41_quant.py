# SPDX-License-Identifier: MIT
"""Native frozen-MXFP4 / HBM-or-mmap-Engram DeepSeek-V4.1-Flash loader for attention-only LoRA training.

DeepSeek-V4.1-Flash (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, 552B backbone + 196B Engram) is
510.3 GB (475.25 GiB) in its native mixed checkpoint:
  - 288.8 GB (268.95 GiB): 40 layers x 384 routed MoE experts in OCP MXFP4 (`I8` + `F8_E8M0`)
  - 203.1 GB (189.13 GiB): 2 Engram n-gram tables (layers 1 & 14) in FP8 (`F8_E4M3` + `F8_E8M0`)
  -   7.9 GB (  7.39 GiB): 3 DSpark/MTP draft layers (skipped during text-only training)
  -   1.0 GB (  0.90 GiB): ViT + aligner (skipped during text-only training)
  -   9.5 GB (  8.87 GiB): attention (32x32 block-FP8), shared experts (32x32 block-FP8),
                            embed/head/norms/router/hyper-connections/indexer/compressor

Design for maximum speed on multi-GPU Modal nodes (e.g. 4x B200 / 4x B300 / 8x H200) while
remaining runnable on tighter nodes (2x B200 / 4x H100):
  - Routed experts stay frozen in native OCP MXFP4 on GPU, stacked `[E, N, K//2]` + `[E, N, K//32]`
    and executed via `ergo_quant`'s fused Triton MXFP4 grouped-GEMM forward/backward kernels with
    exact analytical backward through clamped SwiGLU (`swiglu_limit=10.0`).
  - Dense 32x32 block-FP8 weights (attention `wq_a/wq_b/wkv/wo_a/wo_b`, shared experts, `engram.wkv`,
    `indexer.wq_b`) total only ~6.8 GB FP8 (~13.6 GB BF16) and are dequantized once on load to BF16
    so they run native cuBLAS GEMMs and expose standard BF16 `nn.Linear` attention targets to LoRA.
  - Engram n-gram tables (189.1 GiB) stay resident in GPU HBM (row-sharded across GPUs, ~47 GiB/GPU
    on 4x B200/B300) whenever total GPU VRAM >= 640 GiB for microsecond lookups, and automatically
    fall back to zero-copy safetensors `mmap` (`0 GB VRAM`, `0 GB RssAnon`) on tighter GPU nodes
    (or when `SPELLBREAKER_ENGRAM_MMAP=1`).
  - Supports `logits_to_keep` natively so `train.py` slices hidden states before `lm_head`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

from . import ergo_quant, quant_experts, targets

_EXPERT_KEY_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$")
_BLOCK_FP8_SIZE = 32
_ENGRAM_HBM_MIN_TOTAL_GIB = 640.0


# ---------------------------------------------------------------------------
# Fast deterministic prime test (identical to sympy.isprime for 64-bit ints)
# ---------------------------------------------------------------------------

def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in small:
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


# ---------------------------------------------------------------------------
# Quantization helpers (E8M0, 32x32 block-FP8, MXFP4 chunk fallback)
# ---------------------------------------------------------------------------

def e8m0_to_float(scale: torch.Tensor) -> torch.Tensor:
    """Convert `uint8` or `float8_e8m0fnu` E8M0 scale tensor to exact FP32 powers of two."""
    if scale.dtype == torch.uint8:
        s_i32 = scale.to(torch.int32)
        exp_bits = torch.where(s_i32 == 0, torch.full_like(s_i32, 0x00400000), s_i32 << 23)
        return exp_bits.view(torch.float32)
    return scale.float()


def scale_to_uint8(scale: torch.Tensor) -> torch.Tensor:
    """View `float8_e8m0fnu` or `uint8` E8M0 scale tensor as raw `uint8` without copy."""
    if scale.dtype == torch.uint8:
        return scale
    if scale.element_size() != 1:
        raise ValueError(f"Expected 1-byte E8M0 scale tensor, got dtype={scale.dtype}")
    return scale.contiguous().view(torch.uint8)


def dequant_block_fp8_e8m0(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    block_size: int = _BLOCK_FP8_SIZE,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize 2D block-FP8 (`F8_E4M3` `[N, K]` + `F8_E8M0` `[ceil(N/B), ceil(K/B)]`)."""
    n, k = int(weight.shape[0]), int(weight.shape[1])
    s_f = e8m0_to_float(scale)
    s_full = s_f.repeat_interleave(block_size, dim=0)[:n].repeat_interleave(block_size, dim=1)[:, :k]
    return (weight.float() * s_full).to(out_dtype)


def dequant_mxfp4_slice(packed: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Dequantize a slice `[..., N, K//2]` uint8 packed E2M1 + `[..., N, K//32]` uint8 E8M0."""
    return quant_experts.dequant_mxfp4(packed, scale, out_dtype=out_dtype)


# ---------------------------------------------------------------------------
# Config & Engram hashing (exact match to DeepSeek-V4.1 inference/engram.py)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DeepseekV41Config:
    vocab_size: int = 129280
    hidden_size: int = 5120
    moe_intermediate_size: int = 2304
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    swiglu_limit: float = 10.0
    rms_norm_eps: float = 1e-20
    max_position_embeddings: int = 1048576
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    rope_factor: float = 16.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    original_max_position_embeddings: int = 65536
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    scoring_func: str = "sqrtsoftplus"
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.5
    gate_temp: float = 1.0
    sliding_window: int = 128
    compress_ratios: tuple[int, ...] = ()
    kv_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layer_ids: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer_id: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    engram_layer_ids: tuple[int, ...] = (1, 14)
    engram_num_embeddings: tuple[int, ...] = (384006168, 384016682)
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_token_id: int = 2
    engram_compressed_vocab_size: int = 99092
    model_type: str = "deepseek_v41"

    @classmethod
    def from_dict(cls, raw: dict) -> DeepseekV41Config:
        tc = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw
        rs = tc.get("rope_scaling") or {}
        n_layers = int(tc.get("num_hidden_layers", 40))
        c_ratios = tuple(int(x) for x in tc.get("compress_ratios", [0] * n_layers))
        return cls(
            vocab_size=int(tc.get("vocab_size", 129280)),
            hidden_size=int(tc.get("hidden_size", 5120)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 2304)),
            num_hidden_layers=n_layers,
            num_attention_heads=int(tc.get("num_attention_heads", 64)),
            head_dim=int(tc.get("head_dim", 512)),
            qk_rope_head_dim=int(tc.get("qk_rope_head_dim", 64)),
            q_lora_rank=int(tc.get("q_lora_rank", 1280)),
            o_lora_rank=int(tc.get("o_lora_rank", 1024)),
            o_groups=int(tc.get("o_groups", 8)),
            swiglu_limit=float(tc.get("swiglu_limit", 10.0)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-20)),
            max_position_embeddings=int(tc.get("max_position_embeddings", 1048576)),
            rope_theta=float(tc.get("rope_theta", 10000.0)),
            compress_rope_theta=float(tc.get("compress_rope_theta", 160000.0)),
            rope_factor=float(rs.get("factor", 16.0)),
            beta_fast=float(rs.get("beta_fast", 32.0)),
            beta_slow=float(rs.get("beta_slow", 1.0)),
            original_max_position_embeddings=int(rs.get("original_max_position_embeddings", 65536)),
            n_routed_experts=int(tc.get("n_routed_experts", 384)),
            n_shared_experts=int(tc.get("n_shared_experts", 1)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 6)),
            scoring_func=str(tc.get("scoring_func", "sqrtsoftplus")),
            norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
            routed_scaling_factor=float(tc.get("routed_scaling_factor", 1.5)),
            gate_temp=float(tc.get("gate_temp", 1.0)),
            sliding_window=int(tc.get("sliding_window", 128)),
            compress_ratios=c_ratios,
            kv_source_layer_ids=tuple(int(x) for x in tc.get("kv_source_layer_ids", ())),
            index_source_layer_ids=tuple(int(x) for x in tc.get("index_source_layer_ids", ())),
            index_n_heads=int(tc.get("index_n_heads", 32)),
            index_head_dim=int(tc.get("index_head_dim", 128)),
            index_topk=int(tc.get("index_topk", 512)),
            candidate_source_layer_id=int(tc.get("candidate_source_layer_id", -1)),
            candidate_topk_blocks=int(tc.get("candidate_topk_blocks", 2048)),
            candidate_block_size=int(tc.get("candidate_block_size", 8)),
            hc_mult=int(tc.get("hc_mult", 4)),
            hc_sinkhorn_iters=int(tc.get("hc_sinkhorn_iters", 20)),
            hc_eps=float(tc.get("hc_eps", 1e-6)),
            engram_layer_ids=tuple(int(x) for x in tc.get("engram_layer_ids", ())),
            engram_num_embeddings=tuple(int(x) for x in tc.get("engram_num_embeddings", ())),
            engram_max_ngram_size=int(tc.get("engram_max_ngram_size", 4)),
            engram_vocab_size=int(tc.get("engram_vocab_size", 16000000)),
            engram_n_heads=int(tc.get("engram_n_heads", 8)),
            engram_head_dim=int(tc.get("engram_head_dim", 256)),
            engram_pad_token_id=int(tc.get("engram_pad_token_id", 2)),
            engram_compressed_vocab_size=int(tc.get("engram_compressed_vocab_size", 99092)),
            model_type=str(raw.get("model_type", "deepseek_v41")),
        )


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Exact port of DeepSeek-V4.1's `inference/engram.py:build_compressed_token_map`."""
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def compute_hash_multipliers(
    layer_ids: tuple[int, ...], max_ngram_size: int, tokenizer_vocab_size: int
) -> torch.Tensor:
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // tokenizer_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(low=0, high=multiplier_bound, size=(max_ngram_size,), dtype=np.int64)
        rows.append(torch.tensor(values * 2 + 1, dtype=torch.int64))
    return torch.stack(rows)


@dataclass(frozen=True)
class EngramLayout:
    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]
    n_heads: int
    head_dim: int

    @classmethod
    def from_config(cls, cfg: DeepseekV41Config) -> EngramLayout | None:
        if not cfg.engram_layer_ids:
            return None
        primes, seen = [], set()
        for _ in cfg.engram_layer_ids:
            per_ngram = []
            for _ in range(cfg.engram_max_ngram_size - 1):
                sizes, current = [], cfg.engram_vocab_size - 1
                for _ in range(cfg.engram_n_heads):
                    current = find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        return cls(
            max_ngram_size=cfg.engram_max_ngram_size,
            layer_ids=cfg.engram_layer_ids,
            num_embeddings=cfg.engram_num_embeddings,
            primes=tuple(primes),
            n_heads=cfg.engram_n_heads,
            head_dim=cfg.engram_head_dim,
        )


class NgramHashComputer(nn.Module):
    """Stateless prefill n-gram hasher matching DeepSeek-V4.1's `NgramHashState(start_pos=0)`."""

    def __init__(self, cfg: DeepseekV41Config, layout: EngramLayout, token_map: list[int], vocab_size: int):
        super().__init__()
        self.layout = layout
        if cfg.engram_compressed_vocab_size and vocab_size != cfg.engram_compressed_vocab_size:
            raise ValueError(
                f"Engram compressed vocab size mismatch: got {vocab_size}, expected {cfg.engram_compressed_vocab_size}"
            )
        self.pad_id = int(token_map[cfg.engram_pad_token_id])
        flat = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
        offsets = [np.cumsum([0, *sizes[:-1]]) for sizes in flat]
        multipliers = compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, vocab_size)
        self.register_buffer("primes", torch.tensor(layout.primes, dtype=torch.int64), persistent=False)
        self.register_buffer("offsets", torch.tensor(np.array(offsets), dtype=torch.int64), persistent=False)
        self.register_buffer("multipliers", multipliers, persistent=False)
        self.register_buffer("token_map", torch.tensor(token_map, dtype=torch.int64), persistent=False)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return hash IDs `[B, L, n_engram_layers, n_hash_cols]` on CPU (or `token_map`'s device)."""
        ids = input_ids.to(device=self.token_map.device, dtype=torch.long)
        batch, seqlen = ids.shape
        compressed = self.token_map[ids]
        positions = torch.arange(seqlen, device=ids.device).unsqueeze(0).expand(batch, seqlen)
        tokens = []
        for shift in range(self.layout.max_ngram_size):
            src = compressed.gather(1, (positions - shift).clamp_min(0))
            tokens.append(torch.where(positions < shift, self.pad_id, src))
        tokens_t = torch.stack(tokens, dim=-1)  # [B, L, max_ngram_size]
        products = tokens_t.unsqueeze(2) * self.multipliers
        rolling, hashes = products[..., 0], []
        for i in range(1, self.layout.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets


# ---------------------------------------------------------------------------
# Frozen FP8 Engram Embedding (sharded HBM when VRAM allows, else zero-copy mmap)
# ---------------------------------------------------------------------------

class FrozenFP8EngramEmbedding(nn.Module):
    """Frozen FP8 (`F8_E4M3` + `F8_E8M0`) Engram lookup table supporting either:
      - Multi-GPU row-sharded HBM storage (microsecond lookups on 4x B200 / 4x B300 / 8x H200)
      - Zero-copy CPU safetensors mmap storage (0 GB VRAM, 0 GB RssAnon on tighter nodes).
    """

    def __init__(self, block_size: int = _BLOCK_FP8_SIZE):
        super().__init__()
        self.block_size = block_size
        self._shards: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []  # (start, end, w, s)
        self._total_rows: int = 0
        self._dim: int = 0

    def load_single(self, weight: torch.Tensor, scale: torch.Tensor) -> None:
        n_rows, dim = int(weight.shape[0]), int(weight.shape[1])
        self._shards = [(0, n_rows, weight, scale_to_uint8(scale))]
        self._total_rows = n_rows
        self._dim = dim

    def load_sharded(self, weight: torch.Tensor, scale: torch.Tensor, devices: list[torch.device]) -> None:
        """Row-shard `[V, D]` FP8 table evenly across `devices` (GPU HBM) via bounded
        ~2 GiB host-to-device streaming chunks so 189 GiB never spikes host RAM."""
        n_rows, dim = int(weight.shape[0]), int(weight.shape[1])
        s_u8 = scale_to_uint8(scale)
        s_cols = int(s_u8.shape[1])
        n_dev = len(devices)
        chunk = math.ceil(n_rows / n_dev)
        # Stream <= 2 GiB per H2D slice (~2 GiB / dim rows) to avoid 24 GiB single-shot copies.
        rows_per_step = max(1, (2 * 1024**3) // max(1, dim))
        shards: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
        for idx, dev in enumerate(devices):
            lo = idx * chunk
            hi = min(n_rows, lo + chunk)
            if lo >= hi:
                break
            n_local = hi - lo
            w_s = torch.empty((n_local, dim), dtype=weight.dtype, device=dev)
            sc_s = torch.empty((n_local, s_cols), dtype=torch.uint8, device=dev)
            for off in range(0, n_local, rows_per_step):
                end = min(n_local, off + rows_per_step)
                w_s[off:end].copy_(weight[lo + off : lo + end], non_blocking=(dev.type == "cuda"))
                sc_s[off:end].copy_(s_u8[lo + off : lo + end], non_blocking=(dev.type == "cuda"))
            shards.append((lo, hi, w_s, sc_s))
        self._shards = shards
        self._total_rows = n_rows
        self._dim = dim

    @torch.no_grad()
    def forward(self, indices: torch.Tensor, out_device: torch.device, out_dtype: torch.dtype) -> torch.Tensor:
        if len(self._shards) == 1:
            _, _, w, s = self._shards[0]
            idx = indices.to(device=w.device, dtype=torch.long)
            # Zero-copy uint8 view: PyTorch aten::embedding does not support float8_e4m3fn directly.
            vals = F.embedding(idx, w.view(torch.uint8)).view(w.dtype).float().unflatten(-1, (-1, self.block_size))
            sc = e8m0_to_float(F.embedding(idx, s)).unsqueeze(-1)
            out = (vals * sc).flatten(-2).to(out_dtype)
            return out.to(device=out_device, non_blocking=(out_device.type == "cuda"))

        flat = indices.reshape(-1)
        out_flat = torch.zeros((flat.numel(), self._dim), dtype=out_dtype, device=out_device)
        for lo, hi, w, s in self._shards:
            dev = w.device
            f_dev = flat.to(device=dev, dtype=torch.long)
            mask = (f_dev >= lo) & (f_dev < hi)
            pos = mask.nonzero(as_tuple=False).squeeze(-1)
            if pos.numel() == 0:
                continue
            local_ids = f_dev[pos] - lo
            vals = F.embedding(local_ids, w.view(torch.uint8)).view(w.dtype).float().unflatten(-1, (-1, self.block_size))
            sc = e8m0_to_float(F.embedding(local_ids, s)).unsqueeze(-1)
            gathered = (vals * sc).flatten(-2).to(out_dtype)
            out_flat.index_copy_(0, pos.to(device=out_device), gathered.to(device=out_device))
        return out_flat.view(*indices.shape, self._dim)


class DeepseekV41Engram(nn.Module):
    """DeepSeek-V4.1 conditional n-gram memory layer (exact match to `inference/model.py:Engram`)."""

    def __init__(self, cfg: DeepseekV41Config, layer_id: int, layout: EngramLayout, dtype: torch.dtype):
        super().__init__()
        self.layer_id = layer_id
        self.layer_hash_index = layout.layer_ids.index(layer_id)
        self.dim = cfg.hidden_size
        self.hc_mult = cfg.hc_mult
        self.eps = cfg.rms_norm_eps
        self.clamp_value = 1e-6
        self.embed = FrozenFP8EngramEmbedding()
        n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
        self.wkv = nn.Linear(n_hash_cols * layout.head_dim, self.dim * (self.hc_mult + 1), bias=False, dtype=dtype)
        self.q_weight = nn.Parameter(torch.ones(self.hc_mult, self.dim, dtype=dtype), requires_grad=False)
        self.k_weight = nn.Parameter(torch.ones(self.hc_mult, self.dim, dtype=dtype), requires_grad=False)

    def forward(self, x: torch.Tensor, hash_ids: torch.Tensor) -> torch.Tensor:
        dev = self.wkv.weight.device
        # Embed + wkv depend ONLY on input_ids and frozen weights.
        with torch.no_grad():
            emb = self.embed(hash_ids, out_device=dev, out_dtype=self.wkv.weight.dtype).flatten(-2)
            kv = self.wkv(emb)
            key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
            key = key.float().unflatten(-1, (self.hc_mult, self.dim))
            val_f = value.float().unsqueeze(-2)
            key_rstd = torch.rsqrt(key.square().mean(-1) + self.eps)
            wk = (self.q_weight.float() * self.k_weight.float()) * key
        h = x.float()
        h_rstd = torch.rsqrt(h.square().mean(-1) + self.eps)
        dot = (h * wk).sum(-1) * (h_rstd * key_rstd) * (self.dim ** -0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
        return (h + gate.unsqueeze(-1) * val_f).to(x.dtype)


# ---------------------------------------------------------------------------
# Norms, RoPE, Hyper-Connections (differentiable, non-inplace)
# ---------------------------------------------------------------------------

class DeepseekV41RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-20, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def precompute_freqs_cis(
    dim: int,
    seqlen: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: float,
    beta_slow: float,
    device: torch.device | None = None,
) -> torch.Tensor:
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    if original_seq_len > 0:
        def corrected_dim(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    t = torch.arange(seqlen, dtype=torch.float32, device=device)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Differentiable out-of-place rotary embedding matching DeepSeek-V4.1's adjacent-pair RoPE."""
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    if xc.ndim == 3:
        fc = fc.view(1, xc.size(1), xc.size(-1))
    else:
        fc = fc.view(1, xc.size(1), 1, xc.size(-1))
    return torch.view_as_real(xc * fc).flatten(-2).to(x.dtype)


def apply_rope_tail(x: torch.Tensor, rope_dim: int, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Apply RoPE to the last `rope_dim` channels out-of-place (autograd-safe)."""
    nope, rope = x.split([x.size(-1) - rope_dim, rope_dim], dim=-1)
    return torch.cat([nope, apply_rotary_emb(rope, freqs_cis, inverse=inverse)], dim=-1)


def hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact differentiable port of DeepSeek-V4.1's `hc_split_sinkhorn_kernel`."""
    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(mixes[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])
    comb = (
        mixes[..., 2 * hc_mult :].unflatten(-1, (hc_mult, hc_mult)) * hc_scale[2]
        + hc_base[2 * hc_mult :].unflatten(-1, (hc_mult, hc_mult))
    )
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


# ---------------------------------------------------------------------------
# CSA2 Compressor, Two-Level Indexer, Sparse Attention with attn_sink, GroupedWoA
# ---------------------------------------------------------------------------

def get_window_topk_idxs(window_size: int, bsz: int, seqlen: int, device: torch.device) -> torch.Tensor:
    end = torch.arange(seqlen, device=device).unsqueeze(1)
    idxs = (end - window_size + 1).clamp_min(0) + torch.arange(min(seqlen, window_size), device=device)
    idxs = torch.where(idxs > end, -1, idxs)
    return idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


class DeepseekV41Compressor(nn.Module):
    def __init__(self, cfg: DeepseekV41Config, layer_id: int, dtype: torch.dtype):
        super().__init__()
        self.compress_ratio = cfg.compress_ratios[layer_id]
        self.head_dim = cfg.head_dim
        self.norm = DeepseekV41RMSNorm(self.head_dim, cfg.rms_norm_eps, dtype=dtype)
        w_dt = torch.float32 if self.compress_ratio > 1 else dtype
        self.wkv = nn.Linear(cfg.hidden_size, self.head_dim, bias=False, dtype=w_dt)
        self.wgate = nn.Linear(cfg.hidden_size, self.head_dim, bias=False, dtype=torch.float32) if self.compress_ratio > 1 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor | None:
        _, seqlen, _ = x.shape
        ratio = self.compress_ratio
        if ratio == 1:
            return self.norm(self.wkv(x))
        if seqlen < ratio:
            return None
        cutoff = seqlen - (seqlen % ratio)
        xf = x[:, :cutoff, :].float()
        kv = self.wkv(xf).unflatten(1, (-1, ratio))
        score = self.wgate(xf).unflatten(1, (-1, ratio))
        pooled = (kv * score.softmax(dim=2)).sum(dim=2)
        return self.norm(pooled.to(x.dtype))


def _select_candidate_blocks(
    logits: torch.Tensor,
    compress_lens: torch.Tensor,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


class DeepseekV41Indexer(nn.Module):
    def __init__(self, cfg: DeepseekV41Config, layer_id: int, dtype: torch.dtype):
        super().__init__()
        self.owns_k = layer_id in cfg.kv_source_layer_ids
        self.compress_ratio = cfg.compress_ratios[layer_id]
        self.is_candidate_source = layer_id == cfg.candidate_source_layer_id
        self.uses_candidates = 0 <= cfg.candidate_source_layer_id < layer_id
        self.candidate_topk_blocks = cfg.candidate_topk_blocks
        self.candidate_block_size = cfg.candidate_block_size
        self.n_heads = cfg.index_n_heads
        self.index_head_dim = cfg.index_head_dim
        self.rope_head_dim = cfg.qk_rope_head_dim
        self.index_topk = cfg.index_topk
        self.softmax_scale = self.index_head_dim ** -0.5
        self.wq_b = nn.Linear(cfg.q_lora_rank, self.n_heads * self.index_head_dim, bias=False, dtype=dtype)
        self.weights_proj = nn.Linear(cfg.hidden_size, self.n_heads, bias=False, dtype=dtype)
        if self.owns_k:
            self.wk = nn.Linear(cfg.head_dim, self.index_head_dim, bias=False, dtype=dtype)
            self.k_norm = DeepseekV41RMSNorm(self.index_head_dim, cfg.rms_norm_eps, dtype=dtype)

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        latent: torch.Tensor | None,
        freqs_cis: torch.Tensor,
        offset: int,
        shared: dict,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        ratio, rd = self.compress_ratio, self.rope_head_dim
        compress_len = seqlen // ratio
        if self.owns_k and latent is not None:
            freqs_k = freqs_cis[: seqlen - (seqlen % ratio) : ratio]
            k = self.k_norm(self.wk(latent))
            k = apply_rope_tail(k, rd, freqs_k)
            shared["index_k"] = k
        if compress_len == 0:
            return torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=x.device)

        compress_lens = (torch.arange(1, seqlen + 1, device=x.device) // ratio).unsqueeze(-1)
        # Exact dense shortcut: when every causal compressed position fits inside `index_topk`
        # (and inside candidate blocks), top-k selects every reachable compressed position
        # deterministically with zero approximation.
        if (
            compress_len <= self.index_topk
            and not self.is_candidate_source
            and (not self.uses_candidates or shared.get("candidates") is None)
        ):
            grid = torch.arange(compress_len, device=x.device).unsqueeze(0).expand(seqlen, compress_len)
            idxs = torch.where(grid < compress_lens, grid + offset, -1).int()
            return idxs.unsqueeze(0).expand(bsz, -1, -1).contiguous()

        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.index_head_dim))
        q = apply_rope_tail(q, rd, freqs_cis[:seqlen])
        index_k = shared["index_k"].to(device=x.device, dtype=q.dtype)
        weights = self.weights_proj(x).float() * (self.softmax_scale * (self.n_heads ** -0.5))
        # Chunk query positions so long sequences (8k-32k) never materialize [B, S, H, T] FP32.
        q_chunk = 256
        use_tc = q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)
        k_t = index_k.transpose(-1, -2) if use_tc else index_k.float().transpose(-1, -2)
        score_chunks: list[torch.Tensor] = []
        for s0 in range(0, seqlen, q_chunk):
            s1 = min(seqlen, s0 + q_chunk)
            qc = q[:, s0:s1]
            # [B, C, H, D] @ [B, 1, D, T] -> [B, C, H, T]
            sc = torch.matmul(qc if use_tc else qc.float(), k_t.unsqueeze(1)).float()
            sc = (sc.relu_() * weights[:, s0:s1].unsqueeze(-1)).sum(dim=2)
            score_chunks.append(sc)
        index_score = torch.cat(score_chunks, dim=1)
        index_score.masked_fill_(torch.arange(compress_len, device=x.device) >= compress_lens, -torch.inf)

        if self.is_candidate_source:
            if compress_len <= self.candidate_topk_blocks * self.candidate_block_size:
                shared["candidates"] = None
            else:
                shared["candidates"] = _select_candidate_blocks(
                    index_score, compress_lens, self.candidate_topk_blocks, self.candidate_block_size,
                )
        elif self.uses_candidates and shared.get("candidates") is not None:
            index_score = index_score.masked_fill(~shared["candidates"].to(x.device), -torch.inf)

        topk = min(self.index_topk, compress_len)
        idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
        return torch.where(idxs < compress_lens, idxs + offset, -1).int()


class _SparseAttnWithSinkFn(torch.autograd.Function):
    """FlashAttention-style chunked custom autograd for MQA sparse attention with `attn_sink`.

    Saves only `(q, kv, attn_sink, topk_idxs, o, lse)` (~85x less activation VRAM than eager
    chunked autograd) while using BF16 Tensor Core GEMMs on CUDA and exact FP32 softmax + sink.
    """

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        softmax_scale: float,
        q_chunk: int,
    ) -> torch.Tensor:
        bsz, seqlen, n_heads, head_dim = q.shape
        k_len = topk_idxs.size(-1)
        sink = attn_sink.float().view(1, 1, n_heads, 1)
        use_tc = q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and kv.dtype == q.dtype
        out = torch.empty_like(q)
        lse = torch.empty((bsz, seqlen, n_heads), dtype=torch.float32, device=q.device)

        for s0 in range(0, seqlen, q_chunk):
            s1 = min(seqlen, s0 + q_chunk)
            c_len = s1 - s0
            q_c = q[:, s0:s1]  # [B, C, H, D]
            idx_c = topk_idxs[:, s0:s1]  # [B, C, K]
            valid = idx_c >= 0
            safe_idx = idx_c.clamp_min(0).long()
            kv_g = kv.gather(1, safe_idx.reshape(bsz, -1).unsqueeze(-1).expand(-1, -1, head_dim)).view(
                bsz, c_len, k_len, head_dim
            )
            if use_tc:
                scores = torch.matmul(q_c, kv_g.transpose(-1, -2)).float() * softmax_scale
            else:
                scores = torch.matmul(q_c.float(), kv_g.float().transpose(-1, -2)) * softmax_scale
            scores = scores.masked_fill(~valid.unsqueeze(2), -torch.inf)
            max_s = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
            exp_s = torch.where(valid.unsqueeze(2), torch.exp(scores - max_s), torch.zeros_like(scores))
            denom = exp_s.sum(dim=-1, keepdim=True) + torch.exp(sink - max_s)
            lse[:, s0:s1] = max_s.squeeze(-1) + torch.log(denom.squeeze(-1))
            probs = exp_s / denom
            if use_tc:
                out[:, s0:s1] = torch.matmul(probs.to(kv_g.dtype), kv_g)
            else:
                out[:, s0:s1] = torch.matmul(probs, kv_g.float()).to(kv_g.dtype)

        ctx.softmax_scale = softmax_scale
        ctx.q_chunk = q_chunk
        ctx.use_tc = use_tc
        ctx.save_for_backward(q, kv, attn_sink, topk_idxs, out, lse)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, kv, _attn_sink, topk_idxs, out, lse = ctx.saved_tensors
        bsz, seqlen, _n_heads, head_dim = q.shape
        k_len = topk_idxs.size(-1)
        softmax_scale = ctx.softmax_scale
        q_chunk = ctx.q_chunk
        use_tc = ctx.use_tc

        need_dq = ctx.needs_input_grad[0]
        need_dkv = ctx.needs_input_grad[1]
        dq = torch.zeros_like(q) if need_dq else None
        dkv_f32 = torch.zeros(kv.shape, dtype=torch.float32, device=kv.device) if need_dkv else None

        for s0 in range(0, seqlen, q_chunk):
            s1 = min(seqlen, s0 + q_chunk)
            c_len = s1 - s0
            q_c = q[:, s0:s1]
            do_c = grad_out[:, s0:s1]
            o_c = out[:, s0:s1]
            lse_c = lse[:, s0:s1]
            idx_c = topk_idxs[:, s0:s1]
            valid = idx_c >= 0
            safe_idx = idx_c.clamp_min(0).long()
            kv_g = kv.gather(1, safe_idx.reshape(bsz, -1).unsqueeze(-1).expand(-1, -1, head_dim)).view(
                bsz, c_len, k_len, head_dim
            )
            if use_tc:
                scores = torch.matmul(q_c, kv_g.transpose(-1, -2)).float() * softmax_scale
                dprobs = torch.matmul(do_c.to(kv_g.dtype), kv_g.transpose(-1, -2)).float()
            else:
                scores = torch.matmul(q_c.float(), kv_g.float().transpose(-1, -2)) * softmax_scale
                dprobs = torch.matmul(do_c.float(), kv_g.float().transpose(-1, -2))
            probs = torch.where(
                valid.unsqueeze(2),
                torch.exp(scores.masked_fill(~valid.unsqueeze(2), -torch.inf) - lse_c.unsqueeze(-1)),
                torch.zeros_like(scores),
            )
            # Because attn_sink contributes 0 to `o_c`, D_i = sum_k p_k * (do_i . v_k) = do_i . o_i holds exactly.
            d_scalar = (do_c.float() * o_c.float()).sum(dim=-1, keepdim=True)
            ds = (probs * (dprobs - d_scalar)) * softmax_scale
            if need_dq:
                if use_tc:
                    dq[:, s0:s1] = torch.matmul(ds.to(kv_g.dtype), kv_g).to(q.dtype)
                else:
                    dq[:, s0:s1] = torch.matmul(ds, kv_g.float()).to(q.dtype)
            if need_dkv:
                if use_tc:
                    dv_g = torch.matmul(probs.to(do_c.dtype).transpose(-1, -2), do_c).float()
                    dk_g = torch.matmul(ds.to(q_c.dtype).transpose(-1, -2), q_c).float()
                else:
                    dv_g = torch.matmul(probs.transpose(-1, -2), do_c.float())
                    dk_g = torch.matmul(ds.transpose(-1, -2), q_c.float())
                dkv_g = (dv_g + dk_g) * valid.unsqueeze(-1).float()
                for b in range(bsz):
                    dkv_f32[b].index_add_(0, safe_idx[b].reshape(-1), dkv_g[b].reshape(-1, head_dim))

        dkv = dkv_f32.to(kv.dtype) if need_dkv else None
        return dq, dkv, None, None, None, None


def sparse_attn_with_sink(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
    *,
    q_chunk: int = 256,
) -> torch.Tensor:
    """Exact differentiable MQA sparse attention with per-head `attn_sink` logit bias.

    Matches `inference/kernel.py:sparse_attn_kernel` with FlashAttention-style chunked
    recomputation so peak activation VRAM stays O(B*S*H*D) even at 16k+ sequence lengths.
    """
    return _SparseAttnWithSinkFn.apply(q, kv, attn_sink, topk_idxs, softmax_scale, q_chunk)


class DeepseekV41GroupedWoA(nn.Module):
    """Block-diagonal grouped `wo_a` projection (`[n_groups * o_lora_rank, group_dim]`)."""

    def __init__(self, n_groups: int, o_lora_rank: int, group_dim: int, dtype: torch.dtype):
        super().__init__()
        self.n_groups = n_groups
        self.o_lora_rank = o_lora_rank
        self.group_dim = group_dim
        self.weight = nn.Parameter(torch.empty((n_groups * o_lora_rank, group_dim), dtype=dtype), requires_grad=False)

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = o.shape[0], o.shape[1]
        o_g = o.view(bsz, seqlen, self.n_groups, self.group_dim)
        w = self.weight.view(self.n_groups, self.o_lora_rank, self.group_dim)
        return torch.einsum("bsgd,grd->bsgr", o_g, w).flatten(2)


class DeepseekV41Attention(nn.Module):
    def __init__(self, cfg: DeepseekV41Config, layer_id: int, dtype: torch.dtype):
        super().__init__()
        self.layer_id = layer_id
        self.n_heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.rope_head_dim = cfg.qk_rope_head_dim
        self.n_groups = cfg.o_groups
        self.o_lora_rank = cfg.o_lora_rank
        self.window_size = cfg.sliding_window
        self.compress_ratio = cfg.compress_ratios[layer_id] if layer_id < len(cfg.compress_ratios) else 0
        self.softmax_scale = self.head_dim ** -0.5

        self.attn_sink = nn.Parameter(torch.zeros(self.n_heads, dtype=torch.float32), requires_grad=False)
        self.wq_a = nn.Linear(cfg.hidden_size, cfg.q_lora_rank, bias=False, dtype=dtype)
        self.q_norm = DeepseekV41RMSNorm(cfg.q_lora_rank, cfg.rms_norm_eps, dtype=dtype)
        self.wq_b = nn.Linear(cfg.q_lora_rank, self.n_heads * self.head_dim, bias=False, dtype=dtype)
        self.wkv = nn.Linear(cfg.hidden_size, self.head_dim, bias=False, dtype=dtype)
        self.kv_norm = DeepseekV41RMSNorm(self.head_dim, cfg.rms_norm_eps, dtype=dtype)
        group_dim = (self.n_heads * self.head_dim) // self.n_groups
        self.wo_a = DeepseekV41GroupedWoA(self.n_groups, self.o_lora_rank, group_dim, dtype=dtype)
        self.wo_b = nn.Linear(self.n_groups * self.o_lora_rank, cfg.hidden_size, bias=False, dtype=dtype)

        self.is_kv_source = layer_id in cfg.kv_source_layer_ids
        self.is_index_source = layer_id in cfg.index_source_layer_ids
        self.compressor = DeepseekV41Compressor(cfg, layer_id, dtype=dtype) if self.is_kv_source else None
        self.indexer = DeepseekV41Indexer(cfg, layer_id, dtype=dtype) if self.is_index_source else None

        self._rope_orig_len = cfg.original_max_position_embeddings if self.compress_ratio else 0
        self._rope_theta = cfg.compress_rope_theta if self.compress_ratio else cfg.rope_theta
        self._rope_factor = cfg.rope_factor
        self._beta_fast = cfg.beta_fast
        self._beta_slow = cfg.beta_slow
        self._freqs_cache: torch.Tensor | None = None

    def _freqs(self, seqlen: int, device: torch.device) -> torch.Tensor:
        if self._freqs_cache is None or self._freqs_cache.size(0) < seqlen or self._freqs_cache.device != device:
            cap = max(seqlen, 4096)
            self._freqs_cache = precompute_freqs_cis(
                self.rope_head_dim,
                cap,
                self._rope_orig_len,
                self._rope_theta,
                self._rope_factor,
                self._beta_fast,
                self._beta_slow,
                device=device,
            )
        return self._freqs_cache[:seqlen]

    def precompute_compressed(self, x: torch.Tensor, shared: dict) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute & update `shared["compress_kv"]` / `shared["topk_idxs"]` outside checkpointing
        so checkpointed layers only take immutable positional tensor snapshots."""
        if not self.compress_ratio:
            return None, None
        bsz, seqlen, _ = x.shape
        freqs = self._freqs(seqlen, x.device)
        rd = self.rope_head_dim
        ratio = self.compress_ratio
        latent = self.compressor(x) if self.is_kv_source and self.compressor is not None else None
        if self.is_index_source and self.indexer is not None:
            with torch.no_grad():
                qr_idx = self.q_norm(self.wq_a(x))
                c_idxs = self.indexer(
                    x, qr_idx, latent.detach() if latent is not None else None, freqs, seqlen, shared
                )
            shared["topk_idxs"] = c_idxs
        else:
            c_idxs = shared.get("topk_idxs")
        if latent is not None:
            freqs_c = freqs[: seqlen - (seqlen % ratio) : ratio]
            c_kv = apply_rope_tail(latent, rd, freqs_c)
            shared["compress_kv"] = c_kv
        else:
            c_kv = shared.get("compress_kv")
        return c_kv, c_idxs

    def forward(
        self,
        x: torch.Tensor,
        shared: dict | None = None,
        *,
        c_kv: torch.Tensor | None = None,
        c_idxs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        freqs = self._freqs(seqlen, x.device)
        rd = self.rope_head_dim

        # Compute `wkv(x)` right after `wq_a(x)` (before `wq_b(qr)`) so `_NullspaceCollector`
        # aliases their shared `x` covariance across all 40 layers (~35% faster nullspace).
        qr = self.q_norm(self.wq_a(x))
        kv = self.kv_norm(self.wkv(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        q = apply_rope_tail(q, rd, freqs)
        kv = apply_rope_tail(kv, rd, freqs)
        topk_idxs = get_window_topk_idxs(self.window_size, bsz, seqlen, x.device)

        if self.compress_ratio:
            if shared is not None:
                c_kv, c_idxs = self.precompute_compressed(x, shared)
            if c_kv is not None and c_idxs is not None and c_idxs.size(-1) > 0:
                c_kv_cur = c_kv.to(device=x.device, dtype=kv.dtype)
                c_idxs_cur = c_idxs.to(device=x.device)
                kv = torch.cat([kv, c_kv_cur], dim=1)
                topk_idxs = torch.cat([topk_idxs, c_idxs_cur], dim=-1)

        o = sparse_attn_with_sink(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
        o = apply_rope_tail(o, rd, freqs, inverse=True)
        return self.wo_b(self.wo_a(o))


# ---------------------------------------------------------------------------
# Frozen MXFP4 Routed MoE + BF16 Shared Expert
# ---------------------------------------------------------------------------

def _clamped_swiglu_fwd(g_raw: torch.Tensor, u_raw: torch.Tensor, limit: float) -> torch.Tensor:
    g = g_raw.float()
    u = u_raw.float()
    if limit > 0:
        g = g.clamp(max=limit)
        u = u.clamp(min=-limit, max=limit)
    return F.silu(g) * u


def _clamped_swiglu_bwd(
    dact: torch.Tensor, g_raw: torch.Tensor, u_raw: torch.Tensor, limit: float
) -> tuple[torch.Tensor, torch.Tensor]:
    gf = g_raw.float()
    uf = u_raw.float()
    g = gf.clamp(max=limit) if limit > 0 else gf
    u = uf.clamp(min=-limit, max=limit) if limit > 0 else uf
    sig = torch.sigmoid(g)
    silu_g = g * sig
    du = dact * silu_g
    dg = dact * u * (sig * (1.0 + g * (1.0 - sig)))
    if limit > 0:
        dg = torch.where(gf < limit, dg, torch.zeros_like(dg))
        du = torch.where((uf > -limit) & (uf < limit), du, torch.zeros_like(du))
    return dg, du


class _FrozenDSV41ExpertsFn(torch.autograd.Function):
    """Exact differentiable forward/backward through frozen OCP MXFP4 SwiGLU experts."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        top_idx: torch.Tensor,
        top_w: torch.Tensor,
        w1_p: torch.Tensor,
        w1_s: torch.Tensor,
        w3_p: torch.Tensor,
        w3_s: torch.Tensor,
        w2_p: torch.Tensor,
        w2_s: torch.Tensor,
        swiglu_limit: float,
    ) -> torch.Tensor:
        # x: [T, H], top_idx: [T, K], top_w: [T, K]
        n_tok, hidden = x.shape
        k_act = top_idx.shape[1]
        in_dtype = x.dtype
        flat_e = top_idx.reshape(-1)
        flat_t = torch.arange(n_tok, device=x.device).unsqueeze(1).expand(n_tok, k_act).reshape(-1)
        flat_w = top_w.reshape(-1).float()

        order = torch.argsort(flat_e, stable=True)
        e_sorted = flat_e[order]
        t_sorted = flat_t[order]
        w_sorted = flat_w[order]

        uniq_e, counts = torch.unique_consecutive(e_sorted, return_counts=True)
        ends = torch.cumsum(counts, dim=0)
        starts = ends - counts
        max_m = int(counts.max().item()) if counts.numel() > 0 else 0
        x_sorted = x[t_sorted]

        use_fused = (
            ergo_quant._can_use_fused_grouped_mm(x_sorted, w1_p, w1_s, uniq_e)
            and ergo_quant._can_use_fused_grouped_mm(x_sorted, w3_p, w3_s, uniq_e)
            and ergo_quant._can_use_fused_grouped_mm(x_sorted, w2_p, w2_s, uniq_e)
        )
        if use_fused:
            e_i64 = uniq_e.to(torch.int64)
            s_i64 = starts.to(torch.int64)
            en_i64 = ends.to(torch.int64)
            g_raw = ergo_quant._fused_grouped_linear_ergo(x_sorted, w1_p, w1_s, e_i64, s_i64, en_i64, max_m)
            u_raw = ergo_quant._fused_grouped_linear_ergo(x_sorted, w3_p, w3_s, e_i64, s_i64, en_i64, max_m)
            act = _clamped_swiglu_fwd(g_raw, u_raw, swiglu_limit)
            h_in = (act * w_sorted.unsqueeze(-1)).to(in_dtype)
            out_sorted = ergo_quant._fused_grouped_linear_ergo(h_in, w2_p, w2_s, e_i64, s_i64, en_i64, max_m)
        else:
            inter = w1_p.shape[1]
            g_raw = torch.empty((x_sorted.shape[0], inter), dtype=in_dtype, device=x.device)
            u_raw = torch.empty((x_sorted.shape[0], inter), dtype=in_dtype, device=x.device)
            out_sorted = torch.empty((x_sorted.shape[0], hidden), dtype=in_dtype, device=x.device)
            starts_l = starts.tolist()
            ends_l = ends.tolist()
            for e_id, s0, s1 in zip(uniq_e.tolist(), starts_l, ends_l):
                xe = x_sorted[s0:s1]
                w1 = dequant_mxfp4_slice(w1_p[e_id], w1_s[e_id], in_dtype)
                w3 = dequant_mxfp4_slice(w3_p[e_id], w3_s[e_id], in_dtype)
                w2 = dequant_mxfp4_slice(w2_p[e_id], w2_s[e_id], in_dtype)
                ge = F.linear(xe, w1)
                ue = F.linear(xe, w3)
                g_raw[s0:s1] = ge
                u_raw[s0:s1] = ue
                ae = _clamped_swiglu_fwd(ge, ue, swiglu_limit)
                he = (ae * w_sorted[s0:s1].unsqueeze(-1)).to(in_dtype)
                out_sorted[s0:s1] = F.linear(he, w2)

        y = torch.zeros((n_tok, hidden), dtype=torch.float32, device=x.device)
        y.index_add_(0, t_sorted, out_sorted.float())

        ctx.swiglu_limit = swiglu_limit
        ctx.k_act = k_act
        ctx.n_tok = n_tok
        ctx.max_m = max_m
        ctx.use_fused = use_fused
        ctx.in_dtype = in_dtype
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[2]:
            ctx.save_for_backward(
                order, t_sorted, w_sorted, uniq_e, starts, ends, g_raw, u_raw,
                w1_p, w1_s, w3_p, w3_s, w2_p, w2_s,
            )
        return y.to(in_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            order, t_sorted, w_sorted, uniq_e, starts, ends, g_raw, u_raw,
            w1_p, w1_s, w3_p, w3_s, w2_p, w2_s,
        ) = ctx.saved_tensors
        in_dtype = ctx.in_dtype
        dy_sorted = grad_out[t_sorted].to(in_dtype)
        limit = ctx.swiglu_limit

        if ctx.use_fused:
            e_i64 = uniq_e.to(torch.int64)
            s_i64 = starts.to(torch.int64)
            en_i64 = ends.to(torch.int64)
            dh = ergo_quant._fused_grouped_matmul_ergo(dy_sorted, w2_p, w2_s, e_i64, s_i64, en_i64, ctx.max_m).float()
            act = _clamped_swiglu_fwd(g_raw, u_raw, limit)
            dw_sorted = (dh * act).sum(dim=-1)
            dact = dh * w_sorted.unsqueeze(-1)
            dg, du = _clamped_swiglu_bwd(dact, g_raw, u_raw, limit)
            dx1 = ergo_quant._fused_grouped_matmul_ergo(dg.to(in_dtype), w1_p, w1_s, e_i64, s_i64, en_i64, ctx.max_m)
            dx3 = ergo_quant._fused_grouped_matmul_ergo(du.to(in_dtype), w3_p, w3_s, e_i64, s_i64, en_i64, ctx.max_m)
            dx_sorted = dx1.float() + dx3.float()
        else:
            dx_sorted = torch.empty((dy_sorted.shape[0], grad_out.shape[1]), dtype=torch.float32, device=grad_out.device)
            dw_sorted = torch.empty((dy_sorted.shape[0],), dtype=torch.float32, device=grad_out.device)
            for e_id, s0, s1 in zip(uniq_e.tolist(), starts.tolist(), ends.tolist()):
                dye = dy_sorted[s0:s1]
                w2 = dequant_mxfp4_slice(w2_p[e_id], w2_s[e_id], in_dtype)
                dh = (dye @ w2).float()
                ge = g_raw[s0:s1]
                ue = u_raw[s0:s1]
                ae = _clamped_swiglu_fwd(ge, ue, limit)
                dw_sorted[s0:s1] = (dh * ae).sum(dim=-1)
                dact = dh * w_sorted[s0:s1].unsqueeze(-1)
                dg, du = _clamped_swiglu_bwd(dact, ge, ue, limit)
                w1 = dequant_mxfp4_slice(w1_p[e_id], w1_s[e_id], in_dtype)
                w3 = dequant_mxfp4_slice(w3_p[e_id], w3_s[e_id], in_dtype)
                dx_sorted[s0:s1] = (dg.to(in_dtype) @ w1).float() + (du.to(in_dtype) @ w3).float()

        dx = torch.zeros((ctx.n_tok, grad_out.shape[1]), dtype=torch.float32, device=grad_out.device)
        dx.index_add_(0, t_sorted, dx_sorted)
        dtop_w = torch.empty_like(dw_sorted)
        dtop_w.scatter_(0, order, dw_sorted)
        return (
            dx.to(in_dtype),
            None,
            dtop_w.view(ctx.n_tok, ctx.k_act),
            None, None, None, None, None, None, None,
        )


class DeepseekV41Gate(nn.Module):
    def __init__(self, cfg: DeepseekV41Config, dtype: torch.dtype):
        super().__init__()
        self.topk = cfg.num_experts_per_tok
        self.score_func = cfg.scoring_func
        self.gate_temp = cfg.gate_temp
        self.norm_topk_prob = cfg.norm_topk_prob
        self.route_scale = cfg.routed_scaling_factor
        self.weight = nn.Parameter(torch.empty((cfg.n_routed_experts, cfg.hidden_size), dtype=dtype), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(cfg.n_routed_experts, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = F.linear(x.float(), self.weight.float()) / self.gate_temp
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = F.softplus(scores).sqrt()
        indices = (scores + self.bias).topk(self.topk, dim=-1).indices
        weights = scores.gather(1, indices)
        if self.norm_topk_prob and self.topk > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.route_scale
        return weights, indices


class DeepseekV41SharedExpert(nn.Module):
    def __init__(self, cfg: DeepseekV41Config, dtype: torch.dtype):
        super().__init__()
        self.swiglu_limit = cfg.swiglu_limit
        self.w1 = nn.Linear(cfg.hidden_size, cfg.moe_intermediate_size, bias=False, dtype=dtype)
        self.w2 = nn.Linear(cfg.moe_intermediate_size, cfg.hidden_size, bias=False, dtype=dtype)
        self.w3 = nn.Linear(cfg.hidden_size, cfg.moe_intermediate_size, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        act = _clamped_swiglu_fwd(self.w1(x), self.w3(x), self.swiglu_limit)
        return self.w2(act.to(x.dtype))


class FrozenQuantizedDSV41MoE(nn.Module):
    def __init__(self, cfg: DeepseekV41Config, dtype: torch.dtype):
        super().__init__()
        self.dim = cfg.hidden_size
        self.n_experts = cfg.n_routed_experts
        self.inter_dim = cfg.moe_intermediate_size
        self.swiglu_limit = cfg.swiglu_limit
        self.gate = DeepseekV41Gate(cfg, dtype=dtype)
        self.shared_experts = DeepseekV41SharedExpert(cfg, dtype=dtype)
        self.register_buffer("w1_packed", None, persistent=False)
        self.register_buffer("w1_scale", None, persistent=False)
        self.register_buffer("w3_packed", None, persistent=False)
        self.register_buffer("w3_scale", None, persistent=False)
        self.register_buffer("w2_packed", None, persistent=False)
        self.register_buffer("w2_scale", None, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x_flat = x.reshape(-1, self.dim)
        weights, indices = self.gate(x_flat)
        y_routed = _FrozenDSV41ExpertsFn.apply(
            x_flat, indices, weights,
            self.w1_packed, self.w1_scale,
            self.w3_packed, self.w3_scale,
            self.w2_packed, self.w2_scale,
            self.swiglu_limit,
        )
        y = y_routed.float() + self.shared_experts(x_flat).float()
        return y.to(x.dtype).view(shape)


# ---------------------------------------------------------------------------
# Hyper-Connection Block & Full Model
# ---------------------------------------------------------------------------

class DeepseekV41Block(nn.Module):
    def __init__(self, cfg: DeepseekV41Config, layer_id: int, layout: EngramLayout | None, dtype: torch.dtype):
        super().__init__()
        self.layer_id = layer_id
        self.norm_eps = cfg.rms_norm_eps
        self.hc_mult = hc = cfg.hc_mult
        self.hc_sinkhorn_iters = cfg.hc_sinkhorn_iters
        self.hc_eps = cfg.hc_eps

        self.attn = DeepseekV41Attention(cfg, layer_id, dtype=dtype)
        self.ffn = FrozenQuantizedDSV41MoE(cfg, dtype=dtype)
        self.engram = (
            DeepseekV41Engram(cfg, layer_id, layout, dtype=dtype)
            if (layout is not None and layer_id in layout.layer_ids)
            else None
        )
        self.attn_norm = DeepseekV41RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype)
        self.ffn_norm = DeepseekV41RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype)

        mix_hc = (2 + hc) * hc
        hc_dim = hc * cfg.hidden_size
        self.hc_attn_fn = nn.Parameter(torch.empty((mix_hc, hc_dim), dtype=torch.float32), requires_grad=False)
        self.hc_ffn_fn = nn.Parameter(torch.empty((mix_hc, hc_dim), dtype=torch.float32), requires_grad=False)
        self.hc_attn_base = nn.Parameter(torch.zeros(mix_hc, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_base = nn.Parameter(torch.zeros(mix_hc, dtype=torch.float32), requires_grad=False)
        self.hc_attn_scale = nn.Parameter(torch.zeros(3, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_scale = nn.Parameter(torch.zeros(3, dtype=torch.float32), requires_grad=False)

    def hc_mixes(self, x: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor):
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(xf, fn) * rsqrt
        return hc_split_sinkhorn(mixes, scale, base, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps)

    @staticmethod
    def hc_pre(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        return torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2).to(x.dtype)

    @staticmethod
    def hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        y = post.unsqueeze(-1) * x.float().unsqueeze(-2) + torch.sum(
            comb.unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2
        )
        return y.to(x.dtype)

    def forward_with_compressed(
        self,
        x: torch.Tensor,
        pre_mix: torch.Tensor,
        c_kv: torch.Tensor | None,
        c_idxs: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = x
        attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        h = self.attn(self.attn_norm(self.hc_pre(x, pre_mix)), None, c_kv=c_kv, c_idxs=c_idxs)
        x = self.hc_post(h, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        h = self.ffn(self.ffn_norm(self.hc_pre(x, attn_pre)))
        x = self.hc_post(h, residual, ffn_post, ffn_comb)
        return x, ffn_pre

    def forward(self, x: torch.Tensor, pre_mix: torch.Tensor, shared: dict) -> tuple[torch.Tensor, torch.Tensor]:
        residual = x
        attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        h = self.attn(self.attn_norm(self.hc_pre(x, pre_mix)), shared)
        x = self.hc_post(h, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        h = self.ffn(self.ffn_norm(self.hc_pre(x, attn_pre)))
        x = self.hc_post(h, residual, ffn_post, ffn_comb)
        return x, ffn_pre


class DeepseekV41ModelForTraining(nn.Module):
    """Standalone DeepSeek-V4.1-Flash causal LM for Zero-SFT IPO attention LoRA training."""

    def __init__(
        self,
        cfg: DeepseekV41Config,
        engram_hasher: NgramHashComputer | None,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.dsv41_config = cfg
        self.config = SimpleNamespace(
            model_type=cfg.model_type,
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.hidden_size,
            num_hidden_layers=cfg.num_hidden_layers,
            use_cache=False,
        )
        self.hc_mult = cfg.hc_mult
        self.engram_hasher = engram_hasher
        self.layout = EngramLayout.from_config(cfg)

        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=dtype)
        self.embed.weight.requires_grad_(False)
        self.layers = nn.ModuleList([
            DeepseekV41Block(cfg, i, self.layout, dtype=dtype) for i in range(cfg.num_hidden_layers)
        ])
        self.norm = DeepseekV41RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=dtype)
        self.lm_head.weight.requires_grad_(False)
        self._gradient_checkpointing = False
        self._input_require_grads_handle = None

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def enable_input_require_grads(self) -> None:
        if self._input_require_grads_handle is not None:
            return

        def _make_inputs_require_grad(_module, _inp, out):
            if isinstance(out, torch.Tensor) and torch.is_grad_enabled() and not out.requires_grad:
                out.requires_grad_(True)

        self._input_require_grads_handle = self.embed.register_forward_hook(_make_inputs_require_grad)

    def gradient_checkpointing_enable(self, **_kwargs) -> None:
        self._gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self._gradient_checkpointing = False

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        engram_hashes = self.engram_hasher(input_ids) if self.engram_hasher is not None else None
        h = self.embed(input_ids.to(self.embed.weight.device))
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        pre_mix = h.new_full((h.shape[0], h.shape[1], self.hc_mult), 1.0 / self.hc_mult, dtype=torch.float32)

        shared: dict = {}
        use_ckpt = self._gradient_checkpointing and torch.is_grad_enabled()
        for layer in self.layers:
            dev = layer.attn_norm.weight.device
            if h.device != dev:
                h = h.to(device=dev)
                pre_mix = pre_mix.to(device=dev)
            if layer.engram is not None and engram_hashes is not None:
                h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :])
            if use_ckpt and h.requires_grad:
                # Snapshot immutable `(c_kv, c_idxs)` positional tensors BEFORE checkpointing
                # so downstream source layers overwriting `shared` never corrupt backward
                # recomputation of upstream layers, and ALL 40 layers are checkpointed safely.
                if layer.attn.compress_ratio:
                    if layer.attn.is_kv_source or layer.attn.is_index_source:
                        attn_in = layer.attn_norm(layer.hc_pre(h, pre_mix))
                        c_kv, c_idxs = layer.attn.precompute_compressed(attn_in, shared)
                    else:
                        c_kv = shared.get("compress_kv")
                        c_idxs = shared.get("topk_idxs")
                else:
                    c_kv, c_idxs = None, None
                h, pre_mix = torch.utils.checkpoint.checkpoint(
                    layer.forward_with_compressed, h, pre_mix, c_kv, c_idxs, use_reentrant=False,
                )
            else:
                h, pre_mix = layer(h, pre_mix, shared)

        norm_dev = self.norm.weight.device
        if h.device != norm_dev:
            h = h.to(device=norm_dev)
            pre_mix = pre_mix.to(device=norm_dev)
        h = DeepseekV41Block.hc_pre(h, pre_mix)
        return self.norm(h)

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
        h = self.forward_hidden(input_ids)

        if logits_to_keep is not None:
            if isinstance(logits_to_keep, int):
                h = h[:, :0, :] if logits_to_keep == 0 else h[:, -logits_to_keep:, :]
            else:
                idx = logits_to_keep.to(device=h.device, dtype=torch.long)
                h = h.index_select(1, idx)

        head_dev = self.lm_head.weight.device
        if h.device != head_dev:
            h = h.to(device=head_dev)
        logits = F.linear(h.to(self.lm_head.weight.dtype), self.lm_head.weight).float()
        return SimpleNamespace(logits=logits)


# ---------------------------------------------------------------------------
# Checkpoint detection & fast parallel loader
# ---------------------------------------------------------------------------

def is_quantized_release(model_path: str) -> bool:
    """Whether `model_path` is a local DeepSeek-V4.1 mixed FP8/MXFP4 safetensors checkpoint."""
    p = Path(model_path)
    cfg_p = p / "config.json"
    if not cfg_p.is_file():
        return False
    try:
        cfg = json.loads(cfg_p.read_text())
    except Exception:
        return False
    if cfg.get("model_type") not in ("deepseek_v41", "deepseek_v41_text"):
        return False
    return (p / "model.safetensors.index.json").is_file() or (p / "model.safetensors").is_file()


def _should_use_engram_hbm(devices: list[torch.device]) -> bool:
    """Keep 189 GiB Engram tables in GPU HBM when total VRAM >= 640 GiB (e.g. 4x B200/B300)."""
    env = os.environ.get("SPELLBREAKER_ENGRAM_MMAP", "").strip().lower()
    if env in ("1", "true", "yes"):
        return False
    if env in ("0", "false", "no"):
        return len(devices) > 0 and all(d.type == "cuda" for d in devices)
    if not devices or any(d.type != "cuda" for d in devices):
        return False
    total_gib = sum(torch.cuda.get_device_properties(d).total_memory / (1024 ** 3) for d in devices)
    return total_gib >= _ENGRAM_HBM_MIN_TOTAL_GIB


def load_quantized_for_training(
    model_path: str,
    dtype: torch.dtype = torch.bfloat16,
    *,
    tokenizer=None,
) -> DeepseekV41ModelForTraining:
    """Load DeepSeek-V4.1-Flash for Zero-SFT IPO attention LoRA training with frozen MXFP4
    routed experts, BF16 attention/shared-experts, and HBM-sharded (or zero-copy mmap) Engram."""
    t0 = time.time()
    rel = Path(model_path)
    raw_cfg = json.loads((rel / "config.json").read_text())
    cfg = DeepseekV41Config.from_dict(raw_cfg)
    weight_map = targets._shard_index(rel)

    from .. import models as _models

    layout = EngramLayout.from_config(cfg)
    hasher = None
    if layout is not None:
        tok = (
            tokenizer
            if tokenizer is not None
            else AutoTokenizer.from_pretrained(model_path, **_models.tokenizer_kwargs(model_path))
        )
        token_map, comp_vocab = build_compressed_token_map(tok)
        hasher = NgramHashComputer(cfg, layout, token_map, comp_vocab)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devices = [torch.device(f"cuda:{i}") for i in range(n_gpus)] if n_gpus > 0 else [torch.device("cpu")]
    use_engram_hbm = _should_use_engram_hbm(devices)
    if hasher is not None and use_engram_hbm and devices[0].type == "cuda":
        hasher = hasher.to(devices[0])

    def dev_for_layer(layer_idx: int) -> torch.device:
        if len(devices) == 1:
            return devices[0]
        per = math.ceil(cfg.num_hidden_layers / len(devices))
        return devices[min(len(devices) - 1, layer_idx // per)]

    with torch.device("meta"):
        model = DeepseekV41ModelForTraining(cfg, engram_hasher=None, dtype=dtype)
    model.engram_hasher = hasher

    # Pre-allocate stacked 3D MXFP4 expert buffers on each layer's target device.
    for i, layer in enumerate(model.layers):
        dev = dev_for_layer(i)
        moe = layer.ffn
        e, inter, h = cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.hidden_size
        moe.w1_packed = torch.empty((e, inter, h // 2), dtype=torch.uint8, device=dev)
        moe.w1_scale = torch.empty((e, inter, h // 32), dtype=torch.uint8, device=dev)
        moe.w3_packed = torch.empty((e, inter, h // 2), dtype=torch.uint8, device=dev)
        moe.w3_scale = torch.empty((e, inter, h // 32), dtype=torch.uint8, device=dev)
        moe.w2_packed = torch.empty((e, h, inter // 2), dtype=torch.uint8, device=dev)
        moe.w2_scale = torch.empty((e, h, inter // 32), dtype=torch.uint8, device=dev)

    # Group checkpoint keys by shard, skipping unused MTP and vision tensors.
    by_shard: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        if k.startswith(("mtp.", "vision.", "aligner.", "image_")):
            continue
        by_shard.setdefault(sh, []).append(k)

    # Identify paired 32x32 block-FP8 linear keys (`*.weight` + `*.scale`), excluding experts & engram.embed.
    scale_keys = {k for k in weight_map if k.endswith(".scale")}
    fp8_linear_bases: set[str] = set()
    for sk in scale_keys:
        base = sk[:-6]
        if ".experts." in base or base.endswith(".engram.embed") or base.startswith("mtp."):
            continue
        if f"{base}.weight" in weight_map:
            fp8_linear_bases.add(base)

    pending_fp8: dict[str, dict[str, torch.Tensor]] = {}
    pending_engram: dict[int, dict[str, torch.Tensor]] = {}
    state_lock = threading.Lock()

    def _assign_param(mod_path: str, tensor: torch.Tensor, dev: torch.device, target_dtype: torch.dtype | None = None):
        if mod_path == "embed.weight":
            model.embed.weight = nn.Parameter(
                tensor.to(device=dev, dtype=dtype, non_blocking=(dev.type == "cuda")).contiguous(),
                requires_grad=False,
            )
            return
        if mod_path == "head.weight":
            model.lm_head.weight = nn.Parameter(
                tensor.to(device=dev, dtype=dtype, non_blocking=(dev.type == "cuda")).contiguous(),
                requires_grad=False,
            )
            return
        parent, attr = targets._parent_and_attr(model, mod_path)
        old = getattr(parent, attr, None)
        dt = target_dtype if target_dtype is not None else (old.dtype if isinstance(old, torch.Tensor) else dtype)
        t_dev = tensor.to(device=dev, dtype=dt, non_blocking=(dev.type == "cuda")).contiguous()
        setattr(parent, attr, nn.Parameter(t_dev, requires_grad=False))

    def _target_dev_for_key(k: str) -> torch.device:
        if k in ("head.weight", "norm.weight"):
            return devices[-1]
        if k.startswith("layers."):
            return dev_for_layer(int(k.split(".", 2)[1]))
        return devices[0]

    def _drop_page_cache(path: Path) -> None:
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                fd = os.open(str(path), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass

    def _load_one_shard(item: tuple[str, list[str]]) -> None:
        shard, keys = item
        shard_path = rel / shard
        is_engram_shard = any(".engram.embed." in k for k in keys)
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in keys:
                m_exp = _EXPERT_KEY_RE.match(k)
                if m_exp is not None:
                    l_idx, e_idx, proj, kind = int(m_exp.group(1)), int(m_exp.group(2)), m_exp.group(3), m_exp.group(4)
                    moe = model.layers[l_idx].ffn
                    t = f.get_tensor(k)
                    buf = getattr(moe, f"{proj}_{'packed' if kind == 'weight' else 'scale'}")
                    buf[e_idx].copy_(t.view(torch.uint8), non_blocking=(buf.device.type == "cuda"))
                    continue

                if ".engram.embed." in k:
                    l_idx = int(k.split(".", 2)[1])
                    field = k.rsplit(".", 1)[1]
                    t = f.get_tensor(k)
                    bag = None
                    with state_lock:
                        slot = pending_engram.setdefault(l_idx, {})
                        slot[field] = t
                        if "weight" in slot and "scale" in slot:
                            bag = pending_engram.pop(l_idx)
                    if bag is not None:
                        eng_emb = model.layers[l_idx].engram.embed
                        if use_engram_hbm:
                            eng_emb.load_sharded(bag["weight"], bag["scale"], devices)
                            del bag
                        else:
                            eng_emb.load_single(bag["weight"], bag["scale"])
                    continue

                if k.endswith(".weight") and k[:-7] in fp8_linear_bases:
                    base = k[:-7]
                    t = f.get_tensor(k)
                    bag = None
                    with state_lock:
                        slot = pending_fp8.setdefault(base, {})
                        slot["weight"] = t
                        if "scale" in slot:
                            bag = pending_fp8.pop(base)
                    if bag is not None:
                        dev = _target_dev_for_key(k)
                        w_bf16 = dequant_block_fp8_e8m0(bag["weight"].to(dev), bag["scale"].to(dev), out_dtype=dtype)
                        with state_lock:
                            _assign_param(f"{base}.weight", w_bf16, dev, target_dtype=dtype)
                    continue

                if k.endswith(".scale") and k[:-6] in fp8_linear_bases:
                    base = k[:-6]
                    t = f.get_tensor(k)
                    bag = None
                    with state_lock:
                        slot = pending_fp8.setdefault(base, {})
                        slot["scale"] = t
                        if "weight" in slot:
                            bag = pending_fp8.pop(base)
                    if bag is not None:
                        dev = _target_dev_for_key(k)
                        w_bf16 = dequant_block_fp8_e8m0(bag["weight"].to(dev), bag["scale"].to(dev), out_dtype=dtype)
                        with state_lock:
                            _assign_param(f"{base}.weight", w_bf16, dev, target_dtype=dtype)
                    continue

                if k.endswith(".ffn.gate.bias_vl"):
                    continue  # text-only training uses `.ffn.gate.bias`

                t = f.get_tensor(k)
                dev = _target_dev_for_key(k)
                with state_lock:
                    _assign_param(k, t, dev)
        # Drop page cache for shards copied to GPU so 475 GiB doesn't pressure 256 GiB host RAM.
        if not (is_engram_shard and not use_engram_hbm):
            _drop_page_cache(shard_path)

    shard_items = sorted(by_shard.items())
    max_workers = max(1, min(4, len(shard_items)))
    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            list(pool.map(_load_one_shard, shard_items))
    else:
        for item in shard_items:
            _load_one_shard(item)

    if devices[0].type == "cuda":
        for d in devices:
            torch.cuda.synchronize(d)

    if pending_fp8:
        raise RuntimeError(f"deepseek_v41_quant: incomplete block-FP8 pairs: {sorted(pending_fp8)[:5]}")
    if pending_engram:
        raise RuntimeError(f"deepseek_v41_quant: incomplete engram tables: {sorted(pending_engram)}")
    meta_left = [
        name for name, p in list(model.named_parameters()) + list(model.named_buffers())
        if p.device.type == "meta"
    ]
    if meta_left:
        raise RuntimeError(
            f"deepseek_v41_quant: {len(meta_left)} tensor(s) still on meta after load (first 5: {meta_left[:5]})"
        )

    # Auto-enable selective activation checkpointing only when free VRAM per GPU < 64 GiB.
    if devices[0].type == "cuda":
        min_free_gib = min(torch.cuda.mem_get_info(d)[0] for d in devices) / (1024 ** 3)
        if min_free_gib < 64.0:
            model.gradient_checkpointing_enable()

    model.eval()
    mode_s = "HBM-sharded" if use_engram_hbm else "zero-copy mmap"
    print(
        f"[deepseek_v41_quant] Loaded {model_path} across {len(devices)} device(s) "
        f"(engram={mode_s}, ckpt={model._gradient_checkpointing}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return model
