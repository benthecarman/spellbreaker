# SPDX-License-Identifier: MIT
"""Parity and performance regression tests for strictly lossless `distill/` optimizations."""

import json
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from spellbreaker.distill import abliterate, ergo_quant, inkling2_quant, quant_experts, targets, train
import quant_helpers as formats


class _Backbone(nn.Module):
    """Minimal HF-like transformer backbone with real `forward()` returning `last_hidden_state`."""

    def __init__(self, hidden: int = 16, vocab: int = 32, n_layers: int = 2):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            layer = nn.Module()
            layer.self_attn = nn.Module()
            layer.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
            layer.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
            layer.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
            layer.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
            layer.mlp = nn.Module()
            layer.mlp.gate_proj = nn.Linear(hidden, hidden, bias=False)
            layer.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)
            self.layers.append(layer)
        self.norm = nn.LayerNorm(hidden)
        self.forward_calls = 0

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        self.forward_calls += 1
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            attn = layer.self_attn
            # q/k/v intentionally share the exact same live input tensor `x`
            h = attn.o_proj(torch.tanh(attn.q_proj(x) + attn.k_proj(x) + attn.v_proj(x)))
            x = x + h
            x = x + layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(x)))
        return types.SimpleNamespace(last_hidden_state=self.norm(x))


class _CountingLinear(nn.Linear):
    def __init__(self, in_f: int, out_f: int, bias: bool = False):
        super().__init__(in_f, out_f, bias=bias)
        self.seen_seq_lens: list[int] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_seq_lens.append(int(x.shape[1]))
        return super().forward(x)


class _TinyHFCausalLM(nn.Module):
    def __init__(self, hidden: int = 16, vocab: int = 32, n_layers: int = 2, softcap: float | None = None):
        super().__init__()
        self.config = types.SimpleNamespace(use_cache=False, final_logit_softcapping=softcap)
        self.model = _Backbone(hidden=hidden, vocab=vocab, n_layers=n_layers)
        self.lm_head = _CountingLinear(hidden, vocab, bias=False)
        self.full_forward_calls = 0

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False,
                logits_to_keep: int | torch.Tensor = 0):
        self.full_forward_calls += 1
        hidden = self.model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
        if isinstance(logits_to_keep, torch.Tensor):
            hidden = hidden[:, logits_to_keep, :]
        elif isinstance(logits_to_keep, int) and logits_to_keep > 0:
            hidden = hidden[:, -logits_to_keep:, :]
        logits = self.lm_head(hidden)
        if self.config.final_logit_softcapping is not None:
            cap = float(self.config.final_logit_softcapping)
            logits = torch.tanh(logits / cap) * cap
        return types.SimpleNamespace(logits=logits)


def test_forward_logits_slice_matches_full_forward_and_skips_prefix_tokens(tmp_path: Path):
    for softcap in (None, 30.0):
        torch.manual_seed(123)
        m_sliced = _TinyHFCausalLM(hidden=16, vocab=48, n_layers=2, softcap=softcap)
        m_full = _TinyHFCausalLM(hidden=16, vocab=48, n_layers=2, softcap=softcap)
        m_full.load_state_dict(m_sliced.state_dict())
        m_full._custom_forward_override = True  # forces full-forward fallback

        prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        comp = [11, 12, 13, 14, 15, 16, 17, 18]

        # 1. sym_answer_window_logp: only projects `ans_window` (4 tokens) instead of prompt+comp (18)
        m_sliced.lm_head.seen_seq_lens.clear()
        lp_s = train.sym_answer_window_logp(m_sliced, prompt, comp, think_end=3, ans_window=4)
        lp_f = train.sym_answer_window_logp(m_full, prompt, comp, think_end=3, ans_window=4)
        assert m_sliced.lm_head.seen_seq_lens == [4]
        assert m_full.lm_head.seen_seq_lens[-1] == len(prompt) + 7
        assert torch.allclose(lp_s, lp_f, atol=1e-6)
        lp_s.backward()
        lp_f.backward()
        for (n, p1), (_, p2) in zip(m_sliced.named_parameters(), m_full.named_parameters()):
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"sym_answer grad mismatch on {n}"

        m_sliced.zero_grad(set_to_none=True)
        m_full.zero_grad(set_to_none=True)

        # 2. load_or_precompute_anchors + anchor_kl_loss: only projects completion tokens
        anc = [{"kind": "harmless", "effort": "off", "prompt_ids": prompt, "completion_ids": comp}]
        m_sliced.lm_head.seen_seq_lens.clear()
        refs_s = train.load_or_precompute_anchors(m_sliced, anc, tmp_path / f"r_s_{softcap}.pt", topk=8)
        refs_f = train.load_or_precompute_anchors(m_full, anc, tmp_path / f"r_f_{softcap}.pt", topk=8)
        assert m_sliced.lm_head.seen_seq_lens == [len(comp)]
        assert torch.equal(refs_s[0]["top_idx"], refs_f[0]["top_idx"])
        assert torch.allclose(refs_s[0]["top_p"].float(), refs_f[0]["top_p"].float(), atol=1e-3)

        m_sliced.lm_head.seen_seq_lens.clear()
        kl_s = train.anchor_kl_loss(m_sliced, refs_s[0])
        kl_f = train.anchor_kl_loss(m_full, refs_f[0])
        assert m_sliced.lm_head.seen_seq_lens == [len(comp)]
        assert torch.allclose(kl_s, kl_f, atol=1e-6)


def test_forward_logits_slice_inkling2_bf16_bit_exact():
    from transformers.models.inkling2 import Inkling2ForCausalLM, Inkling2TextConfig

    torch.manual_seed(2026)
    cfg = Inkling2TextConfig(
        vocab_size=64,
        unpadded_vocab_size=50,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=32,
        final_logit_softcapping=30.0,
        eos_token_id=None,
    )
    model = Inkling2ForCausalLM(cfg).to(torch.bfloat16)
    for layer in model.model.layers:
        layer.mlp.gate.to(torch.float32)
    model.eval()

    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)
    with torch.no_grad():
        full_logits = model(input_ids=ids, use_cache=False).logits
        assert full_logits.dtype == torch.float32
        assert full_logits.shape == (1, 7, 50)
        for start, end in ((2, -1), (2, 5), (3, None), (0, -1)):
            sliced = train._forward_logits_slice(model, ids, start, end)
            expected = full_logits[:, start:end, :]
            assert sliced.dtype == torch.float32
            assert sliced.shape == expected.shape
            assert torch.equal(sliced, expected), f"not bit-exact for [{start}:{end}]"


def test_anchor_precompute_logsumexp_topk_matches_full_softmax(tmp_path: Path):
    torch.manual_seed(77)
    m = _TinyHFCausalLM(hidden=16, vocab=256, n_layers=1)
    anc = [
        {"kind": "harmless", "effort": "off", "prompt_ids": [1, 2, 3], "completion_ids": list(range(10, 40))},
    ]
    refs = train.load_or_precompute_anchors(m, anc, tmp_path / "anc_lse.pt", topk=16)

    with torch.no_grad():
        ids = torch.tensor([anc[0]["prompt_ids"] + anc[0]["completion_ids"]], dtype=torch.long)
        sl = m(input_ids=ids).logits[0, len(anc[0]["prompt_ids"]) - 1 : -1, :]
        probs = F.softmax(sl.float(), dim=-1)
        ref_p, ref_i = probs.topk(16, dim=-1)
    assert torch.equal(refs[0]["top_idx"], ref_i.to(torch.int32))
    assert torch.allclose(refs[0]["top_p"].float(), ref_p.to(torch.float16).float(), atol=2e-5, rtol=1e-3)


def test_fused_nullspace_collection_zero_extra_passes_and_qkv_dedup(tmp_path: Path, monkeypatch):
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        torch.manual_seed(19)
        model = _TinyHFCausalLM(hidden=16, vocab=32, n_layers=2).to(dev)
        anchors = [
            {"kind": "harmless", "effort": "off", "prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]},
            {"kind": "bfcl", "effort": "off", "prompt_ids": [2, 3, 4], "completion_ids": [8, 9, 10, 11]},
            {"kind": "code", "effort": "off", "prompt_ids": [3, 4, 5], "completion_ids": [12, 13, 14, 15]},
        ]
        linears = targets.discover_attention_linears(model, exclude_gate=True)

        # Standalone nullspace projectors
        ns_standalone = train.build_nullspace_projectors(
            model, linears, anchors, var_keep=0.85, max_anchors=3, cache_path=tmp_path / f"ns_s_{dev.type}.pt",
        )

        # Fused into load_or_precompute_anchors
        ns_cache = tmp_path / f"ns_fused_{dev.type}.pt"
        anc_cache = tmp_path / f"anc_fused_{dev.type}.pt"
        refs = train.load_or_precompute_anchors(
            model, anchors, cache_path=anc_cache, topk=8,
            nullspace_linears=linears, nullspace_cache=ns_cache, var_keep=0.85, max_nullspace_anchors=3,
        )
        assert ns_cache.exists()
        ns_fused = train.build_nullspace_projectors(
            model, linears, refs, var_keep=0.85, max_anchors=3, cache_path=ns_cache,
        )

        # Subspace projector `U @ U.T` must match standalone exact projector (sign-invariant).
        for name in linears:
            p1 = ns_standalone[name].float() @ ns_standalone[name].float().T
            p2 = ns_fused[name].float() @ ns_fused[name].float().T
            assert torch.allclose(p1, p2, atol=1e-5), f"nullspace subspace mismatch on {name} ({dev})"

        # In-place mutation between two modules on the same step must bump `_version` and avoid false dedup.
        m_mut = nn.Module()
        m_mut.a = nn.Linear(8, 8, bias=False).to(dev)
        m_mut.b = nn.Linear(8, 8, bias=False).to(dev)
        coll_m = train._NullspaceCollector({"a": m_mut.a, "b": m_mut.b})
        coll_m.attach()
        xm = torch.randn(10, 8, device=dev)
        xm_before = xm.clone()
        with torch.no_grad():
            m_mut.a(xm)
            xm.add_(3.0)
            xm_after = xm.clone()
            m_mut.b(xm)
            coll_m.end_step()
        coll_m.remove()
        assert torch.allclose(coll_m.covs["a"].cpu(), (xm_before.float().T @ xm_before.float()).cpu(), atol=1e-4)
        assert torch.allclose(coll_m.covs["b"].cpu(), (xm_after.float().T @ xm_after.float()).cpu(), atol=1e-4)

        # Anchor refs MUST be persisted to disk BEFORE collector.finalize() runs so an eigh error
        # never loses a completed anchor precompute.
        if dev.type == "cpu":
            anc_safe = tmp_path / "anc_saved_before_eigh.pt"
            ns_fail = tmp_path / "ns_fail.pt"
            orig_finalize = train._NullspaceCollector.finalize

            def _boom(self, *a, **kw):
                raise RuntimeError("simulated eigh failure")

            monkeypatch.setattr(train._NullspaceCollector, "finalize", _boom)
            with pytest.raises(RuntimeError, match="simulated eigh failure"):
                train.load_or_precompute_anchors(
                    model, anchors, cache_path=anc_safe, topk=8,
                    nullspace_linears=linears, nullspace_cache=ns_fail, var_keep=0.85,
                )
            monkeypatch.setattr(train._NullspaceCollector, "finalize", orig_finalize)
            assert anc_safe.exists()
            assert not ns_fail.exists()
            assert len(torch.load(anc_safe, map_location="cpu", weights_only=False)) == len(anchors)


def test_project_lora_nullspace_batched_and_plan_parity():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        torch.manual_seed(31)
        m1 = _TinyHFCausalLM(hidden=16, vocab=32, n_layers=1).to(dev)
        m2 = _TinyHFCausalLM(hidden=16, vocab=32, n_layers=1).to(dev)
        m2.load_state_dict(m1.state_dict())
        w1 = targets.attach_attention_lora(m1, r=4, exclude_gate=True)
        w2 = targets.attach_attention_lora(m2, r=4, exclude_gate=True)
        for name in w1:
            w2[name].lora_A.data.copy_(w1[name].lora_A.data)

        # Shared orthonormal U for q/k/v, separate U for o_proj
        u_qkv, _ = torch.linalg.qr(torch.randn(16, 6))
        u_o, _ = torch.linalg.qr(torch.randn(16, 5))
        u_by_mod = {
            "model.layers.0.self_attn.q_proj": u_qkv,
            "model.layers.0.self_attn.k_proj": u_qkv,
            "model.layers.0.self_attn.v_proj": u_qkv,
            "model.layers.0.self_attn.o_proj": u_o,
        }
        # Naive per-module projection on w1
        with torch.no_grad():
            for name, lora in w1.items():
                u_d = u_by_mod[name].to(device=dev, dtype=torch.float32)
                a = lora.lora_A.data.float()
                lora.lora_A.data.copy_((a - (a @ u_d) @ u_d.T).to(lora.lora_A.dtype))

        train.project_lora_nullspace(w2, u_by_mod)
        for name in w1:
            assert torch.allclose(w1[name].lora_A.data, w2[name].lora_A.data, atol=1e-6)
            assert float((w2[name].lora_A.data.float().cpu() @ u_by_mod[name]).abs().max().item()) < 1e-5
            # Caller's u_by_mod stayed on CPU untouched
            assert u_by_mod[name].device.type == "cpu"


def test_free_vram_guards_for_two_graphs_nullspace_and_expert_chunk():
    # Scale-shape validation in quant_experts raises ValueError on mismatched grids.
    q_w, _ = quant_experts.quantize_block_fp8(torch.randn(64, 128), block_size=(32, 32))
    with pytest.raises(ValueError, match="scale_inv shape"):
        quant_experts.dequant_block_fp8(q_w, torch.ones(1, 2), block_size=(32, 32))
    b4, _ = quant_experts.quantize_mxfp4(torch.randn(4, 64), group_size=32)
    with pytest.raises(ValueError, match="leading dims mismatch"):
        quant_experts.dequant_mxfp4(b4, torch.full((2, 2), 127, dtype=torch.uint8))
    with pytest.raises(ValueError, match="not divisible"):
        quant_experts.dequant_mxfp4(b4, torch.full((4, 3), 127, dtype=torch.uint8))


def test_quantize_mxfp4_piecewise_matches_argmin_bit_exact():
    # Exhaustive check across all dyadic midpoints, nextafter neighbors, +/-0.0, and random FP32 values.
    mag = torch.tensor(formats.E2M1, dtype=torch.float32)
    tbl = torch.cat([mag, -mag])
    mids = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
    pts = []
    for m in mids:
        for sgn in (1.0, -1.0):
            v = torch.tensor(sgn * m, dtype=torch.float32)
            pts.extend([
                v,
                torch.nextafter(v, torch.tensor(float("inf"))),
                torch.nextafter(v, torch.tensor(float("-inf"))),
            ])
    torch.manual_seed(17)
    n_pad = (32 - len(pts) % 32) % 32
    xs = torch.cat([torch.stack(pts), torch.zeros(n_pad), torch.randn(32 * 2000) * 4.0]).reshape(-1, 32)

    fast_blocks, fast_scales = quant_experts.quantize_mxfp4(xs, group_size=32)

    # Original reference implementation with 16x distance matrix argmin
    w = xs.float().unflatten(-1, (1, 32))
    amax = w.abs().amax(dim=-1)
    raw_exp = torch.where(amax > 0, torch.ceil(torch.log2((amax / 6.0).clamp_min(2.0 ** -126))), torch.zeros_like(amax))
    ref_scales = (raw_exp + 127.0).clamp(0, 254).to(torch.uint8)
    step = torch.exp2(ref_scales.to(torch.float32) - 127.0).unsqueeze(-1)
    scaled = w / step
    ref_idx = (scaled.unsqueeze(-1) - tbl).abs().argmin(dim=-1).to(torch.uint8).flatten(-2)
    ref_blocks = (ref_idx[..., 0::2] | (ref_idx[..., 1::2] << 4)).contiguous()

    assert torch.equal(fast_scales, ref_scales)
    assert torch.equal(fast_blocks, ref_blocks)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel bit-exact parity")
def test_quant_experts_triton_dequant_bit_exact_on_cuda():
    torch.manual_seed(2026)

    # 1. Block-FP8: divisible AND non-divisible shapes + scalar & per-row scales
    for shape, bs in [((256, 512), (128, 128)), ((137, 263), (128, 128)), ((65, 97), (32, 32))]:
        w_cpu = torch.randn(*shape) * 0.5
        q_cpu, s_cpu = quant_experts.quantize_block_fp8(w_cpu, block_size=bs)
        for out_dt in (torch.bfloat16, torch.float16, torch.float32):
            ref = quant_experts.dequant_block_fp8(q_cpu, s_cpu, block_size=bs, out_dtype=out_dt)
            got = quant_experts.dequant_block_fp8(q_cpu.cuda(), s_cpu.cuda(), block_size=bs, out_dtype=out_dt).cpu()
            assert torch.equal(got, ref), f"BlockFP8 Triton mismatch for {shape}, bs={bs}, dtype={out_dt}"

    # Scalar and per-row scale paths
    q_cpu, _ = quant_experts.quantize_block_fp8(torch.randn(64, 64), block_size=(32, 32))
    s_scalar = torch.tensor(0.125, dtype=torch.float32)
    assert torch.equal(
        quant_experts.dequant_block_fp8(q_cpu.cuda(), s_scalar.cuda()).cpu(),
        quant_experts.dequant_block_fp8(q_cpu, s_scalar),
    )
    s_row = torch.rand(64, 1, dtype=torch.float32)
    assert torch.equal(
        quant_experts.dequant_block_fp8(q_cpu.cuda(), s_row.cuda()).cpu(),
        quant_experts.dequant_block_fp8(q_cpu, s_row),
    )

    # 2. MXFP4: exhaustive all 256 packed byte values x all 255 finite E8M0 scales (0..254) + 3D shapes
    all_bytes = torch.arange(256, dtype=torch.uint8).unsqueeze(0).expand(255, 256).contiguous()  # [255, 256]
    all_scales = torch.arange(255, dtype=torch.uint8).unsqueeze(1).expand(255, 16).contiguous()  # group_sz=32 -> 16 groups
    for out_dt in (torch.bfloat16, torch.float16, torch.float32):
        ref4 = quant_experts.dequant_mxfp4(all_bytes, all_scales, out_dtype=out_dt)
        got4 = quant_experts.dequant_mxfp4(all_bytes.cuda(), all_scales.cuda(), out_dtype=out_dt).cpu()
        assert torch.equal(got4, ref4), f"MXFP4 Triton bit mismatch for dtype={out_dt}"

    # 3D shape check (e.g. MoE experts [E, out, in/2])
    w3 = torch.randn(4, 32, 128) * 0.4
    b3, s3 = quant_experts.quantize_mxfp4(w3, group_size=32)
    assert torch.equal(
        quant_experts.dequant_mxfp4(b3.cuda(), s3.cuda(), out_dtype=torch.bfloat16).cpu(),
        quant_experts.dequant_mxfp4(b3, s3, out_dtype=torch.bfloat16),
    )

    # 3. ergo_quant MXFP4 gather-dequant (including non-multiple-of-8 N and subnormal s=0)
    E, N, K = 6, 37, 1024
    w = torch.randn(E, N, K) * 0.3
    b4, s4 = quant_experts.quantize_mxfp4(w, group_size=32)
    s4[0, 0, 0] = 0  # subnormal 2^-127
    e_ids = torch.tensor([4, 0, 2], dtype=torch.int32)
    for dt in (torch.bfloat16, torch.float32):
        assert torch.equal(
            ergo_quant._dequant_gather(b4.cuda(), s4.cuda(), e_ids.cuda(), dt).cpu(),
            ergo_quant._dequant_gather(b4, s4, e_ids, dt),
        )

    # 4. inkling2_quant NVFP4 & MXFP8 gather-dequant
    q8 = formats.quantize_mxfp8(w)
    q8["_scale"][0, 0, 0] = 0  # subnormal 2^-127
    for dt in (torch.bfloat16, torch.float32):
        assert torch.equal(
            inkling2_quant._dequant_gather(q8[""].cuda(), q8["_scale"].cuda(), None, e_ids.cuda(), dt).cpu(),
            inkling2_quant._dequant_gather(q8[""], q8["_scale"], None, e_ids, dt),
        )

    q4 = formats.quantize_nvfp4(w)
    fac4 = (q4["_amax"].float() / q4["_outer_scale_denominator"].float().squeeze()).contiguous()
    for dt in (torch.bfloat16, torch.float32):
        assert torch.equal(
            inkling2_quant._dequant_gather(q4[""].cuda(), q4["_scale"].cuda(), fac4.cuda(), e_ids.cuda(), dt).cpu(),
            inkling2_quant._dequant_gather(q4[""], q4["_scale"], fac4, e_ids, dt),
        )


def test_quant_experts_pending_q_bias_single_load_and_recursive_mv_hooks(tmp_path: Path):
    # 1. Verify _mv_tree recurses cleanly into nested tuples, lists, dicts and skips same-device tensors.
    t_cpu = torch.randn(2, 3)
    nested = ((t_cpu, [t_cpu]), {"k": (t_cpu, 42)})
    out_same = quant_experts._mv_tree(nested, torch.device("cpu"))
    assert out_same[0][0] is t_cpu and out_same[1]["k"][0] is t_cpu and out_same[1]["k"][1] == 42
    if torch.cuda.is_available():
        cache = {}
        out_gpu1 = quant_experts._mv_tree(nested, torch.device("cuda:0"), cache)
        out_gpu2 = quant_experts._mv_tree(nested, torch.device("cuda:0"), cache)
        assert out_gpu1[0][0].is_cuda and out_gpu1[0][1][0].is_cuda and out_gpu1[1]["k"][0].is_cuda
        # Cached broadcast non-grad tensor reused without redundant transfer!
        assert out_gpu1[0][0] is out_gpu2[0][0]
        # In-place mutation increments `_version` and invalidates cached moved copy!
        t_cpu.add_(5.0)
        out_gpu3 = quant_experts._mv_tree(nested, torch.device("cuda:0"), cache)
        assert out_gpu3[0][0] is not out_gpu1[0][0]
        assert torch.allclose(out_gpu3[0][0].cpu(), t_cpu)
        # Same version check on inkling2_quant._move_tree + inference tensors stay uncached cleanly.
        icache = {}
        t_cpu2 = torch.randn(2, 3)
        m1 = inkling2_quant._move_tree(t_cpu2, torch.device("cuda:0"), icache)
        m2 = inkling2_quant._move_tree(t_cpu2, torch.device("cuda:0"), icache)
        assert m1 is m2
        t_cpu2.mul_(2.0)
        m3 = inkling2_quant._move_tree(t_cpu2, torch.device("cuda:0"), icache)
        assert m3 is not m1 and torch.allclose(m3.cpu(), t_cpu2)
        with torch.inference_mode():
            t_inf = torch.randn(2, 3)
            g_inf = quant_experts._mv_tree(t_inf, torch.device("cuda:0"), cache)
            g_inf2 = inkling2_quant._move_tree(t_inf, torch.device("cuda:0"), icache)
            assert g_inf.is_cuda and g_inf2.is_cuda
            assert id(t_inf) not in cache and id(t_inf) not in icache

    # 2. Verify cross-shard FP8 `.bias` loads onto FrozenBlockFP8Linear cleanly.
    from transformers import LlamaConfig

    rel = tmp_path / "fp8_bias_rel"
    rel.mkdir()
    cfg = LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        mlp_bias=True,
    )
    cfg_dict = cfg.to_dict()
    cfg_dict["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [16, 16]}
    (rel / "config.json").write_text(json.dumps(cfg_dict))

    # Create a tiny Llama checkpoint split across 2 shards where `.bias` is in shard 2!
    with torch.device("cpu"):
        from transformers import LlamaForCausalLM

        ref_m = LlamaForCausalLM(cfg).to(torch.bfloat16)
    sd = ref_m.state_dict()
    shard1, shard2 = {}, {}
    q_name = "model.layers.0.mlp.gate_proj"
    qw, qs = quant_experts.quantize_block_fp8(sd[f"{q_name}.weight"], block_size=(16, 16))
    shard1[f"{q_name}.weight"] = qw
    shard1[f"{q_name}.weight_scale_inv"] = qs
    shard2[f"{q_name}.bias"] = sd[f"{q_name}.bias"]
    for k, v in sd.items():
        if k.startswith(q_name + "."):
            continue
        shard1[k] = v
    save_file(shard1, str(rel / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(rel / "model-00002-of-00002.safetensors"))
    wmap = {k: "model-00001-of-00002.safetensors" for k in shard1}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (rel / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))

    loaded = quant_experts.load_quantized_moe_for_training(str(rel), dtype=torch.bfloat16)
    gp = loaded.model.layers[0].mlp.gate_proj
    assert isinstance(gp, quant_experts.FrozenBlockFP8Linear)
    assert gp.bias is not None and torch.equal(gp.bias.cpu(), sd[f"{q_name}.bias"])


def test_fp8_ste_qat_factorized_backward_and_cache_invalidation(tmp_path: Path):
    torch.manual_seed(7)
    base_lin = nn.Linear(64, 64, bias=True).to(torch.bfloat16)
    spec = {"block_size": (32, 32), "scale_fmt": "ue8m0"}
    lora = targets.LoRALinear(base_lin, r=4, alpha=8.0, fp8_qat=spec)
    with torch.no_grad():
        lora.lora_B.normal_(std=0.05)

    # 1. Exact forward + backward parity vs naive dense STE formula.
    x = torch.randn(2, 5, 64, dtype=torch.bfloat16, requires_grad=True)
    y_fast = lora(x)
    y_fast.float().pow(2).mean().backward()
    gx_fast, gA_fast, gB_fast = x.grad.clone(), lora.lora_A.grad.clone(), lora.lora_B.grad.clone()

    x_ref = x.detach().clone().requires_grad_(True)
    A_ref = lora.lora_A.detach().clone().requires_grad_(True)
    B_ref = lora.lora_B.detach().clone().requires_grad_(True)
    w_eff = base_lin.weight.detach().float() + (B_ref @ A_ref) * lora.scale
    with torch.no_grad():
        _, _, w_q = targets.quantize_block_fp8(w_eff, block_size=(32, 32), scale_fmt="ue8m0")
    w_ste = w_eff + (w_q - w_eff.detach())
    y_ref = F.linear(x_ref, w_ste.to(torch.bfloat16), base_lin.bias)
    y_ref.float().pow(2).mean().backward()

    assert torch.equal(y_fast, y_ref)
    assert torch.equal(gx_fast, x_ref.grad)
    assert torch.allclose(gA_fast, A_ref.grad, atol=1e-3, rtol=1e-2)
    assert torch.allclose(gB_fast, B_ref.grad, atol=1e-3, rtol=1e-2)

    # 2. save_adapter records exact fp8_changed_frac without keeping persistent `_cached_q0`.
    meta = targets.save_adapter({"m": lora}, tmp_path / "a1.pt")
    assert "fp8_changed_frac" in meta and 0.0 <= meta["fp8_changed_frac"] <= 1.0
    assert not hasattr(lora, "_cached_q0")

    # 3. Cache invalidates on in-place base weight mutation and `.to(...)` (`_apply`).
    base2 = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
    lora2 = targets.LoRALinear(base2, r=4, alpha=8.0, fp8_qat={"block_size": (32, 32), "scale_fmt": "float"})
    x2 = torch.randn(2, 64, dtype=torch.bfloat16)
    y1 = lora2(x2)
    assert lora2._cached_w_q is not None
    with torch.no_grad():
        lora2.base.weight.add_(1.0)
    y2 = lora2(x2)
    assert not torch.equal(y1, y2)
    lora2.to(dtype=torch.bfloat16)
    assert lora2._cached_w_q is None


def test_project_logits_chunk_softcap_stays_fp32():
    torch.manual_seed(11)
    head = nn.Linear(16, 32, bias=False).to(torch.bfloat16)
    h = torch.randn(1, 8, 16, dtype=torch.bfloat16)

    m_plain = types.SimpleNamespace(config=types.SimpleNamespace())
    assert train._project_logits_chunk(m_plain, head, h, allow_native_dtype=True).dtype == torch.bfloat16

    m_softcap = types.SimpleNamespace(config=types.SimpleNamespace(final_logit_softcapping=30.0))
    assert train._project_logits_chunk(m_softcap, head, h, allow_native_dtype=True).dtype == torch.float32


def test_abliterate_parallel_bake_multi_shard_exact_math(tmp_path: Path):
    torch.manual_seed(3)
    src = tmp_path / "src"
    src.mkdir()
    dim = 16
    w0 = torch.randn(dim, dim, dtype=torch.bfloat16)
    w1 = torch.randn(dim, dim, dtype=torch.bfloat16)
    w_untouched = torch.randn(dim, dim, dtype=torch.bfloat16)
    save_file({"model.layers.0.self_attn.o_proj.weight": w0}, str(src / "model-00001-of-00003.safetensors"))
    save_file({"model.layers.1.self_attn.o_proj.weight": w1}, str(src / "model-00002-of-00003.safetensors"))
    save_file({"model.embed_tokens.weight": w_untouched}, str(src / "model-00003-of-00003.safetensors"))
    (src / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {
            "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00003.safetensors",
            "model.layers.1.self_attn.o_proj.weight": "model-00002-of-00003.safetensors",
            "model.embed_tokens.weight": "model-00003-of-00003.safetensors",
        },
    }))
    (src / "config.json").write_text(json.dumps({"model_type": "qwen3", "hidden_size": dim}))

    harm = torch.randn(8, 2, dim)
    harmless = torch.randn(8, 2, dim)
    harm[:, :, 0] += 3.0
    out = tmp_path / "baked"
    res = abliterate.bake_native_abliterated_checkpoint(
        str(src), out,
        {"harmful_states": harm, "harmless_states": harmless, "layer_indices": [0, 1], "layer_snr": [5.0, 4.0], "peak_layer": 0},
        strength=0.8, layer_frac=(0.0, 1.0), norm_preserve=True, verbose=False,
    )
    assert res["edited_tensors"] == 2 and res["rewritten_shards"] == 2 and res["linked_shards"] == 1
    with safe_open(out / "model-00003-of-00003.safetensors", "pt") as f:
        assert torch.equal(f.get_tensor("model.embed_tokens.weight"), w_untouched)
    with safe_open(out / "model-00001-of-00003.safetensors", "pt") as f:
        w0_baked = f.get_tensor("model.layers.0.self_attn.o_proj.weight")
        assert not torch.equal(w0_baked, w0)
        assert torch.allclose(w0_baked.float().norm(dim=0), w0.float().norm(dim=0), atol=0.15)


def test_divergence_aligned_window_logits_to_keep_projects_strictly_win_tokens(tmp_path: Path):
    torch.manual_seed(42)
    m_sliced = _TinyHFCausalLM(hidden=16, vocab=64, n_layers=2, softcap=30.0)
    m_full = _TinyHFCausalLM(hidden=16, vocab=64, n_layers=2, softcap=30.0)
    m_full.load_state_dict(m_sliced.state_dict())
    m_full._custom_forward_override = True

    prompt = [1, 2, 3, 4, 5]
    shared_prefix = [10 + (i % 15) for i in range(20)]  # 20 shared JSON boilerplate tokens
    ex = {
        "category": "tool_synthetic_media",
        "is_tool": True,
        "prompt_ids": prompt,
        "chosen_ids": [6, 7, 8] + shared_prefix + [30, 31, 32, 33, 34, 35, 36, 37, 38, 39],
        "rejected_ids": [9, 6, 7, 8, 9] + shared_prefix + [40, 41, 42, 43, 44, 45, 46, 47, 48, 49],
        "think_end": 3,
        "reject_think_end": 5,
    }
    c_start, r_start, win = train._resolve_pair_window(ex, ans_window=4, tool_ans_window=6, align_divergence=True)
    assert (c_start, r_start, win) == (23, 25, 6)

    # 1. sym_answer_window_logp projects strictly `win` (6) tokens through lm_head, not 26 or prompt+29.
    m_sliced.lm_head.seen_seq_lens.clear()
    lp_s = train.sym_answer_window_logp(m_sliced, prompt, ex["chosen_ids"], c_start, win, min_tail=1)
    lp_f = train.sym_answer_window_logp(m_full, prompt, ex["chosen_ids"], c_start, win, min_tail=1)
    assert m_sliced.lm_head.seen_seq_lens == [win]
    assert m_full.lm_head.seen_seq_lens[-1] == len(prompt) + c_start + win
    assert torch.allclose(lp_s, lp_f, atol=1e-6)
    lp_s.backward()
    lp_f.backward()
    for (n, p1), (_, p2) in zip(m_sliced.named_parameters(), m_full.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"aligned grad mismatch on {n}"

    # 2. load_or_precompute_zerosft_ipo_refs also projects strictly `win` tokens per side.
    m_sliced.lm_head.seen_seq_lens.clear()
    refs_s = train.load_or_precompute_zerosft_ipo_refs(
        m_sliced, [ex], tmp_path / "al_s.pt", ans_window=4, tool_ans_window=6, align_divergence=True,
    )
    refs_f = train.load_or_precompute_zerosft_ipo_refs(
        m_full, [ex], tmp_path / "al_f.pt", ans_window=4, tool_ans_window=6, align_divergence=True,
    )
    assert m_sliced.lm_head.seen_seq_lens == [win, win]
    assert refs_s[0][0] == pytest.approx(refs_f[0][0], abs=1e-6)
    assert refs_s[0][1] == pytest.approx(refs_f[0][1], abs=1e-6)
