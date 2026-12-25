# SPDX-License-Identifier: MIT
"""Unit and synthetic end-to-end tests for Amazon Ergo (`Amazon-FMR/Ergo`) support."""

import json
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import ErgoConfig, ErgoForCausalLM

from spellbreaker.distill import ergo_quant, quant_experts, targets, train
import quant_helpers as formats


def _reference_ergo_experts_forward(
    x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor,
    w_up: torch.Tensor, w_down: torch.Tensor, post_norm_w: torch.Tensor, eps: float = 1e-12,
) -> torch.Tensor:
    T, K = top_k_index.shape
    H = x.shape[-1]
    out = torch.zeros((T, H), dtype=torch.float32, device=x.device)
    for t in range(T):
        for k in range(K):
            e = int(top_k_index[t, k].item())
            u = F.linear(x[t : t + 1], w_up[e])
            act = F.relu(u).pow(2)
            y_raw = F.linear(act, w_down[e])
            normed = F.rms_norm(y_raw.float(), (H,), eps=eps)
            y = (normed * post_norm_w[e].float()).to(x.dtype)
            out[t : t + 1] = out[t : t + 1] + y.float() * top_k_weights[t, k].float()
    return out.to(x.dtype)


def test_frozen_quantized_ergo_experts_mxfp4_and_mxfp8_fwd_bwd_parity():
    torch.manual_seed(7)
    # E=12 > chunk_sz=8 so multi-chunk forward & backward loops execute multiple iterations.
    E, H, I, T, K = 12, 64, 32, 16, 2
    eps = 1e-12

    with torch.enable_grad():
        for mode in ("mxfp4", "mxfp8"):
            w_up_fp32 = torch.randn(E, I, H) * 0.25
            w_down_fp32 = torch.randn(E, H, I) * 0.25
            if mode == "mxfp4":
                up_q, up_s = quant_experts.quantize_mxfp4(w_up_fp32, group_size=32)
                dn_q, dn_s = quant_experts.quantize_mxfp4(w_down_fp32, group_size=32)
                w_up_ref_f32 = quant_experts.dequant_mxfp4(up_q, up_s, out_dtype=torch.float32)
                w_dn_ref_f32 = quant_experts.dequant_mxfp4(dn_q, dn_s, out_dtype=torch.float32)
            else:
                q_up = formats.quantize_mxfp8(w_up_fp32)
                q_dn = formats.quantize_mxfp8(w_down_fp32)
                up_q, up_s = q_up[""], q_up["_scale"]
                dn_q, dn_s = q_dn[""], q_dn["_scale"]
                w_up_ref_f32 = formats.dequantize("w", {"w": up_q, "w_scale": up_s}).to(torch.float32)
                w_dn_ref_f32 = formats.dequantize("w", {"w": dn_q, "w_scale": dn_s}).to(torch.float32)

            norm_mod = nn.Module()
            norm_w = torch.randn(E, H, dtype=torch.float32)
            norm_w[0, :4] = 0.0  # ensure zero norm weights do not cause NaN/div-by-zero in backward
            norm_mod.weight = nn.Parameter(norm_w, requires_grad=False)
            norm_mod.eps = eps

            mod = ergo_quant.FrozenQuantizedErgoExperts(E, norm_mod, eps=eps)
            mod.load_quant_buffer("up_proj", up_q)
            mod.load_quant_buffer("up_proj_scale", up_s)
            mod.load_quant_buffer("down_proj", dn_q)
            mod.load_quant_buffer("down_proj_scale", dn_s)
            assert all(not p.requires_grad for p in mod.parameters())

            # Ensure all 12 experts are active (> chunk_sz=8).
            idx = torch.arange(T * K, dtype=torch.long).remainder(E).view(T, K)
            rw_base = torch.softmax(torch.randn(T, K), dim=-1) * (8.0 ** 0.5)

            # Tight FP32 parity across all grad combinations (both, dx-only, drw-only) and T=0.
            x_f32 = torch.randn(T, H, dtype=torch.float32)
            target_f32 = torch.randn(T, H, dtype=torch.float32)
            for req_x, req_rw in ((True, True), (True, False), (False, True)):
                x1 = x_f32.clone().requires_grad_(req_x)
                rw1 = rw_base.clone().requires_grad_(req_rw)
                y1 = mod(x1, idx, rw1)
                (y1 * target_f32).sum().backward()

                x2 = x_f32.clone().requires_grad_(req_x)
                rw2 = rw_base.clone().requires_grad_(req_rw)
                y2 = _reference_ergo_experts_forward(x2, idx, rw2, w_up_ref_f32, w_dn_ref_f32, norm_w, eps=eps)
                (y2 * target_f32).sum().backward()

                assert torch.allclose(y1, y2, atol=1e-5, rtol=1e-4), f"{mode} fp32 forward mismatch"
                if req_x:
                    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-4), f"{mode} fp32 grad_x mismatch"
                else:
                    assert x1.grad is None
                if req_rw:
                    assert torch.allclose(rw1.grad, rw2.grad, atol=1e-5, rtol=1e-4), f"{mode} fp32 grad_rw mismatch"
                else:
                    assert rw1.grad is None

            # Empty batch (T=0) must return empty tensors without crashing.
            x_empty = torch.empty((0, H), dtype=torch.bfloat16, requires_grad=True)
            idx_empty = torch.empty((0, K), dtype=torch.long)
            rw_empty = torch.empty((0, K), dtype=torch.float32, requires_grad=True)
            y_empty = mod(x_empty, idx_empty, rw_empty)
            assert y_empty.shape == (0, H)
            y_empty.sum().backward()
            assert x_empty.grad.shape == (0, H) and rw_empty.grad.shape == (0, K)

            # BF16 parity.
            x_bf16 = x_f32.to(torch.bfloat16)
            target_bf16 = target_f32.to(torch.bfloat16)
            x1, rw1 = x_bf16.clone().requires_grad_(True), rw_base.clone().requires_grad_(True)
            y1 = mod(x1, idx, rw1)
            (y1 * target_bf16).sum().backward()
            x2, rw2 = x_bf16.clone().requires_grad_(True), rw_base.clone().requires_grad_(True)
            y2 = _reference_ergo_experts_forward(
                x2, idx, rw2, w_up_ref_f32.to(torch.bfloat16), w_dn_ref_f32.to(torch.bfloat16), norm_w, eps=eps,
            )
            (y2 * target_bf16).sum().backward()
            assert torch.allclose(y1, y2, atol=5e-2, rtol=5e-2), f"{mode} bf16 forward mismatch"
            assert torch.allclose(x1.grad, x2.grad, atol=5e-2, rtol=5e-2), f"{mode} bf16 grad_x mismatch"
            assert torch.allclose(rw1.grad, rw2.grad, atol=5e-2, rtol=5e-2), f"{mode} bf16 grad_rw mismatch"

    # Non-uint8 scale dtype must fail loudly instead of silently corrupting E8M0 exponents.
    with pytest.raises(ValueError, match="uint8"):
        ergo_quant._dequant_gather(up_q, up_s.to(torch.float32), torch.tensor([0], dtype=torch.int32), torch.float32)


def test_triton_quant_kernels_compile_offline():
    """Compile all unified NVFP4/MXFP4/MXFP8 Triton kernels to PTX without requiring a GPU."""
    from spellbreaker.distill import quant_kernels

    if not quant_kernels._HAS_TRITON:
        pytest.skip("triton not installed")
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", 90, 32)
    # 1. Unified fused grouped GEMM fwd & bwd across all 3 formats (NVFP4, MXFP4, MXFP8).
    for fmt, w_ty, s_ty, f_ty, gb in (
        (0, "*u8", "*fp8e4nv", "*fp32", 8),
        (1, "*u8", "*u8", "*u8", 16),
        (2, "*fp8e4nv", "*u8", "*u8", 32),
    ):
        for fn, base_sig in (
            (
                quant_kernels._quant_grouped_mm_fwd_kernel,
                {
                    "x_ptr": "*bf16", "weight_ptr": w_ty, "scale_ptr": s_ty, "factor_ptr": f_ty,
                    "e_ids_ptr": "*i32", "starts_ptr": "*i32", "ends_ptr": "*i32", "out_ptr": "*bf16",
                    "N": "i32", "K": "i32", "K_packed": "i32", "K_scale": "i32",
                    "stride_xm": "i32", "stride_xk": "i32", "stride_om": "i32", "stride_on": "i32",
                },
            ),
            (
                quant_kernels._quant_grouped_mm_bwd_kernel,
                {
                    "dy_ptr": "*bf16", "weight_ptr": w_ty, "scale_ptr": s_ty, "factor_ptr": f_ty,
                    "e_ids_ptr": "*i32", "starts_ptr": "*i32", "ends_ptr": "*i32", "dx_ptr": "*bf16",
                    "N": "i32", "K": "i32", "K_packed": "i32", "K_scale": "i32",
                    "stride_dym": "i32", "stride_dyn": "i32", "stride_dxm": "i32", "stride_dxk": "i32",
                },
            ),
        ):
            src = ASTSource(
                fn=fn,
                signature=base_sig,
                constexprs={"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "FMT": fmt, "GROUP_BYTES": gb},
            )
            assert triton.compile(src, target=target) is not None

    # 2. Unified FP4 gather (NVFP4 + MXFP4 dedup/non-dedup) and MXFP8 gather kernels.
    for is_nvfp4, dedup, s_ty, f_ty, gb, bb in (
        (True, True, "*fp8e4nv", "*fp32", 8, 512),
        (False, True, "*u8", "*u8", 16, 512),
        (False, False, "*u8", "*u8", 12, 128),
    ):
        src = ASTSource(
            fn=quant_kernels._fp4_dequant_gather_kernel,
            signature={
                "packed_ptr": "*u8", "scale_ptr": s_ty, "factor_ptr": f_ty,
                "e_ids_ptr": "*i32", "out_ptr": "*bf16",
                "N": "i32", "K_half": "i32", "K_scale": "i32",
            },
            constexprs={
                "BLOCK_ROWS": 8, "BLOCK_BYTES": bb, "GROUP_BYTES": gb,
                "IS_NVFP4": is_nvfp4, "DEDUP_SCALE": dedup,
            },
        )
        assert triton.compile(src, target=target) is not None

    assert triton.compile(
        ASTSource(
            fn=quant_kernels._mxfp8_dequant_gather_kernel,
            signature={
                "weight_ptr": "*fp8e4nv", "scale_ptr": "*u8", "e_ids_ptr": "*i32",
                "out_ptr": "*bf16", "N": "i32", "K": "i32", "K_scale": "i32",
            },
            constexprs={"BLOCK_ROWS": 8, "BLOCK_K": 512},
        ),
        target=target,
    ) is not None

    assert triton.compile(
        ASTSource(
            fn=quant_experts._mxfp4_dequant_kernel,
            signature={
                "blocks_ptr": "*u8", "scales_ptr": "*u8", "out_ptr": "*bf16",
                "M": "i32", "K_half": "i32", "n_groups": "i32",
            },
            constexprs={"GROUP_BYTES": 16, "BLOCK_ROWS": 8, "BLOCK_BYTES": 512, "DEDUP_SCALE": True},
        ),
        target=target,
    ) is not None


def _write_synthetic_ergo_checkpoint(out_dir: Path, mode: str) -> tuple[ErgoConfig, ErgoForCausalLM]:
    """Create a tiny 2-layer Ergo checkpoint (layer 0 dense, layer 1 MoE) on disk using
    Amazon-FMR/Ergo's exact safetensors key names and quantization layout, and return
    `(config, reference_bf16_model)` with dequantized experts for exact parity checking."""
    torch.manual_seed(123)
    cfg = ErgoConfig(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        first_dense_intermediate_size=64,
        num_dense_blocks=1,
        moe_intermediate_size=32,
        shared_intermediate_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        global_attention_every_n_layers=2,
        global_attention_scale=1.5,
        sliding_window=16,
        max_position_embeddings=128,
        rms_norm_eps=1e-12,
    )
    ref = ErgoForCausalLM(cfg).eval()
    # Cast branch linear weights to BF16 while keeping _keep_in_fp32_modules_strict in FP32.
    with torch.no_grad():
        for name, p in ref.named_parameters():
            if any(k in name for k in ("qkv_proj", "o_proj", "lm_head", "mlp.up_proj", "mlp.down_proj",
                                       "shared_experts.up_proj", "shared_experts.down_proj")):
                p.data = p.data.to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {}
    tensors["tok_embeddings.weight"] = ref.model.embed_tokens.weight.detach().float().contiguous()
    tensors["norm.weight"] = ref.model.norm.weight.detach().float().contiguous()
    tensors["output.weight"] = ref.lm_head.weight.detach().to(torch.bfloat16).contiguous()

    for i, layer in enumerate(ref.model.layers):
        p = f"layers.{i}"
        tensors[f"{p}.attention_norm.weight"] = layer.input_layernorm.weight.detach().float().contiguous()
        tensors[f"{p}.post_attention_norm.weight"] = layer.post_attention_layernorm.weight.detach().float().contiguous()
        tensors[f"{p}.ffn_norm.weight"] = layer.pre_feedforward_layernorm.weight.detach().float().contiguous()
        tensors[f"{p}.post_ffn_norm.weight"] = layer.post_feedforward_layernorm.weight.detach().float().contiguous()
        tensors[f"{p}.post_attention_residual.scale"] = layer.attention_residual_gate.weight.detach().float().contiguous()
        tensors[f"{p}.post_ffn_residual.scale"] = layer.feedforward_residual_gate.weight.detach().float().contiguous()
        tensors[f"{p}.attention.wqkv.weight"] = layer.self_attn.qkv_proj.weight.detach().to(torch.bfloat16).contiguous()
        tensors[f"{p}.attention.wo.weight"] = layer.self_attn.o_proj.weight.detach().to(torch.bfloat16).contiguous()
        tensors[f"{p}.attention.q_norm.weight"] = layer.self_attn.q_norm.weight.detach().float().contiguous()
        tensors[f"{p}.attention.k_norm.weight"] = layer.self_attn.k_norm.weight.detach().float().contiguous()

        if i < cfg.num_dense_blocks:
            tensors[f"{p}.feed_forward.up.weight"] = layer.mlp.up_proj.weight.detach().to(torch.bfloat16).contiguous()
            tensors[f"{p}.feed_forward.down.weight"] = layer.mlp.down_proj.weight.detach().to(torch.bfloat16).contiguous()
        else:
            # Router weight stored as [hidden, num_experts] BF16, shared experts stored transposed [in, out] BF16.
            gate_bf16 = layer.mlp.gate.linear.weight.detach().to(torch.bfloat16)
            layer.mlp.gate.linear.weight.data.copy_(gate_bf16.float())
            tensors[f"{p}.feed_forward.gate_kernel"] = gate_bf16.transpose(0, 1).contiguous()
            tensors[f"{p}.feed_forward.router_bias"] = layer.mlp.gate.e_score_correction_bias.detach().float().contiguous()
            tensors[f"{p}.feed_forward.shared_up_proj"] = (
                layer.mlp.shared_experts.up_proj.weight.detach().to(torch.bfloat16).transpose(0, 1).contiguous()
            )
            tensors[f"{p}.feed_forward.shared_down_proj"] = (
                layer.mlp.shared_experts.down_proj.weight.detach().to(torch.bfloat16).transpose(0, 1).contiguous()
            )
            tensors[f"{p}.feed_forward.shared_expert_output_norm.scale"] = (
                layer.mlp.shared_experts.norm.weight.detach().float().contiguous()
            )
            tensors[f"{p}.feed_forward.expert_output_norm.scale"] = (
                layer.mlp.experts.post_expert_norm.weight.detach().float().contiguous()
            )
            # Quantize routed experts as [E, out_f, in_f] and write dequantized transpose [E, in_f, out_f] into ref.
            up_oi = layer.mlp.experts.up_proj.detach().transpose(1, 2).float().contiguous()
            dn_oi = layer.mlp.experts.down_proj.detach().transpose(1, 2).float().contiguous()
            if mode == "mxfp4":
                up_q, up_s = quant_experts.quantize_mxfp4(up_oi, group_size=32)
                dn_q, dn_s = quant_experts.quantize_mxfp4(dn_oi, group_size=32)
                up_deq = quant_experts.dequant_mxfp4(up_q, up_s, out_dtype=torch.bfloat16)
                dn_deq = quant_experts.dequant_mxfp4(dn_q, dn_s, out_dtype=torch.bfloat16)
            else:
                qu = formats.quantize_mxfp8(up_oi)
                qd = formats.quantize_mxfp8(dn_oi)
                up_q, up_s = qu[""], qu["_scale"]
                dn_q, dn_s = qd[""], qd["_scale"]
                up_deq = formats.dequantize("w", {"w": up_q, "w_scale": up_s}).to(torch.bfloat16)
                dn_deq = formats.dequantize("w", {"w": dn_q, "w_scale": dn_s}).to(torch.bfloat16)
            tensors[f"{p}.feed_forward.up_proj"] = up_q
            tensors[f"{p}.feed_forward.up_proj_scale"] = up_s
            tensors[f"{p}.feed_forward.down_proj"] = dn_q
            tensors[f"{p}.feed_forward.down_proj_scale"] = dn_s
            # Update reference BF16 model experts to the exact dequantized weights (transposed to [E, in, out]).
            layer.mlp.experts.up_proj.data = up_deq.transpose(1, 2).contiguous()
            layer.mlp.experts.down_proj.data = dn_deq.transpose(1, 2).contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict = cfg.to_dict()
    cfg_dict["architectures"] = ["ErgoForCausalLM"]
    cfg_dict["quantization_config"] = (
        {"quant_method": "mxfp4"}
        if mode == "mxfp4"
        else {"quant_method": "mxfp8", "activation_scheme": "dynamic", "weight_block_size": [1, 32]}
    )
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2))
    save_file(tensors, str(out_dir / "model.safetensors"))
    return cfg, ref


@pytest.mark.parametrize("mode", ["mxfp4", "mxfp8"])
def test_ergo_synthetic_checkpoint_load_lora_train_and_merge_roundtrip(tmp_path, mode):
    rel_dir = tmp_path / f"ergo_{mode}"
    _cfg, ref = _write_synthetic_ergo_checkpoint(rel_dir, mode=mode)

    assert ergo_quant.is_quantized_ergo_release(str(rel_dir))
    assert not quant_experts.is_quantized_moe_release(str(rel_dir))

    # Load through train.load_model_for_training (which auto-dispatches to ergo_quant).
    model = train.load_model_for_training(str(rel_dir), dtype=torch.bfloat16)
    assert isinstance(model.model.layers[1].mlp.experts, ergo_quant.FrozenQuantizedErgoExperts)
    assert model.model.embed_tokens.weight.dtype == torch.float32
    assert model.model.layers[1].mlp.gate.linear.weight.dtype == torch.float32
    assert model.model.layers[1].self_attn.qkv_proj.weight.dtype == torch.bfloat16

    # 1. Exact forward logits parity against dequantized BF16 ErgoForCausalLM.
    dev = model.model.embed_tokens.weight.device
    ids = torch.tensor([[2, 5, 11, 23, 7, 19]], dtype=torch.long)
    ids_dev = ids.to(dev)
    with torch.no_grad():
        logits_q = model(input_ids=ids_dev, use_cache=False).logits.cpu()
        logits_ref = ref(input_ids=ids, use_cache=False).logits
    assert torch.allclose(logits_q, logits_ref, atol=2e-2, rtol=2e-2)

    # 2. Attach attention LoRA, verify ErgoDecoderLayer's `self_attn.o_proj.weight.dtype` works,
    #    and run a real gradient step into LoRA parameters.
    wrapped = targets.attach_attention_lora(model, r=4, alpha=8.0)
    assert set(wrapped.keys()) == {
        "model.layers.0.self_attn.qkv_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.1.self_attn.qkv_proj",
        "model.layers.1.self_attn.o_proj",
    }
    opt = torch.optim.AdamW([p for m in wrapped.values() for p in (m.lora_A, m.lora_B)], lr=1e-2)
    with torch.enable_grad():
        # Perturb B slightly so lora_A also receives non-zero grad on step 1.
        for m in wrapped.values():
            m.lora_B.data.normal_(std=0.05)
        out = model(input_ids=ids_dev, use_cache=False).logits
        loss = F.cross_entropy(out[:, :-1].reshape(-1, out.shape[-1]), ids_dev[:, 1:].reshape(-1))
        loss.backward()
        for name, m in wrapped.items():
            assert m.lora_A.grad is not None and torch.isfinite(m.lora_A.grad).all() and m.lora_A.grad.abs().sum() > 0, name
            assert m.lora_B.grad is not None and torch.isfinite(m.lora_B.grad).all() and m.lora_B.grad.abs().sum() > 0, name
        opt.step()

    # 3. Save adapter, verify release key mapping, scale profile resolution, bake_adapter_inplace,
    #    and lossless merge back into the quantized release with byte-identical MXFP4/MXFP8 experts.
    ad_path = tmp_path / f"adapter_{mode}.pt"
    targets.save_adapter(wrapped, ad_path)

    rel_keys = set(targets._shard_index(rel_dir).keys())
    key_map = targets.map_to_release_keys(list(wrapped.keys()), rel_keys)
    assert key_map == {
        "model.layers.0.self_attn.qkv_proj": "layers.0.attention.wqkv.weight",
        "model.layers.0.self_attn.o_proj": "layers.0.attention.wo.weight",
        "model.layers.1.self_attn.qkv_proj": "layers.1.attention.wqkv.weight",
        "model.layers.1.self_attn.o_proj": "layers.1.attention.wo.weight",
    }
    assert targets.resolve_tensor_mult("layers.1.attention.wqkv.weight", {"qkv": 0.8, "o_proj": 1.2}) == 0.8
    assert targets.resolve_tensor_mult("layers.1.attention.wo.weight", {"qkv": 0.8, "o_proj": 1.2}) == 1.2

    merged_dir = tmp_path / f"merged_{mode}"
    manifest = targets.merge_adapters_to_release([(ad_path, 1.0)], rel_dir, merged_dir)
    assert set(manifest["tensors"].keys()) == set(key_map.values())
    assert manifest["edited_tensors"] == 4
    assert manifest["unchanged_tensors"] == 31
    # Every quantized expert tensor and non-attention tensor must be byte-identical.
    for untouched_key in (
        "layers.1.feed_forward.up_proj",
        "layers.1.feed_forward.up_proj_scale",
        "layers.1.feed_forward.down_proj",
        "layers.1.feed_forward.down_proj_scale",
        "layers.1.feed_forward.gate_kernel",
        "layers.1.feed_forward.shared_up_proj",
        "tok_embeddings.weight",
        "output.weight",
    ):
        assert untouched_key not in manifest["tensors"]
        with safe_open(str(rel_dir / "model.safetensors"), framework="pt") as f0, \
             safe_open(str(merged_dir / "model.safetensors"), framework="pt") as f1:
            t0 = f0.get_tensor(untouched_key).contiguous().view(torch.uint8)
            t1 = f1.get_tensor(untouched_key).contiguous().view(torch.uint8)
            assert torch.equal(t0, t1), f"{untouched_key} changed during merge!"

    # Also verify that reloading the merged MXFP4/MXFP8 release matches the LoRA-adapted model logits!
    reloaded = train.load_model_for_training(str(merged_dir), dtype=torch.bfloat16)
    reloaded_dev = reloaded.model.embed_tokens.weight.device
    with torch.no_grad():
        logits_lora = model(input_ids=ids_dev, use_cache=False).logits.cpu()
        logits_merged = reloaded(input_ids=ids.to(reloaded_dev), use_cache=False).logits.cpu()
    assert torch.allclose(logits_lora, logits_merged, atol=5e-2, rtol=5e-2)

    # Verify bake_adapter_inplace works on a freshly loaded model with HF keys, and multi-device
    # loading (`devices=["cpu", "cpu"]`) leaves no meta parameters and matches logits.
    fresh = ergo_quant.load_quantized_ergo_for_training(str(rel_dir), dtype=torch.bfloat16, devices=["cpu", "cpu"])
    assert not [n for n, p in fresh.named_parameters() if p.device.type == "meta"]
    with torch.no_grad():
        assert torch.allclose(fresh(input_ids=ids, use_cache=False).logits, logits_ref, atol=2e-2, rtol=2e-2)
    baked = targets.bake_adapter_inplace(fresh, ad_path, mult=1.0)
    assert set(baked.keys()) == set(wrapped.keys())


def test_ergo_loader_validation_grad_checkpointing_multishard_and_shared_mlp_guard(tmp_path):
    """Verify strict expert buffer validation, multi-shard loading, non-reentrant gradient
    checkpointing, release-keyed `bake_adapter_inplace`, and fast failure on `--include-shared-mlp`."""
    rel_dir = tmp_path / "ergo_single"
    _cfg, _ref = _write_synthetic_ergo_checkpoint(rel_dir, mode="mxfp4")

    # 1. Split the single safetensors file into 2 shards + index.json to exercise ThreadPoolExecutor path.
    multi_dir = tmp_path / "ergo_multi"
    multi_dir.mkdir()
    (multi_dir / "config.json").write_text((rel_dir / "config.json").read_text())
    with safe_open(str(rel_dir / "model.safetensors"), framework="pt") as f:
        all_t = {k: f.get_tensor(k) for k in f.keys()}
    keys = sorted(all_t)
    mid = len(keys) // 2
    s1 = {k: all_t[k] for k in keys[:mid]}
    s2 = {k: all_t[k] for k in keys[mid:]}
    save_file(s1, str(multi_dir / "model-00001-of-00002.safetensors"))
    save_file(s2, str(multi_dir / "model-00002-of-00002.safetensors"))
    wmap = {**{k: "model-00001-of-00002.safetensors" for k in s1}, **{k: "model-00002-of-00002.safetensors" for k in s2}}
    (multi_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))

    model = ergo_quant.load_quantized_ergo_for_training(str(multi_dir), dtype=torch.bfloat16)

    # 2. `--include-shared-mlp` must fail fast on Ergo (transposed shared experts cannot merge).
    with pytest.raises(SystemExit, match="include-shared-mlp"):
        targets.discover_attention_linears(model, include_shared_mlp=True)

    # 3. Non-reentrant activation checkpointing actually recomputes FrozenQuantizedErgoExperts in backward.
    wrapped = targets.attach_attention_lora(model, r=4, alpha=8.0)
    experts_mod = model.model.layers[1].mlp.experts
    fwd_calls = [0]
    orig_fwd = experts_mod.forward

    def _counting_fwd(*args, **kwargs):
        fwd_calls[0] += 1
        return orig_fwd(*args, **kwargs)

    experts_mod.forward = _counting_fwd
    model.train()
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    with torch.enable_grad():
        ids = torch.tensor([[1, 5, 9, 13]], dtype=torch.long, device=model.model.embed_tokens.weight.device)
        loss = model(input_ids=ids).logits.float().pow(2).mean()
        loss.backward()
    assert fwd_calls[0] == 2, f"expected 2 expert forwards (forward + checkpoint recompute), got {fwd_calls[0]}"
    assert all(m.lora_B.grad is not None and m.lora_B.grad.abs().sum().item() > 0 for m in wrapped.values())

    # 3b. Miscast expert weight dtype (e.g. from `model.to(bfloat16)`) must fail loudly instead of ignoring scales.
    with pytest.raises(ValueError, match="expected uint8 MXFP4 or float8_e4m3fn MXFP8"):
        ergo_quant._dequant_gather(
            torch.randn(2, 8, 16, dtype=torch.bfloat16),
            torch.full((2, 8, 1), 127, dtype=torch.uint8),
            torch.tensor([0], dtype=torch.int32),
            torch.bfloat16,
        )

    # 4. Missing expert buffer must raise RuntimeError (never silently leave None/zero-fill).
    broken_dir = tmp_path / "ergo_missing_buf"
    broken_dir.mkdir()
    (broken_dir / "config.json").write_text((rel_dir / "config.json").read_text())
    missing_t = {k: v for k, v in all_t.items() if k != "layers.1.feed_forward.down_proj_scale"}
    save_file(missing_t, str(broken_dir / "model.safetensors"))
    with pytest.raises(RuntimeError, match="missing quantized expert buffer"):
        ergo_quant.load_quantized_ergo_for_training(str(broken_dir), dtype=torch.bfloat16)

    # 5. `bake_adapter_inplace` must resolve Ergo release keys (`layers.0.attention.wo.weight`).
    fresh = ergo_quant.load_quantized_ergo_for_training(str(rel_dir), dtype=torch.bfloat16)
    rel_ad = tmp_path / "rel_ad.pt"
    torch.save({
        "__meta__": {},
        "layers.0.attention.wo.weight": {
            "A": torch.randn(4, 64), "B": torch.randn(64, 4) * 0.01, "scale": 2.0, "r": 4, "alpha": 8.0,
        },
    }, rel_ad)
    baked = targets.bake_adapter_inplace(fresh, rel_ad, mult=1.0)
    assert "model.layers.0.self_attn.o_proj" in baked

    # 6. `global_attention_scale=None` (real Amazon-FMR/Ergo config value) loads cleanly.
    null_scale_dir = tmp_path / "ergo_null_scale"
    null_scale_dir.mkdir()
    cfg_null = json.loads((rel_dir / "config.json").read_text())
    cfg_null["global_attention_scale"] = None
    (null_scale_dir / "config.json").write_text(json.dumps(cfg_null))
    save_file(all_t, str(null_scale_dir / "model.safetensors"))
    (null_scale_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: "model.safetensors" for k in all_t}})
    )
    m_null = ergo_quant.load_quantized_ergo_for_training(str(null_scale_dir), dtype=torch.bfloat16)
    assert m_null is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton MXFP4 kernel parity test")
def test_ergo_triton_mxfp4_kernel_matches_cpu_reference():
    torch.manual_seed(11)
    E, N, K = 4, 32, 128
    w = torch.randn(E, N, K) * 0.5
    packed, scale = quant_experts.quantize_mxfp4(w, group_size=32)
    e_ids = torch.tensor([0, 2, 3], dtype=torch.int32)
    cpu_out = ergo_quant._dequant_gather(packed, scale, e_ids, torch.float32)
    gpu_out = ergo_quant._dequant_gather(packed.cuda(), scale.cuda(), e_ids.cuda(), torch.float32).cpu()
    assert torch.allclose(gpu_out, cpu_out, atol=1e-6, rtol=1e-6)


def test_ergo_malformed_checkpoints_fail_validation(tmp_path, monkeypatch):
    E, H, I = 4, 64, 32
    good = dict(l_idx=1, up_dtype="U8", down_dtype="U8", up_s_dtype="U8", down_s_dtype="U8",
                up_shape=(E, I, H // 2), down_shape=(E, H, I // 2), up_s_shape=(E, I, 2), down_s_shape=(E, H, 1),
                E=E, H=H, I=I)
    ergo_quant._validate_expert_specs(**good)
    good8 = {**good, "up_dtype": "F8_E4M3", "down_dtype": "F8_E4M3", "up_shape": (E, I, H), "down_shape": (E, H, I)}
    ergo_quant._validate_expert_specs(**good8)
    for change, message in (
        ({"up_shape": (E, H, I // 2)}, "up_proj shape"),  # transformers' [E, in, out] orientation
        ({"down_shape": (E, H, I)}, "down_proj shape"),
        ({"down_dtype": "F8_E4M3"}, "unsupported expert dtypes"),
        ({"up_dtype": "BF16", "down_dtype": "BF16"}, "unsupported expert dtypes"),
        ({"up_s_dtype": "F32"}, "scales must be uint8"),
        ({"up_s_shape": (E, I, 3)}, "invalid up_proj_scale"),
        ({"down_s_shape": (E, H)}, "invalid down_proj_scale"),
        ({"H": 63, "up_shape": (E, I, 31)}, "must be multiples of 2"),  # an odd width has no packed layout
        ({"I": 31, "down_shape": (E, H, 15)}, "must be multiples of 2"),
    ):
        with pytest.raises(ValueError, match=message):
            ergo_quant._validate_expert_specs(**{**good, **change})
    with pytest.raises(ValueError, match="MXFP8 requires block size 32"):  # 16-wide blocks
        ergo_quant._validate_expert_specs(**{**good8, "up_s_shape": (E, I, 4), "down_s_shape": (E, H, 2)})

    # In the loader the header check catches it before any weight is read.
    rel_dir = tmp_path / "ergo"
    _write_synthetic_ergo_checkpoint(rel_dir, mode="mxfp4")
    with safe_open(str(rel_dir / "model.safetensors"), framework="pt") as f:
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    bad_dir = tmp_path / "ergo_transposed"
    bad_dir.mkdir()
    (bad_dir / "config.json").write_text((rel_dir / "config.json").read_text())
    up = tensors["layers.1.feed_forward.up_proj"]
    save_file({**tensors, "layers.1.feed_forward.up_proj": up.reshape(up.shape[0], up.shape[2] * 2, up.shape[1] // 2)},
              str(bad_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="up_proj shape"):
        ergo_quant.load_quantized_ergo_for_training(str(bad_dir), dtype=torch.bfloat16)

    # Only the native layout is the native loader's: a config that names the method over a
    # checkpoint in transformers' own key names is not, nor is one with no weights at all.
    hf_dir = tmp_path / "ergo_hf_keys"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text((rel_dir / "config.json").read_text())
    save_file({"model.layers.1.mlp.experts.up_proj": torch.zeros(4, 64, 32, dtype=torch.bfloat16)},
              str(hf_dir / "model.safetensors"))
    assert not ergo_quant.is_quantized_ergo_release(str(hf_dir))
    (hf_dir / "model.safetensors").unlink()
    assert not ergo_quant.is_quantized_ergo_release(str(hf_dir))
    (hf_dir / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"model.layers.1.mlp.experts.up_proj": "model-00001-of-00001.safetensors"}}))
    assert not ergo_quant.is_quantized_ergo_release(str(hf_dir))
    assert ergo_quant.is_quantized_ergo_release(str(rel_dir))

    # `quantization_config` as the object transformers builds from it, not the dict in config.json.
    import transformers

    real_from_pretrained = transformers.AutoConfig.from_pretrained
    for quant_method in ("mxfp4", types.SimpleNamespace(value="mxfp4")):
        def from_pretrained(path, *args, _method=quant_method, **kwargs):
            config = real_from_pretrained(path, *args, **kwargs)
            config.quantization_config = types.SimpleNamespace(quant_method=_method)
            return config

        monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", from_pretrained)
        model = ergo_quant.load_quantized_ergo_for_training(str(rel_dir), dtype=torch.bfloat16)
        assert isinstance(model.model.layers[1].mlp.experts, ergo_quant.FrozenQuantizedErgoExperts)
        assert not hasattr(model.config, "quantization_config")


# ---------------------------------------------------------------------------
# Round 5 review fixes
# ---------------------------------------------------------------------------
class _DeviceRecordingLayer(nn.Module):
    """A decoder layer in miniature that records where its inputs were when it ran."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.linear = nn.Linear(4, 4, bias=False, device=device)
        self.seen: tuple | None = None

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None):
        self.seen = (
            hidden_states.device,
            None if position_embeddings is None else tuple(t.device for t in position_embeddings),
            None if attention_mask is None else attention_mask.device,
        )
        return self.linear(hidden_states)


def _hooked_layers(layer_devices, head_device, **kwargs):
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([_DeviceRecordingLayer(d) for d in layer_devices])
    model.model.norm = nn.Identity()
    model.lm_head = nn.Identity()
    quant_experts._install_cross_gpu_hooks(model, model.model.layers, layer_devices, head_device, **kwargs)
    return model.model.layers


def test_cross_gpu_hooks_move_inputs_to_a_first_layer_off_the_embedding_device(tmp_path, monkeypatch):
    """Ergo places layers by weight, so with few layers on many GPUs the first layer is not on
    the embeddings' device (`_place_layers([False, True], 8) == [2, 4]`). Its inputs come from
    the embeddings: it needs a transfer hook like any layer at a device boundary. Two real
    devices on a CPU machine: `cpu` for the embeddings, `meta` for the layers."""
    embed, other = torch.device("cpu"), torch.device("meta")
    x = torch.randn(2, 4)  # what the embeddings hand the first layer
    rope = (torch.ones(2, 4), torch.zeros(2, 4))
    mask = torch.zeros(2, 2)

    layers = _hooked_layers([other, other], other, embed_device=embed)
    assert len(layers[0]._forward_pre_hooks) == 1
    out = layers[0](x, position_embeddings=rope, attention_mask=mask)
    assert layers[0].seen == (other, (other, other), other) and out.device == other
    assert x.device == embed  # moved for the layer, not in place
    layers[1](out, position_embeddings=rope, attention_mask=mask)
    assert layers[1].seen == (other, (other, other), other)

    # Without `embed_device` the first layer's device is taken for it, as for every loader
    # that puts the embeddings there: all on one device, so no hooks at all.
    layers = _hooked_layers([other, other], other)
    assert not any(layer._forward_pre_hooks for layer in layers)
    layers = _hooked_layers([embed, embed], embed, embed_device=embed)
    assert not any(layer._forward_pre_hooks for layer in layers)
    # A first layer with the embeddings needs none; the boundary after it does.
    layers = _hooked_layers([embed, other], other, embed_device=embed)
    assert not layers[0]._forward_pre_hooks and len(layers[1]._forward_pre_hooks) == 1
    layers[1](layers[0](x), position_embeddings=rope)
    assert layers[0].seen[0] == embed and layers[1].seen == (other, (other, other), None)
    # The head's device counts as well: layers with the embeddings, the head elsewhere.
    model_layers = _hooked_layers([embed, embed], other, embed_device=embed)
    assert not any(layer._forward_pre_hooks for layer in model_layers)

    # The Ergo loader says where it put the embeddings.
    from spellbreaker.distill import quant_loader

    calls = []
    monkeypatch.setattr(quant_loader, "install_cross_gpu_hooks",
                        lambda model, layers, layer_devices, head_device, **kw: calls.append(
                            (list(layer_devices), head_device, kw)))
    rel_dir = tmp_path / "ergo"
    _write_synthetic_ergo_checkpoint(rel_dir, mode="mxfp4")
    ergo_quant.load_quantized_ergo_for_training(str(rel_dir), dtype=torch.bfloat16, devices=["cpu", "cpu"])
    ((layer_devices, head_device, kw),) = calls
    assert kw == {"embed_device": torch.device("cpu")} and head_device == torch.device("cpu")
    assert len(layer_devices) == 2


def test_hf_layout_ergo_checkpoint_with_a_leftover_quant_method_loads_as_an_ordinary_one(tmp_path, monkeypatch):
    """An Ergo checkpoint saved by transformers has BF16 experts and no expert scales. If its
    config still says `quant_method: "mxfp4"` (kept from the release it came from) it is not
    a native release, and not the generic MXFP4 loader's either: that one would find none of
    its `.blocks`/`.scales` keys and train on experts it never initialized."""
    torch.manual_seed(5)
    cfg = ErgoConfig(
        vocab_size=64, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        first_dense_intermediate_size=64, num_dense_blocks=1, moe_intermediate_size=32,
        shared_intermediate_size=64, num_experts=4, num_experts_per_tok=2,
        global_attention_every_n_layers=2, sliding_window=16, max_position_embeddings=128,
    )
    ref = ErgoForCausalLM(cfg).eval()
    hf_dir = tmp_path / "ergo_hf"
    ref.save_pretrained(hf_dir)
    config = json.loads((hf_dir / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "mxfp4"}
    (hf_dir / "config.json").write_text(json.dumps(config))
    with safe_open(str(hf_dir / "model.safetensors"), framework="pt") as f:
        # transformers saves under the release's key names, the experts in full precision
        # (`[E, in, out]`, as `Amazon-FMR/Ergo-bf16`) and with no scales beside them
        saved = set(f.keys())
        assert "layers.1.feed_forward.up_proj" in saved and "layers.1.feed_forward.up_proj_scale" not in saved
        assert f.get_tensor("layers.1.feed_forward.up_proj").shape == (4, 64, 32)

    assert not ergo_quant.is_quantized_ergo_release(str(hf_dir))
    assert not quant_experts.is_quantized_moe_release(str(hf_dir))
    assert quant_experts._quant_method(str(hf_dir)) == (None, {"quant_method": "mxfp4"})
    # The same for a checkpoint written under transformers' own module names.
    hf_names = tmp_path / "ergo_hf_names"
    hf_names.mkdir()
    (hf_names / "config.json").write_text(json.dumps(config))
    save_file({k: v.contiguous() for k, v in ref.state_dict().items()}, str(hf_names / "model.safetensors"))
    assert not ergo_quant.is_quantized_ergo_release(str(hf_names))
    assert not quant_experts.is_quantized_moe_release(str(hf_names))

    def _hijacked(*_args, **_kwargs):
        raise AssertionError("the generic quantized loader took an Ergo checkpoint")

    monkeypatch.setattr(quant_experts, "load_quantized_moe_for_training", _hijacked)
    # Even a generic check that says yes (an older build's) must not be asked for this family.
    monkeypatch.setattr(quant_experts, "is_quantized_moe_release", lambda _path: True)
    model = train.load_model_for_training(str(hf_dir), dtype=torch.bfloat16)
    experts = model.model.layers[1].mlp.experts
    assert not isinstance(experts, ergo_quant.FrozenQuantizedErgoExperts)
    assert torch.equal(experts.up_proj.detach().cpu().float(), ref.model.layers[1].mlp.experts.up_proj.to(torch.bfloat16).float())
    assert torch.equal(experts.down_proj.detach().cpu().float(), ref.model.layers[1].mlp.experts.down_proj.to(torch.bfloat16).float())
    monkeypatch.undo()

    # Other families keep the generic loader: one with no loader of its own, and no family.
    for model_type in ("qwen3_moe", None):
        other = tmp_path / f"generic_{model_type}"
        other.mkdir()
        other_cfg = {"quantization_config": {"quant_method": "mxfp4"}}
        if model_type:
            other_cfg["model_type"] = model_type
        (other / "config.json").write_text(json.dumps(other_cfg))
        (other / "model.safetensors").write_bytes(b"")
        assert quant_experts.is_quantized_moe_release(str(other))
    # Inkling 2 has its own loader too: a checkpoint of it is never the generic loader's.
    inkling = tmp_path / "inkling_fp8"
    inkling.mkdir()
    (inkling / "config.json").write_text(json.dumps(
        {"model_type": "inkling2", "quantization_config": {"quant_method": "fp8"}}))
    (inkling / "model.safetensors").write_bytes(b"")
    assert not quant_experts.is_quantized_moe_release(str(inkling))


def test_ergo_dequant_gather_takes_no_experts_and_a_zero_scale_exponent():
    """Two edges of the gather-dequant: an empty selection (no kernel launch on an empty
    grid), and the E8M0 exponent 0, which is 2^-127: a float32 subnormal, not zero."""
    torch.manual_seed(11)
    E, N, K = 3, 4, 64
    w = torch.randn(E, N, K)
    packed, scale = quant_experts.quantize_mxfp4(w, group_size=32)
    q8 = formats.quantize_mxfp8(w)
    codes8, scale8 = q8[""], q8["_scale"]
    nothing = torch.empty(0, dtype=torch.int32)
    every = torch.arange(E, dtype=torch.int32)

    for weight, weight_scale in ((packed, scale), (codes8, scale8)):
        for out_dtype in (torch.bfloat16, torch.float32):
            empty = ergo_quant._dequant_gather(weight, weight_scale, nothing, out_dtype)
            assert empty.shape == (0, N, K) and empty.dtype == out_dtype
        full = ergo_quant._dequant_gather(weight, weight_scale, every, torch.float32)
        assert full.shape == (E, N, K)
        assert torch.equal(ergo_quant._dequant_gather(weight, weight_scale, every[1:2], torch.float32), full[1:2])
    # A layer no token is routed through, and a batch with no tokens.
    norm = nn.Module()
    norm.weight = nn.Parameter(torch.ones(E, N), requires_grad=False)
    norm.eps = 1e-12
    experts = ergo_quant.FrozenQuantizedErgoExperts(E, norm)
    for name, buf in (("up_proj", packed[:, :, : N // 2]), ("up_proj_scale", scale),
                      ("down_proj", packed), ("down_proj_scale", scale)):
        experts.load_quant_buffer(name, buf)
    out = experts(torch.zeros(0, N), torch.empty(0, 2, dtype=torch.long), torch.empty(0, 2))
    assert out.shape == (0, N)

    # Exponent 0 is 2^-127 (the kernel writes the subnormal's bits; the CPU path computes it).
    tiny = 2.0 ** -127
    table = torch.tensor(formats.E2M1, dtype=torch.float64)
    table = torch.cat([table, -table])
    nibbles = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2).long()
    want4 = (table[nibbles] * tiny).to(torch.float32)
    got4 = ergo_quant._dequant_gather(packed, torch.zeros_like(scale), every, torch.float32)
    assert torch.equal(got4, want4)
    assert got4.abs().max() > 0 and got4.abs().max() <= 6 * tiny  # subnormal, and not flushed to zero
    want8 = (codes8.to(torch.float32).double() * tiny).to(torch.float32)
    got8 = ergo_quant._dequant_gather(codes8, torch.zeros_like(scale8), every, torch.float32)
    assert torch.equal(got8, want8) and got8.abs().max() > 0
    # In BF16 the same values round to what BF16 holds of them, without NaN or Inf.
    got_bf16 = ergo_quant._dequant_gather(packed, torch.zeros_like(scale), every, torch.bfloat16)
    assert torch.equal(got_bf16, want4.to(torch.bfloat16)) and torch.isfinite(got_bf16.float()).all()
    # 254, the largest finite exponent, on its own stays finite for one unit.
    big = ergo_quant._dequant_gather(torch.full_like(packed, 0x22), torch.full_like(scale, 254), every, torch.float32)
    assert torch.equal(big, torch.full_like(big, 2.0 ** 127))

