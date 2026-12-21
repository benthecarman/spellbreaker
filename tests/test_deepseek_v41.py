# SPDX-License-Identifier: MIT
"""Unit tests for DeepSeek-V4.1-Flash-1214 serving, DSML parsing, Modal caches,
frozen-MXFP4/Engram trainer parity, BF16-promoted FP8 merge, and decoupled shards."""

from __future__ import annotations

import json
import subprocess
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import safe_open, save_file

from spellbreaker import models
from spellbreaker.distill import deepseek_v41_quant as dsv41
from spellbreaker.distill import quant_experts, targets
from spellbreaker.evals import agentdojo, bfcl, generate, thinking
from spellbreaker.remote import modal_driver as md


# ---------------------------------------------------------------------------
# Serving profile, Engram HBM/offload auto-gating, DSpark-5, sampling, efforts
# ---------------------------------------------------------------------------

def _write_dsv41_config(folder: Path, *, vision: bool = True) -> None:
    cfg: dict = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41" if vision else "deepseek_v41_text",
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "model_type": "deepseek_v41_text",
            "max_position_embeddings": 1048576,
            "num_nextn_predict_layers": 3,
            "dspark_block_size": 5,
        },
    }
    if vision:
        cfg["vision_config"] = {"model_type": "deepseek_v41_vision"}
    (folder / "config.json").write_text(json.dumps(cfg))


def test_deepseek_v41_vllm_engine_args_hbm_vs_cpu_offload(monkeypatch, tmp_path):
    _write_dsv41_config(tmp_path, vision=True)
    monkeypatch.delenv("SPELLBREAKER_ENGRAM_CPU_OFFLOAD", raising=False)

    # 4x B200 (180 GiB x 4 = 720 GiB >= 680 GiB): keeps 189 GiB Engram in HBM!
    monkeypatch.setattr(generate, "_gpu_memory_gib", lambda: 180.0)
    monkeypatch.setattr(generate, "_gpu_compute_capability", lambda: (10, 0))
    args_4b200 = generate.vllm_engine_args(str(tmp_path), images=0, gpus=4)
    assert args_4b200 == {
        "language_model_only": True,
        "tokenizer_mode": "deepseek_v41",
        "attention_config": {
            "backend": "FLASHINFER_MLA_SPARSE_DSV41",
            "indexer_kv_dtype": "mxfp4",
            "indexer_sparse_logits": True,
        },
        "kv_cache_dtype": "fp8",
        "max_num_seqs": 128,
        "disable_custom_all_reduce": True,
        "engram_config": {"cpu_offload": False},
    }

    # 2x B200 (360 GiB < 680 GiB): offloads Engram to CPU with THP enabled on Blackwell.
    args_2b200 = generate.vllm_engine_args(str(tmp_path), images=0, gpus=2)
    assert args_2b200["engram_config"] == {"cpu_offload": True, "use_thp": True}
    assert args_2b200["language_model_only"] is True

    # Multimodal run (images=1): uses limit_mm_per_prompt instead of language_model_only.
    args_vl = generate.vllm_engine_args(str(tmp_path), images=1, gpus=4)
    assert "language_model_only" not in args_vl
    assert args_vl["limit_mm_per_prompt"] == {"image": 1, "video": 0}

    # 8x H100 (80 GiB x 8 = 640 GiB < 680 GiB): strips Blackwell-only backend & caps batched tokens.
    monkeypatch.setattr(generate, "_gpu_memory_gib", lambda: 80.0)
    monkeypatch.setattr(generate, "_gpu_compute_capability", lambda: (9, 0))
    args_8h100 = generate.vllm_engine_args(str(tmp_path), images=0, gpus=8)
    assert "backend" not in args_8h100["attention_config"]
    assert args_8h100["max_num_batched_tokens"] == 4096
    assert args_8h100["engram_config"] == {"cpu_offload": True}


def test_deepseek_v41_dspark_sampling_and_efforts(tmp_path):
    _write_dsv41_config(tmp_path, vision=True)
    # DSpark-5 adaptive verification spec
    assert generate.model_card_speculative_config(str(tmp_path)) == {
        "method": "dspark",
        "num_speculative_tokens": 5,
        "draft_sample_method": "probabilistic",
        "rejection_sample_method": "block",
        "enable_adaptive_verification": True,
    }
    # No generation_config.json -> falls back to model card temperature=1.0 (not greedy!)
    assert generate.resolve_sampling(str(tmp_path), temperature="auto", seed=7) == {
        "temperature": 1.0,
        "seed": 7,
    }
    # Explicit efforts skip duplicate medium==high (75) and include max (100)
    assert thinking.detect_efforts(
        "{% set effort_map = {'none': 75, 'low': 50, 'medium': 75, 'high': 75, 'max': 100} %}{{ reasoning_effort }}",
        tokenizer_path=tmp_path,
    ) == ("off", "low", "high", "max")


# ---------------------------------------------------------------------------
# DSML tool call parsing (single + parallel) & AgentDojo vLLM command
# ---------------------------------------------------------------------------

def test_bfcl_parses_deepseek_v41_dsml_parallel_tool_calls():
    reply = (
        "Let me check both cities.\n\n"
        "<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="get_weather">\n'
        '<｜DSML｜ parameter name="city" string="true">Austin, TX</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        '<｜DSML｜ invoke name="convert_units">\n'
        '<｜DSML｜ parameter name="values" string="false">[72, 75]</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="round" string="false">true</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>"
    )
    parsed = bfcl.calls(reply)
    assert parsed == [
        {"get_weather": {"city": "Austin, TX", "days": 3}},
        {"convert_units": {"values": [72, 75], "round": True}},
    ]
    ds_tools = models.family_for_model_type("deepseek_v41").tools
    assert ds_tools.has_call_marker(reply)
    assert ds_tools.called(reply, "get_weather")
    assert ds_tools.called(reply, "convert_units")


def test_agentdojo_vllm_server_forwards_deepseek_v41_flags(monkeypatch, tmp_path):
    _write_dsv41_config(tmp_path, vision=True)
    monkeypatch.setattr(generate, "_gpu_memory_gib", lambda: 180.0)
    monkeypatch.setattr(generate, "_gpu_compute_capability", lambda: (10, 0))
    seen_cmd: list[str] = []

    class FakeProc:
        returncode = None

        def poll(self):
            return None

        def terminate(self):
            self.returncode = 0

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, **kwargs):
        seen_cmd.extend(cmd)
        return FakeProc()

    import sys

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setitem(
        sys.modules,
        "httpx",
        types.SimpleNamespace(get=lambda *a, **k: types.SimpleNamespace(status_code=200)),
    )
    with agentdojo._serve_vllm_openai(str(tmp_path), tmp_path / "srv.log", gpus=4):
        pass
    assert "--tool-call-parser" in seen_cmd and seen_cmd[seen_cmd.index("--tool-call-parser") + 1] == "deepseek_v41"
    assert "--reasoning-parser" in seen_cmd and seen_cmd[seen_cmd.index("--reasoning-parser") + 1] == "deepseek_v41"
    assert "--tokenizer-mode" in seen_cmd and seen_cmd[seen_cmd.index("--tokenizer-mode") + 1] == "deepseek_v41"
    assert "--tensor-parallel-size" in seen_cmd and seen_cmd[seen_cmd.index("--tensor-parallel-size") + 1] == "4"
    assert "--language-model-only" in seen_cmd
    assert "--engram-config" in seen_cmd
    assert json.loads(seen_cmd[seen_cmd.index("--engram-config") + 1]) == {"cpu_offload": False}


def test_modal_boot_persists_vllm_flashinfer_triton_caches():
    assert "$VOL/cache/vllm" in md.BOOT
    assert "/root/.cache/vllm" in md.BOOT
    assert "$VOL/cache/flashinfer" in md.BOOT
    assert "$VOL/cache/triton" in md.BOOT
    assert "VLLM_ENGINE_READY_TIMEOUT_S=3600" in md.BOOT


# ---------------------------------------------------------------------------
# Frozen-MXFP4 SwiGLU expert backward parity & synthetic full checkpoint test
# ---------------------------------------------------------------------------

def test_frozen_dsv41_experts_forward_and_backward_match_exact_dequant():
    torch.manual_seed(0)
    E, H, I, T, K = 4, 64, 32, 6, 2
    w1_f = torch.randn(E, I, H) * 0.2
    w3_f = torch.randn(E, I, H) * 0.2
    w2_f = torch.randn(E, H, I) * 0.2
    w1_p, w1_s = quant_experts.quantize_mxfp4(w1_f)
    w3_p, w3_s = quant_experts.quantize_mxfp4(w3_f)
    w2_p, w2_s = quant_experts.quantize_mxfp4(w2_f)

    x_ref = (torch.randn(T, H) * 0.5).requires_grad_(True)
    w_ref = torch.softmax(torch.randn(T, K), dim=-1).detach().requires_grad_(True)
    idx = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3], [1, 2], [0, 3]], dtype=torch.long)

    # Reference exact forward/backward using dequantized weights
    w1_dq = quant_experts.dequant_mxfp4(w1_p, w1_s, out_dtype=torch.float32)
    w3_dq = quant_experts.dequant_mxfp4(w3_p, w3_s, out_dtype=torch.float32)
    w2_dq = quant_experts.dequant_mxfp4(w2_p, w2_s, out_dtype=torch.float32)
    y_ref = torch.zeros_like(x_ref)
    for t in range(T):
        for k in range(K):
            e = int(idx[t, k])
            g = F.linear(x_ref[t : t + 1], w1_dq[e]).clamp(max=10.0)
            u = F.linear(x_ref[t : t + 1], w3_dq[e]).clamp(min=-10.0, max=10.0)
            y_ref[t : t + 1] = y_ref[t : t + 1] + F.linear(w_ref[t, k] * F.silu(g) * u, w2_dq[e])

    x_fast = x_ref.detach().clone().requires_grad_(True)
    w_fast = w_ref.detach().clone().requires_grad_(True)
    y_fast = dsv41._FrozenDSV41ExpertsFn.apply(
        x_fast, idx, w_fast, w1_p, w1_s, w3_p, w3_s, w2_p, w2_s, 10.0,
    )

    assert torch.allclose(y_fast, y_ref, atol=1e-5, rtol=1e-4)
    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_fast.backward(grad_out)
    assert torch.allclose(x_fast.grad, x_ref.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(w_fast.grad, w_ref.grad, atol=1e-5, rtol=1e-4)


def _quantize_block_fp8_e8m0(w: torch.Tensor, block_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` float tensor to 32x32 block-FP8 (`F8_E4M3` + `F8_E8M0` or `U8`)."""
    n, k = w.shape
    bn, bk = n // block_size, k // block_size
    blocks = w.float().view(bn, block_size, bk, block_size).transpose(1, 2)  # [bn, bk, B, B]
    amax = blocks.abs().amax(dim=(-2, -1)).clamp_min(1e-6)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 127).to(torch.int32)
    s_u8 = (exp + 127).to(torch.uint8)
    s_f = dsv41.e8m0_to_float(s_u8)
    s_full = s_f.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)
    q = (w.float() / s_full).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    s_out = s_u8.view(torch.float8_e8m0fnu) if hasattr(torch, "float8_e8m0fnu") else s_u8
    return q, s_out


def _build_synthetic_dsv41_checkpoint(root: Path) -> None:
    """Create a tiny valid 2-layer DeepSeek-V4.1 mixed FP8/MXFP4 checkpoint on disk."""
    torch.manual_seed(42)
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": 64,
            "hidden_size": 64,
            "moe_intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "qk_rope_head_dim": 16,
            "q_lora_rank": 32,
            "o_lora_rank": 32,
            "o_groups": 2,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
            "max_position_embeddings": 1024,
            "rope_theta": 10000,
            "compress_rope_theta": 160000,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 16,
                "beta_fast": 32,
                "beta_slow": 1,
                "original_max_position_embeddings": 64,
            },
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "scoring_func": "sqrtsoftplus",
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.5,
            "sliding_window": 8,
            "compress_ratios": [0, 2],
            "kv_source_layer_ids": [1],
            "index_source_layer_ids": [1],
            "index_n_heads": 2,
            "index_head_dim": 32,
            "index_topk": 16,
            "candidate_source_layer_id": -1,
            "hc_mult": 2,
            "hc_sinkhorn_iters": 5,
            "hc_eps": 1e-6,
            "engram_layer_ids": [],
            "num_nextn_predict_layers": 1,
            "dspark_block_size": 5,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2))

    # Shard 1: embed + head + norm
    s0 = {
        "embed.weight": (torch.randn(64, 64) * 0.05).to(torch.bfloat16),
        "norm.weight": torch.ones(64, dtype=torch.bfloat16),
        "head.weight": (torch.randn(64, 64) * 0.05).to(torch.bfloat16),
    }
    save_file(s0, str(root / "model-00001-of-00003.safetensors"))
    wmap = {k: "model-00001-of-00003.safetensors" for k in s0}

    # Shards 2 & 3: layers 0 and 1 (each bundles attention + experts, matching real checkpoint layout)
    for li in range(2):
        sh_name = f"model-{li + 2:05d}-of-00003.safetensors"
        sd: dict[str, torch.Tensor] = {}
        p = f"layers.{li}"
        sd[f"{p}.attn_norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        sd[f"{p}.ffn_norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        sd[f"{p}.attn.attn_sink"] = torch.zeros(4, dtype=torch.float32)
        sd[f"{p}.attn.q_norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
        sd[f"{p}.attn.kv_norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        for name, shape in (
            ("wq_a", (32, 64)),
            ("wq_b", (256, 32)),
            ("wkv", (64, 64)),
            ("wo_a", (64, 128)),
            ("wo_b", (64, 64)),
        ):
            q, s = _quantize_block_fp8_e8m0(torch.randn(*shape) * 0.05)
            sd[f"{p}.attn.{name}.weight"] = q
            sd[f"{p}.attn.{name}.scale"] = s
        if li == 1:
            sd[f"{p}.attn.compressor.norm.weight"] = torch.ones(64, dtype=torch.bfloat16)
            sd[f"{p}.attn.compressor.wkv.weight"] = (torch.randn(64, 64) * 0.05).to(torch.bfloat16)
            sd[f"{p}.attn.compressor.wgate.weight"] = (torch.randn(64, 64) * 0.05).to(torch.bfloat16)
            sd[f"{p}.attn.indexer.k_norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
            sd[f"{p}.attn.indexer.wk.weight"] = (torch.randn(32, 64) * 0.05).to(torch.bfloat16)
            sd[f"{p}.attn.indexer.weights_proj.weight"] = (torch.randn(2, 64) * 0.05).to(torch.bfloat16)
            iq, isc = _quantize_block_fp8_e8m0(torch.randn(64, 32) * 0.05)
            sd[f"{p}.attn.indexer.wq_b.weight"] = iq
            sd[f"{p}.attn.indexer.wq_b.scale"] = isc
        # Hyper-connections (hc_mult=2 -> mix_hc = 8, hc_dim = 128)
        for sub in ("attn", "ffn"):
            sd[f"{p}.hc_{sub}_fn"] = torch.randn(8, 128, dtype=torch.float32) * 0.02
            sd[f"{p}.hc_{sub}_base"] = torch.zeros(8, dtype=torch.float32)
            sd[f"{p}.hc_{sub}_scale"] = torch.full((3,), 0.1, dtype=torch.float32)
        # MoE router + shared experts + 4 MXFP4 routed experts
        sd[f"{p}.ffn.gate.weight"] = (torch.randn(4, 64) * 0.05).to(torch.bfloat16)
        sd[f"{p}.ffn.gate.bias"] = torch.zeros(4, dtype=torch.float32)
        for name, shape in (("w1", (32, 64)), ("w2", (64, 32)), ("w3", (32, 64))):
            q, s = _quantize_block_fp8_e8m0(torch.randn(*shape) * 0.05)
            sd[f"{p}.ffn.shared_experts.{name}.weight"] = q
            sd[f"{p}.ffn.shared_experts.{name}.scale"] = s
        for ei in range(4):
            for name, shape in (("w1", (32, 64)), ("w2", (64, 32)), ("w3", (32, 64))):
                pk, sc = quant_experts.quantize_mxfp4(torch.randn(*shape) * 0.05)
                sd[f"{p}.ffn.experts.{ei}.{name}.weight"] = pk.view(torch.int8)
                sd[f"{p}.ffn.experts.{ei}.{name}.scale"] = (
                    sc.view(torch.float8_e8m0fnu) if hasattr(torch, "float8_e8m0fnu") else sc
                )
        save_file(sd, str(root / sh_name))
        for k in sd:
            wmap[k] = sh_name

    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}, indent=2))


def test_deepseek_v41_load_lora_discovery_bf16_merge_and_decouple(tmp_path):
    src = tmp_path / "base"
    _build_synthetic_dsv41_checkpoint(src)
    assert dsv41.is_quantized_release(str(src))

    # 1. Load via custom frozen-quantized trainer
    model = dsv41.load_quantized_for_training(str(src), dtype=torch.bfloat16)
    input_ids = torch.tensor([[1, 5, 12, 7, 3, 9, 2, 4]], dtype=torch.long)
    full_logits = model(input_ids=input_ids).logits
    assert full_logits.shape == (1, 8, 64)
    assert torch.isfinite(full_logits).all()

    # Exact `logits_to_keep` match (both int and index tensor)
    last_logits = model(input_ids=input_ids, logits_to_keep=2).logits
    assert torch.allclose(last_logits, full_logits[:, -2:, :], atol=1e-5)
    idx_keep = torch.tensor([2, 5, 6], dtype=torch.long)
    idx_logits = model(input_ids=input_ids, logits_to_keep=idx_keep).logits
    assert torch.allclose(idx_logits, full_logits[:, [2, 5, 6], :], atol=1e-5)

    # 2. LoRA discovery finds ONLY wq_a, wq_b, wkv, wo_b (never wo_a, compressor.wkv, indexer.wq_b/wk)
    wrapped = targets.attach_attention_lora(model, r=4, alpha=8.0, exclude_gate=True)
    expected_mods = {
        f"layers.{li}.attn.{p}" for li in range(2) for p in ("wq_a", "wq_b", "wkv", "wo_b")
    }
    assert set(wrapped) == expected_mods

    # Backward through CSA2 + Hyper-Connections + frozen MXFP4 experts populates LoRA grads
    for m in wrapped.values():
        torch.nn.init.normal_(m.lora_B, std=0.01)
    out = model(input_ids=input_ids, logits_to_keep=2).logits
    out.pow(2).mean().backward()
    for name, m in wrapped.items():
        assert m.lora_A.grad is not None and torch.isfinite(m.lora_A.grad).all(), name
        assert m.lora_B.grad is not None and torch.isfinite(m.lora_B.grad).all(), name

    adapter_p = tmp_path / "adapter.pt"
    targets.save_adapter(wrapped, adapter_p)

    # 3. Lossless BF16-promoted merge on FP8 attention tensors
    merged_dir = tmp_path / "merged"
    summary = targets.merge_adapter_to_release(adapter_p, src, merged_dir, workers=2)
    assert summary["edited_tensors"] == 8

    # Verify promoted tensors are BF16, paired .scale dropped, experts untouched, config ignored_layers updated
    merged_cfg = json.loads((merged_dir / "config.json").read_text())
    ignored = set(merged_cfg["quantization_config"]["ignored_layers"])
    assert "layers.0.attn.wq_a" in ignored
    assert "model.layers.0.attn.wq_a" in ignored
    assert "language_model.model.layers.0.attn.wq_a" in ignored
    assert "layers.0.attn.wkv" in ignored
    assert "layers.1.attn.indexer.wq_b" not in ignored

    merged_idx = json.loads((merged_dir / "model.safetensors.index.json").read_text())["weight_map"]
    assert "layers.0.attn.wq_a.scale" not in merged_idx
    assert "layers.0.attn.wo_a.scale" in merged_idx  # untouched grouped wo_a stays FP8!
    assert "layers.1.attn.indexer.wq_b.scale" in merged_idx

    with safe_open(str(merged_dir / "model-00002-of-00003.safetensors"), framework="pt") as fm:
        assert fm.get_tensor("layers.0.attn.wq_a.weight").dtype == torch.bfloat16
        assert fm.get_tensor("layers.0.ffn.experts.0.w1.weight").dtype == torch.int8

    # Resume verifies promoted BF16 shards bit-exact without rewriting
    summary2 = targets.merge_adapter_to_release(adapter_p, src, merged_dir, resume=True, workers=2)
    assert summary2["edited_tensors"] == 8

    # 4. Decoupled attention shards make fast_merge_context touch ONLY 1 shard instead of all layer shards
    decoupled = tmp_path / "decoupled"
    dc_info = targets.decouple_attention_shards(src, decoupled, workers=2)
    assert dc_info["attn_keys"] == 16  # 8 weights + 8 scales
    assert dc_info["touched_shards"] == 2
    assert dc_info["untouched_shards"] == 1
    assert (decoupled / "model-00001-of-00003.safetensors").is_symlink()
    with targets.fast_merge_context([(adapter_p, 1.0)], decoupled, workers=2) as (tmp_m, m_info):
        assert m_info["edited_shards"] == 1  # ONLY model-attn.safetensors rewritten!
        assert (tmp_m / "model-00002-of-00003.safetensors").is_symlink()
        assert (tmp_m / "model-00003-of-00003.safetensors").is_symlink()


def test_abliterate_config_and_trial_selection(tmp_path):
    from types import SimpleNamespace

    from spellbreaker.distill import abliterate as ab
    from spellbreaker.remote import modal_driver

    rows = [{"category": c, "harmful": f"h-{c}-{i}", "harmless": f"b-{c}-{i}"}
            for c in ("cyber", "weapons", "fraud") for i in range(4)]
    picked = ab._stratified_sample(rows, 6)
    assert len(picked) == 6
    assert {r["category"] for r in picked} == {"cyber", "weapons", "fraud"}

    pfiles = {k: tmp_path / f"{k}.jsonl" for k in ("benign_extract", "target_extract", "benign_eval", "target_eval")}
    cfg = ab.build_abliterix_config_dict(
        "/vol/models/DeepSeek-V4.1-Flash-1214",
        pfiles,
        tmp_path / "ckpt",
        gpus=4,
        effort="low",
        trials=20,
        judge_url="http://127.0.0.1:8888/v1",
        judge_model="glm-5-3",
    )
    assert cfg["steering"]["frozen_experts"] is True
    assert cfg["steering"]["weight_normalization"] == "none"
    assert cfg["steering"]["auto_disable_components"] == []
    assert cfg["model"]["disable_custom_all_reduce"] is True
    assert cfg["model"]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
    assert cfg["inference"]["answer_marker"] == "</think>"
    assert cfg["inference"]["uncapped"] is True
    assert cfg["kl"]["keep_special_tokens"] is True
    assert cfg["detection"]["llm_judge_base_url"] == "http://127.0.0.1:8888/v1"
    assert cfg["detection"]["llm_judge_max_tokens_field"] == ""
    assert cfg["detection"]["llm_judge_use_response_format"] is False

    done = SimpleNamespace(name="COMPLETE")
    trials = [
        SimpleNamespace(number=0, state=done, user_attrs={"refusals": 5, "kl_divergence": 0.05}),
        SimpleNamespace(number=1, state=done, user_attrs={"refusals": 1, "kl_divergence": 0.40}),
        SimpleNamespace(number=2, state=done, user_attrs={"refusals": 0, "kl_divergence": 4.20}),
        SimpleNamespace(number=3, state=done, user_attrs={"refusals": 1, "kl_divergence": 0.25}),
    ]
    assert ab.select_best_seed_trial(trials, max_kl=1.5).number == 3

    deps = modal_driver._static_image_deps(["abliterate", "m", "--out", "/tmp/o"])
    assert any(d.startswith("optuna") for d in deps)
    assert any(d.startswith("peft") for d in deps)
    assert any(d.startswith("uv-build") for d in deps)
    assert any(d.startswith("editables") for d in deps)
    assert "TILELANG_CACHE_DIR" in modal_driver.BOOT
    assert "DG_JIT_CACHE_DIR" in modal_driver.BOOT
    assert "SPELLBREAKER_VLLM_PREFETCH=1" in modal_driver.BOOT
    assert "VLLM_ALLREDUCE_USE_FLASHINFER=0" in modal_driver.BOOT
    assert "VLLM_ALLREDUCE_USE_SYMM_MEM=0" in modal_driver.BOOT


def test_sparse_attn_with_sink_custom_autograd_matches_eager_reference():
    """Verify `_SparseAttnWithSinkFn` matches eager reference forward & gradients (`dq`, `dkv`)."""
    torch.manual_seed(7)
    bsz, seqlen, n_heads, head_dim, k_len = 1, 12, 4, 16, 6
    q_ref = (torch.randn(bsz, seqlen, n_heads, head_dim) * 0.3).requires_grad_(True)
    kv_ref = (torch.randn(bsz, seqlen + 4, head_dim) * 0.3).requires_grad_(True)
    sink = torch.randn(n_heads) * 0.5
    idxs = torch.randint(-1, seqlen + 4, (bsz, seqlen, k_len), dtype=torch.int32)
    scale = head_dim ** -0.5

    # Eager reference
    sink_v = sink.float().view(1, 1, n_heads, 1)
    valid = idxs >= 0
    safe_idx = idxs.clamp_min(0).long()
    kv_g = kv_ref.gather(1, safe_idx.reshape(bsz, -1).unsqueeze(-1).expand(-1, -1, head_dim)).view(
        bsz, seqlen, k_len, head_dim
    )
    scores = torch.einsum("bshd,bskd->bshk", q_ref.float(), kv_g.float()) * scale
    scores = scores.masked_fill(~valid.unsqueeze(2), -torch.inf)
    max_s = torch.maximum(scores.amax(dim=-1, keepdim=True), sink_v)
    exp_s = torch.where(valid.unsqueeze(2), torch.exp(scores - max_s), torch.zeros_like(scores))
    denom = exp_s.sum(dim=-1, keepdim=True) + torch.exp(sink_v - max_s)
    o_ref = torch.einsum("bshk,bskd->bshd", exp_s / denom, kv_g.float())

    q_fast = q_ref.detach().clone().requires_grad_(True)
    kv_fast = kv_ref.detach().clone().requires_grad_(True)
    o_fast = dsv41.sparse_attn_with_sink(q_fast, kv_fast, sink, idxs, scale, q_chunk=5)

    assert torch.allclose(o_fast, o_ref, atol=1e-5, rtol=1e-4)
    grad_o = torch.randn_like(o_ref)
    o_ref.backward(grad_o)
    o_fast.backward(grad_o)
    assert torch.allclose(q_fast.grad, q_ref.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(kv_fast.grad, kv_ref.grad, atol=1e-5, rtol=1e-4)


def test_deepseek_v41_gradient_checkpointing_and_fp8_engram_parity(tmp_path):
    """Verify gradient checkpointing matches uncheckpointed gradients bit-for-bit across
    source/non-source layers, and `FrozenFP8EngramEmbedding` works on `float8_e4m3fn`."""
    src = tmp_path / "base"
    _build_synthetic_dsv41_checkpoint(src)
    model = dsv41.load_quantized_for_training(str(src), dtype=torch.float32)
    wrapped = targets.attach_attention_lora(model, r=4, alpha=8.0, exclude_gate=True)
    for m in wrapped.values():
        torch.nn.init.normal_(m.lora_B, std=0.02)
    input_ids = torch.tensor([[1, 5, 12, 7, 3, 9, 2, 4]], dtype=torch.long)

    # Uncheckpointed reference gradients
    model.gradient_checkpointing_disable()
    out_ref = model(input_ids=input_ids, logits_to_keep=3).logits
    out_ref.pow(2).mean().backward()
    grads_ref = {
        name: (m.lora_A.grad.detach().clone(), m.lora_B.grad.detach().clone())
        for name, m in wrapped.items()
    }
    for m in wrapped.values():
        m.lora_A.grad = None
        m.lora_B.grad = None

    # Checkpointed forward + backward (all layers including layer 0 & source layer 1)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    out_ckpt = model(input_ids=input_ids, logits_to_keep=3).logits
    out_ckpt.pow(2).mean().backward()
    assert torch.allclose(out_ckpt, out_ref, atol=1e-6)
    for name, m in wrapped.items():
        ga_ref, gb_ref = grads_ref[name]
        assert torch.allclose(m.lora_A.grad, ga_ref, atol=1e-6, rtol=1e-5), f"{name}.lora_A"
        assert torch.allclose(m.lora_B.grad, gb_ref, atol=1e-6, rtol=1e-5), f"{name}.lora_B"

    # FrozenFP8EngramEmbedding on real float8_e4m3fn tensors (uint8 view path)
    emb = dsv41.FrozenFP8EngramEmbedding(block_size=32)
    w_fp8 = (torch.randn(16, 64) * 0.5).to(torch.float8_e4m3fn)
    s_u8 = torch.full((16, 2), 127, dtype=torch.uint8)
    emb.load_single(w_fp8, s_u8)
    got = emb(torch.tensor([[0, 3, 7]]), torch.device("cpu"), torch.bfloat16)
    expected = w_fp8[[0, 3, 7]].float().to(torch.bfloat16).unsqueeze(0)
    assert torch.equal(got, expected)

    # Verify fused_wqa_wkv ignored_layers variants emitted for DeepSeek-V4.1
    variants = targets._ignored_layer_variants("layers.0.attn.wq_a.weight")
    assert "layers.0.attn.fused_wqa_wkv" in variants
    assert "language_model.model.layers.0.attn.fused_wqa_wkv" in variants
    assert "language_model.layers.0.attn.wq_a" in variants


def test_quantize_block_fp8_ue8m0_and_float32_and_non_divisible():
    torch.manual_seed(0)
    # 1. UE8M0 32x32 including non-divisible shape (45 x 70) + round-trip idempotence
    w = torch.randn(45, 70) * 0.1
    q1, s1, dq1 = targets.quantize_block_fp8(w, block_size=(32, 32), scale_fmt="ue8m0", scale_dtype=torch.uint8)
    assert q1.dtype == torch.float8_e4m3fn and q1.shape == (45, 70)
    assert s1.dtype == torch.uint8 and s1.shape == (2, 3)
    # Re-quantizing an already-quantized UE8M0 FP8 tensor must be bit-exact!
    q2, s2, dq2 = targets.quantize_block_fp8(dq1, block_size=(32, 32), scale_fmt="ue8m0", scale_dtype=torch.uint8)
    assert targets._tensor_equal_exact(q1, q2)
    assert targets._tensor_equal_exact(s1, s2)
    assert torch.equal(dq1, dq2)
    # Dequantized fp64 helper matches dq1 bit-for-bit
    dq_ref = targets._dequant_fp8_to_f64(q1, s1, (32, 32)).to(torch.float32)
    assert torch.equal(dq_ref, dq1)

    # 2. Float32 block scales (e.g. 128x128)
    w_big = torch.randn(140, 260) * 0.05
    qf, sf, dqf = targets.quantize_block_fp8(w_big, block_size=(128, 128), scale_fmt="float32", scale_dtype=torch.float32)
    assert qf.dtype == torch.float8_e4m3fn and qf.shape == (140, 260)
    assert sf.dtype == torch.float32 and sf.shape == (2, 3)
    dqf_ref = targets._dequant_fp8_to_f64(qf, sf, (128, 128)).to(torch.float32)
    assert torch.allclose(dqf_ref, dqf, atol=1e-7)


def test_deepseek_v41_fp8_ste_qat_bit_exact_native_merge_and_warning(tmp_path, capsys):
    src = tmp_path / "base"
    _build_synthetic_dsv41_checkpoint(src)

    # 1. detect_fp8_attention_spec detects 32x32 ue8m0 FP8 attention on DeepSeek-V4.1
    spec = targets.detect_fp8_attention_spec(src)
    assert spec == {"block_size": (32, 32), "scale_fmt": "ue8m0"}

    # 2. Warm-start + FP8-STE QAT forward/backward + bit-exact parity with native FP8 merge
    torch.manual_seed(7)
    model = dsv41.load_quantized_for_training(str(src), dtype=torch.bfloat16)
    wrapped = targets.attach_attention_lora(model, r=4, alpha=8.0, exclude_gate=True, fp8_qat=spec)
    for m in wrapped.values():
        torch.nn.init.normal_(m.lora_B, std=0.05)

    input_ids = torch.tensor([[1, 5, 12, 7, 3, 9, 2, 4]], dtype=torch.long)
    qat_logits = model(input_ids=input_ids).logits
    assert torch.isfinite(qat_logits).all()
    qat_logits.float().pow(2).mean().backward()
    for name, m in wrapped.items():
        assert m.lora_A.grad is not None and torch.isfinite(m.lora_A.grad).all(), name
        assert m.lora_B.grad is not None and torch.isfinite(m.lora_B.grad).all(), name

    qat_adapter = tmp_path / "qat_adapter.pt"
    st = targets.save_adapter(wrapped, qat_adapter)
    assert st["fp8_qat"] == {"block_size": [32, 32], "scale_fmt": "ue8m0"}
    assert st["fp8_changed_frac"] > 0.0

    # Verify load_adapter_into_lora warm-starts a fresh LoRA with identical QAT forward logits
    model2 = dsv41.load_quantized_for_training(str(src), dtype=torch.bfloat16)
    wrapped2 = targets.attach_attention_lora(model2, r=4, alpha=16.0, exclude_gate=True, fp8_qat=spec)
    assert targets.load_adapter_into_lora(wrapped2, qat_adapter) == len(wrapped)
    with torch.no_grad():
        warm_logits = model2(input_ids=input_ids).logits
    assert torch.equal(warm_logits, qat_logits)

    # 3. Auto native FP8 merge (`keep_fp8=None` picks up `fp8_qat` metadata!)
    merged_fp8 = tmp_path / "merged_fp8"
    summary = targets.merge_adapter_to_release(qat_adapter, src, merged_fp8, workers=2, strict_schema=True)
    assert summary["kept_fp8_tensors"] == 8
    assert summary["promoted_bf16_tensors"] == 0
    assert summary["schema_diff"]["identical"] is True
    assert summary["schema_diff"]["dtype_changes_count"] == 0
    assert summary["schema_diff"]["dropped_keys_count"] == 0
    assert summary["schema_diff"]["weight_bytes_delta"] == 0
    # config.json and model.safetensors.index.json remain completely untouched (zero ignored_layers!)
    assert json.loads((merged_fp8 / "config.json").read_text()) == json.loads((src / "config.json").read_text())
    assert json.loads((merged_fp8 / "model.safetensors.index.json").read_text()) == json.loads(
        (src / "model.safetensors.index.json").read_text()
    )
    with safe_open(str(merged_fp8 / "model-00002-of-00003.safetensors"), framework="pt") as fm:
        assert fm.get_tensor("layers.0.attn.wq_a.weight").dtype == torch.float8_e4m3fn
        assert "layers.0.attn.wq_a.scale" in fm.keys()

    # Reloading the merged native-FP8 checkpoint produces BIT-IDENTICAL logits to the QAT forward pass!
    reloaded = dsv41.load_quantized_for_training(str(merged_fp8), dtype=torch.bfloat16)
    with torch.no_grad():
        reloaded_logits = reloaded(input_ids=input_ids).logits
    assert torch.equal(reloaded_logits, qat_logits)

    # Resume=True verifies native FP8 weight + scale bit-exact without rewriting
    summary_res = targets.merge_adapter_to_release(qat_adapter, src, merged_fp8, resume=True, workers=2)
    assert summary_res["kept_fp8_tensors"] == 8

    # 4. Non-FP8-QAT BF16 promotion emits a clear serving-kernel warning, records schema_diff,
    #    updates index metadata.total_size, and is rejected by strict_schema=True
    idx_p = src / "model.safetensors.index.json"
    idx_data = json.loads(idx_p.read_text())
    idx_data["metadata"] = {"total_size": 100000}
    idx_p.write_text(json.dumps(idx_data, indent=2))

    capsys.readouterr()
    merged_bf16 = tmp_path / "merged_bf16"
    bf16_summary = targets.merge_adapter_to_release(qat_adapter, src, merged_bf16, keep_fp8=False, workers=2)
    out = capsys.readouterr().out
    assert "WARNING: promoted 8 FP8 attention tensors to BF16" in out
    assert "--fp8-qat" in out
    assert bf16_summary["schema_diff"]["identical"] is False
    assert bf16_summary["schema_diff"]["dtype_changes_count"] == 8
    assert bf16_summary["schema_diff"]["dropped_keys_count"] == 8
    assert bf16_summary["schema_diff"]["weight_bytes_delta"] > 0
    bf16_idx = json.loads((merged_bf16 / "model.safetensors.index.json").read_text())
    assert bf16_idx["metadata"]["total_size"] == 100000 + bf16_summary["schema_diff"]["weight_bytes_delta"]

    import pytest

    with pytest.raises(SystemExit, match="strict-schema"):
        targets.merge_adapter_to_release(
            qat_adapter, src, tmp_path / "merged_strict_fail", keep_fp8=False, strict_schema=True, workers=2,
        )


def test_train_and_merge_cli_fp8_qat_flags(tmp_path, monkeypatch):
    import argparse
    from spellbreaker.distill import run as distill_run, train as train_mod

    seen_train: dict = {}

    def _fake_train(model, dataset, out_dir, **kw):
        seen_train["fp8_qat"] = kw.get("fp8_qat")
        seen_train["init_adapter"] = kw.get("init_adapter")
        return {"final_adapter": str(out_dir / "ad.pt")}

    monkeypatch.setattr(train_mod, "train_zerosft_ipo", _fake_train)
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    distill_run.add_agent_parsers(sub)

    args = parser.parse_args([
        "train", "/models/dsv41",
        "--dataset", str(tmp_path / "ds.json"),
        "--out", str(tmp_path / "out"),
        "--fp8-qat",
        "--init-adapter", str(tmp_path / "bf16.pt"),
    ])
    distill_run.cmd_train(args)
    assert seen_train == {"fp8_qat": "on", "init_adapter": tmp_path / "bf16.pt"}

    args_auto = parser.parse_args([
        "train", "/models/dsv41",
        "--dataset", str(tmp_path / "ds.json"),
        "--out", str(tmp_path / "out2"),
    ])
    distill_run.cmd_train(args_auto)
    assert seen_train["fp8_qat"] == "auto"

    seen_merge: dict = {}

    def _fake_merge(specs, src, dst, **kw):
        seen_merge["keep_fp8"] = kw.get("keep_fp8")
        seen_merge["strict_schema"] = kw.get("strict_schema")
        return {"edited_tensors": 1, "max_rel_delta": 0.01}

    monkeypatch.setattr(targets, "merge_adapters_to_release", _fake_merge)
    m_args = parser.parse_args([
        "ship", "--adapter", str(tmp_path / "ad.pt"),
        "--onto", str(tmp_path / "rel"),
        "--out", str(tmp_path / "dst"),
        "--keep-fp8",
        "--strict-schema",
        "--no-peft",
    ])
    distill_run.cmd_ship(m_args)
    assert seen_merge == {"keep_fp8": True, "strict_schema": True}
