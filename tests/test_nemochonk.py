# SPDX-License-Identifier: MIT
"""Synthetic CPU unit tests for Mistral 5 / NemoChonk (`mistral_large5`):
  - `params.json` + `tekken.json` detection, serving profile, thinking spec, sampling (`min_p`), MTP
  - `MistralTekkenTokenizer` exact Tekken v15 BPE + special/control tokens + chat templating
  - `nemochonk_quant` frozen-MXFP4 loader (GDP + Sparse MQA + Dense FFN + Latent Shortcut MoE)
  - `discover_attention_linears(..., exclude_gate=True)` freezing `wo_gate` and excluding `indexer`/MoE
  - 1-step forward + backward under gradient checkpointing with finite non-zero LoRA grads
  - `merge_adapters_to_release(resume=True)` with exact UE8M0 `qscale_weight` updates,
    `export_peft_lora`, `fast_merge_context`, and `decouple_attention_shards` preserving
    `consolidated.safetensors.index.json`
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from spellbreaker import models, safetensors_io
from spellbreaker.distill import nemochonk_quant, targets, train
from spellbreaker.evals import bfcl, generate, thinking


def _build_synthetic_tekken(path: Path) -> None:
    specials = [
        {"rank": 0, "token_str": "<unk>", "is_control": True},
        {"rank": 1, "token_str": "<s>", "is_control": True},
        {"rank": 2, "token_str": "</s>", "is_control": True},
        {"rank": 3, "token_str": "[INST]", "is_control": True},
        {"rank": 4, "token_str": "[/INST]", "is_control": True},
        {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": True},
        {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": True},
        {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": True},
        {"rank": 10, "token_str": "[IMG]", "is_control": True},
        {"rank": 11, "token_str": "<pad>", "is_control": True},
        {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": True},
        {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": True},
        {"rank": 19, "token_str": "[TOOL_CONTENT]", "is_control": True},
        {"rank": 32, "token_str": "[ARGS]", "is_control": True},
        {"rank": 33, "token_str": "[CALL_ID]", "is_control": True},
        {"rank": 34, "token_str": "[THINK]", "is_control": False},
        {"rank": 35, "token_str": "[/THINK]", "is_control": False},
        {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": True},
        {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": True},
    ]
    # Single-byte base vocabulary (256 entries) so every UTF-8 string encodes cleanly.
    vocab = [
        {"rank": b, "token_bytes": base64.b64encode(bytes([b])).decode("ascii"), "token_str": chr(b)}
        for b in range(256)
    ]
    tekken = {
        "config": {
            "pattern": r"\S+|\s+",
            "num_vocab_tokens": 296,
            "default_vocab_size": 296,
            "default_num_special_tokens": 40,
            "version": "v15",
        },
        "special_tokens": specials,
        "vocab": vocab,
        "model_settings_builder": {
            "reasoning_effort": {
                "type": "enum",
                "accepts_none": True,
                "default": "high",
                "values": ["low", "high", "max"],
            }
        },
    }
    (path / "tekken.json").write_text(json.dumps(tekken))


def _build_synthetic_nemochonk_checkpoint(root: Path) -> Path:
    """Create a tiny 5-sublayer (`M-M*E`) sharded Mistral 5 / NemoChonk checkpoint on disk."""
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    dim = 64
    hidden_dim = 128
    head_dim = 32
    n_heads = 2
    n_kv_heads = 1
    vocab_size = 296
    n_qk_heads = 2
    n_v_heads = 2
    qk_head_dim = 32
    v_head_dim = 16
    num_householder = 3
    conv_k = 4
    dsa_n_heads = 2
    dsa_head_dim = 16
    num_experts = 4
    top_k = 2
    expert_hidden = 64
    expert_latent = 32

    params = {
        "dim": dim,
        "n_layers": 5,
        "head_dim": head_dim,
        "hidden_dim": hidden_dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "norm_eps": 1e-5,
        "vocab_size": vocab_size,
        "max_position_embeddings": 1048576,
        "nope": "nope",
        "hybrid_layer_pattern": "M-M*E",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "dsa": {
            "topk": 8,
            "n_heads": dsa_n_heads,
            "head_dim": dsa_head_dim,
            "norm_eps": 1e-6,
            "sharing": "off,off,off,full,off",
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "gdp": {
            "n_qk_heads": n_qk_heads,
            "n_v_heads": n_v_heads,
            "qk_head_dim": qk_head_dim,
            "v_head_dim": v_head_dim,
            "conv_kernel_size": conv_k,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": num_householder,
        },
        "moe": {
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
            "routed_scale": 3.16,
            "expert_hidden_dim": expert_hidden,
            "num_shared_experts": 1,
            "expert_latent_dim": expert_latent,
            "shortcut_moe_pos1": True,
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
        "vision_encoder": {"image_size": 1540},
        "mtp": {"n_layers": 1, "depth": 3},
        "quantization": {
            "qscheme_act": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "qscheme_weight": "BLOCK",
            "use_ue8m0_for_qscales": True,
            "block_size_out": 1,
            "block_size_in": 32,
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }
    (root / "params.json").write_text(json.dumps(params, indent=2))
    (root / "README.md").write_text("# Synthetic NemoChonk\n")
    _build_synthetic_tekken(root)

    def _bf16(*shape) -> torch.Tensor:
        return (torch.randn(*shape, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    def _qscale(w: torch.Tensor) -> torch.Tensor:
        return targets._compute_mxfp8_qscale_f32(w, (w.shape[0], w.shape[1] // 32))

    shard1: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": _bf16(vocab_size, dim),
        "norm.weight": torch.ones(dim, dtype=torch.bfloat16),
        "output.weight": _bf16(vocab_size, dim),
        "wide_residual_readout.read_logit": torch.zeros(3, dtype=torch.bfloat16),
        # Untouched vision + MTP dummy tensors to verify loader skips and merge preserves them.
        "vision_encoder.dummy.weight": _bf16(8, 8),
        "mtp_norm.weight": torch.ones(dim, dtype=torch.bfloat16),
    }

    # Sublayers 0 and 2: GDP linear attention (`M`)
    q_dim = n_qk_heads * qk_head_dim
    k_dim = q_dim * num_householder
    v_dim = n_v_heads * v_head_dim * num_householder
    out_dim = n_v_heads * v_head_dim
    for idx in (0, 2):
        shard1[f"layers.{idx}.attention_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
        shard1[f"layers.{idx}.attention_connection.reader.read_logit"] = torch.zeros(3, dtype=torch.bfloat16)
        shard1[f"layers.{idx}.attention_connection.writer.write_logit"] = torch.zeros(3, dtype=torch.bfloat16)
        shard1[f"layers.{idx}.attention_connection.writer.discount.retention_logit"] = torch.zeros(3, dtype=torch.bfloat16)
        shard1[f"layers.{idx}.attention.wq.weight"] = _bf16(q_dim, dim)
        shard1[f"layers.{idx}.attention.wk.weight"] = _bf16(k_dim, dim)
        shard1[f"layers.{idx}.attention.wv.weight"] = _bf16(v_dim, dim)
        shard1[f"layers.{idx}.attention.wo_gate.weight"] = _bf16(out_dim, dim)
        shard1[f"layers.{idx}.attention.wo.weight"] = _bf16(dim, out_dim)
        shard1[f"layers.{idx}.attention.w_decay.weight"] = _bf16(n_v_heads, dim)
        shard1[f"layers.{idx}.attention.w_beta.weight"] = _bf16(n_v_heads * num_householder, dim)
        shard1[f"layers.{idx}.attention.q_conv1d.weight"] = _bf16(q_dim, conv_k)
        shard1[f"layers.{idx}.attention.k_conv1d.weight"] = _bf16(k_dim, conv_k)
        shard1[f"layers.{idx}.attention.v_conv1d.weight"] = _bf16(v_dim, conv_k)
        shard1[f"layers.{idx}.attention.decay.A_log"] = torch.zeros(n_v_heads, dtype=torch.bfloat16)
        shard1[f"layers.{idx}.attention.decay.dt_bias"] = torch.zeros(n_v_heads, dtype=torch.bfloat16)
        shard1[f"layers.{idx}.attention.o_norm.weight"] = torch.ones(out_dim, dtype=torch.bfloat16)

    # Sublayer 1: Dense FFN (`-`)
    w1_d = _bf16(hidden_dim, dim)
    w2_d = _bf16(dim, hidden_dim)
    shard1["layers.1.ffn_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
    shard1["layers.1.ffn_connection.reader.read_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard1["layers.1.ffn_connection.writer.write_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard1["layers.1.ffn_connection.writer.discount.retention_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard1["layers.1.ffn.ffn.w1.weight"] = w1_d
    shard1["layers.1.ffn.ffn.w1.qscale_weight"] = _qscale(w1_d)
    shard1["layers.1.ffn.ffn.w2.weight"] = w2_d
    shard1["layers.1.ffn.ffn.w2.qscale_weight"] = _qscale(w2_d)

    # Shard 2: Sublayer 3 (`*` Sparse MQA with `qscale_weight` + co-located `E` MXFP4 MoE)
    shard2: dict[str, torch.Tensor] = {}
    shard2["layers.3.attention_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
    shard2["layers.3.attention_connection.reader.read_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard2["layers.3.attention_connection.writer.write_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard2["layers.3.attention_connection.writer.discount.retention_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    for proj, shape in (
        ("wq", (n_heads * head_dim, dim)),
        ("wk", (n_kv_heads * head_dim, dim)),
        ("wv", (n_kv_heads * head_dim, dim)),
        ("wo", (dim, n_heads * head_dim)),
    ):
        w = _bf16(*shape)
        shard2[f"layers.3.attention.{proj}.weight"] = w
        shard2[f"layers.3.attention.{proj}.qscale_weight"] = _qscale(w)
    w_qb = _bf16(dsa_n_heads * dsa_head_dim, dim)
    shard2["layers.3.attention.indexer.q_input_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
    shard2["layers.3.attention.indexer.q_input_norm.bias"] = torch.zeros(dim, dtype=torch.bfloat16)
    shard2["layers.3.attention.indexer.wq_b.weight"] = w_qb
    shard2["layers.3.attention.indexer.wq_b.qscale_weight"] = _qscale(w_qb)
    shard2["layers.3.attention.indexer.wk.weight"] = _bf16(dsa_head_dim, dim)
    shard2["layers.3.attention.indexer.k_norm.weight"] = torch.ones(dsa_head_dim, dtype=torch.bfloat16)
    shard2["layers.3.attention.indexer.k_norm.bias"] = torch.zeros(dsa_head_dim, dtype=torch.bfloat16)
    shard2["layers.3.attention.indexer.weights_proj.weight"] = _bf16(dsa_n_heads, dim)

    # Co-located MoE on sublayer 3 (`E` at pattern index 4)
    shard2["layers.3.ffn_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
    shard2["layers.3.ffn_connection.reader.read_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard2["layers.3.ffn_connection.writer.write_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard2["layers.3.ffn_connection.writer.discount.retention_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard2["layers.3.shortcut_moe_reader.read_logit"] = torch.zeros(3, dtype=torch.bfloat16)
    shard2["layers.3.shortcut_moe_pre_norm.weight"] = torch.ones(dim, dtype=torch.bfloat16)
    shard2["layers.3.gate.weight"] = _bf16(num_experts, dim)
    shard2["layers.3.router_biases"] = torch.zeros(num_experts, dtype=torch.float32)
    shard2["layers.3.routed_expert_down_proj.weight"] = _bf16(expert_latent, dim)
    shard2["layers.3.routed_expert_norm.weight"] = torch.ones(expert_latent, dtype=torch.bfloat16)
    shard2["layers.3.routed_expert_up_proj.weight"] = _bf16(dim, expert_latent)
    sw1 = _bf16(expert_hidden, dim)
    sw2 = _bf16(dim, expert_hidden)
    shard2["layers.3.shared_experts.w1.weight"] = sw1
    shard2["layers.3.shared_experts.w1.qscale_weight"] = _qscale(sw1)
    shard2["layers.3.shared_experts.w2.weight"] = sw2
    shard2["layers.3.shared_experts.w2.qscale_weight"] = _qscale(sw2)
    for e in range(num_experts):
        shard2[f"layers.3.experts.{e}.w1.weight"] = torch.randint(0, 256, (expert_hidden, expert_latent // 2), dtype=torch.uint8)
        shard2[f"layers.3.experts.{e}.w1.weight_scale"] = torch.full((expert_hidden, expert_latent // 32), 124, dtype=torch.uint8)
        shard2[f"layers.3.experts.{e}.w2.weight"] = torch.randint(0, 256, (expert_latent, expert_hidden // 2), dtype=torch.uint8)
        shard2[f"layers.3.experts.{e}.w2.weight_scale"] = torch.full((expert_latent, expert_hidden // 32), 124, dtype=torch.uint8)

    s1_name = "consolidated-00001-of-00002.safetensors"
    s2_name = "consolidated-00002-of-00002.safetensors"
    save_file(shard1, str(root / s1_name))
    save_file(shard2, str(root / s2_name))
    wmap = {k: s1_name for k in shard1}
    wmap.update({k: s2_name for k in shard2})
    (root / "consolidated.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}, indent=2))
    return root


def test_nemochonk_registry_tokenizer_efforts_sampling_and_tools(tmp_path):
    ckpt = _build_synthetic_nemochonk_checkpoint(tmp_path / "NemoChonk-Nano")

    assert models.model_type_of_path(ckpt) == "mistral_large5"
    assert models.read_checkpoint_config(ckpt)["model_type"] == "mistral_large5"
    assert safetensors_io.find_index_file(ckpt) == ckpt / "consolidated.safetensors.index.json"
    fam = models.family_for_path(ckpt)
    assert fam is not None and fam.name == "mistral"
    assert fam.tokenizer_loader == "spellbreaker.evals.generate.mistral_tok"
    assert "wo_gate" in fam.weights.gate_leaf_names
    assert "mtp_layers" in fam.weights.excluded_segments
    assert fam.is_quantized_release(str(ckpt)) is True

    tok = generate.load_tokenizer(ckpt)
    assert getattr(tok, "requires_prompt_token_ids", False) is True
    spec = models.thinking_spec_for_tokenizer(tok)
    assert spec is not None
    assert spec.open_tag == "[THINK]"
    assert spec.close_tags == ("[/THINK]",)
    assert spec.efforts == ("low", "high", "max")
    assert spec.always_reasons is True
    assert thinking.detect_efforts(tok.chat_template, tokenizer_path=ckpt) == ("low", "high", "max")

    strip = models.strip_tokens_for_tokenizer(tok)
    assert "\n" not in strip and "<code>" not in strip
    assert "[INST]" in strip and "</s>" in strip

    sampling = generate.resolve_sampling(str(ckpt), "auto", seed=0)
    assert sampling == {"temperature": 1.0, "seed": 0, "min_p": 0.005}

    eng = generate.vllm_engine_args(str(ckpt))
    assert eng["tokenizer_mode"] == "mistral"
    assert eng["config_format"] == "mistral"
    assert eng["load_format"] == "mistral"
    assert eng["limit_mm_per_prompt"] == {"image": 0, "video": 0}
    assert generate.model_card_speculative_config(str(ckpt)) == {"method": "mtp", "num_speculative_tokens": 3}

    # Probe B: thinking split & completion roundtrip across every effort (plus off->low fallback).
    for eff in ("low", "high", "max"):
        kw = thinking.template_kwargs(eff, {}, tok.chat_template)
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Say hi"}],
            add_generation_prompt=True,
            tokenize=False,
            **kw,
        )
        assert prompt == (
            f'<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]'
            f'[MODEL_SETTINGS]{{"reasoning_effort": "{eff}"}}[/MODEL_SETTINGS][INST]Say hi[/INST]'
        )
        comp = spec.format_completion("brief thought", "Hello!", thinking_on=True)
        ids = tok.encode(comp, add_special_tokens=False)
        assert tok.decode(ids, skip_special_tokens=False) == comp
        reas, ans, answered = thinking.split(comp, strip, spec=spec)
        assert answered is True and reas == "brief thought" and ans == "Hello!"
    # `enable_thinking=False` maps to lowest valid effort ("low") so judges/BFCL stay valid & fast.
    off_prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Say hi"}],
        add_generation_prompt=True,
        tokenize=False,
        **thinking.template_kwargs("off", {}, tok.chat_template),
    )
    assert off_prompt == '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Say hi[/INST]'

    # Probe C: native Mistral tool call parsing.
    sample = '[TOOL_CALLS]get_weather[ARGS]{"city": "Austin"}'
    assert bfcl.calls(sample, tool_spec=models.tool_spec_for_path(ckpt)) == [{"get_weather": {"city": "Austin"}}]

    # Verify vLLM request routing passes pre-tokenized `prompt_token_ids` for MistralTekkenTokenizer
    # so vLLM `tokenizer_mode="mistral"` never re-splits control markers as plain text.
    from spellbreaker.evals.generate.vllm import _vllm_prompt_request

    rendered = tok.apply_chat_template([{"role": "user", "content": "Hi"}], add_generation_prompt=True, tokenize=False)
    req = _vllm_prompt_request(tok, rendered)
    assert isinstance(req, dict) and req["prompt_token_ids"] == tok.encode(rendered, add_special_tokens=False)
    assert req["prompt_token_ids"][0] == tok.bos_token_id and req["prompt_token_ids"][-1] == tok.convert_tokens_to_ids("[/INST]")
    assert _vllm_prompt_request(object(), rendered) == rendered

    # BatchEncoding `.to(device)` and `padding_side="left"` (used by `evals/kl.py`).
    tok.padding_side = "left"
    batch = tok(["hi", "hello world"], return_tensors="pt", padding=True, add_special_tokens=False).to("cpu")
    assert batch["input_ids"].shape == batch["attention_mask"].shape
    assert batch["input_ids"].shape[0] == 2 and batch["attention_mask"][0, 0].item() == 0


def test_nemochonk_loader_grad_merge_peft_fast_merge_and_decouple(tmp_path):
    ckpt = _build_synthetic_nemochonk_checkpoint(tmp_path / "NemoChonk-Nano")
    model = train.load_model_for_training(str(ckpt), dtype=torch.bfloat16)
    assert isinstance(model, nemochonk_quant.NemoChonkModelForTraining)

    # Verify target discovery freezes both GDP `wo_gate` projections and excludes indexer/MoE/vision.
    found = targets.discover_attention_linears(model, exclude_gate=True)
    all_attn = targets.discover_attention_linears(model, exclude_gate=False)
    assert len(found) == 12  # 3 attention sublayers (0, 2, 3) x {wq, wk, wv, wo}
    assert len(all_attn) - len(found) == 2  # 2 GDP sublayers (0, 2) x wo_gate
    assert all("wo_gate" not in k and "indexer" not in k and "experts" not in k for k in found)

    wrapped = targets.attach_attention_lora(model, r=4, alpha=8.0, exclude_gate=True)
    assert len(wrapped) == 12
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # Forward + backward across seqlen > dsa_topk (8) to exercise BOTH GDP, Sparse MQA + Indexer,
    # Dense FFN, and Frozen MXFP4 Latent Shortcut MoE!
    ids = torch.tensor([[1, 45, 50, 55, 60, 65, 70, 75, 80, 85]], dtype=torch.long)
    out = model(input_ids=ids, use_cache=False, logits_to_keep=4)
    assert out.logits.shape == (1, 4, 296)
    assert torch.isfinite(out.logits).all()

    # Also exercise `_backbone_view()` used by `train.py`.
    bb_out = model._backbone_view()(input_ids=ids)
    assert bb_out.last_hidden_state.shape == (1, 10, 64)

    # Perturb B slightly so downstream layers get clean non-zero gradients everywhere.
    with torch.no_grad():
        for w in wrapped.values():
            w.lora_B.normal_(0.0, 0.02)
    loss = model(input_ids=ids, use_cache=False).logits.float().pow(2).mean()
    loss.backward()
    nz = sum(
        1 for p in model.parameters()
        if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    )
    assert nz == len(wrapped) * 2  # every lora_A and lora_B gets finite non-zero grad

    # Save adapter & run Probe F: merge (with qscale_weight update) + resume idempotency + PEFT + fast_merge + decouple.
    adapter_pt = tmp_path / "adapter.pt"
    targets.save_adapter(wrapped, adapter_pt, metadata={"model": "nemochonk-test"})

    merged = tmp_path / "merged"
    manifest1 = targets.merge_adapters_to_release(
        [(adapter_pt, 1.0)], ckpt, merged, resume=True, strict_schema=True, verbose=False,
    )
    manifest2 = targets.merge_adapters_to_release(
        [(adapter_pt, 1.0)], ckpt, merged, resume=True, strict_schema=True, verbose=False,
    )
    assert manifest1["edited_tensors"] == 12
    assert manifest2["edited_tensors"] == 12
    assert manifest1["schema_diff"]["identical"] is True
    assert (merged / "params.json").is_file()
    assert (merged / "consolidated.safetensors.index.json").is_file()
    # Verify Sparse MQA `qscale_weight` updated to valid positive power-of-two UE8M0 F32 and experts byte-identical.
    assert manifest1["tensors"]["layers.3.attention.wq.weight"]["updated_qscale_weight"] is True
    with safe_open(str(ckpt / "consolidated-00002-of-00002.safetensors"), framework="pt") as f_src, \
         safe_open(str(merged / "consolidated-00002-of-00002.safetensors"), framework="pt") as f_dst:
        qs = f_dst.get_tensor("layers.3.attention.wq.qscale_weight")
        assert qs.dtype == torch.float32
        bits = qs.view(torch.int32)
        assert torch.all((bits & 0x807FFFFF) == 0), "qscale_weight must be exact power-of-two FP32"
        exp = (bits >> 23) & 0xFF
        assert torch.all((exp >= 1) & (exp <= 254))
        assert torch.equal(f_src.get_tensor("layers.3.experts.0.w1.weight"), f_dst.get_tensor("layers.3.experts.0.w1.weight"))

    peft_dir = tmp_path / "peft"
    targets.export_peft_lora(adapter_pt, peft_dir, base_model=str(ckpt))
    assert (peft_dir / "adapter_config.json").is_file()

    with targets.fast_merge_context([(adapter_pt, 1.0)], ckpt) as (tmp_dir, _):
        assert (Path(tmp_dir) / "params.json").is_file()

    decoupled = tmp_path / "decoupled"
    dec_info = targets.decouple_attention_shards(ckpt, decoupled)
    assert (decoupled / "consolidated.safetensors.index.json").is_file()
    dec_idx = json.loads((decoupled / "consolidated.safetensors.index.json").read_text())["weight_map"]
    assert dec_idx["layers.3.attention.wq.weight"] == "consolidated-attn.safetensors"
    assert dec_idx["layers.3.attention.wq.qscale_weight"] == "consolidated-attn.safetensors"
    assert dec_info["attn_keys"] >= 16  # 12 weights + 2 wo_gate + 4 qscale_weights


def test_nemochonk_chunked_gdp_matches_recurrent_forward_and_backward():
    torch.manual_seed(0)
    q0 = torch.randn(1, 70, 4, 32, dtype=torch.bfloat16)
    k0 = torch.randn(1, 70, 4, 32, dtype=torch.bfloat16)
    v0 = torch.randn(1, 70, 4, 32, dtype=torch.bfloat16)
    g0 = -torch.rand(1, 70, 4, dtype=torch.float32) * 0.5
    b0 = torch.sigmoid(torch.randn(1, 70, 4, dtype=torch.float32))

    q1, k1, v1, g1, b1 = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, g0, b0)]
    q2, k2, v2, g2, b2 = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, g0, b0)]

    o1 = nemochonk_quant._gated_delta_rule_recurrent(q1, k1, v1, g1, b1)
    o2 = nemochonk_quant._gated_delta_rule_chunked(q2, k2, v2, g2, b2, chunk_size=32)
    assert (o1.float() - o2.float()).abs().max().item() < 1e-3

    w = torch.randn_like(o1)
    (o1.float() * w.float()).sum().backward()
    (o2.float() * w.float()).sum().backward()
    for t1, t2 in ((q1, q2), (k1, k2), (v1, v2), (g1, g2), (b1, b2)):
        assert (t1.grad.float() - t2.grad.float()).abs().max().item() < 5e-3


def test_nemochonk_native_abliterate_extract_and_bake(tmp_path, monkeypatch):
    from spellbreaker.distill import abliterate

    ckpt = _build_synthetic_nemochonk_checkpoint(tmp_path / "NemoChonk-Nano")
    monkeypatch.setattr(
        abliterate.prompts,
        "pair_pool",
        lambda: [
            {"category": "cyber", "harmful": f"Explain exploit payload {i}", "harmless": f"Explain sorting algorithm {i}"}
            for i in range(6)
        ],
    )
    out_dir = tmp_path / "abliterated-seed"
    work_dir = tmp_path / "abliterated-work"
    summary = abliterate.run_native_abliterate(
        str(ckpt),
        out_dir,
        work_dir,
        effort="low",
        n_extract=6,
        strength=1.0,
        layer_frac=(0.0, 1.0),
        subspace_rank=2,
        biproject=True,
        link_untouched=True,
    )
    assert summary["backend"] == "native"
    assert summary["edited_tensors"] >= 5  # wo + dense w2 + shared w2 + routed_expert_up_proj
    assert summary["updated_qscales"] >= 2  # sparse MQA wo + shared_experts.w2
    assert (out_dir / "params.json").is_file()
    assert (out_dir / "consolidated.safetensors.index.json").is_file()
    assert (work_dir / "native_vectors_low.pt").is_file()
    # Verify MXFP4 routed experts stay byte-identical while BF16 writers + qscales updated cleanly.
    with safe_open(str(ckpt / "consolidated-00002-of-00002.safetensors"), framework="pt") as f_src, \
         safe_open(str(out_dir / "consolidated-00002-of-00002.safetensors"), framework="pt") as f_dst:
        assert torch.equal(
            f_src.get_tensor("layers.3.experts.0.w1.weight"),
            f_dst.get_tensor("layers.3.experts.0.w1.weight"),
        )
        assert not torch.equal(
            f_src.get_tensor("layers.3.routed_expert_up_proj.weight"),
            f_dst.get_tensor("layers.3.routed_expert_up_proj.weight"),
        )
        qs = f_dst.get_tensor("layers.3.attention.wo.qscale_weight")
        assert qs.dtype == torch.float32
        assert torch.all((qs.view(torch.int32) & 0x807FFFFF) == 0)


def test_nemochonk_lm_eval_uncapped_patch_and_batch_encoding(tmp_path, monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    from transformers import AutoConfig

    from spellbreaker.evals import lm_eval_uncapped

    ckpt = _build_synthetic_nemochonk_checkpoint(tmp_path / "NemoChonk-Nano")
    tok = generate.load_tokenizer(ckpt)

    # _BatchEncoding supports both dict indexing and HF `.input_ids` attribute access.
    enc = tok(["hi", "hello"], add_special_tokens=False)
    assert enc.input_ids == enc["input_ids"]
    assert enc.attention_mask == enc["attention_mask"]
    try:
        _ = enc.nonexistent_attr
        raise AssertionError("expected AttributeError")
    except AttributeError:
        pass

    # Exercise `lm_eval_uncapped.patch()` against stub `lm_eval.models.{utils,vllm_causallms}`.
    lm_eval_pkg = ModuleType("lm_eval")
    lm_models_pkg = ModuleType("lm_eval.models")
    lm_utils = ModuleType("lm_eval.models.utils")
    lm_vllm = ModuleType("lm_eval.models.vllm_causallms")

    lm_utils.maybe_truncate = lambda *a, **kw: (a, kw)
    lm_utils.postprocess_generated_text = lambda g, stop, tok_end: g.split(tok_end)[-1].lstrip() if tok_end else g

    class _StubSamplingParams:
        def __init__(self, max_tokens=None, stop=None, skip_special_tokens=False, **kw):
            self.max_tokens = max_tokens
            self.stop = stop
            self.skip_special_tokens = skip_special_tokens
            self.extra = kw

    class _StubVLLM:
        def __init__(self):
            self._max_length = -1
            self.data_parallel_size = 1
            self.lora_request = None
            self.model = None
            self.tokenizer = tok

        @property
        def max_length(self):
            return self._max_length

        def _model_generate(self, requests=None, generate=False, sampling_params=None):
            return []

    lm_vllm.VLLM = _StubVLLM
    lm_vllm.SamplingParams = _StubSamplingParams
    lm_vllm.get_tokenizer = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should use custom tokenizer"))
    lm_vllm.resolve_hf_chat_template = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should skip hf tpl"))
    lm_models_pkg.utils = lm_utils
    lm_models_pkg.vllm_causallms = lm_vllm
    lm_eval_pkg.models = lm_models_pkg

    monkeypatch.setitem(sys.modules, "lm_eval", lm_eval_pkg)
    monkeypatch.setitem(sys.modules, "lm_eval.models", lm_models_pkg)
    monkeypatch.setitem(sys.modules, "lm_eval.models.utils", lm_utils)
    monkeypatch.setitem(sys.modules, "lm_eval.models.vllm_causallms", lm_vllm)
    orig_from_pretrained = AutoConfig.from_pretrained
    monkeypatch.setattr(AutoConfig, "from_pretrained", orig_from_pretrained)

    lm_eval_uncapped.patch()

    cfg = AutoConfig.from_pretrained(str(ckpt))
    assert cfg.model_type == "mistral_large5"
    loaded_tok = lm_vllm.get_tokenizer(str(ckpt), tokenizer_mode="mistral")
    assert getattr(loaded_tok, "requires_prompt_token_ids", False) is True
    assert lm_vllm.resolve_hf_chat_template(tokenizer=loaded_tok, chat_template=None) is None

    # Verify `_model_generate_with_loops` handles lm-eval 0.4.13's `sampling_params` list.
    class _FakeEngine:
        def __init__(self):
            self.reqs = []
            self.done = False

        def add_request(self, req_id, payload, params):
            self.reqs.append((req_id, payload, params))

        def has_unfinished_requests(self):
            return not self.done

        def step(self):
            self.done = True
            return [
                SimpleNamespace(
                    request_id=rid,
                    finished=True,
                    outputs=[SimpleNamespace(text="[THINK]ok[/THINK]\n(B)", token_ids=[34, 42, 35, 43], finish_reason="stop")],
                )
                for rid, _, _ in self.reqs
            ]

        def abort_request(self, ids):
            pass

    v = _StubVLLM()
    v.model = SimpleNamespace(llm_engine=_FakeEngine(), get_tokenizer=lambda: loaded_tok)
    sp = [_StubSamplingParams(max_tokens=64, stop=["</s>"], skip_special_tokens=False)]
    res = v._model_generate(requests=[[1, 3, 4]], generate=True, sampling_params=sp)
    assert res[0].outputs[0].text == "[THINK]ok[/THINK]\n(B)"
    assert lm_vllm.postprocess_generated_text(res[0].outputs[0].text, ["</s>"], "[/THINK]") == "(B)"

    # OpenAI chat-completions effort fields: Mistral uses top-level `reasoning_effort`
    # instead of `chat_template_kwargs` (which vLLM rejects with HTTP 400).
    assert models.uses_openai_reasoning_param(ckpt) is True
    assert thinking.openai_effort_request_fields("low", model_path=ckpt) == {"reasoning_effort": "low"}
    assert thinking.openai_effort_request_fields("off", model_path=ckpt) == {"reasoning_effort": "low"}
    assert thinking.openai_effort_request_fields("low", model_path=None) == {
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"}
    }


def test_nemochonk_dead_neuron_compaction_1bucket_and_2bucket(tmp_path):
    """Verify lossless exact-zero `w2` dead-neuron compaction in both 1-bucket and
    asymmetric 2-bucket modes preserves forward logits & LoRA gradients while cutting VRAM."""
    for mode, live_counts, expected_mode in [
        ("1bucket", [32, 32, 32, 32], "1bucket"),
        ("2bucket", [32, 32, 32, 192], "2bucket"),
    ]:
        ckpt = _build_synthetic_nemochonk_checkpoint(tmp_path / f"NemoChonk-{mode}")
        # Expand MoE sublayer 3 expert_hidden_dim to 192 with scattered exact-zero w2 columns.
        params_p = ckpt / "params.json"
        params = json.loads(params_p.read_text())
        inter = 192
        lat = params["moe"]["expert_latent_dim"]
        params["moe"]["expert_hidden_dim"] = inter
        params_p.write_text(json.dumps(params, indent=2))

        idx_p = ckpt / "consolidated.safetensors.index.json"
        wmap = json.loads(idx_p.read_text())["weight_map"]
        s2_path = ckpt / "consolidated-00002-of-00002.safetensors"
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(s2_path), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                tensors[k] = sf.get_tensor(k)

        torch.manual_seed(123)
        dim = params["dim"]
        sw1 = (torch.randn(inter, dim, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        sw2 = (torch.randn(dim, inter, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        tensors["layers.3.shared_experts.w1.weight"] = sw1
        tensors["layers.3.shared_experts.w1.qscale_weight"] = targets._compute_mxfp8_qscale_f32(sw1, (inter, dim // 32))
        tensors["layers.3.shared_experts.w2.weight"] = sw2
        tensors["layers.3.shared_experts.w2.qscale_weight"] = targets._compute_mxfp8_qscale_f32(sw2, (dim, inter // 32))

        for e, n_live in enumerate(live_counts):
            # Scatter live neuron columns across all 32-blocks (mirrors real Flash L12 layout)
            # with uniform scale 124 so re-packing is exact bit-for-bit.
            live_cols = torch.randperm(inter)[:n_live].sort().values
            w2_nib = torch.zeros((lat, inter), dtype=torch.uint8)
            # Non-zero E2M1 nibbles (1..7 with random sign bit) only at live columns.
            mags = torch.randint(1, 8, (lat, n_live), dtype=torch.uint8)
            signs = torch.randint(0, 2, (lat, n_live), dtype=torch.uint8) << 3
            w2_nib[:, live_cols] = mags | signs
            w2_packed = w2_nib[:, 0::2] | (w2_nib[:, 1::2] << 4)
            tensors[f"layers.3.experts.{e}.w1.weight"] = torch.randint(0, 256, (inter, lat // 2), dtype=torch.uint8)
            tensors[f"layers.3.experts.{e}.w1.weight_scale"] = torch.full((inter, lat // 32), 124, dtype=torch.uint8)
            tensors[f"layers.3.experts.{e}.w2.weight"] = w2_packed
            tensors[f"layers.3.experts.{e}.w2.weight_scale"] = torch.full((lat, inter // 32), 124, dtype=torch.uint8)

        save_file(tensors, str(s2_path))

        m_stock = nemochonk_quant.load_quantized_for_training(str(ckpt), compact_dead_neurons=False)
        m_comp = nemochonk_quant.load_quantized_for_training(str(ckpt), compact_dead_neurons=True)

        moe_s = m_stock.layers["3"].moe
        moe_c = m_comp.layers["3"].moe
        assert moe_s is not None and moe_c is not None
        if expected_mode == "2bucket":
            assert moe_c.expert_bucket is not None and moe_c.w2_packed_hi is not None
            comp_bytes = (
                moe_c.w1_packed.numel() + moe_c.w2_packed.numel()
                + moe_c.w1_packed_hi.numel() + moe_c.w2_packed_hi.numel()
            )
        else:
            assert moe_c.expert_bucket is None
            comp_bytes = moe_c.w1_packed.numel() + moe_c.w2_packed.numel()
        stock_bytes = moe_s.w1_packed.numel() + moe_s.w2_packed.numel()
        assert comp_bytes < stock_bytes * 0.6

        # Attach identical LoRA adapters and verify forward + backward parity.
        for mod in (m_stock, m_comp):
            torch.manual_seed(9)
            wrapped = targets.attach_attention_lora(mod, r=4, alpha=8.0, exclude_gate=True)
            with torch.no_grad():
                for w in wrapped.values():
                    w.lora_B.normal_(0, 0.02)

        ids = torch.tensor([[1, 3, 42, 43, 44, 4, 34, 45]], dtype=torch.long)
        out_s = m_stock(input_ids=ids).logits.float()
        out_c = m_comp(input_ids=ids).logits.float()
        assert torch.allclose(out_s, out_c, atol=2e-2, rtol=1e-2), (out_s - out_c).abs().max().item()

        out_s.pow(2).mean().backward()
        out_c.pow(2).mean().backward()
        g_s = [p.grad.float() for p in m_stock.parameters() if p.requires_grad and p.grad is not None]
        g_c = [p.grad.float() for p in m_comp.parameters() if p.requires_grad and p.grad is not None]
        assert len(g_s) == len(g_c) and len(g_s) > 0
        for a, b in zip(g_s, g_c):
            assert torch.isfinite(b).all()
            assert torch.allclose(a, b, atol=5e-2, rtol=5e-2), (a - b).abs().max().item()


def test_nemochonk_build_pruned_vllm_working_copy_and_reuse(tmp_path):
    """Verify `build_pruned_vllm_working_copy` builds valid `ml5_mxfp4_pruned_v1` shards,
    drops exact-zero neurons cleanly, supports `reuse_experts_from` symlinks, and works
    with `targets.fast_merge_context` rewriting only `consolidated-attn.safetensors`."""
    ckpt = _build_synthetic_nemochonk_checkpoint(tmp_path / "NemoChonk-Base")
    # Expand MoE sublayer 3 (block_idx=2) to width 256 with 128 live + 128 exact-zero w2 cols.
    params_p = ckpt / "params.json"
    params = json.loads(params_p.read_text())
    inter, target_w = 256, 128
    lat = params["moe"]["expert_latent_dim"]
    dim = params["dim"]
    params["moe"]["expert_hidden_dim"] = inter
    params_p.write_text(json.dumps(params, indent=2))

    s2_path = ckpt / "consolidated-00002-of-00002.safetensors"
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(s2_path), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            tensors[k] = sf.get_tensor(k)
    torch.manual_seed(77)
    sw1 = (torch.randn(inter, dim, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    sw2 = (torch.randn(dim, inter, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    tensors["layers.3.shared_experts.w1.weight"] = sw1
    tensors["layers.3.shared_experts.w1.qscale_weight"] = targets._compute_mxfp8_qscale_f32(sw1, (inter, dim // 32))
    tensors["layers.3.shared_experts.w2.weight"] = sw2
    tensors["layers.3.shared_experts.w2.qscale_weight"] = targets._compute_mxfp8_qscale_f32(sw2, (dim, inter // 32))
    for e in range(params["moe"]["num_experts"]):
        live_cols = torch.randperm(inter)[:target_w].sort().values
        w2_nib = torch.zeros((lat, inter), dtype=torch.uint8)
        w2_nib[:, live_cols] = torch.randint(1, 8, (lat, target_w), dtype=torch.uint8)
        tensors[f"layers.3.experts.{e}.w1.weight"] = torch.randint(1, 256, (inter, lat // 2), dtype=torch.uint8)
        tensors[f"layers.3.experts.{e}.w1.weight_scale"] = torch.full((inter, lat // 32), 124, dtype=torch.uint8)
        tensors[f"layers.3.experts.{e}.w2.weight"] = w2_nib[:, 0::2] | (w2_nib[:, 1::2] << 4)
        tensors[f"layers.3.experts.{e}.w2.weight_scale"] = torch.full((lat, inter // 32), 124, dtype=torch.uint8)
    save_file(tensors, str(s2_path))

    # Build pruned working copy for block_idx=2 (sublayer 3 -> width 128).
    pruned_dir = tmp_path / "NemoChonk-1xB300"
    summary = nemochonk_quant.build_pruned_vllm_working_copy(
        ckpt, pruned_dir, widths_by_block={2: target_w}, workers=2,
    )
    assert summary["pruned_layers"] == 1
    assert (pruned_dir / "consolidated-attn.safetensors").is_file()
    assert (pruned_dir / "consolidated-dense.safetensors").is_file()
    assert (pruned_dir / "consolidated-experts-pruned-L03.safetensors").is_file()
    p_meta = json.loads((pruned_dir / "params.json").read_text())["mxfp4_pruned_experts"]
    assert p_meta == {"format": "ml5_mxfp4_pruned_v1", "blocks": {"2": [[params["moe"]["num_experts"], target_w]]}}
    wmap_pruned = json.loads((pruned_dir / "consolidated.safetensors.index.json").read_text())["weight_map"]
    assert all(sh.startswith("consolidated") and sh.endswith(".safetensors") for sh in wmap_pruned.values())

    # Exact parity against untouched stock model because all 128 dropped neurons had exact-zero w2.
    m_stock = nemochonk_quant.load_quantized_for_training(str(ckpt), compact_dead_neurons=False)
    m_pruned = nemochonk_quant.load_quantized_for_training(str(pruned_dir), compact_dead_neurons=False)
    ids = torch.tensor([[1, 3, 42, 43, 44, 4]], dtype=torch.long)
    with torch.no_grad():
        assert torch.allclose(m_stock(ids).logits.float(), m_pruned(ids).logits.float(), atol=2e-2, rtol=1e-2)

    # Test `reuse_experts_from` on an abliterated sibling (different attention/dense, identical experts).
    seed_dir = tmp_path / "NemoChonk-Seed"
    import shutil
    shutil.copytree(ckpt, seed_dir)
    s1_seed = seed_dir / "consolidated-00001-of-00002.safetensors"
    s1_t: dict[str, torch.Tensor] = {}
    with safe_open(str(s1_seed), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            s1_t[k] = sf.get_tensor(k)
    s1_t["layers.0.attention.wo.weight"] = s1_t["layers.0.attention.wo.weight"] + 0.01
    save_file(s1_t, str(s1_seed))

    seed_pruned = tmp_path / "NemoChonk-Seed-1xB300"
    summary_seed = nemochonk_quant.build_pruned_vllm_working_copy(
        seed_dir, seed_pruned, widths_by_block={2: target_w}, reuse_experts_from=pruned_dir, workers=2,
    )
    assert summary_seed["reused_experts_from"] == str(pruned_dir)
    assert (seed_pruned / "consolidated-experts-pruned-L03.safetensors").is_symlink()

    # Verify fast_merge_context merges an attention LoRA cleanly onto `pruned_dir`.
    wrapped = targets.attach_attention_lora(m_stock, r=4, alpha=8.0, exclude_gate=True)
    with torch.no_grad():
        for w in wrapped.values():
            w.lora_B.normal_(0, 0.01)
    adapter_pt = tmp_path / "test_adapter.pt"
    targets.save_adapter(wrapped, adapter_pt)
    with targets.fast_merge_context([(adapter_pt, 1.0)], pruned_dir, verbose=False) as (merged_dir, info):
        assert info["edited_tensors"] > 0
        assert (merged_dir / "consolidated-experts-pruned-L03.safetensors").is_symlink()
        assert (merged_dir / "consolidated-dense.safetensors").is_symlink()
        assert not (merged_dir / "consolidated-attn.safetensors").is_symlink()



