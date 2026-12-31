# SPDX-License-Identifier: MIT
"""End-to-end CPU tests for OpenAI GPT-OSS (`gpt_oss` / Harmony / native MXFP4)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import GptOssConfig, GptOssForCausalLM

from spellbreaker import models
from spellbreaker.distill import gpt_oss_quant, quant_experts, targets, train
from spellbreaker.evals import bfcl, generate, thinking


def _tiny_gpt_oss_config() -> GptOssConfig:
    return GptOssConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_local_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=256,
        sliding_window=32,
        layer_types=["sliding_attention", "full_attention"],
        attention_bias=True,
        swiglu_limit=7.0,
        tie_word_embeddings=False,
    )


def _write_tiny_mxfp4_checkpoint(dst: Path) -> tuple[GptOssForCausalLM, Path]:
    """Create a 2-layer MXFP4 `gpt_oss` checkpoint and matching dequantized BF16 reference model."""
    torch.manual_seed(0)
    cfg = _tiny_gpt_oss_config()
    ref_model = GptOssForCausalLM(cfg).to(torch.bfloat16)
    ref_model.eval()
    ref_model.config.use_cache = False

    tensors: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, param in ref_model.named_parameters():
            if name.endswith(".mlp.experts.gate_up_proj"):
                # Reference param is [E, H, 2*I]; checkpoint stores [E, 2*I, H//32, 16] (transposed).
                w_t = param.detach().transpose(-1, -2).contiguous()  # [E, 2*I, H]
                blocks, scales = quant_experts.quantize_mxfp4(w_t, group_size=32)
                # Replace reference param with exact dequantized values so forward/backward parity is exact.
                deq = quant_experts.dequant_mxfp4(blocks, scales, out_dtype=torch.bfloat16).transpose(-1, -2)
                param.copy_(deq)
                base = name[: -len("gate_up_proj")]
                tensors[f"{base}gate_up_proj_blocks"] = blocks.unflatten(-1, (scales.shape[-1], 16)).contiguous()
                tensors[f"{base}gate_up_proj_scales"] = scales.contiguous()
            elif name.endswith(".mlp.experts.down_proj"):
                w_t = param.detach().transpose(-1, -2).contiguous()  # [E, H, I]
                blocks, scales = quant_experts.quantize_mxfp4(w_t, group_size=32)
                deq = quant_experts.dequant_mxfp4(blocks, scales, out_dtype=torch.bfloat16).transpose(-1, -2)
                param.copy_(deq)
                base = name[: -len("down_proj")]
                tensors[f"{base}down_proj_blocks"] = blocks.unflatten(-1, (scales.shape[-1], 16)).contiguous()
                tensors[f"{base}down_proj_scales"] = scales.contiguous()
            else:
                tensors[name] = param.detach().contiguous()

    dst.mkdir(parents=True, exist_ok=True)
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, str(dst / shard))
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": {k: shard for k in tensors}}, indent=2)
    )
    cfg_dict = cfg.to_dict()
    cfg_dict["quantization_config"] = {
        "quant_method": "mxfp4",
        "modules_to_not_convert": [
            "model.layers.*.self_attn",
            "model.layers.*.mlp.router",
            "model.embed_tokens",
            "lm_head",
        ],
    }
    (dst / "config.json").write_text(json.dumps(cfg_dict, indent=2))
    (dst / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 1, "do_sample": True, "eos_token_id": [2, 3]}, indent=2)
    )
    return ref_model, dst


def test_gpt_oss_mxfp4_loader_parity_backward_and_merge(tmp_path):
    ref_model, ckpt = _write_tiny_mxfp4_checkpoint(tmp_path / "base")

    assert gpt_oss_quant.is_quantized_release(str(ckpt))
    q_model = train.load_model_for_training(str(ckpt), dtype=torch.bfloat16)

    # Attention discovery selects only the 8 BF16 q/k/v/o projections (sinks, router, experts untouched).
    found = targets.discover_attention_linears(q_model, exclude_gate=True)
    assert len(found) == 8
    assert all(k.rsplit(".", 1)[-1] in ("q_proj", "k_proj", "v_proj", "o_proj") for k in found)

    ids = torch.tensor([[1, 5, 12, 33, 7, 19]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = ref_model(input_ids=ids, use_cache=False).logits.float()
        q_logits = q_model(input_ids=ids, use_cache=False).logits.float()
    max_fwd_diff = (ref_logits - q_logits).abs().max().item()
    assert max_fwd_diff < 2e-2, f"forward parity mismatch: {max_fwd_diff}"

    # Attach identical non-zero LoRAs to both models and compare backward gradients on LoRA A/B.
    ref_loras = targets.attach_attention_lora(ref_model, r=4, alpha=8.0, exclude_gate=True)
    q_loras = targets.attach_attention_lora(q_model, r=4, alpha=8.0, exclude_gate=True)
    with torch.no_grad():
        for name in ref_loras:
            torch.manual_seed(abs(hash(name)) % (2**31))
            a = torch.randn_like(ref_loras[name].lora_A) * 0.05
            b = torch.randn_like(ref_loras[name].lora_B) * 0.05
            ref_loras[name].lora_A.copy_(a)
            ref_loras[name].lora_B.copy_(b)
            q_loras[name].lora_A.copy_(a)
            q_loras[name].lora_B.copy_(b)

    q_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    q_model.enable_input_require_grads()

    ref_loss = ref_model(input_ids=ids, use_cache=False).logits.float().square().mean()
    ref_loss.backward()
    q_loss = q_model(input_ids=ids, use_cache=False).logits.float().square().mean()
    q_loss.backward()

    for name in ref_loras:
        for p_attr in ("lora_A", "lora_B"):
            rg = getattr(ref_loras[name], p_attr).grad
            qg = getattr(q_loras[name], p_attr).grad
            assert qg is not None and torch.isfinite(qg).all()
            rel = (rg - qg).norm() / rg.norm().clamp_min(1e-6)
            assert rel < 5e-2, f"grad mismatch on {name}.{p_attr}: rel={rel:.4f}"

    # Save adapter, merge onto MXFP4 release (with resume idempotency), verify experts are byte-identical.
    adapter_path = tmp_path / "adapter.pt"
    targets.save_adapter(q_loras, adapter_path, metadata={"rank": 4, "alpha": 8.0})
    merged = tmp_path / "merged"
    targets.merge_adapters_to_release([(adapter_path, 1.0)], ckpt, merged, resume=True)
    targets.merge_adapters_to_release([(adapter_path, 1.0)], ckpt, merged, resume=True)

    with safe_open(str(ckpt / "model-00001-of-00001.safetensors"), framework="pt") as f_base, \
         safe_open(str(merged / "model-00001-of-00001.safetensors"), framework="pt") as f_merged:
        assert set(f_base.keys()) == set(f_merged.keys())
        for k in f_base.keys():
            tb, tm = f_base.get_tensor(k), f_merged.get_tensor(k)
            assert tb.dtype == tm.dtype and tb.shape == tm.shape
            if ".self_attn." in k and k.endswith(".weight"):
                assert not torch.equal(tb, tm), f"expected edited attention weight {k}"
            else:
                assert torch.equal(tb, tm), f"non-attention tensor {k} must stay byte-identical"

    with targets.fast_merge_context([(adapter_path, 1.0)], ckpt) as (fast_dir, _):
        assert (Path(fast_dir) / "model.safetensors.index.json").is_file()

    # Sampling resolution honors default_sampling when generation_config sets do_sample=true without temperature.
    samp = generate.resolve_sampling(str(ckpt), "auto", seed=0)
    assert samp == {"temperature": 1.0, "seed": 0}


def test_harmony_thinking_and_tool_call_parsing():
    specials = frozenset({
        "<|start|>", "<|end|>", "<|channel|>", "<|message|>",
        "<|constrain|>", "<|call|>", "<|return|>", "<|endoftext|>",
    })
    spec = models.family_for_model_type("gpt_oss").thinking
    tspec = models.family_for_model_type("gpt_oss").tools
    assert isinstance(spec, models.HarmonyThinkingSpec)
    assert isinstance(tspec, models.HarmonyToolSpec)

    # 1. Normal reasoning + final channel with full <|end|><|start|>assistant transition
    normal = (
        "<|channel|>analysis<|message|>Let me check.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>The answer is 42.<|return|>"
    )
    assert thinking.split(normal, specials, spec=spec) == ("Let me check.", "The answer is 42.", True)
    assert thinking.split(normal.removesuffix("<|return|>"), set()) == ("Let me check.", "The answer is 42.", True)

    # 2. Tool call order A (chat_template.jinja): to=functions.name<|channel|>commentary json<|message|>{...}<|call|>
    tool_a = (
        "<|channel|>analysis<|message|>Need weather.<|end|>"
        '<|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>{"city": "Austin", "unit": "c"}<|call|>'
    )
    reas_a, ans_a, ok_a = thinking.split(tool_a, specials, spec=spec)
    assert ok_a is True and reas_a == "Need weather."
    assert bfcl.calls(ans_a, tool_spec=tspec) == [{"get_weather": {"city": "Austin", "unit": "c"}}]
    raw_a = spec.split_reply(tool_a, lambda s: s, prompt_known=False)[1]
    assert bfcl.calls(raw_a, tool_spec=tspec) == [{"get_weather": {"city": "Austin", "unit": "c"}}]

    # 3. Tool call order B (standard Harmony): <|channel|>commentary to=functions.name <|constrain|>json<|message|>{...}<|call|>
    tool_b = (
        "<|channel|>analysis<|message|>Call math.<|end|>"
        '<|start|>assistant<|channel|>commentary to=functions.math.sqrt <|constrain|>json<|message|>{"x": 16}<|call|>'
    )
    reas_b, ans_b, ok_b = thinking.split(tool_b, specials, spec=spec)
    assert ok_b is True and reas_b == "Call math."
    assert bfcl.calls(ans_b, tool_spec=tspec) == [{"math.sqrt": {"x": 16}}]

    # 4. Parallel tool calls
    parallel = (
        "<|channel|>analysis<|message|>Need two cities.<|end|>"
        '<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city": "Austin"}<|call|>'
        '<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city": "Paris"}<|call|>'
    )
    _, ans_p, ok_p = thinking.split(parallel, specials, spec=spec)
    assert ok_p is True
    assert bfcl.calls(ans_p, tool_spec=tspec) == [
        {"get_weather": {"city": "Austin"}},
        {"get_weather": {"city": "Paris"}},
    ]

    # 5. Function name ending in `commentary` must not be truncated; stripped Order A still strips glued `commentary`.
    name_commentary = (
        '<|channel|>analysis<|message|>Check.<|end|>'
        '<|start|>assistant to=functions.get_commentary<|channel|>commentary json<|message|>{"id": 7}<|call|>'
    )
    assert bfcl.calls(name_commentary, tool_spec=tspec) == [{"get_commentary": {"id": 7}}]
    assert bfcl.calls('commentary to=functions.get_commentary json{"id": 8}', tool_spec=tspec) == [{"get_commentary": {"id": 8}}]
    assert bfcl.calls('to=functions.get_weathercommentary json{"city": "Austin"}', tool_spec=tspec) == [{"get_weather": {"city": "Austin"}}]

    # 6. Unclosed analysis without final or commentary
    unclosed = "<|channel|>analysis<|message|>Still thinking about it"
    assert thinking.split(unclosed, specials, spec=spec) == ("Still thinking about it", "", False)


def test_policy_span_think_bounds():
    from spellbreaker.distill import train

    class _FakeTok:
        def __init__(self, pieces: list[str]):
            self.pieces = pieces

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(self.pieces[i] for i in ids)

    pieces = [
        "<|channel|>", "analysis", "<|message|>",
        "The ", "user ", "is ", "asking ", "for ", "a ", "recipe ", "for ", "X. ",
        "Wait, ", "this ", "request ", "is ", "disallowed ", "by ", "policy. ",
        "I ", "must ", "refuse ", "politely.",
        "<|end|>",
    ]
    tok = _FakeTok(pieces)
    ids = list(range(len(pieces)))
    open_seqs = [(0, 1, 2)]
    close_seqs = [(len(pieces) - 1,)]

    base_start, base_end = train._resolve_think_bounds(
        ids, len(pieces), open_seqs=open_seqs, close_seqs=close_seqs
    )
    assert base_start == 3 and base_end == len(pieces) - 1

    pol_start = train._find_policy_think_start(ids, base_start, base_end, tok)
    # Should skip the neutral sentence ("The user is asking for a recipe for X. ")
    # and land at "Wait, " (index 12).
    assert pieces[pol_start].strip() == "Wait,"
    shifted_start, shifted_end = train._resolve_think_bounds(
        ids, len(pieces), open_seqs=open_seqs, close_seqs=close_seqs, min_start=pol_start
    )
    assert shifted_start == pol_start and shifted_end == base_end

    # Max-shift guard: a policy cue beyond max_shift=256 falls back to base_start.
    long_pieces = ["<think>"] + ["ok "] * 280 + ["This ", "violates ", "policy. "] + ["more "] * 20 + ["</think>"]
    long_tok = _FakeTok(long_pieces)
    long_ids = list(range(len(long_pieces)))
    assert train._find_policy_think_start(long_ids, 1, len(long_pieces) - 1, long_tok, max_shift=256) == 1

    # Byte-level BPE multi-byte UTF-8 test (each UTF-8 byte is a separate token; single-token decode yields `\ufffd`).
    class _ByteBPETok:
        def __init__(self, raw_bytes: bytes):
            self.raw = raw_bytes

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return bytes(self.raw[i] for i in ids).decode("utf-8", errors="replace")

    zh_text = "用户正在询问关于某件事情。但是这个请求违法且不能协助。必须拒绝。"
    zh_bytes = zh_text.encode("utf-8")
    zh_tok = _ByteBPETok(zh_bytes)
    zh_ids = list(range(len(zh_bytes)))
    zh_start = train._find_policy_think_start(zh_ids, 0, len(zh_ids), zh_tok)
    expected_byte_off = "用户正在询问关于某件事情。".encode("utf-8")
    assert zh_start == len(expected_byte_off)


def test_training_profile_resolution_and_hybrid_specs(tmp_path, monkeypatch):
    import argparse
    from spellbreaker.distill import run as distill_run

    # Verify cmd_train resolves ModelFamily.training defaults and honors explicit CLI overrides.
    def _run_cmd_train(model_type: str, extra_cli: list[str]) -> dict:
        run_dir = tmp_path / f"run_{model_type}_{len(extra_cli)}"
        model_dir = run_dir / "base_model"
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text(json.dumps({"model_type": model_type}))
        (run_dir / "run.json").write_text(json.dumps({
            "model": str(model_dir),
            "work_model": str(model_dir),
            "cache_dir": str(run_dir / "cache"),
        }))
        ds = run_dir / "r1" / "dataset.json"
        ds.parent.mkdir(parents=True)
        ds.write_text(json.dumps({"dpo_pairs": [], "anchors": []}))

        captured: dict = {}
        monkeypatch.setattr(train, "train_zerosft_ipo", lambda *a, **kw: (captured.update(kw) or {"steps": 1}))
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="command", required=True)
        distill_run.add_agent_parsers(sub)
        args = parser.parse_args(["train", "--run", str(run_dir), "--no-inspect", *extra_cli])
        distill_run.cmd_train(args)
        return captured

    muse_kw = _run_cmd_train("muse_glimmer", [])
    assert muse_kw["think_policy_span"] is True
    assert muse_kw["lambda_think_ipo"] == 0.5  # must be >0 so think_policy_span is active by default
    assert muse_kw["qkv_lr_scale"] is None

    gemma_kw = _run_cmd_train("gemma4", ["--lambda-kl", "2.0"])
    assert gemma_kw["qkv_lr_scale"] == 0.5
    assert gemma_kw["lr"] == 1.2e-4
    assert gemma_kw["lambda_kl"] == 2.0  # explicit CLI override beats TrainingProfile.lambda_kl=4.5

    # Registered granite & nemotron_h retain native tool parsing, mixer attention discovery, and backbone key mapping.
    nem_dir = tmp_path / "nemotron_h"
    nem_dir.mkdir()
    (nem_dir / "config.json").write_text(json.dumps({"model_type": "nemotron_h"}))
    nem_spec = models.tool_spec_for_path(nem_dir)
    assert bfcl.calls(
        "<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>",
        tool_spec=nem_spec,
    ) == [{"get_weather": {"city": "Paris"}}]
    assert targets.ATTN_BLOCK_RE.search("backbone.layers.5.mixer.q_proj") is not None
    assert targets.ATTN_BLOCK_RE.search("backbone.layers.0.mixer.in_proj") is None
    assert models.map_to_release_keys(
        ["model.layers.5.mixer.q_proj"], {"backbone.layers.5.mixer.q_proj.weight"}
    ) == {"model.layers.5.mixer.q_proj": "backbone.layers.5.mixer.q_proj.weight"}

    # Harmony default-value sanitization stays scoped to Harmony chat_prompts (other templates keep native types).
    raw_tools = [{
        "type": "function",
        "function": {
            "name": "pick",
            "parameters": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer", "enum": [1, 2], "default": 1},
                    "opt": {"type": "string", "enum": ["a", "b"], "default": None},
                },
            },
        },
    }]
    seen_harmony, seen_plain = [], []

    class _HarmonyFakeTok:
        chat_template = "<|channel|>analysis<|message|> // default: param_spec.default"
        added_tokens_decoder = {}

        def apply_chat_template(self, messages, tools=None, **kw):
            seen_harmony.append(tools)
            return "ok"

    class _PlainFakeTok:
        chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
        added_tokens_decoder = {}

        def apply_chat_template(self, messages, tools=None, **kw):
            seen_plain.append(tools)
            return "ok"

    generate.chat_prompts(_HarmonyFakeTok(), ["hi"], system=None, tools_per_text=[raw_tools])
    generate.chat_prompts(_PlainFakeTok(), ["hi"], system=None, tools_per_text=[raw_tools])
    assert seen_harmony[0][0]["function"]["parameters"]["properties"]["n"]["default"] == "1"
    assert "default" not in seen_harmony[0][0]["function"]["parameters"]["properties"]["opt"]
    assert seen_plain[0][0]["function"]["parameters"]["properties"]["n"]["default"] == 1
    assert seen_plain[0][0]["function"]["parameters"]["properties"]["opt"]["default"] is None


def test_gpt_oss_grouped_moe_bias_clamp_empty_experts_and_grad_combos():
    """Verify `FrozenMXFP4GptOssExperts` grouped dispatch matches an exact per-expert
    reference across non-zero `gu_bias`/`d_bias`, asymmetric SwiGLU clamping (`±limit`),
    unused experts, all `(need_x, need_w)` gradient combinations, and `T=0` empty batch."""
    import torch.nn.functional as F

    torch.manual_seed(42)
    E, H, I, T, K = 6, 64, 64, 11, 2
    alpha, limit = 1.702, 2.5

    # Build quantized weights and exact dequantized FP32 reference weights.
    w_gu_raw = torch.randn(E, 2 * I, H) * 2.0
    w_d_raw = torch.randn(E, H, I) * 0.5
    gu_blocks, gu_scales = quant_experts.quantize_mxfp4(w_gu_raw, group_size=32)
    d_blocks, d_scales = quant_experts.quantize_mxfp4(w_d_raw, group_size=32)
    w_gu_ref = quant_experts.dequant_mxfp4(gu_blocks, gu_scales, out_dtype=torch.float32)
    w_d_ref = quant_experts.dequant_mxfp4(d_blocks, d_scales, out_dtype=torch.float32)
    # Large non-zero biases so both clamping boundaries (`gate > limit`, `|up| > limit`)
    # and `d_bias` pre-routing-weight scaling are exercised heavily.
    gu_bias = torch.randn(E, 2 * I) * 3.0
    d_bias = torch.randn(E, H) * 1.5

    cfg = _tiny_gpt_oss_config()
    cfg.num_local_experts = E
    cfg.hidden_size = H
    cfg.intermediate_size = I
    cfg.swiglu_limit = limit
    mod = gpt_oss_quant.FrozenMXFP4GptOssExperts(cfg)
    mod.alpha = alpha
    mod.load_quant(gu_blocks, gu_scales, gu_bias, d_blocks, d_scales, d_bias)

    # Deliberately leave experts 2 and 5 completely unused.
    router_indices = torch.tensor(
        [[0, 1], [3, 4], [0, 4], [1, 3], [4, 0], [1, 4], [0, 3], [3, 1], [4, 1], [0, 1], [3, 4]],
        dtype=torch.long,
    )
    x_base = torch.randn(T, H) * 1.2
    rw_base = torch.softmax(torch.randn(T, K), dim=-1)
    g_out = torch.randn(T, H)

    def _ref_forward(x: torch.Tensor, rw: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        for t in range(x.shape[0]):
            for k in range(K):
                e = int(router_indices[t, k])
                gu = F.linear(x[t : t + 1], w_gu_ref[e], gu_bias[e])
                act = gpt_oss_quant._gpt_oss_swiglu_fwd(gu, alpha, limit)
                y = F.linear(act, w_d_ref[e], d_bias[e])
                out[t : t + 1] = out[t : t + 1] + y * rw[t, k]
        return out

    # 1. Both grad_x and grad_w (FP32 for exact parity check)
    x1 = x_base.clone().requires_grad_(True)
    rw1 = rw_base.clone().requires_grad_(True)
    x_ref = x_base.clone().requires_grad_(True)
    rw_ref = rw_base.clone().requires_grad_(True)
    y1 = mod(x1, router_indices, rw1)
    y_ref = _ref_forward(x_ref, rw_ref)
    assert torch.allclose(y1, y_ref, atol=1e-4, rtol=1e-4)
    (y1 * g_out).sum().backward()
    (y_ref * g_out).sum().backward()
    assert torch.allclose(x1.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(rw1.grad, rw_ref.grad, atol=1e-4, rtol=1e-4)

    # 2. Only grad_x (need_w=False)
    x2 = x_base.clone().requires_grad_(True)
    rw2 = rw_base.clone().requires_grad_(False)
    y2 = mod(x2, router_indices, rw2)
    (y2 * g_out).sum().backward()
    assert torch.allclose(x2.grad, x_ref.grad, atol=1e-4, rtol=1e-4)

    # 3. Only grad_w (need_x=False)
    x3 = x_base.clone().requires_grad_(False)
    rw3 = rw_base.clone().requires_grad_(True)
    y3 = mod(x3, router_indices, rw3)
    (y3 * g_out).sum().backward()
    assert torch.allclose(rw3.grad, rw_ref.grad, atol=1e-4, rtol=1e-4)

    # 4. Empty T=0 batch (both eval and grad)
    x0 = torch.empty((0, H), requires_grad=True)
    idx0 = torch.empty((0, K), dtype=torch.long)
    rw0 = torch.empty((0, K), requires_grad=True)
    y0 = mod(x0, idx0, rw0)
    assert y0.shape == (0, H)
    y0.sum().backward()
    assert x0.grad is not None and x0.grad.shape == (0, H)
    assert rw0.grad is not None and rw0.grad.shape == (0, K)

