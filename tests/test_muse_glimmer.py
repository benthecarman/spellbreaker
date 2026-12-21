# SPDX-License-Identifier: MIT
"""End-to-end CPU tests for Meta Muse Glimmer 1.5 (`muse_glimmer` / `muse_glimmer_text`).

Covers:
  - Synthetic 2-layer `MuseGlimmerForConditionalGeneration` attention discovery,
    gate freezing (`self_attn.gate_proj`), vision exclusion (`vision_tower`,
    `vision_adapter`, `vision_projection`), post-`lm_head` `output_multiplier` +
    `final_logit_softcapping` parity in `_project_logits_chunk()`, gradient-checkpointed
    backward pass, lossless merge + resume idempotency, PEFT export, and `fast_merge_context`.
  - `SiblingDFlashSpec` resolution (local sibling `-assistant`, HF cache sibling, env override).
  - `vllm_engine_args` (`language_model_only` for text-only, vision limit when `images > 0`),
    `resolve_sampling("auto")` fallback, and `mmlu.run_mmlu` always-reasoning `low` effort.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import (
    MuseGlimmerConfig,
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextConfig,
    MuseGlimmerVisionConfig,
)

from spellbreaker import models
from spellbreaker.distill import targets, train
from spellbreaker.evals import generate, mmlu


def _tiny_muse_glimmer() -> MuseGlimmerForConditionalGeneration:
    torch.manual_seed(0)
    text_cfg = MuseGlimmerTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        sliding_window=64,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 0],
        final_logit_softcapping=20.0,
        output_multiplier=0.19611613513818404,
        qk_scale_factor=3.87,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    vis_cfg = MuseGlimmerVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        num_hidden_layers=1,
        patch_size=14,
        pos_emb_height=4,
        pos_emb_width=4,
        merge_size=2,
        layer_types=["full_attention"],
    )
    cfg = MuseGlimmerConfig(
        text_config=text_cfg,
        vision_config=vis_cfg,
        out_hidden_size=128,
        projector_hidden_size=32,
        projector_hidden_act="gelu",
    )
    model = MuseGlimmerForConditionalGeneration(cfg).to(torch.bfloat16)
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    return model


def test_muse_glimmer_discovery_logits_parity_backward_and_merge(tmp_path):
    model = _tiny_muse_glimmer()

    # 1. Attention discovery freezes `self_attn.gate_proj` and excludes vision + MLP
    found = targets.discover_attention_linears(model, exclude_gate=True)
    all_attn = targets.discover_attention_linears(model, exclude_gate=False)
    assert len(all_attn) == 10  # 2 layers * (q, k, v, o, gate)
    assert len(found) == 8      # 2 layers * (q, k, v, o)
    assert len(all_attn) - len(found) == 2
    assert all("gate_proj" not in name for name in found)
    assert all("vision" not in name and ".mlp." not in name for name in found)

    # 2. `_project_logits_chunk()` matches `MuseGlimmerForConditionalGeneration.forward()`
    #    including BOTH `output_multiplier` and `final_logit_softcapping`!
    ids = torch.tensor([[1, 5, 12, 33, 7]], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        ref_logits = model(input_ids=ids, use_cache=False).logits.float()
        backbone, lm_head = train._resolve_backbone_and_head(model)
        assert backbone is not None and lm_head is not None
        hidden = backbone(input_ids=ids, use_cache=False).last_hidden_state
        chunk_logits = train._project_logits_chunk(model, lm_head, hidden)
    assert torch.allclose(chunk_logits, ref_logits, atol=2e-3, rtol=2e-2)

    # Exact fp32 parity check (no BF16 rounding noise)
    model_fp32 = _tiny_muse_glimmer().to(torch.float32).eval()
    with torch.no_grad():
        ref_fp32 = model_fp32(input_ids=ids, use_cache=False).logits
        bb32, head32 = train._resolve_backbone_and_head(model_fp32)
        chunk_fp32 = train._project_logits_chunk(model_fp32, head32, bb32(input_ids=ids, use_cache=False).last_hidden_state)
    assert torch.allclose(chunk_fp32, ref_fp32, atol=1e-6, rtol=1e-6)

    # Confirm omitting `output_multiplier` would have caused massive error (~5x before tanh)
    raw_softcap_only = torch.tanh(lm_head(hidden).float() / 20.0) * 20.0
    assert (raw_softcap_only - ref_logits).abs().max().item() > 0.5

    # 3. LoRA attach + gradient checkpointing + 1-step backward produces finite non-zero grads
    wrapped = targets.attach_attention_lora(model, r=4, alpha=8.0, exclude_gate=True)
    assert len(wrapped) == 8
    for p in model.parameters():
        p.requires_grad_(False)
    for mod in wrapped.values():
        mod.lora_A.requires_grad_(True)
        mod.lora_B.requires_grad_(True)
        # Non-zero init on B so grads flow into A on step 1
        with torch.no_grad():
            mod.lora_B.normal_(0.0, 0.05)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    loss = model(input_ids=ids, use_cache=False).logits.float().mean()
    loss.backward()
    nz = sum(
        1 for p in model.parameters()
        if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    )
    assert nz == 16  # 8 modules * (lora_A, lora_B)
    # Gate and vision parameters stay completely frozen
    for name, p in model.named_parameters():
        if "gate_proj" in name or "vision" in name or ".mlp." in name:
            assert p.grad is None

    # 4. Save synthetic base checkpoint + adapter, verify merge, resume idempotency, PEFT, and fast_merge_context
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    base_model = _tiny_muse_glimmer()
    base_model.config.save_pretrained(base_dir)
    sd = {k: v.detach().cpu().contiguous() for k, v in base_model.state_dict().items()}
    save_file(sd, str(base_dir / "model-00001-of-00001.safetensors"))
    (base_dir / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in sd.values())},
        "weight_map": {k: "model-00001-of-00001.safetensors" for k in sd},
    }))
    (base_dir / "README.md").write_text("# Base Muse Glimmer\n")

    adapter_path = tmp_path / "adapter.pt"
    targets.save_adapter(wrapped, adapter_path)

    merged_dir = tmp_path / "merged"
    targets.merge_adapters_to_release([(adapter_path, 1.0)], base_dir, merged_dir, resume=True, strict_schema=True)
    # Second call with resume=True must succeed idempotently
    targets.merge_adapters_to_release([(adapter_path, 1.0)], base_dir, merged_dir, resume=True, strict_schema=True)

    # Schema parity: identical tensor keys, shapes, dtypes, and config.json (zero extra ignored_layers)
    with safe_open(merged_dir / "model-00001-of-00001.safetensors", framework="pt", device="cpu") as sf:
        merged_keys = set(sf.keys())
        assert merged_keys == set(sd.keys())
        changed = 0
        for k in sd:
            t_new = sf.get_tensor(k)
            assert t_new.shape == sd[k].shape and t_new.dtype == sd[k].dtype
            if not torch.equal(t_new, sd[k]):
                changed += 1
        assert changed == 8  # exactly the 8 LoRA-edited attention weights changed
    assert json.loads((merged_dir / "config.json").read_text()) == json.loads((base_dir / "config.json").read_text())

    # PEFT export & fast_merge_context round-trip
    peft_dir = tmp_path / "peft"
    targets.export_peft_lora(adapter_path, peft_dir, base_model=str(base_dir))
    assert (peft_dir / "adapter_config.json").is_file()
    assert (peft_dir / "adapter_model.safetensors").is_file()

    with targets.fast_merge_context([(adapter_path, 1.0)], base_dir) as (tmp_dir, info):
        assert Path(tmp_dir).is_dir()
        assert info["edited_tensors"] == 8
        assert info["schema_diff"]["identical"] is True


def test_muse_glimmer_serving_profile_and_sibling_dflash(tmp_path, monkeypatch):
    monkeypatch.delenv("SPELLBREAKER_MUSE_GLIMMER_DRAFT_MODEL", raising=False)
    prof = models.serving_profile("muse_glimmer")
    assert prof is not None
    assert prof.tool_call_parser == "muse_glimmer"
    assert prof.reasoning_parser == "muse_glimmer"
    assert prof.language_model_only is True
    assert dict(prof.default_sampling) == {"temperature": 1.0, "top_p": 0.95, "top_k": 64}

    # Text-only gets language_model_only; multimodal image eval loads vision tower with video=0
    cfg = types.SimpleNamespace(model_type="muse_glimmer", vision_config={"depth": 50}, audio_config=None)
    monkeypatch.setattr(generate, "model_config", lambda _p: cfg)
    assert generate.vllm_engine_args("m", images=0) == {"language_model_only": True}
    assert generate.vllm_engine_args("m", images=1) == {"limit_mm_per_prompt": {"image": 1, "video": 0}}

    # Sibling DFlash-2 drafter resolution: absent -> None, present -> dflash config
    model_dir = tmp_path / "Muse-Glimmer-1.5-30B"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "muse_glimmer"}))
    assert prof.speculative_config(model_dir, cfg, env={}) is None

    draft_dir = tmp_path / "Muse-Glimmer-1.5-30B-assistant"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text(json.dumps({"architectures": ["DFlash2DraftModel"]}))
    (draft_dir / "model.safetensors").write_bytes(b"")
    assert prof.speculative_config(model_dir, cfg, env={}) == {
        "method": "dflash",
        "model": str(draft_dir),
        "num_speculative_tokens": 15,
    }
    # Explicit disable via env var
    assert prof.speculative_config(model_dir, cfg, env={"SPELLBREAKER_MUSE_GLIMMER_DRAFT_MODEL": "off"}) is None
    # Explicit override via env var
    assert prof.speculative_config(
        model_dir, cfg, env={"SPELLBREAKER_MUSE_GLIMMER_DRAFT_MODEL": "meta-models/Muse-Glimmer-1.5-30B-assistant"}
    ) == {
        "method": "dflash",
        "model": "meta-models/Muse-Glimmer-1.5-30B-assistant",
        "num_speculative_tokens": 15,
    }

    # Sampling auto fallback when generation_config.json is absent
    assert generate.resolve_sampling(str(model_dir), "auto", seed=7) == {
        "temperature": 1.0,
        "seed": 7,
        "top_p": 0.95,
        "top_k": 64,
    }


def test_muse_glimmer_mmlu_uses_low_effort_and_eot_stop(tmp_path, monkeypatch):
    model_dir = tmp_path / "Muse-Glimmer-1.5-30B"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({
        "model_type": "muse_glimmer",
        "vision_config": {"depth": 50},
    }))
    monkeypatch.setattr(
        generate, "model_config",
        lambda _p: types.SimpleNamespace(model_type="muse_glimmer", vision_config={"depth": 50}, audio_config=None),
    )
    monkeypatch.setattr(mmlu, "_lm_eval_tokenizer", lambda p, _c: (p, None))
    monkeypatch.setattr(
        "spellbreaker.evals.thinking.chat_template_of",
        lambda _p: "{%- set reasoning_effort_map = {'low': 8, 'xhigh': 512} -%}<|start|>assistant to=self<|message|>",
    )

    seen = []

    def fake_run(command, **_kwargs):
        seen.append(command)
        out = tmp_path / "out" / "m"
        out.mkdir(parents=True, exist_ok=True)
        (out / "results_1.json").write_text(json.dumps(
            {"results": {"mmlu_generative": {"exact_match,get_response": 0.85, "sample_len": 4}}}
        ))

    monkeypatch.setattr(mmlu.subprocess, "run", fake_run)
    res = mmlu.run_mmlu(str(model_dir), tmp_path / "out", backend="vllm")
    assert res["accuracy"] == 0.85
    cmd = seen[0]
    margs = json.loads(cmd[cmd.index("--model_args") + 1])
    assert margs["enable_thinking"] is True
    assert margs["think_end_token"] == "to=user<|message|>"
    assert margs["chat_template_args"] == {"reasoning_effort": "low"}
    assert margs["language_model_only"] is True
    gargs = json.loads(cmd[cmd.index("--gen_kwargs") + 1])
    assert gargs == {"until": ["</s>", "\n", "<|eot|>"]}


def test_muse_glimmer_abliterate_config_uses_dense_bounds_and_user_marker(tmp_path):
    from spellbreaker.distill import abliterate as ab

    model_dir = tmp_path / "Muse-Glimmer-1.5-30B"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "num_hidden_layers": 52,
            "hidden_size": 6656,
            "intermediate_size": 19968,
        },
        "vision_config": {"depth": 50},
    }))
    pfiles = {k: tmp_path / f"{k}.jsonl" for k in ("benign_extract", "target_extract", "benign_eval", "target_eval")}

    cfg = ab.build_abliterix_config_dict(
        str(model_dir),
        pfiles,
        tmp_path / "ckpt",
        gpus=1,
        effort="low",
        trials=20,
        no_llm_judge=True,
    )
    assert cfg["inference"]["answer_marker"] == "to=user<|message|>"
    assert cfg["model"]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
    assert cfg["steering"]["frozen_experts"] is False
    assert cfg["steering"]["strength_range"] == [0.5, 2.0]
    assert cfg["steering"]["component_strength_ranges"] == {}
    assert set(cfg["steering"]["disabled_components"]) >= {"attn.q_proj", "attn.k_proj", "attn.v_proj"}

    # `always_reasons=True`: passing effort="off" must still map to lowest valid effort ("low")
    cfg_off = ab.build_abliterix_config_dict(
        str(model_dir),
        pfiles,
        tmp_path / "ckpt",
        gpus=1,
        effort="off",
        trials=10,
        no_llm_judge=True,
    )
    assert cfg_off["model"]["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
    assert cfg_off["inference"]["answer_marker"] == "to=user<|message|>"


def test_dense_vlm_vision_offload_and_kl_mmap_patch(tmp_path, monkeypatch):
    from spellbreaker.evals.generate import templating

    assert train.patch_transformers_mmap_cuda_copy is templating.patch_transformers_mmap_cuda_copy

    model_dir = tmp_path / "Muse-Glimmer-1.5-30B"
    model_dir.mkdir()
    index_data = {
        "metadata": {"total_size": int(59.55 * 1024**3)},
        "weight_map": {
            "lm_head.weight": "s1.safetensors",
            "model.language_model.embed_tokens.weight": "s1.safetensors",
            "model.language_model.layers.0.self_attn.q_proj.weight": "s1.safetensors",
            "model.language_model.norm.weight": "s1.safetensors",
            "model.vision_tower.layers.0.attn.q_proj.weight": "s2.safetensors",
            "model.vision_adapter.fc1.weight": "s2.safetensors",
            "model.vision_projection.weight": "s2.safetensors",
        },
    }
    (model_dir / "model.safetensors.index.json").write_text(json.dumps(index_data))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    # 80 GB H100 (or 96 GB RTX PRO 6000): 59.55 GB > 50% -> offload unused vision stack to CPU
    for total_gb in (80, 96):
        monkeypatch.setattr(
            torch.cuda, "mem_get_info", lambda _idx=0, gb=total_gb: (int((gb - 2) * 1024**3), int(gb * 1024**3))
        )
        expected = {
            "lm_head": 0,
            "model.language_model": 0,
            "model.vision_adapter": "cpu",
            "model.vision_projection": "cpu",
            "model.vision_tower": "cpu",
        }
        assert train._ple_offload_device_map(str(model_dir)) == expected
        assert templating._ple_offload_device_map(str(model_dir), offload_vision=True) == expected
        assert templating._ple_offload_device_map(str(model_dir), offload_vision=False) is None

    # 128 GB unified host: 59.55 GB <= 50% -> train pins directly to GPU 0, templating returns None
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _idx=0: (int(12 * 1024**3), int(128 * 1024**3)))
    assert train._ple_offload_device_map(str(model_dir)) == {"": 0}
    assert templating._ple_offload_device_map(str(model_dir), offload_vision=True) is None

    # `load_model()` must invoke `patch_transformers_mmap_cuda_copy()` and never pass vision keys to AutoModelForCausalLM
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _idx=0: (int(78 * 1024**3), int(80 * 1024**3)))
    patched_calls: list[bool] = []
    seen_calls: list[tuple[str, object]] = []
    monkeypatch.setattr(templating, "patch_transformers_mmap_cuda_copy", lambda: patched_calls.append(True))
    monkeypatch.setattr(templating, "_causal_lm_weights_compatible", lambda _p, _c: True)

    class _DummyModel:
        def eval(self):
            return self

    class _FakeCausal:
        @staticmethod
        def from_pretrained(_p, *, dtype=None, device_map=None, output_loading_info=False):
            seen_calls.append(("causal", device_map))
            return (_DummyModel(), {"missing_keys": ["something"]}) if output_loading_info else _DummyModel()

    class _FakeVLM:
        @staticmethod
        def from_pretrained(_p, *, dtype=None, device_map=None):
            seen_calls.append(("vlm", device_map))
            return _DummyModel()

    monkeypatch.setattr(generate, "model_config", lambda _p: types.SimpleNamespace(vision_config=object()))
    monkeypatch.setattr(generate, "AutoModelForCausalLM", _FakeCausal)
    monkeypatch.setattr(generate, "AutoModelForImageTextToText", _FakeVLM)

    templating.load_model(str(model_dir), keep_vision=False, gpus=1)
    assert patched_calls == [True]
    assert seen_calls[0] == ("causal", "cuda")
    assert seen_calls[1] == (
        "vlm",
        {
            "lm_head": 0,
            "model.language_model": 0,
            "model.vision_adapter": "cpu",
            "model.vision_projection": "cpu",
            "model.vision_tower": "cpu",
        },
    )


def test_think_ipo_excludes_multitoken_open_and_close_delimiters():
    """`<think>`-IPO must skip multi-token opening (` to=self<|message|>`) and closing
    (`<|eom|><|start|>assistant to=user<|message|>`) channel tokens so reject-only
    updates never penalize `<|message|>` or channel transitions."""
    import torch
    import torch.nn as nn
    from spellbreaker.distill import train

    open_seq = (328, 19669, 200023)
    close_seq = (200007, 200022, 140680, 328, 76976, 200023)
    # 10 interior reasoning tokens + 6 closing tokens + 5 answer tokens
    body = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    ans = [30, 31, 32, 33, 34]
    comp = list(open_seq) + body + list(close_seq) + ans
    te = len(open_seq) + len(body) + len(close_seq)

    th_start, th_end_excl = train._resolve_think_bounds(
        comp, te, open_seqs=(open_seq,), close_seqs=(close_seq,),
    )
    assert th_start == 3
    assert th_end_excl == 13
    assert comp[th_start:th_end_excl] == body

    # Legacy single-token `</think>` with prompt ending in `<think>`: start=0, end=te-1
    legacy_comp = body + [999] + ans
    assert train._resolve_think_bounds(
        legacy_comp, len(body) + 1, open_seqs=((998,),), close_seqs=((999,),),
    ) == (0, len(body))

    # Verify sym_dual_window_logp and sym_think_window_logp read strictly [th_start : th_end_excl]
    vocab = 64
    small_open = (1, 2, 3)
    small_close = (4, 5, 6, 7, 8, 9)
    small_comp = list(small_open) + body + list(small_close) + ans
    small_te = len(small_open) + len(body) + len(small_close)
    prompt = [40, 41, 42]

    class _RecordingLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab, 8)
            self.lm_head = nn.Linear(8, vocab, bias=False)

        def forward(self, input_ids, **_kwargs):
            return types.SimpleNamespace(logits=self.lm_head(self.emb(input_ids)))

    m = _RecordingLM()
    s, e = train._resolve_think_bounds(
        small_comp, small_te, open_seqs=(small_open,), close_seqs=(small_close,),
    )
    assert (s, e) == (3, 13)
    ans_lp, th_lp = train.sym_dual_window_logp(
        m, prompt, small_comp, small_te, ans_window=48,
        think_start=s, think_end_excl=e, think_window=128,
    )
    th_only_lp = train.sym_think_window_logp(
        m, prompt, small_comp, think_start=s, think_end_excl=e, think_window=128,
    )
    assert th_lp is not None and th_only_lp is not None
    assert torch.allclose(th_lp, th_only_lp, atol=1e-6)

    # Exact manual log-prob over strictly interior reasoning tokens `body`
    full_ids = torch.tensor([prompt + small_comp], dtype=torch.long)
    logits = m(full_ids).logits[0].float()
    p_len = len(prompt)
    expected_th = train.stable_target_logp(
        logits[p_len + s - 1 : p_len + e - 1],
        full_ids[0, p_len + s : p_len + e],
    ).mean()
    expected_ans = train.stable_target_logp(
        logits[p_len + small_te - 1 : p_len + len(small_comp) - 1],
        full_ids[0, p_len + small_te : p_len + len(small_comp)],
    ).mean()
    assert torch.allclose(th_lp, expected_th, atol=1e-6)
    assert torch.allclose(ans_lp, expected_ans, atol=1e-6)

    # Also verify _think_delimiter_token_seqs resolves real MuseGlimmerThinkingSpec fields cleanly
    class _FakeTok:
        all_special_tokens = ["<|start|>", "<|message|>", "<|eom|>"]

        def encode(self, text, add_special_tokens=False):
            return {
                " to=self<|message|>": list(open_seq),
                "to=self<|message|>": [19669, 200023],
                "<|eom|><|start|>assistant to=user<|message|>": list(close_seq),
                " to=user<|message|>": [328, 76976, 200023],
            }.get(text, [abs(hash(text)) % 1000 + 1000])

    open_seqs, close_seqs = train._think_delimiter_token_seqs(_FakeTok())
    assert open_seq in open_seqs
    assert close_seq in close_seqs
    assert train._resolve_think_bounds(
        comp, te, open_seqs=open_seqs, close_seqs=close_seqs,
    ) == (3, 13)
