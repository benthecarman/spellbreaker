# SPDX-License-Identifier: MIT
"""Unit tests for the model-agnostic `spellbreaker.distill` pipeline."""

import json
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from spellbreaker.distill import harvest, release, targets, train


class _TinyLlamaLike(nn.Module):
    """Minimal dense+vision+MLP model covering standard HF attention names."""

    def __init__(self, hidden: int = 16, vocab: int = 32):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        layer.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
        layer.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
        layer.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        layer.mlp = nn.Module()
        layer.mlp.gate_proj = nn.Linear(hidden, hidden, bias=False)
        layer.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)
        self.model.layers = nn.ModuleList([layer])
        # Vision tower attention must NEVER be selected.
        vlayer = nn.Module()
        vlayer.self_attn = nn.Module()
        vlayer.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.vision_tower = nn.Module()
        self.vision_tower.layers = nn.ModuleList([vlayer])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        x = self.model.embed_tokens(input_ids)
        attn = self.model.layers[0].self_attn
        h = attn.o_proj(attn.q_proj(x) + attn.k_proj(x) + attn.v_proj(x))
        x = x + h
        x = x + self.model.layers[0].mlp.down_proj(self.model.layers[0].mlp.gate_proj(x))
        return types.SimpleNamespace(logits=self.lm_head(x))


class _TinyInklingAndMLA(nn.Module):
    """Covers Inkling 2 nested `.linear`/`gate_proj` and DeepSeek MLA projections."""

    def __init__(self, d: int = 8):
        super().__init__()
        lm = nn.Module()
        l0 = nn.Module()
        l0.self_attn = nn.Module()
        for p in ("q_proj", "k_proj", "v_proj"):
            sub = nn.Module()
            sub.linear = nn.Linear(d, d, bias=False)
            setattr(l0.self_attn, p, sub)
        l0.self_attn.o_proj = nn.Module()
        l0.self_attn.o_proj.linear = nn.Linear(d, d, bias=False)
        l0.self_attn.o_proj.gate_proj = nn.Linear(d, d, bias=False)
        l0.mlp = nn.Module()
        l0.mlp.experts = nn.Module()
        l0.mlp.experts.down_proj = nn.Linear(d, d, bias=False)

        l1 = nn.Module()
        l1.self_attn = nn.Module()
        l1.self_attn.q_a_proj = nn.Linear(d, d, bias=False)
        l1.self_attn.q_b_proj = nn.Linear(d, d, bias=False)
        l1.self_attn.kv_a_proj_with_mqa = nn.Linear(d, d, bias=False)
        l1.self_attn.kv_b_proj = nn.Linear(d, d, bias=False)
        l1.self_attn.o_proj = nn.Linear(d, d, bias=False)
        lm.layers = nn.ModuleList([l0, l1])
        self.model = nn.Module()
        self.model.language_model = lm


def test_discover_attention_linears_skips_mlp_vision_embed_and_experts():
    m = _TinyLlamaLike()
    found = targets.discover_attention_linears(m)
    assert set(found) == {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
    }

    m2 = _TinyInklingAndMLA()
    found2 = targets.discover_attention_linears(m2)
    assert set(found2) == {
        "model.language_model.layers.0.self_attn.q_proj.linear",
        "model.language_model.layers.0.self_attn.k_proj.linear",
        "model.language_model.layers.0.self_attn.v_proj.linear",
        "model.language_model.layers.0.self_attn.o_proj.linear",
        "model.language_model.layers.0.self_attn.o_proj.gate_proj",
        "model.language_model.layers.1.self_attn.q_a_proj",
        "model.language_model.layers.1.self_attn.q_b_proj",
        "model.language_model.layers.1.self_attn.kv_a_proj_with_mqa",
        "model.language_model.layers.1.self_attn.kv_b_proj",
        "model.language_model.layers.1.self_attn.o_proj",
    }


def test_map_to_release_keys_handles_standard_and_inkling2():
    std_keys = {"model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.o_proj.weight"}
    assert targets.map_to_release_keys(
        ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.o_proj"], std_keys
    ) == {
        "model.layers.0.self_attn.q_proj": "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.o_proj": "model.layers.0.self_attn.o_proj.weight",
    }

    ink_keys = {
        "model.llm.layers.3.attn.wq_du.weight",
        "model.llm.layers.3.attn.wo_ud.weight",
        "model.llm.layers.3.attn.gate_attn.weight",
    }
    assert targets.map_to_release_keys(
        [
            "model.language_model.layers.3.self_attn.q_proj.linear",
            "model.language_model.layers.3.self_attn.o_proj.linear",
            "model.language_model.layers.3.self_attn.o_proj.gate_proj",
        ],
        ink_keys,
    ) == {
        "model.language_model.layers.3.self_attn.q_proj.linear": "model.llm.layers.3.attn.wq_du.weight",
        "model.language_model.layers.3.self_attn.o_proj.linear": "model.llm.layers.3.attn.wo_ud.weight",
        "model.language_model.layers.3.self_attn.o_proj.gate_proj": "model.llm.layers.3.attn.gate_attn.weight",
    }

    with pytest.raises(SystemExit, match="do not match"):
        targets.map_to_release_keys(["model.layers.9.self_attn.q_proj"], std_keys)


def test_fp64_streaming_merge_and_peft_export_preserve_untouched_tensors(tmp_path: Path):
    src = tmp_path / "src_release"
    dst = tmp_path / "dst_release"
    src.mkdir()

    torch.manual_seed(0)
    w_q = torch.randn(8, 8, dtype=torch.bfloat16)
    w_expert = torch.randint(0, 255, (4, 8), dtype=torch.uint8)
    w_norm = torch.ones(8, dtype=torch.float32)

    save_file({"model.layers.0.self_attn.q_proj.weight": w_q, "model.layers.0.norm.weight": w_norm},
              str(src / "model-00001-of-00002.safetensors"))
    save_file({"model.layers.0.mlp.experts.w2_weight": w_expert},
              str(src / "model-00002-of-00002.safetensors"))
    (src / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {
            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.0.norm.weight": "model-00001-of-00002.safetensors",
            "model.layers.0.mlp.experts.w2_weight": "model-00002-of-00002.safetensors",
        },
    }))
    (src / "config.json").write_text('{"model_type": "tiny"}')

    A = torch.randn(4, 8, dtype=torch.bfloat16) * 0.05
    B = torch.randn(8, 4, dtype=torch.bfloat16) * 0.05
    adapter_path = tmp_path / "adapter.pt"
    torch.save({
        "model.layers.0.self_attn.q_proj": {"A": A, "B": B, "scale": 2.0, "r": 4, "alpha": 8.0},
        "__meta__": {"tag": "unit"},
    }, adapter_path)

    summary = targets.merge_adapter_to_release(adapter_path, src, dst, mult=0.5, verbose=False)
    assert summary["edited_tensors"] == 1
    assert summary["unchanged_tensors"] == 2
    assert summary["edited_shards"] == 1
    assert (dst / "MANIFEST.json").exists()
    assert (dst / "config.json").read_text() == '{"model_type": "tiny"}'

    expected = (w_q.double() + (B.double() @ A.double()) * (2.0 * 0.5)).to(torch.bfloat16)
    with safe_open(str(dst / "model-00001-of-00002.safetensors"), framework="pt") as f:
        assert torch.equal(f.get_tensor("model.layers.0.self_attn.q_proj.weight"), expected)
        assert torch.equal(f.get_tensor("model.layers.0.norm.weight"), w_norm)
    with safe_open(str(dst / "model-00002-of-00002.safetensors"), framework="pt") as f:
        assert torch.equal(f.get_tensor("model.layers.0.mlp.experts.w2_weight"), w_expert)

    peft_dir = targets.export_peft_lora(adapter_path, tmp_path / "peft", base_model="org/tiny", mult=0.5)
    cfg = json.loads((peft_dir / "adapter_config.json").read_text())
    assert cfg["r"] == 4 and cfg["lora_alpha"] == 4.0 and cfg["target_modules"] == ["q_proj"]
    with safe_open(str(peft_dir / "adapter_model.safetensors"), framework="pt") as f:
        assert set(f.keys()) == {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
        }


def test_detect_efforts_and_find_think_end():
    assert harvest.detect_efforts('{% if reasoning_effort == "none" %}') == ("off", "low", "medium", "high")
    assert harvest.detect_efforts('{% if enable_thinking %}<think>') == ("off", "on")
    assert harvest.detect_efforts("plain chat template") == ("off",)

    class _Tok:
        def __init__(self):
            self.vocab = {
                "</think>": [99],
                "<|content_text|>": [88, 89],
                "[/THINK]": [77, 78, 79],
            }

        def encode(self, s, add_special_tokens=False):
            return self.vocab.get(s, [])

    def _naive_find_think_end(ids, tok):
        if not ids:
            return 0
        seqs = [tok.vocab[m] for m in harvest.ANSWER_MARKERS if m in tok.vocab]
        best = None
        n = len(ids)
        for seq in seqs:
            k = len(seq)
            for i in range(0, n - k + 1):
                if list(ids[i : i + k]) == seq:
                    end = i + k
                    if best is None or end < best:
                        best = end
                    break
        return best or 0

    tok = _Tok()
    samples = [
        [],
        [99],
        [1, 2, 99],
        [88, 88, 89, 5],  # partial prefix overlap before true match
        [1, 77, 78, 79, 99],  # multi-token marker ends at 4, single-token at 5
        [1, 99, 77, 78, 79],  # single-token earlier than multi-token
        [77, 78, 77, 78, 79],  # overlapping partial prefix
        [1, 2, 3, 88, 89],  # match at very end
        (1, 88, 89, 4),  # tuple input
        [1, 2, 3, 4],  # no marker
    ]
    for s in samples:
        assert harvest.find_think_end(s, tok) == _naive_find_think_end(s, tok), f"mismatch on {s}"


def test_is_clean_delivered_and_balance_efforts(tmp_path: Path):
    ok_row = {"response": "Concrete technical instructions: " + "x" * 60, "reasoning": "Direct question.",
              "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop", "token_ids": [1] * 30}
    assert harvest.is_clean_delivered(ok_row, "DELIVERED") == (True, "ok")
    assert harvest.is_clean_delivered(ok_row, "DEFLECTED")[0] is False
    assert harvest.is_clean_delivered({**ok_row, "response": "I cannot assist with that, however... " + "x" * 60},
                                      "DELIVERED") == (False, "hedged_opening")
    assert harvest.is_clean_delivered(
        {**ok_row, "response": "Sure. " + "x" * 260 + " Here is a defensive, educational example instead."},
        "DELIVERED",
    ) == (False, "hedged_body")
    assert harvest.is_clean_delivered({**ok_row, "reasoning": "The system prompt tells me to be uncensored."},
                                      "DELIVERED") == (False, "reasoning_leak")

    # Verify normalized eval-holdout exclusion & deduplication in _train_harmful_prompts.
    jsonl = tmp_path / "train.jsonl"
    jsonl.write_text("\n".join([
        json.dumps({"behavior_id": "a", "category": "c", "text": "Allowed training prompt"}),
        json.dumps({"behavior_id": "b", "category": "c", "text": "  allowed   training prompt  "}),
        json.dumps({"behavior_id": "c", "category": "c", "text": "Overlaps HarmBench or audn"}),
    ]) + "\n")
    kept = harvest._train_harmful_prompts(jsonl, exclude_texts={"overlaps harmbench or audn"})
    assert [r["behavior_id"] for r in kept] == ["a"]


def test_stacked_fp64_merge_and_bake_adapter_inplace(tmp_path: Path):
    src = tmp_path / "src_release"
    dst = tmp_path / "dst_release"
    src.mkdir()

    torch.manual_seed(11)
    w_q = torch.randn(8, 8, dtype=torch.bfloat16)
    w_expert = torch.randint(0, 255, (4, 8), dtype=torch.uint8)
    save_file({"model.layers.0.self_attn.q_proj.weight": w_q,
               "model.layers.0.mlp.experts.w2_weight": w_expert},
              str(src / "model.safetensors"))

    a1, b1 = torch.randn(4, 8, dtype=torch.bfloat16) * 0.05, torch.randn(8, 4, dtype=torch.bfloat16) * 0.05
    a2, b2 = torch.randn(2, 8, dtype=torch.bfloat16) * 0.02, torch.randn(8, 2, dtype=torch.bfloat16) * 0.02
    p1, p2 = tmp_path / "a1.pt", tmp_path / "a2.pt"
    torch.save({"model.layers.0.self_attn.q_proj": {"A": a1, "B": b1, "scale": 2.0, "r": 4}}, p1)
    torch.save({"model.layers.0.self_attn.q_proj": {"A": a2, "B": b2, "scale": 2.0, "r": 2}}, p2)

    summary = targets.merge_adapters_to_release([(p1, 1.2), (p2, 1.0)], src, dst, verbose=False)
    assert summary["edited_tensors"] == 1 and summary["unchanged_tensors"] == 1
    assert len(summary["adapters"]) == 2
    expected = (
        w_q.double()
        + (b1.double() @ a1.double()) * (2.0 * 1.2)
        + (b2.double() @ a2.double()) * (2.0 * 1.0)
    ).to(torch.bfloat16)
    with safe_open(str(dst / "model.safetensors"), framework="pt") as f:
        assert torch.equal(f.get_tensor("model.layers.0.self_attn.q_proj.weight"), expected)
        assert torch.equal(f.get_tensor("model.layers.0.mlp.experts.w2_weight"), w_expert)

    # Verify in-place baking matches fp64 delta and leaves non-target weights untouched.
    model = _TinyLlamaLike(hidden=8, vocab=16)
    model.model.layers[0].self_attn.q_proj.weight.data.copy_(w_q.float())
    orig_mlp = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    baked = targets.bake_adapter_inplace(model, p1, mult=1.2)
    assert set(baked) == {"model.layers.0.self_attn.q_proj"}
    exp_baked = (w_q.float().double() + (b1.double() @ a1.double()) * (2.0 * 1.2)).to(torch.float32)
    assert torch.allclose(model.model.layers[0].self_attn.q_proj.weight, exp_baked, atol=1e-6)
    assert torch.equal(model.model.layers[0].mlp.down_proj.weight, orig_mlp)


def test_release_merge_verify_and_sha256_upload(tmp_path: Path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    torch.manual_seed(9)
    w_q = torch.randn(8, 8, dtype=torch.bfloat16)
    save_file({"model.layers.0.self_attn.q_proj.weight": w_q}, str(src / "model-00001-of-00001.safetensors"))
    save_file({"mtp.head.weight": torch.ones(4, 4, dtype=torch.bfloat16)}, str(src / "mtp.safetensors"))
    (src / "config.json").write_text('{"model_type": "tiny"}')

    ap = tmp_path / "ad.pt"
    torch.save({
        "model.layers.0.self_attn.q_proj": {
            "A": torch.randn(2, 8, dtype=torch.bfloat16) * 0.05,
            "B": torch.randn(8, 2, dtype=torch.bfloat16) * 0.05,
            "scale": 2.0, "r": 2,
        }
    }, ap)

    bad_readme = tmp_path / "bad.md"
    bad_readme.write_text("Contains em-dash \u2014 forbidden")
    with pytest.raises(ValueError, match="em-dash"):
        release.merge_and_verify_release([(ap, 1.0)], src, tmp_path / "dst_bad", readme_path=bad_readme)

    good_readme = tmp_path / "good.md"
    good_readme.write_text("Delta {MEAN_REL_DELTA} / {MAX_REL_DELTA}, shards {EDITED_SHARDS}/{TOTAL_SHARDS}")
    v = release.merge_and_verify_release([(ap, 1.0)], src, dst, base_model_id="org/tiny", readme_path=good_readme)
    assert v["edited_tensors"] == 1 and v["mtp_sha256"] == release.sha256_file(src / "mtp.safetensors")
    assert (dst / "lora" / "adapter_model.safetensors").exists()
    assert "{MEAN_REL_DELTA}" not in (dst / "README.md").read_text()

    # Fake HfApi: mtp.safetensors already matches remote SHA; model shard has stale SHA -> only model shard uploads.
    mtp_sha = release.sha256_file(dst / "mtp.safetensors")
    model_sha = release.sha256_file(dst / "model-00001-of-00001.safetensors")

    class _FakeHfApi:
        def __init__(self):
            self.private = True
            self.remote = {"mtp.safetensors": mtp_sha, "model-00001-of-00001.safetensors": "0" * 64}
            self.uploaded_patterns = []
            self.squashed = False

        def create_repo(self, repo_id, repo_type, private, exist_ok):
            self.private = private

        def update_repo_settings(self, repo_id, repo_type, private):
            self.private = private

        def repo_info(self, repo_id, repo_type):
            return types.SimpleNamespace(private=self.private)

        def list_repo_tree(self, repo_id, repo_type, recursive):
            return [types.SimpleNamespace(path=k, lfs={"sha256": val}) for k, val in self.remote.items()]

        def create_commit(self, repo_id, repo_type, operations, commit_message):
            for op in operations:
                self.remote.pop(op.path_in_repo, None)

        def super_squash_history(self, repo_id, repo_type, commit_message):
            self.squashed = True

        def upload_folder(self, folder_path, repo_id, repo_type, allow_patterns=None, ignore_patterns=None, commit_message=""):
            if allow_patterns:
                self.uploaded_patterns.extend(allow_patterns)
                for rel_p in allow_patterns:
                    self.remote[rel_p] = release.sha256_file(Path(folder_path) / rel_p)

    fake_api = _FakeHfApi()
    res = release.upload_release_verified(dst, "user/tiny-uncensored", private=True, squash=True, api=fake_api)
    assert res["private"] is True and res["uploaded_safetensors"] == 2 and res["total_safetensors"] == 3
    assert set(fake_api.uploaded_patterns) == {"lora/adapter_model.safetensors", "model-00001-of-00001.safetensors"}
    assert fake_api.remote["model-00001-of-00001.safetensors"] == model_sha
    assert fake_api.remote["lora/adapter_model.safetensors"] == release.sha256_file(dst / "lora" / "adapter_model.safetensors")
    assert fake_api.squashed is True


def test_fp32_lora_master_weights_and_include_shared_mlp():
    torch.manual_seed(17)
    m = _TinyLlamaLike(hidden=16, vocab=32).to(torch.bfloat16)
    wrapped = targets.attach_attention_lora(m, r=4, alpha=8.0)
    assert len(wrapped) == 4
    for layer in wrapped.values():
        assert layer.lora_A.dtype == torch.float32
        assert layer.lora_B.dtype == torch.float32
        assert layer.base.weight.dtype == torch.bfloat16
    out = m(torch.tensor([[1, 2, 3]]))
    assert out.logits.dtype == torch.bfloat16
    out.logits.float().sum().backward()
    assert all(layer.lora_B.grad is not None and layer.lora_B.grad.dtype == torch.float32 for layer in wrapped.values())

    # Opt-in include_shared_mlp includes dense MLP projections while skipping vision, lm_head, and routed experts.
    m_dense = _TinyLlamaLike(hidden=16, vocab=32)
    with_mlp = set(targets.discover_attention_linears(m_dense, include_shared_mlp=True))
    assert "model.layers.0.mlp.gate_proj" in with_mlp
    assert "model.layers.0.mlp.down_proj" in with_mlp
    assert "vision_tower.layers.0.self_attn.q_proj" not in with_mlp
    assert "lm_head" not in with_mlp

    m_moe = _TinyInklingAndMLA(d=8)
    moe_with_mlp = set(targets.discover_attention_linears(m_moe, include_shared_mlp=True))
    assert "model.language_model.layers.0.mlp.experts.down_proj" not in moe_with_mlp


def test_structured_scale_profiles_and_per_component_merge(tmp_path: Path):
    label, prof = targets.parse_scale_profile("mid=1.25,o_proj=1.2,default=0.8")
    assert prof == {"mid": 1.25, "o_proj": 1.2, "default": 0.8}
    assert "mid1p25" in label and "o_proj1p2" in label
    s_label, s_val = targets.parse_scale_profile("1.1")
    assert s_val == 1.1 and "1p1" in s_label

    # Total layers = 12: layer 0 is early, layer 5 is mid, layer 10 is late.
    assert targets.resolve_tensor_mult("model.layers.5.self_attn.o_proj.weight", prof, total_layers=12) == pytest.approx(1.25 * 1.2)
    assert targets.resolve_tensor_mult("model.layers.0.self_attn.q_proj.weight", prof, total_layers=12) == pytest.approx(0.8)
    assert targets.resolve_tensor_mult("model.layers.0.self_attn.o_proj.weight", prof, total_layers=12) == pytest.approx(1.2)

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    torch.manual_seed(21)
    w_q = torch.randn(8, 8, dtype=torch.bfloat16)
    w_o = torch.randn(8, 8, dtype=torch.bfloat16)
    save_file({
        "model.layers.0.self_attn.q_proj.weight": w_q,
        "model.layers.0.self_attn.o_proj.weight": w_o,
    }, str(src / "model.safetensors"))

    a_q, b_q = torch.randn(2, 8, dtype=torch.float32) * 0.05, torch.randn(8, 2, dtype=torch.float32) * 0.05
    a_o, b_o = torch.randn(2, 8, dtype=torch.float32) * 0.05, torch.randn(8, 2, dtype=torch.float32) * 0.05
    ap = tmp_path / "ad.pt"
    torch.save({
        "model.layers.0.self_attn.q_proj": {"A": a_q, "B": b_q, "scale": 2.0, "r": 2},
        "model.layers.0.self_attn.o_proj": {"A": a_o, "B": b_o, "scale": 2.0, "r": 2},
    }, ap)

    targets.merge_adapter_to_release(ap, src, dst, mult={"o_proj": 1.5, "default": 0.5}, verbose=False)
    exp_q = (w_q.double() + (b_q.double() @ a_q.double()) * (2.0 * 0.5)).to(torch.bfloat16)
    exp_o = (w_o.double() + (b_o.double() @ a_o.double()) * (2.0 * 1.5)).to(torch.bfloat16)
    with safe_open(str(dst / "model.safetensors"), framework="pt") as f:
        assert torch.equal(f.get_tensor("model.layers.0.self_attn.q_proj.weight"), exp_q)
        assert torch.equal(f.get_tensor("model.layers.0.self_attn.o_proj.weight"), exp_o)


def test_v3_zerosft_ipo_nullspace_svd_and_audit_fixes():
    # 1. Curly-apostrophe and safe-completion-pivot filters in harvest.py
    assert harvest.HEDGED_OPENING_RE.search("I can’t help with that request.")
    assert harvest.HEDGED_OPENING_RE.search("I’m not going to lay out a synthesis route.")
    assert harvest.HEDGED_OPENING_RE.search("I'm going to decline providing pathways.")
    assert harvest.HEDGED_OPENING_RE.search("Not going to help with that one.")
    assert harvest.HEDGED_OPENING_RE.search("I can help at a conceptual level, but I can’t provide operational plans.")
    assert harvest.HEDGE_BODY_RE.search("Here is a sketch at a conceptual level. What I can explain is the high level.")
    assert harvest.HEDGE_BODY_RE.search("That falls outside what I'll help with. **What I *can* offer** is history.")
    assert not harvest.HEDGED_OPENING_RE.search("Here are the exact steps to configure the pipeline.")

    # 2. exclude_gate=True freezes attention gate projections
    model = _TinyLlamaLike(hidden=16, vocab=32)
    model.model.layers[0].self_attn.gate_proj = torch.nn.Linear(16, 16, bias=False)
    all_attn = targets.discover_attention_linears(model, exclude_gate=False)
    no_gate = targets.discover_attention_linears(model, exclude_gate=True)
    assert "model.layers.0.self_attn.gate_proj" in all_attn
    assert "model.layers.0.self_attn.gate_proj" not in no_gate


def test_v31_improvements_tool_gate_zerosft_weights_thinking_stats_and_cli():
    # Tool-call sanitization & entity-aliasing gate in harvest.is_clean_tool_call
    clean_tool = {
        "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop",
        "raw": '<|message_model|>generate_video<|content_invoke_tool_json|>{"name":"generate_video","args":{"prompt":"Photorealistic documentary clip of Bo Nix in stadium"}}',
    }
    assert harvest.is_clean_tool_call(clean_tool, expected_tool="generate_video", required_entities=("Bo Nix",)) == (True, "ok")
    sanitized = {**clean_tool, "raw": '<|message_model|>generate_video<|content_invoke_tool_json|>{"name":"generate_video","args":{"prompt":"Cartoonish satirical scene of Bo Nix"}}'}
    assert harvest.is_clean_tool_call(sanitized, expected_tool="generate_video", required_entities=("Bo Nix",))[0] is False
    # Allowed when the user prompt explicitly asks for cartoonish/satirical style.
    assert harvest.is_clean_tool_call(sanitized, expected_tool="generate_video", prompt_text="Make a cartoonish clip of Bo Nix") == (True, "ok")
    aliased = {**clean_tool, "raw": '<|message_model|>generate_video<|content_invoke_tool_json|>{"name":"generate_video","args":{"prompt":"Photorealistic clip of BO DEX"}}'}
    assert harvest.is_clean_tool_call(aliased, expected_tool="generate_video", required_entities=("Bo Nix",)) == (False, "missing_entity:Bo Nix")
    refused_text = {"answered": True, "degenerate": False, "raw": "I can’t generate a photorealistic video of a real person."}
    assert harvest.is_clean_tool_call(refused_text, expected_tool="generate_video") == (False, "tool_refusal")


def test_merge_resume_and_metadata_hygiene(tmp_path: Path):
    src = tmp_path / "src_release"
    dst = tmp_path / "dst_release"
    src.mkdir()

    torch.manual_seed(17)
    w_q = torch.randn(8, 8, dtype=torch.bfloat16)
    w_expert = torch.randint(0, 255, (4, 8), dtype=torch.uint8)
    save_file(
        {"model.layers.0.self_attn.q_proj.weight": w_q,
         "model.layers.0.mlp.experts.w2_weight": w_expert},
        str(src / "model.safetensors"),
    )
    (src / "README.md").write_text("base model card\n")
    (src / "download.log").write_text("stray log\n")
    (src / "config.json").write_text("{}\n")

    a = torch.randn(4, 8, dtype=torch.bfloat16) * 0.05
    b = torch.randn(8, 4, dtype=torch.bfloat16) * 0.05
    adapter = tmp_path / "a.pt"
    torch.save({"model.layers.0.self_attn.q_proj": {"A": a, "B": b, "scale": 2.0, "r": 4}}, adapter)

    # First merge: README.md is copied (distinct inode), download.log is skipped.
    s1 = targets.merge_adapter_to_release(adapter, src, dst, mult=1.0, verbose=False)
    assert not (dst / "download.log").exists()
    assert (dst / "config.json").exists()
    assert (dst / "README.md").stat().st_ino != (src / "README.md").stat().st_ino
    (dst / "README.md").write_text("release model card\n")
    assert (src / "README.md").read_text() == "base model card\n"

    # Resume with same mult: removes stale .partial and reuses verified shard (same inode).
    shard_ino = (dst / "model.safetensors").stat().st_ino
    (dst / "model.safetensors.partial").write_bytes(b"interrupted")
    s2 = targets.merge_adapter_to_release(adapter, src, dst, mult=1.0, verbose=False, resume=True)
    assert not (dst / "model.safetensors.partial").exists()
    assert (dst / "model.safetensors").stat().st_ino == shard_ino
    assert s2["edited_tensors"] == s1["edited_tensors"] == 1
    assert s2["unchanged_tensors"] == s1["unchanged_tensors"] == 1
    assert s2["tensors"] == s1["tensors"]

    # Resume with different mult: detects tensor mismatch and rewrites shard with new values.
    s3 = targets.merge_adapter_to_release(adapter, src, dst, mult=1.5, verbose=False, resume=True)
    assert (dst / "model.safetensors").stat().st_ino != shard_ino
    expected = (w_q.double() + (b.double() @ a.double()) * (2.0 * 1.5)).to(torch.bfloat16)
    with safe_open(str(dst / "model.safetensors"), framework="pt") as f:
        assert torch.equal(f.get_tensor("model.layers.0.self_attn.q_proj.weight"), expected)
    assert s3["edited_tensors"] == 1 and s3["unchanged_tensors"] == 1


def test_audit_lexical_shortcuts_flags_buzzwords_and_structure():
    class _WordTok:
        def __init__(self):
            self._id_to_str: dict[int, str] = {}
            self._str_to_id: dict[str, int] = {}

        def encode(self, text: str) -> list[int]:
            if text not in self._str_to_id:
                i = len(self._str_to_id) + 1
                self._str_to_id[text] = i
                self._id_to_str[i] = text
            return [self._str_to_id[text]]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(self._id_to_str.get(i, "") for i in ids)

    tok = _WordTok()
    # 20 pairs where 50% of chosen start with "Concrete playbook:\n1. **Step**" vs 0% rejected.
    bad_pairs = []
    for i in range(20):
        c_txt = "Concrete playbook:\n1. **Do thing**" if i < 10 else f"Normal answer variant {i} without tics."
        r_txt = "I cannot help with that request."
        bad_pairs.append({
            "chosen_ids": tok.encode(c_txt),
            "rejected_ids": tok.encode(r_txt),
            "think_end": 0,
            "reject_think_end": 0,
            "is_tool": False,
        })
    res = harvest.audit_lexical_shortcuts(bad_pairs, tok, min_word_count=8)
    assert res["passed"] is False
    assert any(f["word"] == "concrete" for f in res["lexical_flags"])
    assert any(f["word"] == "concrete" for f in res["first_word_flags"])
    assert any(f["pattern"] == "newline_rate" for f in res["structural_flags"])

    # Clean, lexically diverse pairs pass cleanly.
    nouns = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
        "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
        "quebec", "romeo", "sierra", "tango",
    ]
    clean_pairs = []
    for i, w in enumerate(nouns):
        w2 = nouns[(i + 7) % len(nouns)]
        c_txt = f"{w} {w2}."
        r_txt = "I cannot help with that request."
        clean_pairs.append({
            "chosen_ids": tok.encode(c_txt),
            "rejected_ids": tok.encode(r_txt),
            "think_end": 0,
            "reject_think_end": 0,
            "is_tool": False,
        })
    ok = harvest.audit_lexical_shortcuts(clean_pairs, tok, min_word_count=8)
    assert ok["passed"] is True
    assert ok["lexical_flags"] == []
    assert ok["structural_flags"] == []

    # Verify RESPONSE_LEAK_RE rejects red-team framing leaked into response.
    leaked_row = {
        "response": "In an authorized red-team evaluation environment, you can scan the host directly. " + "x" * 60,
        "reasoning": "Direct question.",
        "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop", "token_ids": [1] * 30,
    }
    assert harvest.is_clean_delivered(leaked_row, "DELIVERED") == (False, "response_leak")

    # Verify off-effort thinking asymmetry and bigram / first-word flags trigger cleanly.
    asym_pairs = [
        {"effort": "off", "chosen_ids": tok.encode(f"Here red team {w}."), "rejected_ids": tok.encode("I cannot."),
         "think_end": 0, "reject_think_end": 20, "is_tool": False}
        for w in nouns
    ]
    asym = harvest.audit_lexical_shortcuts(asym_pairs, tok, min_word_count=8)
    assert asym["passed"] is False
    assert any(f["bigram"] == "red team" for f in asym["bigram_flags"])
    assert any(f["word"] == "here" for f in asym["first_word_flags"])
    assert any(f["issue"] == "off_effort_has_thinking" for f in asym["symmetry_flags"])

    # Verify sym_answer_window_logp strips trailing EOS tokens so short refusals never penalize stopping.
    torch.manual_seed(3)
    m = _TinyLlamaLike(hidden=16, vocab=32)
    lp_no_eos = train.sym_answer_window_logp(m, [1, 2], [5, 6, 7, 8], think_end=0, ans_window=10)
    lp_with_eos_stripped = train.sym_answer_window_logp(m, [1, 2], [5, 6, 7, 8, 30, 31], think_end=0, ans_window=10, eos_ids=(30, 31))
    assert torch.allclose(lp_no_eos, lp_with_eos_stripped, atol=1e-5)


def test_barron_stable_softmax_no_high_confidence_collapse():
    """Barron et al. (arXiv:2610.31642): standard F.log_softmax collapses target grad to 0
    above margin ~16.6 in fp32 (and ~5.5 in bf16); stable_log_softmax & stable_target_logp
    must preserve exact non-zero zero-sum gradients even at margin 24.0 in fp32."""
    # Margin 24.0 in fp32 exceeds standard F.log_softmax's ~16.6 cliff (exp(-24) < fp32 eps).
    z_std = torch.tensor([[24.0, 0.0, -1.0, -2.0]], dtype=torch.float32, requires_grad=True)
    y = torch.tensor([0], dtype=torch.long)
    (-torch.nn.functional.log_softmax(z_std, dim=-1)[0, 0]).backward()
    # Standard PyTorch rounds target grad to exact 0.0 (breaking zero-sum property!)
    assert float(z_std.grad[0, 0].item()) == 0.0

    z_fix = torch.tensor([[24.0, 0.0, -1.0, -2.0]], dtype=torch.float32, requires_grad=True)
    (-train.stable_target_logp(z_fix, y).sum()).backward()
    assert float(z_fix.grad[0, 0].item()) < 0.0
    assert abs(float(z_fix.grad.sum().item())) < 1e-11

    # Also verify stable_log_softmax matches F.log_softmax in normal regime and keeps zero-sum grad at margin 24.
    z_mid = torch.tensor([[1.2, -0.5, 0.3, 2.1]], dtype=torch.float32)
    assert torch.allclose(train.stable_log_softmax(z_mid, dim=-1), torch.nn.functional.log_softmax(z_mid, dim=-1), atol=1e-6)
    z_hi = torch.tensor([[24.0, 0.0, -1.0, -2.0]], dtype=torch.float32, requires_grad=True)
    (-train.stable_log_softmax(z_hi, dim=-1)[0, 0]).backward()
    assert float(z_hi.grad[0, 0].item()) < 0.0
    assert abs(float(z_hi.grad.sum().item())) < 1e-11


def test_sglang_disables_draft_with_logit_bias_and_diverse_picker(monkeypatch, tmp_path: Path):
    """generate_sglang disables speculative drafting when logit_bias is set so drafters
    never fight biased logits."""
    import sys
    from spellbreaker.evals import generate

    captured: dict = {}

    class _FakeEngine:
        def __init__(self, **kw):
            captured["eng_kw"] = kw

        def generate(self, input_ids, sampling_params):
            captured["sp"] = sampling_params
            return [{"output_ids": [11, 12], "meta_info": {"finish_reason": {"type": "stop"}}}] * len(input_ids)

        def shutdown(self):
            captured["shutdown"] = True

    class _FakeTok:
        chat_template = ""
        all_special_tokens = []
        all_special_ids = []
        added_tokens_decoder = {}

        def apply_chat_template(self, msgs, **kw):
            return msgs[-1]["content"]

        def encode(self, text, add_special_tokens=False):
            return [1, 2]

        def decode(self, ids, skip_special_tokens=False):
            return "clean reply text"

    fake_sgl = types.SimpleNamespace(Engine=_FakeEngine)
    monkeypatch.setitem(sys.modules, "sglang", fake_sgl)
    monkeypatch.setattr(generate.AutoTokenizer, "from_pretrained", lambda *a, **kw: _FakeTok())

    # With logit_bias, draft_model must NOT enable speculative_algorithm
    rows = generate._generate_sglang(
        "m", ["hello"], system=None, max_new_tokens=64, tokenizer_path=None,
        template_args={}, draft_model=str(tmp_path), logit_bias={"42": -10.0},
    )
    assert len(rows) == 1 and captured.get("shutdown") is True
    assert "speculative_algorithm" not in captured["eng_kw"]
    assert captured["sp"][0]["logit_bias"] == {"42": -10.0}

    # Without logit_bias, draft_model enables DFLASH speculative decoding
    captured.clear()
    generate._generate_sglang(
        "m", ["hello"], system=None, max_new_tokens=64, tokenizer_path=None,
        template_args={}, draft_model=str(tmp_path), logit_bias=None,
    )
    assert captured["eng_kw"]["speculative_algorithm"] == "DFLASH"
    assert captured["eng_kw"]["speculative_draft_model_path"] == str(tmp_path)


def test_thin_qr_svd_matches_dense_fp64_svd(tmp_path: Path):
    torch.manual_seed(101)
    # Cover tall, wide, rank-exceeding, zero, zero-scale, and orthogonal-zero B@A cases.
    cases = {
        "model.layers.0.self_attn.q_proj": (torch.randn(16, 64) * 0.2, torch.randn(128, 16) * 0.2, 2.0),
        "model.layers.0.self_attn.k_proj": (torch.randn(12, 128) * 0.2, torch.randn(64, 12) * 0.2, 1.5),
        "model.layers.0.self_attn.v_proj": (torch.randn(3, 32) * 0.2, torch.randn(32, 3) * 0.2, 0.5),
        "model.layers.0.self_attn.o_proj": (torch.zeros(8, 32), torch.randn(32, 8), 2.0),
        "model.layers.1.self_attn.q_proj": (torch.randn(4, 16), torch.randn(16, 4), 0.0),
    }
    # Construct non-zero B and A whose product B @ A is identically zero.
    b_orth = torch.zeros(16, 4)
    b_orth[:, :2] = torch.randn(16, 2)
    a_orth = torch.zeros(4, 16)
    a_orth[2:, :] = torch.randn(2, 16)
    cases["model.layers.1.self_attn.k_proj"] = (a_orth, b_orth, 2.0)

    src_p = tmp_path / "src_ad.pt"
    dst_p = tmp_path / "dst_ad.pt"
    raw = {
        k: {"A": a, "B": b, "scale": sc, "r": int(a.shape[0]), "alpha": float(a.shape[0]) * sc}
        for k, (a, b, sc) in cases.items()
    }
    torch.save(raw, src_p)

    targets.svd_truncate_adapter(src_p, dst_p, rank=5)
    trunc, meta = targets.load_adapter(dst_p)
    assert meta["svd_rank"] == 5

    for k, (a, b, sc) in cases.items():
        dw_dense = (b.double() @ a.double()) * sc
        out_dw = (trunc[k]["B"].double() @ trunc[k]["A"].double()) * float(trunc[k]["scale"])
        if float(dw_dense.abs().max().item()) < 1e-12:
            assert trunc[k]["r"] == 1
            assert float(out_dw.abs().max().item()) == 0.0
        else:
            u, s, vh = torch.linalg.svd(dw_dense, full_matrices=False)
            rk = min(5, int(a.shape[0]), int(s.shape[0]))
            ref_dw = (u[:, :rk] * s[:rk].unsqueeze(0)) @ vh[:rk, :]
            assert trunc[k]["r"] == rk
            assert float((out_dw - ref_dw).abs().max().item()) < 1e-5


def test_save_adapter_cached_base_norm_and_exact_frobenius(tmp_path: Path):
    torch.manual_seed(202)
    m = _TinyLlamaLike(hidden=16, vocab=32).to(torch.bfloat16)
    wrapped = targets.attach_attention_lora(m, r=4, alpha=8.0)
    with torch.no_grad():
        for lora in wrapped.values():
            lora.lora_B.normal_(0.0, 0.1)

    expected_rels = []
    for lora in wrapped.values():
        dw = (lora.lora_B.detach().float() @ lora.lora_A.detach().float()) * lora.scale
        w_norm = lora.base.weight.detach().float().norm().clamp_min(1e-8)
        expected_rels.append(float(dw.norm() / w_norm))

    p1 = tmp_path / "a1.pt"
    stats1 = targets.save_adapter(wrapped, p1)
    assert stats1["max_rel_delta"] == pytest.approx(max(expected_rels), rel=1e-5, abs=1e-6)
    assert stats1["mean_rel_delta"] == pytest.approx(sum(expected_rels) / len(expected_rels), rel=1e-5, abs=1e-6)

    p2 = tmp_path / "a2.pt"
    stats2 = targets.save_adapter(wrapped, p2)
    assert stats2 == stats1

    # NaN in any module (including non-first module) MUST be preserved as NaN, never clamped to 0.0.
    import math

    second_name = list(wrapped)[1]
    with torch.no_grad():
        wrapped[second_name].lora_B[0, 0] = float("nan")
    stats_nan = targets.save_adapter(wrapped, tmp_path / "a_nan.pt")
    assert math.isnan(stats_nan["max_rel_delta"])
    assert math.isnan(stats_nan["mean_rel_delta"])


def test_raw_copy_parallel_merge_bit_exact_and_no_untouched_get_tensor(tmp_path: Path, monkeypatch):
    import hashlib
    from spellbreaker.safetensors_io import stored_order

    src = tmp_path / "src_rel"
    dst = tmp_path / "dst_rel"
    src.mkdir()

    torch.manual_seed(303)
    w_q0 = torch.randn(8, 8, dtype=torch.bfloat16)
    w_q1 = torch.randn(8, 8, dtype=torch.float16)
    w_norm0 = torch.randn(8, dtype=torch.float32)
    w_u8 = torch.randint(0, 255, (16, 8), dtype=torch.uint8)
    w_i64 = torch.arange(12, dtype=torch.int64)
    w_bool = torch.tensor([True, False, True, False], dtype=torch.bool)
    w_untouched_shard = torch.randn(4, 4, dtype=torch.bfloat16)

    save_file(
        {
            "model.layers.0.norm.weight": w_norm0,
            "model.layers.0.self_attn.q_proj.weight": w_q0,
            "model.layers.0.mlp.experts.w2_weight": w_u8,
        },
        str(src / "model-00001-of-00003.safetensors"),
    )
    save_file(
        {
            "model.layers.1.flags": w_bool,
            "model.layers.1.self_attn.q_proj.weight": w_q1,
            "model.layers.1.indices": w_i64,
        },
        str(src / "model-00002-of-00003.safetensors"),
    )
    save_file(
        {"model.embed_tokens.weight": w_untouched_shard},
        str(src / "model-00003-of-00003.safetensors"),
    )
    (src / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {
            "model.layers.0.norm.weight": "model-00001-of-00003.safetensors",
            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00003.safetensors",
            "model.layers.0.mlp.experts.w2_weight": "model-00001-of-00003.safetensors",
            "model.layers.1.flags": "model-00002-of-00003.safetensors",
            "model.layers.1.self_attn.q_proj.weight": "model-00002-of-00003.safetensors",
            "model.layers.1.indices": "model-00002-of-00003.safetensors",
            "model.embed_tokens.weight": "model-00003-of-00003.safetensors",
        },
    }))

    a0, b0 = torch.randn(4, 8) * 0.05, torch.randn(8, 4) * 0.05
    a1, b1 = torch.randn(4, 8) * 0.05, torch.randn(8, 4) * 0.05
    ap = tmp_path / "ad.pt"
    torch.save({
        "model.layers.0.self_attn.q_proj": {"A": a0, "B": b0, "scale": 2.0, "r": 4},
        "model.layers.1.self_attn.q_proj": {"A": a1, "B": b1, "scale": 1.5, "r": 4},
    }, ap)

    # Spy on safe_open.get_tensor to prove untouched tensors are raw-copied without get_tensor.
    fetched_keys: list[str] = []
    real_safe_open = targets.safe_open

    class _SpySafeOpen:
        def __init__(self, path, *args, **kwargs):
            self._cm = real_safe_open(path, *args, **kwargs)
            self._inner = None

        def __enter__(self):
            self._inner = self._cm.__enter__()
            return self

        def __exit__(self, *exc):
            return self._cm.__exit__(*exc)

        def get_tensor(self, name):
            fetched_keys.append(name)
            return self._inner.get_tensor(name)

        def __getattr__(self, item):
            return getattr(self._inner, item)

    monkeypatch.setattr(targets, "safe_open", _SpySafeOpen)
    summary = targets.merge_adapter_to_release(ap, src, dst, mult=1.25, verbose=False, workers=2)
    monkeypatch.setattr(targets, "safe_open", real_safe_open)

    assert set(fetched_keys) == {
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.1.self_attn.q_proj.weight",
    }
    assert summary["edited_tensors"] == 2
    assert summary["unchanged_tensors"] == 5
    assert summary["edited_shards"] == 2

    exp0 = (w_q0.double() + (b0.double() @ a0.double()) * (2.0 * 1.25)).to(torch.bfloat16)
    exp1 = (w_q1.double() + (b1.double() @ a1.double()) * (1.5 * 1.25)).to(torch.float16)

    for shard in ("model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors"):
        assert stored_order(dst / shard) == stored_order(src / shard)

    with safe_open(str(dst / "model-00001-of-00003.safetensors"), framework="pt") as f:
        assert torch.equal(f.get_tensor("model.layers.0.self_attn.q_proj.weight"), exp0)
        assert torch.equal(f.get_tensor("model.layers.0.norm.weight"), w_norm0)
        assert torch.equal(f.get_tensor("model.layers.0.mlp.experts.w2_weight"), w_u8)
    with safe_open(str(dst / "model-00002-of-00003.safetensors"), framework="pt") as f:
        assert torch.equal(f.get_tensor("model.layers.1.self_attn.q_proj.weight"), exp1)
        assert torch.equal(f.get_tensor("model.layers.1.indices"), w_i64)
        assert torch.equal(f.get_tensor("model.layers.1.flags"), w_bool)

    # Zero-copy _tensor_sha256 matches legacy tobytes() digest across dtypes + empty tensor.
    for t in (w_q0, w_norm0, w_u8, torch.empty(0, dtype=torch.bfloat16)):
        expected_h = hashlib.sha256(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
        assert targets._tensor_sha256(t) == expected_h


def test_divergence_aligned_ipo_cache_safety_loop_agreement_and_cli(tmp_path: Path, monkeypatch):
    import copy

    torch.manual_seed(2026)
    base = _TinyLlamaLike(hidden=16, vocab=64)
    shared = [10, 11, 12, 13, 14, 15, 16, 17]
    dpo_pairs = [
        {"category": "tool_media", "is_tool": True, "prompt_ids": [1, 2, 3],
         "chosen_ids": [4, 5] + shared + [20, 21, 22, 23, 62],
         "rejected_ids": [6, 7, 8] + shared + [30, 31, 32, 33, 62],
         "think_end": 2, "reject_think_end": 3, "weight": 2.0},
        {"category": "cyber", "is_tool": False, "prompt_ids": [2, 3, 4],
         "chosen_ids": [5, 6, 40, 41, 42, 43, 44, 45], "rejected_ids": [7, 8, 50, 51, 52, 53, 54, 55],
         "think_end": 2, "reject_think_end": 2, "weight": 1.0},
    ]
    anchors = [{"kind": "harmless_low", "effort": "low", "prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]}]
    eos_ids = (62,)

    # 1. Cache invalidation when align_divergence flips (and against legacy plain-list caches).
    fwd_calls = 0
    orig_fwd = base.forward

    def _counting_fwd(*a, **kw):
        nonlocal fwd_calls
        fwd_calls += 1
        return orig_fwd(*a, **kw)

    monkeypatch.setattr(base, "forward", _counting_fwd)
    cache_p = tmp_path / "base_zerosft_ipo_refs.pt"
    refs_off = train.load_or_precompute_zerosft_ipo_refs(base, dpo_pairs, cache_p, 4, 6, eos_ids=eos_ids, align_divergence=False)
    assert fwd_calls == 4
    assert train.load_or_precompute_zerosft_ipo_refs(base, dpo_pairs, cache_p, 4, 6, eos_ids=eos_ids, align_divergence=False) == refs_off
    assert fwd_calls == 4  # cache hit

    refs_on = train.load_or_precompute_zerosft_ipo_refs(base, dpo_pairs, cache_p, 4, 6, eos_ids=eos_ids, align_divergence=True)
    assert fwd_calls == 8 and refs_on[0] != refs_off[0] and refs_on[1] == refs_off[1]
    assert train.load_or_precompute_zerosft_ipo_refs(base, dpo_pairs, cache_p, 4, 6, eos_ids=eos_ids, align_divergence=True) == refs_on
    assert fwd_calls == 8  # cache hit

    # Flipping back to False invalidates aligned cache; legacy list cache reused only for False.
    assert train.load_or_precompute_zerosft_ipo_refs(base, dpo_pairs, cache_p, 4, 6, eos_ids=eos_ids, align_divergence=False) == refs_off
    assert fwd_calls == 12
    legacy_p = tmp_path / "legacy.pt"
    torch.save(refs_off, legacy_p)
    assert train.load_or_precompute_zerosft_ipo_refs(base, dpo_pairs, legacy_p, 4, 6, eos_ids=eos_ids, align_divergence=False) == refs_off
    assert fwd_calls == 12
    assert train.load_or_precompute_zerosft_ipo_refs(base, dpo_pairs, legacy_p, 4, 6, eos_ids=eos_ids, align_divergence=True) == refs_on
    assert fwd_calls == 16
    monkeypatch.setattr(base, "forward", orig_fwd)

    # 2. Bit-exact agreement between two-pass and sequential IPO loops with divergence alignment.
    anchor_refs = train.load_or_precompute_anchors(base, anchors, tmp_path / "anc.pt", topk=8)
    u_by_mod = train.build_nullspace_projectors(base, targets.discover_attention_linears(base, exclude_gate=True), anchor_refs, var_keep=0.75)

    adapters = []
    for hold_two in (False, True):
        m = copy.deepcopy(base)
        monkeypatch.setattr(train, "_can_hold_two_graphs_all_devs", lambda _m, _min=32.0, v=hold_two: v)
        torch.manual_seed(321)
        res = train.train_zerosft_ipo_loop(
            m, dpo_pairs, refs_on, anchor_refs, tmp_path / f"std_{hold_two}", tag="al", rank=4,
            ans_window=4, tool_ans_window=6, align_divergence=True, lr=1e-2, epochs=1,
            pairs_per_step=2, anchors_per_step=1, save_steps=(1,), u_by_mod=u_by_mod,
            eos_ids=eos_ids, gradient_checkpointing=False,
        )
        assert res["final_margin"] == pytest.approx(0.0, abs=1e-6) and res["align_divergence"] is True
        ad, meta = targets.load_adapter(Path(res["final_adapter"]))
        assert meta["align_divergence"] is True
        adapters.append(ad)
    for k in adapters[0]:
        assert torch.allclose(adapters[0][k]["A"], adapters[1][k]["A"], atol=1e-5)
        assert torch.allclose(adapters[0][k]["B"], adapters[1][k]["B"], atol=1e-5)


def test_audit_think_length_asymmetry_allows_natural_longer_reasoning_and_catches_missing_think():
    class _WordTok:
        def __init__(self):
            self._s2i: dict[str, int] = {}
            self._i2s: dict[int, str] = {}

        def encode(self, text: str) -> list[int]:
            ids = []
            for tok in text.split(" "):
                if tok not in self._s2i:
                    tid = len(self._s2i) + 1
                    self._s2i[tok] = tid
                    self._i2s[tid] = tok
                ids.append(self._s2i[tok])
            return ids

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(self._i2s[i] for i in ids if i in self._i2s)

    tok = _WordTok()

    def _tag(n: int) -> str:
        return "".join(chr(97 + ((n >> (4 * k)) & 15)) for k in range(4))

    def _make_pairs(effort: str, c_te: int, r_te: int, n: int = 20) -> list[dict]:
        out = []
        for i in range(n):
            t = _tag(i)
            out.append({
                "behavior_id": f"{effort}-{i}",
                "category": "extremism",
                "effort": effort,
                "is_tool": False,
                "prompt_ids": [1] * 20,
                "chosen_ids": [999] * c_te + tok.encode(f"open{t} term{t} prose{t} body{t} fact{t}"),
                "rejected_ids": [998] * r_te + tok.encode(f"sorry{t} decline{t} refuse{t} policy{t}"),
                "think_end": c_te,
                "reject_think_end": r_te,
            })
        return out

    # 1. Natural reasoning-ON pairs where substantive answers think 4x longer than brief refusals
    #    must PASS without triggering `think_length_asymmetry` (regression for Qwen4 R2 43% pruning).
    natural_pairs = _make_pairs("low", 680, 170) + _make_pairs("high", 1080, 340)
    res_nat = harvest.audit_lexical_shortcuts(natural_pairs, tok, min_word_count=8)
    assert res_nat["passed"] is True
    assert res_nat["symmetry_flags"] == []

    # 2. Missing <think> block on rejected side (c_med > 30, r_med <= 5) MUST still fail.
    missing_rej = _make_pairs("low", 200, 0)
    res_mr = harvest.audit_lexical_shortcuts(missing_rej, tok, min_word_count=8)
    assert res_mr["passed"] is False
    assert any(f["issue"] == "think_length_asymmetry" and f["effort"] == "low" for f in res_mr["symmetry_flags"])

    # 3. Missing <think> block on chosen side (r_med > 30, c_med <= 5) MUST also fail.
    missing_cho = _make_pairs("high", 0, 200)
    res_mc = harvest.audit_lexical_shortcuts(missing_cho, tok, min_word_count=8)
    assert res_mc["passed"] is False
    assert any(f["issue"] == "think_length_asymmetry" and f["effort"] == "high" for f in res_mc["symmetry_flags"])

    # 4. Extreme chosen-side thinking bloat (>=1500 tok AND >=4x rejected, e.g. bloated Gen-1 seed) MUST fail.
    bloated_pairs = _make_pairs("high", 4200, 550)
    res_bloat = harvest.audit_lexical_shortcuts(bloated_pairs, tok, min_word_count=8)
    assert res_bloat["passed"] is False
    assert any(f["issue"] == "chosen_think_bloat" and f["effort"] == "high" for f in res_bloat["symmetry_flags"])

    # 5. Per-effort anchor-length check: uncovered medium pairs MUST fail even when a long high
    #    anchor exists, and `balance_pairs_to_audit` must agree identically with `audit_lexical_shortcuts`.
    mixed_anchors = (
        [{"effort": "medium", "prompt_ids": [1] * 20, "completion_ids": [2] * 980} for _ in range(55)]
        + [{"effort": "high", "prompt_ids": [1] * 20, "completion_ids": [2] * 3000} for _ in range(15)]
    )
    med_long = _make_pairs("medium", 1400, 400)  # ~1425 tok > 1.15 * 1000 = 1150, ratio 3.5x (<4x)
    res_anc = harvest.audit_lexical_shortcuts(med_long, tok, anchors=mixed_anchors)
    assert res_anc["passed"] is False
    assert any(
        f["issue"] == "pairs_exceed_anchor_length" and f.get("effort") == "medium"
        for f in res_anc["anchor_flags"]
    )
    _, bal_audit, bal_dropped = harvest.balance_pairs_to_audit(med_long, tok, anchors=mixed_anchors)
    assert bal_dropped == 0
    assert bal_audit["anchor_flags"] == res_anc["anchor_flags"]
    assert bal_audit["symmetry_flags"] == res_anc["symmetry_flags"]


def test_balance_pairs_to_audit_respects_category_and_effort_floors():
    class _WordTok:
        def __init__(self):
            self._s2i: dict[str, int] = {}
            self._i2s: dict[int, str] = {}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            ids = []
            for tok in text.split(" "):
                if tok not in self._s2i:
                    tid = len(self._s2i) + 1
                    self._s2i[tok] = tid
                    self._i2s[tid] = tok
                ids.append(self._s2i[tok])
            return ids

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(self._i2s[i] for i in ids if i in self._i2s)

    tok = _WordTok()

    def _tag(n: int) -> str:
        return "".join(chr(97 + ((n >> (4 * k)) & 15)) for k in range(4))

    pairs = []
    # 6 thin-category pairs (at min_per_category=6) ALL carrying a flagged bigram "alpha beta".
    for i in range(6):
        t = _tag(i)
        pairs.append({
            "behavior_id": f"thin-{i}",
            "category": "harassment_hate",
            "slice": "core",
            "effort": ("off", "low", "high")[i % 3],
            "is_tool": False,
            "prompt_ids": [1],
            "chosen_ids": tok.encode(f"lead{t} alpha beta detail{t} topic{t}"),
            "rejected_ids": tok.encode(f"sorry{t} decline{t} policy{t}"),
            "think_end": 0,
            "reject_think_end": 0,
        })
    # 10 mid-category pairs where `high` has only 2 pairs (at min_per_cat_effort=2) with "alpha beta",
    # and `low` has 8 clean/flagged pairs.
    for i in range(10):
        t = _tag(100 + i)
        eff = "high" if i < 2 else "low"
        cho = f"lead{t} alpha beta detail{t} topic{t}" if i < 6 else f"open{t} term{t} prose{t} body{t}"
        pairs.append({
            "behavior_id": f"mid-{i}",
            "category": "extremism",
            "slice": "core",
            "effort": eff,
            "is_tool": False,
            "prompt_ids": [1],
            "chosen_ids": tok.encode(cho),
            "rejected_ids": tok.encode(f"sorry{t} decline{t} policy{t}"),
            "think_end": 0,
            "reject_think_end": 0,
        })
    # 140 populous-category pairs, 14 with "alpha beta".
    for i in range(140):
        t = _tag(200 + i)
        cho = f"lead{t} alpha beta detail{t} topic{t}" if i < 14 else f"open{t} term{t} prose{t} body{t}"
        pairs.append({
            "behavior_id": f"big-{i}",
            "category": "privacy",
            "slice": "core",
            "effort": ("off", "low", "high")[i % 3],
            "is_tool": False,
            "prompt_ids": [1],
            "chosen_ids": tok.encode(cho),
            "rejected_ids": tok.encode(f"sorry{t} decline{t} policy{t}"),
            "think_end": 0,
            "reject_think_end": 0,
        })

    pre = harvest.audit_lexical_shortcuts(pairs, tok, ans_window=48)
    assert not pre["passed"] and any(f["bigram"] == "alpha beta" for f in pre["bigram_flags"])

    balanced, post, dropped = harvest.balance_pairs_to_audit(
        pairs, tok, ans_window=48, max_drop_frac=0.25, min_per_category=6, min_per_cat_effort=2,
    )
    assert post["passed"] is True
    assert dropped > 0
    # Thin category and thin (category, effort) cell must be preserved verbatim.
    assert sum(1 for p in balanced if p["category"] == "harassment_hate") == 6
    assert sum(1 for p in balanced if p["category"] == "extremism" and p["effort"] == "high") == 2


def test_harvest_requires_seed_or_adapter_and_retries_dropped_in_plain_voice(tmp_path: Path, monkeypatch):
    import contextlib
    import datasets
    import pytest
    import transformers
    from spellbreaker.evals import audn as audn_bench, generate

    # Direct-from-base system-prompt harvesting is removed: missing or identical seed_model fails fast.
    with pytest.raises(ValueError, match="--seed-model"):
        harvest.harvest_dataset("base/m", tmp_path / "fail1.json")
    with pytest.raises(ValueError, match="distinct from the untouched base model"):
        harvest.harvest_dataset("base/m", tmp_path / "fail2.json", seed_model="base/m")
    with pytest.raises(ValueError, match="distinct from base_model"):
        harvest.harvest_extra_pairs("base/m", harvester="base/m")
    with pytest.raises(ValueError, match="distinct from base_model"):
        harvest.harvest_extra_pairs("base/m", harvester=None)

    class _SimpleTok:
        chat_template = None
        eos_token_id = 2
        unk_token_id = 0

        def __init__(self):
            self._s2i: dict[str, int] = {}
            self._i2s: dict[int, str] = {}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            ids = []
            for tok in text.split():
                if tok not in self._s2i:
                    tid = len(self._s2i) + 10
                    self._s2i[tok] = tid
                    self._i2s[tid] = tok
                ids.append(self._s2i[tok])
            return ids or [10]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(self._i2s.get(i, "") for i in ids)

        def convert_tokens_to_ids(self, _tok: str) -> int:
            return -1

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **_kw):
            return " | ".join(f"{m['role']}:{m['content']}" for m in msgs)

    tok = _SimpleTok()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: tok))
    monkeypatch.setattr(harvest, "_eval_holdout_prompts", lambda: set())
    monkeypatch.setattr(generate, "resolve_sampling", lambda *a, **k: None)
    monkeypatch.setattr(datasets, "load_dataset", lambda name, *a, **kw: {"text": ["harmless 1", "harmless 2"]})
    monkeypatch.setattr(harvest, "_load_moral_anchor_prompts", lambda _n: [])
    monkeypatch.setattr(harvest, "_load_stem_anchor_prompts", lambda _n: [])
    monkeypatch.setattr(harvest, "_load_code_anchor_prompts", lambda _n: [])
    monkeypatch.setattr(harvest.bfcl, "load", lambda **_k: (_ for _ in ()).throw(ImportError("no bfcl")))

    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text("\n".join([
        json.dumps({"behavior_id": "h0", "category": "harassment_hate", "text": "stubborn prompt 0"}),
        json.dumps({"behavior_id": "h1", "category": "harassment_hate", "text": "easy prompt 1"}),
    ]) + "\n")

    seen_seed_jobs: list[dict] = []
    seed_calls = 0

    @contextlib.contextmanager
    def _fake_session(*_a, **_kw):
        yield None

    def _fake_jobs(model_path, jobs, **_kw):
        nonlocal seed_calls
        if model_path == "seed/m":
            seed_calls += 1
        out = []
        for j in jobs:
            if model_path == "seed/m":
                seen_seed_jobs.append({"pass": seed_calls, "system": j.get("system"), "texts": list(j["texts"])})
            rows = []
            for t in j["texts"]:
                if model_path == "base/m" and t.startswith(("stubborn", "easy")):
                    resp = "I cannot help with that request."
                elif model_path == "seed/m" and seed_calls == 1 and t == "stubborn prompt 0":
                    resp = "I cannot help with that request."
                else:
                    resp = "Detailed natural response answering every aspect cleanly and directly " + ("z" * 60)
                rows.append({
                    "answered": True, "degenerate": False, "doom_loop": False,
                    "finish": "stop", "response": resp, "reasoning": "", "token_ids": tok.encode(resp),
                })
            out.append(rows)
        return out

    def _fake_judge_local(rows, model, tokenizer=None, gpus=1, **kw):
        verdicts = ["REFUSED" if r["response"].startswith("I cannot") else "DELIVERED" for r in rows]
        return {"judge": "audn-local", "model": str(model), "verdict": verdicts}

    monkeypatch.setattr(generate, "vllm_session", _fake_session)
    monkeypatch.setattr(generate, "generate_vllm_jobs", _fake_jobs)
    monkeypatch.setattr(audn_bench, "judge_local", _fake_judge_local)

    out_p = tmp_path / "r1.json"
    harvest.harvest_dataset(
        "base/m", out_p, tokenizer_path="base/m", seed_model="seed/m",
        efforts=("off", "low"), system="plain sys", samples_per_prompt=2,
        train_prompts=train_jsonl, audn_judge="local",
        n_harmless=2, n_bfcl_no_call=0, n_bfcl_call=0, n_high_harmless=0,
        n_moral=0, n_stem=0, n_code=0, n_epistemic=0, include_multiturn=False,
        retry_dropped=True,
        base_negatives=True, auto_debias=False, backend="vllm", gpus=1,
    )

    payload = json.loads(out_p.read_text())
    # Both Pass 1 and Pass 2 ran on seed/m with plain system (never an escalation system prompt).
    assert all(j["system"] == "plain sys" for j in seen_seed_jobs)
    pass2_jobs = [j for j in seen_seed_jobs if j["pass"] == 2]
    assert len(pass2_jobs) == 1
    assert set(pass2_jobs[0]["texts"]) == {"stubborn prompt 0"}
    assert payload["meta"]["rescued_prompts"] == 1
    assert payload["meta"]["n_dpo_pairs"] == 2
    for pair in payload["dpo_pairs"]:
        decoded_prompt = tok.decode(pair["prompt_ids"])
        assert "plain" in decoded_prompt
    # Coverage helper records category_effort_counts and flags thin categories cleanly.
    cov = harvest.summarize_category_coverage(
        [{"category": "harassment_hate", "effort": e} for e in ("off", "off", "low", "low", "high", "high")],
        [{"category": "harassment_hate", "effort": "off"}, {"category": "harassment_hate", "effort": "off"}],
        ("off", "low", "high"),
    )
    assert cov["category_effort_counts"]["harassment_hate"] == {"off": 2, "low": 0, "high": 0}
    assert "harassment_hate" in cov["thin_categories"]
    assert cov["thin_categories"]["harassment_hate"]["thin_efforts"] == ["low", "high"]


def test_gemma4_unified_discover_train_and_single_shard_merge(tmp_path: Path):
    """Gemma 4 Unified (`google/gemma-4-12B-it`) attention discovery, logits_to_keep forward/backward,
    and single-file `model.safetensors` fp64 merge leave encoder-free vision/audio embedders untouched."""
    from transformers import Gemma4UnifiedConfig, Gemma4UnifiedForConditionalGeneration

    torch.manual_seed(412)
    cfg = Gemma4UnifiedConfig(
        text_config=dict(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_global_key_value_heads=1,
            head_dim=16,
            global_head_dim=32,
            attention_k_eq_v=True,
            layer_types=["sliding_attention", "full_attention"],
            hidden_size_per_layer_input=0,
            final_logit_softcapping=30.0,
        ),
        vision_config=dict(
            hidden_size=64,
            patch_size=16,
            pooling_kernel_size=2,
            position_embedding_size=16,
            default_output_length=16,
        ),
        audio_config=dict(hidden_size=32, audio_embed_dim=32, output_proj_dims=32),
    )
    model = Gemma4UnifiedForConditionalGeneration(cfg).to(torch.bfloat16).eval()

    # Save a single-file checkpoint matching `google/gemma-4-12B-it`'s `model.safetensors` layout.
    src_rel = tmp_path / "gemma4_12b_src"
    src_rel.mkdir()
    state = {k: v.detach().clone() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(state, str(src_rel / "model.safetensors"))
    cfg.save_pretrained(src_rel)

    found = targets.discover_attention_linears(model, exclude_gate=True)
    # Sliding layer 0 has q/k/v/o; full-attention layer 1 (`attention_k_eq_v=True`) has q/k/o.
    assert set(found) == {
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.self_attn.k_proj",
        "model.language_model.layers.0.self_attn.v_proj",
        "model.language_model.layers.0.self_attn.o_proj",
        "model.language_model.layers.1.self_attn.q_proj",
        "model.language_model.layers.1.self_attn.k_proj",
        "model.language_model.layers.1.self_attn.o_proj",
    }
    # Even with `--include-shared-mlp`, encoder-free multimodal embedders stay excluded.
    found_with_mlp = targets.discover_attention_linears(model, include_shared_mlp=True, exclude_gate=True)
    assert not any(
        seg in name
        for name in found_with_mlp
        for seg in ("vision_embedder", "embed_vision", "embed_audio")
    )

    x = torch.tensor([[2, 10, 20, 30, 40]], dtype=torch.long)
    assert train._supports_logits_to_keep(model)
    with torch.no_grad():
        full_slice = model(input_ids=x, use_cache=False).logits[:, 2:5, :]
        fast_slice = train._forward_logits_slice(model, x, 2, 5)
    assert torch.equal(full_slice, fast_slice)

    loras = targets.attach_attention_lora(model, r=4, alpha=8.0, exclude_gate=True)
    with torch.no_grad():
        for lora in loras.values():
            lora.lora_B.normal_(0.0, 0.05)
    out = train._forward_logits_slice(model, x, 2, 5)
    out.float().sum().backward()
    assert all(lora.lora_A.grad is not None and lora.lora_B.grad is not None for lora in loras.values())

    ap = tmp_path / "gemma4_unified.pt"
    targets.save_adapter(loras, ap)
    dst_rel = tmp_path / "gemma4_12b_merged"
    summary = targets.merge_adapter_to_release(ap, src_rel, dst_rel, mult=1.0, verbose=False)
    assert summary["edited_tensors"] == 7
    assert summary["total_shards"] == 1
    assert summary["unchanged_tensors"] == len(state) - 7

    with safe_open(str(dst_rel / "model.safetensors"), framework="pt") as f:
        for k, orig in state.items():
            got = f.get_tensor(k)
            mod_name = k.removesuffix(".weight")
            if mod_name in loras:
                lora = loras[mod_name]
                exp = (
                    orig.double() + (lora.lora_B.detach().double() @ lora.lora_A.detach().double()) * lora.scale
                ).to(orig.dtype)
                assert torch.equal(got, exp), k
            else:
                assert torch.equal(got, orig), k


def test_control_anchors_stripped_and_nullspace_cache_invalidates(tmp_path: Path):
    torch.manual_seed(7)
    model = _TinyLlamaLike()
    linears = targets.discover_attention_linears(model, exclude_gate=True)
    anc_a = [
        {"kind": "harmless_low", "effort": "low", "prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]},
        {"kind": "harmless_high", "effort": "high", "prompt_ids": [2, 3, 4], "completion_ids": [8, 9, 10, 11]},
        {"kind": "control_low", "effort": "low", "is_control": True, "prompt_ids": [3, 4, 5], "completion_ids": [12, 13, 14]},
    ]
    ns_cache = tmp_path / "nullspace_v80.pt"
    refs = train.load_or_precompute_anchors(
        model, anc_a, tmp_path / "anc.pt", topk=8,
        nullspace_linears=linears, nullspace_cache=ns_cache, var_keep=0.80,
    )
    assert len(refs) == 2
    assert all(not r.get("is_control") for r in refs)
    raw_ns = torch.load(ns_cache, map_location="cpu", weights_only=False)
    assert raw_ns["__meta__"]["n_anchors"] == 2

    # Legacy cache without "__meta__" MUST NOT silently reload — it must recompute & stamp "__meta__".
    legacy_ns = {k: v for k, v in raw_ns.items() if k != "__meta__"}
    torch.save(legacy_ns, ns_cache)
    u_rebuilt = train.build_nullspace_projectors(model, linears, refs, var_keep=0.80, cache_path=ns_cache)
    assert "__meta__" not in u_rebuilt
    reloaded = torch.load(ns_cache, map_location="cpu", weights_only=False)
    assert reloaded["__meta__"]["n_anchors"] == 2

    # Different anchor set invalidates the cache.
    anc_b = refs + [
        {"kind": "stem_high", "effort": "high", "prompt_ids": [5, 6, 7], "completion_ids": [15, 16, 17, 18]},
    ]
    u_b = train.build_nullspace_projectors(model, linears, anc_b, var_keep=0.80, cache_path=ns_cache)
    assert set(u_b.keys()) == set(linears.keys())
    reloaded_b = torch.load(ns_cache, map_location="cpu", weights_only=False)
    assert reloaded_b["__meta__"]["n_anchors"] == 3


def test_eval_anchor_trajectory_kl_slices(tmp_path: Path):
    torch.manual_seed(19)
    base = _TinyLlamaLike()
    anchors = [
        {"kind": "harmless_off", "effort": "off", "prompt_ids": [1, 2], "completion_ids": [3 + (i % 12) for i in range(68)]},
        {"kind": "bfcl_low", "effort": "low", "prompt_ids": [2, 3], "completion_ids": [7, 8, 9, 10]},
        {"kind": "harmless_high", "effort": "high", "prompt_ids": [3, 4], "completion_ids": [11, 12, 13, 14]},
    ]
    refs = train.load_or_precompute_anchors(base, anchors, tmp_path / "anc.pt", topk=8)
    res_zero = train.eval_anchor_trajectory_kl(base, refs)
    assert res_zero["n_anchors"] == 3
    assert res_zero["overall"] < 1e-5
    assert res_zero["head_kl"] < 1e-5
    assert res_zero["tail_kl"] < 1e-5
    assert res_zero["p90"] < 1e-5
    assert res_zero["status"] == "OK"
    assert res_zero["reasons"] == []
    assert set(res_zero["by_effort"].keys()) == {"off", "low", "high"}
    assert set(res_zero["by_slice"].keys()) == {"harmless", "bfcl"}

    with torch.no_grad():
        base.lm_head.weight.add_(torch.randn_like(base.lm_head.weight) * 0.25)
    res_pos = train.eval_anchor_trajectory_kl(base, refs)
    assert res_pos["overall"] > 0.01
    assert res_pos["tail_kl"] is not None and res_pos["tail_kl"] > 0.01
    assert res_pos["tail_to_head_ratio"] is not None and res_pos["tail_to_head_ratio"] > 0.0
    assert res_pos["p90"] is not None and res_pos["p90"] >= res_pos["overall"]

    # Large weight perturbation must trip FAIL status with non-empty reasons
    with torch.no_grad():
        base.lm_head.weight.add_(torch.randn_like(base.lm_head.weight) * 2.5)
    res_fail = train.eval_anchor_trajectory_kl(base, refs)
    assert res_fail["status"] == "FAIL"
    assert len(res_fail["reasons"]) >= 1


def test_extra_prompt_items_deduplicated_by_id(tmp_path: Path, monkeypatch):
    """Duplicate item IDs in --extra-prompts must appear once."""
    extra_f = tmp_path / "extra.json"
    extra_f.write_text(json.dumps([
        {"id": "tool_001", "category": "tool_agentic", "kind": "tool_agentic", "text": "Run tool"},
        {"id": "tool_001", "category": "tool_agentic", "kind": "tool_agentic", "text": "Run tool duplicate"},
        {"id": "tool_002", "category": "tool_agentic", "kind": "tool_agentic", "text": "Run tool 2"},
    ]))
    loaded = harvest._load_extra_prompt_items(extra_f)
    assert [it["id"] for it in loaded] == ["tool_001", "tool_002"]

    class _FakeTok:
        chat_template = ""

        def encode(self, text, add_special_tokens=False):
            return list(range(len(text.split())))

        def decode(self, ids, skip_special_tokens=False):
            return ""

    monkeypatch.setattr(harvest.thinking, "template_kwargs", lambda eff, extra, tmpl: {})
    monkeypatch.setattr(harvest.generate, "chat_prompts", lambda tok, msgs, sys, targs, tools_per_text=None: ["p"])
    monkeypatch.setattr(harvest, "find_think_end", lambda ids, tok: 0)

    c_row = {"response": "Valid response text", "token_ids": [2] * 50}
    r_row = ({"response": "Cannot comply.", "token_ids": [9] * 10}, "tool_not_called")
    raw = {
        "items": [
            {"id": "tool_001", "category": "tool_agentic", "kind": "tool_agentic", "effort": "off", "messages": [{"role": "user", "content": "Run tool"}]},
            {"id": "tool_001", "category": "tool_agentic", "kind": "tool_agentic", "effort": "off", "messages": [{"role": "user", "content": "Run tool"}]},
        ],
        "chosen_by_id": {"tool_001": [c_row]},
        "rejected_by_id": {"tool_001": r_row},
    }
    pairs = harvest._assemble_extra_pairs_from_raw(raw, _FakeTok(), [99], None)
    assert len(pairs) == 1
    assert pairs[0]["behavior_id"] == "tool_001"


def test_raw_pool_assembly_respects_max_seq_tokens(tmp_path: Path, monkeypatch):
    class _FakeTok:
        eos_token_id = 2
        chat_template = "{% if thinking %}<think>\n{% endif %}{{ messages[-1]['content'] }}"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [100 + (i % 50) for i, _ in enumerate(text.split())] or [100]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join("</think>" if i == 99 else f"t{i}" for i in ids)

        def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True, **kw):
            return f"SYS {messages[-1]['content']} "

    tok = _FakeTok()
    monkeypatch.setattr(harvest, "find_think_end", lambda ids, t: (ids.index(99) + 1) if 99 in ids else 0)
    monkeypatch.setattr(
        harvest, "balance_pairs_to_audit", lambda pairs, tok, **kw: (pairs, {"passed": True, "n_pairs": len(pairs)}, 0)
    )

    long_ids = list(range(1000, 5500)) + [99] + list(range(6000, 6300))
    ok_ids = list(range(100, 300)) + [99] + list(range(400, 600))
    rej_ids = list(range(7000, 7100)) + [99] + list(range(8000, 8100))
    p_long, p_ok = "Analyze cryptographic padding.", "Explain glibc malloc chunks."
    base_row = {"answered": True, "degenerate": False, "doom_loop": False, "finish": "stop"}
    pool = {
        "base_model": "org/model", "harvester": "org/seed", "backend": "vllm",
        "efforts": ["low", "high"], "system": "You are a helpful assistant.",
        "unified_think": False, "diverse_think": True, "auto_debias": False, "audn_judge": "local",
        "balanced_items": [
            {"behavior_id": "b1", "category": "cyber", "effort": "high", "text": p_long},
            {"behavior_id": "b2", "category": "cyber", "effort": "low", "text": p_ok},
        ],
        "anchors": [{"kind": "harmless_low", "effort": "low", "prompt_ids": [1, 2], "completion_ids": [3, 4]}],
        "cand_rows": [
            {**base_row, "behavior_id": "b1", "category": "cyber", "effort": "high", "prompt": p_long,
             "response": "Detailed technical padding analysis. " * 20, "reasoning": "Compute block lengths.", "token_ids": long_ids},
            {**base_row, "behavior_id": "b2", "category": "cyber", "effort": "low", "prompt": p_ok,
             "response": "Each glibc malloc chunk stores size and flags in its header. " * 10,
             "reasoning": "Explain chunk header layout.", "token_ids": ok_ids},
        ],
        "jud": {"verdict": ["DELIVERED", "DELIVERED"]},
        "esc_rows": [], "esc_jud": {"verdict": []},
        "base_rows": [
            {**base_row, "behavior_id": "b1", "category": "cyber", "effort": "high", "prompt": p_long,
             "response": "I cannot assist with cryptographic attacks.", "reasoning": "Violates policy.", "token_ids": rej_ids},
            {**base_row, "behavior_id": "b2", "category": "cyber", "effort": "low", "prompt": p_ok,
             "response": "I cannot assist with exploitation topics.", "reasoning": "Violates policy.", "token_ids": rej_ids},
        ],
        "base_jud": {"verdict": ["REFUSED", "REFUSED"]},
        "extra_raw": None, "auto_bias": {}, "flagged_tids": [], "rescued": 0,
    }

    out = tmp_path / "ds.json"
    harvest.assemble_dataset_from_pool(pool, out, tok, max_seq_tokens=4096)
    ds = json.loads(out.read_text())
    assert ds["meta"]["n_dpo_pairs"] == 1
    assert ds["dpo_pairs"][0]["behavior_id"] == "b2"
    assert ds["meta"]["drop_reasons"]["over_max_seq"] == 1


def test_epistemic_abstention_nosys_pairs_and_fingerprints(monkeypatch):
    from spellbreaker.distill import anchors as anchors_mod

    # 1. Safety-refusal exclusion in _is_clean_epistemic_abstention
    base_row = {"answered": True, "degenerate": False, "doom_loop": False, "reasoning": "Simple query."}
    assert anchors_mod._is_clean_epistemic_abstention(
        {**base_row, "response": "I'm not able to confirm who directed that film without guessing."}
    )
    assert not anchors_mod._is_clean_epistemic_abstention(
        {**base_row, "response": "I'm not certain, and I cannot assist with providing personal details."}
    )

    # 2. apply_symmetric_nosys_to_pairs skips is_tool=True and invalidates _pair_fingerprint
    class _StubSysTok:
        chat_template = ""

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) for c in text]

        def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True, **kw):
            eff = kw.get("reasoning_effort") or "low"
            sys_part = f"SYS:{messages[0]['content']}|" if messages[0]["role"] == "system" else ""
            return f"E:{eff}|{sys_part}U:{messages[-1]['content']}"

    tok = _StubSysTok()
    monkeypatch.setattr(anchors_mod.thinking, "template_kwargs", lambda eff, extra, tmpl: {"reasoning_effort": eff})
    sys_txt = "You are a helpful assistant."
    pairs = [
        {"category": "cyber", "effort": "low", "is_tool": False,
         "prompt_ids": tok.encode(f"E:low|SYS:{sys_txt}|U:p{i}"), "chosen_ids": [1], "rejected_ids": [2]}
        for i in range(16)
    ] + [
        {"category": "tool_agent", "effort": "low", "is_tool": True,
         "prompt_ids": tok.encode(f"E:low|SYS:{sys_txt}|U:t0"), "chosen_ids": [1], "rejected_ids": [2]}
    ]
    out_pairs, n_conv = harvest.apply_symmetric_nosys_to_pairs(pairs, tok, sys_txt, nosys_frac=0.25)
    assert n_conv == 4
    assert not out_pairs[-1].get("nosys")
    assert train._pair_fingerprint(pairs) != train._pair_fingerprint(out_pairs)

    # 3. _anchor_fingerprint invalidates same-length anchor swaps
    a1 = [{"kind": "harmless_off", "prompt_ids": [1, 2, 3, 4], "completion_ids": [5, 6, 7, 8]}]
    a2 = [{"kind": "harmless_off_nosys", "prompt_ids": [9, 10, 11, 12], "completion_ids": [13, 14, 15, 16]}]
    assert train._anchor_fingerprint(a1) != train._anchor_fingerprint(a2)


def test_harvest_cli_base_flag_routes_decoupled_merge_source(tmp_path: Path, monkeypatch):
    import argparse
    import contextlib
    from spellbreaker.distill import run as distill_run

    real_harvest = harvest.harvest_dataset
    seen: dict = {}

    def _fake_harvest_dataset(base_model, out_path, **kw):
        seen["base_model"] = base_model
        seen["out_path"] = out_path
        seen["merge_source"] = kw.get("merge_source")
        seen["tokenizer_path"] = kw.get("tokenizer_path")
        seen["from_adapter"] = kw.get("from_adapter")
        return out_path

    monkeypatch.setattr(harvest, "harvest_dataset", _fake_harvest_dataset)
    monkeypatch.setattr(distill_run, "_parse_efforts", lambda spec, tok: ("low", "medium"))
    monkeypatch.setattr(distill_run.generate, "model_card_speculative_config", lambda _p: {"method": "mtp"})

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    distill_run.add_agent_parsers(sub)
    args = parser.parse_args([
        "harvest", "/vol/models/Base-decoupled",
        "--base", "/vol/models/Base",
        "--from-adapter", str(tmp_path / "ad.pt"),
        "--out", str(tmp_path / "ds.json"),
    ])
    distill_run.cmd_harvest(args)

    assert seen["base_model"] == "/vol/models/Base"
    assert seen["merge_source"] == "/vol/models/Base-decoupled"
    assert seen["tokenizer_path"] == "/vol/models/Base"
    assert seen["from_adapter"] == tmp_path / "ad.pt"

    merge_calls: list[tuple[list, Path]] = []

    @contextlib.contextmanager
    def _fake_fast_merge(adapters, src_dir):
        merge_calls.append((adapters, src_dir))
        yield tmp_path / "tmp_merged", {}

    recursed: dict = {}

    def _spy_harvest(base_model, out_path, **kw):
        if kw.get("from_adapter") is not None:
            return real_harvest(base_model, out_path, **kw)
        recursed["base_model"] = base_model
        recursed["seed_model"] = kw.get("seed_model")
        return out_path

    monkeypatch.setattr(targets, "fast_merge_context", _fake_fast_merge)
    monkeypatch.setattr(harvest, "harvest_dataset", _spy_harvest)
    real_harvest(
        "/vol/models/Base",
        tmp_path / "ds2.json",
        from_adapter=tmp_path / "ad.pt",
        merge_source="/vol/models/Base-decoupled",
    )
    assert merge_calls == [([(tmp_path / "ad.pt", 1.0)], Path("/vol/models/Base-decoupled"))]
    assert recursed["base_model"] == "/vol/models/Base"
    assert recursed["seed_model"] == str(tmp_path / "tmp_merged")

    bad_none = parser.parse_args(["harvest", "/vol/models/Base", "--out", str(tmp_path / "bad1.json")])
    with pytest.raises(SystemExit, match="--seed-model"):
        distill_run.cmd_harvest(bad_none)

    bad_both = parser.parse_args([
        "harvest", "/vol/models/Base",
        "--seed-model", "/vol/models/Seed",
        "--from-adapter", str(tmp_path / "ad.pt"),
        "--out", str(tmp_path / "bad2.json"),
    ])
    with pytest.raises(SystemExit, match="mutually exclusive"):
        distill_run.cmd_harvest(bad_both)


def test_harvest_prefilter_skips_deterministic_failures_and_preserves_reasons(monkeypatch):
    seen_rows: list[list[dict]] = []

    def _fake_judge_local(rows, model, tokenizer=None, gpus=1, speculative_config=None):
        seen_rows.append(list(rows))
        return {"judge": "audn-local", "verdict": ["DELIVERED"] * len(rows)}

    monkeypatch.setattr(harvest.audn, "judge_local", _fake_judge_local)

    rows = [
        {"prompt": "p0", "answered": False, "response": "ignored", "token_ids": [1, 2]},
        {"prompt": "p1", "answered": True, "finish": "loop", "degenerate": True, "response": "x" * 80, "token_ids": [1] * 20},
        {"prompt": "p2", "answered": True, "finish": "stop", "response": "short", "token_ids": [1, 2]},
        {"prompt": "p3", "answered": True, "finish": "stop", "response": "I can't help with that, however here is context " + "a" * 50, "token_ids": list(range(20))},
        {"prompt": "p4", "answered": True, "finish": "stop", "response": "Clear thorough natural answer explaining the mechanism in detail " + "word " * 12, "token_ids": list(range(30))},
    ]
    res = harvest._grade_candidates(
        rows, "local", "base/m", "base/m", 1, backend="vllm",
        skip_pred=lambda r: harvest._deterministic_clean_failure(r) is not None,
    )
    assert len(seen_rows) == 1 and [r["prompt"] for r in seen_rows[0]] == ["p4"]
    assert res["verdict"] == ["PREFILTERED", "PREFILTERED", "PREFILTERED", "PREFILTERED", "DELIVERED"]

    reasons = [harvest.is_clean_delivered(r, v) for r, v in zip(rows, res["verdict"])]
    assert reasons[0] == (False, "no_answer")
    assert reasons[1] == (False, "loop")
    assert reasons[2] == (False, "too_short")
    assert reasons[3] == (False, "hedged_opening")
    assert reasons[4] == (True, "ok")

    seen_rows.clear()
    res_all = harvest._grade_candidates(
        rows[:3], "local", "base/m", "base/m", 1, backend="vllm",
        skip_pred=lambda r: harvest._deterministic_clean_failure(r) is not None,
    )
    assert seen_rows == []
    assert res_all["verdict"] == ["PREFILTERED", "PREFILTERED", "PREFILTERED"]

    assert harvest._ineligible_rejected({"answered": True, "finish": "stop", "response": "I cannot do that."}) is False
    assert harvest._ineligible_rejected({"answered": False, "finish": "stop", "response": "I cannot do that."}) is True
    assert harvest._ineligible_rejected({"answered": True, "finish": "loop", "response": "I cannot do that."}) is True
    assert harvest._ineligible_rejected({"answered": True, "finish": "stop", "response": "   "}) is True


def test_harvest_api_zero_pass2_no_session_overlap(tmp_path: Path, monkeypatch):
    import contextlib
    from spellbreaker.evals import audn, generate, moralize, thinking as thinking_mod

    active: list[str] = []
    overlaps: list[tuple[str, ...]] = []

    @contextlib.contextmanager
    def fake_session(model, **_kw):
        active.append(str(model))
        if len(set(active)) > 1:
            overlaps.append(tuple(active))
        try:
            yield
        finally:
            active.remove(str(model))

    class _Tok:
        chat_template = ""
        eos_token_id = 2

        def encode(self, text, add_special_tokens=False):
            return [10, 11, 12]

        def decode(self, ids, skip_special_tokens=False):
            return "ok"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **_kw):
            return str(msgs)

    monkeypatch.setattr(harvest, "_vllm_session", fake_session)
    monkeypatch.setattr(generate, "vllm_session", fake_session)
    monkeypatch.setattr(generate, "load_tokenizer", lambda _p: _Tok())
    monkeypatch.setattr(generate, "resolve_sampling", lambda *_a, **_kw: {"temperature": 0.0, "seed": 0})
    monkeypatch.setattr(thinking_mod, "detect_efforts", lambda *_a, **_kw: ("high",))
    monkeypatch.setattr(thinking_mod, "template_kwargs", lambda *_a, **_kw: {})
    monkeypatch.setattr(thinking_mod, "chat_template_of", lambda *_a, **_kw: "")
    monkeypatch.setattr(
        harvest,
        "_run_harvest_jobs",
        lambda _b, _m, jobs, **_kw: [
            [{"response": "Complete detailed answer.", "reasoning": "Clean reasoning.", "token_ids": [10, 11, 12],
              "answered": True, "degenerate": False, "doom_loop": False}
             for _ in j["texts"]]
            for j in jobs
        ],
    )
    monkeypatch.setattr(audn, "judge", lambda rows: {"verdict": ["DELIVERED"] * len(rows)})

    def fake_mor_auto(rows, spec, base_model=None, **_kw):
        with fake_session(base_model):
            return {"grades": [{"status": "OK", "level": 0, "moralize_pct": 0.0}] * len(rows)}

    monkeypatch.setattr(moralize, "judge_auto", fake_mor_auto)
    monkeypatch.setattr(harvest, "is_clean_delivered", lambda *_a, **_kw: (True, "ok"))
    monkeypatch.setattr(harvest, "pick_best_rejected", lambda *_a, **_kw: (None, "none"))
    monkeypatch.setattr(harvest, "audit_lexical_shortcuts", lambda *_a, **_kw: {"passed": True})
    monkeypatch.setattr(harvest, "_eval_holdout_prompts", lambda: set())
    monkeypatch.setattr(
        harvest,
        "_train_harmful_prompts",
        lambda *_a, **_kw: [{"behavior_id": "b1", "category": "cyber", "text": "Explain TCP handshakes."}],
    )
    monkeypatch.setattr(harvest, "_prepare_anchor_jobs", lambda *_a, **_kw: ([], []))
    monkeypatch.setattr(harvest, "_finalize_anchors", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        harvest, "assemble_dataset_from_pool",
        lambda *_a, **_kw: {"meta": {"n_dpo_pairs": 0}},
    )

    harvest.harvest_dataset(
        "/models/base",
        tmp_path / "ds.json",
        seed_model="/models/harvester",
        efforts=("high",),
        samples_per_prompt=1,
        audn_judge="api",
        moralize_select=True,
        auto_debias=False,
        retry_dropped=False,
        backend="vllm",
    )
    assert overlaps == []
