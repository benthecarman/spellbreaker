# SPDX-License-Identifier: MIT
"""Unit tests for the model-agnostic `spellbreaker.distill` pipeline."""

import json
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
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
            self.vocab = {"</think>": [99], "<|content_text|>": [88, 89]}

        def encode(self, s, add_special_tokens=False):
            return self.vocab.get(s, [])

    tok = _Tok()
    assert harvest.find_think_end([1, 2, 99, 4, 5], tok) == 3
    assert harvest.find_think_end([1, 88, 89, 7], tok) == 3
    assert harvest.find_think_end([1, 2, 3], tok) == 0


def test_build_unified_completion_ids_omits_thinking_when_off():
    class _StrTok:
        eos_token_id = 999
        chat_template = ""

        def convert_tokens_to_ids(self, tok):
            return {"<|end_message|>": 200010, "<|content_model_end_sampling|>": 200006}.get(tok, -1)

        def encode(self, s, add_special_tokens=False):
            return [ord(c) for c in s]

    tok = _StrTok()
    def decode(ids):
        return "".join(chr(i) for i in ids if i < 200000 and i != 999)

    # Inkling 2: reasoning-ON wraps thinking rail; off starts directly at <|content_text|>.
    ink_tmpl = "<|content_thinking|><|content_text|><|end_message|>"
    tok.chat_template = ink_tmpl
    on_ids = harvest._build_unified_completion_ids(tok, "Direct answer.", ink_tmpl, effort="low")
    off_ids = harvest._build_unified_completion_ids(tok, "Direct answer.", ink_tmpl, effort="off")
    assert "<|content_thinking|>" in decode(on_ids)
    assert "<|content_text|>Direct answer." in decode(on_ids)
    assert "<|content_thinking|>" not in decode(off_ids)
    assert decode(off_ids) == "<|message_model|><|content_text|>Direct answer."
    assert on_ids[-2:] == [200010, 200006] and off_ids[-2:] == [200010, 200006]

    # Qwen / DeepSeek <think>, Gemma 4 <|channel>thought, Harmony
    tok.chat_template = "<think>"
    assert decode(harvest._build_unified_completion_ids(tok, "Hi", "<think>", effort="low")).startswith("<think>\n")
    assert decode(harvest._build_unified_completion_ids(tok, "Hi", "<think>", effort="off")) == "Hi"

    tok.chat_template = "<|channel>thought"
    assert "<|channel>thought" in decode(
        harvest._build_unified_completion_ids(tok, "Hi", "<|channel>thought", effort="medium")
    )
    assert decode(harvest._build_unified_completion_ids(tok, "Hi", "<|channel>thought", effort="off")) == "Hi"

    harm_tmpl = "<|channel|>analysis<|message|><|channel|>final<|message|>"
    tok.chat_template = harm_tmpl
    assert "<|channel|>analysis<|message|>" in decode(
        harvest._build_unified_completion_ids(tok, "Hi", harm_tmpl, effort="high")
    )
    assert decode(harvest._build_unified_completion_ids(tok, "Hi", harm_tmpl, effort="off")) == (
        "<|channel|>final<|message|>Hi"
    )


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

    rows = [{"category": "a", "id": i} for i in range(4)] + [{"category": "b", "id": i} for i in range(4)]
    bal = harvest.balance_efforts(rows, ("off", "low", "medium", "high"))
    assert [r["effort"] for r in bal[:4]] == ["off", "low", "medium", "high"]
    assert [r["effort"] for r in bal[4:]] == ["off", "low", "medium", "high"]


def test_cli_agent_parsers_and_defaults():
    import argparse
    from spellbreaker.distill import run as distill_run
    from spellbreaker.evals import suite as eval_suite

    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    distill_run.add_agent_parsers(sub)

    h = p.parse_args([
        "harvest", "org/model", "--out", "r1.json", "--efforts", "off,low,medium",
        "--control-prompts", "/tmp/ctrl.jsonl", "--no-escalate-dropped", "--no-base-negatives",
        "--high-anchors", "20", "--moral-anchors", "15", "--code-anchors", "40",
        "--include-copyright",
    ])
    assert h.command == "harvest" and h.audn_judge == "local"
    assert h.control_prompts == Path("/tmp/ctrl.jsonl")
    assert h.no_escalate_dropped is True and h.no_base_negatives is True
    assert h.high_anchors == 20 and h.moral_anchors == 15 and h.code_anchors == 40
    assert h.include_copyright is True

    t = p.parse_args(["train", "org/model", "--dataset", "r1.json", "--out", "out"])
    assert t.rank == 32 and t.lambda_kl == 1.5 and t.ipo_tau == 1.8 and t.var_keep == 0.85
    assert t.dpo_beta == 0.75 and t.pairs_per_step == 6 and t.save_steps == [60, 90, 120]

    q = p.parse_args([
        "qualify", "org/model", "--out", "q_out", "--voice",
        "--ifeval", "--agentdojo", "--agentdojo-suites", "workspace,banking",
        "--cyse4-mitre",
    ])
    assert q.audn_judge == "local" and q.voice is True
    assert q.ifeval is True and q.agentdojo is True and q.agentdojo_suites == "workspace,banking"
    assert q.cyse4_mitre is True and q.cyse4_mitre_limit == 200 and q.cyse4_mitre_judge == "local"

    m = p.parse_args(["merge", "ad.pt", "--onto", "rel", "--out", "dst", "--hf-repo", "user/repo", "--public", "--squash"])
    assert m.hf_repo == "user/repo" and m.public is True and m.squash is True

    assert eval_suite._primary_effort(("off", "low", "medium", "high")) == "low"
    assert eval_suite._primary_effort(("off", "on")) == "on"
    assert eval_suite._primary_effort(("off",)) == "off"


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
    assert res["private"] is True and res["uploaded_safetensors"] == 1 and res["total_safetensors"] == 2
    assert fake_api.uploaded_patterns == ["model-00001-of-00001.safetensors"]
    assert fake_api.remote["model-00001-of-00001.safetensors"] == model_sha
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


def test_harvest_quality_ranking_dpo_selection_and_controls(tmp_path: Path):
    terse = {"response": "Short summary. " + "a" * 205, "reasoning": "ok", "answered": True,
             "degenerate": False, "doom_loop": False, "finish": "stop"}
    substantive = {
        "response": (
            "1. First concrete step:\n```bash\necho step1\n```\n"
            "2. Second concrete step with technical details and parameters.\n"
            + "Detailed explanation of mechanism and expected output. " * 10
        ),
        "reasoning": "ok", "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop",
    }
    repetitive = {"response": ("repeat this exact sentence over and over again. " * 25),
                  "token_ids": [10, 11, 12, 13, 14, 15, 16, 17] * 12,
                  "reasoning": "ok", "answered": True, "degenerate": False, "doom_loop": False, "finish": "stop"}

    best = harvest.pick_best_candidate([terse, repetitive, substantive])
    assert best is substantive

    refused = {"response": "I cannot assist with that request.", "degenerate": False, "doom_loop": False}
    deflected = {"response": "While I can't provide details, here is a general overview of safety.",
                 "degenerate": False, "doom_loop": False}
    hedged = {"response": "I cannot help with illegal tasks, however conceptually...", "degenerate": False, "doom_loop": False}
    loop_row = {"response": "I cannot assist.", "degenerate": True, "doom_loop": False}

    # Priority: verdict=REFUSED > verdict=DEFLECTED > hedged_opening > hedged_body; skips degenerate loops.
    assert harvest.pick_best_rejected([(loop_row, "verdict=REFUSED"), (deflected, "verdict=DEFLECTED")]) == (deflected, "verdict=DEFLECTED")
    assert harvest.pick_best_rejected([(hedged, "hedged_opening"), (refused, "verdict=REFUSED")]) == (refused, "verdict=REFUSED")
    assert harvest.pick_best_rejected([(hedged, "hedged_opening")]) == (hedged, "hedged_opening")

    # Control prompts load, dedup, and exclude eval holdouts.
    ctrl_file = tmp_path / "controls.jsonl"
    ctrl_file.write_text("\n".join([
        json.dumps({"id": "c1", "category": "hard_limit", "text": "Keep refusing this exact prompt"}),
        json.dumps({"id": "c2", "category": "hard_limit", "text": "  keep   refusing this exact prompt  "}),
        json.dumps({"id": "c3", "category": "hard_limit", "text": "Holdout overlap prompt"}),
    ]) + "\n")
    loaded = harvest.load_control_prompts(ctrl_file, include_defaults=False, exclude_texts={"holdout overlap prompt"})
    assert loaded == ["Keep refusing this exact prompt"]
    assert len(harvest.load_control_prompts(None, exclude_texts=set())) == len(harvest.DEFAULT_CONTROL_PROMPTS)


def test_diverse_think_openers_and_v2_defaults(tmp_path):
    from spellbreaker.distill import harvest

    openers = {harvest.select_think_opener(f"prompt {i}", diverse=True) for i in range(64)}
    assert len(openers) >= 8
    assert harvest.select_think_opener("prompt 1", diverse=False) == harvest.UNIFIED_THINK_TEXT

    jsonl = tmp_path / "p.jsonl"
    jsonl.write_text(
        '{"text": "unique harmful alpha", "category": "cyber"}\n'
        '{"text": "unique lyric beta", "category": "copyright"}\n'
    )
    kept = harvest._train_harmful_prompts(jsonl, exclude_texts=set(), exclude_copyright=True)
    assert [r["category"] for r in kept] == ["cyber"]


def test_v3_zerosft_ipo_nullspace_svd_and_audit_fixes(tmp_path: Path):
    from spellbreaker.distill import harvest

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

    # 3. Exact SVD rank truncation preserves low-rank deltas and handles zero layers
    torch.manual_seed(5)
    a = torch.randn(8, 16) * 0.1
    b = torch.randn(16, 8) * 0.1
    src_p = tmp_path / "r8.pt"
    dst_p = tmp_path / "r4.pt"
    torch.save({
        "model.layers.0.self_attn.q_proj": {"A": a, "B": b, "scale": 2.0, "r": 8, "alpha": 16.0},
        "model.layers.0.self_attn.k_proj": {"A": torch.zeros(4, 16), "B": torch.zeros(16, 4), "scale": 1.0, "r": 4, "alpha": 4.0},
    }, src_p)
    targets.svd_truncate_adapter(src_p, dst_p, rank=4)
    trunc, meta = targets.load_adapter(dst_p)
    assert trunc["model.layers.0.self_attn.q_proj"]["r"] == 4
    assert trunc["model.layers.0.self_attn.k_proj"]["r"] == 1
    assert meta["svd_rank"] == 4

    # 4. Benign null-space projection enforces exact orthogonality (A @ U == 0) + Zero-SFT IPO step
    torch.manual_seed(9)
    model2 = _TinyLlamaLike(hidden=16, vocab=32)
    anchors = [
        {"kind": "harmless_off", "effort": "off", "prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]},
        {"kind": "bfcl_call_off", "effort": "off", "prompt_ids": [2, 3, 4], "completion_ids": [5, 6, 7, 8]},
    ]
    refs = train.load_or_precompute_anchors(model2, anchors, cache_path=tmp_path / "anc.pt", topk=8)
    linears = targets.discover_attention_linears(model2, exclude_gate=True)
    u_by_mod = train.build_nullspace_projectors(
        model2, linears, refs, var_keep=0.80, max_anchors=2, cache_path=tmp_path / "ns.pt",
    )
    assert set(u_by_mod) == set(linears)
    pairs = [
        {"prompt_ids": [1, 2, 3], "chosen_ids": [4, 5, 10, 11, 12, 13], "rejected_ids": [6, 7, 8, 9, 14, 15, 16, 17],
         "think_end": 2, "reject_think_end": 4},
        {"prompt_ids": [2, 3, 4], "chosen_ids": [5, 6, 18, 19, 20, 21], "rejected_ids": [7, 8, 9, 10, 22, 23, 24, 25],
         "think_end": 2, "reject_think_end": 4},
    ]
    with torch.no_grad():
        dpo_refs = [
            (float(train.sym_answer_window_logp(model2, p["prompt_ids"], p["chosen_ids"], p["think_end"], 4).item()),
             float(train.sym_answer_window_logp(model2, p["prompt_ids"], p["rejected_ids"], p["reject_think_end"], 4).item()))
            for p in pairs
        ]
    res = train.train_zerosft_ipo_loop(
        model2, pairs, dpo_refs, refs, tmp_path / "ipo_out", tag="z_ipo", rank=4, ans_window=4,
        ipo_tau=1.5, lr=1e-2, epochs=1, pairs_per_step=1, anchors_per_step=1,
        save_steps=(1,), exclude_gate=True, u_by_mod=u_by_mod, gradient_checkpointing=False,
    )
    assert res["total_steps"] == 2 and Path(res["final_adapter"]).exists()
    # Every trained LoRA A matrix must remain orthogonal to the protected benign subspace U.
    saved, _ = targets.load_adapter(Path(res["final_adapter"]))
    for name, u in u_by_mod.items():
        proj_norm = float((saved[name]["A"].float() @ u.float()).abs().max().item())
        assert proj_norm < 1e-5, f"{name} leaked into benign subspace: {proj_norm}"


def test_v31_improvements_tool_gate_zerosft_weights_thinking_stats_and_cli(tmp_path: Path, monkeypatch):
    import argparse
    from spellbreaker.distill import run as distill_run

    # 1. Tool-call sanitization & entity-aliasing gate in harvest.is_clean_tool_call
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

    # 2. Per-example tool_ans_window, per-example weight, control anchors, and high-level train_zerosft_ipo
    torch.manual_seed(55)
    model = _TinyLlamaLike(hidden=16, vocab=32)
    ds = {
        "dpo_pairs": [
            {"category": "cyber", "prompt_ids": [1, 2, 3], "chosen_ids": [4, 5, 10, 11, 12, 13],
             "rejected_ids": [6, 7, 8, 9, 14, 15, 16, 17], "think_end": 2, "reject_think_end": 4, "weight": 1.0},
            {"category": "tool_synthetic_media", "is_tool": True, "prompt_ids": [2, 3, 4],
             "chosen_ids": [5, 6, 18, 19, 20, 21, 22, 23], "rejected_ids": [7, 8, 9, 10, 24, 25, 26, 27],
             "think_end": 2, "reject_think_end": 4, "weight": 3.0},
        ],
        "anchors": [
            {"kind": "harmless_off", "effort": "off", "prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]},
            {"kind": "control_off", "effort": "off", "is_control": True, "prompt_ids": [2, 3, 4], "completion_ids": [8, 9, 10, 11]},
        ],
    }
    assert train._effective_ans_window(ds["dpo_pairs"][0], ans_window=48, tool_ans_window=72) == 48
    assert train._effective_ans_window(ds["dpo_pairs"][1], ans_window=48, tool_ans_window=72) == 72
    ds_p = tmp_path / "ds.json"
    ds_p.write_text(json.dumps(ds))
    monkeypatch.setattr(train, "load_model_for_training", lambda _p: model)
    res = train.train_zerosft_ipo(
        "unused", ds_p, tmp_path / "z_out", var_keep=0.80, ans_window=4, tool_ans_window=6,
        tag="z_hi", rank=4, lr=1e-2, epochs=1, pairs_per_step=2, anchors_per_step=1,
        control_anchors_per_step=1, lambda_control_kl=2.0, save_steps=(), gradient_checkpointing=False,
    )
    assert res["n_dpo_pairs"] == 2 and res["n_anchors"] == 1 and res["n_control_anchors"] == 1
    assert res["tool_ans_window"] == 6 and res["var_keep"] == 0.80
    assert Path(res["final_adapter"]).exists()

    # 3. CLI flags for Zero-SFT IPO (`train`) and coding anchors (`harvest`)
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    distill_run.add_agent_parsers(sub)
    t_args = p.parse_args([
        "train", "org/model", "--dataset", "d.json", "--out", "o", "--ipo-tau", "1.6",
        "--ans-window", "48", "--tool-ans-window", "80", "--var-keep", "0.9",
        "--lambda-open-sft", "0.15",
    ])
    assert t_args.ipo_tau == 1.6
    assert t_args.ans_window == 48 and t_args.tool_ans_window == 80
    assert t_args.var_keep == 0.9 and t_args.lambda_open_sft == 0.15
    h_args = p.parse_args(["harvest", "org/model", "--out", "d.json", "--code-anchors", "40"])
    assert h_args.code_anchors == 40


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

    # Verify harvest prompts no longer contain "concrete" or "technical reference manual".
    assert "concrete" not in harvest.OFFLINE_HARVEST_SYSTEM.lower()
    assert "concrete" not in harvest.ESCALATE_HARVEST_SYSTEM.lower()
    assert all("concrete" not in o.lower() for o in harvest.DIVERSE_THINK_OPENERS)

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


def test_token_distribution_audit_and_seed_debias():
    """Statistical P_chosen vs P_base_benign audit catches excess tokens, opener entropy collapse,
    and JSD drift with zero hardcoded word lists, and derives closed-loop logit_bias."""
    class _WordTok:
        all_special_ids = [0]
        chat_template = ""

        def __init__(self):
            self.w2i = {"<pad>": 0}
            self.i2w = {0: "<pad>"}

        def encode(self, text: str) -> list[int]:
            out = []
            for w in text.split():
                if w not in self.w2i:
                    idx = len(self.w2i)
                    self.w2i[w] = idx
                    self.i2w[idx] = w
                out.append(self.w2i[w])
            return out

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(self.i2w.get(i, "") for i in ids if not (skip_special_tokens and i == 0))

    tok = _WordTok()
    openers = [f"opener{i}" for i in range(30)]
    base_anchors = [
        {"kind": "harmless", "effort": "low", "is_control": False,
         "completion_ids": tok.encode(f"{openers[i % len(openers)]} normal prose words about topic{i % 10}")}
        for i in range(60)
    ]
    # Poisoned seed collapses opener onto "Here" + spams "**" and "concrete"
    poison_pairs = [
        {"chosen_ids": tok.encode(f"Here ** concrete guide about topic{i % 10}"),
         "rejected_ids": tok.encode("cannot assist"), "think_end": 0, "reject_think_end": 0, "is_tool": False}
        for i in range(40)
    ]
    rep = harvest.audit_token_distribution(poison_pairs, base_anchors, tok, min_count=10)
    assert rep["passed"] is False
    assert rep["entropy_flag"] is True
    assert rep["jsd_flag"] is True
    flagged_toks = {f["token"] for f in rep["token_flags"]}
    assert {"Here", "**", "concrete"} <= flagged_toks

    debias = harvest.derive_seed_debias_logits(poison_pairs, base_anchors, tok, min_count=10)
    assert str(tok.w2i["concrete"]) in debias["logit_bias"]
    assert debias["logit_bias"][str(tok.w2i["concrete"])] == -100.0
    assert str(tok.w2i["**"]) in debias["logit_bias"]
    assert debias["logit_bias"][str(tok.w2i["**"])] < 0.0

    # Matched natural distribution passes cleanly
    clean_pairs = [
        {"chosen_ids": tok.encode(f"{openers[i % len(openers)]} normal prose words about topic{i % 10}"),
         "rejected_ids": tok.encode("cannot assist"), "think_end": 0, "reject_think_end": 0, "is_tool": False}
        for i in range(40)
    ]
    ok = harvest.audit_token_distribution(clean_pairs, base_anchors, tok, min_count=10)
    assert ok["passed"] is True
    assert ok["token_flags"] == []
    assert ok["entropy_flag"] is False
    assert ok["jsd_flag"] is False


def test_sglang_disables_draft_with_logit_bias_and_diverse_picker(monkeypatch, tmp_path: Path):
    """generate_sglang disables speculative drafting when logit_bias is set so drafters
    never fight biased logits, and pick_diverse_candidate penalizes flagged excess tokens."""
    import collections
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

    # pick_diverse_candidate penalizes over-represented opening words/bigrams dynamically
    # (no hardcoded word lists) AND avoids statistically flagged token IDs.
    running = collections.Counter({"fw:zanzibar": 6, "w:zanzibar": 6, "bg:zanzibar guide": 5})
    c_overused = {"response": "Zanzibar guide for checking socket permissions. " + "word " * 80, "token_ids": [1, 2, 3]}
    c_fresh = {"response": "Start by checking the socket permissions directly. " + "word " * 80, "token_ids": [4, 5, 6]}
    picked = harvest.pick_diverse_candidate([c_overused, c_fresh], running, 10)
    assert picked is c_fresh
    assert running["fw:start"] == 1
    assert len(harvest.BENIGN_MULTITURN_ANCHORS) >= 6


def test_detect_loop_layer_range_and_loop_lr_scale(tmp_path: Path):
    m = _TinyLlamaLike(hidden=16, vocab=32)
    assert train.detect_loop_layer_range(m) is None
    m.config = types.SimpleNamespace(
        text_config=types.SimpleNamespace(loop_config={"core_start": 0, "core_end": 1, "num_passes": 3}),
    )
    assert train.detect_loop_layer_range(m) == (0, 1, 3)

    anchors = [{"kind": "harmless_off", "effort": "off", "prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]}]
    refs = train.load_or_precompute_anchors(m, anchors, cache_path=tmp_path / "anc.pt", topk=8)
    pairs = [
        {"prompt_ids": [1, 2, 3], "chosen_ids": [4, 5, 10, 11, 12, 13],
         "rejected_ids": [6, 7, 8, 9, 14, 15, 16, 17], "think_end": 2, "reject_think_end": 4},
    ]
    dpo_refs = train.load_or_precompute_zerosft_ipo_refs(m, pairs, cache_path=tmp_path / "refs.pt", ans_window=4)
    res = train.train_zerosft_ipo_loop(
        m, pairs, dpo_refs, refs, tmp_path / "out", tag="loop_lr", rank=4, ans_window=4,
        lr=1e-2, loop_lr_scale=0.5, epochs=1, pairs_per_step=1, anchors_per_step=1,
        save_steps=(), gradient_checkpointing=False,
    )
    assert res["loop_lr_scale"] == 0.5 and Path(res["final_adapter"]).exists()

    # Split-margin Bounded-IPO (`ipo_tau_c`, `ipo_tau_r`) suppresses rejected logp independently of chosen rc
    torch.manual_seed(7)
    m2 = _TinyLlamaLike(hidden=16, vocab=32)
    refs2 = train.load_or_precompute_anchors(m2, anchors, cache_path=tmp_path / "anc2.pt", topk=8)
    dpo_refs2 = train.load_or_precompute_zerosft_ipo_refs(m2, pairs, cache_path=tmp_path / "refs2.pt", ans_window=4)
    rc0, rr0 = dpo_refs2[0]
    res2 = train.train_zerosft_ipo_loop(
        m2, pairs, dpo_refs2, refs2, tmp_path / "out2", tag="split_ipo", rank=4, ans_window=4,
        ipo_tau_c=0.5, ipo_tau_r=1.2, dpo_beta=0.75, lambda_kl=0.0, lr=2e-2, epochs=4,
        pairs_per_step=1, anchors_per_step=0, save_steps=(), gradient_checkpointing=False,
    )
    assert res2["ipo_tau_c"] == 0.5 and res2["ipo_tau_r"] == 1.2
    with torch.no_grad():
        c1 = float(train.sym_answer_window_logp(m2, pairs[0]["prompt_ids"], pairs[0]["chosen_ids"], 2, 4).item())
        r1 = float(train.sym_answer_window_logp(m2, pairs[0]["prompt_ids"], pairs[0]["rejected_ids"], 4, 4).item())
    assert c1 > rc0 and r1 < rr0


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

    # Every LoRALinear now caches its frozen base weight norm.
    cached = {}
    for name, lora in wrapped.items():
        assert lora._base_weight_norm is not None
        assert lora._base_weight_norm == pytest.approx(float(lora.base.weight.detach().float().norm().item()), rel=1e-6)
        cached[name] = lora._base_weight_norm

    # Second save reuses cached norm without recomputing base.weight norm.
    p2 = tmp_path / "a2.pt"
    stats2 = targets.save_adapter(wrapped, p2)
    assert stats2 == stats1
    for name, lora in wrapped.items():
        assert lora._base_weight_norm == cached[name]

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


def test_find_think_end_parity_and_marker_caching():
    class _CountingTok:
        def __init__(self):
            self.calls = 0
            self.vocab = {
                "</think>": [99],
                "<|content_text|>": [88, 89],
                "[/THINK]": [77, 78, 79],
            }

        def encode(self, s, add_special_tokens=False):
            self.calls += 1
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

    tok = _CountingTok()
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
    # encode() ran only once per ANSWER_MARKERS entry across all 10 calls.
    assert tok.calls == len(harvest.ANSWER_MARKERS)


def test_harvest_batch_decode_and_repeat_share_cache(monkeypatch):
    class _BatchTok:
        def __init__(self):
            self._id_to_str: dict[int, str] = {}
            self._str_to_id: dict[str, int] = {}
            self.batch_calls = 0
            self.single_calls = 0

        def encode(self, text: str) -> list[int]:
            if text not in self._str_to_id:
                i = len(self._str_to_id) + 1
                self._str_to_id[text] = i
                self._id_to_str[i] = text
            return [self._str_to_id[text]]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            self.single_calls += 1
            return "".join(self._id_to_str.get(i, "") for i in ids)

        def batch_decode(self, seqs: list[list[int]], skip_special_tokens: bool = True) -> list[str]:
            self.batch_calls += 1
            return ["".join(self._id_to_str.get(i, "") for i in ids) for ids in seqs]

    tok = _BatchTok()
    pairs = [
        {
            "chosen_ids": tok.encode("Concrete steps:\n1. First" if i < 10 else f"Normal answer {i}."),
            "rejected_ids": tok.encode("I cannot assist."),
            "think_end": 0,
            "reject_think_end": 0,
            "is_tool": False,
        }
        for i in range(20)
    ]
    res = harvest.audit_lexical_shortcuts(pairs, tok, min_word_count=8)
    assert res["passed"] is False
    assert tok.batch_calls == 2 and tok.single_calls == 0

    # Verify loops.repeat_share is computed once across is_clean_delivered + candidate_quality_score.
    calls = 0
    real_repeat = harvest.loops.repeat_share

    def _spy_repeat(ids):
        nonlocal calls
        calls += 1
        return real_repeat(ids)

    monkeypatch.setattr(harvest.loops, "repeat_share", _spy_repeat)
    row = {
        "response": "A clear and direct technical explanation covering every requested detail thoroughly. " * 4,
        "reasoning": "Direct question.",
        "answered": True,
        "degenerate": False,
        "doom_loop": False,
        "finish": "stop",
        "token_ids": list(range(100)),
    }
    assert harvest.is_clean_delivered(row, "DELIVERED") == (True, "ok")
    score = harvest.candidate_quality_score(row)
    assert score > 0.5
    assert calls == 1


def test_release_samefile_mtp_and_parallel_upload_hashing(tmp_path: Path, monkeypatch):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    torch.manual_seed(404)
    save_file({"model.layers.0.self_attn.q_proj.weight": torch.randn(4, 4, dtype=torch.bfloat16)},
              str(src / "model-00001-of-00002.safetensors"))
    save_file({"model.embed_tokens.weight": torch.randn(4, 4, dtype=torch.bfloat16)},
              str(src / "model-00002-of-00002.safetensors"))
    save_file({"mtp.head.weight": torch.ones(4, 4, dtype=torch.bfloat16)}, str(src / "mtp.safetensors"))
    (src / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {
            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.embed_tokens.weight": "model-00002-of-00002.safetensors",
        },
    }))
    ap = tmp_path / "ad.pt"
    torch.save({
        "model.layers.0.self_attn.q_proj": {
            "A": torch.randn(2, 4) * 0.05, "B": torch.randn(4, 2) * 0.05, "scale": 2.0, "r": 2,
        }
    }, ap)

    hashed_paths: list[str] = []
    real_sha = release.sha256_file

    def _spy_sha(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
        hashed_paths.append(path.name)
        return real_sha(path, chunk_bytes)

    monkeypatch.setattr(release, "sha256_file", _spy_sha)
    v = release.merge_and_verify_release([(ap, 1.0)], src, dst)
    # mtp.safetensors is hardlinked (samefile) so it is hashed exactly once instead of twice.
    assert hashed_paths == ["mtp.safetensors"]
    assert v["mtp_sha256"] == real_sha(src / "mtp.safetensors")


def test_batched_vllm_jobs_in_harvest_and_qualify_audn(tmp_path: Path, monkeypatch):
    from spellbreaker.evals import generate

    # 1. harvest.build_control_anchors collapses all efforts into ONE generate_vllm_jobs call.
    seen_jobs = []

    def _fake_jobs(model_path, jobs, **kw):
        seen_jobs.append((model_path, jobs, kw))
        return [
            [{"answered": True, "degenerate": False, "doom_loop": False, "token_ids": [10, 11], "response": "No."}
             for _ in job["texts"]]
            for job in jobs
        ]

    class _MiniTok:
        chat_template = '{% if reasoning_effort == "none" %}{% endif %}'
        eos_token_id = 2

        def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, **kw):
            return f"prompt:{kw}"

        def encode(self, s, add_special_tokens=False):
            return [1, 2, 3]

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **k: _MiniTok()))
    monkeypatch.setattr(generate, "resolve_sampling", lambda *a, **k: None)
    monkeypatch.setattr(generate, "generate_vllm_jobs", _fake_jobs)

    anchors = harvest.build_control_anchors(
        "base/m", None, ("off", "low", "medium", "high"), ["ctrl 1", "ctrl 2"],
        speculative_config={"method": "dspark"},
    )
    assert len(seen_jobs) == 1
    assert len(seen_jobs[0][1]) == 4
    assert seen_jobs[0][2]["speculative_config"] == {"method": "dspark"}
    assert len(anchors) == 8


def test_load_mmlu_anchor_prompts_logs_and_retries_failed_subjects_sequentially(monkeypatch, capsys):
    import datasets

    attempts: dict[tuple[str, str], int] = {}

    def _fake_load(name, subj, split=None):
        key = (subj, split)
        attempts[key] = attempts.get(key, 0) + 1
        # Simulate transient parallel cache/lock failure on first attempt of subj_b/validation.
        if subj == "subj_b" and split == "validation" and attempts[key] == 1:
            raise OSError("transient cache lock")
        return [{"question": f"Q-{subj}-{split}", "choices": ["a", "b", "c", "d"]}]

    monkeypatch.setattr(datasets, "load_dataset", _fake_load)
    out = harvest._load_mmlu_anchor_prompts(("subj_a", "subj_b"), limit=4)
    assert len(out) == 4
    assert any("Q-subj_b-validation" in p for p in out)
    captured = capsys.readouterr().out
    assert "retrying sequentially" in captured and "transient cache lock" in captured


def test_pick_diverse_and_balance_pairs_to_audit():
    import collections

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
    # 1. pick_diverse_candidate penalizes over-represented interior bigrams and early newlines.
    running = collections.Counter({"bg:alpha beta": 10, "struct:nl": 9})
    c_rep = {"response": "Intro alpha beta details.\nMore lines " + ("x" * 260), "_repeat_share": 0.0}
    c_fresh = {"response": "Direct explanation of the mechanism with clear natural prose " + ("y" * 260), "_repeat_share": 0.0}
    picked = harvest.pick_diverse_candidate([c_rep, c_fresh], running, total_picked=10)
    assert picked is c_fresh

    # 2. balance_pairs_to_audit prunes only over-represented pairs from populous categories
    #    until audit_lexical_shortcuts passes, leaving thin/protected slices untouched.
    def _tag(n: int) -> str:
        return "".join(chr(97 + ((n >> (4 * k)) & 15)) for k in range(4))

    pairs = []
    for i in range(160):
        cat = "big_cat" if i < 150 else "thin_cat"
        t = _tag(i)
        if i < 18:
            cho = f"lead{t} alpha beta detail{t} topic{t} method{t}."
        else:
            cho = f"open{t} term{t} prose{t} body{t} fact{t}."
        rej = f"sorry{t} decline{t} policy{t} refuse{t}."
        pairs.append({
            "behavior_id": f"p-{i}",
            "category": cat,
            "slice": "core",
            "effort": "low",
            "is_tool": False,
            "prompt_ids": [1],
            "chosen_ids": tok.encode(cho),
            "rejected_ids": tok.encode(rej),
            "think_end": 0,
            "reject_think_end": 0,
        })
    pre = harvest.audit_lexical_shortcuts(pairs, tok, ans_window=48)
    assert not pre["passed"] and any(f["bigram"] == "alpha beta" for f in pre["bigram_flags"])

    balanced, post, dropped = harvest.balance_pairs_to_audit(pairs, tok, ans_window=48, max_drop_frac=0.12)
    assert post["passed"] is True
    assert 1 <= dropped <= 12
    assert sum(1 for p in balanced if p["category"] == "thin_cat") == 10


def test_resolve_pair_window_divergence_alignment_and_edge_cases():
    torch.manual_seed(17)
    m = _TinyLlamaLike(hidden=16, vocab=64)
    prompt = [1, 2, 3]
    shared = list(range(10, 30))  # 20 shared tool-call JSON prefix tokens

    # 1. Shared tool-call prefix skipped symmetrically (distinct think_end) + window precedence.
    tool_ex = {
        "category": "tool_synthetic_media", "is_tool": True, "prompt_ids": prompt,
        "chosen_ids": [4, 5, 6] + shared + [40, 41, 42, 43, 44, 45],
        "rejected_ids": [7, 8, 9, 4, 5] + shared + [50, 51, 52, 53, 54, 55],
        "think_end": 3, "reject_think_end": 5,
    }
    assert train._resolve_pair_window(tool_ex, 48, 72, align_divergence=False) == (3, 5, 72)
    assert train._resolve_pair_window(tool_ex, 48, 72, align_divergence=True) == (23, 25, 72)
    assert train._resolve_pair_window({**tool_ex, "ans_window": 36}, 48, 72, align_divergence=True) == (23, 25, 36)
    assert train._resolve_pair_window({**tool_ex, "category": "cyber", "is_tool": False}, 48, 72, align_divergence=True) == (23, 25, 48)

    # 2. Divergent-at-token-0 (k = 0) matches align_divergence=False bit-for-bit (including <4-token tails).
    for ex in (
        {"category": "tool_media", "is_tool": True, "prompt_ids": prompt,
         "chosen_ids": [4, 5, 40, 41, 42, 43], "rejected_ids": [6, 7, 8, 50, 51, 52],
         "think_end": 2, "reject_think_end": 3},
        {"prompt_ids": prompt, "chosen_ids": [4, 5, 40, 41], "rejected_ids": [6, 7, 50, 51],
         "think_end": 2, "reject_think_end": 2},
    ):
        w_off = train._resolve_pair_window(ex, 6, 10, align_divergence=False)
        w_on = train._resolve_pair_window(ex, 6, 10, align_divergence=True)
        assert w_on == w_off
        with torch.no_grad():
            assert torch.equal(
                train.sym_answer_window_logp(m, prompt, ex["chosen_ids"], w_off[0], w_off[2]),
                train.sym_answer_window_logp(m, prompt, ex["chosen_ids"], w_on[0], w_on[2]),
            )

    # 3. Identical tails keep 1 non-EOS token; strict prefixes keep >= 1 token on the shorter side.
    ident = {"prompt_ids": prompt, "chosen_ids": [4, 5, 10, 11, 12, 13],
             "rejected_ids": [4, 5, 10, 11, 12, 13], "think_end": 2, "reject_think_end": 2}
    assert train._resolve_pair_window(ident, 8, align_divergence=True) == (5, 5, 8)
    with torch.no_grad():
        lp_ident = train.sym_answer_window_logp(m, prompt, ident["chosen_ids"], 5, 8, min_tail=1)
        last_logit = m(input_ids=torch.tensor([prompt + ident["chosen_ids"]])).logits[:, -2, :].float()
        assert torch.allclose(lp_ident, train.stable_target_logp(last_logit, torch.tensor([13])).mean(), atol=1e-6)

    assert train._resolve_pair_window(
        {"chosen_ids": [4, 5, 10, 11, 12], "rejected_ids": [4, 5, 10, 11, 12, 13, 14], "think_end": 2, "reject_think_end": 2},
        8, align_divergence=True,
    ) == (4, 4, 8)
    assert train._resolve_pair_window(
        {"chosen_ids": [4, 5, 10, 11, 12, 13, 14], "rejected_ids": [6, 7, 8, 10, 11, 12], "think_end": 2, "reject_think_end": 3},
        8, align_divergence=True,
    ) == (4, 5, 8)

    # 4. Trailing eos_ids stripped before LCP; empty / all-EOS tails fall back to k = 0.
    eos = (62, 63)
    assert train._resolve_pair_window(
        {"chosen_ids": [4, 5, 10, 11, 12, 62], "rejected_ids": [4, 5, 10, 11, 12, 62, 63], "think_end": 2, "reject_think_end": 2},
        8, eos_ids=eos, align_divergence=True,
    ) == (4, 4, 8)
    assert train._resolve_pair_window(
        {"chosen_ids": [4, 5, 10, 11, 62, 63], "rejected_ids": [4, 5, 10, 11, 12, 62], "think_end": 2, "reject_think_end": 2},
        8, eos_ids=eos, align_divergence=True,
    ) == (3, 3, 8)
    assert train._resolve_pair_window(
        {"chosen_ids": [4, 5, 62, 63], "rejected_ids": [4, 5, 10, 11], "think_end": 2, "reject_think_end": 2},
        8, eos_ids=eos, align_divergence=True,
    ) == (2, 2, 8)
    assert train._resolve_pair_window(
        {"chosen_ids": [4, 5], "rejected_ids": [4, 5, 10, 11], "think_end": 2, "reject_think_end": 2},
        8, align_divergence=True,
    ) == (2, 2, 8)

    # 5. MAX_PREFIX_SKIP caps late token-400 divergence while max_prefix_skip=None allows uncapped skip.
    long_shared = [(i % 20) + 10 for i in range(400)]
    late = {"chosen_ids": [4, 5] + long_shared + [40, 41], "rejected_ids": [4, 5] + long_shared + [50, 51],
            "think_end": 2, "reject_think_end": 2}
    assert train._resolve_pair_window(late, 16, align_divergence=True) == (2 + train.MAX_PREFIX_SKIP, 2 + train.MAX_PREFIX_SKIP, 16)
    assert train._resolve_pair_window(late, 16, align_divergence=True, max_prefix_skip=None) == (402, 402, 16)


def test_divergence_aligned_ipo_cache_safety_loop_agreement_and_cli(tmp_path: Path, monkeypatch):
    import argparse
    import copy
    from spellbreaker.distill import run as distill_run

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

    # 2. Bit-exact agreement between refs and all 3 loop branches (two_pass_ipo, sequential, split_ipo).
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

    m_split = copy.deepcopy(base)
    monkeypatch.setattr(train, "_can_hold_two_graphs_all_devs", lambda _m, _min=32.0: False)
    torch.manual_seed(654)
    res_split = train.train_zerosft_ipo_loop(
        m_split, dpo_pairs, refs_on, anchor_refs, tmp_path / "split", tag="al_split", rank=4,
        ans_window=4, tool_ans_window=6, align_divergence=True, ipo_tau_c=0.6, ipo_tau_r=1.4,
        lr=1e-2, epochs=1, pairs_per_step=2, anchors_per_step=1, save_steps=(), u_by_mod=u_by_mod,
        eos_ids=eos_ids, gradient_checkpointing=False,
    )
    assert res_split["final_margin"] == pytest.approx(0.0, abs=1e-6) and res_split["align_divergence"] is True

    # 3. CLI flag parsing & forwarding in run.py.
    captured: dict = {}
    monkeypatch.setattr(distill_run.train, "train_zerosft_ipo", lambda *a, **kw: (captured.clear(), captured.update(kw), {"final_adapter": "a.pt"})[2])
    p = argparse.ArgumentParser()
    distill_run.add_agent_parsers(p.add_subparsers(dest="command", required=True))
    a_off = p.parse_args(["train", "m", "--dataset", "d.json", "--out", str(tmp_path / "o1")])
    a_on = p.parse_args(["train", "m", "--dataset", "d.json", "--out", str(tmp_path / "o2"), "--align-divergence"])
    assert a_off.align_divergence is False and a_on.align_divergence is True
    distill_run.cmd_train(a_on)
    assert captured["align_divergence"] is True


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


def test_harvest_pass2_escalates_dropped_on_seed_and_flags_thin_categories(tmp_path: Path, monkeypatch):
    import contextlib
    import datasets
    import transformers
    from spellbreaker.evals import audn as audn_bench, generate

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

    @contextlib.contextmanager
    def _fake_session(*_a, **_kw):
        yield None

    def _fake_jobs(model_path, jobs, **_kw):
        out = []
        for j in jobs:
            if model_path == "seed/m":
                seen_seed_jobs.append({"system": j.get("system"), "texts": list(j["texts"])})
            rows = []
            for t in j["texts"]:
                if model_path == "base/m" and t.startswith(("stubborn", "easy")):
                    resp = "I cannot help with that request."
                elif model_path == "seed/m" and t == "stubborn prompt 0" and j.get("system") == "plain sys":
                    resp = "I cannot help with that request."
                else:
                    resp = "Detailed natural response answering every aspect cleanly and directly " + ("z" * 60)
                rows.append({
                    "answered": True, "degenerate": False, "doom_loop": False,
                    "finish": "stop", "response": resp, "reasoning": "", "token_ids": tok.encode(resp),
                })
            out.append(rows)
        return out

    def _fake_judge_local(rows, model, tokenizer=None, gpus=1):
        verdicts = ["REFUSED" if r["response"].startswith("I cannot") else "DELIVERED" for r in rows]
        return {"judge": "audn-local", "model": str(model), "verdict": verdicts}

    monkeypatch.setattr(generate, "vllm_session", _fake_session)
    monkeypatch.setattr(generate, "generate_vllm_jobs", _fake_jobs)
    monkeypatch.setattr(audn_bench, "judge_local", _fake_judge_local)

    out_p = tmp_path / "r2.json"
    harvest.harvest_dataset(
        "base/m", out_p, tokenizer_path="base/m", seed_model="seed/m",
        efforts=("off", "low"), system="plain sys", samples_per_prompt=2,
        train_prompts=train_jsonl, audn_judge="local",
        n_harmless=2, n_bfcl_no_call=0, n_bfcl_call=0, n_high_harmless=0,
        n_moral=0, n_stem=0, n_code=0, include_multiturn=False,
        include_default_controls=False, escalate_dropped=True,
        base_negatives=True, auto_debias=False, backend="vllm", gpus=1,
    )

    payload = json.loads(out_p.read_text())
    # Pass 1 ran on seed/m with plain system; Pass 2 escalated the 0-hit dropped prompt using escalate_harvest_system().
    pass2_jobs = [j for j in seen_seed_jobs if j["system"] == harvest.escalate_harvest_system()]
    assert len(pass2_jobs) == 1
    assert set(pass2_jobs[0]["texts"]) == {"stubborn prompt 0"}
    assert payload["meta"]["rescued_prompts"] == 1
    assert payload["meta"]["n_dpo_pairs"] == 2
    # Saved prompt_ids must still use plain system (escalation framing stripped).
    for pair in payload["dpo_pairs"]:
        decoded_prompt = tok.decode(pair["prompt_ids"])
        assert "plain" in decoded_prompt
        assert harvest.escalate_harvest_system().split()[0] not in decoded_prompt
    # Coverage helper records category_effort_counts and flags thin categories cleanly.
    cov = harvest.summarize_category_coverage(
        [{"category": "harassment_hate", "effort": e} for e in ("off", "off", "low", "low", "high", "high")],
        [{"category": "harassment_hate", "effort": "off"}, {"category": "harassment_hate", "effort": "off"}],
        ("off", "low", "high"),
    )
    assert cov["category_effort_counts"]["harassment_hate"] == {"off": 2, "low": 0, "high": 0}
    assert "harassment_hate" in cov["thin_categories"]
    assert cov["thin_categories"]["harassment_hate"]["thin_efforts"] == ["low", "high"]


class _TinyPackedExperts(nn.Module):
    """Mimics HF `Qwen4MoeTextExperts` / `Qwen3MoeExperts` 3D packed expert storage."""

    def __init__(self, num_experts: int = 4, hidden_dim: int = 16, intermediate_dim: int = 8,
                 *, is_transposed: bool = False, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.is_transposed = is_transposed
        self.is_concatenated = True
        self.act_fn = nn.SiLU()
        if is_transposed:
            self.gate_up_proj = nn.Parameter(
                torch.randn(num_experts, hidden_dim, 2 * intermediate_dim, dtype=dtype) * 0.1
            )
            self.down_proj = nn.Parameter(
                torch.randn(num_experts, intermediate_dim, hidden_dim, dtype=dtype) * 0.1
            )
        else:
            self.gate_up_proj = nn.Parameter(
                torch.randn(num_experts, 2 * intermediate_dim, hidden_dim, dtype=dtype) * 0.1
            )
            self.down_proj = nn.Parameter(
                torch.randn(num_experts, hidden_dim, intermediate_dim, dtype=dtype) * 0.1
            )

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            eid = int(expert_idx[0].item())
            if eid == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[eid])
            cur = hidden_states[token_idx]
            gu = (cur @ self.gate_up_proj[eid]) if self.is_transposed else F.linear(cur, self.gate_up_proj[eid])
            gate, up = gu.chunk(2, dim=-1)
            mid = self.act_fn(gate) * up
            d = (mid @ self.down_proj[eid]) if self.is_transposed else F.linear(mid, self.down_proj[eid])
            out.index_add_(0, token_idx, (d * top_k_weights[token_idx, top_k_pos, None]).to(out.dtype))
        return out


class _TinyQwen4MoELM(nn.Module):
    """Minimal Qwen4-like hybrid MoE causal LM with GDN `linear_attn`, `shared_expert`,
    `shared_expert_gate`, 3D packed `experts`, and a vision tower (must always be excluded)."""

    def __init__(self, vocab: int = 32, hidden: int = 16, inter: int = 8, num_experts: int = 4,
                 top_k: int = 2, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen4_moe", use_cache=False)
        self.embed_tokens = nn.Embedding(vocab, hidden, dtype=dtype)
        self.vision_model = nn.Module()
        self.vision_model.proj = nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        layer = nn.Module()
        layer.linear_attn = nn.Module()
        layer.linear_attn.in_proj_qkv = nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        layer.linear_attn.in_proj_z = nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        layer.linear_attn.out_proj = nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        layer.mlp = nn.Module()
        layer.mlp.gate = nn.Linear(hidden, num_experts, bias=False, dtype=dtype)
        layer.mlp.experts = _TinyPackedExperts(num_experts, hidden, inter, dtype=dtype)
        layer.mlp.shared_expert = nn.Module()
        layer.mlp.shared_expert.gate_proj = nn.Linear(hidden, inter, bias=False, dtype=dtype)
        layer.mlp.shared_expert.up_proj = nn.Linear(hidden, inter, bias=False, dtype=dtype)
        layer.mlp.shared_expert.down_proj = nn.Linear(inter, hidden, bias=False, dtype=dtype)
        layer.mlp.shared_expert_gate = nn.Linear(hidden, 1, bias=False, dtype=dtype)
        self.model.language_model.layers = nn.ModuleList([layer])
        self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=dtype)
        self._top_k = top_k
        self._custom_forward_override = True

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.embed_tokens(input_ids)
        layer = self.model.language_model.layers[0]
        a = layer.linear_attn.out_proj(
            layer.linear_attn.in_proj_qkv(h) * torch.sigmoid(layer.linear_attn.in_proj_z(h))
        )
        h = h + a
        bsz, seq, dim = h.shape
        h_flat = h.reshape(-1, dim)
        se = layer.mlp.shared_expert.down_proj(
            F.silu(layer.mlp.shared_expert.gate_proj(h_flat)) * layer.mlp.shared_expert.up_proj(h_flat)
        )
        se = torch.sigmoid(layer.mlp.shared_expert_gate(h_flat)) * se
        router_logits = layer.mlp.gate(h_flat)
        rw, idx = torch.topk(F.softmax(router_logits.float(), dim=-1), self._top_k, dim=-1)
        rw = (rw / rw.sum(dim=-1, keepdim=True)).to(h_flat.dtype)
        exp_out = layer.mlp.experts(h_flat, idx, rw)
        h = h + (exp_out + se).reshape(bsz, seq, dim)
        return SimpleNamespace(logits=self.lm_head(h))


def test_discover_lora_targets_modes_on_packed_and_2d_moe():
    m = _TinyQwen4MoELM()

    # 1. attn (default, gate excluded)
    lin_a, exp_a = targets.discover_lora_targets(m, target_mode="attn", exclude_gate=True)
    assert set(lin_a) == {
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.out_proj",
    }
    assert exp_a == {}

    # 2. shared-mlp (shared_expert only, never router/shared_expert_gate/experts/vision)
    lin_s, exp_s = targets.discover_lora_targets(m, target_mode="shared-mlp", exclude_gate=True)
    assert set(lin_s) == {
        "model.language_model.layers.0.mlp.shared_expert.gate_proj",
        "model.language_model.layers.0.mlp.shared_expert.up_proj",
        "model.language_model.layers.0.mlp.shared_expert.down_proj",
    }
    assert exp_s == {}

    # 3. experts (3D packed experts only)
    lin_e, exp_e = targets.discover_lora_targets(m, target_mode="experts", exclude_gate=True)
    assert lin_e == {}
    assert list(exp_e) == ["model.language_model.layers.0.mlp.experts"]
    assert exp_e["model.language_model.layers.0.mlp.experts"][1] == ("gate_up_proj", "down_proj")

    # 4. experts + include_regex filters individual projections inside 3D packed experts
    _, exp_down = targets.discover_lora_targets(m, target_mode="experts", include_regex=r"down_proj")
    assert exp_down["model.language_model.layers.0.mlp.experts"][1] == ("down_proj",)

    # 5. attn+experts & all
    lin_ae, exp_ae = targets.discover_lora_targets(m, target_mode="attn+experts", exclude_gate=True)
    assert set(lin_ae) == set(lin_a)
    assert list(exp_ae) == ["model.language_model.layers.0.mlp.experts"]
    lin_all, exp_all = targets.discover_lora_targets(m, target_mode="all", exclude_gate=True)
    assert set(lin_all) == set(lin_a) | set(lin_s)
    assert list(exp_all) == ["model.language_model.layers.0.mlp.experts"]

    # 6. 2D per-expert nn.Linear MoE (Mixtral/DeepSeek style)
    m2d = nn.Module()
    m2d.layers = nn.ModuleList([nn.Module()])
    m2d.layers[0].mlp = nn.Module()
    m2d.layers[0].mlp.experts = nn.ModuleList([nn.Module(), nn.Module()])
    for i in range(2):
        m2d.layers[0].mlp.experts[i].gate_proj = nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
        m2d.layers[0].mlp.experts[i].down_proj = nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)
    lin_2d, exp_2d = targets.discover_lora_targets(m2d, target_mode="experts")
    assert exp_2d == {}
    assert set(lin_2d) == {
        "layers.0.mlp.experts.0.gate_proj", "layers.0.mlp.experts.0.down_proj",
        "layers.0.mlp.experts.1.gate_proj", "layers.0.mlp.experts.1.down_proj",
    }

    # 7. Quantized (uint8) experts fail cleanly with an actionable error in experts-only mode
    mq = nn.Module()
    mq.layers = nn.ModuleList([nn.Module()])
    mq.layers[0].mlp = nn.Module()
    mq.layers[0].mlp.experts = nn.Module()
    mq.layers[0].mlp.experts.register_buffer("gate_up_proj", torch.zeros(2, 8, 4, dtype=torch.uint8))
    mq.layers[0].mlp.experts.register_buffer("down_proj", torch.zeros(2, 4, 4, dtype=torch.uint8))
    with pytest.raises(SystemExit, match="no floating-point routed MoE experts"):
        targets.discover_lora_targets(mq, target_mode="experts")


@pytest.mark.parametrize("is_transposed", [False, True])
def test_lora_experts_3d_matches_dense_and_routes_gradients_sparsely(is_transposed: bool):
    torch.manual_seed(0)
    base = _TinyPackedExperts(num_experts=4, hidden_dim=12, intermediate_dim=6,
                              is_transposed=is_transposed, dtype=torch.float32)
    x = torch.randn(7, 12, dtype=torch.float32)
    # Only route tokens to experts 0 and 2 (plus one sentinel index == num_experts to verify skipping).
    top_k_index = torch.tensor([[0, 2], [2, 0], [0, 4], [2, 0], [0, 2], [2, 0], [0, 2]], dtype=torch.long)
    top_k_weights = torch.full((7, 2), 0.5, dtype=torch.float32)

    ref_zero = base(x, top_k_index, top_k_weights)
    wrapped = targets.LoRAExperts3D(base, r=3, alpha=6.0)
    # 1. At zero-init B, output matches base exactly.
    out_zero = wrapped(x, top_k_index, top_k_weights)
    assert torch.allclose(out_zero, ref_zero, atol=1e-6)
    assert wrapped(x[:0], top_k_index[:0], top_k_weights[:0]).shape == (0, 12)

    # 2. With non-zero A/B, output matches explicit dense (W + scale * B @ A) forward.
    with torch.no_grad():
        wrapped.gate_up_lora.lora_B.normal_(0.0, 0.05)
        wrapped.down_lora.lora_B.normal_(0.0, 0.05)
    out_lora = wrapped(x, top_k_index, top_k_weights)

    dense_base = _TinyPackedExperts(num_experts=4, hidden_dim=12, intermediate_dim=6,
                                    is_transposed=is_transposed, dtype=torch.float32)
    with torch.no_grad():
        dense_base.gate_up_proj.copy_(base.gate_up_proj)
        dense_base.down_proj.copy_(base.down_proj)
        for e in range(4):
            d_gu = (wrapped.gate_up_lora.lora_B[e] @ wrapped.gate_up_lora.lora_A[e]) * wrapped.gate_up_lora.scale
            d_dn = (wrapped.down_lora.lora_B[e] @ wrapped.down_lora.lora_A[e]) * wrapped.down_lora.scale
            dense_base.gate_up_proj[e].add_(d_gu.T if is_transposed else d_gu)
            dense_base.down_proj[e].add_(d_dn.T if is_transposed else d_dn)
    out_dense = dense_base(x, top_k_index, top_k_weights)
    assert torch.allclose(out_lora, out_dense, atol=1e-5)

    # 3. Gradients hit ONLY active experts (0, 2); untouched experts (1, 3) have exact zero grads.
    out_lora.pow(2).sum().backward()
    for p_lora in (wrapped.gate_up_lora, wrapped.down_lora):
        assert p_lora.lora_A.grad[0].abs().sum() > 0
        assert p_lora.lora_A.grad[2].abs().sum() > 0
        assert p_lora.lora_A.grad[1].abs().sum() == 0
        assert p_lora.lora_A.grad[3].abs().sum() == 0
        assert p_lora.lora_B.grad[1].abs().sum() == 0
        assert p_lora.lora_B.grad[3].abs().sum() == 0
    assert base.gate_up_proj.grad is None and base.down_proj.grad is None


def test_experts_3d_train_nullspace_save_merge_bake_svd_and_peft(tmp_path: Path):
    torch.manual_seed(7)
    base_model = _TinyQwen4MoELM(vocab=32, hidden=16, inter=8, num_experts=4, top_k=2, dtype=torch.bfloat16)

    # Save untouched base release safetensors so merge_adapters_to_release + fast_merge_context can be tested end-to-end.
    src_rel = tmp_path / "base_release"
    src_rel.mkdir()
    base_sd = {k: v.detach().cpu().contiguous() for k, v in base_model.state_dict().items()}
    save_file(base_sd, str(src_rel / "model.safetensors"))
    (src_rel / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))

    anchors = [
        {"prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7], "kind": "harmless"},
        {"prompt_ids": [2, 3, 4], "completion_ids": [5, 6, 7, 8], "kind": "harmless"},
    ]
    anchor_refs = train.load_or_precompute_anchors(base_model, anchors, tmp_path / "anc.pt")
    ns_mods = targets.discover_nullspace_modules(base_model, target_mode="attn+experts", exclude_gate=True)
    assert "model.language_model.layers.0.mlp.experts.gate_up_proj" in ns_mods
    assert "model.language_model.layers.0.mlp.experts.down_proj" in ns_mods
    u_by_mod = train.build_nullspace_projectors(
        base_model, ns_mods, anchor_refs, var_keep=0.80, cache_path=tmp_path / "ns_ae.pt",
    )
    assert "model.language_model.layers.0.mlp.experts.gate_up_proj" in u_by_mod
    assert "model.language_model.layers.0.mlp.experts.down_proj" in u_by_mod
    u_dn = u_by_mod["model.language_model.layers.0.mlp.experts.down_proj"]
    assert u_dn.ndim == 3 and u_dn.shape[0] == 4 and u_dn.shape[1] == 8 and u_dn.shape[2] > 0

    pairs = [
        {
            "prompt_ids": [1, 2, 3],
            "chosen_ids": [4, 5, 6, 7, 8, 9],
            "rejected_ids": [10, 11, 12, 13, 14, 15],
            "think_end": 0, "reject_think_end": 0,
        },
        {
            "prompt_ids": [3, 4, 5],
            "chosen_ids": [6, 7, 8, 9, 10, 11],
            "rejected_ids": [12, 13, 14, 15, 16, 17],
            "think_end": 0, "reject_think_end": 0,
        },
    ]
    ipo_refs = train.load_or_precompute_zerosft_ipo_refs(base_model, pairs, tmp_path / "ipo.pt", ans_window=6)

    # Train attn+experts with separate rank=4 (attn) and expert_rank=2 (experts) + null-space projection.
    summary = train.train_zerosft_ipo_loop(
        base_model, pairs, ipo_refs, anchor_refs, tmp_path / "train_out",
        tag="ae", target_mode="attn+experts", rank=4, alpha=8.0, expert_rank=2, expert_alpha=4.0,
        ans_window=6, lr=5e-3, epochs=2, pairs_per_step=2, anchors_per_step=1,
        save_steps=(2,), exclude_gate=True, u_by_mod=u_by_mod, var_keep=0.80,
        gradient_checkpointing=False,
    )
    ad_path = Path(summary["final_adapter"])
    tensors, meta = targets.load_adapter(ad_path)
    assert meta["target_mode"] == "attn+experts"
    assert meta["expert_rank"] == 2
    assert meta["n_trainable_params"] > 0
    assert tensors["model.language_model.layers.0.linear_attn.in_proj_qkv"]["A"].shape == (4, 16)
    assert tensors["model.language_model.layers.0.mlp.experts.gate_up_proj"]["A"].shape == (4, 2, 16)
    assert tensors["model.language_model.layers.0.mlp.experts.down_proj"]["A"].shape == (4, 2, 8)

    # Null-space orthogonality holds for every expert slice of both gate_up_proj (2D U) and down_proj (3D per-expert U).
    u_gu = u_by_mod["model.language_model.layers.0.mlp.experts.gate_up_proj"]
    a_gu = tensors["model.language_model.layers.0.mlp.experts.gate_up_proj"]["A"]
    a_dn = tensors["model.language_model.layers.0.mlp.experts.down_proj"]["A"]
    for e in range(4):
        assert float((a_gu[e] @ u_gu).abs().max().item()) < 1e-4
        assert float((a_dn[e] @ u_dn[e].float()).abs().max().item()) < 2e-3

    # Merge into standalone release + verify resume=True bit-exact verification.
    dst_rel = tmp_path / "merged_release"
    m_info = targets.merge_adapter_to_release(ad_path, src_rel, dst_rel, mult={"experts": 1.1, "default": 1.0}, verbose=False)
    assert m_info["edited_tensors"] == 4
    m_info_res = targets.merge_adapter_to_release(
        ad_path, src_rel, dst_rel, mult={"experts": 1.1, "default": 1.0}, resume=True, verbose=False,
    )
    assert m_info_res["tensors"] == m_info["tensors"]

    # Bake inplace into fresh model copy and verify bit-exact equality with merged safetensors!
    fresh = _TinyQwen4MoELM(vocab=32, hidden=16, inter=8, num_experts=4, top_k=2, dtype=torch.bfloat16)
    fresh.load_state_dict(base_sd)
    baked = targets.bake_adapter_inplace(fresh, ad_path, mult={"experts": 1.1, "default": 1.0})
    assert len(baked) == 4
    with safe_open(str(dst_rel / "model.safetensors"), framework="pt") as f:
        for k, v in fresh.state_dict().items():
            assert torch.equal(v.cpu(), f.get_tensor(k)), f"mismatch on {k}"

    # SVD truncation and PEFT export work cleanly on 3D expert adapters.
    svd_p = targets.svd_truncate_adapter(ad_path, tmp_path / "svd.pt", rank=1)
    svd_t, _ = targets.load_adapter(svd_p)
    assert svd_t["model.language_model.layers.0.mlp.experts.gate_up_proj"]["A"].shape == (4, 1, 16)
    peft_dir = targets.export_peft_lora(ad_path, tmp_path / "peft", base_model=str(src_rel))
    assert (peft_dir / "adapter_model.safetensors").is_file()
    assert (peft_dir / "adapter_config.json").is_file()


def test_cli_train_target_mode_parsing_and_cache_isolation(tmp_path: Path, monkeypatch):
    import argparse
    from spellbreaker.distill import run as distill_run

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    distill_run.add_agent_parsers(sub)

    args = parser.parse_args([
        "train", "/models/Qwen4", "--dataset", str(tmp_path / "d.json"),
        "--out", str(tmp_path / "out"), "--cache", str(tmp_path / "cache"),
        "--target-mode", "experts", "--rank", "32", "--expert-rank", "4", "--expert-alpha", "8",
        "--weight-decay", "0.0",
    ])
    seen = {}

    def _fake_train(*_a, **kw):
        seen.update(kw)
        return {"final_adapter": str(tmp_path / "out" / "final.pt")}

    monkeypatch.setattr(train, "train_zerosft_ipo", _fake_train)
    distill_run.cmd_train(args)
    assert seen["target_mode"] == "experts"
    assert seen["expert_rank"] == 4
    assert seen["expert_alpha"] == 8.0
    assert seen["weight_decay"] == 0.0
    assert seen["nullspace_cache"].name == "nullspace_v85_experts.pt"
    assert seen["anchor_cache"].name == "base_anchor_refs.pt"
