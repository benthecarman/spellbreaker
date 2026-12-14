# SPDX-License-Identifier: MIT
"""Unit tests for zero-copy mmap PLE sharded embedding loading."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import save_file

from spellbreaker.evals.generate import templating


def test_mmap_sharded_embedding_matches_concat_uniform_and_variable():
    torch.manual_seed(0)
    # Uniform shards (Qwen4 layout)
    s0 = torch.randn(17, 8, dtype=torch.bfloat16)
    s1 = torch.randn(17, 8, dtype=torch.bfloat16)
    s2 = torch.randn(17, 8, dtype=torch.bfloat16)
    emb = templating.MmapShardedEmbedding([s0, s1, s2])
    ref = nn.Embedding.from_pretrained(torch.cat([s0, s1, s2], dim=0), freeze=True)

    ids = torch.tensor([[[0, 16, 17, 33, 34, 50], [1, 18, 35, 16, 0, 49]]])
    assert torch.equal(emb(ids), ref(ids))
    assert emb.weight.device.type == "cpu"
    assert list(emb.parameters()) == []

    # Non-uniform shards
    v0 = torch.randn(5, 8, dtype=torch.bfloat16)
    v1 = torch.randn(11, 8, dtype=torch.bfloat16)
    v2 = torch.randn(3, 8, dtype=torch.bfloat16)
    emb_v = templating.MmapShardedEmbedding([v0, v1, v2])
    ref_v = nn.Embedding.from_pretrained(torch.cat([v0, v1, v2], dim=0), freeze=True)
    ids_v = torch.tensor([[0, 4, 5, 15, 16, 18]])
    assert torch.equal(emb_v(ids_v), ref_v(ids_v))


def test_collect_ple_mmap_specs_and_from_specs(tmp_path: Path):
    torch.manual_seed(1)
    s0 = torch.randn(10, 4, dtype=torch.bfloat16)
    s1 = torch.randn(10, 4, dtype=torch.bfloat16)
    s2 = torch.randn(10, 4, dtype=torch.bfloat16)
    k0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    k1 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"
    k2 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_2.weight"
    save_file({k0: s0, k1: s1}, tmp_path / "shard_a.safetensors")
    save_file({k2: s2}, tmp_path / "shard_b.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 1000},
        "weight_map": {
            k2: "shard_b.safetensors",
            k0: "shard_a.safetensors",
            k1: "shard_a.safetensors",
            "model.language_model.embed_tokens.weight": "shard_b.safetensors",
        },
    }))

    specs = templating.collect_ple_mmap_specs(str(tmp_path))
    mod_prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    assert list(specs.keys()) == [mod_prefix]
    assert [idx for idx, _, _ in specs[mod_prefix]] == [0, 1, 2]

    emb = templating.MmapShardedEmbedding.from_specs(specs[mod_prefix])
    ref = nn.Embedding.from_pretrained(torch.cat([s0, s1, s2], dim=0), freeze=True)
    ids = torch.tensor([0, 9, 10, 19, 20, 29])
    assert torch.equal(emb(ids), ref(ids))
