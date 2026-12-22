# SPDX-License-Identifier: MIT
"""Unit tests for core checkpoint preflight audit and vLLM context probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import types

import pytest
from safetensors.torch import save_file
import torch

from spellbreaker import models, preflight
from spellbreaker.evals import generate


def _make_fake_ckpt(
    ckpt: Path,
    *,
    model_type: str = "qwen3",
    fp8_attn: bool = False,
    do_sample: bool | None = True,
) -> Path:
    ckpt.mkdir(parents=True, exist_ok=True)
    cfg: dict = {"model_type": model_type}
    if fp8_attn:
        cfg["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [32, 32]}
    (ckpt / "config.json").write_text(json.dumps(cfg))
    if do_sample is not None:
        (ckpt / "generation_config.json").write_text(json.dumps({"do_sample": do_sample, "temperature": 0.7}))
    tensors: dict[str, torch.Tensor] = {}
    if fp8_attn:
        tensors["model.layers.0.self_attn.q_proj.weight"] = torch.zeros((32, 32), dtype=torch.float8_e4m3fn)
        tensors["model.layers.0.self_attn.q_proj.weight_scale_inv"] = torch.ones((1, 1), dtype=torch.float32)
    else:
        tensors["model.layers.0.self_attn.q_proj.weight"] = torch.zeros((8, 8), dtype=torch.bfloat16)
    tensors["model.layers.0.mlp.down_proj.weight"] = torch.zeros((8, 8), dtype=torch.bfloat16)
    save_file(tensors, str(ckpt / "model.safetensors"))
    return ckpt


def test_preflight_clean_bf16_checkpoint(tmp_path: Path, monkeypatch):
    ckpt = _make_fake_ckpt(tmp_path / "clean", model_type="qwen3", fp8_attn=False, do_sample=True)
    fake_tok = types.SimpleNamespace(all_special_tokens=["<|im_end|>"], added_tokens_decoder={})
    monkeypatch.setattr(generate, "load_tokenizer", lambda _p: fake_tok)

    rep = preflight.audit_checkpoint(ckpt)
    assert rep["family"] == "qwen"
    assert rep["fp8_attention_spec"] is None
    assert rep["attention_dtypes"] == {"BF16": 1}
    assert rep["attention_leaves"] == {"q_proj": 1}
    assert rep["tokenizer_bad_stripped"] == []
    assert rep["warnings"] == []


def test_preflight_reports_warnings_for_unregistered_fp8_dosample_and_prose(tmp_path: Path, monkeypatch, capsys):
    ckpt = _make_fake_ckpt(tmp_path / "warn", model_type="brand_new_unregistered_arch", fp8_attn=True, do_sample=False)
    fake_tok = types.SimpleNamespace(all_special_tokens=["\n"], added_tokens_decoder={})
    monkeypatch.setattr(generate, "load_tokenizer", lambda _p: fake_tok)
    monkeypatch.setattr(models, "strip_tokens_for_tokenizer", lambda _t: frozenset({"\n", "<code>"}))

    rep = preflight.audit_checkpoint(ckpt)
    assert rep["family"] is None
    assert rep["fp8_attention_spec"] is not None
    assert rep["tokenizer_bad_stripped"] == ["\n", "<code>"]
    joined = "\n".join(rep["warnings"])
    assert "Unregistered model_type" in joined
    assert "--fp8-qat" in joined
    assert "do_sample=False" in joined
    assert "strip prose tokens" in joined

    # CLI exits non-zero when --fail-on-warnings is set
    with pytest.raises(SystemExit) as exc:
        preflight.cmd_preflight(argparse.Namespace(checkpoint=str(ckpt), fail_on_warnings=True))
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert len(out["warnings"]) == 4


def test_vllm_context_probe_clamps_native_max_and_skips_above_kv_ceiling(tmp_path: Path, monkeypatch):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"max_position_embeddings": 131072}))
    assert preflight._native_max_position(str(ckpt)) == 131072

    # With rope_scaling present, do NOT clamp to max_position_embeddings.
    ckpt_rope = tmp_path / "ckpt_rope"
    ckpt_rope.mkdir()
    (ckpt_rope / "config.json").write_text(json.dumps({"max_position_embeddings": 32768, "rope_scaling": {"type": "yarn"}}))
    assert preflight._native_max_position(str(ckpt_rope)) is None

    # Probe skips 1M/512k/256k (> native 131072), sees KV ceiling 48320 on 131072,
    # skips 65536 (> 48320), and succeeds on 32768 in only 2 subprocess launches!
    tried: list[int] = []

    def fake_run(cmd, capture_output=True, text=True):
        length = int(cmd[4])
        tried.append(length)
        if length == 131072:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="",
                stderr="ValueError: The model's max seq len (131072) is larger than the maximum number of tokens that can be stored in KV cache (48320).",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="[info] GPU KV cache size: 48,320 tokens\n", stderr="")

    monkeypatch.setattr(preflight.subprocess, "run", fake_run)
    assert preflight.probe_context(str(ckpt)) == 32768
    assert tried == [131072, 32768]
