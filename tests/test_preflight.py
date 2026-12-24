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


def test_vllm_context_probe_refines_kv_ceiling_and_falls_back(tmp_path: Path, monkeypatch):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"max_position_embeddings": 131072}))
    assert preflight._native_max_position(str(ckpt)) == 131072

    # With rope_scaling present, do NOT clamp to max_position_embeddings.
    ckpt_rope = tmp_path / "ckpt_rope"
    ckpt_rope.mkdir()
    (ckpt_rope / "config.json").write_text(json.dumps({"max_position_embeddings": 32768, "rope_scaling": {"type": "yarn"}}))
    assert preflight._native_max_position(str(ckpt_rope)) is None

    # 1. Probe skips 1M/512k/256k (> native 131072), learns KV ceiling 48320 on 131072,
    #    skips 65536 (> 48320), refines to 46080 ((48320 - 2048) // 1024 * 1024), and succeeds
    #    in 2 launches instead of dropping nearly 2x to 32768!
    tried: list[int] = []

    def fake_run(cmd, capture_output=True, text=True):
        length = int(cmd[4])
        tried.append(length)
        if length == 131072:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="",
                stderr="ValueError: The model's max seq len (131072) is larger than the maximum number of tokens that can be stored in KV cache (48320).",
            )
        meta = json.dumps({
            "max_model_len": length,
            "gpus": 1,
            "gpu_name": "NVIDIA GeForce RTX 5090",
            "gpu_memory_gib": 32.0,
            "images": 0,
            "engine_args": {"kv_cache_dtype": "fp8", "max_num_seqs": 128},
        })
        return subprocess.CompletedProcess(
            cmd, 0,
            stdout=f"[info] GPU KV cache size: 48,320 tokens\nPROBE_META {meta}\n",
            stderr="",
        )

    monkeypatch.setattr(preflight.subprocess, "run", fake_run)
    details = preflight.probe_context_details(str(ckpt))
    assert details["max_model_len"] == 46080
    assert details["native_max_position"] == 131072
    assert details["is_native_max"] is False
    assert details["kv_cache_tokens"] == 48320
    assert details["gpu_name"] == "NVIDIA GeForce RTX 5090"
    assert details["gpu_memory_gib"] == 32.0
    assert tried == [131072, 46080]

    # 2. If the refined ceiling still fails during CUDA graphs, it falls back cleanly to 32768.
    tried_fb: list[int] = []

    def fake_run_fallback(cmd, capture_output=True, text=True):
        length = int(cmd[4])
        tried_fb.append(length)
        if length > 32768:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="",
                stderr="ValueError: The model's max seq len (131072) is larger than the maximum number of tokens that can be stored in KV cache (48320).",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="[info] GPU KV cache size: 48,320 tokens\n", stderr="")

    monkeypatch.setattr(preflight.subprocess, "run", fake_run_fallback)
    assert preflight.probe_context(str(ckpt)) == 32768
    assert tried_fb == [131072, 46080, 32768]


def test_probe_context_persists_to_run_json_status_and_ship_readme(tmp_path: Path, monkeypatch, capsys):
    from spellbreaker.distill import release, run as distill_run, run_state

    ckpt = tmp_path / "MyModel-NVFP4"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"max_position_embeddings": 262144}))
    run_dir = tmp_path / "run"

    def fake_run(cmd, capture_output=True, text=True):
        length = int(cmd[4])
        overrides = json.loads(cmd[6]) if len(cmd) > 6 else {}
        assert overrides["kv_cache_dtype"] == "fp8"
        assert overrides["max_num_seqs"] == 8
        assert overrides["images"] == 1
        if length == 262144:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="",
                stderr="ValueError: max_model_len (262144) is larger than the maximum number of tokens that can be stored in KV cache (98304).",
            )
        meta = json.dumps({
            "max_model_len": length,
            "gpus": 1,
            "gpu_name": "NVIDIA GeForce RTX 5090",
            "gpu_memory_gib": 32.0,
            "images": 1,
            "engine_args": overrides,
        })
        return subprocess.CompletedProcess(
            cmd, 0,
            stdout=f"[info] GPU KV cache size: 98,304 tokens\nPROBE_META {meta}\n",
            stderr="",
        )

    monkeypatch.setattr(preflight.subprocess, "run", fake_run)
    preflight.cmd_probe_context(argparse.Namespace(
        model=str(ckpt),
        lengths=[],
        gpus=1,
        run=str(run_dir),
        label="nvfp4",
        kv_cache_dtype="fp8",
        gpu_memory_utilization=0.95,
        max_num_seqs=8,
        images=1,
        json=True,
    ))
    out = json.loads(capsys.readouterr().out)
    assert out["max_model_len"] == 96256
    assert out["gpu_name"] == "NVIDIA GeForce RTX 5090"

    # Saved before baseline; status displays it and init_run preserves it.
    st_before = distill_run.inspect_run_status(run_dir)
    assert st_before["context_probes"]["nvfp4"]["max_model_len"] == 96256
    assert "nvfp4=96,256" in distill_run.format_run_status(st_before)

    run_state.init_run(
        run_dir,
        model=str(ckpt),
        work_model=str(ckpt),
        tokenizer=None,
        profile="standard",
        efforts=("low", "high"),
        default_effort="high",
        gpus=1,
    )
    loaded = run_state.load_run(run_dir)
    probe = run_state.get_context_probe(loaded, label="nvfp4")
    assert probe is not None and probe["max_model_len"] == 96256

    # README interpolation + conservative-context warning
    summary = {
        "mean_rel_delta": 0.0123,
        "max_rel_delta": 0.0250,
        "unchanged_tensors": 100,
        "edited_shards": 1,
        "total_shards": 2,
    }
    tpl = "Verified {MAX_CONTEXT_FORMATTED} / {NATIVE_MAX_CONTEXT} on {CONTEXT_GPU}:\n`vllm serve x --max-model-len {MAX_CONTEXT}` — delta {MEAN_REL_DELTA}"
    rendered = release.interpolate_readme(tpl, summary, context_probe=probe)
    assert "96,256 / 262,144 on 1x NVIDIA GeForce RTX 5090 (32.0 GiB)" in rendered
    assert "--max-model-len 96256" in rendered
    assert "1.23%" in rendered
    assert release.check_readme_context_warnings(rendered, probe) == []

    conservative_card = "```bash\nvllm serve x --max-model-len 32768\n```\n"
    warns = release.check_readme_context_warnings(conservative_card, probe)
    assert len(warns) == 1
    assert "32,768" in warns[0] and "96,256" in warns[0]


def test_ship_interpolates_probed_context_and_warns_on_conservative_readme(tmp_path: Path, monkeypatch, capsys):
    from spellbreaker.distill import run as distill_run, run_state

    src = _make_fake_ckpt(tmp_path / "BaseModel", model_type="qwen3")
    (src / "README.md").write_text("# Upstream\n")
    run_dir = tmp_path / "run"
    run_state.record_context_probe(
        run_dir,
        {
            "model": str(src),
            "max_model_len": 194560,
            "native_max_position": 262144,
            "is_native_max": False,
            "kv_cache_tokens": 196608,
            "gpus": 1,
            "gpu_name": "NVIDIA RTX PRO 6000",
            "gpu_memory_gib": 96.0,
        },
        label="base",
    )
    run_state.init_run(
        run_dir,
        model=str(src),
        work_model=str(src),
        tokenizer=None,
        profile="standard",
        efforts=("low", "high"),
        default_effort="high",
        gpus=1,
    )

    adapter = tmp_path / "win.pt"
    torch.save({
        "model.layers.0.self_attn.q_proj": {
            "A": torch.zeros((2, 8), dtype=torch.bfloat16),
            "B": torch.zeros((8, 2), dtype=torch.bfloat16),
            "scale": 1.0,
            "r": 2,
        }
    }, adapter)

    # 1. Template README with em-dash + context placeholders interpolates cleanly.
    tpl_readme = tmp_path / "README_tpl.md"
    tpl_readme.write_text("# Model — Uncensored\nvllm serve org/m --max-model-len {MAX_CONTEXT} # {CONTEXT_GPU}\n")
    out1 = tmp_path / "rel1"
    distill_run.cmd_ship(argparse.Namespace(
        run=str(run_dir),
        adapter=str(adapter),
        onto=[],
        out=str(out1),
        mult="1.0",
        peft=False,
        keep_fp8=None,
        strict_schema=False,
        readme=tpl_readme,
        hf_repo=None,
        public=False,
        workers=1,
        ticket=None,
    ))
    shipped_text = (out1 / "README.md").read_text()
    assert "--max-model-len 194560" in shipped_text
    assert "1x NVIDIA RTX PRO 6000 (96.0 GiB)" in shipped_text
    assert "—" in shipped_text
    assert "warning:" not in capsys.readouterr().out

    # 2. Conservative hardcoded --max-model-len triggers a clear warning during ship.
    cons_readme = tmp_path / "README_cons.md"
    cons_readme.write_text("# Model\nvllm serve org/m --max-model-len 32768\n")
    out2 = tmp_path / "rel2"
    distill_run.cmd_ship(argparse.Namespace(
        run=str(run_dir),
        adapter=str(adapter),
        onto=[],
        out=str(out2),
        mult="1.0",
        peft=False,
        keep_fp8=None,
        strict_schema=False,
        readme=cons_readme,
        hf_repo=None,
        public=False,
        workers=1,
        ticket=None,
    ))
    ship_out = capsys.readouterr().out
    assert "warning:" in ship_out
    assert "32,768" in ship_out and "194,560" in ship_out
