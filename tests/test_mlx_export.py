# SPDX-License-Identifier: MIT
"""Unit tests for MLX export finalization and pre-publish checkpoint validation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import types
from pathlib import Path

import pytest

from spellbreaker.checkpoint_hygiene import (
    CheckpointValidationError,
    discover_required_vocab_files,
    validate_checkpoint_assets,
)
from spellbreaker.distill import release
from spellbreaker.quant import mlx as mlx_quant

UPSTREAM_PROCESSOR_CONFIG = {
    "processor_class": "Qwen4VLProcessor",
    "auto_map": {
        "AutoProcessor": "processing_qwen4.Qwen4VLProcessor",
    },
}

MLX_REWRITTEN_PROCESSOR_CONFIG = {
    "image_processor": {
        "image_processor_type": "Qwen3VLImageProcessor",
        "max_pixels": 16777216,
        "min_pixels": 65536,
        "patch_size": 16,
    },
    "processor_class": "Qwen4Processor",
    "video_processor": {
        "fps": 2.0,
        "video_processor_type": "Qwen3VLVideoProcessor",
    },
}

PREPROCESSOR_CONFIG = {
    "size": {"longest_edge": 16777216, "shortest_edge": 65536},
    "patch_size": 16,
    "processor_class": "Qwen4VLProcessor",
    "image_processor_type": "Qwen2VLImageProcessorFast",
    "auto_map": {"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"},
}

VIDEO_PREPROCESSOR_CONFIG = {
    "size": {"longest_edge": 25165824, "shortest_edge": 4096},
    "patch_size": 16,
    "processor_class": "Qwen4VLProcessor",
    "video_processor_type": "Qwen3VLVideoProcessor",
    "auto_map": {"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"},
}

TOKENIZATION_PY = '''"""Minimal Qwen4-like tokenizer module."""
VOCAB_FILES_NAMES = {"vocab_file": "tiktoken.model"}


class Qwen4Tokenizer:
    vocab_files_names = VOCAB_FILES_NAMES
'''

PROCESSING_PY = '''"""Minimal Qwen4-like processor module."""


class Qwen4VLProcessor:
    pass
'''


def _make_qwen4_source(root: Path) -> Path:
    src = root / "Qwen4-source"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "vocab_size": 248320}))
    (src / "processor_config.json").write_text(json.dumps(UPSTREAM_PROCESSOR_CONFIG, indent=4))
    (src / "preprocessor_config.json").write_text(json.dumps(PREPROCESSOR_CONFIG, indent=4))
    (src / "video_preprocessor_config.json").write_text(json.dumps(VIDEO_PREPROCESSOR_CONFIG, indent=4))
    (src / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen4Tokenizer",
                "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]},
            }
        )
    )
    (src / "tokenization_qwen4.py").write_text(TOKENIZATION_PY)
    (src / "processing_qwen4.py").write_text(PROCESSING_PY)
    (src / "tiktoken.model").write_bytes(b"YQ== 0\nYg== 1\n")
    (src / "LICENSE").write_text("Apache-2.0\n")
    (src / "README.md").write_text("# Source Model\n")
    (src / "README-tokenizer.md").write_text("# Tokenizer Notes\n")
    (src / "model.safetensors").write_bytes(b"source-weights")
    # Parent-release artifacts that mlx_vlm.convert leaks when copying subdirs/json
    (src / "MANIFEST.json").write_text(json.dumps({"edited_tensors": 100}))
    (src / "evals").mkdir()
    (src / "evals" / "summary.json").write_text("{}")
    (src / "lora").mkdir()
    (src / "lora" / "adapter_config.json").write_text("{}")
    return src


def _simulate_broken_mlx_convert(src: Path, out: Path) -> Path:
    """Reproduce exact `mlx_vlm.convert` output defects:
    - omits `tiktoken.model`, `LICENSE`, `README-tokenizer.md`
    - overwrites `processor_config.json` with `Qwen4Processor` + `Qwen3VLImageProcessor` (no `auto_map`)
    - writes `tokenizer.json`, `chat_template.jinja`, quantized `config.json` & weights
    - leaks `MANIFEST.json`, `evals/`, `lora/`
    """
    out.mkdir(parents=True, exist_ok=True)
    for name in (
        "tokenization_qwen4.py",
        "processing_qwen4.py",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "MANIFEST.json",
    ):
        shutil.copy2(src / name, out / name)
    shutil.copytree(src / "evals", out / "evals")
    shutil.copytree(src / "lora", out / "lora")
    (out / "trial.json").write_text("{}")
    (out / "shard.safetensors.partial").write_bytes(b"partial")
    os.link(src / "README.md", out / "README.md")

    (out / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "quantization": {"bits": 6}}))
    (out / "processor_config.json").write_text(json.dumps(MLX_REWRITTEN_PROCESSOR_CONFIG, indent=2))
    (out / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "TokenizersBackend",
                "processor_class": "Qwen4Processor",
                "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]},
            }
        )
    )
    (out / "tokenizer.json").write_text('{"model": {"vocab": {"a": 0}}}')
    (out / "chat_template.jinja").write_text("{{ messages }}")
    (out / "model-00001-of-00001.safetensors").write_bytes(b"mlx-6bit-weights")
    (out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    return out


def test_discover_required_vocab_files_via_ast(tmp_path: Path):
    src = _make_qwen4_source(tmp_path)
    assert discover_required_vocab_files(src) == ["tiktoken.model"]


def test_finalize_export_repairs_tiktoken_processor_and_hygiene(tmp_path: Path):
    src = _make_qwen4_source(tmp_path)
    out = _simulate_broken_mlx_convert(src, tmp_path / "Qwen4-MLX-6bit")

    # Broken output fails pre-publish validation both standalone and with src
    standalone_errs = mlx_quant.validate_export(out, strict=False)
    assert any("tiktoken.model" in e for e in standalone_errs)
    assert any("processor_config.json" in e and "auto_map" in e for e in standalone_errs)
    assert any("Qwen4Processor" in e for e in standalone_errs)
    assert any("Qwen3VLImageProcessor" in e for e in standalone_errs)
    assert any("MANIFEST.json" in e for e in standalone_errs)

    with pytest.raises(CheckpointValidationError):
        mlx_quant.validate_export(out, src=src, strict=True)

    # Finalize repairs every defect while leaving weights, tokenizer.json, chat_template.jinja untouched
    summary = mlx_quant.finalize_export(src, out)
    assert "tiktoken.model" in summary["copied_assets"]
    assert "processor_config.json" in summary["restored_configs"]
    assert "MANIFEST.json" in summary["purged"]
    assert "evals/" in summary["purged"]
    assert "lora/" in summary["purged"]
    assert "shard.safetensors.partial" in summary["purged"]

    # Verify byte-for-byte preservation of native assets and upstream processor_config.json
    assert (out / "tiktoken.model").read_bytes() == (src / "tiktoken.model").read_bytes()
    assert json.loads((out / "processor_config.json").read_text()) == UPSTREAM_PROCESSOR_CONFIG
    assert (out / "LICENSE").read_text() == "Apache-2.0\n"
    assert (out / "README-tokenizer.md").read_text() == "# Tokenizer Notes\n"

    # Verify MLX-owned files were NOT overwritten
    assert json.loads((out / "config.json").read_text())["quantization"] == {"bits": 6}
    assert (out / "tokenizer.json").read_text() == '{"model": {"vocab": {"a": 0}}}'
    assert (out / "chat_template.jinja").read_text() == "{{ messages }}"
    assert (out / "model-00001-of-00001.safetensors").read_bytes() == b"mlx-6bit-weights"

    # Verify README.md hardlink was broken
    assert os.stat(src / "README.md").st_ino != os.stat(out / "README.md").st_ino

    # Validation now passes both standalone and against source
    assert mlx_quant.validate_export(out, strict=True) == []
    assert mlx_quant.validate_export(out, src=src, strict=True) == []


def test_validate_catches_wrong_tiktoken_hash_and_hybrid_processor_config(tmp_path: Path):
    src = _make_qwen4_source(tmp_path)
    out = _simulate_broken_mlx_convert(src, tmp_path / "Qwen4-MLX-4bit")
    mlx_quant.finalize_export(src, out)
    assert mlx_quant.validate_export(out, src=src, strict=True) == []

    # 1. Wrong tiktoken.model (e.g. from FP8 repo) fails SHA-256/size parity against src
    (out / "tiktoken.model").write_bytes(b"WRONG_VOCAB_CONTENT")
    errs = mlx_quant.validate_export(out, src=src, strict=False)
    assert any("tiktoken.model" in e and ("size mismatch" in e or "SHA-256 mismatch" in e) for e in errs)

    # Restore valid tiktoken.model; same-size wrong bytes still caught by SHA-256
    orig = (src / "tiktoken.model").read_bytes()
    (out / "tiktoken.model").write_bytes(b"X" * len(orig))
    errs = mlx_quant.validate_export(out, src=src, strict=False)
    assert any("tiktoken.model" in e and "SHA-256 mismatch" in e for e in errs)
    (out / "tiktoken.model").write_bytes(orig)

    # 2. Hybrid processor_config.json (correct class + auto_map, but mlx-vlm's Qwen3VLImageProcessor nested)
    #    must fail because it crashes transformers.AutoProcessor.from_pretrained(trust_remote_code=True)
    hybrid = dict(MLX_REWRITTEN_PROCESSOR_CONFIG)
    hybrid["processor_class"] = "Qwen4VLProcessor"
    hybrid["auto_map"] = {"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"}
    (out / "processor_config.json").write_text(json.dumps(hybrid, indent=2))
    errs = mlx_quant.validate_export(out, strict=False)
    assert any("Qwen3VLImageProcessor" in e and "Qwen2VLImageProcessorFast" in e for e in errs)

    # 3. Missing auto_map module or wrong class name fails
    shutil.copy2(src / "processor_config.json", out / "processor_config.json")
    (out / "processing_qwen4.py").write_text("class WrongClass:\n    pass\n")
    errs = mlx_quant.validate_export(out, strict=False)
    assert any("Qwen4VLProcessor" in e and "not defined" in e for e in errs)

    (out / "processing_qwen4.py").unlink()
    errs = mlx_quant.validate_export(out, strict=False)
    assert any("missing module 'processing_qwen4.py'" in e for e in errs)


def test_upload_release_verified_blocks_broken_checkpoint_before_hf_api(tmp_path: Path):
    src = _make_qwen4_source(tmp_path)
    out = _simulate_broken_mlx_convert(src, tmp_path / "broken-mlx")

    called = []

    class _FailIfCalledApi:
        def create_repo(self, **kw):
            called.append("create_repo")

        def repo_info(self, **kw):
            called.append("repo_info")
            return types.SimpleNamespace(private=True)

        def upload_folder(self, **kw):
            called.append("upload_folder")

        def list_repo_tree(self, **kw):
            called.append("list_repo_tree")
            return []

    # Broken export must fail BEFORE any HF API call
    with pytest.raises(CheckpointValidationError) as exc_info:
        release.upload_release_verified(out, "user/qwen4-mlx-6bit", private=True, api=_FailIfCalledApi())
    assert not called
    assert any("tiktoken.model" in e for e in exc_info.value.errors)
    assert any("processor_config.json" in e for e in exc_info.value.errors)

    # After finalize_export, upload proceeds cleanly
    mlx_quant.finalize_export(src, out)

    class _OkApi:
        def __init__(self):
            self.remote: dict[str, str] = {}

        def create_repo(self, **kw):
            pass

        def repo_info(self, **kw):
            return types.SimpleNamespace(private=True)

        def list_repo_tree(self, **kw):
            return [types.SimpleNamespace(path=k, lfs={"sha256": v}) for k, v in self.remote.items()]

        def upload_folder(self, folder_path, allow_patterns=None, **kw):
            for pat in allow_patterns or []:
                data = (Path(folder_path) / pat).read_bytes()
                self.remote[pat] = hashlib.sha256(data).hexdigest()

    res = release.upload_release_verified(out, "user/qwen4-mlx-6bit", private=True, api=_OkApi())
    assert res["total_safetensors"] == 1 and res["uploaded_safetensors"] == 1


def test_convert_runs_finalize_and_validate_automatically(tmp_path: Path, monkeypatch):
    src = _make_qwen4_source(tmp_path)
    out = tmp_path / "out-mlx-4bit"

    def _fake_run(cmd, **kw):
        assert "-m" in cmd and "mlx_vlm.convert" in cmd
        assert "--q-bits" in cmd and cmd[cmd.index("--q-bits") + 1] == "4"
        _simulate_broken_mlx_convert(src, out)
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(mlx_quant, "_mlx_python_cmd", lambda spec="mlx-vlm": ["python"])
    monkeypatch.setattr(mlx_quant.subprocess, "run", _fake_run)

    result = mlx_quant.convert(src, out, bits=4, group_size=64)
    assert result == out
    assert (out / "tiktoken.model").read_bytes() == (src / "tiktoken.model").read_bytes()
    assert json.loads((out / "processor_config.json").read_text()) == UPSTREAM_PROCESSOR_CONFIG
    assert not (out / "MANIFEST.json").exists()
    assert not (out / "evals").exists()


def test_parse_spec_and_generic_sentencepiece_checkpoint(tmp_path: Path):
    assert mlx_quant.parse_spec("4bit") == ("4bit", 4)
    assert mlx_quant.parse_spec("6") == ("6bit", 6)
    assert mlx_quant.parse_spec("8BIT") == ("8bit", 8)
    assert mlx_quant.parse_spec("bf16") == ("bf16", None)
    with pytest.raises(ValueError):
        mlx_quant.parse_spec("7bit")

    # Generic model with SentencePiece tokenizer.model and no auto_map passes without false positives
    src = tmp_path / "llama-src"
    out = tmp_path / "llama-mlx"
    src.mkdir()
    out.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (src / "tokenizer.model").write_bytes(b"sp-model-bytes")
    (out / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (out / "model.safetensors").write_bytes(b"weights")

    # Missing tokenizer.model caught against src
    errs = validate_checkpoint_assets(out, src_dir=src, strict=False)
    assert any("tokenizer.model" in e for e in errs)

    mlx_quant.finalize_export(src, out)
    assert mlx_quant.validate_export(out, src=src, strict=True) == []


def test_mlx_cli_finalize_and_validate(tmp_path: Path):
    src = _make_qwen4_source(tmp_path)
    out = _simulate_broken_mlx_convert(src, tmp_path / "cli-mlx")

    with pytest.raises(CheckpointValidationError):
        mlx_quant._main(["validate", str(out), "--src", str(src)])

    assert mlx_quant._main(["finalize", str(src), str(out)]) == 0
    assert mlx_quant._main(["validate", str(out), "--src", str(src)]) == 0
