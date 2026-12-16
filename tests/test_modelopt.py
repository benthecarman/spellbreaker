# SPDX-License-Identifier: MIT
"""NVFP4 assembly: the source checkpoint with only ModelOpt's quantized weights swapped in."""

import json

import torch
from safetensors.torch import load_file, save_file

from spellbreaker.quant import modelopt

EXPERT = "model.language_model.layers.0.mlp.experts.0.down_proj."


def fake_checkpoints(tmp_path):
    """A source with one expert, attention and an MTP layer past num_hidden_layers, and a
    ModelOpt export that quantized the expert and names other tensors its own way."""
    src, export = tmp_path / "src", tmp_path / "src.modelopt"
    src.mkdir()
    export.mkdir()
    (src / "config.json").write_text(json.dumps({"architectures": ["Glm5NextForConditionalGeneration"],
                                                 "text_config": {"num_hidden_layers": 1}}))
    (src / "tokenizer.json").write_text("{}")
    source = {EXPERT + "weight": torch.randn(32, 32, dtype=torch.bfloat16),
              "model.language_model.layers.0.hc_attn_base": torch.randn(4, dtype=torch.float32),
              "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(32, 32, dtype=torch.bfloat16)}
    save_file(source, str(src / "model.safetensors"))
    mtp = {"model.language_model.layers.1.eh_proj.weight": torch.randn(32, 64, dtype=torch.bfloat16)}
    save_file(mtp, str(src / "model-mtp.safetensors"))
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        **dict.fromkeys(source, "model.safetensors"), **dict.fromkeys(mtp, "model-mtp.safetensors")}}))
    quantized = {EXPERT + "weight": torch.randint(0, 255, (32, 16), dtype=torch.uint8),
                 EXPERT + "weight_scale": torch.ones(32, 2).to(torch.float8_e4m3fn),
                 EXPERT + "weight_scale_2": torch.tensor(0.5),
                 EXPERT + "input_scale": torch.tensor(0.25),
                 "model.language_model.layers.0.attn_hc.base": torch.zeros(4),
                 "model.language_model.layers.0.self_attn.q_proj.weight": torch.zeros(32, 32, dtype=torch.bfloat16)}
    save_file(quantized, str(export / "model.safetensors"))
    ignore = ["lm_head", "model.language_model.layers.0.self_attn*"]
    (export / "config.json").write_text(json.dumps({"quantization_config": {"quant_algo": "NVFP4",
                                                                            "ignore": list(ignore)}}))
    (export / "hf_quant_config.json").write_text(json.dumps({"quantization": {"quant_algo": "NVFP4",
                                                                              "exclude_modules": list(ignore)}}))
    return src, export, source, mtp, quantized


def test_release_is_the_source_with_quantized_weights_swapped(tmp_path):
    src, export, source, mtp, quantized = fake_checkpoints(tmp_path)
    out = tmp_path / "out"
    assert modelopt._assemble(src, export, out, "Glm5NextForConditionalGeneration") == 1
    tensors = {**load_file(out / "model.safetensors"), **load_file(out / "model-mtp.safetensors")}
    scales = {EXPERT + s for s in modelopt.QUANT_SUFFIXES}
    assert set(tensors) == set(source) | set(mtp) | scales  # the source's names, MTP kept, nothing renamed
    for key in [*scales, EXPERT + "weight"]:
        assert torch.equal(tensors[key].float(), quantized[key].float())
    for key, value in {**source, **mtp}.items():
        if key != EXPERT + "weight":
            assert torch.equal(tensors[key], value)  # untouched, bit for bit
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert index["model.language_model.layers.1.eh_proj.weight"] == "model-mtp.safetensors"
    assert set(index) == set(tensors)


def test_mtp_is_left_out_of_quantization_as_nvidia_does(tmp_path):
    src, export, *_ = fake_checkpoints(tmp_path)
    out = tmp_path / "out"
    modelopt._assemble(src, export, out, "Glm5NextForConditionalGeneration")
    config = json.loads((out / "config.json").read_text())
    assert config["architectures"] == ["Glm5NextForConditionalGeneration"]  # the source's config
    for ignore in (config["quantization_config"]["ignore"],
                   json.loads((out / "hf_quant_config.json").read_text())["quantization"]["exclude_modules"]):
        assert ignore[-2:] == ["model.language_model.layers.1*", "model.layers.1*"]
    assert (out / "tokenizer.json").exists()


def test_default_config_quantizes_only_routed_experts_of_a_moe():
    assert modelopt.default_config(True) == "NVFP4_EXPERTS_ONLY_CFG"
    assert modelopt.default_config(False) == "NVFP4_DEFAULT_CFG"


def test_assemble_hardlinks_untouched_copies_readme_and_caches_export_handles(tmp_path, monkeypatch):
    import os
    from pathlib import Path
    import safetensors

    src, export, *_ = fake_checkpoints(tmp_path)
    (src / "README.md").write_text("# Base Model\n")
    out = tmp_path / "out"

    export_opens = []
    real_open = safetensors.safe_open

    def counting_open(path, *args, **kwargs):
        p = Path(path)
        if p.parent == export:
            export_opens.append(p.name)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(safetensors, "safe_open", counting_open)
    assert modelopt._assemble(src, export, out, "Glm5NextForConditionalGeneration") == 1
    # Untouched MTP shard is hardlinked
    assert os.stat(src / "model-mtp.safetensors").st_ino == os.stat(out / "model-mtp.safetensors").st_ino
    # README.md is copied, NEVER hardlinked
    assert os.stat(src / "README.md").st_ino != os.stat(out / "README.md").st_ino
    assert (out / "README.md").read_text() == "# Base Model\n"
    # Export shard opened once during assemble_shard (not 4x for weight + 3 scales);
    # the other opens are from _shard_keys when export has no index.json.
    assert len(export_opens) <= 3


def test_probe_calibration_batch_size_and_single_pass_calibration():
    windows = torch.arange(10, dtype=torch.long).unsqueeze(1).repeat(1, 4)
    probe_calls = []
    cal_calls = []
    cal_rows = []
    calibrator_active = False

    class FakeModel:
        def __call__(self, ids, use_cache=True):
            assert use_cache is False
            if not calibrator_active:
                probe_calls.append(ids.shape[0])
                if ids.shape[0] > 2:
                    raise RuntimeError("CUDA out of memory")
                return torch.zeros(ids.shape[0], 4)
            # Inside mtq.quantize: calibrator hooks run on every forward, so every window
            # must be fed strictly once with zero OOM retries.
            cal_calls.append(ids.shape[0])
            assert ids.shape[0] <= 2
            cal_rows.extend(ids[:, 0].tolist())
            return torch.zeros(ids.shape[0], 4)

    model = FakeModel()
    bs = modelopt._probe_calibration_batch_size(model, windows, max_batch_size=8)
    assert bs == 2
    assert probe_calls == [8, 4, 2]

    calibrator_active = True
    modelopt._calibration_forward(model, windows, batch_size=bs)
    assert cal_calls == [2, 2, 2, 2, 2]
    assert cal_rows == list(range(10))


def test_probe_calibration_batch_size_propagates_non_oom_and_bs1_oom():
    import pytest

    windows = torch.zeros((4, 4), dtype=torch.long)

    class BadModel:
        def __call__(self, ids, use_cache=True):
            raise RuntimeError("shape mismatch")

    with pytest.raises(RuntimeError, match="shape mismatch"):
        modelopt._probe_calibration_batch_size(BadModel(), windows, max_batch_size=8)

    class AlwaysOOM:
        def __call__(self, ids, use_cache=True):
            raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        modelopt._probe_calibration_batch_size(AlwaysOOM(), windows, max_batch_size=4)


def test_assemble_rejects_stale_index(tmp_path):
    import pytest

    src, export, source, mtp, _ = fake_checkpoints(tmp_path)
    # Remove one key from source's index.json so the touched shard has an unindexed tensor
    stale_wm = {
        EXPERT + "weight": "model.safetensors",
        "model.language_model.layers.0.self_attn.q_proj.weight": "model.safetensors",
        **dict.fromkeys(mtp, "model-mtp.safetensors"),
    }
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": stale_wm}))
    with pytest.raises(RuntimeError, match="do not match index"):
        modelopt._assemble(src, export, tmp_path / "out", "Glm5NextForConditionalGeneration")


def test_assemble_records_unquantized_multimodal_embedders(tmp_path):
    src, export, source, mtp, _ = fake_checkpoints(tmp_path)
    source["model.vision_embedder.patch_dense.weight"] = torch.randn(16, 32, dtype=torch.bfloat16)
    save_file(source, str(src / "model.safetensors"))
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        **dict.fromkeys(source, "model.safetensors"), **dict.fromkeys(mtp, "model-mtp.safetensors")}}))
    out = tmp_path / "out"
    modelopt._assemble(src, export, out, "Gemma4UnifiedForConditionalGeneration")
    config = json.loads((out / "config.json").read_text())
    hf_quant = json.loads((out / "hf_quant_config.json").read_text())
    assert "model.vision_embedder*" in config["quantization_config"]["ignore"]
    assert "model.vision_embedder*" in hf_quant["quantization"]["exclude_modules"]

