# SPDX-License-Identifier: MIT
"""NVFP4 assembly: the source checkpoint with only ModelOpt's quantized weights swapped in."""

import json
import os

import pytest
import torch
from safetensors.torch import load_file, save_file

from spellbreaker.quant import modelopt
from spellbreaker.safetensors_io import StreamingWriter, stored_order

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


def test_assemble_hardlinks_untouched_and_copies_readme(tmp_path):
    src, export, *_ = fake_checkpoints(tmp_path)
    (src / "README.md").write_text("# Base Model\n")
    out = tmp_path / "out"

    assert modelopt._assemble(src, export, out, "Glm5NextForConditionalGeneration") == 1
    # Untouched MTP shard is hardlinked
    assert os.stat(src / "model-mtp.safetensors").st_ino == os.stat(out / "model-mtp.safetensors").st_ino
    # README.md is copied, NEVER hardlinked
    assert os.stat(src / "README.md").st_ino != os.stat(out / "README.md").st_ino
    assert (out / "README.md").read_text() == "# Base Model\n"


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


def test_modelopt_build_invalidates_stale_cache(tmp_path, monkeypatch):
    ckpt, out, log = tmp_path / "ckpt", tmp_path / "nvfp4", tmp_path / "nvfp4.log"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"model_type": "gemma4"}')
    runs = []

    def fake_run(cmd, **kw):
        runs.append(cmd)
        out.mkdir(parents=True, exist_ok=True)
        (out / "nvfp4.json").write_text(json.dumps({"manifest_sig": cmd[-1]}))
        (out / ".exported").touch()
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(modelopt.subprocess, "run", fake_run)
    modelopt.build(ckpt, out, log)
    assert len(runs) == 1
    modelopt.build(ckpt, out, log)
    assert len(runs) == 1  # cached
    modelopt.build(ckpt, out, log, recipe="NVFP4_AWQ_LITE_CFG")
    assert len(runs) == 2  # recipe changed -> rebuilt


def test_modelopt_zero_copy_assembly_multi_shard_parity(tmp_path, monkeypatch):
    import safetensors.torch as st_torch

    src, export, out = tmp_path / "src", tmp_path / "export", tmp_path / "out"
    src.mkdir()
    export.mkdir()
    (src / "config.json").write_text(
        json.dumps({"architectures": ["Glm5NextForConditionalGeneration"], "text_config": {"num_hidden_layers": 2}})
    )
    (src / "README.md").write_text("# Model Card\n")

    g = torch.Generator().manual_seed(21)
    e0 = "model.language_model.layers.0.mlp.experts.0.down_proj."
    e1 = "model.language_model.layers.1.mlp.experts.0.down_proj."

    # Write shards in explicit non-alphabetical order via StreamingWriter
    s1_t = [
        ("z_norm.weight", torch.randn(16, dtype=torch.float32, generator=g)),
        (e0 + "weight", torch.randn(32, 32, dtype=torch.bfloat16, generator=g)),
        ("a_attn.weight", torch.randn(16, 16, dtype=torch.bfloat16, generator=g)),
    ]
    w1 = StreamingWriter(
        src / "shard-1.safetensors", [(k, v.dtype, list(v.shape)) for k, v in s1_t], metadata={"format": "pt"}
    )
    for k, v in s1_t:
        w1.write(k, v)
    w1.close()

    s2_t = [
        ("m_bias", torch.randn(8, dtype=torch.float32, generator=g)),
        (e1 + "weight", torch.randn(32, 32, dtype=torch.bfloat16, generator=g)),
    ]
    w2 = StreamingWriter(
        src / "shard-2.safetensors", [(k, v.dtype, list(v.shape)) for k, v in s2_t], metadata={"format": "pt"}
    )
    for k, v in s2_t:
        w2.write(k, v)
    w2.close()

    mtp_t = {"model.language_model.layers.2.eh_proj.weight": torch.randn(16, 16, dtype=torch.bfloat16, generator=g)}
    save_file(mtp_t, str(src / "shard-mtp.safetensors"))

    src_wm = {
        **{k: "shard-1.safetensors" for k, _ in s1_t},
        **{k: "shard-2.safetensors" for k, _ in s2_t},
        **dict.fromkeys(mtp_t, "shard-mtp.safetensors"),
    }
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": src_wm}))

    exp_s1 = {
        e0 + "weight": torch.randint(0, 255, (32, 16), dtype=torch.uint8, generator=g),
        e0 + "weight_scale": torch.ones(32, 2).to(torch.float8_e4m3fn),
        e0 + "weight_scale_2": torch.tensor(0.5),
        e0 + "input_scale": torch.tensor(0.25),
    }
    exp_s2 = {
        e1 + "weight": torch.randint(0, 255, (32, 16), dtype=torch.uint8, generator=g),
        e1 + "weight_scale": (torch.ones(32, 2) * 2.0).to(torch.float8_e4m3fn),
        e1 + "weight_scale_2": torch.tensor(0.75),
        e1 + "input_scale": torch.tensor(0.125),
    }
    save_file(exp_s1, str(export / "exp-1.safetensors"))
    save_file(exp_s2, str(export / "exp-2.safetensors"))
    exp_wm = {**dict.fromkeys(exp_s1, "exp-1.safetensors"), **dict.fromkeys(exp_s2, "exp-2.safetensors")}
    (export / "model.safetensors.index.json").write_text(json.dumps({"weight_map": exp_wm}))
    (export / "config.json").write_text(json.dumps({"quantization_config": {"quant_algo": "NVFP4", "ignore": []}}))
    (export / "hf_quant_config.json").write_text(
        json.dumps({"quantization": {"quant_algo": "NVFP4", "exclude_modules": []}})
    )

    # Ensure save_file is NOT used (streaming zero-copy path only)
    monkeypatch.setattr(st_torch, "save_file", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no save_file")))

    swapped = modelopt._assemble(src, export, out, "Glm5NextForConditionalGeneration")
    assert swapped == 2
    assert not list(out.glob("*.partial"))

    # Preserves stored order on touched shards (z_norm -> e0 weight+scales -> a_attn)
    assert stored_order(out / "shard-1.safetensors") == [
        "z_norm.weight",
        e0 + "weight",
        e0 + "weight_scale",
        e0 + "weight_scale_2",
        e0 + "input_scale",
        "a_attn.weight",
    ]
    assert stored_order(out / "shard-2.safetensors") == [
        "m_bias",
        e1 + "weight",
        e1 + "weight_scale",
        e1 + "weight_scale_2",
        e1 + "input_scale",
    ]

    # Exact bit-for-bit tensor parity
    loaded1 = load_file(out / "shard-1.safetensors")
    loaded2 = load_file(out / "shard-2.safetensors")
    assert torch.equal(loaded1["z_norm.weight"], s1_t[0][1])
    assert torch.equal(loaded1["a_attn.weight"], s1_t[2][1])
    assert torch.equal(loaded2["m_bias"], s2_t[0][1])
    for k, v in exp_s1.items():
        assert torch.equal(loaded1[k].reshape(-1).view(torch.uint8), v.reshape(-1).view(torch.uint8))
    for k, v in exp_s2.items():
        assert torch.equal(loaded2[k].reshape(-1).view(torch.uint8), v.reshape(-1).view(torch.uint8))

    # Untouched shard hardlinked; README copied
    assert os.stat(src / "shard-mtp.safetensors").st_ino == os.stat(out / "shard-mtp.safetensors").st_ino
    assert os.stat(src / "README.md").st_ino != os.stat(out / "README.md").st_ino

