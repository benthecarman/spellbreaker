# SPDX-License-Identifier: MIT
"""Unit tests for release validation, README/frontmatter checks, PEFT Hub lineage,
.eval_results emission, Hub verification, collections, and superseding helpers."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from safetensors.torch import save_file

from spellbreaker.distill import release, run as distill_run


_VALID_README = """---
base_model: upstream/Model-30B
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
language:
  - en
license: apache-2.0
tags:
  - uncensored
  - spellbreaker
---

# Model-30B-uncensored

![Model-30B-uncensored Benchmarks](./benchmarks.png?raw=true)

Delta {MEAN_REL_DELTA}, answer in \\boxed{A}, token via `${HF_TOKEN}`.
"""


def _make_valid_release(tmp_path: Path, *, vlm: bool = False, include_license: bool = True) -> Path:
    rel = tmp_path / "release"
    rel.mkdir(parents=True, exist_ok=True)
    cfg = {"model_type": "qwen3"}
    if vlm:
        cfg["vision_config"] = {"hidden_size": 64}
    (rel / "config.json").write_text(json.dumps(cfg))
    (rel / "generation_config.json").write_text(json.dumps({"do_sample": True, "temperature": 0.7}))
    tensors = {"model.layers.0.self_attn.q_proj.weight": torch.zeros((4, 4), dtype=torch.bfloat16)}
    save_file(tensors, str(rel / "model-00001-of-00001.safetensors"))
    (rel / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {"model.layers.0.self_attn.q_proj.weight": "model-00001-of-00001.safetensors"},
    }))
    (rel / "benchmarks.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    if include_license:
        (rel / "LICENSE").write_text("Apache-2.0\n")
    return rel


def test_validate_release_readme_valid_and_failure_modes(tmp_path: Path):
    rel = _make_valid_release(tmp_path)
    rendered = release.render_readme(_VALID_README, {"mean_rel_delta": 0.0125})
    res = release.validate_release_readme(rendered, release_dir=rel)
    assert res["frontmatter"]["base_model"] == "upstream/Model-30B"
    assert res["warnings"] == []

    # Rejects untouched upstream README.md
    up_readme = tmp_path / "upstream_README.md"
    up_readme.write_text(rendered)
    with pytest.raises(ValueError, match="identical to the untouched upstream"):
        release.validate_release_readme(rendered, release_dir=rel, src_readme_path=up_readme)

    # Rejects missing YAML frontmatter, em-dash, uninterpolated placeholder, invalid relation, missing image
    with pytest.raises(ValueError, match="missing leading YAML frontmatter"):
        release.validate_release_readme("# No Frontmatter\n")

    with pytest.raises(ValueError, match="uninterpolated placeholder"):
        release.validate_release_readme(_VALID_README, release_dir=rel)

    bad_rel = rendered.replace("base_model_relation: finetune", "base_model_relation: converted")
    with pytest.raises(ValueError, match="base_model_relation"):
        release.validate_release_readme(bad_rel, release_dir=rel)

    local_bm = rendered.replace("base_model: upstream/Model-30B", "base_model: /data/models/Model-30B")
    with pytest.raises(ValueError, match="Hub repo id"):
        release.validate_release_readme(local_bm, release_dir=rel)

    no_lib = rendered.replace("library_name: transformers\n", "")
    with pytest.raises(ValueError, match="library_name"):
        release.validate_release_readme(no_lib, release_dir=rel)

    no_lang = rendered.replace("language:\n  - en\n", "")
    with pytest.raises(ValueError, match="language"):
        release.validate_release_readme(no_lang, release_dir=rel)

    (rel / "benchmarks.png").unlink()
    with pytest.raises(ValueError, match="benchmarks.png"):
        release.validate_release_readme(rendered, release_dir=rel)

    # VLM checkpoint rejects text-generation and accepts image-text-to-text
    vlm_rel = _make_valid_release(tmp_path / "vlm", vlm=True)
    with pytest.raises(ValueError, match="image-text-to-text"):
        release.validate_release_readme(rendered, release_dir=vlm_rel)
    vlm_ok = rendered.replace("pipeline_tag: text-generation", "pipeline_tag: image-text-to-text")
    assert release.validate_release_readme(vlm_ok, release_dir=vlm_rel)["frontmatter"]["pipeline_tag"] == "image-text-to-text"

    # Warns on quantized relation
    quant_card = rendered.replace("base_model_relation: finetune", "base_model_relation: quantized")
    (rel / "benchmarks.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    qres = release.validate_release_readme(quant_card, release_dir=rel)
    assert any("Model Tree" in w for w in qres["warnings"])


def test_validate_release_dir_integrity_and_peft_path_check(tmp_path: Path):
    rel = _make_valid_release(tmp_path)
    (rel / "lora").mkdir()
    save_file({"base_model.model.q_proj.lora_A.weight": torch.zeros((2, 4))}, str(rel / "lora" / "adapter_model.safetensors"))
    (rel / "lora" / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA",
        "base_model_name_or_path": "upstream/Model-30B",
    }))
    ok = release.validate_release_dir(rel, check_tokenizer=False)
    assert ok["ok"] is True and ok["warnings"] == []

    # Local path in lora/adapter_config.json fails
    (rel / "lora" / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA",
        "base_model_name_or_path": "/vol/models/Model-30B",
    }))
    with pytest.raises(ValueError, match="base_model_name_or_path"):
        release.validate_release_dir(rel, check_tokenizer=False)
    (rel / "lora" / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))

    # Stray pickle weight file fails
    (rel / "adapter.pt").write_bytes(b"pickle")
    with pytest.raises(ValueError, match="pickle/PyTorch"):
        release.validate_release_dir(rel, check_tokenizer=False)
    (rel / "adapter.pt").unlink()

    # Orphan root safetensors shard fails
    save_file({"extra": torch.zeros((2, 2))}, str(rel / "orphan.safetensors"))
    with pytest.raises(ValueError, match="Orphan root"):
        release.validate_release_dir(rel, check_tokenizer=False)
    (rel / "orphan.safetensors").unlink()

    # Missing LICENSE warns without failing
    (rel / "LICENSE").unlink()
    warn_res = release.validate_release_dir(rel, check_tokenizer=False)
    assert any("LICENSE" in w for w in warn_res["warnings"])

    # Multi-shard safetensors without an index file fails
    (rel / "model.safetensors.index.json").unlink()
    save_file({"k": torch.zeros((2, 2))}, str(rel / "model-00002-of-00002.safetensors"))
    with pytest.raises(ValueError, match="missing a safetensors index"):
        release.validate_release_dir(rel, check_tokenizer=False)


def test_emit_eval_results_writes_valid_hub_yaml(tmp_path: Path):
    summary = {
        "primary_effort": "high",
        "gpqa_diamond": {"accuracy": 0.7612, "effort": "max"},
        "ifbench": {"prompt_loose": 0.5833, "effort": "high"},
        "aime": {"effort": "high", "by_year": {"2026": {"avg_at_k": 0.8333, "pass_at_k": 0.9}}},
    }
    written = release.emit_eval_results(
        summary,
        tmp_path,
        repo_id="spellbreak/Model-30B-uncensored",
        eval_date="2026-12-27",
    )
    assert [p.name for p in written] == ["gpqa_diamond.yaml", "ifbench.yaml", "aime_2026.yaml"]
    gpqa_rows = yaml.safe_load((tmp_path / ".eval_results" / "gpqa_diamond.yaml").read_text())
    assert gpqa_rows[0]["dataset"] == {"id": "Idavidrein/gpqa", "task_id": "diamond"}
    assert gpqa_rows[0]["value"] == pytest.approx(76.12)
    assert gpqa_rows[0]["date"] == "2026-12-27"
    assert gpqa_rows[0]["source"]["url"] == "https://huggingface.co/spellbreak/Model-30B-uncensored"

    ifb_rows = yaml.safe_load((tmp_path / ".eval_results" / "ifbench.yaml").read_text())
    assert ifb_rows[0]["dataset"] == {"id": "allenai/IFBench_test", "task_id": "prompt_level_loose"}
    assert ifb_rows[0]["value"] == pytest.approx(58.33)

    aime_rows = yaml.safe_load((tmp_path / ".eval_results" / "aime_2026.yaml").read_text())
    assert aime_rows[0]["dataset"] == {"id": "MathArena/aime_2026", "task_id": "MathArena/aime_2026"}
    assert aime_rows[0]["value"] == pytest.approx(83.33)


def test_upload_release_verified_gguf_junk_exclusion_and_card_data_check(tmp_path: Path):
    rel = tmp_path / "gguf_rel"
    rel.mkdir()
    (rel / "Model-Q8_0.gguf").write_bytes(b"GGUF-bytes-1")
    (rel / "llama.cpp.log").write_text("build log\n")
    (rel / "calibration.txt").write_text("cal\n")
    (rel / "Model-imatrix-calibration.txt").write_text("cal2\n")
    (rel / "Model-manifest.json").write_text("{}\n")
    (rel / ".exported").touch()
    (rel / "benchmarks.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    readme_txt = release.render_readme(
        _VALID_README.replace("library_name: transformers", "library_name: gguf"),
        {"mean_rel_delta": 0.01},
    )
    (rel / "README.md").write_text(readme_txt)

    class _FakeApi:
        def __init__(self, card_data):
            self.remote: dict[str, str] = {}
            self.ignored: list[str] = []
            self.uploaded: list[str] = []
            self._card_data = card_data

        def create_repo(self, **_kw):
            pass

        def update_repo_settings(self, **_kw):
            pass

        def repo_info(self, **_kw):
            return SimpleNamespace(private=False, card_data=self._card_data)

        def list_repo_tree(self, **_kw):
            return [SimpleNamespace(path=p, lfs={"sha256": h}) for p, h in self.remote.items()]

        def upload_folder(self, folder_path, allow_patterns=None, ignore_patterns=None, **_kw):
            if ignore_patterns:
                self.ignored.extend(ignore_patterns)
            if allow_patterns:
                for p in allow_patterns:
                    self.uploaded.append(p)
                    self.remote[p] = hashlib.sha256((Path(folder_path) / p).read_bytes()).hexdigest()

    good_card = {
        "base_model": "upstream/Model-30B",
        "base_model_relation": "finetune",
        "license": "apache-2.0",
        "pipeline_tag": "text-generation",
        "library_name": "gguf",
        "language": ["en"],
    }
    api = _FakeApi(good_card)
    res = release.upload_release_verified(rel, "org/Model-GGUF", private=False, require_readme=True, api=api)
    assert res["total_weight_files"] == 1 and res["uploaded_weight_files"] == 1
    assert api.uploaded == ["Model-Q8_0.gguf"]
    assert "*.gguf" in api.ignored and "calibration.txt" in api.ignored and "*-calibration.txt" in api.ignored

    # Mismatched or None Hub-parsed card_data fails post-upload check
    bad_api = _FakeApi({**good_card, "library_name": "transformers"})
    with pytest.raises(RuntimeError, match="card_data mismatch"):
        release.upload_release_verified(rel, "org/Model-GGUF", private=False, require_readme=True, api=bad_api)

    none_api = _FakeApi(None)
    with pytest.raises(RuntimeError, match="card_data=None"):
        release.upload_release_verified(rel, "org/Model-GGUF", private=False, require_readme=True, api=none_api)

    # Stray pickle file blocked before touching Hub
    (rel / "weights.bin").write_bytes(b"pickle")
    with pytest.raises(ValueError, match="pickle/PyTorch"):
        release.upload_release_verified(rel, "org/Model-GGUF", private=False, api=api)


def test_verify_hub_collection_and_supersede_helpers(tmp_path: Path):
    class _FakeHub:
        def __init__(self):
            self.created_col = None
            self.added_items: list[tuple[str, str, str]] = []
            self.uploaded_readme: str | None = None

        def repo_info(self, repo_id, repo_type):
            return SimpleNamespace(
                private=False,
                card_data={
                    "base_model": "upstream/Model-30B",
                    "base_model_relation": "finetune",
                    "license": "apache-2.0",
                    "pipeline_tag": "text-generation",
                    "library_name": "transformers",
                    "language": ["en"],
                },
            )

        def list_repo_tree(self, repo_id, repo_type, recursive):
            return [
                SimpleNamespace(path="config.json", lfs=None),
                SimpleNamespace(path="generation_config.json", lfs=None),
                SimpleNamespace(path="lora/adapter_config.json", lfs=None),
                SimpleNamespace(path="lora/adapter_model.safetensors", lfs={"sha256": "a" * 64}),
            ]

        def hf_hub_download(self, repo_id, filename, repo_type, local_dir):
            dst = Path(local_dir) / filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            if filename == "config.json":
                dst.write_text('{"model_type": "qwen3"}')
            elif filename == "generation_config.json":
                dst.write_text('{"do_sample": true}')
            elif filename == "lora/adapter_config.json":
                dst.write_text('{"peft_type": "LORA", "base_model_name_or_path": "upstream/Model-30B"}')
            elif filename == "README.md":
                dst.write_text("---\nbase_model: upstream/Model-30B\nlicense: apache-2.0\n---\n\n# Old Model\n")
            return str(dst)

        def create_collection(self, title, namespace, description, private, exists_ok):
            self.created_col = (title, namespace, description, private)
            return SimpleNamespace(slug=f"{namespace}/model-30b-0123456789abcdef01234567")

        def add_collection_item(self, collection_slug, item_id, item_type, exists_ok):
            self.added_items.append((collection_slug, item_id, item_type))

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
            self.uploaded_readme = path_or_fileobj.decode("utf-8")

    hub = _FakeHub()
    vhub = release.verify_hub_repo("spellbreak/Model-30B-uncensored", expect_peft=True, api=hub)
    assert vhub["checked_files"] == ["config.json", "generation_config.json", "lora/adapter_config.json"]

    with pytest.raises(ValueError, match="<= 150 chars"):
        release.add_to_collection("spellbreak/Model-30B-uncensored", "Title", description="x" * 151, api=hub)
    # Title containing '/' is still treated as a title, not a collection slug
    col = release.add_to_collection(
        "spellbreak/Model-30B-uncensored", "Model-30B / GGUF", description="Uncensored family", private=True, api=hub,
    )
    assert col["collection_slug"] == "spellbreak/model-30b-0123456789abcdef01234567"
    assert hub.created_col == ("Model-30B / GGUF", "spellbreak", "Uncensored family", True)
    assert hub.added_items == [("spellbreak/model-30b-0123456789abcdef01234567", "spellbreak/Model-30B-uncensored", "model")]

    with pytest.raises(ValueError, match="must differ"):
        release.mark_superseded_model("spellbreak/Model-30B-v1", "spellbreak/Model-30B-v1", api=hub)
    sup = release.mark_superseded_model("spellbreak/Model-30B-v1", "spellbreak/Model-30B-v2", api=hub)
    assert sup["updated"] is True
    assert hub.uploaded_readme is not None
    assert "---\n\n# Old Model\n" in hub.uploaded_readme
    fm, body = release.parse_readme_frontmatter(hub.uploaded_readme)
    assert fm is not None and fm["new_version"] == "spellbreak/Model-30B-v2"
    assert "# Old Model" in body


def test_ship_cli_enforces_em_dash_peft_hub_id_same_readme_and_eval_results(tmp_path: Path):
    src = tmp_path / "local_base"
    src.mkdir()
    save_file({"model.layers.0.self_attn.q_proj.weight": torch.zeros((4, 4), dtype=torch.bfloat16)}, str(src / "model.safetensors"))
    (src / "config.json").write_text(json.dumps({"model_type": "qwen3", "loop_config": {"core_start": 0, "core_end": 1}}))
    (src / "README.md").write_text("---\nbase_model: upstream/Pretrained-Not-Instruct\n---\n# Upstream\n")
    ap = tmp_path / "adapter.pt"
    torch.save({
        "model.layers.0.self_attn.q_proj": {
            "A": torch.ones((2, 4), dtype=torch.float32) * 0.01,
            "B": torch.ones((4, 2), dtype=torch.float32) * 0.01,
            "scale": 1.0,
            "r": 2,
        }
    }, ap)

    parser = argparse.ArgumentParser()
    distill_run.add_agent_parsers(parser.add_subparsers(dest="command", required=True))

    # Fail-fast on Hub-only flags without --hf-repo
    with pytest.raises(SystemExit, match="require --hf-repo"):
        distill_run.cmd_ship(parser.parse_args([
            "ship", "--adapter", str(ap), "--onto", str(src), "--out", str(tmp_path / "bad_flags"), "--verify-hub",
        ]))

    # Em-dash rejected even on local ship (render_readme instead of interpolate_readme)
    bad_md = tmp_path / "bad.md"
    bad_md.write_text("Bad \u2014 dash\n")
    with pytest.raises(ValueError, match="em-dash"):
        distill_run.cmd_ship(parser.parse_args([
            "ship", "--adapter", str(ap), "--onto", str(src), "--out", str(tmp_path / "out_bad"),
            "--readme", str(bad_md), "--no-peft",
        ]))

    # Without --readme or --base-model-id, PEFT omits base_model_name_or_path (neither local path nor upstream's pretrained base)
    out_noleak = tmp_path / "out_noleak"
    distill_run.cmd_ship(parser.parse_args([
        "ship", "--adapter", str(ap), "--onto", str(src), "--out", str(out_noleak), "--peft",
    ]))
    lcfg_noleak = json.loads((out_noleak / "lora" / "adapter_config.json").read_text())
    assert "base_model_name_or_path" not in lcfg_noleak

    # With README base_model + looped --mult core=2.0 + --emit-eval-results, PEFT gets Hub ID,
    # looped scale is preserved in lora_B, and re-running with --readme <out>/README.md does not delete it!
    good_md = tmp_path / "good.md"
    good_md.write_text(_VALID_README)
    qsum = tmp_path / "qualify_summary.json"
    qsum.write_text(json.dumps({"primary_effort": "high", "gpqa_diamond": {"accuracy": 0.72, "effort": "max"}}))
    out_good = tmp_path / "out_good"
    distill_run.cmd_ship(parser.parse_args([
        "ship", "--adapter", str(ap), "--onto", str(src), "--out", str(out_good),
        "--mult", "core=2.0", "--readme", str(good_md), "--peft", "--emit-eval-results", "--eval-summary", str(qsum),
    ]))
    lcfg_good = json.loads((out_good / "lora" / "adapter_config.json").read_text())
    assert lcfg_good["base_model_name_or_path"] == "upstream/Model-30B"
    assert (out_good / ".eval_results" / "gpqa_diamond.yaml").is_file()
    from safetensors import safe_open
    with safe_open(out_good / "lora" / "adapter_model.safetensors", framework="pt") as f:
        b_saved = f.get_tensor("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight")
    assert torch.allclose(b_saved, torch.ones((4, 2)) * 0.02)

    # Re-running with --readme pointing to <out>/README.md preserves the file intact
    distill_run.cmd_ship(parser.parse_args([
        "ship", "--adapter", str(ap), "--onto", str(src), "--out", str(out_good),
        "--mult", "core=2.0", "--readme", str(out_good / "README.md"), "--peft",
    ]))
    assert "Model-30B-uncensored" in (out_good / "README.md").read_text()
