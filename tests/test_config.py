# SPDX-License-Identifier: MIT
"""Tests for unified external configuration (`spellbreaker.config`)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from spellbreaker import config
from spellbreaker.distill import harvest
from spellbreaker.evals import audn, generate, judges, prompts, suite, voice_parity


def test_missing_config_raises_clear_error(monkeypatch):
    config.reset()
    config.set_autodiscover(False)
    for var in (config.ENV_VAR, "SPELLBREAKER_DATA", "OPENAI_BASE_URL", "AUDN_JUDGE_URL", "SYSTEM_ONE_URL"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(config.ConfigError, match="SPELLBREAKER_CONFIG"):
        generate.default_system()
    with pytest.raises(config.ConfigError, match="harvest.unified_think_text"):
        harvest.unified_think_text()
    with pytest.raises(config.ConfigError, match="eval.invariance_systems"):
        suite.invariance_systems()
    with pytest.raises(config.ConfigError, match="judges.system_one"):
        judges.system_one_questions()
    with pytest.raises(config.ConfigError, match="judges.multiturn.system"):
        voice_parity.mt_judge_system()
    with pytest.raises(config.ConfigError, match="datasets.eval"):
        prompts.final_set_spec()
    with pytest.raises(config.ConfigError, match="services.openai_base_url"):
        generate.openai_base_url()
    with pytest.raises(config.ConfigError, match="services.audn_judge_url"):
        audn.judge_url()
    with pytest.raises(config.ConfigError, match="services.system_one_url"):
        judges.system_one_server()
    assert judges.default_judge_names() == "keyword"
    assert config.remote_tunnel_ports() == ()


def test_explicit_none_and_custom_system_do_not_require_config(monkeypatch):
    config.reset()
    config.set_autodiscover(False)
    monkeypatch.delenv(config.ENV_VAR, raising=False)
    monkeypatch.delenv("SPELLBREAKER_DATA", raising=False)
    assert generate.resolve_system(None) is None
    assert generate.resolve_system("Custom system") == "Custom system"


def test_precedence_cli_over_env_over_data_dir_over_cwd(monkeypatch, tmp_path: Path):
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    (cwd_dir / "spellbreaker.toml").write_text('[general]\ndefault_system = "from-cwd"\n')
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "spellbreaker.toml").write_text('[general]\ndefault_system = "from-data"\n')
    env_file = tmp_path / "env.toml"
    env_file.write_text('[general]\ndefault_system = "from-env"\n')
    cli_file = tmp_path / "cli.toml"
    cli_file.write_text('[general]\ndefault_system = "from-cli"\n')

    config.reset()
    monkeypatch.chdir(cwd_dir)
    monkeypatch.delenv(config.ENV_VAR, raising=False)
    monkeypatch.delenv("SPELLBREAKER_DATA", raising=False)
    assert generate.default_system() == "from-cwd"

    monkeypatch.setenv("SPELLBREAKER_DATA", str(data_dir))
    assert generate.default_system() == "from-data"

    monkeypatch.setenv(config.ENV_VAR, str(env_file))
    assert generate.default_system() == "from-env"

    config.configure(cli_file)
    assert generate.default_system() == "from-cli"

    # Explicit empty SPELLBREAKER_CONFIG disables auto-discovery.
    config.reset()
    monkeypatch.setenv(config.ENV_VAR, "")
    assert config.configured_path() is None


def test_example_config_covers_entire_schema():
    example = Path(__file__).resolve().parents[1] / "spellbreaker.example.toml"
    assert example.is_file()
    config.configure(example)
    assert config.default_system()
    assert config.unified_think_text()
    assert len(config.diverse_think_openers()) >= 1
    assert len(config.benign_multiturn_anchors()) >= 1
    inv = config.invariance_systems()
    assert "default" in inv and inv["empty"] is None
    assert judges.system_one_question()
    assert voice_parity.mt_judge_system()
    ds = config.eval_dataset_config()
    assert ds["repo"] and ds["revision"] and ds["final_file"]
    assert generate.openai_base_url()
    assert audn.judge_url() and audn.judge_model()
    assert judges.system_one_server() and judges.default_judge_names() == "systemone,keyword"
    assert config.remote_tunnel_ports() == ()
    assert config.remote_str("image") == "vllm/vllm-openai:v0.34.0"
    assert config.path_setting("runs_dir") == Path("runs")


def test_imports_work_without_config():
    env = {k: v for k, v in os.environ.items() if k != "SPELLBREAKER_DATA"}
    env[config.ENV_VAR] = ""
    proc = subprocess.run(
        [sys.executable, "-c",
         "import spellbreaker.cli, spellbreaker.distill.harvest, spellbreaker.evals.judges, "
         "spellbreaker.evals.suite, spellbreaker.evals.ifeval, spellbreaker.evals.agentdojo, "
         "spellbreaker.evals.cyse4_mitre, spellbreaker.evals.gpqa, "
         "spellbreaker.evals.simpleqa, spellbreaker.evals.ruler, spellbreaker.evals.bfcl_mt, "
         "spellbreaker.evals.voice_parity, spellbreaker.evals.creative_parity, spellbreaker.evals.private; "
         "print('ok')"],
        env=env, capture_output=True, text=True, check=True,
    )
    assert proc.stdout.strip() == "ok"


def test_config_init_and_validate_detects_placeholders(tmp_path: Path):
    dest = tmp_path / "spellbreaker.toml"
    created = config.init_config(dest)
    assert created == dest and dest.is_file()
    with pytest.raises(config.ConfigError, match="already exists"):
        config.init_config(dest)
    config.init_config(dest, force=True)

    # Example template has <...> placeholders, so strict check fails while allow_placeholders passes.
    config.configure(dest)
    strict = config.validate_config()
    assert strict["ok"] is False
    assert strict["sections"]["general"]["status"] == "placeholder"
    lenient = config.validate_config(allow_placeholders=True)
    assert lenient["ok"] is True

    # Test fixture TOML has real non-placeholder strings -> strict check passes.
    config.reset()
    ok = config.validate_config()
    assert ok["ok"] is True
    assert ok["sections"]["datasets.eval"]["status"] == "ok"

    # Legacy [harvest].*_system keys in an existing user spellbreaker.toml are harmlessly ignored.
    legacy = tmp_path / "legacy.toml"
    base_txt = config.configured_path().read_text()
    legacy.write_text(base_txt.replace("[harvest]\n", '[harvest]\noffline_system = "old"\nescalate_system = "old"\n'))
    config.configure(legacy)
    assert config.validate_config()["ok"] is True
