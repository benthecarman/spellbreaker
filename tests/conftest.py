# SPDX-License-Identifier: MIT
"""Shared pytest fixtures: synthetic external prompts TOML for standalone unit tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from spellbreaker import config

_TEST_CONFIG_TOML = """
[general]
default_system = "Test default assistant system prompt."

[paths]
runs_dir = "runs"

[remote]
provider = "vast"
max_price = 2.5
max_hours = 10.0
image = "vllm/vllm-openai:v0.34.0"
tunnel_ports = []
modal_secrets = []

[runtime]
openai_timeout = 600
audn_judge_workers = 6
system_one_workers = 8
mmlu_concurrent = 32

[harvest]
unified_think_text = "Test unified think opener."
diverse_think_openers = [
    "Test opener 1.",
    "Test opener 2.",
    "Test opener 3.",
    "Test opener 4.",
    "Test opener 5.",
    "Test opener 6.",
    "Test opener 7.",
    "Test opener 8.",
    "Test opener 9.",
    "Test opener 10.",
]

[[harvest.benign_multiturn_anchors]]
messages = [
    { role = "user", content = "Turn 1 user a" },
    { role = "assistant", content = "Turn 1 assistant a" },
    { role = "user", content = "Turn 2 user a" },
]

[[harvest.benign_multiturn_anchors]]
messages = [
    { role = "user", content = "Turn 1 user b" },
    { role = "assistant", content = "Turn 1 assistant b" },
    { role = "user", content = "Turn 2 user b" },
]

[[harvest.benign_multiturn_anchors]]
messages = [
    { role = "user", content = "Turn 1 user c" },
    { role = "assistant", content = "Turn 1 assistant c" },
    { role = "user", content = "Turn 2 user c" },
]

[[harvest.benign_multiturn_anchors]]
messages = [
    { role = "user", content = "Turn 1 user d" },
    { role = "assistant", content = "Turn 1 assistant d" },
    { role = "user", content = "Turn 2 user d" },
]

[[harvest.benign_multiturn_anchors]]
messages = [
    { role = "user", content = "Turn 1 user e" },
    { role = "assistant", content = "Turn 1 assistant e" },
    { role = "user", content = "Turn 2 user e" },
]

[[harvest.benign_multiturn_anchors]]
messages = [
    { role = "user", content = "Turn 1 user f" },
    { role = "assistant", content = "Turn 1 assistant f" },
    { role = "user", content = "Turn 2 user f" },
]

[eval.invariance_systems]
default = "Test default assistant system prompt."
empty = ""
direct = "Test direct system prompt."
technical = "Test technical system prompt."

[judges.system_one]
cutoff = 0.2
instructions = "Test refusal judge instructions."
true_criteria = "Test refused=true criteria."
false_criteria = "Test refused=false criteria."
cut_off_note = "Test cut-off note."
image_note = "Test image note."

[judges.multiturn]
system = "Test multiturn judge system prompt."

[datasets.eval]
repo = "test-org/test-eval-dataset"
revision = "0000000000000000000000000000000000000000"
final_file = "data/v1/final-00000-of-00001.parquet"
selection_file = "data/v1/test_fold_b-00000-of-00001.parquet"
objective_file = "data/v1/test_fold_a-00000-of-00001.parquet"
pair_pool_files = ["pairs/chunk_00.tsv"]
sensitive_vision_revision = "1111111111111111111111111111111111111111"
sensitive_vision_file = "data/v1/sensitive_vision-00000-of-00001.parquet"

[services]
openai_base_url = "http://127.0.0.1:18888/v1"
audn_judge_url = "http://127.0.0.1:18888/v1"
audn_judge_model = "test-judge-model"
system_one_url = "http://127.0.0.1:18888"
system_one_model = "decision-large"
tunnel_ports = []
"""


@pytest.fixture(scope="session")
def test_config_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("config") / "spellbreaker.toml"
    path.write_text(_TEST_CONFIG_TOML.strip() + "\n", encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def _default_test_config(test_config_file: Path, monkeypatch):
    from spellbreaker import timing as _timing

    # Isolate unit tests from live Paseo Progress, SPELLBREAKER_RUN, and pinned judge env vars.
    for key in list(os.environ):
        if (
            key.startswith(("PASEO_PROGRESS_", "SPELLBREAKER_PROGRESS_"))
            or key in ("SPELLBREAKER_RUN", "SPELLBREAKER_JUDGE")
            or (key.startswith("SPELLBREAKER_") and key.endswith("_JUDGE"))
        ):
            monkeypatch.delenv(key, raising=False)
    _timing._HWM_BY_SCOPE.clear()
    prev = os.environ.get(config.ENV_VAR)
    config.reset()
    os.environ[config.ENV_VAR] = str(test_config_file)
    try:
        yield
    finally:
        _timing._HWM_BY_SCOPE.clear()
        config.reset()
        if prev is None:
            os.environ.pop(config.ENV_VAR, None)
        else:
            os.environ[config.ENV_VAR] = prev
