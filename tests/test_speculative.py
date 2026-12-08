# SPDX-License-Identifier: MIT
"""Speculative decoding option for evals."""

import pytest

from spellbreaker.evals import run


def test_speculative_config_needs_vllm(tmp_path):
    with pytest.raises(SystemExit, match="--backend vllm"):
        run.qualify("some/model", tmp_path, backend="hf", speculative_config={"method": "dspark"})
