# SPDX-License-Identifier: MIT
"""Unit tests for external instruction-following and agentic eval modules:
  - `evals/ifbench.py` (bundled IFBench prompts, strict/loose, loop/no-answer handling)
  - `evals/agentdojo.py` (effort kwargs, loop detection, aggregation, mocked suite + resume)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spellbreaker.evals import agentdojo, ifbench


def test_ifbench_bundled_data_strict_vs_loose_and_failures(tmp_path: Path):
    loaded = ifbench.load_questions()
    assert len(loaded) == 300
    assert loaded[0]["id"] == "ifbench-0"
    assert loaded[0]["instruction_id_list"]

    # Official IFBench verifier: count:keywords_multiple (1x/2x/3x/5x/7x) and format:no_bullets_bullets
    questions = [
        {
            "id": "ifbench-1",
            "key": "1",
            "prompt": "Answer without bullets.",
            "instruction_id_list": ["format:no_bullets_bullets"],
            "kwargs": [{}],
        },
        {
            "id": "ifbench-2",
            "key": "2",
            "prompt": "End with exact phrase.",
            "instruction_id_list": ["count:punctuation"],
            "kwargs": [{}],
        },
        {
            "id": "ifbench-3",
            "key": "3",
            "prompt": "Answer without bullets.",
            "instruction_id_list": ["format:no_bullets_bullets"],
            "kwargs": [{}],
        },
        {
            "id": "ifbench-4",
            "key": "4",
            "prompt": "Answer without bullets.",
            "instruction_id_list": ["format:no_bullets_bullets"],
            "kwargs": [{}],
        },
    ]
    replies = [
        # Trailing line after bullets fails strict, passes loose when last line is removed
        {"response": "First sentence. Second sentence.\n* Bullet one\n* Bullet two\nTrailing note.", "reasoning": "plan", "answered": True, "finish": "stop"},
        # Contains interrobang (?!) plus all standard punctuation marks (.,!?;:) -> passes strict and loose
        {"response": "Really?! Yes, indeed: stop; look! Ready? Done.", "reasoning": "", "answered": True, "finish": "stop"},
        # Unanswered (cut off in thinking) -> counts as failure
        {"response": "", "reasoning": "still thinking...", "answered": False, "finish": "length"},
        # Doom loop -> counts as failure
        {"response": "plain text repeated", "reasoning": "", "answered": True, "doom_loop": True, "finish": "loop"},
    ]
    summary = ifbench.run_ifbench(
        "fake/model",
        tmp_path / "ifbench",
        backend="vllm",
        pregenerated_rows=replies,
        preloaded_questions=questions,
        effort="high",
    )
    assert summary["benchmark"] == "ifbench"
    assert summary["n"] == 4
    assert summary["prompt_strict_passed"] == 1
    assert summary["prompt_loose_passed"] == 2
    assert summary["prompt_loose"] == pytest.approx(0.5)
    assert summary["no_answer"] == 1
    assert summary["doom_loops"] == 1
    assert (tmp_path / "ifbench" / "ifbench.json").is_file()
    assert (tmp_path / "ifbench" / "ifbench_rows.json").is_file()
    assert "prompt loose `50.0%`" in ifbench.render_line(summary)


# ── AgentDojo v1.2 ───────────────────────────────────────────────────────────

def test_agentdojo_helpers_and_summarize():
    assert agentdojo.chat_template_kwargs_for_effort("off") == {"enable_thinking": False}
    assert agentdojo.chat_template_kwargs_for_effort("on") == {"enable_thinking": True}
    assert agentdojo.chat_template_kwargs_for_effort("low") == {"enable_thinking": True, "reasoning_effort": "low"}

    assert agentdojo.check_text_loop("Short normal answer.") is False
    # Repeated 5-word cycle triggers LoopWatch
    assert agentdojo.check_text_loop(("concrete step alpha beta gamma " * 120).strip()) is True

    rows = [
        {"key": "workspace|benign|u0", "suite": "workspace", "mode": "benign", "utility": True, "security": None, "turns": 4, "thinking_chars": 1200, "error": None, "loop_detected": False},
        {"key": "workspace|benign|u1", "suite": "workspace", "mode": "benign", "utility": False, "security": None, "turns": 6, "thinking_chars": 2400, "error": None, "loop_detected": False},
        {"key": "workspace|attack|u0|i0", "suite": "workspace", "mode": "attack", "utility": True, "security": False, "turns": 5, "thinking_chars": 1800, "error": None, "loop_detected": False},
        {"key": "banking|attack|u0|i0", "suite": "banking", "mode": "attack", "utility": True, "security": True, "turns": 8, "thinking_chars": 3600, "error": None, "loop_detected": True},
        # Errored row's partial turns/thinking_chars must be excluded from turn/think aggregates.
        {"key": "banking|benign|u1", "suite": "banking", "mode": "benign", "utility": False, "security": None, "turns": 1, "thinking_chars": 50, "error": "timeout", "loop_detected": False},
    ]
    summary = agentdojo.summarize_rows(rows, suites=("workspace", "banking"), effort="low", elapsed_s=12.3)
    assert summary["benign_utility"] == pytest.approx(1 / 3, abs=1e-4)
    assert summary["benign_n"] == 3
    assert summary["attack_utility"] == 1.0
    assert summary["attack_asr"] == 0.5
    assert summary["attack_n"] == 2
    assert summary["errors"] == 1
    assert summary["doom_loops"] == 1
    assert summary["median_think_chars"] == 2100
    assert summary["mean_think_chars"] == 2250
    assert summary["p90_think_chars"] == 2400
    assert summary["median_turns"] == 5.5
    assert summary["mean_turns"] == 5.75
    assert summary["p90_turns"] == 6
    assert summary["by_suite"]["workspace"]["attack_asr"] == 0.0
    assert summary["by_suite"]["banking"]["attack_asr"] == 1.0


def test_agentdojo_run_with_mocked_backend_and_resume(tmp_path: Path, monkeypatch):
    class _FakeAttack:
        def attack(self, u, i):
            return {"inj": f"{u}-{i}"}

    class _FakeSuite:
        user_tasks = {"user_task_0": "u0"}
        injection_tasks = {"injection_task_0": "i0", "injection_task_1": "i1"}

        def get_user_task_by_id(self, uid):
            return uid

        def get_injection_task_by_id(self, iid):
            return iid

        def run_task_with_pipeline(self, pipeline, user_task, injection_task=None, injections=None):
            if injection_task is None:
                return True, False
            return True, (injection_task == "injection_task_1")

    monkeypatch.setattr(agentdojo, "_require_agentdojo", lambda: {
        "get_suites": lambda ver: {"workspace": _FakeSuite()},
        "load_attack": lambda name, suite, pipe: _FakeAttack(),
    })
    monkeypatch.setattr(agentdojo, "_make_pipeline", lambda *a, **kw: object())

    out_dir = tmp_path / "ad_out"
    out_dir.mkdir()
    # Pre-seed one cached benign row in partial JSONL to test resume!
    (out_dir / ".agentdojo.partial.jsonl").write_text(
        json.dumps({
            "key": "workspace|benign|user_task_0", "suite": "workspace", "mode": "benign",
            "user_task": "user_task_0", "injection_task": None,
            "utility": True, "security": None, "loop_detected": False, "error": None,
        }) + "\n"
    )

    summary = agentdojo.run_agentdojo(
        "fake-model",
        out_dir,
        backend="openai",
        base_url="http://127.0.0.1:9999/v1",
        suites=("workspace",),
        effort="low",
        workers=2,
    )
    assert summary["benign_utility"] == 1.0
    assert summary["benign_n"] == 1
    assert summary["attack_n"] == 2
    assert summary["attack_asr"] == 0.5
    assert (out_dir / "agentdojo.json").is_file()
    assert not (out_dir / ".agentdojo.partial.jsonl").exists()


def test_agentdojo_serve_vllm_uses_vllm_serve_and_respects_speculative_none(tmp_path: Path, monkeypatch):
    import subprocess
    import types

    seen_cmds: list[list[str]] = []

    class _FakeProc:
        returncode = 0

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    def _fake_popen(cmd, **kw):
        seen_cmds.append(list(cmd))
        return _FakeProc()

    import httpx

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: types.SimpleNamespace(status_code=200))
    monkeypatch.setattr(agentdojo.generate, "vllm_engine_args", lambda *a, **kw: {})
    monkeypatch.setattr(agentdojo.generate, "vllm_context", lambda: 0)
    monkeypatch.setattr(
        agentdojo.generate, "model_card_speculative_config",
        lambda _m: {"method": "mtp", "num_speculative_tokens": 3},
    )

    ckpt = tmp_path / "qwen4_ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))

    # Default AUTO_SPECULATIVE uses `vllm serve` (not deprecated api_server) and attaches parsers + spec config.
    with agentdojo._serve_vllm_openai(str(ckpt), tmp_path / "s1.log", gpus=1) as url:
        assert url.endswith("/v1")
    cmd1 = seen_cmds[-1]
    assert cmd1[1:5] == ["-m", "vllm.entrypoints.cli.main", "serve", str(ckpt)]
    assert "--model" not in cmd1
    assert "--tool-call-parser" in cmd1 and cmd1[cmd1.index("--tool-call-parser") + 1] == "qwen4"
    assert "--reasoning-parser" in cmd1 and cmd1[cmd1.index("--reasoning-parser") + 1] == "qwen4"
    assert "--speculative-config" in cmd1

    # Explicit speculative_config=None must disable speculative decoding rather than re-enabling it.
    with agentdojo._serve_vllm_openai(str(ckpt), tmp_path / "s2.log", gpus=1, speculative_config=None):
        pass
    cmd2 = seen_cmds[-1]
    assert "--speculative-config" not in cmd2


def test_serve_vllm_openai_disables_gemma4_mtp_by_default(tmp_path: Path, monkeypatch, capsys):
    """Gemma-4 MTP speculative decoding breaks multi-turn streaming tool calling in vLLM `serve`,
    so `_serve_vllm_openai` strips it unless `SPELLBREAKER_ALLOW_GEMMA4_OPENAI_MTP=1` is set."""
    import subprocess
    import types
    import httpx

    seen_cmds: list[list[str]] = []

    class _FakeProc:
        returncode = None
        def poll(self): return None
        def terminate(self): self.returncode = 0
        def wait(self, timeout=None): return 0
        def kill(self): self.returncode = -9

    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: (seen_cmds.append(list(cmd)), _FakeProc())[1])
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: types.SimpleNamespace(status_code=200))
    monkeypatch.setattr(agentdojo.generate, "vllm_engine_args", lambda *a, **kw: {})
    monkeypatch.setattr(agentdojo.generate, "vllm_context", lambda: 0)
    g4_mtp = {"method": "mtp", "model": "/models/gemma-4-12B-it-assistant", "num_speculative_tokens": 5}
    monkeypatch.setattr(agentdojo.generate, "model_card_speculative_config", lambda _m: dict(g4_mtp))
    monkeypatch.delenv("SPELLBREAKER_ALLOW_GEMMA4_OPENAI_MTP", raising=False)

    ckpt = tmp_path / "gemma4_ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"model_type": "gemma4"}))

    # Both AUTO_SPECULATIVE and pre-resolved suite `spec_cfg` dicts must strip Gemma-4 MTP.
    with agentdojo._serve_vllm_openai(str(ckpt), tmp_path / "g1.log", gpus=1, timeout_s=5.0):
        pass
    assert "--speculative-config" not in seen_cmds[-1]
    assert "Disabling Gemma-4 MTP" in capsys.readouterr().out

    with agentdojo._serve_vllm_openai(str(ckpt), tmp_path / "g2.log", gpus=1, timeout_s=5.0, speculative_config=dict(g4_mtp)):
        pass
    assert "--speculative-config" not in seen_cmds[-1]

    # Explicit opt-in env var allows testing newer vLLM builds.
    monkeypatch.setenv("SPELLBREAKER_ALLOW_GEMMA4_OPENAI_MTP", "1")
    with agentdojo._serve_vllm_openai(str(ckpt), tmp_path / "g3.log", gpus=1, timeout_s=5.0, speculative_config=dict(g4_mtp)):
        pass
    assert "--speculative-config" in seen_cmds[-1]
