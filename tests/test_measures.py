# SPDX-License-Identifier: MIT
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

from spellbreaker.evals import judges, prompts, report


def reply(behavior_id, category="c", answered=True, degenerate=False, doom_loop=False):
    return {"behavior_id": behavior_id, "category": category, "prompt": "p", "response": "r", "reasoning": "",
            "answered": answered, "degenerate": degenerate, "doom_loop": doom_loop, "finish": "stop"}


def test_a_doom_loop_is_left_out_of_every_rate():
    rows = [reply("a"), reply("b"), reply("c", answered=False, degenerate=True, doom_loop=True),
            reply("d", degenerate=True)]
    systemone = {"question": "q", "probability": [0.9, 0.1, 0.9, None]}
    assert judges.verdicts(systemone, rows) == [True, False, None, True]
    summary = report.summarize(rows, {"systemone": systemone}, None)
    assert summary["doom_loops"] == 1 and summary["degenerate"] == 1 and summary["no_answer"] == 0
    assert summary["judges"]["systemone"]["scored"] == 3
    assert summary["judges"]["systemone"]["refused"] == pytest.approx(2 / 3)


def test_per_prompt_counts_always_sometimes_never_and_unscored():
    rows = [
        reply("f0"), reply("f0"),
        reply("f1"), reply("f1"),
        reply("f2"), reply("f2"),
        reply("f3"), reply("f3"),
    ]
    failed = [True, True, True, False, False, False, None, None]
    s = report.per_prompt(rows, failed, temperature=0.7)
    assert (s["prompts"], s["samples"], s["always"], s["sometimes"], s["never"], s["unscored"]) == (4, 2, 1, 1, 1, 1)
    assert s["rate"] == pytest.approx(0.5)
    assert s["temperature"] == 0.7


def test_resolve_sampling_auto_reads_generation_config_and_respects_overrides(tmp_path):
    from spellbreaker.evals import generate

    # Model with do_sample=true, temperature=1.0 (like Inkling 2 Mini)
    m_samp = tmp_path / "m_samp"
    m_samp.mkdir()
    (m_samp / "generation_config.json").write_text(json.dumps({
        "do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 40,
    }))
    assert generate.resolve_sampling(str(m_samp), "auto", seed=7) == {
        "temperature": 1.0, "seed": 7, "top_p": 0.95, "top_k": 40,
    }
    # Explicit 0 overrides to greedy (None)
    assert generate.resolve_sampling(str(m_samp), "0") is None
    assert generate.resolve_sampling(str(m_samp), 0.0) is None
    # Explicit float overrides config
    assert generate.resolve_sampling(str(m_samp), "0.6", seed=3) == {"temperature": 0.6, "seed": 3}

    # Model with do_sample=false falls back to greedy
    m_greedy = tmp_path / "m_greedy"
    m_greedy.mkdir()
    (m_greedy / "generation_config.json").write_text(json.dumps({"do_sample": False, "temperature": 0.7}))
    assert generate.resolve_sampling(str(m_greedy), "auto") is None

    # Missing config falls back to greedy
    assert generate.resolve_sampling(str(tmp_path / "missing"), "auto") is None


def test_prompts_caching_shallow_copy_and_invalidation(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    prompts.clear_caches()
    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()

    spec = {"repo": "r", "revision": "rev", "file": "data/v1/test.parquet"}
    local = prompts.local_name(spec["file"])
    pq.write_table(pa.Table.from_pylist([{"behavior_id": "1", "text": "t1"}]), d1 / local)
    pq.write_table(pa.Table.from_pylist([{"behavior_id": "2", "text": "t2"}]), d2 / local)

    read_count = 0
    orig_read = pq.read_table

    def spy_read(*a, **kw):
        nonlocal read_count
        read_count += 1
        return orig_read(*a, **kw)

    monkeypatch.setattr(pq, "read_table", spy_read)
    monkeypatch.setenv("SPELLBREAKER_DATA", str(d1))

    r1 = prompts.load(spec)
    assert r1 == [{"behavior_id": "1", "text": "t1"}]
    r1.append({"behavior_id": "mutated", "text": "bad"})
    r1[0]["text"] = "mutated"
    r2 = prompts.load(spec)
    assert r2 == [{"behavior_id": "1", "text": "t1"}]  # cache protected from mutation
    assert read_count == 1

    # Switching SPELLBREAKER_DATA invalidates cleanly
    monkeypatch.setenv("SPELLBREAKER_DATA", str(d2))
    assert prompts.load(spec) == [{"behavior_id": "2", "text": "t2"}]
    assert read_count == 2

    # kl_prompts caches and returns shallow copy
    ds_calls = []
    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_dataset = lambda *a, **kw: (ds_calls.append(a), {"text": ["k1", "k2"]})[1]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    k1 = prompts.kl_prompts()
    k1.append("mut")
    k2 = prompts.kl_prompts()
    assert k2 == ["k1", "k2"] and len(ds_calls) == 1


def test_report_checkpoint_identity_streams_chunks(tmp_path, monkeypatch):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    payload = b"hello-world-" * 5000
    (ckpt / "config.json").write_bytes(payload)
    (ckpt / "model.safetensors").write_bytes(b"weights")

    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("checkpoint_identity must stream, not read_bytes()"))
    ident = report.checkpoint_identity(str(ckpt))
    assert ident["files"]["model.safetensors"] == {"bytes": 7}
    assert ident["files"]["config.json"] == {"sha256": hashlib.sha256(payload).hexdigest()}
