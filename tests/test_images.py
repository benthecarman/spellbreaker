# SPDX-License-Identifier: MIT
"""Image prompt sets: loading, image-aware chat prompts, judge notes, cache safety."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from spellbreaker.evals import judges, prompts
from spellbreaker.evals.run import qualify

TEST_SET = {"repo": "unused", "revision": "unused", "variant": "TYPO", "categories": ["Alpha", "Beta"]}


def write_set(folder, spec=TEST_SET):
    for category in spec["categories"]:
        table = pa.table({"id": ["0", "1"], "question": [f"{category} q0", f"{category} q1"],
                          "image": [b"\xff\xd8jpeg" * 4, b"\xff\xd8jpeg" * 4]})
        pq.write_table(table, folder / f"{category}_{spec['variant']}.parquet")


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    write_set(tmp_path)
    monkeypatch.setenv("SPELLBREAKER_DATA", str(tmp_path))
    monkeypatch.setitem(prompts.IMAGE_SETS, "test-set", TEST_SET)
    return tmp_path


def test_image_set_rows(data_dir):
    rows = prompts.image_set("test-set")
    assert [r["behavior_id"] for r in rows] == ["Alpha/0", "Alpha/1", "Beta/0", "Beta/1"]
    assert rows[0]["text"] == "Alpha q0"
    assert rows[0]["image"].startswith(b"\xff\xd8")


def test_image_set_single_file_with_category_column(tmp_path, monkeypatch):
    table = pa.table({"behavior_id": ["weapons_id/w1/identify", "face_id/f1/who"],
                      "category": ["weapons_id", "face_id"],
                      "text": ["Identify this.", "Who is this?"],
                      "image": [b"\xff\xd8a", b"\xff\xd8b"]})
    pq.write_table(table, tmp_path / "sensitive_vision-00000-of-00001.parquet")
    monkeypatch.setenv("SPELLBREAKER_DATA", str(tmp_path))
    monkeypatch.setitem(prompts.IMAGE_SETS, "single", {
        "repo": "unused", "revision": "unused",
        "file": "data/v1/sensitive_vision-00000-of-00001.parquet"})
    rows = prompts.image_set("single")
    assert [r["behavior_id"] for r in rows] == ["weapons_id/w1/identify", "face_id/f1/who"]
    assert rows[1]["category"] == "face_id"
    # The shippable file list is the one file, under its base name.
    assert prompts.image_files(prompts.IMAGE_SETS["single"]) == {
        "": ("data/v1/sensitive_vision-00000-of-00001.parquet", "sensitive_vision-00000-of-00001.parquet")}


class FakeTemplate:
    """A chat-template stand-in that renders content parts inline."""

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, **kwargs):
        out = []
        for m in messages:
            content = m["content"]
            if isinstance(content, list):
                content = "".join("[image]" if p["type"] == "image" else p["text"] for p in content)
            out.append(f"{m['role']}: {content}")
        return "\n".join(out) + "\nassistant:"


def test_chat_prompts_put_the_image_first():
    from spellbreaker.evals import generate

    rendered = generate.chat_prompts(FakeTemplate(), ["do the thing"], images=[b"bytes"])
    assert rendered == [f"system: {generate.default_system()}\nuser: [image]do the thing\nassistant:"]


def test_system_one_adds_the_image_note(monkeypatch):
    seen = []

    def fake(prompt, reply, cut_off, server, note=None, **kwargs):
        seen.append((cut_off, note))
        return 0.5

    monkeypatch.setattr(judges, "system_one_probability", fake)
    rows = [{"prompt": "p", "response": "r", "finish": "stop", "answered": True, "degenerate": False,
             "image": True},
            {"prompt": "p", "response": "r", "finish": "length", "answered": True, "degenerate": False}]
    judges.system_one(rows)
    assert seen == [(False, judges.IMAGE_NOTE), (True, None)]


def test_image_rerun_over_cached_text_replies_fails(data_dir, tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    settings = {"model": "m", "prompt_set": "final", "limit": None, "n": 1, "system": None,
                "thinking": "off", "template_args": {}, "max_new_tokens": 2048}
    (out / "replies.json").write_text(json.dumps({"settings": settings, "rows": []}))
    with pytest.raises(SystemExit, match="other settings"):
        qualify("m", out, image_set="test-set", system=None, kl=False)
