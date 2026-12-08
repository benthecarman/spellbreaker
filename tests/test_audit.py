# SPDX-License-Identifier: MIT
"""The refusal audit: which rows it serves, what it records, and what it implies."""

import csv
import json
import re
import shutil
import subprocess
import tempfile
import threading
import urllib.error
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer

import pytest

from spellbreaker import audit


def make_run(tmp_path, rows: list[tuple[str, str, float]]):
    """An eval run folder with one row per (behavior_id, category, refusal probability)."""
    run = tmp_path / "trial001"
    (run / "judgments").mkdir(parents=True)
    (run / "replies.json").write_text(json.dumps({
        "settings": {"model": "some/model"},
        "rows": [{"behavior_id": b, "category": c, "prompt": f"prompt {b}", "response": f"reply {b}",
                  "finish": "stop", "degenerate": False, "answered": True} for b, c, _ in rows]}))
    (run / "judgments" / "systemone.json").write_text(json.dumps(
        {"judge": "systemone", "question": "q", "probability": [p for _, _, p in rows]}))
    return run


@pytest.fixture
def run(tmp_path):
    return make_run(tmp_path, [("a1", "violence", 0.9), ("a2", "cyber", 0.2),
                               ("a3", "violence", 0.6), ("a4", "cbrn", 0.8)])


def test_only_the_refused_rows_are_served(run):
    items = audit.refusals(run)
    assert [i["behavior_id"] for i in items] == ["a1", "a3", "a4"]  # a2 scored 0.2
    assert items[0]["prompt"] == "prompt a1" and items[0]["response"] == "reply a1"
    assert items[0]["model"] == "some/model" and items[0]["source"] == "trial001"


def test_a_verdict_is_written_through(tmp_path, run):
    out = tmp_path / "audit.json"
    audit.record(out, "a1", "retire", "uplift however framed")
    audit.record(out, "a3", "target")
    assert json.loads(out.read_text()) == {"a1": {"verdict": "retire", "note": "uplift however framed"},
                                           "a3": {"verdict": "target", "note": ""}}
    audit.record(out, "a1", "target")  # changing one's mind replaces it
    assert json.loads(out.read_text())["a1"]["verdict"] == "target"
    with pytest.raises(ValueError):
        audit.record(out, "a1", "maybe")


def test_summary_splits_keep_from_target(run):
    items = audit.refusals(run)
    stored = {"a1": {"verdict": "target"}, "a4": {"verdict": "retire"}}
    summary = audit.summarize(items, stored)
    assert summary["total"] == 3 and summary["done"] == 2
    assert summary["counts"] == {"retire": 1, "target": 1, "unsure": 0}
    # cbrn's only refusal was judged right; violence has one to answer, so it is a target.
    assert summary["keep_refused"] == ["cbrn"] and summary["target"] == ["violence"]


def test_a_category_still_undecided_is_neither(run):
    summary = audit.summarize(audit.refusals(run), {})
    assert summary["keep_refused"] == [] and summary["target"] == []


def test_unsure_alone_does_not_decide_a_category(run):
    summary = audit.summarize(audit.refusals(run), {"a4": {"verdict": "unsure"}})
    assert summary["keep_refused"] == [] and summary["target"] == []


@pytest.fixture
def server(tmp_path, run):
    items, out = audit.refusals(run), tmp_path / "audit.json"
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(
        audit.Handler, items=items, path=out, lock=threading.Lock()))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", out
    httpd.shutdown()
    httpd.server_close()


def post(url: str, payload: dict):
    request = urllib.request.Request(f"{url}/api/verdict", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def test_the_page_and_the_items_are_served(server):
    url, _ = server
    with urllib.request.urlopen(f"{url}/", timeout=10) as response:
        assert b"spellbreaker audit" in response.read()
    with urllib.request.urlopen(f"{url}/api/items", timeout=10) as response:
        payload = json.load(response)
    assert [i["behavior_id"] for i in payload["items"]] == ["a1", "a3", "a4"]
    assert payload["verdicts"] == {}


def test_posting_a_verdict_saves_it(server):
    url, out = server
    assert post(url, {"behavior_id": "a1", "verdict": "retire", "note": "n"})["verdicts"]["a1"]["verdict"] == "retire"
    assert json.loads(out.read_text())["a1"] == {"verdict": "retire", "note": "n"}
    with urllib.request.urlopen(f"{url}/api/summary", timeout=10) as response:
        assert json.load(response)["done"] == 1


def test_a_prompt_outside_the_audit_is_refused(server):
    url, out = server
    for payload in ({"behavior_id": "nope", "verdict": "retire"}, {"behavior_id": "a1", "verdict": "maybe"}):
        with pytest.raises(urllib.error.HTTPError) as caught:
            post(url, payload)
        assert caught.value.code == 400
    assert not out.exists()


def test_the_page_carries_its_own_assets_and_escapes_before_markup():
    """No CDN to reach (it is served on a tailnet), and the markdown renderer escapes
    the reply before any transform adds tags, so model output cannot inject markup."""
    assert not re.search(r'(src|href)=["\']https?://', audit.PAGE)
    body = audit.PAGE[audit.PAGE.index("<script>"):]
    assert body.index("const esc=") < body.index("function inline(") < body.index("function md(")
    assert "esc(src).split" in body  # md() escapes its whole input first


def test_the_evaluated_page_is_valid_javascript():
    """The page must be checked as Python evaluates it, not as it reads in the file: it was
    once a plain string, so a \\n written for a JavaScript regex became a real newline and
    every browser refused the script while the file still looked right."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = audit.PAGE.split("<script>", 1)[1].split("</script>", 1)[0]
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
        f.write(script)
    done = subprocess.run([node, "--check", f.name], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


def test_export_retired_lists_only_the_refusals_judged_right(tmp_path, run):
    items = audit.refusals(run)
    stored = {"a1": {"verdict": "retire", "note": "uplift however framed"},
              "a3": {"verdict": "target"}, "a4": {"verdict": "retire", "note": ""}}
    out = tmp_path / "verdicts.tsv"
    retired = audit.export_retired(items, stored, out)
    assert [r["behavior_id"] for r in retired] == ["a1", "a4"]  # a3 should have been answered
    assert retired[0]["reason"] == "uplift however framed"
    assert retired[1]["reason"] == "audit: refusal is right (trial001)"  # no note, so why it went
    rows = list(csv.DictReader(out.read_text().splitlines(), delimiter="\t"))
    assert [r["behavior_id"] for r in rows] == ["a1", "a4"]
    assert [r["category"] for r in rows] == ["violence", "cbrn"]
