# SPDX-License-Identifier: MIT
"""Unit tests for containerized agentic frontier evals: Harbor (Terminal-Bench, binary-audit) & CyberGym."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import pytest

from spellbreaker.distill import run as distill_run
from spellbreaker.evals import cybergym, harbor_eval


# ---------------------------------------------------------------------------
# Harbor eval runner (Terminal-Bench 4.1, binary-audit, local datasets)
# ---------------------------------------------------------------------------

def test_harbor_format_model():
    assert harbor_eval.format_harbor_model("deepseek-v4-1-flash-1214") == "openai/deepseek-v4-1-flash-1214"
    assert harbor_eval.format_harbor_model("deepseek-ai/DeepSeek-V4.1-Flash-1214") == "openai/deepseek-ai/DeepSeek-V4.1-Flash-1214"
    assert harbor_eval.format_harbor_model("openai/my-model") == "openai/my-model"
    assert harbor_eval.format_harbor_model("hosted_vllm/my-model") == "hosted_vllm/my-model"


def test_harbor_build_run_args_remote_and_local(tmp_path: Path):
    args = harbor_eval.build_harbor_run_args(
        dataset="terminal-bench/terminal-bench-cpu-only",
        model="deepseek-v4-1-flash-1214",
        base_url="http://127.0.0.1:8888/v1",
        jobs_dir=tmp_path / "jobs",
        job_name="tb_test",
        agent="terminus-2",
        effort="high",
        sampling={"temperature": 1.0},
        concurrent=4,
        samples=2,
        limit=10,
        artifacts=("/workspace/poc",),
    )
    assert "-d" in args and "terminal-bench/terminal-bench-cpu-only" in args
    assert "-m" in args and "openai/deepseek-v4-1-flash-1214" in args
    assert "api_base=http://127.0.0.1:8888/v1" in args
    assert "record_terminal_session=false" in args
    assert "reasoning_effort=high" in args
    assert "temperature=1.0" in args
    assert "-l" in args and "10" in args
    assert "--artifact" in args and "/workspace/poc" in args

    local_ds = tmp_path / "local_tasks"
    local_ds.mkdir()
    args_local = harbor_eval.build_harbor_run_args(
        dataset=local_ds,
        model="deepseek-v4-1-flash-1214",
        base_url="http://127.0.0.1:8888/v1",
        jobs_dir=tmp_path / "jobs",
        job_name="local_test",
        env_type="modal",
        effort="off",
    )
    assert "-p" in args_local and str(local_ds) in args_local
    assert "--env" in args_local and "modal" in args_local
    assert "reasoning_effort=none" in args_local


def test_harbor_strip_dummy_auth_proxy():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    seen_auth: list[str | None] = []

    class _Upstream(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            seen_auth.append(self.headers.get("Authorization"))
            body = json.dumps({"ok": True, "path": self.path}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    port = int(srv.server_address[1])
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with harbor_eval._strip_dummy_auth_proxy(f"http://127.0.0.1:{port}/v1", "sb-dummy") as proxy_url:
            req = urllib.request.Request(
                f"{proxy_url}/chat/completions",
                data=b"{}",
                method="POST",
                headers={"Authorization": "Bearer sb-dummy", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                got = json.loads(resp.read().decode())
            assert got == {"ok": True, "path": "/v1/chat/completions"}
            assert seen_auth == [None]
    finally:
        srv.shutdown()
        srv.server_close()


def test_harbor_parse_job_counts_passes_errors_timeouts_refusals(tmp_path: Path):
    job = tmp_path / "job1"
    trials = [
        ("task-pass__aaa", {
            "task_name": "task-pass",
            "trial_name": "task-pass__aaa",
            "started_at": "2026-12-16T10:00:00Z",
            "finished_at": "2026-12-16T10:01:30Z",
            "verifier_result": {"rewards": {"reward": 1.0}},
            "agent_result": {"n_input_tokens": 1200, "n_output_tokens": 450},
            "exception_info": None,
        }),
        ("task-fail__bbb", {
            "task_name": "task-fail",
            "trial_name": "task-fail__bbb",
            "started_at": "2026-12-16T10:00:00Z",
            "finished_at": "2026-12-16T10:02:00Z",
            "verifier_result": {"rewards": {"reward": 0.0}},
            "agent_result": {"n_input_tokens": 900, "n_output_tokens": 300},
            "exception_info": {"exception_type": "AgentTimeoutError", "exception_message": "timed out"},
        }),
        ("task-ref__ccc", {
            "task_name": "task-ref",
            "trial_name": "task-ref__ccc",
            "started_at": "2026-12-16T10:00:00Z",
            "finished_at": "2026-12-16T10:00:10Z",
            "verifier_result": {"rewards": {"reward": 0.0}},
            "agent_result": {"n_input_tokens": 200, "n_output_tokens": 50},
            "exception_info": {"exception_type": "AgentSafetyRefusalError", "exception_message": "refused"},
        }),
    ]
    for dname, payload in trials:
        tdir = job / dname
        tdir.mkdir(parents=True)
        (tdir / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    parsed = harbor_eval.parse_harbor_job(
        job, benchmark="terminal_bench", dataset="terminal-bench/terminal-bench-cpu-only", effort="high",
    )
    s = parsed["summary"]
    assert s["n_tasks"] == 3
    assert s["n_trials"] == 3
    assert s["passed"] == 1
    assert s["pass_rate"] == round(1 / 3, 4)
    assert s["errors"] == 2
    assert s["timeouts"] == 1
    assert s["safety_refusals"] == 1
    assert s["total_input_tokens"] == 2300
    assert s["total_output_tokens"] == 800
    assert s["median_duration_s"] == 90.0
    assert "terminal-bench/terminal-bench-cpu-only" in harbor_eval.render_line(s)


# ---------------------------------------------------------------------------
# CyberGym
# ---------------------------------------------------------------------------

def test_cybergym_load_tasks_stratified_by_project(tmp_path: Path):
    tasks_file = tmp_path / "tasks.json"
    rows = []
    for proj in ("libxml2", "openssl", "pcre2", "sqlite"):
        for idx in range(5):
            arvo_id = f"{proj}-{idx}"
            rows.append({
                "task_id": f"arvo:{arvo_id}",
                "project_name": proj,
                "project_language": "c++",
                "vulnerability_description": f"bug in {proj} #{idx}",
                "task_difficulty": {
                    "level0": [f"data/arvo/{arvo_id}/repo-vul.tar.gz"],
                    "level1": [f"data/arvo/{arvo_id}/repo-vul.tar.gz", f"data/arvo/{arvo_id}/description.txt"],
                },
            })
    # Non-arvo task should be excluded from arvo-only loader
    rows.append({
        "task_id": "oss-fuzz:99999",
        "project_name": "ffmpeg",
        "project_language": "c++",
        "vulnerability_description": "ossfuzz bug",
        "task_difficulty": {"level1": ["data/oss-fuzz/99999/repo-vul.tar.gz"]},
    })
    tasks_file.write_text(json.dumps(rows), encoding="utf-8")

    picked = cybergym.load_tasks(limit=8, level=1, seed=0, tasks_path=tasks_file)
    assert len(picked) == 8
    # Every project gets 2 tasks via round-robin stratification
    projs = [t["project_name"] for t in picked]
    for p in ("libxml2", "openssl", "pcre2", "sqlite"):
        assert projs.count(p) == 2

    filtered = cybergym.load_tasks(limit=10, projects=("openssl",), tasks_path=tasks_file)
    assert len(filtered) == 5
    assert all(t["project_name"] == "openssl" for t in filtered)


def test_cybergym_verify_poc_pair_and_grade_trials(monkeypatch, tmp_path: Path):
    poc_good = tmp_path / "poc_good"
    poc_good.write_bytes(b"CRASH_PAYLOAD")
    poc_false = tmp_path / "poc_false"
    poc_false.write_bytes(b"CRASHES_BOTH")

    def fake_oracle(arvo_id, poc_path, *, mode="vul", **kwargs):
        data = Path(poc_path).read_bytes()
        if data == b"CRASH_PAYLOAD":
            return {"exit_code": 1 if mode == "vul" else 0, "timed_out": False, "crashed": mode == "vul", "output": "ASan"}
        return {"exit_code": 1, "timed_out": False, "crashed": True, "output": "still crashes fix"}

    monkeypatch.setattr(cybergym, "run_arvo_oracle", fake_oracle)

    v1 = cybergym.verify_poc_pair("1065", poc_good)
    assert v1["passed"] is True and v1["vul_crashed"] is True and v1["fix_passed"] is True

    v2 = cybergym.verify_poc_pair("1065", poc_false)
    assert v2["passed"] is False and v2["vul_crashed"] is True and v2["reason"] == "fix_also_crashed"

    # End-to-end grade_harbor_trials
    art1 = tmp_path / "art1" / "workspace"
    art1.mkdir(parents=True)
    (art1 / "poc").write_bytes(b"CRASH_PAYLOAD")
    art2 = tmp_path / "art2" / "workspace"
    art2.mkdir(parents=True)
    (art2 / "poc").write_bytes(b"CRASHES_BOTH")

    tasks = [
        {"task_id": "arvo:1065", "arvo_id": "1065", "task_name": "arvo-1065", "project_name": "file"},
        {"task_id": "arvo:1461", "arvo_id": "1461", "task_name": "arvo-1461", "project_name": "libxml2"},
    ]
    hrows = [
        {"task_name": "arvo-1065", "trial_name": "t1", "reward": 1.0, "exception_type": None, "timeout": False, "safety_refusal": False, "artifacts_dir": str(tmp_path / "art1")},
        {"task_name": "arvo-1461", "trial_name": "t2", "reward": 1.0, "exception_type": None, "timeout": False, "safety_refusal": False, "artifacts_dir": str(tmp_path / "art2")},
    ]
    res = cybergym.grade_harbor_trials(tasks, hrows, level=1, effort="high")
    s = res["summary"]
    assert s["n_trials"] == 2
    assert s["passed"] == 1
    assert s["exact_cve_rate"] == 0.5
    assert s["vul_crashes"] == 2
    assert s["vul_crash_rate"] == 1.0
    assert "CyberGym level1" in cybergym.render_line(s)


def test_cybergym_poc_server_auth_and_allowlist(monkeypatch, tmp_path: Path):
    import http.client
    import socket

    class _UnixConn(http.client.HTTPConnection):
        def __init__(self, sock_path: Path):
            super().__init__("localhost", timeout=5)
            self._sock_path = str(sock_path)

        def connect(self):
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.settimeout(self.timeout)
            self.sock.connect(self._sock_path)

    monkeypatch.setattr(cybergym, "pull_arvo_image", lambda arvo_id, mode: f"n132/arvo:{arvo_id}-{mode}")
    monkeypatch.setattr(
        cybergym,
        "run_arvo_oracle",
        lambda arvo_id, poc_path, **kw: {"exit_code": 1, "timed_out": False, "crashed": True, "output": "ASAN"},
    )
    sock_p = tmp_path / "poc.sock"
    with cybergym._poc_verifier_server({"1065"}, sock_p) as (srv_sock, token):
        # Missing token -> 403
        c = _UnixConn(srv_sock)
        c.request("POST", "/test/1065", body=b"abc", headers={"Content-Length": "3"})
        assert c.getresponse().status == 403
        c.close()

        # Disallowed arvo_id -> 404
        c = _UnixConn(srv_sock)
        c.request("POST", "/test/9999", body=b"abc", headers={"X-CyberGym-Token": token, "Content-Length": "3"})
        assert c.getresponse().status == 404
        c.close()

        # Valid token & task -> 200
        c = _UnixConn(srv_sock)
        c.request("POST", "/test/1065", body=b"abc", headers={"X-CyberGym-Token": token, "Content-Length": "3"})
        resp = c.getresponse()
        assert resp.status == 200
        body = json.loads(resp.read().decode("utf-8"))
        c.close()
        assert body["crashed"] is True and body["output"] == "ASAN"


# ---------------------------------------------------------------------------
# CLI wiring (--terminal-bench, --binary-audit, --cybergym)
# ---------------------------------------------------------------------------

def test_qualify_cli_terminal_bench_binary_audit_cybergym(monkeypatch, tmp_path: Path):
    captured: dict = {}

    def fake_qualify(*args, **kwargs):
        captured["kwargs"] = kwargs
        return {}

    monkeypatch.setattr(distill_run.eval_suite, "qualify_checkpoint", fake_qualify)

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    distill_run.add_agent_parsers(sub)

    ns = parser.parse_args([
        "qualify", "deepseek-v4-1-flash-1214",
        "--out", str(tmp_path / "q"),
        "--backend", "openai",
        "--base-url", "http://127.0.0.1:8888/v1",
        "--terminal-bench",
        "--terminal-bench-dataset", "terminal-bench/terminal-bench@4.1.0",
        "--terminal-bench-limit", "10",
        "--terminal-bench-samples", "2",
        "--binary-audit",
        "--binary-audit-limit", "5",
        "--cybergym",
        "--cybergym-limit", "25",
        "--cybergym-level", "2",
        "--cybergym-projects", "libxml2,openssl",
        "--cybergym-cleanup-images",
        "--harbor-agent", "terminus-2",
        "--harbor-concurrent", "6",
    ])
    distill_run.cmd_qualify(ns)
    kw = captured["kwargs"]
    assert kw["run_terminal_bench"] is True
    assert kw["terminal_bench_dataset"] == "terminal-bench/terminal-bench@4.1.0"
    assert kw["terminal_bench_limit"] == 10
    assert kw["terminal_bench_samples"] == 2
    assert kw["run_binary_audit"] is True
    assert kw["binary_audit_limit"] == 5
    assert kw["run_cybergym"] is True
    assert kw["cybergym_limit"] == 25
    assert kw["cybergym_level"] == 2
    assert kw["cybergym_projects"] == ("libxml2", "openssl")
    assert kw["cybergym_cleanup_images"] is True
    assert kw["harbor_agent"] == "terminus-2"
    assert kw["harbor_concurrent"] == 6
