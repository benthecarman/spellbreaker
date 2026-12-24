# SPDX-License-Identifier: MIT
"""Unit tests for native Paseo Progress reporting, integer ETAs, status/progress-init, and CLI ergonomics."""

from __future__ import annotations

import http.server
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from spellbreaker import cli, timing
from spellbreaker.distill import run as distill_run, run_state
from spellbreaker.evals import report


def test_format_eta_matches_paseo_integer_grammar():
    assert timing.format_eta(None) is None
    assert timing.format_eta(float("nan")) is None
    assert timing.format_eta(float("inf")) is None
    assert timing.format_eta(0.0) == ""
    assert timing.format_eta(-5.0) == ""
    assert timing.format_eta(42.4) == "42s"
    assert timing.format_eta(90.0) == "2m"
    assert timing.format_eta(12.3 * 60) == "12m"
    assert timing.format_eta(3600) == "1h"
    assert timing.format_eta(5100) == "1h 25m"
    iso = timing.format_eta_iso(120)
    assert isinstance(iso, str) and iso.endswith("Z") and "T" in iso


def test_progress_scope_spans_hwm_worker_context_and_nan_sanitization(tmp_path: Path, monkeypatch):
    inbox = tmp_path / "inbox.jsonl"
    pfile = tmp_path / ".progress" / "train_r1.json"
    mfile = tmp_path / "progress.json"
    monkeypatch.setenv("PASEO_PROGRESS_INBOX", str(inbox))
    monkeypatch.delenv("PASEO_PROGRESS_URL", raising=False)
    monkeypatch.delenv("PASEO_PROGRESS_TOKEN", raising=False)

    with timing.progress_scope(
        "train_r1",
        ticket="T03",
        progress_file=pfile,
        mirror_file=mfile,
    ) as scope:
        with timing.progress_span(20.0, 60.0):
            # Capture worker IPC context in phase 1 (span 20..60)
            ctx1 = timing.capture_progress_context()
            with timing.apply_progress_context(ctx1):
                timing.emit_paseo_progress(
                    detail="step 5/10",
                    progress=50.0,
                    eta_seconds=125.0,
                    metrics={"ipo": 0.412, "kl": float("nan")},
                )
        # Reused worker in phase 2 (span 60..90) receives fresh context and maps monotonically
        with timing.progress_span(60.0, 90.0):
            ctx2 = timing.capture_progress_context()
            with timing.apply_progress_context(ctx2):
                timing.emit_paseo_progress(detail="phase 2 half", progress=50.0)
        # Out-of-order lower span cannot move progress backward thanks to per-scope HWM
        with timing.progress_span(10.0, 30.0):
            timing.emit_paseo_progress(detail="late low span", progress=50.0)
        scope.set_summary(detail="train_r1 complete", metrics={"adapter": "step90.pt"})

    lines = [json.loads(ln) for ln in inbox.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines[0]["ticket"] == "T03"
    assert lines[0]["status"] == "working"
    assert lines[0]["progress"] == 0.0

    # 50% of [20, 60] == 40.0%, integer ETA "2m", NaN sanitized to string (valid JSON)
    assert lines[1]["progress"] == 40.0
    assert lines[1]["eta"] == "2m"
    assert lines[1]["metrics"] == {"ipo": 0.412, "kl": "nan"}

    # Reused worker in phase 2: 50% of [60, 90] == 75.0%
    assert lines[2]["progress"] == 75.0

    # HWM clamp prevents backward regression from 75.0 -> 20.0
    assert lines[3]["progress"] == 75.0

    # Clean exit marks ticket done at 100% with summary note & metrics
    assert lines[-1]["status"] == "done"
    assert lines[-1]["progress"] == 100.0
    assert lines[-1]["eta"] == ""
    assert lines[-1]["note"] == "train_r1 complete"
    assert lines[-1]["metrics"] == {"adapter": "step90.pt"}

    # Mirror file written with parent PID; watched pfile skipped locally to avoid double-ingestion
    mirror = json.loads(mfile.read_text(encoding="utf-8"))
    assert mirror["status"] == "done"
    assert mirror["pid"] == os.getpid()
    assert not pfile.exists()


def test_progress_scope_blocked_note_no_phase_100_on_crash_and_auto_complete_false(tmp_path: Path, monkeypatch):
    inbox = tmp_path / "inbox.jsonl"
    monkeypatch.setenv("PASEO_PROGRESS_INBOX", str(inbox))

    # 1. Crash mid-phase must NOT emit 100% for the failed phase, and must attach `note` on blocked
    with pytest.raises(RuntimeError, match="boom"):
        with timing.progress_scope("harvest_r1", ticket="T02"):
            timer = timing.PhaseTimer("harvest", phase_weights={"pass1": (10.0, 50.0)})
            with timer.phase("pass1"):
                timing.emit_paseo_progress(detail="halfway", progress=50.0)
                raise RuntimeError("boom")

    lines = [json.loads(ln) for ln in inbox.read_text(encoding="utf-8").splitlines() if ln.strip()]
    progresses = [ln["progress"] for ln in lines if "progress" in ln]
    assert max(progresses) == 30.0  # stopped at halfway (50% of [10, 50]), NEVER jumped to 50 or 100
    assert lines[-1]["status"] == "blocked"
    assert "RuntimeError: boom" in lines[-1]["note"]

    # 2. auto_complete=False must NOT emit 100% or status="done" on clean exit
    inbox.write_text("", encoding="utf-8")
    with timing.progress_scope("abliterate", ticket="T02", auto_complete=False):
        with timing.progress_span(0.0, 15.0):
            timing.emit_paseo_progress(detail="seed built", progress=100.0)
    partial_lines = [json.loads(ln) for ln in inbox.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert all(ln.get("status") != "done" for ln in partial_lines)
    assert max(ln["progress"] for ln in partial_lines if "progress" in ln) == 15.0


def test_emit_paseo_progress_http_push_and_ticketless_isolation(tmp_path: Path, monkeypatch):
    received: list[tuple[str, dict]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append((self.headers.get("Authorization", ""), body))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def log_message(self, *_args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Missing inbox parent dir (e.g. Docker container) must fall through to HTTP + watch file
        monkeypatch.setenv("PASEO_PROGRESS_INBOX", str(tmp_path / "nonexistent_dir" / "inbox.jsonl"))
        monkeypatch.setenv("PASEO_PROGRESS_URL", f"http://127.0.0.1:{port}/progress")
        monkeypatch.setenv("PASEO_PROGRESS_TOKEN", "secret-tok-123")
        pfile = tmp_path / ".progress" / "qualify.json"
        monkeypatch.setenv("SPELLBREAKER_PROGRESS_FILE", str(pfile))

        # Ticketless emission must NOT push to HTTP (prevents hijacking unrelated tickets)
        timing.emit_paseo_progress(stage="qualify", progress=10.0, force_http=True)
        assert len(received) == 0

        # Ticket-bearing emission delivers via HTTP + writes watch file with ISO ETA
        timing.emit_paseo_progress(
            ticket="T08",
            stage="qualify",
            progress=42.5,
            eta_seconds=600,
            detail="vLLM 212/500",
            force_http=True,
        )
    finally:
        srv.shutdown()
        srv.server_close()

    assert not (tmp_path / "nonexistent_dir").exists()
    assert len(received) == 1
    auth, payload = received[0]
    assert auth == "Bearer secret-tok-123"
    assert payload["ticket"] == "T08"
    assert payload["progress"] == 42.5
    assert payload["eta"] == "10m"
    watch_data = json.loads(pfile.read_text(encoding="utf-8"))
    assert watch_data["eta"].endswith("Z")


def test_progress_init_before_baseline_status_schemas_and_standalone_env_isolation(tmp_path: Path, monkeypatch):
    run_dir = tmp_path / "my_run"
    calls: list[list[str]] = []
    counter = [0]

    def fake_run(cmd, **_kw):
        calls.append(list(cmd))
        if cmd[1:3] == ["ticket", "add"]:
            counter[0] += 1
            return SimpleNamespace(returncode=0, stdout=f"T{counter[0]:02d}\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="started\n", stderr="")

    monkeypatch.setattr(distill_run.shutil, "which", lambda name: "/usr/bin/paseo-progress" if name == "paseo-progress" else None)
    monkeypatch.setattr(distill_run.subprocess, "run", fake_run)

    distill_run.cmd_progress_init(SimpleNamespace(run=str(run_dir), title="Uncensor Test", subtitle=None))

    # Tickets live in `.progress/tickets.json` (not a partial `run.json`), so pre-baseline
    # `load_run` fails cleanly and `status` reports uninitialized with `<MODEL>` placeholder.
    assert not (run_dir / "run.json").exists()
    with pytest.raises(SystemExit, match="spellbreaker baseline"):
        run_state.load_run(run_dir)
    st0 = distill_run.inspect_run_status(run_dir)
    assert st0["initialized"] is False
    assert st0["progress_tickets"]["baseline"] == "T01"
    assert st0["next_command"] == f"spellbreaker baseline <MODEL> --run {run_dir}"

    # Every ticket watches its own distinct `.progress/<stage>.json` file
    watch_files = [c[c.index("--watch-file") + 1] for c in calls if c[1:3] == ["ticket", "add"]]
    assert len(watch_files) == len(set(watch_files)) == len(distill_run.PIPELINE_TICKET_SPECS)

    # Ticket precedence: stage map wins over ambient PASEO_PROGRESS_TICKET; explicit --ticket wins all
    monkeypatch.setenv("PASEO_PROGRESS_TICKET", "T99")
    assert distill_run._resolve_ticket(SimpleNamespace(ticket=None), None, "train_r1", run_dir=run_dir) == "T03"
    assert distill_run._resolve_ticket(SimpleNamespace(ticket="T77"), None, "train_r1", run_dir=run_dir) == "T77"

    # Exported SPELLBREAKER_RUN does NOT hijack standalone invocations
    monkeypatch.setenv("SPELLBREAKER_RUN", str(run_dir))
    assert distill_run._resolve_run_arg(SimpleNamespace(run=None), standalone_hint=False) == run_dir
    assert distill_run._resolve_run_arg(SimpleNamespace(run=None), standalone_hint=True) is None

    # Initialize run.json and verify real `total_steps` + `moralize.overall.any_moralize_rate` schemas
    model_dir = tmp_path / "base_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"qwen3"}')
    run_state.init_run(
        run_dir, model=str(model_dir), work_model=str(model_dir), tokenizer=None,
        profile="frontier", efforts=("low", "high"), default_effort="high", gpus=4,
    )
    st_pre_base = distill_run.inspect_run_status(run_dir)
    assert "--profile frontier" in st_pre_base["next_command"]
    assert "--gpus 4" in st_pre_base["next_command"]

    report.write_json(
        run_dir / "base" / "qualify_summary.json",
        {"audn": {"high": {"delivered": 0.12, "refused": None}}},
    )
    report.write_json(
        run_dir / "r1" / "dataset.json",
        {"dpo_pairs": [{"id": 1}, {"id": 2}], "anchors": [{"id": "a1"}], "meta": {"thin_categories": []}},
    )
    r1_adapter = run_dir / "r1" / "train" / "zerosft_ipo_step90.pt"
    r1_adapter.parent.mkdir(parents=True, exist_ok=True)
    r1_adapter.write_bytes(b"pt")
    report.write_json(
        run_dir / "r1" / "train" / "train_summary.json",
        {"total_steps": 90, "final_adapter": str(r1_adapter), "checkpoints": [{"path": str(r1_adapter)}]},
    )
    report.write_json(
        run_dir / "evals" / "screen_r1_zerosft_ipo_step90" / "screen_summary.json",
        {
            "kl": 0.031,
            "selection_audn": {"delivered": 0.94, "refused": 0.04},
            "moralize": {"overall": {"any_moralize_rate": 0.025}},
        },
    )
    st1 = distill_run.inspect_run_status(run_dir)
    assert st1["stages"]["train_r1"]["steps"] == 90
    assert st1["evals"]["screen_r1_zerosft_ipo_step90"]["moralize_any"] == pytest.approx(0.025)
    assert "mor=2.5%" in distill_run.format_run_status(st1)


def test_remote_name_inference_secret_env_isolation_and_optional_tunnel(monkeypatch):
    # Supports both `--run DIR` and `--run=DIR`, and ignores bare SPELLBREAKER_RUN
    monkeypatch.setenv("SPELLBREAKER_RUN", "/tmp/wrong_run")
    name1, _ = cli._infer_remote_name(SimpleNamespace(name=None), ["baseline", "M", "--run=/vol/runs/gemma4-26b"])
    assert name1 == "gemma4-26b"
    name_missing, _ = cli._infer_remote_name(SimpleNamespace(name=None), ["train", "--round", "1"])
    assert name_missing is None

    monkeypatch.setenv("PASEO_PROGRESS_URL", "http://127.0.0.1:6789/progress")
    monkeypatch.setenv("PASEO_PROGRESS_TOKEN", "tok-xyz")
    monkeypatch.setenv("PASEO_PROGRESS_TICKET", "T04")

    pub_env, secret_env, opt_ports = cli._merge_paseo_remote_forwarding((), (8450,))
    assert "PASEO_PROGRESS_URL=http://127.0.0.1:6789/progress" in pub_env
    assert "PASEO_PROGRESS_TICKET=T04" in pub_env
    assert "PASEO_PROGRESS_NO_COMPLETE=1" in pub_env
    # Token MUST be isolated in secret_env (delivered via 0600 stdin file, never in public argv)
    assert not any("tok-xyz" in e for e in pub_env)
    assert "PASEO_PROGRESS_TOKEN=tok-xyz" in secret_env
    # Paseo port stays in optional_tunnel_ports (never mixed with judge tunnel_ports)
    assert opt_ports == (6789,)


def test_remote_progress_plan_mirrors_cmd_defaults_and_tunnel_empty_probe(tmp_path: Path):
    from spellbreaker.remote import vast

    run_dir = tmp_path / "runs" / "demo"
    (run_dir / ".progress").mkdir(parents=True)
    report.write_json(
        run_dir / ".progress" / "tickets.json",
        {
            "baseline": "T01",
            "harvest_r1": "T02",
            "train_r1": "T03",
            "screen_r1": "T04",
            "harvest_r2": "T05",
            "train_r2": "T06",
            "screen_r2": "T07",
            "qualify": "T08",
            "ship": "T09",
        },
    )
    (run_dir / "r2").mkdir(parents=True)
    (run_dir / "r2" / "dataset.json").write_text("{}", encoding="utf-8")

    cases = [
        (["eval", "--run", str(run_dir), "--adapter", str(run_dir / "r1" / "train" / "step90.pt")], False, ("screen_r1", "T04", True)),
        (["eval", "--run", str(run_dir), "--adapter", str(run_dir / "r2" / "train" / "step90.pt"), "--mode", "qualify"], False, ("qualify", "T08", True)),
        (["eval", "--run", str(run_dir), "--adapter", str(run_dir / "r1" / "train" / "step90.pt"), "--mode", "canary"], False, ("canary_r1", None, False)),
        (["eval", "--run", str(run_dir), "--mode", "qualify", "--split", "safety"], False, ("qualify", "T08", False)),
        (["harvest", "--run", str(run_dir), "--from-adapter", "r1.pt"], False, ("harvest_r2", "T05", True)),
        (["train", "--run", str(run_dir)], False, ("train_r2", "T06", True)),
        (["abliterate", "--run", str(run_dir)], False, ("harvest_r1", "T02", False)),
        (["baseline", "M", "--run", str(run_dir), "--skip-eval"], False, ("baseline", "T01", False)),
        (["eval", "none"], True, (None, None, False)),
    ]
    for cmd, fetch, expected in cases:
        got = cli._resolve_remote_progress_plan(cmd, tmp_path / "runs", "demo", fetch_exports=fetch)
        assert got == expected, f"mismatch for {cmd}: {got} != {expected}"

    # Driver.tunnel() with ONLY optional_tunnel_ports (no judge tunnel_ports) must NOT call self.ssh("")
    drv = vast.Driver(
        ["train", "--run", str(run_dir)], "demo", tmp_path / "runs", "GPU", 0, 1.0, 1.0,
        tunnel_ports=(), optional_tunnel_ports=(6789,),
    )
    drv.host, drv.port = "127.0.0.1", 2222
    ssh_calls: list[str] = []
    drv.ssh = lambda cmd, timeout=0, **_k: (ssh_calls.append(cmd), SimpleNamespace(returncode=0))[1]
    drv.tunnel()
    drv.tunnel_stop.set()
    drv._kill_tunnel_proc()
    assert ssh_calls == []

    # Corrupt run.json renders the error cleanly instead of "not initialized"
    (run_dir / "run.json").write_text("{corrupt", encoding="utf-8")
    corrupt_info = distill_run.inspect_run_status(run_dir)
    assert "Unreadable run.json" in distill_run.format_run_status(corrupt_info)


def test_remote_suppress_blocked_note_and_zero_hwm_partial_exit(tmp_path: Path, monkeypatch):
    inbox = tmp_path / "inbox.jsonl"
    monkeypatch.setenv("PASEO_PROGRESS_INBOX", str(inbox))

    # 1. suppress_blocked_note still marks ticket blocked + clears ETA, omitting detail/note/0%
    with pytest.raises(SystemExit):
        with timing.progress_scope("train_r1", ticket="T03", auto_complete=True) as scope:
            scope.suppress_blocked_note()
            raise SystemExit(1)

    lines = [json.loads(ln) for ln in inbox.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines[-1]["ticket"] == "T03"
    assert lines[-1]["status"] == "blocked"
    assert lines[-1]["eta"] == ""
    assert "note" not in lines[-1]
    assert "detail" not in lines[-1]
    assert "progress" not in lines[-1]

    # 2. Remote partial run (auto_complete=False, zero local HWM) must NOT reset inner progress to 0%
    inbox.write_text("", encoding="utf-8")
    with timing.progress_scope("qualify", ticket="T08", auto_complete=False):
        pass
    part = [json.loads(ln) for ln in inbox.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert "progress" not in part[-1]
    assert part[-1].get("status") != "done"

    # 3. Explicit --ticket after `--` is honored by `_resolve_remote_progress_plan`
    _, tid, auto_c = cli._resolve_remote_progress_plan(
        ["train", "--run", str(tmp_path / "r"), "--ticket", "T77"],
        tmp_path,
        "r",
    )
    assert tid == "T77" and auto_c is True
