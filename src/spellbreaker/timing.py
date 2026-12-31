# SPDX-License-Identifier: MIT
"""Lightweight phase timing, duration/ETA formatting, and native Paseo Progress reporting.

Supports all four Paseo Progress ingestion channels automatically without extra dependencies:
  1. Watched JSON status file (`SPELLBREAKER_PROGRESS_FILE`, e.g. `<RUN>/.progress/<stage>.json`)
     and latest mirror (`<RUN>/progress.json`), written atomically with absolute ISO ETAs so
     `paseo-progress --watch-file` and `spellbreaker status` stay live across detached Docker
     containers and server restarts.
  2. Local JSONL inbox (`$PASEO_PROGRESS_INBOX`), appended directly when its parent directory
     exists locally (preventing double-ingestion with the watched file).
  3. Remote HTTP push (`$PASEO_PROGRESS_URL` + `$PASEO_PROGRESS_TOKEN`), POSTed from a
     non-blocking coalescing background thread (bypassing proxies for localhost) when inbox is
     absent/unwritable (Docker, SSH, Modal, Vast).
  4. Structured stdout line (`PASEO_PROGRESS {...}`) when `PASEO_PROGRESS_STDOUT=1`.

All emitted ETAs use Paseo-compatible integer durations (`45s`, `12m`, `1h 25m`) or ISO-8601
timestamps, and nested phases map their local `0..100%` progress into monotonic parent stage
spans (`SPELLBREAKER_PROGRESS_SPAN`) clamped by a per-scope high-water mark.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_PROGRESS_LOCK = threading.Lock()
_ANALYTICS_LOCK = threading.Lock()
_NESTING = threading.local()
_LAST_HTTP_PUSH: float = 0.0
_HTTP_THROTTLE_S = 5.0
_HWM_BY_SCOPE: dict[str, float] = {}
_HTTP_QUEUE_LOCK = threading.Lock()
_HTTP_PENDING: tuple[str, str, dict[str, Any]] | None = None
_HTTP_EVENT = threading.Event()
_HTTP_WORKER_STARTED = False


def format_duration(seconds: float) -> str:
    """Render a duration in seconds as a concise human string (`42.3s`, `12.4m`, `1.85h`)."""
    s = max(0.0, float(seconds))
    if s < 60.0:
        return f"{s:.1f}s"
    if s < 3600.0:
        return f"{s / 60.0:.1f}m"
    return f"{s / 3600.0:.2f}h"


def format_eta(seconds: float | None) -> str | None:
    """Format remaining seconds as an integer duration accepted by `paseo-progress` `parseEtaValue`.

    Examples: `45s`, `12m`, `1h 25m`. Returns `None` for `None` or non-finite (`NaN`/`Inf`)
    inputs, and `""` (clear ETA) when `seconds <= 0`.
    """
    if seconds is None:
        return None
    try:
        rem = float(seconds)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(rem):
        return None
    total_s = int(round(rem))
    if total_s <= 0:
        return ""
    if total_s < 60:
        return f"{total_s}s"
    total_m = (total_s + 30) // 60
    if total_m < 60:
        return f"{total_m}m"
    hours, mins = divmod(total_m, 60)
    return f"{hours}h {mins}m" if mins else f"{hours}h"


def format_eta_iso(seconds: float | None) -> str | None:
    """Format remaining seconds as an absolute UTC ISO-8601 timestamp for watch files."""
    if seconds is None:
        return None
    try:
        rem = float(seconds)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(rem):
        return None
    if rem <= 0.0:
        return ""
    target = datetime.now(timezone.utc) + timedelta(seconds=rem)
    return target.isoformat(timespec="seconds").replace("+00:00", "Z")


def active_ticket() -> str | None:
    """Return the active Paseo ticket id from env, if any."""
    t = (
        os.environ.get("PASEO_PROGRESS_TICKET")
        or os.environ.get("SPELLBREAKER_PROGRESS_TICKET")
        or ""
    ).strip()
    return t or None


def active_progress_file() -> Path | None:
    """Return the active per-stage watched JSON status file path from env, if any."""
    raw = os.environ.get("SPELLBREAKER_PROGRESS_FILE", "").strip()
    return Path(raw) if raw else None


def active_progress_mirror_file() -> Path | None:
    """Return an optional mirror status file (e.g. `<RUN>/progress.json`) from env."""
    raw = os.environ.get("SPELLBREAKER_PROGRESS_MIRROR", "").strip()
    return Path(raw) if raw else None


def active_analytics_file() -> Path | None:
    """Return the active run-wide structured analytics JSONL path from env, if any."""
    raw = os.environ.get("SPELLBREAKER_ANALYTICS_FILE", "").strip()
    return Path(raw) if raw else None


def _sanitize_json_value(v: Any) -> Any:
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return None if not math.isfinite(v) else round(v, 5)
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, dict):
        return {str(k): _sanitize_json_value(val) for k, val in v.items() if val is not None}
    if isinstance(v, (list, tuple)):
        return [_sanitize_json_value(x) for x in v]
    return str(v)[:200]


def emit_analytics_event(
    kind: str,
    data: dict[str, Any],
    *,
    stage: str | None = None,
    analytics_file: Path | None = None,
) -> None:
    """Append one structured timing/analytics event line to `<RUN>/analytics.jsonl`.

    Pure stdlib, thread-safe, and strictly best-effort (never raises into callers).
    """
    target = analytics_file or active_analytics_file()
    if target is None:
        return
    resolved_stage = (
        stage
        if stage is not None
        else (os.environ.get("SPELLBREAKER_PROGRESS_STAGE", "").strip() or None)
    )
    rec: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "kind": str(kind),
        "pid": os.getpid(),
    }
    if resolved_stage:
        rec["stage"] = resolved_stage
    for k, v in data.items():
        if v is None:
            continue
        sv = _sanitize_json_value(v)
        if sv is not None:
            rec[str(k)] = sv
    try:
        line = json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n"
        with _ANALYTICS_LOCK:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as fh:
                fh.write(line)
    except (OSError, ValueError):
        pass


def _percentile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(q * len(sorted_vals)) - 1))
    return float(sorted_vals[idx])


def record_vllm_load(
    model: str,
    elapsed_s: float,
    *,
    gpus: int = 1,
    ctx: int | None = None,
    spec_enabled: bool = False,
    enable_lora: bool = False,
    max_lora_rank: int | None = None,
) -> None:
    emit_analytics_event(
        "vllm_load",
        {
            "model": str(model),
            "model_name": Path(str(model)).name,
            "elapsed_s": round(float(elapsed_s), 2),
            "cold_autotune": bool(elapsed_s >= 300.0),
            "gpus": int(gpus),
            "ctx": int(ctx) if ctx is not None else None,
            "spec_enabled": bool(spec_enabled),
            "enable_lora": bool(enable_lora),
            "max_lora_rank": int(max_lora_rank) if (enable_lora and max_lora_rank is not None) else None,
        },
    )


def record_vllm_session_close(model: str, active_s: float, *, enable_lora: bool = False) -> None:
    emit_analytics_event(
        "vllm_session_close",
        {
            "model": str(model),
            "model_name": Path(str(model)).name,
            "active_s": round(float(active_s), 2),
            "enable_lora": bool(enable_lora),
        },
    )


def record_vllm_gen(
    mode: str,
    *,
    n_total: int,
    n_resumed: int,
    n_generated: int,
    elapsed_s: float,
    out_tokens: int,
    loops: int = 0,
    length_hits: int = 0,
    lora_adapters: int = 0,
    latencies_s: list[float] | None = None,
    finish_offsets_s: list[float] | None = None,
    token_counts: list[int] | None = None,
    label: str | None = None,
) -> None:
    el = max(0.0, float(elapsed_s))
    tok_s = round(out_tokens / el, 1) if el > 0.0 and out_tokens > 0 else 0.0
    req_s = round(n_generated / el, 3) if el > 0.0 and n_generated > 0 else 0.0
    lats = sorted(float(x) for x in (latencies_s or ()) if x >= 0.0)
    toks = sorted(float(x) for x in (token_counts or ()) if x >= 0.0)
    fins = sorted(float(x) for x in (finish_offsets_s or ()) if x >= 0.0)
    tail_drain_s = 0.0
    tail_drain_pct = 0.0
    if len(fins) >= 5 and el > 0.0:
        p90_fin = _percentile(fins, 0.90)
        if p90_fin is not None:
            tail_drain_s = max(0.0, fins[-1] - p90_fin)
            tail_drain_pct = min(100.0, (tail_drain_s / el) * 100.0)
    emit_analytics_event(
        "vllm_gen",
        {
            "mode": mode,
            "label": label,
            "n_total": int(n_total),
            "n_resumed": int(n_resumed),
            "n_generated": int(n_generated),
            "elapsed_s": round(el, 2),
            "out_tokens": int(out_tokens),
            "tok_per_s": tok_s,
            "req_per_s": req_s,
            "loops": int(loops),
            "length_hits": int(length_hits),
            "lora_adapters": int(lora_adapters),
            "p50_s": round(_percentile(lats, 0.50), 2) if lats else None,
            "p90_s": round(_percentile(lats, 0.90), 2) if lats else None,
            "p99_s": round(_percentile(lats, 0.99), 2) if lats else None,
            "max_s": round(lats[-1], 2) if lats else None,
            "p50_tok": int(round(_percentile(toks, 0.50))) if toks else None,
            "p99_tok": int(round(_percentile(toks, 0.99))) if toks else None,
            "max_tok": int(round(toks[-1])) if toks else None,
            "tail_drain_s": round(tail_drain_s, 2),
            "tail_drain_pct": round(tail_drain_pct, 1),
        },
    )


def record_train_breakdown(
    *,
    tag: str,
    total_steps: int,
    steps_run: int,
    total_s: float,
    step_times_s: list[float],
    ipo_s: float,
    anchor_kl_s: float,
    opt_proj_s: float,
    ckpt_save_s: float,
    total_tokens: int = 0,
    peak_vram_gb: float | None = None,
    ckpt_gate_skipped: int = 0,
    ckpt_gate_enabled: int = 0,
) -> None:
    st = sorted(float(x) for x in step_times_s if x >= 0.0)
    mean_s = (sum(st) / len(st)) if st else 0.0
    emit_analytics_event(
        "train_breakdown",
        {
            "tag": tag,
            "total_steps": int(total_steps),
            "steps_run": int(steps_run),
            "total_s": round(float(total_s), 2),
            "mean_step_s": round(mean_s, 3),
            "p50_step_s": round(_percentile(st, 0.50), 3) if st else None,
            "p90_step_s": round(_percentile(st, 0.90), 3) if st else None,
            "max_step_s": round(st[-1], 3) if st else None,
            "ipo_s": round(float(ipo_s), 2),
            "anchor_kl_s": round(float(anchor_kl_s), 2),
            "opt_proj_s": round(float(opt_proj_s), 2),
            "ckpt_save_s": round(float(ckpt_save_s), 2),
            "total_tokens": int(total_tokens),
            "tok_per_s": round(total_tokens / max(1e-6, float(total_s)), 1) if total_tokens > 0 else 0.0,
            "peak_vram_gb": round(float(peak_vram_gb), 2) if peak_vram_gb is not None else None,
            "ckpt_gate_skipped": int(ckpt_gate_skipped),
            "ckpt_gate_enabled": int(ckpt_gate_enabled),
        },
    )


def record_remote_phase(
    provider: str,
    phase: str,
    elapsed_s: float,
    *,
    gpu_billed: bool = False,
    hourly_rate: float | None = None,
    detail: str | None = None,
    succeeded: bool = True,
    analytics_file: Path | None = None,
) -> None:
    el = max(0.0, float(elapsed_s))
    est_cost = (
        round((el / 3600.0) * float(hourly_rate), 4)
        if (gpu_billed and hourly_rate is not None and hourly_rate > 0)
        else None
    )
    emit_analytics_event(
        "remote_phase",
        {
            "provider": str(provider),
            "phase": str(phase),
            "elapsed_s": round(el, 2),
            "gpu_billed": bool(gpu_billed),
            "hourly_rate": round(float(hourly_rate), 4) if (gpu_billed and hourly_rate is not None) else None,
            "est_cost_usd": est_cost,
            "detail": detail,
            "succeeded": bool(succeeded),
        },
        stage=f"remote:{provider}",
        analytics_file=analytics_file,
    )


def _active_scope_id() -> str:
    return (
        os.environ.get("SPELLBREAKER_PROGRESS_SCOPE_ID")
        or os.environ.get("SPELLBREAKER_PROGRESS_FILE")
        or os.environ.get("SPELLBREAKER_PROGRESS_STAGE")
        or "default"
    )


def _active_parent_pid() -> int:
    raw = os.environ.get("SPELLBREAKER_PROGRESS_PID", "").strip()
    if raw.isdigit():
        return int(raw)
    return os.getpid()


def _current_span() -> tuple[float, float] | None:
    raw = os.environ.get("SPELLBREAKER_PROGRESS_SPAN", "").strip()
    if not raw or "," not in raw:
        return None
    try:
        lo_s, hi_s = raw.split(",", 1)
        lo, hi = float(lo_s), float(hi_s)
        if 0.0 <= lo <= hi <= 100.0:
            return (lo, hi)
    except ValueError:
        pass
    return None


def _sanitize_metrics(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    if not raw:
        return None
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if v is None:
            continue
        if isinstance(v, float):
            if not math.isfinite(v):
                out[str(k)] = "nan" if math.isnan(v) else ("+inf" if v > 0 else "-inf")
            else:
                out[str(k)] = v
        elif isinstance(v, (int, str, bool)):
            out[str(k)] = v
        else:
            out[str(k)] = str(v)[:120]
    return out or None


def _map_progress_to_span(
    progress: float | None,
    *,
    raw_progress: bool = False,
    clamp_hwm: bool = True,
) -> float | None:
    if progress is None:
        return None
    val = float(progress)
    if not math.isfinite(val):
        return None
    val = max(0.0, min(100.0, val))
    if not raw_progress:
        span = _current_span()
        if span is not None:
            lo, hi = span
            val = lo + (hi - lo) * (val / 100.0)
    val = round(val, 1)
    if clamp_hwm:
        scope_id = _active_scope_id()
        if scope_id != "default":
            with _PROGRESS_LOCK:
                prev = _HWM_BY_SCOPE.get(scope_id, 0.0)
                if val < prev:
                    val = prev
                else:
                    _HWM_BY_SCOPE[scope_id] = val
    return val


def current_hwm() -> float | None:
    """Return the active scope's high-water mark percent, or None outside a scope."""
    scope_id = _active_scope_id()
    if scope_id == "default":
        return None
    with _PROGRESS_LOCK:
        return _HWM_BY_SCOPE.get(scope_id)


def sync_progress_hwm(hwm: float | None) -> None:
    """Advance the active scope's high-water mark from a completed worker IPC reply."""
    if hwm is None:
        return
    scope_id = _active_scope_id()
    if scope_id == "default":
        return
    try:
        val = float(hwm)
    except (TypeError, ValueError):
        return
    if not math.isfinite(val):
        return
    with _PROGRESS_LOCK:
        _HWM_BY_SCOPE[scope_id] = max(_HWM_BY_SCOPE.get(scope_id, 0.0), max(0.0, min(100.0, val)))


def capture_progress_context() -> dict[str, Any]:
    """Snapshot the parent's current progress env + high-water mark for IPC worker requests."""
    scope_id = _active_scope_id()
    with _PROGRESS_LOCK:
        hwm = _HWM_BY_SCOPE.get(scope_id, 0.0)
    ctx: dict[str, Any] = {"hwm": hwm, "scope_id": scope_id, "parent_pid": _active_parent_pid()}
    for k in (
        "PASEO_PROGRESS_TICKET",
        "SPELLBREAKER_PROGRESS_TICKET",
        "SPELLBREAKER_PROGRESS_FILE",
        "SPELLBREAKER_PROGRESS_MIRROR",
        "SPELLBREAKER_ANALYTICS_FILE",
        "SPELLBREAKER_PROGRESS_STAGE",
        "SPELLBREAKER_PROGRESS_SPAN",
        "SPELLBREAKER_PROGRESS_SCOPE_ID",
        "SPELLBREAKER_PROGRESS_PID",
        "SPELLBREAKER_PROGRESS_TICKETLESS",
        "PASEO_PROGRESS_INBOX",
        "PASEO_PROGRESS_URL",
        "PASEO_PROGRESS_TOKEN",
        "PASEO_PROGRESS_STDOUT",
    ):
        if k in os.environ:
            ctx[k] = os.environ[k]
    return ctx


@contextlib.contextmanager
def apply_progress_context(ctx: dict[str, Any] | None):
    """Temporarily apply a parent progress snapshot inside a persistent worker subprocess."""
    if not isinstance(ctx, dict) or not ctx:
        yield
        return
    env_keys = (
        "PASEO_PROGRESS_TICKET",
        "SPELLBREAKER_PROGRESS_TICKET",
        "SPELLBREAKER_PROGRESS_FILE",
        "SPELLBREAKER_PROGRESS_MIRROR",
        "SPELLBREAKER_ANALYTICS_FILE",
        "SPELLBREAKER_PROGRESS_STAGE",
        "SPELLBREAKER_PROGRESS_SPAN",
        "SPELLBREAKER_PROGRESS_SCOPE_ID",
        "SPELLBREAKER_PROGRESS_PID",
        "SPELLBREAKER_PROGRESS_TICKETLESS",
        "PASEO_PROGRESS_INBOX",
        "PASEO_PROGRESS_URL",
        "PASEO_PROGRESS_TOKEN",
        "PASEO_PROGRESS_STDOUT",
    )
    saved = {k: os.environ.get(k) for k in env_keys}
    try:
        for k in env_keys:
            if k in ctx and ctx[k] is not None:
                os.environ[k] = str(ctx[k])
            else:
                os.environ.pop(k, None)
        if ctx.get("parent_pid"):
            os.environ["SPELLBREAKER_PROGRESS_PID"] = str(ctx["parent_pid"])
        scope_id = str(ctx.get("scope_id") or _active_scope_id())
        hwm = float(ctx.get("hwm") or 0.0)
        with _PROGRESS_LOCK:
            _HWM_BY_SCOPE[scope_id] = max(_HWM_BY_SCOPE.get(scope_id, 0.0), hwm)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.partial")
    try:
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    except (OSError, ValueError):
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _send_http_now(url: str, token: str, payload: dict[str, Any]) -> None:
    try:
        data = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except ValueError:
        return
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
    )
    parsed = urllib.parse.urlparse(url)
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if parsed.hostname in ("127.0.0.1", "localhost", "::1")
        else urllib.request.build_opener()
    )
    try:
        with opener.open(req, timeout=2.5):
            pass
    except (OSError, urllib.error.URLError, ValueError):
        pass


def _http_worker_loop() -> None:
    global _HTTP_PENDING, _LAST_HTTP_PUSH
    while True:
        _HTTP_EVENT.wait()
        _HTTP_EVENT.clear()
        with _HTTP_QUEUE_LOCK:
            item = _HTTP_PENDING
            _HTTP_PENDING = None
        if item is None:
            continue
        url, token, payload = item
        with _PROGRESS_LOCK:
            _LAST_HTTP_PUSH = time.monotonic()
        _send_http_now(url, token, payload)


def _post_http_progress(url: str, token: str, payload: dict[str, Any], *, force: bool = False) -> None:
    global _LAST_HTTP_PUSH, _HTTP_PENDING, _HTTP_WORKER_STARTED
    if force:
        with _HTTP_QUEUE_LOCK:
            _HTTP_PENDING = None
        with _PROGRESS_LOCK:
            _LAST_HTTP_PUSH = time.monotonic()
        _send_http_now(url, token, payload)
        return
    now = time.monotonic()
    with _PROGRESS_LOCK:
        if (now - _LAST_HTTP_PUSH) < _HTTP_THROTTLE_S:
            return
    with _HTTP_QUEUE_LOCK:
        _HTTP_PENDING = (url, token, payload)
        if not _HTTP_WORKER_STARTED:
            _HTTP_WORKER_STARTED = True
            threading.Thread(target=_http_worker_loop, name="paseo-progress-http", daemon=True).start()
    _HTTP_EVENT.set()


def emit_paseo_progress(
    *,
    detail: str | None = None,
    progress: float | None = None,
    eta: str | None = None,
    eta_seconds: float | None = None,
    metrics: dict[str, Any] | None = None,
    status: str | None = None,
    stage: str | None = None,
    note: str | None = None,
    activity: str | None = None,
    ticket: str | None = None,
    raw_progress: bool = False,
    clamp_hwm: bool = True,
    force_http: bool = False,
) -> None:
    """Emit a structured Paseo Progress update across configured transports.

    - Writes `<RUN>/progress.json` mirror (and `<RUN>/.progress/<stage>.json` when local
      inbox is not handling delivery) atomically with absolute ISO ETAs.
    - Appends JSONL to `$PASEO_PROGRESS_INBOX` when a ticket is active and the inbox parent
      directory already exists locally (never creates fake inbox dirs inside containers).
    - POSTs JSON to `$PASEO_PROGRESS_URL` (non-blocking for heartbeats, synchronous for
      structural status transitions) when a ticket is active and inbox did not deliver.
    - Prints `PASEO_PROGRESS {...}` to stdout when `PASEO_PROGRESS_STDOUT=1`.
    """
    resolved_ticket = (ticket or active_ticket() or "").strip() or None
    mapped_progress = _map_progress_to_span(progress, raw_progress=raw_progress, clamp_hwm=clamp_hwm)
    resolved_eta = format_eta(eta_seconds) if eta_seconds is not None else eta
    watch_eta = format_eta_iso(eta_seconds) if eta_seconds is not None else eta
    resolved_stage = stage if stage is not None else (os.environ.get("SPELLBREAKER_PROGRESS_STAGE", "").strip() or None)
    clean_metrics = _sanitize_metrics(metrics)

    payload: dict[str, Any] = {}
    if resolved_ticket:
        payload["ticket"] = resolved_ticket
    if status is not None:
        payload["status"] = status
    if resolved_stage is not None:
        payload["stage"] = resolved_stage
    if detail is not None:
        payload["detail"] = detail
    if note is not None:
        payload["note"] = note
    if mapped_progress is not None:
        payload["progress"] = mapped_progress
    if resolved_eta is not None:
        payload["eta"] = resolved_eta
    if clean_metrics:
        payload["metrics"] = clean_metrics
    if activity:
        payload["activity"] = activity
    if not payload:
        return

    # 1. Local JSONL inbox (`$PASEO_PROGRESS_INBOX`) — skip inside ticketless CLI scopes
    #    so untracked/standalone commands never hijack an unrelated working ticket, and
    #    require the inbox parent dir to already exist (never mkdir fake dirs in Docker).
    ticketless_scope = (
        not resolved_ticket
        and os.environ.get("SPELLBREAKER_PROGRESS_TICKETLESS", "").strip() == "1"
    )
    delivered_inbox = False
    inbox = os.environ.get("PASEO_PROGRESS_INBOX", "").strip()
    if inbox and not ticketless_scope:
        p = Path(inbox)
        if p.parent.is_dir():
            try:
                line = json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
                with p.open("a", encoding="utf-8") as fh:
                    fh.write(line)
                delivered_inbox = True
            except (OSError, ValueError):
                delivered_inbox = False

    # 2. Watched JSON status files (`<RUN>/.progress/<stage>.json` + `<RUN>/progress.json`).
    #    Always update the mirror (`<RUN>/progress.json`) for `spellbreaker status`; write the
    #    watched per-stage file when local inbox did not deliver (avoids local double-ingestion).
    pfile = active_progress_file()
    mfile = active_progress_mirror_file()
    if pfile is not None or mfile is not None:
        file_payload = {
            **payload,
            **({"eta": watch_eta} if watch_eta is not None else {}),
            "pid": _active_parent_pid(),
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        targets_to_write: list[Path] = []
        if mfile is not None:
            targets_to_write.append(mfile)
        if pfile is not None and not delivered_inbox and pfile != mfile:
            targets_to_write.append(pfile)
        for target in targets_to_write:
            _atomic_write_json(target, file_payload)

    # 3. Remote HTTP push (`$PASEO_PROGRESS_URL` + `$PASEO_PROGRESS_TOKEN`) when ticket is
    #    active and local inbox did not deliver.
    if not delivered_inbox and resolved_ticket:
        url = os.environ.get("PASEO_PROGRESS_URL", "").strip()
        token = os.environ.get("PASEO_PROGRESS_TOKEN", "").strip()
        if url and token:
            is_structural = force_http or bool(status or activity or mapped_progress == 100.0)
            _post_http_progress(url, token, payload, force=is_structural)

    # 4. Structured stdout line when explicitly requested (`PASEO_PROGRESS_STDOUT=1`).
    if os.environ.get("PASEO_PROGRESS_STDOUT", "").strip() in ("1", "true", "yes"):
        try:
            print(f"PASEO_PROGRESS {json.dumps(payload, separators=(',', ':'), allow_nan=False)}", flush=True)
        except ValueError:
            pass


@contextlib.contextmanager
def progress_span(lo: float, hi: float):
    """Temporarily map nested `emit_paseo_progress(progress=...)` calls into `[lo, hi]`."""
    prev = os.environ.get("SPELLBREAKER_PROGRESS_SPAN")
    outer = _current_span()
    if outer is not None:
        olo, ohi = outer
        eff_lo = olo + (ohi - olo) * (max(0.0, min(100.0, lo)) / 100.0)
        eff_hi = olo + (ohi - olo) * (max(0.0, min(100.0, hi)) / 100.0)
    else:
        eff_lo, eff_hi = max(0.0, min(100.0, lo)), max(0.0, min(100.0, hi))
    os.environ["SPELLBREAKER_PROGRESS_SPAN"] = f"{eff_lo:.2f},{eff_hi:.2f}"
    try:
        yield (eff_lo, eff_hi)
    finally:
        if prev is None:
            os.environ.pop("SPELLBREAKER_PROGRESS_SPAN", None)
        else:
            os.environ["SPELLBREAKER_PROGRESS_SPAN"] = prev


@contextlib.contextmanager
def progress_scope(
    stage: str,
    *,
    ticket: str | None = None,
    progress_file: Path | None = None,
    mirror_file: Path | None = None,
    analytics_file: Path | None = None,
    detail: str | None = None,
    auto_complete: bool = True,
):
    """Bind a CLI command's Paseo ticket, watched status file, and stage lifecycle.

    - Sets `PASEO_PROGRESS_TICKET`, `SPELLBREAKER_PROGRESS_FILE`, `SPELLBREAKER_PROGRESS_MIRROR`,
      `SPELLBREAKER_PROGRESS_STAGE`, `SPELLBREAKER_PROGRESS_PID`, and a fresh scope id so
      high-water marks reset cleanly at stage start and worker subprocesses record parent PID.
    - Marks the ticket `working` on entry, `done` (progress 100%, with `note` summary) on clean
      exit when `auto_complete=True` and `PASEO_PROGRESS_NO_COMPLETE` is unset, or `blocked`
      (with `note` error reason) on failure. When `auto_complete=False`, does NOT emit 100%.
    """
    env_keys = (
        "PASEO_PROGRESS_TICKET",
        "SPELLBREAKER_PROGRESS_FILE",
        "SPELLBREAKER_PROGRESS_MIRROR",
        "SPELLBREAKER_ANALYTICS_FILE",
        "SPELLBREAKER_PROGRESS_STAGE",
        "SPELLBREAKER_PROGRESS_SPAN",
        "SPELLBREAKER_PROGRESS_SCOPE_ID",
        "SPELLBREAKER_PROGRESS_PID",
        "SPELLBREAKER_PROGRESS_TICKETLESS",
    )
    saved: dict[str, str | None] = {k: os.environ.get(k) for k in env_keys}
    resolved_ticket = (ticket or active_ticket() or "").strip() or None
    if resolved_ticket:
        os.environ["PASEO_PROGRESS_TICKET"] = resolved_ticket
        os.environ.pop("SPELLBREAKER_PROGRESS_TICKETLESS", None)
    else:
        os.environ.pop("PASEO_PROGRESS_TICKET", None)
        os.environ["SPELLBREAKER_PROGRESS_TICKETLESS"] = "1"
    if progress_file is not None:
        os.environ["SPELLBREAKER_PROGRESS_FILE"] = str(progress_file)
    if mirror_file is not None:
        os.environ["SPELLBREAKER_PROGRESS_MIRROR"] = str(mirror_file)
    eff_analytics = analytics_file or (
        mirror_file.parent / "analytics.jsonl"
        if (mirror_file is not None and not os.environ.get("SPELLBREAKER_ANALYTICS_FILE", "").strip())
        else None
    )
    if eff_analytics is not None:
        os.environ["SPELLBREAKER_ANALYTICS_FILE"] = str(eff_analytics)
    t_scope0 = time.monotonic()
    scope_depth = int(getattr(_NESTING, "scope_depth", 0))
    _NESTING.scope_depth = scope_depth + 1
    os.environ["SPELLBREAKER_PROGRESS_STAGE"] = stage
    os.environ["SPELLBREAKER_PROGRESS_PID"] = str(os.getpid())
    scope_id = f"{stage}:{os.getpid()}:{time.monotonic_ns()}"
    os.environ["SPELLBREAKER_PROGRESS_SCOPE_ID"] = scope_id
    os.environ.pop("SPELLBREAKER_PROGRESS_SPAN", None)
    with _PROGRESS_LOCK:
        _HWM_BY_SCOPE[scope_id] = 0.0

    no_complete_env = os.environ.get("PASEO_PROGRESS_NO_COMPLETE", "").strip() in ("1", "true", "yes")
    effective_complete = bool(auto_complete and not no_complete_env)

    final_metrics: dict[str, Any] = {}
    final_detail: list[str] = []
    suppress_blocked = [False]

    class _ScopeHandle:
        def set_summary(self, *, detail: str | None = None, metrics: dict[str, Any] | None = None) -> None:
            if detail is not None:
                final_detail[:] = [detail]
            if metrics:
                final_metrics.update({k: v for k, v in metrics.items() if v is not None})

        def suppress_blocked_note(self) -> None:
            """Skip overwriting a detailed failure note already sent by a remote child job."""
            suppress_blocked[0] = True

    handle = _ScopeHandle()
    emit_paseo_progress(
        status="working" if resolved_ticket else None,
        stage=stage,
        progress=0.0,
        eta="",
        detail=detail or f"{stage}: starting",
        raw_progress=True,
        clamp_hwm=False,
        force_http=True,
    )
    try:
        yield handle
    except BaseException as exc:
        err_msg = f"{type(exc).__name__}: {exc}".strip()[:160]
        hwm_now = current_hwm()
        kept_prog = hwm_now if (hwm_now is not None and hwm_now > 0.0) else None
        if isinstance(exc, SystemExit) and exc.code in (0, None):
            done_msg = final_detail[0] if final_detail else f"{stage}: done"
            exit_prog = 100.0 if effective_complete else kept_prog
            emit_analytics_event(
                "stage_summary",
                {
                    "stage": stage,
                    "depth": scope_depth,
                    "elapsed_s": round(time.monotonic() - t_scope0, 2),
                    "succeeded": True,
                    "detail": done_msg,
                    "metrics": final_metrics or None,
                },
                stage=stage,
            )
            emit_paseo_progress(
                status="done" if (effective_complete and resolved_ticket) else None,
                stage=stage,
                progress=exit_prog,
                eta="",
                detail=done_msg,
                note=done_msg if effective_complete else None,
                metrics=final_metrics or None,
                raw_progress=True,
                force_http=True,
            )
            raise
        emit_analytics_event(
            "stage_summary",
            {
                "stage": stage,
                "depth": scope_depth,
                "elapsed_s": round(time.monotonic() - t_scope0, 2),
                "succeeded": False,
                "error": err_msg,
                "metrics": final_metrics or None,
            },
            stage=stage,
        )
        if suppress_blocked[0]:
            # Still mark the ticket blocked (covers OOM/SIGKILL/pre-scope crashes) while
            # omitting detail/note so Paseo preserves any detailed note sent by the remote job.
            if resolved_ticket:
                emit_paseo_progress(
                    status="blocked",
                    stage=stage,
                    progress=kept_prog,
                    eta="",
                    raw_progress=True,
                    force_http=True,
                )
        else:
            fail_msg = f"{stage} failed: {err_msg}"
            emit_paseo_progress(
                status="blocked" if resolved_ticket else None,
                stage=stage,
                progress=kept_prog,
                eta="",
                detail=fail_msg,
                note=fail_msg,
                metrics=final_metrics or None,
                raw_progress=True,
                force_http=True,
            )
        raise
    else:
        done_msg = final_detail[0] if final_detail else f"{stage}: done"
        hwm_now = current_hwm()
        exit_prog = 100.0 if effective_complete else (hwm_now if (hwm_now is not None and hwm_now > 0.0) else None)
        emit_analytics_event(
            "stage_summary",
            {
                "stage": stage,
                "depth": scope_depth,
                "elapsed_s": round(time.monotonic() - t_scope0, 2),
                "succeeded": True,
                "detail": done_msg,
                "metrics": final_metrics or None,
            },
            stage=stage,
        )
        emit_paseo_progress(
            status="done" if (effective_complete and resolved_ticket) else None,
            stage=stage,
            progress=exit_prog,
            eta="",
            detail=done_msg,
            note=done_msg if effective_complete else None,
            metrics=final_metrics or None,
            raw_progress=True,
            force_http=True,
        )
    finally:
        _NESTING.scope_depth = max(0, int(getattr(_NESTING, "scope_depth", 1)) - 1)
        with _PROGRESS_LOCK:
            _HWM_BY_SCOPE.pop(scope_id, None)
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class PhaseTimer:
    """Track wall-clock duration of named pipeline phases and persist `timing.json`."""

    def __init__(
        self,
        label: str = "phase",
        *,
        out_path: Path | None = None,
        phase_weights: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        self.label = label
        self.out_path = Path(out_path) if out_path is not None else None
        self.phase_weights: dict[str, tuple[float, float]] = dict(phase_weights or {})
        self._t0 = time.monotonic()
        self.phases: dict[str, float] = {}
        self.events: list[dict] = []

    def elapsed_s(self) -> float:
        return time.monotonic() - self._t0

    def _resolve_span(self, name: str) -> tuple[float, float] | None:
        if name in self.phase_weights:
            return self.phase_weights[name]
        # Match wildcard patterns such as `private_*_t2` before `private_*`.
        for pat, sp in sorted(self.phase_weights.items(), key=lambda kv: -len(kv[0])):
            if "*" not in pat:
                continue
            pre, suf = pat.split("*", 1)
            if name.startswith(pre) and name.endswith(suf):
                return sp
        return None

    @contextlib.contextmanager
    def phase(
        self,
        name: str,
        *,
        detail: str | None = None,
        span: tuple[float, float] | None = None,
        metrics: dict[str, Any] | None = None,
    ):
        t_start = time.monotonic()
        suffix = f" ({detail})" if detail else ""
        print(f"[{self.label}] phase={name} started{suffix}", flush=True)
        eff_span = span or self._resolve_span(name)
        span_ctx = progress_span(eff_span[0], eff_span[1]) if eff_span is not None else contextlib.nullcontext()
        phase_metrics: dict[str, Any] = dict(metrics or {})
        phase_stack: list[list[bool]] = getattr(_NESTING, "phase_stack", None)
        if phase_stack is None:
            phase_stack = []
            _NESTING.phase_stack = phase_stack
        depth = len(phase_stack)
        if phase_stack:
            phase_stack[-1][0] = True  # mark parent phase as having nested children
        my_marker = [False]
        phase_stack.append(my_marker)
        succeeded = False
        with span_ctx:
            emit_paseo_progress(
                detail=f"{self.label}: {name}{suffix}",
                progress=0.0 if eff_span is not None else None,
                eta="",
            )
            try:
                yield phase_metrics
                succeeded = True
            finally:
                if phase_stack and phase_stack[-1] is my_marker:
                    phase_stack.pop()
                has_children = bool(my_marker[0])
                dt = time.monotonic() - t_start
                cum = time.monotonic() - self._t0
                self.phases[name] = round(self.phases.get(name, 0.0) + dt, 2)
                ev: dict[str, Any] = {
                    "phase": name,
                    "elapsed_s": round(dt, 2),
                    "cum_s": round(cum, 2),
                    **({"detail": detail} if detail else {}),
                    **({"metrics": _sanitize_json_value(phase_metrics)} if phase_metrics else {}),
                    **({} if succeeded else {"failed": True}),
                }
                self.events.append(ev)
                rel_out: str | None = None
                if self.out_path is not None:
                    af_cur = active_analytics_file()
                    if af_cur is not None:
                        try:
                            rel_out = self.out_path.resolve().relative_to(af_cur.resolve().parent).as_posix()
                        except ValueError:
                            rel_out = str(self.out_path)
                    else:
                        rel_out = str(self.out_path)
                emit_analytics_event(
                    "phase",
                    {
                        "label": self.label,
                        "phase": name,
                        "depth": depth,
                        "has_children": has_children,
                        "out_path": rel_out,
                        "detail": detail,
                        "elapsed_s": round(dt, 2),
                        "cum_s": round(cum, 2),
                        "succeeded": succeeded,
                        "metrics": phase_metrics or None,
                    },
                )
                if succeeded:
                    print(
                        f"[{self.label}] phase={name} done in {format_duration(dt)} "
                        f"(total {format_duration(cum)})",
                        flush=True,
                    )
                    if eff_span is not None:
                        emit_paseo_progress(
                            detail=f"{self.label}: {name} done ({format_duration(dt)})",
                            progress=100.0,
                            eta="",
                        )
                else:
                    print(
                        f"[{self.label}] phase={name} failed after {format_duration(dt)}",
                        flush=True,
                    )
                if self.out_path is not None:
                    self.save()

    def summary(self) -> dict:
        total_s = round(self.elapsed_s(), 2)
        tracked_s = round(sum(self.phases.values()), 2)
        return {
            "label": self.label,
            "total_s": total_s,
            "tracked_s": tracked_s,
            "unaccounted_s": round(max(0.0, total_s - tracked_s), 2),
            "phases": dict(self.phases),
            "events": list(self.events),
        }

    def save(self, path: Path | None = None) -> Path | None:
        target = Path(path) if path is not None else self.out_path
        if target is None:
            return None
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(self.summary(), indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass
        return target
