# SPDX-License-Identifier: MIT
"""Lightweight phase timing, duration formatting, and optional Paseo progress emission."""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path


def format_duration(seconds: float) -> str:
    """Render a duration in seconds as a concise human string (`42.3s`, `12.4m`, `1.85h`)."""
    s = max(0.0, float(seconds))
    if s < 60.0:
        return f"{s:.1f}s"
    if s < 3600.0:
        return f"{s / 60.0:.1f}m"
    return f"{s / 3600.0:.2f}h"


def emit_paseo_progress(
    *,
    detail: str | None = None,
    progress: float | None = None,
    eta: str | None = None,
    metrics: dict | None = None,
) -> None:
    """Append a single JSON status line to `$PASEO_PROGRESS_INBOX` when that env var is set."""
    inbox = os.environ.get("PASEO_PROGRESS_INBOX", "").strip()
    if not inbox:
        return
    payload: dict = {}
    if detail is not None:
        payload["detail"] = detail
    if progress is not None:
        payload["progress"] = progress
    if eta is not None:
        payload["eta"] = eta
    if metrics:
        payload["metrics"] = metrics
    if not payload:
        return
    try:
        p = Path(inbox)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, separators=(",", ":")) + "\n")
    except OSError:
        pass


class PhaseTimer:
    """Track wall-clock duration of named pipeline phases and persist `timing.json`."""

    def __init__(self, label: str = "phase", *, out_path: Path | None = None) -> None:
        self.label = label
        self.out_path = Path(out_path) if out_path is not None else None
        self._t0 = time.monotonic()
        self.phases: dict[str, float] = {}
        self.events: list[dict] = []

    def elapsed_s(self) -> float:
        return time.monotonic() - self._t0

    @contextlib.contextmanager
    def phase(self, name: str, *, detail: str | None = None):
        t_start = time.monotonic()
        suffix = f" ({detail})" if detail else ""
        print(f"[{self.label}] phase={name} started{suffix}", flush=True)
        emit_paseo_progress(detail=f"{self.label}: {name}{suffix}")
        try:
            yield
        finally:
            dt = time.monotonic() - t_start
            cum = time.monotonic() - self._t0
            self.phases[name] = round(self.phases.get(name, 0.0) + dt, 2)
            self.events.append({
                "phase": name,
                "elapsed_s": round(dt, 2),
                "cum_s": round(cum, 2),
            })
            print(
                f"[{self.label}] phase={name} done in {format_duration(dt)} "
                f"(total {format_duration(cum)})",
                flush=True,
            )
            if self.out_path is not None:
                self.save()

    def summary(self) -> dict:
        return {
            "label": self.label,
            "total_s": round(self.elapsed_s(), 2),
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
