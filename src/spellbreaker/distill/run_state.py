# SPDX-License-Identifier: MIT
"""Persistent run-directory manifest (`<RUN_DIR>/run.json`) for the 5-command pipeline.

Keeps model paths, decoupled working checkpoint, default thinking level, KL cache,
baseline directory, training cache, and round artifacts wired automatically across:

  1. `spellbreaker baseline MODEL --run DIR`
  2. `spellbreaker harvest  --run DIR [--round 1|2]`
  3. `spellbreaker train    --run DIR [--round 1|2]`
  4. `spellbreaker eval     --run DIR [--adapter PT] [--mode screen|qualify|canary|inspect]`
  5. `spellbreaker ship     --run DIR --adapter PT [--hf-repo ORG/NAME]`
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from .. import config as _config, safetensors_io
from ..evals import report

RUN_MANIFEST = "run.json"


def manifest_path(run_dir: Path) -> Path:
    return Path(run_dir) / RUN_MANIFEST


def load_run(run_dir: Path) -> dict[str, Any]:
    """Load `<run_dir>/run.json`, failing clearly if `baseline` has not initialized it."""
    path = manifest_path(run_dir)
    if not path.is_file():
        raise SystemExit(
            f"No {RUN_MANIFEST} found in {run_dir}. "
            f"Run `spellbreaker baseline <MODEL> --run {run_dir}` first."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("model"):
        raise SystemExit(
            f"{path} is not initialized by `baseline` yet (missing `model`). "
            f"Run `spellbreaker baseline <MODEL> --run {run_dir}` first."
        )
    return data


def save_run(run_dir: Path, data: dict[str, Any]) -> Path:
    path = manifest_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    report.write_json(path, data)
    return path


def init_run(
    run_dir: Path,
    *,
    model: str,
    work_model: str,
    tokenizer: str | None,
    profile: str,
    efforts: tuple[str, ...],
    default_effort: str,
    gpus: int,
    kl_backend: str = "hf",
) -> dict[str, Any]:
    """Create or refresh `<run_dir>/run.json`, preserving any existing round/winner history."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if manifest_path(run_dir).is_file():
        try:
            existing = json.loads(manifest_path(run_dir).read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    data: dict[str, Any] = {
        **existing,
        "run_dir": str(run_dir),
        "model": str(model),
        "work_model": str(work_model),
        "tokenizer": str(tokenizer) if tokenizer else None,
        "profile": profile,
        "efforts": list(efforts),
        "default_effort": default_effort,
        "gpus": int(gpus),
        "kl_backend": kl_backend,
        "kl_cache": str(run_dir / "kl_base.pt"),
        "base_dir": str(run_dir / "base"),
        "base_screen_dir": str(run_dir / "base" / "screen"),
        "cache_dir": str(run_dir / "cache"),
        "seed_dir": str(run_dir / "seed"),
    }
    data.setdefault("rounds", {})
    if not data.get("vllm_context"):
        env_ctx = _config.runtime_int("vllm_context", -1, env_var="SPELLBREAKER_VLLM_CONTEXT")
        if env_ctx > 0:
            data["vllm_context"] = int(env_ctx)
    save_run(run_dir, data)
    return data


def record_context_probe(
    run_dir: Path,
    probe: dict[str, Any],
    *,
    label: str | None = None,
) -> dict[str, Any]:
    """Persist a verified `probe-context` result into `<run_dir>/run.json`.

    Safe to call before `baseline` initializes `run.json` — `init_run()` preserves
    all recorded `context_probes`, `verified_context`, and `vllm_context` entries.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_path(run_dir)
    data: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, json.JSONDecodeError):
            data = {}
    probes = dict(data.get("context_probes") or {})
    entry = dict(probe)
    entry.setdefault("recorded_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    model_str = str(entry.get("model") or "")
    is_no_spec = bool(entry.get("no_spec"))
    key = (label or "").strip() or (Path(model_str).name if model_str else "default")
    if is_no_spec and isinstance(probes.get(key), dict) and not probes[key].get("no_spec"):
        key = f"{key}_nospec"
    probes[key] = entry
    data["context_probes"] = probes
    has_existing_primary = bool(data.get("verified_context"))
    # Never promote a `--no-spec` probe into the run's primary `verified_context`/`vllm_context`
    # so spec-on evals never inherit an over-sized no-spec context ceiling.
    is_primary = (
        not is_no_spec
        and (
            label in (None, "base", "release")
            or not has_existing_primary
            or (data.get("model") and model_str and str(data["model"]) == model_str)
        )
    )
    if is_primary:
        data["verified_context"] = entry
        if isinstance(entry.get("max_model_len"), int) and entry["max_model_len"] > 0:
            data["vllm_context"] = int(entry["max_model_len"])
    save_run(run_dir, data)
    return data


def get_context_probe(
    state: dict[str, Any] | None,
    *,
    label: str | None = None,
    model: str | None = None,
    models: tuple[str, ...] = (),
) -> dict[str, Any] | None:
    """Resolve the best matching verified context probe from `run.json`."""
    if not isinstance(state, dict):
        return None
    probes = state.get("context_probes")
    if isinstance(probes, dict):
        if label and isinstance(probes.get(label), dict):
            return probes[label]
        candidates = [m for m in (model, *models) if m]
        for cand in candidates:
            m_name = Path(str(cand)).name
            if isinstance(probes.get(m_name), dict) and not probes[m_name].get("no_spec"):
                return probes[m_name]
            for v in probes.values():
                if isinstance(v, dict) and not v.get("no_spec") and str(v.get("model") or "") == str(cand):
                    return v
    vc = state.get("verified_context")
    if isinstance(vc, dict) and isinstance(vc.get("max_model_len"), int):
        return vc
    if isinstance(probes, dict):
        for allow_no_spec in (False, True):
            for v in probes.values():
                if (
                    isinstance(v, dict)
                    and isinstance(v.get("max_model_len"), int)
                    and (allow_no_spec or not v.get("no_spec"))
                ):
                    return v
    if isinstance(state.get("vllm_context"), int) and state["vllm_context"] > 0:
        return {"max_model_len": int(state["vllm_context"])}
    return None


def update_run(run_dir: Path, **updates: Any) -> dict[str, Any]:
    data = load_run(run_dir)
    data.update(updates)
    save_run(run_dir, data)
    return data


def record_round(run_dir: Path, round_num: int, **fields: Any) -> dict[str, Any]:
    data = load_run(run_dir)
    rounds = dict(data.get("rounds") or {})
    key = f"r{round_num}"
    entry = dict(rounds.get(key) or {})
    entry.update(fields)
    rounds[key] = entry
    data["rounds"] = rounds
    save_run(run_dir, data)
    return data


def should_decouple(model_path: str, *, min_shards: int = 4) -> bool:
    """Whether `model_path` is a local multi-shard checkpoint that benefits from decoupling."""
    p = Path(model_path)
    if not p.is_dir():
        return False
    if safetensors_io.find_index_file(p) is None:
        return False
    return len(list(p.glob("*.safetensors"))) >= min_shards


def default_abliterate_backend(model_path: str) -> str:
    """Pick `'native'` only for non-HF checkpoints (`params.json` without `config.json`,
    such as Mistral 5 / NemoChonk) that `abliterix` cannot load directly; else `'abliterix'`."""
    p = Path(model_path)
    if p.is_dir() and (p / "params.json").is_file() and not (p / "config.json").is_file():
        return "native"
    return "abliterix"
