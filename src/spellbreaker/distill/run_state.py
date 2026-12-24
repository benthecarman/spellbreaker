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

import json
from pathlib import Path
from typing import Any

from .. import safetensors_io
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
    save_run(run_dir, data)
    return data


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
