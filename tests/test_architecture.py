# SPDX-License-Identifier: MIT
"""Architectural boundary checks enforced via AST import analysis.

Keeps `spellbreaker`'s package dependency graph a strict one-way DAG:

    Layer 0 (foundation):  config, models, safetensors_io, filters
                               ↓
    Layer 1 (evaluation):  evals
                            ↙      ↘
    Layer 2 (pipelines): distill   quant
                            ↘      ↙
    Layer 3 (surfaces):   remote, audit, cli
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "spellbreaker"

FOUNDATION = {"config", "models", "safetensors_io", "filters"}
ALL_TOP = FOUNDATION | {"evals", "distill", "quant", "remote", "audit", "cli"}


def _internal_imports(py_file: Path) -> list[tuple[int, str]]:
    """Return `(lineno, top_level_component)` for every internal import in `py_file`."""
    rel = py_file.relative_to(SRC_ROOT)
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                base_parts = list(rel.parts[:-1])
                if node.level > 1:
                    base_parts = base_parts[: -(node.level - 1)]
                prefix = ".".join(base_parts + ([mod] if mod else []))
                for alias in node.names:
                    full = f"{prefix}.{alias.name}" if prefix else alias.name
                    top = full.split(".")[0]
                    if top in ALL_TOP:
                        found.append((node.lineno, full))
            elif mod.startswith("spellbreaker."):
                rest = mod[len("spellbreaker.") :]
                top = rest.split(".")[0]
                if top in ALL_TOP:
                    found.append((node.lineno, rest))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("spellbreaker."):
                    rest = alias.name[len("spellbreaker.") :]
                    top = rest.split(".")[0]
                    if top in ALL_TOP:
                        found.append((node.lineno, rest))
    return found


def test_strict_layer_dag():
    """Foundation -> evals -> (distill | quant) -> (remote | audit | cli) has no reverse edges."""
    forbidden: dict[str, set[str]] = {
        "config": ALL_TOP - {"config"},
        "models": ALL_TOP - {"models"},
        "safetensors_io": ALL_TOP - {"safetensors_io"},
        "filters": ALL_TOP - {"filters"},
        "evals": {"distill", "quant", "remote", "audit", "cli"},
        "distill": {"quant", "remote", "audit", "cli"},
        "quant": {"distill", "remote", "audit", "cli"},
    }
    violations: list[str] = []
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        rel = py_file.relative_to(SRC_ROOT)
        owner = rel.parts[0] if len(rel.parts) > 1 else rel.stem
        banned = forbidden.get(owner)
        if not banned:
            continue
        for lineno, target in _internal_imports(py_file):
            top = target.split(".")[0]
            if top in banned:
                violations.append(f"{rel}:{lineno} imports forbidden layer `{target}`")
    assert not violations, "Layer boundary violations:\n" + "\n".join(violations)


def test_quant_trainers_are_decoupled():
    """Model-specific frozen-quantized trainers share `quant_kernels` and never import each other."""
    ergo = SRC_ROOT / "distill" / "ergo_quant.py"
    inkling = SRC_ROOT / "distill" / "inkling2_quant.py"
    ergo_imports = {t for _, t in _internal_imports(ergo)}
    inkling_imports = {t for _, t in _internal_imports(inkling)}
    assert not any("inkling2_quant" in t for t in ergo_imports), f"ergo_quant imports inkling2_quant: {ergo_imports}"
    assert not any("ergo_quant" in t for t in inkling_imports), f"inkling2_quant imports ergo_quant: {inkling_imports}"
