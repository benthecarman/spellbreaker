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

FOUNDATION = {"checkpoint_hygiene", "config", "models", "safetensors_io", "filters"}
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
        "checkpoint_hygiene": ALL_TOP - {"checkpoint_hygiene"},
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


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ids.add(id(node.body[0].value))
    return ids


def test_evals_contain_no_model_specific_branching():
    """Model-specific serving recipes, tool-call parsers, and thinking delimiters belong in
    `spellbreaker.models` (Layer 0), never hardcoded in `spellbreaker.evals`."""
    forbidden_substrings = (
        "deepseek_v41",
        "qwen4_moe",
        "muse_glimmer",
        "inkling2_loop",
        "gemma4_unified",
        "FLASHINFER_MLA_SPARSE_DSV41",
        "TRITON_ATTN",
        "<atem:invoke",
        "｜DSML｜",
        "<|tool_call>",
        "to=self<|message|>",
        "</think>",
    )
    evals_root = SRC_ROOT / "evals"
    violations: list[str] = []
    for py_file in sorted(evals_root.rglob("*.py")):
        rel = py_file.relative_to(SRC_ROOT)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        doc_ids = _docstring_node_ids(tree)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in doc_ids
            ):
                for bad in forbidden_substrings:
                    if bad in node.value:
                        violations.append(f"{rel}:{node.lineno} embeds model-specific token {bad!r}")
    assert not violations, "Model-specific logic leaked into evals/:\n" + "\n".join(violations)


def test_distill_generic_modules_contain_no_model_specific_branching():
    """Generic distillation modules (`targets.py`, `inspect.py`) delegate model-specific weight
    fusions and norm parametrizations to `spellbreaker.models`, never hardcoding them."""
    forbidden = (
        ".attn.wq_a",
        ".attn.wkv",
        "fused_wqa_wkv",
        "gemma3_text",
        "paligemma",
    )
    violations: list[str] = []
    for name in ("targets.py", "inspect.py"):
        py_file = SRC_ROOT / "distill" / name
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        doc_ids = _docstring_node_ids(tree)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in doc_ids
            ):
                for bad in forbidden:
                    if bad in node.value:
                        violations.append(f"distill/{name}:{node.lineno} embeds model-specific token {bad!r}")
    assert not violations, "Model-specific logic leaked into generic distill modules:\n" + "\n".join(violations)


def test_evals_load_tokenizers_only_via_load_tokenizer():
    """All eval modules load tokenizers through `evals.generate.load_tokenizer()` so custom
    non-HF `ModelFamily.tokenizer_loader` hooks work everywhere without per-eval branches."""
    evals_root = SRC_ROOT / "evals"
    violations: list[str] = []
    for py_file in sorted(evals_root.rglob("*.py")):
        rel = py_file.relative_to(SRC_ROOT)
        if rel == Path("evals/generate/templating.py"):
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "from_pretrained":
                if isinstance(node.value, ast.Name) and node.value.id == "AutoTokenizer":
                    violations.append(f"{rel}:{node.lineno} calls AutoTokenizer.from_pretrained directly")
                elif isinstance(node.value, ast.Attribute) and node.value.attr == "AutoTokenizer":
                    violations.append(f"{rel}:{node.lineno} calls AutoTokenizer.from_pretrained directly")
    assert not violations, "Direct AutoTokenizer.from_pretrained calls in evals/:\n" + "\n".join(violations)


def test_layer0_higher_order_hooks(tmp_path, monkeypatch):
    """Verify `tokenizer_loader`, `requires_prompt_token_ids`, `vllm_engine_args_to_cli`,
    `safetensors_io.find_index_file`, `WeightMapSpec.excluded_segments`/`gate_leaf_names`,
    and `min_p` sampling work generically."""
    import json
    import sys
    import types
    import torch.nn as nn

    from spellbreaker import models, safetensors_io
    from spellbreaker.distill import targets
    from spellbreaker.evals import generate
    from spellbreaker.evals.generate import vllm as vllm_mod

    # 1. safetensors_io.find_index_file supports both HF and Mistral consolidated indexes
    d1 = tmp_path / "hf_idx"
    d1.mkdir()
    (d1 / "model.safetensors.index.json").write_text("{}")
    assert safetensors_io.find_index_file(d1) == d1 / "model.safetensors.index.json"
    d2 = tmp_path / "mistral_idx"
    d2.mkdir()
    (d2 / "consolidated.safetensors.index.json").write_text("{}")
    assert safetensors_io.find_index_file(d2) == d2 / "consolidated.safetensors.index.json"

    # 2. vllm_engine_args_to_cli forwards config_format, load_format, and kv_cache_dtype_skip_layers
    prof = models.VLLMServingProfile(
        tokenizer_mode="mistral",
        config_format="mistral",
        load_format="mistral",
        kv_cache_dtype="fp8",
        kv_cache_dtype_skip_layers=("sliding_window",),
    )
    eng = prof.engine_args()
    eng["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    cli = models.vllm_engine_args_to_cli(eng)
    assert "--config-format" in cli and cli[cli.index("--config-format") + 1] == "mistral"
    assert "--load-format" in cli and cli[cli.index("--load-format") + 1] == "mistral"
    assert "--limit-mm-per-prompt" in cli and json.loads(cli[cli.index("--limit-mm-per-prompt") + 1]) == {"image": 0, "video": 0}
    assert "--kv-cache-dtype-skip-layers" in cli and cli[cli.index("--kv-cache-dtype-skip-layers") + 1] == "sliding_window"

    # 3. ModelFamily.tokenizer_loader + requires_prompt_token_ids work without any eval branching
    fake_loader = types.ModuleType("spellbreaker._test_custom_tok_loader")

    class _CustomTok:
        requires_prompt_token_ids = True

        def encode(self, text, add_special_tokens=False):
            return [42, len(text)]

    fake_loader.can_load = lambda p: (Path(p) / "custom.tok").is_file()
    fake_loader.load = lambda p: _CustomTok()
    monkeypatch.setitem(sys.modules, "spellbreaker._test_custom_tok_loader", fake_loader)
    custom_fam = models.ModelFamily(
        name="_test_custom",
        model_types=("_test_custom_arch",),
        serving=models.VLLMServingProfile(default_sampling={"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}),
        weights=models.WeightMapSpec(
            attn_leaf_names=("wo_gate",),
            excluded_segments=("custom_mm_bridge",),
            gate_leaf_names=("wo_gate",),
        ),
        tokenizer_loader="spellbreaker._test_custom_tok_loader",
    )
    monkeypatch.setattr(models, "MODEL_FAMILIES", [*models.MODEL_FAMILIES, custom_fam])

    ck = tmp_path / "custom_ckpt"
    ck.mkdir()
    (ck / "config.json").write_text(json.dumps({"model_type": "_test_custom_arch"}))
    (ck / "custom.tok").write_text("ok")
    tok = generate.load_tokenizer(ck)
    assert isinstance(tok, _CustomTok)
    assert vllm_mod._vllm_prompt_request(tok, "hello") == {"prompt_token_ids": [42, 5]}
    assert generate.resolve_sampling(str(ck), "auto", seed=0) == {"temperature": 1.0, "seed": 0, "min_p": 0.005}

    # 4. WeightMapSpec.excluded_segments & gate_leaf_names scope target discovery cleanly
    class _FakeMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(model_type="_test_custom_arch")
            l0 = nn.Module()
            l0.self_attn = nn.Module()
            l0.self_attn.q_proj = nn.Linear(4, 4, bias=False)
            l0.self_attn.wo_gate = nn.Linear(4, 4, bias=False)
            self.layers = nn.ModuleList([l0])
            b0 = nn.Module()
            b0.self_attn = nn.Module()
            b0.self_attn.q_proj = nn.Linear(4, 4, bias=False)
            self.custom_mm_bridge = nn.Module()
            self.custom_mm_bridge.layers = nn.ModuleList([b0])

    fm = _FakeMod()
    with_gate = set(targets.discover_attention_linears(fm, exclude_gate=False))
    no_gate = set(targets.discover_attention_linears(fm, exclude_gate=True))
    assert with_gate == {"layers.0.self_attn.q_proj", "layers.0.self_attn.wo_gate"}
    assert no_gate == {"layers.0.self_attn.q_proj"}
