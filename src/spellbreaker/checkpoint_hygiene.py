# SPDX-License-Identifier: MIT
"""Pre-publish checkpoint asset and processor/tokenizer integrity checks.

Pure-stdlib Layer-0 validation shared by both `spellbreaker.quant.mlx` and
`spellbreaker.distill.release`. Inspects Hugging Face config files and local
`auto_map` Python modules via AST (without executing untrusted remote code) to
catch missing vocabulary assets (such as `tiktoken.model` or SentencePiece
`*.model` files) and broken `processor_config.json` rewrites (such as
`mlx_vlm.convert`'s `processor.save_pretrained()` dropping `auto_map` or
overwriting `processor_class` / `image_processor_type`).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path

CONFIG_FILES_WITH_AUTO_MAP = (
    "config.json",
    "tokenizer_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)

# Native tokenizer/vocab assets that conversion tools like `mlx_vlm.convert`
# can omit when they only copy `*.py`/`*.json` and call `save_pretrained()`.
NATIVE_TOKENIZER_PATTERNS = (
    "*.model",
    "*.tiktoken",
    "tekken.json",
)

LEAKED_EXPORT_PATHS = (
    "evals",
    "eval_cards",
    "lora",
    "MANIFEST.json",
    "verify.json",
    "trial.json",
    "download.log",
)


class CheckpointValidationError(ValueError):
    """Raised when a checkpoint directory fails pre-publish asset/config validation."""

    def __init__(self, model_dir: Path, errors: list[str]):
        self.model_dir = Path(model_dir)
        self.errors = list(errors)
        bullet_list = "\n".join(f"  - {e}" for e in self.errors)
        super().__init__(f"Checkpoint validation failed for {self.model_dir}:\n{bullet_list}")


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def _read_json(path: Path) -> tuple[dict | None, str | None]:
    if not path.is_file():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"{path.name}: invalid JSON ({exc})"
    if not isinstance(data, dict):
        return None, f"{path.name}: expected JSON object, got {type(data).__name__}"
    return data, None


def _iter_local_auto_map_specs(auto_map: object) -> list[tuple[str, str, str]]:
    """Return `(auto_key, module_name, class_name)` for local `auto_map` entries."""
    if not isinstance(auto_map, dict):
        return []
    out: list[tuple[str, str, str]] = []
    for key, val in auto_map.items():
        entries = val if isinstance(val, (list, tuple)) else [val]
        for entry in entries:
            if not isinstance(entry, str) or not entry.strip():
                continue
            spec = entry.strip()
            if "--" in spec or "." not in spec:
                # Cross-repo reference ("org/repo--mod.Cls") or bare class name.
                continue
            mod_name, cls_name = spec.rsplit(".", 1)
            if mod_name and cls_name:
                out.append((str(key), mod_name, cls_name))
    return out


def _inspect_python_module(py_path: Path) -> tuple[set[str], list[str], str | None]:
    """Parse a local `.py` file via AST and return `(class_names, vocab_files, parse_error)`."""
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    except Exception as exc:
        return set(), [], f"{py_path.name}: syntax/read error ({exc})"

    classes: set[str] = set()
    module_dicts: dict[str, dict[str, str]] = {}
    vocab_files: list[str] = []

    def _collect_dict_strings(node: ast.AST) -> dict[str, str]:
        try:
            val = ast.literal_eval(node)
        except Exception:
            return {}
        if isinstance(val, dict):
            return {str(k): v for k, v in val.items() if isinstance(v, str) and v.strip()}
        return {}

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    d = _collect_dict_strings(node.value)
                    if d:
                        module_dicts[target.id] = d
                        if target.id == "VOCAB_FILES_NAMES":
                            vocab_files.extend(d.values())
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            d = _collect_dict_strings(node.value)
            if d:
                module_dicts[node.target.id] = d
                if node.target.id == "VOCAB_FILES_NAMES":
                    vocab_files.extend(d.values())
        elif isinstance(node, ast.ClassDef):
            classes.add(node.name)
            for stmt in node.body:
                value = None
                target_name = None
                if isinstance(stmt, ast.Assign):
                    for t in stmt.targets:
                        if isinstance(t, ast.Name) and t.id == "vocab_files_names":
                            target_name = t.id
                            value = stmt.value
                            break
                elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    if stmt.target.id == "vocab_files_names":
                        target_name = stmt.target.id
                        value = stmt.value
                if target_name and value is not None:
                    if isinstance(value, ast.Name) and value.id in module_dicts:
                        vocab_files.extend(module_dicts[value.id].values())
                    else:
                        vocab_files.extend(_collect_dict_strings(value).values())

    deduped = list(dict.fromkeys(vocab_files))
    return classes, deduped, None


def discover_required_vocab_files(model_dir: Path) -> list[str]:
    """Return local vocabulary filenames required by `auto_map` modules in `model_dir`."""
    model_dir = Path(model_dir)
    found: list[str] = []
    seen_mods: set[str] = set()
    for cfg_name in CONFIG_FILES_WITH_AUTO_MAP:
        cfg, _ = _read_json(model_dir / cfg_name)
        if not cfg:
            continue
        for _, mod_name, _ in _iter_local_auto_map_specs(cfg.get("auto_map")):
            if mod_name in seen_mods:
                continue
            seen_mods.add(mod_name)
            mod_path = model_dir / (mod_name.replace(".", "/") + ".py")
            if mod_path.is_file():
                _, vocab_files, _ = _inspect_python_module(mod_path)
                found.extend(vocab_files)
    return list(dict.fromkeys(found))


def discover_auto_map_modules(model_dir: Path) -> list[Path]:
    """Return existing local `.py` files referenced by any `auto_map` in `model_dir`."""
    model_dir = Path(model_dir)
    paths: list[Path] = []
    seen: set[Path] = set()
    for cfg_name in CONFIG_FILES_WITH_AUTO_MAP:
        cfg, _ = _read_json(model_dir / cfg_name)
        if not cfg:
            continue
        for _, mod_name, _ in _iter_local_auto_map_specs(cfg.get("auto_map")):
            mod_path = model_dir / (mod_name.replace(".", "/") + ".py")
            if mod_path.is_file() and mod_path not in seen:
                seen.add(mod_path)
                paths.append(mod_path)
    return paths


def _check_auto_map_references(model_dir: Path, configs: dict[str, dict], errors: list[str]) -> None:
    checked_vocab: set[str] = set()
    for cfg_name, cfg in configs.items():
        for auto_key, mod_name, cls_name in _iter_local_auto_map_specs(cfg.get("auto_map")):
            rel_py = mod_name.replace(".", "/") + ".py"
            mod_path = model_dir / rel_py
            if not mod_path.is_file():
                errors.append(
                    f"{cfg_name}: auto_map[{auto_key!r}] references missing module {rel_py!r}"
                )
                continue
            classes, vocab_files, parse_err = _inspect_python_module(mod_path)
            if parse_err:
                errors.append(parse_err)
                continue
            if cls_name not in classes:
                errors.append(
                    f"{cfg_name}: auto_map[{auto_key!r}] references class {cls_name!r}, "
                    f"which is not defined in {rel_py!r} (defined: {sorted(classes)})"
                )
            for vf in vocab_files:
                if vf in checked_vocab:
                    continue
                checked_vocab.add(vf)
                vf_path = model_dir / vf
                if not vf_path.is_file():
                    errors.append(
                        f"missing required vocabulary file {vf!r} "
                        f"(declared in {rel_py} VOCAB_FILES_NAMES for {cfg_name} auto_map[{auto_key!r}])"
                    )
                elif vf_path.stat().st_size == 0:
                    errors.append(f"required vocabulary file {vf!r} is empty (0 bytes)")


def _check_processor_config(
    model_dir: Path,
    configs: dict[str, dict],
    src_dir: Path | None,
    errors: list[str],
) -> None:
    proc_cfg = configs.get("processor_config.json")
    preproc_cfg = configs.get("preprocessor_config.json")
    video_cfg = configs.get("video_preprocessor_config.json")

    if proc_cfg is not None:
        proc_class = proc_cfg.get("processor_class")
        proc_auto = (proc_cfg.get("auto_map") or {}).get("AutoProcessor") if isinstance(proc_cfg.get("auto_map"), dict) else None

        # 1. Internal consistency between processor_class and auto_map.AutoProcessor
        if isinstance(proc_auto, str) and "." in proc_auto and "--" not in proc_auto:
            expected_cls = proc_auto.rsplit(".", 1)[1]
            if isinstance(proc_class, str) and proc_class != expected_cls:
                errors.append(
                    f"processor_config.json: processor_class {proc_class!r} disagrees with "
                    f"auto_map.AutoProcessor {proc_auto!r} (expected {expected_cls!r})"
                )

        # 2. Cross-check against sibling preprocessor_config.json / video_preprocessor_config.json
        for sib_name, sib in (("preprocessor_config.json", preproc_cfg), ("video_preprocessor_config.json", video_cfg)):
            if not sib:
                continue
            sib_auto = (sib.get("auto_map") or {}).get("AutoProcessor") if isinstance(sib.get("auto_map"), dict) else None
            if sib_auto and proc_auto != sib_auto:
                errors.append(
                    f"processor_config.json: auto_map.AutoProcessor is {proc_auto!r}, "
                    f"but {sib_name} declares {sib_auto!r}"
                )
            sib_cls = sib.get("processor_class")
            if isinstance(sib_cls, str) and proc_class != sib_cls:
                errors.append(
                    f"processor_config.json: processor_class is {proc_class!r}, "
                    f"but {sib_name} declares {sib_cls!r}"
                )

        # 3. Catch nested mlx-vlm image_processor_type overriding transformers preprocessor_config.json
        nested_img = proc_cfg.get("image_processor")
        if isinstance(nested_img, dict) and preproc_cfg is not None:
            nested_type = nested_img.get("image_processor_type")
            preproc_type = preproc_cfg.get("image_processor_type")
            if isinstance(nested_type, str) and isinstance(preproc_type, str) and nested_type != preproc_type:
                errors.append(
                    f"processor_config.json: nested image_processor.image_processor_type={nested_type!r} "
                    f"conflicts with preprocessor_config.json image_processor_type={preproc_type!r}"
                )

        # 4. If processor_config.json lacks auto_map but local processing_*.py exists, catch mismatched class
        if proc_auto is None and isinstance(proc_class, str):
            local_proc_pys = sorted(model_dir.glob("processing_*.py"))
            if local_proc_pys:
                defined_anywhere: set[str] = set()
                for py in local_proc_pys:
                    cls_set, _, _ = _inspect_python_module(py)
                    defined_anywhere.update(cls_set)
                if defined_anywhere and proc_class not in defined_anywhere:
                    errors.append(
                        f"processor_config.json: processor_class {proc_class!r} has no auto_map and is not "
                        f"defined in {[p.name for p in local_proc_pys]} (defined: {sorted(defined_anywhere)})"
                    )

    # 5. Source-checkpoint parity when src_dir is provided
    if src_dir is not None:
        src_proc, src_err = _read_json(src_dir / "processor_config.json")
        if src_err:
            errors.append(f"source {src_err}")
        elif src_proc is not None:
            if proc_cfg is None:
                errors.append("missing processor_config.json present in source checkpoint")
            else:
                src_auto_map = src_proc.get("auto_map")
                if isinstance(src_auto_map, dict) and src_auto_map:
                    dst_auto_map = proc_cfg.get("auto_map")
                    if not isinstance(dst_auto_map, dict):
                        errors.append(
                            f"processor_config.json: dropped source auto_map {src_auto_map!r}"
                        )
                    else:
                        for k, v in src_auto_map.items():
                            if dst_auto_map.get(k) != v:
                                errors.append(
                                    f"processor_config.json: auto_map[{k!r}] is {dst_auto_map.get(k)!r}, "
                                    f"expected source {v!r}"
                                )
                src_cls = src_proc.get("processor_class")
                if isinstance(src_cls, str) and proc_cfg.get("processor_class") != src_cls:
                    errors.append(
                        f"processor_config.json: processor_class is {proc_cfg.get('processor_class')!r}, "
                        f"expected source {src_cls!r}"
                    )


def _check_source_native_assets(model_dir: Path, src_dir: Path, errors: list[str]) -> None:
    expected: set[str] = set(discover_required_vocab_files(src_dir))
    for pattern in NATIVE_TOKENIZER_PATTERNS:
        for p in src_dir.glob(pattern):
            if p.is_file():
                expected.add(p.name)

    for name in sorted(expected):
        src_file = src_dir / name
        if not src_file.is_file():
            continue
        dst_file = model_dir / name
        if not dst_file.is_file():
            errors.append(f"missing native tokenizer/vocab file {name!r} present in source checkpoint")
            continue
        if dst_file.stat().st_size != src_file.stat().st_size:
            errors.append(
                f"native tokenizer/vocab file {name!r} size mismatch: "
                f"dst={dst_file.stat().st_size} != src={src_file.stat().st_size}"
            )
            continue
        if not os.path.samefile(src_file, dst_file):
            h_src, h_dst = _sha256(src_file), _sha256(dst_file)
            if h_dst != h_src:
                errors.append(
                    f"native tokenizer/vocab file {name!r} SHA-256 mismatch: dst={h_dst} != src={h_src}"
                )

    src_readme = src_dir / "README.md"
    dst_readme = model_dir / "README.md"
    if src_readme.is_file() and dst_readme.is_file() and not dst_readme.is_symlink():
        try:
            if os.path.samefile(src_readme, dst_readme):
                errors.append("README.md is hardlinked to source checkpoint README.md (must be an independent copy)")
        except OSError:
            pass


def validate_checkpoint_assets(
    model_dir: Path,
    *,
    src_dir: Path | None = None,
    forbid_leaked_artifacts: bool = False,
    require_safetensors: bool = False,
    strict: bool = True,
) -> list[str]:
    """Validate tokenizer/processor assets and config consistency before publishing.

    Returns the list of validation error strings (empty when valid). When `strict=True`,
    raises `CheckpointValidationError` if any errors are found.
    """
    model_dir = Path(model_dir)
    src_path = Path(src_dir) if src_dir is not None else None
    errors: list[str] = []

    if not model_dir.is_dir():
        errors.append(f"directory does not exist: {model_dir}")
        if strict:
            raise CheckpointValidationError(model_dir, errors)
        return errors

    if not (model_dir / "config.json").is_file():
        errors.append("missing config.json")

    configs: dict[str, dict] = {}
    for cfg_name in CONFIG_FILES_WITH_AUTO_MAP:
        data, err = _read_json(model_dir / cfg_name)
        if err:
            errors.append(err)
        elif data is not None:
            configs[cfg_name] = data

    _check_auto_map_references(model_dir, configs, errors)
    _check_processor_config(model_dir, configs, src_path, errors)

    if src_path is not None:
        _check_source_native_assets(model_dir, src_path, errors)

    if require_safetensors:
        if not any(p.is_file() for p in model_dir.glob("*.safetensors")):
            errors.append("no .safetensors weight files found")

    if forbid_leaked_artifacts:
        for leaked in LEAKED_EXPORT_PATHS:
            p = model_dir / leaked
            if p.exists() or p.is_symlink():
                errors.append(f"leaked non-release artifact present: {leaked}")
        for partial in sorted(model_dir.glob("*.partial")):
            errors.append(f"stale partial file present: {partial.name}")

    if strict and errors:
        raise CheckpointValidationError(model_dir, errors)
    return errors
