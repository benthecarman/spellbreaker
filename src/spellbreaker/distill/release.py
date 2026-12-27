# SPDX-License-Identifier: MIT
"""CPU-only single-rounding `fp64` release merge, verification, and SHA-256 verified HF upload.

Designed to run either locally or inside a zero-GPU Modal CPU Sandbox (`spellbreaker remote
--provider modal --gpus 0 --secret huggingface-write -- distill ... --stage release`):

  1. Merges one or more attention LoRA adapters onto the untouched release in single-rounding
     `fp64` (`targets.merge_adapters_to_release`), writing `MANIFEST.json`.
  2. Verifies `mtp.safetensors` (when present) is byte-identical via SHA-256.
  3. Exports the equivalent PEFT LoRA under `lora/` and validates any model card `README.md`.
  4. Uploads to Hugging Face in resumable batches (or in one atomic `create_commit` when
     `delete_stale_safetensors=True`), comparing exact remote LFS SHA-256 digests
     (`list_repo_tree`) so replaced shards are always overwritten and untouched shards are
     skipped cleanly, asserting target visibility (`private` vs. `public`) before and after,
     and verifying 100% SHA-256 parity across all `.safetensors` files post-upload.
"""

import hashlib
import json
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ..safetensors_io import INDEX_FILENAMES, find_index_file, read_safetensors_header
from . import targets

_README_MAX_MODEL_LEN_RE = re.compile(r"(?:--max-model-len\s+|max_model_len\s*=\s*)([0-9,]+)")
_PLACEHOLDER_RE = re.compile(r"(?<!\$)(?<!\\boxed)(?<!\\text)\{([A-Z][A-Z0-9_]*)\}")
_LOCAL_IMAGE_RE = re.compile(r"!\[[^\]]*\]\((\./[^)\s]+)\)")
_HUB_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_COLLECTION_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*-[0-9a-f]{24}$")
_VALID_BASE_RELATIONS = frozenset({"finetune", "adapter", "merge", "quantized"})
_PICKLE_WEIGHT_EXTS = frozenset({".bin", ".pt", ".pth", ".ckpt"})
_LFS_WEIGHT_EXTS = frozenset({".safetensors", ".gguf"})
_UPLOAD_SKIP_DIRS = frozenset({".git", ".cache", ".huggingface"})
_UPLOAD_SKIP_FILES = frozenset({
    "download.log",
    "trial.json",
    "verify.json",
    ".exported",
    "nvfp4.json",
    "llama.cpp.log",
    "calibration.txt",
    "calibration-raw.txt",
})
_UPLOAD_IGNORE_PATTERNS: tuple[str, ...] = (
    "*.safetensors",
    "**/*.safetensors",
    "*.gguf",
    "**/*.gguf",
    ".git/**",
    ".cache/**",
    ".huggingface/**",
    "download.log",
    "**/download.log",
    "trial.json",
    "**/trial.json",
    "verify.json",
    "**/verify.json",
    ".exported",
    "**/.exported",
    "nvfp4.json",
    "**/nvfp4.json",
    "llama.cpp.log",
    "**/llama.cpp.log",
    "calibration.txt",
    "**/calibration.txt",
    "calibration-raw.txt",
    "**/calibration-raw.txt",
    "*-calibration.txt",
    "**/*-calibration.txt",
    "*-manifest.json",
    "**/*-manifest.json",
    "*.partial",
    "**/*.partial",
    "*.partial.gguf",
    "**/*.partial.gguf",
)
_TOKENIZER_SENTINELS = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tekken.json",
    "tiktoken.model",
    "tokenizer.model",
)
_HUB_VERIFY_EXACT_FILES = frozenset({
    "config.json",
    "params.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "vocab.json",
    "merges.txt",
    "tekken.json",
    "tiktoken.model",
    "tokenizer.model",
    "spiece.model",
    "preprocessor_config.json",
    "processor_config.json",
})
# Verified official HF Hub Benchmark dataset IDs and task IDs (validated against Hub eval.yaml).
HUB_BENCHMARK_SPECS: tuple[dict[str, Any], ...] = (
    {
        "suite_keys": ("gpqa_diamond", "gpqa"),
        "filename": "gpqa_diamond.yaml",
        "dataset_id": "Idavidrein/gpqa",
        "task_id": "diamond",
        "metric_path": ("accuracy",),
        "scale": 100.0,
        "label": "GPQA Diamond",
    },
    {
        "suite_keys": ("ifbench",),
        "filename": "ifbench.yaml",
        "dataset_id": "allenai/IFBench_test",
        "task_id": "prompt_level_loose",
        "metric_path": ("prompt_loose",),
        "scale": 100.0,
        "label": "IFBench (prompt-level loose)",
    },
    {
        "suite_keys": ("aime",),
        "filename": "aime_2026.yaml",
        "dataset_id": "MathArena/aime_2026",
        "task_id": "MathArena/aime_2026",
        "metric_path": ("by_year", "2026", "avg_at_k"),
        "scale": 100.0,
        "label": "AIME 2026 (avg@k)",
    },
)


def sha256_file(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    with path.open("rb") as f:
        if hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
            except OSError:
                pass
        try:
            if hasattr(hashlib, "file_digest"):
                return hashlib.file_digest(f, "sha256").hexdigest()
            h = hashlib.sha256()
            while True:
                chunk = f.read(chunk_bytes)
                if not chunk:
                    break
                h.update(chunk)
            return h.hexdigest()
        finally:
            if hasattr(os, "posix_fadvise"):
                try:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass


def format_context_gpu(context_probe: dict | None) -> str:
    """Human-readable GPU label from a `probe_context_details()` record (e.g. `1x RTX 5090 (32.0 GiB)`)."""
    if not isinstance(context_probe, dict):
        return ""
    gpus = context_probe.get("gpus")
    gpu_name = context_probe.get("gpu_name")
    mem_gib = context_probe.get("gpu_memory_gib")
    parts: list[str] = []
    if isinstance(gpus, int) and gpus > 0 and gpu_name:
        parts.append(f"{gpus}x {gpu_name}")
    elif gpu_name:
        parts.append(str(gpu_name))
    elif isinstance(gpus, int) and gpus > 0:
        parts.append(f"{gpus} GPU" + ("s" if gpus != 1 else ""))
    if isinstance(mem_gib, (int, float)) and mem_gib > 0:
        parts.append(f"({mem_gib:.1f} GiB)")
    return " ".join(parts)


def interpolate_readme(
    template_text: str,
    summary: dict,
    *,
    context_probe: dict | None = None,
) -> str:
    """Interpolate exact `MANIFEST.json` merge stats and verified `probe-context` fields."""
    rendered = template_text
    if "mean_rel_delta" in summary:
        rendered = rendered.replace("{MEAN_REL_DELTA}", f"{summary['mean_rel_delta'] * 100:.2f}%")
    if "max_rel_delta" in summary:
        rendered = rendered.replace("{MAX_REL_DELTA}", f"{summary['max_rel_delta'] * 100:.2f}%")
    if "unchanged_tensors" in summary:
        rendered = rendered.replace("{UNCHANGED_TENSORS}", f"{summary['unchanged_tensors']:,}")
    if "edited_shards" in summary:
        rendered = rendered.replace("{EDITED_SHARDS}", str(summary["edited_shards"]))
    if "total_shards" in summary:
        rendered = rendered.replace("{TOTAL_SHARDS}", str(summary["total_shards"]))
    if isinstance(context_probe, dict):
        max_len = context_probe.get("max_model_len")
        if isinstance(max_len, int) and max_len > 0:
            rendered = (
                rendered
                .replace("{MAX_CONTEXT}", str(max_len))
                .replace("{VERIFIED_CONTEXT}", str(max_len))
                .replace("{MAX_CONTEXT_FORMATTED}", f"{max_len:,}")
            )
            native_max = context_probe.get("native_max_position")
            native_val = int(native_max) if isinstance(native_max, int) and native_max > 0 else max_len
            rendered = rendered.replace("{NATIVE_MAX_CONTEXT}", f"{native_val:,}")
        gpu_label = format_context_gpu(context_probe)
        if gpu_label:
            rendered = rendered.replace("{CONTEXT_GPU}", gpu_label)
    return rendered


def check_readme_context_warnings(readme_text: str, context_probe: dict | None) -> list[str]:
    """Warn if `readme_text` advertises a `--max-model-len` far below the verified `probe-context` length."""
    if not isinstance(context_probe, dict):
        return []
    verified = context_probe.get("max_model_len")
    if not isinstance(verified, int) or verified <= 0:
        return []
    found = [int(m.group(1).replace(",", "")) for m in _README_MAX_MODEL_LEN_RE.finditer(readme_text)]
    if not found:
        return []
    conservative = [n for n in found if n < int(verified * 0.9)]
    if not conservative:
        return []
    gpu_label = format_context_gpu(context_probe)
    hw_note = f" on {gpu_label}" if gpu_label else ""
    uniq = ", ".join(f"{n:,}" for n in sorted(set(conservative)))
    return [
        f"README.md specifies conservative max_model_len ({uniq}) below verified probe-context "
        f"{verified:,}{hw_note}; update the Quick Start or probe the target GPU tier with "
        f"`spellbreaker probe-context`."
    ]


def render_readme(
    template_text: str,
    summary: dict,
    *,
    context_probe: dict | None = None,
) -> str:
    """Interpolate exact `MANIFEST.json` merge stats (and optional verified context) into a
    model card and forbid em/en-dashes."""
    rendered = interpolate_readme(template_text, summary, context_probe=context_probe)
    if "\u2014" in rendered or "\u2013" in rendered:
        raise ValueError("README contains em-dash or en-dash characters; replace with ASCII '-'")
    return rendered


def parse_readme_frontmatter(text: str) -> tuple[dict[str, Any] | None, str]:
    """Parse leading YAML frontmatter (`--- ... ---`) from a Hugging Face `README.md`.

    Returns `(frontmatter_dict, body)` or `(None, text)` when no frontmatter block is
    present. Raises `ValueError` on malformed YAML or non-mapping frontmatter.
    """
    norm = text.replace("\r\n", "\n")
    if not norm.startswith("---\n") and norm != "---":
        return None, text
    lines = norm.split("\n")
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        raise ValueError("README.md has an unclosed YAML frontmatter block (missing closing '---')")
    raw_yaml = "\n".join(lines[1:end_idx])
    try:
        parsed = yaml.safe_load(raw_yaml)
    except yaml.YAMLError as exc:
        raise ValueError(f"README.md YAML frontmatter failed to parse: {exc}") from exc
    if parsed is None:
        parsed = {}
    if not isinstance(parsed, dict):
        raise ValueError(f"README.md YAML frontmatter must be a mapping, got {type(parsed).__name__}")
    body = "\n".join(lines[end_idx + 1 :])
    return parsed, body


def _is_hub_repo_id(val: Any) -> bool:
    return isinstance(val, str) and bool(_HUB_REPO_ID_RE.match(val.strip()))


def extract_base_model_id(readme_text: str) -> str | None:
    """Return the Hub `base_model` repo ID from `README.md` YAML frontmatter, if valid."""
    try:
        fm, _ = parse_readme_frontmatter(readme_text)
    except ValueError:
        return None
    if not fm:
        return None
    bm = fm.get("base_model")
    if isinstance(bm, list) and bm:
        bm = bm[0]
    if _is_hub_repo_id(bm):
        return str(bm).strip()
    return None


def _is_vlm_checkpoint(release_dir: Path) -> bool:
    cfg_p = release_dir / "config.json"
    if cfg_p.is_file():
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and any(
                k in cfg for k in ("vision_config", "visual", "vision_encoder", "vision_tower")
            ):
                return True
        except (OSError, json.JSONDecodeError):
            pass
    params_p = release_dir / "params.json"
    if params_p.is_file():
        try:
            params = json.loads(params_p.read_text(encoding="utf-8"))
            if isinstance(params, dict) and any(k in params for k in ("vision_encoder", "vision_config")):
                return True
        except (OSError, json.JSONDecodeError):
            pass
    return False


def validate_release_readme(
    readme_text: str,
    *,
    release_dir: Path | None = None,
    src_readme_path: Path | None = None,
) -> dict[str, Any]:
    """Validate a Hugging Face release `README.md` before upload.

    Checks YAML frontmatter presence/validity, required Hub metadata (`base_model`,
    `base_model_relation`, `license`, `pipeline_tag`, `library_name`, `language`),
    VLM `pipeline_tag` consistency, uninterpolated `{PLACEHOLDER}` tokens, em/en-dashes,
    untouched upstream card copies, and referenced local `./` images.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if "\u2014" in readme_text or "\u2013" in readme_text:
        errors.append("README.md contains em-dash or en-dash characters; replace with ASCII '-'")

    if src_readme_path is not None and src_readme_path.is_file():
        try:
            if readme_text == src_readme_path.read_text(encoding="utf-8", errors="ignore"):
                errors.append(
                    "README.md is identical to the untouched upstream README.md; pass --readme with a release card"
                )
        except OSError:
            pass

    placeholders = sorted(set(_PLACEHOLDER_RE.findall(readme_text)))
    if placeholders:
        errors.append(f"README.md contains uninterpolated placeholder(s): {', '.join('{' + p + '}' for p in placeholders[:8])}")

    fm: dict[str, Any] | None = None
    try:
        fm, _body = parse_readme_frontmatter(readme_text)
    except ValueError as exc:
        errors.append(str(exc))

    if fm is None:
        errors.append("README.md is missing leading YAML frontmatter ('--- ... ---')")
    else:
        bm = fm.get("base_model")
        bm_list = bm if isinstance(bm, list) else ([bm] if bm is not None else [])
        if not bm_list or not all(_is_hub_repo_id(x) for x in bm_list):
            errors.append(f"README.md frontmatter `base_model` must be a Hub repo id ('org/model'), got {bm!r}")

        rel = fm.get("base_model_relation")
        if rel not in _VALID_BASE_RELATIONS:
            errors.append(
                f"README.md frontmatter `base_model_relation` must be one of {sorted(_VALID_BASE_RELATIONS)}, got {rel!r}"
            )
        elif rel == "quantized":
            warnings.append(
                "README.md uses `base_model_relation: quantized`; for HF Model Tree discoverability, "
                "prefer flat `base_model: <upstream>` + `base_model_relation: finetune`."
            )

        lic = fm.get("license")
        if not isinstance(lic, str) or not lic.strip():
            errors.append("README.md frontmatter is missing non-empty `license`")

        ptag = fm.get("pipeline_tag")
        if not isinstance(ptag, str) or not ptag.strip():
            errors.append("README.md frontmatter is missing non-empty `pipeline_tag`")
        elif release_dir is not None and ptag.strip() == "text-generation" and _is_vlm_checkpoint(release_dir):
            errors.append(
                "README.md sets `pipeline_tag: text-generation` on a vision-language checkpoint; "
                "use `pipeline_tag: image-text-to-text`"
            )

        lib = fm.get("library_name")
        if not isinstance(lib, str) or not lib.strip():
            errors.append("README.md frontmatter is missing non-empty `library_name` (e.g. transformers, gguf, mlx)")

        lang = fm.get("language")
        lang_ok = (
            (isinstance(lang, str) and bool(lang.strip()))
            or (isinstance(lang, list) and len(lang) > 0 and all(isinstance(x, str) and bool(x.strip()) for x in lang))
        )
        if not lang_ok:
            errors.append("README.md frontmatter is missing non-empty `language` (e.g. `['en']`)")

    if release_dir is not None:
        for rel_img in sorted(set(_LOCAL_IMAGE_RE.findall(readme_text))):
            clean_img = re.split(r"[?#]", rel_img, maxsplit=1)[0]
            img_path = release_dir / clean_img.removeprefix("./")
            if not img_path.is_file():
                errors.append(f"README.md references local image '{rel_img}' which does not exist at {img_path}")

    if errors:
        raise ValueError("Release README.md validation failed:\n  - " + "\n  - ".join(errors))
    return {"frontmatter": fm or {}, "warnings": warnings}


def _find_pickle_weight_files(release_dir: Path) -> list[str]:
    bad: list[str] = []
    for p in sorted(release_dir.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(release_dir).parts
        if rel_parts[0] in _UPLOAD_SKIP_DIRS:
            continue
        if p.suffix.lower() in _PICKLE_WEIGHT_EXTS:
            bad.append(p.relative_to(release_dir).as_posix())
    return bad


def validate_release_dir(
    release_dir: Path,
    *,
    check_tokenizer: bool = True,
) -> dict[str, Any]:
    """Run zero-GPU pre-upload integrity validation on a release directory.

    Checks:
      1. Zero stray pickle weight files (`*.bin`, `*.pt`, `*.pth`, `*.ckpt`).
      2. Valid JSON for `config.json` / `params.json` and `generation_config.json`.
      3. 100% safetensors index ↔ shard/key parity (or valid single-shard header) and zero
         orphan root `.safetensors` files.
      4. Valid PEFT `lora/adapter_config.json` (must not leak local filesystem paths) and
         readable `lora/adapter_model.safetensors` when `lora/` is present.
      5. Tokenizer loadability and prose-token survival when tokenizer files are present.
      6. `LICENSE` / `LICENSE.md` presence (warning if absent).
    """
    release_dir = Path(release_dir)
    errors: list[str] = []
    warnings: list[str] = []

    pickles = _find_pickle_weight_files(release_dir)
    if pickles:
        errors.append(
            f"Found pickle/PyTorch weight file(s) in release dir (prefer safetensors/GGUF only): {pickles[:5]}"
        )

    root_st = sorted(p for p in release_dir.iterdir() if p.is_file() and p.suffix == ".safetensors")
    root_gguf = sorted(p for p in release_dir.iterdir() if p.is_file() and p.suffix == ".gguf")
    if not root_st and not root_gguf:
        errors.append(f"No .safetensors or .gguf weight files found in {release_dir}")

    cfg_p = release_dir / "config.json"
    params_p = release_dir / "params.json"
    if root_st and not cfg_p.is_file() and not params_p.is_file():
        errors.append("Safetensors release is missing both config.json and params.json")
    for jp in (cfg_p, params_p, release_dir / "generation_config.json"):
        if jp.is_file():
            try:
                obj = json.loads(jp.read_text(encoding="utf-8"))
                if not isinstance(obj, dict):
                    errors.append(f"{jp.name} must contain a JSON object")
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"{jp.name} is invalid JSON: {exc}")

    idx_p = find_index_file(release_dir)
    if idx_p is not None:
        try:
            idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
            wmap = idx_obj.get("weight_map")
            if not isinstance(wmap, dict) or not wmap:
                errors.append(f"{idx_p.name} has empty or invalid weight_map")
            else:
                expected_by_shard: dict[str, set[str]] = {}
                for k, sh in wmap.items():
                    expected_by_shard.setdefault(str(sh), set()).add(str(k))
                for sh, expected_keys in sorted(expected_by_shard.items()):
                    sh_p = release_dir / sh
                    if not sh_p.is_file():
                        errors.append(f"{idx_p.name} references missing shard '{sh}'")
                        continue
                    try:
                        _, hdr = read_safetensors_header(sh_p)
                        actual_keys = set(hdr.keys())
                        if actual_keys != expected_keys:
                            missing = sorted(expected_keys - actual_keys)[:3]
                            extra = sorted(actual_keys - expected_keys)[:3]
                            errors.append(
                                f"Shard '{sh}' keys do not match {idx_p.name} "
                                f"(missing={missing}, unindexed={extra})"
                            )
                    except Exception as exc:
                        errors.append(f"Shard '{sh}' has unreadable safetensors header: {exc}")
                allowed_extra = {"mtp.safetensors"}
                orphan_shards = sorted(
                    p.name for p in root_st
                    if p.name not in expected_by_shard and p.name not in allowed_extra
                )
                if orphan_shards:
                    errors.append(f"Orphan root .safetensors file(s) not referenced by {idx_p.name}: {orphan_shards[:5]}")
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{idx_p.name} is invalid JSON: {exc}")
    elif root_st:
        non_mtp_root = [p for p in root_st if p.name != "mtp.safetensors"]
        if len(non_mtp_root) > 1:
            errors.append(
                f"Multi-shard safetensors release ({len(non_mtp_root)} shards) is missing a safetensors index file "
                f"(expected one of {sorted(INDEX_FILENAMES)})"
            )
        for sh_p in root_st:
            try:
                _, hdr = read_safetensors_header(sh_p)
                if not hdr:
                    errors.append(f"Safetensors file '{sh_p.name}' contains 0 tensors")
            except Exception as exc:
                errors.append(f"Safetensors file '{sh_p.name}' has unreadable header: {exc}")

    lora_dir = release_dir / "lora"
    if lora_dir.is_dir():
        lora_cfg_p = lora_dir / "adapter_config.json"
        lora_st_p = lora_dir / "adapter_model.safetensors"
        if not lora_cfg_p.is_file():
            errors.append("lora/ directory is missing adapter_config.json")
        else:
            try:
                lcfg = json.loads(lora_cfg_p.read_text(encoding="utf-8"))
                if not isinstance(lcfg, dict):
                    errors.append("lora/adapter_config.json must contain a JSON object")
                else:
                    bm_path = lcfg.get("base_model_name_or_path")
                    if isinstance(bm_path, str) and (
                        bm_path.startswith("/") or bm_path.startswith(".") or not _is_hub_repo_id(bm_path)
                    ):
                        errors.append(
                            f"lora/adapter_config.json `base_model_name_or_path` must be a Hub repo id, "
                            f"got local/invalid path {bm_path!r} (pass --base-model-id or set `base_model` in README.md)"
                        )
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"lora/adapter_config.json is invalid JSON: {exc}")
        if not lora_st_p.is_file():
            errors.append("lora/ directory is missing adapter_model.safetensors")
        else:
            try:
                _, lhdr = read_safetensors_header(lora_st_p)
                if not lhdr:
                    errors.append("lora/adapter_model.safetensors contains 0 tensors")
            except Exception as exc:
                errors.append(f"lora/adapter_model.safetensors has unreadable header: {exc}")

    if check_tokenizer and any((release_dir / f).is_file() for f in _TOKENIZER_SENTINELS):
        try:
            from .. import models as _models
            from ..evals import generate

            tok = generate.load_tokenizer(str(release_dir))
            bad_stripped = [
                s for s in ("\n", "\n\n", "<code>", "<table>")
                if s in _models.strip_tokens_for_tokenizer(tok)
            ]
            if bad_stripped:
                warnings.append(f"Tokenizer strip_tokens would strip prose tokens: {bad_stripped}")
        except Exception as exc:
            errors.append(f"Tokenizer failed to load from {release_dir}: {type(exc).__name__}: {exc}")

    if not any((release_dir / lic).is_file() for lic in ("LICENSE", "LICENSE.md", "LICENSE.txt")):
        warnings.append("No LICENSE / LICENSE.md file found in release directory (ensure upstream license is included)")

    if errors:
        raise ValueError("Release directory validation failed:\n  - " + "\n  - ".join(errors))
    return {"ok": True, "warnings": warnings, "root_safetensors": len(root_st), "root_gguf": len(root_gguf)}


def emit_eval_results(
    eval_summary: dict[str, Any],
    out_dir: Path,
    *,
    repo_id: str | None = None,
    eval_date: str | None = None,
) -> list[Path]:
    """Emit Hugging Face Hub `.eval_results/*.yaml` files from a `qualify_summary.json` dict.

    Only emits benchmarks whose official Hub Benchmark `dataset.id` and `task_id` are
    verified in `HUB_BENCHMARK_SPECS` so Hub push-time validation always succeeds.
    """
    out_dir = Path(out_dir)
    date_str = eval_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    source_block: dict[str, str] | None = None
    if repo_id and _is_hub_repo_id(repo_id):
        org_or_user = repo_id.split("/", 1)[0]
        source_block = {
            "url": f"https://huggingface.co/{repo_id}",
            "name": "Model Card",
            "user": org_or_user,
        }

    written: list[Path] = []
    for spec in HUB_BENCHMARK_SPECS:
        node: Any = None
        for skey in spec["suite_keys"]:
            cand = eval_summary.get(skey)
            if isinstance(cand, dict):
                node = cand
                break
        if not isinstance(node, dict):
            continue
        cur: Any = node
        for key in spec["metric_path"]:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                cur = None
                break
        if not isinstance(cur, (int, float)):
            continue
        val = round(float(cur) * float(spec["scale"]), 2)
        effort = node.get("effort") or eval_summary.get("primary_effort")
        note_parts = [spec["label"], "uncapped generation"]
        if effort:
            note_parts.append(f"effort={effort}")
        entry: dict[str, Any] = {
            "dataset": {
                "id": spec["dataset_id"],
                "task_id": spec["task_id"],
            },
            "value": val,
            "date": date_str,
        }
        if source_block is not None:
            entry["source"] = dict(source_block)
        entry["notes"] = ", ".join(note_parts)

        target_dir = out_dir / ".eval_results"
        target_dir.mkdir(parents=True, exist_ok=True)
        yaml_p = target_dir / spec["filename"]
        yaml_p.write_text(yaml.safe_dump([entry], sort_keys=False, allow_unicode=True), encoding="utf-8")
        written.append(yaml_p)
    return written


def merge_and_verify_release(
    adapter_specs: list[tuple[Path, float]],
    src_release: Path,
    dst_release: Path,
    base_model_id: str | None = None,
    readme_path: Path | None = None,
    export_lora: bool = True,
    context_probe: dict | None = None,
) -> dict:
    """Merge `adapter_specs` in single-rounding `fp64`, verify `mtp.safetensors` SHA-256,
    export PEFT LoRA (for single-adapter releases), and write `verify.json`."""
    src = src_release.resolve()
    dst = dst_release
    manifest_p = dst / "MANIFEST.json"
    if manifest_p.exists():
        summary = json.loads(manifest_p.read_text())
    else:
        summary = targets.merge_adapters_to_release(
            adapter_specs, src, dst, write_manifest=True, verbose=True, resume=True,
        )

    mtp_sha = None
    src_mtp = src / "mtp.safetensors"
    if src_mtp.exists():
        dst_mtp = dst / "mtp.safetensors"
        if not dst_mtp.exists():
            raise RuntimeError(f"Merged release missing mtp.safetensors at {dst_mtp}")
        if os.path.samefile(src_mtp, dst_mtp):
            mtp_sha = sha256_file(dst_mtp)
        else:
            src_sz, dst_sz = src_mtp.stat().st_size, dst_mtp.stat().st_size
            if src_sz != dst_sz:
                raise RuntimeError(f"mtp.safetensors size mismatch: {src_sz} != {dst_sz}")
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_src = pool.submit(sha256_file, src_mtp)
                f_dst = pool.submit(sha256_file, dst_mtp)
                h_src, h_dst = f_src.result(), f_dst.result()
            if h_src != h_dst:
                raise RuntimeError(f"mtp.safetensors SHA-256 mismatch: {h_src} != {h_dst}")
            mtp_sha = h_dst

    rendered_readme: str | None = None
    if readme_path is not None and readme_path.exists():
        rendered_readme = render_readme(readme_path.read_text(), summary, context_probe=context_probe)
        (dst / "README.md").write_text(rendered_readme)

    if export_lora and len(adapter_specs) == 1:
        a_path, mult = adapter_specs[0]
        resolved_base_id = (
            base_model_id
            or (extract_base_model_id(rendered_readme) if rendered_readme else None)
        )
        targets.export_peft_lora(a_path, dst / "lora", base_model=resolved_base_id, mult=mult, src_release=src)

    verify = {
        "edited_tensors": summary["edited_tensors"],
        "unchanged_tensors": summary["unchanged_tensors"],
        "edited_shards": summary["edited_shards"],
        "total_shards": summary["total_shards"],
        "mean_rel_delta": summary["mean_rel_delta"],
        "max_rel_delta": summary["max_rel_delta"],
        "mtp_sha256": mtp_sha,
    }
    (dst / "verify.json").write_text(json.dumps(verify, indent=2) + "\n")
    return verify


def _remote_repo_state(api, repo_id: str) -> tuple[dict[str, str], set[str]]:
    remote_sha: dict[str, str] = {}
    remote_paths: set[str] = set()
    for entry in api.list_repo_tree(repo_id=repo_id, repo_type="model", recursive=True):
        path = getattr(entry, "path", None)
        if not path:
            continue
        remote_paths.add(path)
        lfs = getattr(entry, "lfs", None)
        if lfs and "sha256" in lfs:
            remote_sha[path] = lfs["sha256"]
    return remote_sha, remote_paths


def _should_skip_upload_file(p: Path, release_dir: Path) -> bool:
    rel_parts = p.relative_to(release_dir).parts
    if not rel_parts or rel_parts[0] in _UPLOAD_SKIP_DIRS:
        return True
    name = p.name
    if name in _UPLOAD_SKIP_FILES or name.endswith("-manifest.json") or name.endswith("-calibration.txt"):
        return True
    if name.endswith(".partial") or name.endswith(".partial.gguf"):
        return True
    return False


def _discover_lfs_weight_files(release_dir: Path) -> list[Path]:
    """Find all `.safetensors` and `.gguf` weight files recursively (including `lora/`)."""
    found: list[Path] = []
    for p in sorted(release_dir.rglob("*")):
        if not p.is_file() or _should_skip_upload_file(p, release_dir):
            continue
        if p.suffix.lower() in _LFS_WEIGHT_EXTS:
            found.append(p)
    return found


def _norm_str_list(val: Any) -> list[str]:
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    if isinstance(val, list):
        return [str(x).strip() for x in val if isinstance(x, str) and x.strip()]
    return []


def _verify_hub_card_data(info_after, release_dir: Path) -> None:
    """Verify that Hugging Face parsed `README.md` YAML metadata without dropping key fields."""
    if not hasattr(info_after, "card_data"):
        return
    readme_p = release_dir / "README.md"
    if not readme_p.is_file():
        return
    try:
        local_fm, _ = parse_readme_frontmatter(readme_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not local_fm:
        return
    card_data = info_after.card_data
    if card_data is None:
        raise RuntimeError(
            "Post-upload Hub check failed: Hub returned card_data=None for README.md with YAML frontmatter"
        )
    remote_dict = card_data.to_dict() if hasattr(card_data, "to_dict") else (dict(card_data) if isinstance(card_data, dict) else {})
    if not remote_dict:
        raise RuntimeError("Post-upload Hub check failed: Hub returned empty card_data for README.md frontmatter")
    mismatches: list[str] = []
    for field in ("license", "pipeline_tag", "library_name", "base_model_relation"):
        exp = local_fm.get(field)
        if isinstance(exp, str) and exp.strip():
            got = remote_dict.get(field)
            if got != exp.strip():
                mismatches.append(f"{field}: expected {exp.strip()!r}, Hub parsed {got!r}")
    exp_bm = set(_norm_str_list(local_fm.get("base_model")))
    if exp_bm:
        got_bm = set(_norm_str_list(remote_dict.get("base_model")))
        if not exp_bm.issubset(got_bm):
            mismatches.append(f"base_model: expected {sorted(exp_bm)}, Hub parsed {remote_dict.get('base_model')!r}")
    exp_lang = set(_norm_str_list(local_fm.get("language")))
    if exp_lang:
        got_lang = set(_norm_str_list(remote_dict.get("language")))
        if not exp_lang.issubset(got_lang):
            mismatches.append(f"language: expected {sorted(exp_lang)}, Hub parsed {remote_dict.get('language')!r}")
    if mismatches:
        raise RuntimeError("Post-upload Hub card_data mismatch:\n  - " + "\n  - ".join(mismatches))


def _resolve_hf_api(api=None, token: str | None = None):
    if api is not None:
        return api
    from huggingface_hub import HfApi

    tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return HfApi(token=tok)


def upload_release_verified(
    release_dir: Path,
    repo_id: str,
    private: bool = True,
    batch_size: int = 6,
    squash: bool = False,
    delete_stale_safetensors: bool = False,
    require_readme: bool = False,
    src_readme_path: Path | None = None,
    token: str | None = None,
    api=None,
) -> dict:
    """Upload `release_dir` to Hugging Face with exact LFS SHA-256 diffing, strict visibility
    checks before/after upload, and 100% post-upload SHA-256 parity verification across all
    `.safetensors` (including `lora/`) and `.gguf` weight files.

    When `delete_stale_safetensors=True` (e.g. shard-count or in-place shard updates), all
    changed weight files, metadata/index/README/LoRA files, and deletions of obsolete root
    `.safetensors` (plus any obsolete shard index when moving to single-shard) are committed
    atomically in a single `create_commit` (LFS blobs are pre-uploaded before the git ref
    updates) so live pullers never observe mismatched shards and indexes.
    """
    t0 = time.time()
    release_dir = Path(release_dir)

    pickles = _find_pickle_weight_files(release_dir)
    if pickles:
        raise ValueError(
            f"Refusing to upload pickle/PyTorch weight file(s) (use safetensors/GGUF only): {pickles[:5]}"
        )
    if require_readme:
        readme_p = release_dir / "README.md"
        if not readme_p.is_file():
            raise ValueError(f"Refusing to upload: missing README.md in {release_dir}")
        v_readme = validate_release_readme(
            readme_p.read_text(encoding="utf-8"),
            release_dir=release_dir,
            src_readme_path=src_readme_path,
        )
        for warn in v_readme["warnings"]:
            print(f"[release] warning: {warn}", flush=True)

    api = _resolve_hf_api(api=api, token=token)

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    if not private:
        api.update_repo_settings(repo_id=repo_id, repo_type="model", private=False)
    info_before = api.repo_info(repo_id=repo_id, repo_type="model")
    if bool(info_before.private) is not bool(private):
        raise RuntimeError(f"Refusing to upload: {repo_id} private={info_before.private} != expected {private}")

    # Start local LFS weight SHA-256 hashing immediately so it overlaps with Step 1 metadata
    # upload and remote LFS tree listing.
    weight_files = _discover_lfs_weight_files(release_dir)
    hash_pool = ThreadPoolExecutor(max_workers=min(8, len(weight_files))) if weight_files else None
    hash_futures = [hash_pool.submit(sha256_file, p) for p in weight_files] if hash_pool is not None else []
    try:
        if not delete_stale_safetensors:
            # 1. Upload metadata, configs, tokenizer, README, MANIFEST, .eval_results, and lora config first.
            api.upload_folder(
                folder_path=str(release_dir),
                repo_id=repo_id,
                repo_type="model",
                ignore_patterns=list(_UPLOAD_IGNORE_PATTERNS),
                commit_message="Upload config, tokenizer, manifest, LoRA config, and model card",
            )

        # 2. Fetch remote LFS SHA-256 digests + file paths and collect finished local hashes.
        remote_sha, remote_paths = _remote_repo_state(api, repo_id)
        hashes = [fut.result() for fut in hash_futures]
    finally:
        if hash_pool is not None:
            hash_pool.shutdown(wait=True, cancel_futures=True)

    local_shas: dict[str, str] = {}
    pending: list[str] = []
    for p, h in zip(weight_files, hashes):
        rel = p.relative_to(release_dir).as_posix()
        local_shas[rel] = h
        if remote_sha.get(rel) != h:
            pending.append(rel)

    stale_removed: list[str] = []
    stale_indexes: list[str] = []
    batches = 0
    if delete_stale_safetensors:
        # Single atomic commit: changed weight files + metadata/index/README/lora + stale deletes.
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete

        stale_removed = sorted(
            rel for rel in remote_paths
            if "/" not in rel and rel.endswith(".safetensors") and rel not in local_shas
        )
        stale_indexes = sorted(
            name for name in INDEX_FILENAMES
            if name in remote_paths and not (release_dir / name).is_file()
        )
        ops = [
            CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(release_dir / rel))
            for rel in pending
        ]
        for p in sorted(release_dir.rglob("*")):
            if not p.is_file() or _should_skip_upload_file(p, release_dir):
                continue
            rel = p.relative_to(release_dir).as_posix()
            if rel in local_shas:
                continue
            ops.append(CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(p)))
        for rel in stale_removed + stale_indexes:
            ops.append(CommitOperationDelete(path_in_repo=rel))
        if ops:
            batches = 1 if pending else 0
            api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                operations=ops,
                commit_message=(
                    f"Atomic release update ({len(pending)} weight file(s), remove {len(stale_removed)} obsolete shard(s))"
                    if (pending or stale_removed)
                    else "Upload config, tokenizer, manifest, LoRA, and model card"
                ),
            )
        if (pending or stale_removed) and squash:
            api.super_squash_history(repo_id=repo_id, repo_type="model", commit_message="Squash history for clean release")
    else:
        leftover_stale = sorted(
            rel for rel in remote_paths
            if "/" not in rel and rel.endswith(".safetensors") and rel not in local_shas
        )
        if leftover_stale:
            print(
                f"[release] WARNING: {len(leftover_stale)} remote *.safetensors not present locally "
                f"(e.g. {leftover_stale[0]}); pass --delete-stale-shards to remove atomically.",
                flush=True,
            )
        if pending and squash:
            stale = [rel for rel in pending if rel in remote_sha]
            if stale:
                from huggingface_hub import CommitOperationDelete

                api.create_commit(
                    repo_id=repo_id,
                    repo_type="model",
                    operations=[CommitOperationDelete(path_in_repo=rel) for rel in stale],
                    commit_message="Remove stale overwritten shards before history squash",
                )
            api.super_squash_history(repo_id=repo_id, repo_type="model", commit_message="Squash history for clean release")

        # 3. Upload changed/missing weight files in resumable batches.
        for i in range(0, len(pending), batch_size):
            chunk = pending[i : i + batch_size]
            batches += 1
            api.upload_folder(
                folder_path=str(release_dir),
                repo_id=repo_id,
                repo_type="model",
                allow_patterns=chunk,
                commit_message=f"Upload weights batch {batches} ({chunk[0]}..{chunk[-1]})",
            )

    # 4. Verify 100% remote LFS SHA-256 parity, final repo visibility, and Hub-parsed card_data.
    remote_after, remote_paths_after = _remote_repo_state(api, repo_id)
    mismatches = [rel for rel, h in local_shas.items() if remote_after.get(rel) != h]
    if mismatches:
        raise RuntimeError(f"Post-upload SHA-256 mismatch on {len(mismatches)} file(s): {mismatches[:5]}")
    leftover = [rel for rel in stale_removed + stale_indexes if rel in remote_paths_after]
    if leftover:
        raise RuntimeError(f"Obsolete remote file(s) still present after delete: {leftover[:5]}")
    info_after = api.repo_info(repo_id=repo_id, repo_type="model")
    if bool(info_after.private) is not bool(private):
        raise RuntimeError(f"Visibility changed unexpectedly: {repo_id} private={info_after.private}")
    _verify_hub_card_data(info_after, release_dir)

    st_count = sum(1 for rel in local_shas if rel.endswith(".safetensors"))
    st_uploaded = sum(1 for rel in pending if rel.endswith(".safetensors"))
    return {
        "repo_id": repo_id,
        "private": bool(info_after.private),
        "total_safetensors": st_count,
        "uploaded_safetensors": st_uploaded,
        "total_weight_files": len(local_shas),
        "uploaded_weight_files": len(pending),
        "deleted_safetensors": len(stale_removed),
        "batches": batches,
        "elapsed_s": round(time.time() - t0, 1),
    }


def _is_hub_verify_asset(rel_path: str) -> bool:
    if "/" in rel_path:
        return False
    if rel_path in _HUB_VERIFY_EXACT_FILES:
        return True
    return rel_path.endswith((".py", ".tiktoken", ".model"))


def verify_hub_repo(
    repo_id: str,
    *,
    expect_peft: bool = False,
    token: str | None = None,
    api=None,
) -> dict[str, Any]:
    """Post-upload smoke test pulling metadata, config, tokenizer, and optional PEFT adapter
    config directly from the live Hugging Face repo into a clean temporary directory."""
    api = _resolve_hf_api(api=api, token=token)
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    card_data = getattr(info, "card_data", None)
    card_dict = card_data.to_dict() if hasattr(card_data, "to_dict") else (dict(card_data) if isinstance(card_data, dict) else {})
    _, remote_paths = _remote_repo_state(api, repo_id)

    missing_meta = [
        k for k in ("base_model", "base_model_relation", "license", "pipeline_tag", "library_name", "language")
        if not card_dict.get(k)
    ]
    if missing_meta:
        raise RuntimeError(f"Hub repo {repo_id} card_data missing metadata field(s): {missing_meta}")

    checked_files: list[str] = []
    with tempfile.TemporaryDirectory(prefix="spellbreaker-hub-verify-") as tmp:
        tmp_dir = Path(tmp)
        to_fetch = sorted(p for p in remote_paths if _is_hub_verify_asset(p))
        if expect_peft:
            if "lora/adapter_config.json" not in remote_paths:
                raise RuntimeError(f"Hub repo {repo_id} missing expected lora/adapter_config.json")
            if "lora/adapter_model.safetensors" not in remote_paths:
                raise RuntimeError(f"Hub repo {repo_id} missing expected lora/adapter_model.safetensors")
            to_fetch.append("lora/adapter_config.json")

        for rel in to_fetch:
            api.hf_hub_download(
                repo_id=repo_id,
                filename=rel,
                repo_type="model",
                local_dir=str(tmp_dir),
            )
            checked_files.append(rel)

        for jf in ("config.json", "params.json", "generation_config.json"):
            jp = tmp_dir / jf
            if jp.is_file():
                obj = json.loads(jp.read_text(encoding="utf-8"))
                if not isinstance(obj, dict):
                    raise RuntimeError(f"Remote {jf} must be a JSON object")
        if (tmp_dir / "lora" / "adapter_config.json").is_file():
            lcfg = json.loads((tmp_dir / "lora" / "adapter_config.json").read_text(encoding="utf-8"))
            if not isinstance(lcfg, dict):
                raise RuntimeError("Remote lora/adapter_config.json must be a JSON object")
            bm = lcfg.get("base_model_name_or_path")
            if isinstance(bm, str) and not _is_hub_repo_id(bm):
                raise RuntimeError(f"Remote lora/adapter_config.json has invalid base_model_name_or_path={bm!r}")
        if any((tmp_dir / f).is_file() for f in _TOKENIZER_SENTINELS):
            from ..evals import generate

            generate.load_tokenizer(str(tmp_dir))

    return {
        "repo_id": repo_id,
        "private": bool(info.private),
        "card_data": {k: card_dict.get(k) for k in ("base_model", "base_model_relation", "license", "pipeline_tag", "library_name", "language")},
        "checked_files": checked_files,
    }


def add_to_collection(
    repo_id: str,
    collection: str,
    *,
    description: str | None = None,
    namespace: str | None = None,
    private: bool = False,
    token: str | None = None,
    api=None,
) -> dict[str, Any]:
    """Add `repo_id` to an existing HF Collection slug or create/reuse one by title.

    Enforces Hugging Face's 150-character limit on collection descriptions before calling the API.
    """
    if description is not None and len(description) > 150:
        raise ValueError(f"HF collection description must be <= 150 chars (got {len(description)})")
    api = _resolve_hf_api(api=api, token=token)
    ns = namespace or (repo_id.split("/", 1)[0] if "/" in repo_id else None)

    if _COLLECTION_SLUG_RE.match(collection.strip()):
        slug = collection.strip()
    else:
        col = api.create_collection(
            title=collection,
            namespace=ns,
            description=description,
            private=private,
            exists_ok=True,
        )
        slug = col.slug
    api.add_collection_item(
        collection_slug=slug,
        item_id=repo_id,
        item_type="model",
        exists_ok=True,
    )
    return {"collection_slug": slug, "item_id": repo_id}


def mark_superseded_model(
    old_repo_id: str,
    new_repo_id: str,
    *,
    token: str | None = None,
    api=None,
) -> dict[str, Any]:
    """Set `new_version: <new_repo_id>` in `old_repo_id`'s `README.md` frontmatter so HF displays
    an update banner linking visitors to the newer release."""
    if not _is_hub_repo_id(old_repo_id) or not _is_hub_repo_id(new_repo_id):
        raise ValueError(f"Both old_repo_id ({old_repo_id!r}) and new_repo_id ({new_repo_id!r}) must be Hub repo ids")
    if old_repo_id.strip() == new_repo_id.strip():
        raise ValueError(f"old_repo_id and new_repo_id must differ (both {old_repo_id!r})")
    api = _resolve_hf_api(api=api, token=token)
    with tempfile.TemporaryDirectory(prefix="spellbreaker-supersede-") as tmp:
        local_readme = Path(
            api.hf_hub_download(
                repo_id=old_repo_id,
                filename="README.md",
                repo_type="model",
                local_dir=tmp,
            )
        )
        raw = local_readme.read_text(encoding="utf-8")
    fm, body = parse_readme_frontmatter(raw)
    fm_new = dict(fm or {})
    if fm_new.get("new_version") == new_repo_id:
        return {"old_repo_id": old_repo_id, "new_version": new_repo_id, "updated": False}
    fm_new["new_version"] = new_repo_id
    fm_yaml = yaml.safe_dump(fm_new, sort_keys=False, allow_unicode=True).rstrip("\n")
    updated = f"---\n{fm_yaml}\n---\n{body}"
    api.upload_file(
        path_or_fileobj=updated.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=old_repo_id,
        repo_type="model",
        commit_message=f"Link new version {new_repo_id}",
    )
    return {"old_repo_id": old_repo_id, "new_version": new_repo_id, "updated": True}
