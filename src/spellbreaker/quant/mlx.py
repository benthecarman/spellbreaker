# SPDX-License-Identifier: MIT
"""MLX exports with `mlx-vlm`: convert, repair post-conversion metadata/tokenizer
assets, and validate before publishing.

`mlx_vlm.convert` has two sharp edges on checkpoints with custom native tokenizers
and processors (such as Qwen4):

  1. It only copies `*.py`, `*.json`, and subdirectories from the source model,
     then calls `processor.save_pretrained(mlx_path)`. With `trust_remote_code=False`
     (the default), `save_pretrained()` writes `tokenizer.json` without copying
     custom vocabulary files declared in `VOCAB_FILES_NAMES` (e.g. `tiktoken.model`),
     even though `tokenizer_config.json` still points `auto_map.AutoTokenizer` at
     the custom tokenizer class.
  2. `mlx_vlm` monkey-patches `transformers.AutoProcessor.from_pretrained` with its
     own internal processor classes (e.g. `Qwen4Processor` using internal
     `Qwen3VLImageProcessor`). Calling `processor.save_pretrained()` overwrites
     `processor_config.json`, dropping `auto_map` and replacing `processor_class`
     with a class name `transformers` and `oMLX` do not recognize.

`finalize_export()` repairs both automatically after conversion (without touching
weights, `tokenizer.json`, or `chat_template.jinja`) and purges leaked parent
directories (`evals/`, `lora/`, `MANIFEST.json`, etc.), and `validate_export()`
enforces pre-publish checks so broken MLX repos cannot be published.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from ..checkpoint_hygiene import (
    LEAKED_EXPORT_PATHS,
    NATIVE_TOKENIZER_PATTERNS,
    discover_auto_map_modules,
    discover_required_vocab_files,
    validate_checkpoint_assets,
)

# Extra non-weight metadata files from the source checkpoint worth preserving in MLX exports.
EXTRA_NATIVE_PATTERNS = (
    *NATIVE_TOKENIZER_PATTERNS,
    "*.vocab",
    "*.bpe",
    "LICENSE*",
    "README-tokenizer.md",
)

# Files owned by the MLX conversion that `finalize_export()` must never overwrite.
PROTECTED_MLX_FILES = frozenset({
    "config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "chat_template.jinja",
})


def _mlx_python_cmd(mlx_vlm_spec: str = "mlx-vlm") -> list[str]:
    """Return a Python command prefix that has `mlx` and `mlx_vlm` importable."""
    if importlib.util.find_spec("mlx_vlm") is not None and importlib.util.find_spec("mlx") is not None:
        return [sys.executable]
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("MLX conversion requires `mlx` + `mlx-vlm` installed or `uv` on PATH")
    mlx_pkg = "mlx" if sys.platform == "darwin" else "mlx[cpu]"
    return [uv, "run", "--no-project", "--with", mlx_pkg, "--with", mlx_vlm_spec, "python"]


def _read_json_if_exists(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _needs_processor_config_restore(src: Path, out: Path) -> bool:
    """Return True when `mlx_vlm.convert` dropped `auto_map`, changed `processor_class`,
    or injected a conflicting `image_processor_type` in `processor_config.json`."""
    src_proc = _read_json_if_exists(src / "processor_config.json")
    if src_proc is None:
        return False
    dst_proc = _read_json_if_exists(out / "processor_config.json")
    if dst_proc is None:
        return True

    src_auto = src_proc.get("auto_map")
    if isinstance(src_auto, dict) and src_auto:
        dst_auto = dst_proc.get("auto_map")
        if not isinstance(dst_auto, dict) or any(dst_auto.get(k) != v for k, v in src_auto.items()):
            return True

    src_cls = src_proc.get("processor_class")
    if isinstance(src_cls, str) and dst_proc.get("processor_class") != src_cls:
        return True

    nested_img = dst_proc.get("image_processor")
    preproc = _read_json_if_exists(out / "preprocessor_config.json") or _read_json_if_exists(
        src / "preprocessor_config.json"
    )
    if isinstance(nested_img, dict) and isinstance(preproc, dict):
        nested_type = nested_img.get("image_processor_type")
        preproc_type = preproc.get("image_processor_type")
        if isinstance(nested_type, str) and isinstance(preproc_type, str) and nested_type != preproc_type:
            return True

    return False


def _copy_independent(src_file: Path, dst_file: Path) -> None:
    """Copy `src_file` to `dst_file` as a standalone writable file (never a hardlink)."""
    if dst_file.exists() or dst_file.is_symlink():
        dst_file.unlink()
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_file, dst_file)


def finalize_export(src: Path, out: Path) -> dict[str, list[str]]:
    """Repair and sanitize an MLX export directory after `mlx_vlm.convert`.

    1. Purges leaked parent-release artifacts (`evals/`, `eval_cards/`, `lora/`,
       `MANIFEST.json`, `verify.json`, `trial.json`, `download.log`, `*.partial`).
    2. Copies missing native tokenizer/vocab/auto_map/license files from `src`
       (e.g. `tiktoken.model`, `*.model`, `*.tiktoken`, `tekken.json`) without
       touching weights, `tokenizer.json`, or `chat_template.jinja`.
    3. Restores upstream `processor_config.json` when `mlx_vlm.convert`'s
       `processor.save_pretrained()` dropped `auto_map`, changed `processor_class`,
       or embedded a conflicting `image_processor_type`.
    4. Ensures `preprocessor_config.json` and `video_preprocessor_config.json` are
       present if `src` ships them, and breaks any `README.md` hardlink to `src`.
    """
    src, out = Path(src), Path(out)
    purged: list[str] = []
    copied_assets: list[str] = []
    restored_configs: list[str] = []

    # 1. Purge leaked parent-release / scratch artifacts
    for name in LEAKED_EXPORT_PATHS:
        target = out / name
        if target.is_symlink() or target.is_file():
            target.unlink()
            purged.append(name)
        elif target.is_dir():
            shutil.rmtree(target)
            purged.append(name + "/")
    for partial in sorted(out.glob("*.partial")):
        partial.unlink()
        purged.append(partial.name)

    # 2. Copy missing native tokenizer/vocab/license files and auto_map modules from src
    candidates: list[Path] = []
    seen_rel: set[str] = set()

    def _add_candidate(p: Path) -> None:
        if not p.is_file():
            return
        rel = p.relative_to(src).as_posix()
        if rel in PROTECTED_MLX_FILES or rel in seen_rel:
            return
        seen_rel.add(rel)
        candidates.append(p)

    for vf in discover_required_vocab_files(src):
        _add_candidate(src / vf)
    for mod_path in discover_auto_map_modules(src):
        _add_candidate(mod_path)
    for pattern in EXTRA_NATIVE_PATTERNS:
        for p in sorted(src.glob(pattern)):
            _add_candidate(p)

    for src_file in candidates:
        rel = src_file.relative_to(src)
        dst_file = out / rel
        if not dst_file.is_file():
            _copy_independent(src_file, dst_file)
            copied_assets.append(rel.as_posix())

    # 3. Restore upstream processor_config.json if mlx_vlm.convert clobbered it
    if _needs_processor_config_restore(src, out):
        _copy_independent(src / "processor_config.json", out / "processor_config.json")
        restored_configs.append("processor_config.json")

    for aux in ("preprocessor_config.json", "video_preprocessor_config.json"):
        src_aux = src / aux
        dst_aux = out / aux
        if src_aux.is_file() and not dst_aux.is_file():
            _copy_independent(src_aux, dst_aux)
            restored_configs.append(aux)

    # 4. Never leave README.md hardlinked to source checkpoint
    src_readme = src / "README.md"
    dst_readme = out / "README.md"
    if src_readme.is_file() and dst_readme.is_file() and not dst_readme.is_symlink():
        try:
            if os.path.samefile(src_readme, dst_readme):
                content = dst_readme.read_bytes()
                dst_readme.unlink()
                dst_readme.write_bytes(content)
                restored_configs.append("README.md(unlinked)")
        except OSError:
            pass

    return {
        "purged": purged,
        "copied_assets": copied_assets,
        "restored_configs": restored_configs,
    }


def validate_export(out: Path, src: Path | None = None, *, strict: bool = True) -> list[str]:
    """Pre-publish validation gate for an MLX export directory.

    Verifies weights, `auto_map` modules/classes, `VOCAB_FILES_NAMES` assets
    (such as `tiktoken.model`), `processor_config.json` (`processor_class`,
    `auto_map`, and `image_processor_type`), source asset SHA-256 parity (when
    `src` is given), and absence of leaked parent artifacts.
    """
    return validate_checkpoint_assets(
        Path(out),
        src_dir=Path(src) if src is not None else None,
        forbid_leaked_artifacts=True,
        require_safetensors=True,
        strict=strict,
    )


def verify_mlx_load(out: Path, *, mlx_vlm_spec: str = "mlx-vlm") -> None:
    """Smoke-test that `mlx_vlm.load(out, lazy=True)` succeeds with both
    `trust_remote_code=False` and `trust_remote_code=True`."""
    code = (
        "import sys, mlx_vlm\n"
        "p = sys.argv[1]\n"
        "for trc in (False, True):\n"
        "    model, proc = mlx_vlm.load(p, lazy=True, trust_remote_code=trc)\n"
        "    assert proc is not None and model is not None\n"
    )
    cmd = [*_mlx_python_cmd(mlx_vlm_spec), "-c", code, str(out)]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"mlx_vlm.load(..., lazy=True) smoke check failed for {out}:\n{res.stderr or res.stdout}"
        )


def parse_spec(spec: str) -> tuple[str, int | None]:
    """Parse an MLX target spec like `'4bit'`, `'6'`, `'8bit'`, or `'bf16'` into `(label, bits)`."""
    raw = str(spec).strip().lower()
    if raw in ("bf16", "fp16", "16bit", "unquantized"):
        return ("bf16" if raw in ("bf16", "unquantized") else raw), None
    m = re.fullmatch(r"(\d+)(?:bit)?", raw)
    if not m:
        raise ValueError(f"unsupported MLX spec {spec!r}; expected e.g. 4bit, 6bit, 8bit, or bf16")
    bits = int(m.group(1))
    if bits not in (2, 3, 4, 5, 6, 8):
        raise ValueError(f"unsupported MLX quantization bits={bits} (expected 2, 3, 4, 5, 6, or 8)")
    return f"{bits}bit", bits


def convert(
    checkpoint: Path,
    out: Path,
    *,
    bits: int | None = 4,
    group_size: int = 64,
    dtype: str = "bfloat16",
    mode: str = "affine",
    trust_remote_code: bool = False,
    extra_args: list[str] | None = None,
    log: Path | None = None,
    mlx_vlm_spec: str = "mlx-vlm",
    verify_load: bool = False,
) -> Path:
    """Convert `checkpoint` to MLX in `out`, run `finalize_export()`, and enforce `validate_export()`."""
    checkpoint, out = Path(checkpoint), Path(out)
    cmd = [
        *_mlx_python_cmd(mlx_vlm_spec),
        "-m",
        "mlx_vlm.convert",
        "--hf-path",
        str(checkpoint),
        "--mlx-path",
        str(out),
        "--dtype",
        dtype,
    ]
    if bits is not None:
        cmd.extend(["-q", "--q-bits", str(bits), "--q-group-size", str(group_size), "--q-mode", mode])
    if trust_remote_code:
        cmd.append("--trust-remote-code")
    if extra_args:
        cmd.extend(extra_args)

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write("$ " + shlex.join(cmd) + "\n")
            f.flush()
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env).returncode
        if rc != 0:
            raise SystemExit(f"mlx_vlm.convert failed; see {log}")
    else:
        subprocess.run(cmd, check=True, env=env)

    finalize_export(checkpoint, out)
    validate_export(out, src=checkpoint, strict=True)
    if verify_load:
        verify_mlx_load(out, mlx_vlm_spec=mlx_vlm_spec)
    return out


def build(
    checkpoint: Path,
    out_dir: Path,
    stem: str,
    specs: list[str],
    *,
    group_size: int = 64,
    dtype: str = "bfloat16",
    mode: str = "affine",
    trust_remote_code: bool = False,
    extra_args: list[str] | None = None,
    verify_load: bool = False,
) -> dict[str, Path]:
    """Build and validate one MLX export per spec (e.g. `['4bit', '6bit', '8bit']`)."""
    checkpoint, out_dir = Path(checkpoint), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    built: dict[str, Path] = {}
    for spec in specs:
        label, bits = parse_spec(spec)
        dst = out_dir / f"{stem}-MLX-{label}"
        log = out_dir / f"{stem}-MLX-{label}.log"
        if dst.is_dir() and any(dst.glob("*.safetensors")):
            finalize_export(checkpoint, dst)
            validate_export(dst, src=checkpoint, strict=True)
        else:
            convert(
                checkpoint,
                dst,
                bits=bits,
                group_size=group_size,
                dtype=dtype,
                mode=mode,
                trust_remote_code=trust_remote_code,
                extra_args=extra_args,
                log=log,
                verify_load=verify_load,
            )
        built[f"MLX-{label}"] = dst
    return built


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m spellbreaker.quant.mlx")
    sub = parser.add_subparsers(dest="action", required=True)

    p_conv = sub.add_parser("convert", help="Convert checkpoint to MLX, finalize assets, and validate")
    p_conv.add_argument("checkpoint", type=Path)
    p_conv.add_argument("out", type=Path)
    p_conv.add_argument("--spec", default="4bit", help="4bit, 6bit, 8bit, or bf16 (default: 4bit)")
    p_conv.add_argument("--group-size", type=int, default=64)
    p_conv.add_argument("--dtype", default="bfloat16")
    p_conv.add_argument("--mode", default="affine")
    p_conv.add_argument("--trust-remote-code", action="store_true")
    p_conv.add_argument("--verify-load", action="store_true")

    p_fin = sub.add_parser("finalize", help="Repair an existing MLX export directory from its source checkpoint")
    p_fin.add_argument("src", type=Path)
    p_fin.add_argument("out", type=Path)

    p_val = sub.add_parser("validate", help="Run pre-publish validation checks on an MLX export directory")
    p_val.add_argument("out", type=Path)
    p_val.add_argument("--src", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.action == "convert":
        _, bits = parse_spec(args.spec)
        convert(
            args.checkpoint,
            args.out,
            bits=bits,
            group_size=args.group_size,
            dtype=args.dtype,
            mode=args.mode,
            trust_remote_code=args.trust_remote_code,
            verify_load=args.verify_load,
        )
        print(f"OK: converted, finalized, and validated {args.out}")
        return 0
    if args.action == "finalize":
        summary = finalize_export(args.src, args.out)
        validate_export(args.out, src=args.src, strict=True)
        print(f"OK: finalized and validated {args.out}: {json.dumps(summary)}")
        return 0
    if args.action == "validate":
        validate_export(args.out, src=args.src, strict=True)
        print(f"OK: {args.out} passed MLX pre-publish validation")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_main())
