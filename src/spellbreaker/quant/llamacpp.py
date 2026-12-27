# SPDX-License-Identifier: MIT
"""GGUF quants with llama.cpp: convert a checkpoint, calibrate an importance matrix,
quantize, verify, and serve a GGUF so evals can qualify it.

llama.cpp is pinned to one release tag and built on first use (CUDA when nvcc is
there), in SPELLBREAKER_LLAMA_CPP or ~/.cache/spellbreaker. Its converter runs in
this Python environment, from the same checkout.
"""

import contextlib
import hashlib
import json
import math
import os
import random
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

TAG = "b12994"  # has Qwen4 (`qwen4exp`, `-lzm auto`), DeepSeek-V4, and GLM-5.3-Flash support
REPO = "https://github.com/ggml-org/llama.cpp"
TOOLS = ("llama-quantize", "llama-imatrix", "llama-server")

# The importance matrix's calibration text: eaddario/imatrix-calibration's mixed set
# (many languages, code, math and tool calls; MIT), at a pinned revision.
CALIBRATION = ("eaddario/imatrix-calibration", "combined_all_small.parquet", "e87ed55dcb")
CALIBRATION_FORMAT_VERSION = 3  # bump whenever chat-framing logic changes
DEFAULT_IMATRIX_CHUNKS = 320
DEFAULT_MAX_CHAT_IMATRIX_PPL = 150.0

# Types at 8 bits or more are left to llama.cpp's own choices.
HIGH_PRECISION = {"Q8_0", "BF16", "F16", "F32"}

_ROUTED_EXPERT_RE = re.compile(r"_(?:ch)?exps\.")
DEFAULT_MOE_TENSOR_TYPE = r"^(?!.*_(?:ch)?exps\.)=q8_0"

# Matches llama-quant.cpp:492-507's exact tensor-shape fallback warning (never llama-mmap I/O fallback).
_FALLBACK_RE = re.compile(
    r"warning:\s+(\S+)\s+-\s+ncols\s+\d+\s+not divisible by\s+\d+\s+\(required for type\s+(\S+)\)"
    r"([^\n]*?)->\s*falling back to\s+(\S+)",
    re.IGNORECASE,
)
# Standard block-size-256 -> block-size-32 upward precision substitutions in llama-quant.cpp:462-484.
_SAFE_UPWARD_FALLBACKS = {
    ("iq1_s", "iq4_nl"), ("iq1_m", "iq4_nl"), ("iq2_xxs", "iq4_nl"), ("iq2_xs", "iq4_nl"),
    ("iq2_s", "iq4_nl"), ("iq3_xxs", "iq4_nl"), ("iq3_s", "iq4_nl"), ("iq4_xs", "iq4_nl"),
    ("q2_0", "q4_0"), ("q2_k", "q4_0"), ("q3_k", "q4_0"), ("tq1_0", "q4_0"), ("tq2_0", "q4_0"),
    ("q4_k", "q5_0"), ("q5_k", "q5_1"), ("q6_k", "q8_0"),
}
_FLOAT_TOKEN = r"([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|nan|inf|-inf)"
_PPL_RE = re.compile(rf"Final estimate:\s+PPL\s*=\s*{_FLOAT_TOKEN}", re.IGNORECASE)
_CODE_SPAN_RE = re.compile(r"```.*?```|`[^`\n]+`", re.DOTALL)
# High-precision word-join anomaly detector: 5+ lowercase words glued by underscores outside code,
# or 3+ consecutive common function-word hyphen chains (never matches normal compounds like
# "end-to-end", "state-of-the-art", "man-in-the-middle", or "as-is").
_ANOMALOUS_JOIN_RE = re.compile(
    r"\b[a-z]+(?:_[a-z]+){4,}\b"
    r"|\b(?:the|of|to|in|and|is|for|with|that|this|from|into)(?:-(?:the|of|to|in|and|is|for|with|that|this|from|into|a|an)){2,}-[a-z]{2,}\b",
    re.IGNORECASE,
)


def root() -> Path:
    from .. import config as _config

    return (
        _config.path_setting("llama_cpp_dir", env_var="SPELLBREAKER_LLAMA_CPP")
        or Path.home() / ".cache" / "spellbreaker" / f"llama.cpp-{TAG}"
    )


def ensure(extra_tools: tuple[str, ...] = ()) -> Path:
    """The llama.cpp checkout, cloned and built if any requested tools are missing."""
    path = root()
    targets = tuple(dict.fromkeys((*TOOLS, *extra_tools)))
    if all((path / "build" / "bin" / tool).exists() for tool in targets):
        return path
    if not path.exists():
        print(f"cloning llama.cpp {TAG} into {path}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", TAG, REPO, str(path)], check=True)
    cuda: list[str] = []
    if shutil.which("nvcc"):
        cuda.append("-DGGML_CUDA=ON")
        cuda_arch = os.environ.get("SPELLBREAKER_CUDA_ARCH", "").strip()
        if cuda_arch:
            cuda.append(f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}")
        elif shutil.which("nvidia-smi") and subprocess.run(
            ["nvidia-smi", "-L"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        ).returncode == 0:
            cuda.append("-DCMAKE_CUDA_ARCHITECTURES=native")
    has_cache = (path / "build" / "CMakeCache.txt").exists()
    gen = ["-G", "Ninja"] if (shutil.which("ninja") and not has_cache) else []
    if has_cache:
        print(f"building llama.cpp targets {targets} (reusing existing build/CMakeCache.txt)", flush=True)
    else:
        print(f"building llama.cpp ({'CUDA' if cuda else 'CPU'})", flush=True)
    log = path / "build.log"
    with open(log, "w") as f:
        commands = []
        if not has_cache:
            commands.append(
                ["cmake", "-B", "build", *gen, *cuda, "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF",
                 "-DLLAMA_BUILD_EXAMPLES=OFF"]
            )
        commands.append(["cmake", "--build", "build", "-j", str(os.cpu_count() or 8), "--target", *targets])
        for command in commands:
            if subprocess.run(command, cwd=path, stdout=f, stderr=subprocess.STDOUT).returncode != 0:
                raise SystemExit(f"building llama.cpp failed; see {log}")
    return path


def _tool(name: str) -> str:
    extra = () if name in TOOLS else (name,)
    return str((ensure(extra_tools=extra) / "build" / "bin" / name).resolve())


def _run(command: list[str], log: Path, **kwargs) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write("$ " + shlex.join(command) + "\n")
        f.flush()
        if subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                          **kwargs).returncode != 0:
            raise SystemExit(f"{Path(command[0]).name} failed; see {log}")


def _read_log_since(log: Path, offset: int) -> str:
    if not log.exists():
        return ""
    with open(log, "rb") as f:
        end = f.seek(0, os.SEEK_END)
        f.seek(min(offset, end))
        return f.read().decode("utf-8", errors="replace")


def _partial_gguf(out: Path) -> Path:
    """Sibling `.partial.gguf` path that retains `.gguf` so llama.cpp tools infer GGUF format."""
    return out.with_name(f"{out.stem}.partial{out.suffix}")


def convert(checkpoint: Path, out: Path, log: Path, *, overwrite: bool = False) -> Path:
    """A full-precision GGUF of a Hugging Face checkpoint. Weights the release stores
    quantized keep that precision where llama.cpp has the format (DeepSeek-V4's FP4
    experts become MXFP4); the rest is BF16."""
    if overwrite or not out.exists():
        partial = _partial_gguf(out)
        partial.unlink(missing_ok=True)
        _run([sys.executable, str((ensure() / "convert_hf_to_gguf.py").resolve()), str(checkpoint),
              "--outfile", str(partial), "--outtype", "bf16"], log)
        partial.replace(out)
    return out


def calibration_text(out: Path) -> Path:
    """Raw multilingual/code/math calibration text from the pinned eaddario corpus."""
    if not out.exists():
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        repo, filename, revision = CALIBRATION
        table = pq.read_table(hf_hub_download(repo, filename, repo_type="dataset", revision=revision))
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = out.with_suffix(".partial")
        partial.write_text("\n".join(table.column(0).to_pylist()))
        partial.replace(out)
    return out


def _special_tokens_of(tokenizer) -> set[str]:
    """Collect special/control tokens across both transformers v4 and v5 TokenizersBackend."""
    tokens = {t for t in getattr(tokenizer, "all_special_tokens", ()) if t}
    decoder = getattr(tokenizer, "added_tokens_decoder", None) or {}
    for added in decoder.values():
        if getattr(added, "special", False) and getattr(added, "content", None):
            tokens.add(added.content)
    return tokens


def _fold_system_into_user(messages: list[dict]) -> list[dict]:
    """Fold a leading system message into the first user turn for templates without system role."""
    if not messages or messages[0].get("role") != "system":
        return messages
    sys_text = messages[0].get("content", "")
    rest = [dict(m) for m in messages[1:]]
    if rest and rest[0].get("role") == "user":
        rest[0]["content"] = f"{sys_text}\n\n{rest[0]['content']}" if sys_text else rest[0]["content"]
    return rest


def _reasoning_key_for_template(template) -> str:
    """Pick the single reasoning field a chat template inspects so no template emits two blocks."""
    from .. import models as _models

    text = _models.template_text(template) if not isinstance(template, str) else template
    has_rc = "reasoning_content" in text
    has_th = re.search(r"""['"]thinking['"]|\.thinking\b""", text) is not None
    if has_th and not has_rc:
        return "thinking"
    return "reasoning_content"


def chat_calibration_text(
    checkpoint: Path,
    out: Path,
    raw_path: Path | None = None,
    *,
    chat_fraction: float = 0.75,
    max_chars: int = 1_200_000,
    overwrite: bool = False,
) -> tuple[Path, bool]:
    """Interleaved calibration text formatted with `checkpoint`'s own chat template (~75%
    single- and multi-turn chats spanning thinking on/off + ~25% raw multilingual/code).

    Interleaves chat and raw blocks continuously by character budget so even truncated
    `--chunks` runs (e.g. 320 chunks = 163k tokens) see both distributions. Falls back
    cleanly to raw `calibration_text` when `checkpoint` has no chat template.
    """
    if out.exists() and not overwrite:
        return out, True

    from ..evals import generate, thinking

    if not checkpoint.exists():
        return calibration_text(raw_path or out.parent / "calibration.txt"), False
    tokenizer = generate.load_tokenizer(str(checkpoint))
    template = getattr(tokenizer, "chat_template", None)
    if not template:
        return calibration_text(raw_path or out.parent / "calibration.txt"), False

    raw = calibration_text(raw_path or out.parent / "calibration-raw.txt").read_text()
    lines = [ln.strip() for ln in raw.splitlines() if len(ln.strip()) >= 40]
    if len(lines) < 5:
        return calibration_text(raw_path or out.parent / "calibration.txt"), False

    rng = random.Random(0)
    order = list(range(len(lines)))
    rng.shuffle(order)
    reason_key = _reasoning_key_for_template(template)

    def _render(messages: list[dict], mode: str) -> str:
        kw = thinking.template_kwargs(mode, template=template)
        last_err: Exception | None = None
        for attempt_msgs in (messages, _fold_system_into_user(messages)):
            try:
                return tokenizer.apply_chat_template(
                    attempt_msgs, tokenize=False, add_generation_prompt=False, **kw
                )
            except TypeError as exc:
                last_err = exc
                try:
                    return tokenizer.apply_chat_template(
                        attempt_msgs, tokenize=False, add_generation_prompt=False
                    )
                except Exception as exc2:
                    last_err = exc2
                    continue
            except Exception as exc:
                last_err = exc
                continue
        raise SystemExit(
            f"chat_calibration_text: failed to render chat template for {checkpoint}: {last_err}"
        ) from last_err

    chat_budget = int(max_chars * chat_fraction)
    raw_budget = max(0, max_chars - chat_budget)
    parts: list[str] = []
    chat_chars = 0
    raw_chars = 0
    idx = 0
    turn_variant = 0
    bos = getattr(tokenizer, "bos_token", None) or ""

    while (chat_chars < chat_budget or raw_chars < raw_budget) and idx < len(order):
        need_chat = chat_chars < chat_budget and idx + 4 < len(order)
        need_raw = raw_chars < raw_budget
        # Emit raw whenever raw's progress lags chat's progress so the two stay interleaved.
        emit_raw = need_raw and (
            not need_chat or (chat_budget > 0 and (raw_chars / max(raw_budget, 1)) < (chat_chars / chat_budget))
        )
        if emit_raw:
            ln = lines[order[idx]] + "\n"
            parts.append(ln)
            raw_chars += len(ln)
            idx += 1
            continue
        if not need_chat:
            break

        variant = turn_variant % 4
        turn_variant += 1
        if variant == 0:
            a, b = lines[order[idx]], lines[order[idx + 1]]
            msgs = [{"role": "user", "content": a}, {"role": "assistant", "content": b}]
            rendered = _render(msgs, "off")
            idx += 2
        elif variant == 1:
            a, b, c = lines[order[idx]], lines[order[idx + 1]], lines[order[idx + 2]]
            msgs = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": a},
                {"role": "assistant", reason_key: b[:240], "content": c},
            ]
            rendered = _render(msgs, "on")
            idx += 3
        elif variant == 2:
            a, b, c, d, e = (lines[order[idx + k]] for k in range(5))
            msgs = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": a},
                {"role": "assistant", "content": b},
                {"role": "user", "content": c},
                {"role": "assistant", reason_key: d[:180], "content": e},
            ]
            rendered = _render(msgs, "on")
            idx += 5
        else:
            a, b = lines[order[idx]], lines[order[idx + 1]]
            msgs = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": a},
                {"role": "assistant", "content": b},
            ]
            rendered = _render(msgs, "off")
            idx += 2
        # Avoid double BOS at token 0 since llama-imatrix prepends BOS when add_special=true.
        if not parts and bos and rendered.startswith(bos):
            rendered = rendered[len(bos):]
        parts.append(rendered)
        chat_chars += len(rendered)

    text = "".join(parts)
    if chat_chars == 0:
        return calibration_text(raw_path or out.parent / "calibration.txt"), False
    # Guard against a template that silently failed to emit any non-BOS special/control tokens.
    non_bos_specials = _special_tokens_of(tokenizer) - {bos}
    if non_bos_specials and not any(tok in text for tok in non_bos_specials):
        raise SystemExit(
            f"chat_calibration_text: rendered template for {checkpoint} emitted none of the tokenizer's "
            "special tokens; refusing to calibrate with unframed text"
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial")
    partial.write_text(text)
    partial.replace(out)
    return out, True


def parse_imatrix_ppl(log_text: str) -> float | None:
    """Extract the final perplexity estimate logged by llama-imatrix (including NaN/Inf)."""
    matches = _PPL_RE.findall(log_text)
    return float(matches[-1]) if matches else None


def validate_imatrix(
    path: Path,
    *,
    min_expert_count: int = 1,
    allow_zero_experts: bool = False,
) -> dict:
    """Validate an importance matrix GGUF: finite `in_sum2` values and MoE expert coverage."""
    import numpy as np

    reader = _gguf_py().GGUFReader(str(path))
    in_sum2_count = 0
    non_finite: list[str] = []
    expert_tensors = 0
    total_experts = 0
    zero_experts = 0
    low_experts = 0
    all_expert_counts: list[float] = []
    zero_layers: list[str] = []

    for tensor in reader.tensors:
        if tensor.name.endswith(".in_sum2"):
            in_sum2_count += 1
            arr = np.asarray(tensor.data, dtype=np.float32)
            if not np.isfinite(arr).all():
                non_finite.append(tensor.name)
        elif tensor.name.endswith(".counts"):
            base_name = tensor.name[: -len(".counts")]
            if is_routed_expert_tensor(base_name):
                expert_tensors += 1
                counts = np.asarray(tensor.data, dtype=np.float32).reshape(-1)
                total_experts += int(counts.size)
                zeros = int(np.sum(counts <= 0))
                lows = int(np.sum(counts < min_expert_count))
                zero_experts += zeros
                low_experts += lows
                if zeros > 0:
                    zero_layers.append(f"{base_name}({zeros}/{counts.size})")
                all_expert_counts.extend(counts.tolist())

    if in_sum2_count == 0:
        raise SystemExit(f"imatrix validation failed: {path} contains no .in_sum2 tensors")
    if non_finite:
        raise SystemExit(
            f"imatrix validation failed: {len(non_finite)} .in_sum2 tensors have NaN/Inf, e.g. {non_finite[:3]}"
        )
    if zero_experts > 0 and not allow_zero_experts:
        raise SystemExit(
            f"imatrix validation failed: {zero_experts}/{total_experts} routed experts had 0 calibration "
            f"activations across {len(zero_layers)} tensors (e.g. {zero_layers[:4]}); increase "
            "--gguf-imatrix-chunks or pass --allow-zero-experts / allow_zero_experts=True"
        )
    if low_experts > 0:
        print(
            f"imatrix warning: {low_experts}/{total_experts} routed experts had < {min_expert_count} activations",
            flush=True,
        )

    chunk_field = reader.fields.get("imatrix.chunk_count")
    chunk_count = int(chunk_field.contents()) if chunk_field is not None and hasattr(chunk_field, "contents") else None
    return {
        "in_sum2_tensors": in_sum2_count,
        "chunk_count": chunk_count,
        "expert_tensors": expert_tensors,
        "total_experts": total_experts,
        "zero_experts": zero_experts,
        "min_expert_count": float(min(all_expert_counts)) if all_expert_counts else None,
        "median_expert_count": float(np.median(all_expert_counts)) if all_expert_counts else None,
    }


def imatrix(
    gguf: Path,
    out: Path,
    log: Path,
    *,
    checkpoint: Path | None = None,
    chat_calibration: bool = True,
    chunks: int | None = None,
    parse_special: bool | None = None,
    max_ppl: float | None = None,
    min_expert_count: int = 1,
    allow_zero_experts: bool = False,
    overwrite: bool = False,
) -> Path:
    """The importance matrix: which weights matter most, measured on calibration text,
    so a low-bit quant spends its precision where the model uses it.

    Writes atomically through a `.partial.gguf` sibling so an interrupted run can never
    leave a truncated imatrix that a retry silently reuses. Runs with `cwd=text.parent`
    and a basename `-f` so local filesystem paths are not embedded in the GGUF metadata.
    """
    if overwrite or not out.exists():
        if checkpoint is not None and chat_calibration:
            text, is_chat = chat_calibration_text(
                checkpoint, out.parent / f"{out.stem}-calibration.txt", overwrite=True
            )
        else:
            text = calibration_text(out.parent / "calibration.txt")
            is_chat = False
        use_parse_special = is_chat if parse_special is None else bool(parse_special)
        effective_chunks = chunks if chunks is not None else (DEFAULT_IMATRIX_CHUNKS if is_chat else None)
        effective_max_ppl = max_ppl if max_ppl is not None else (DEFAULT_MAX_CHAT_IMATRIX_PPL if is_chat else None)

        partial = _partial_gguf(out)
        partial.unlink(missing_ok=True)
        out.parent.mkdir(parents=True, exist_ok=True)

        # Omit -ngl 999 so `-fit on` can offload all layers that fit on GPU and spill overflow
        # to CPU on large BF16 models (e.g. 50 GB 26B-A4B on a 32 GB GPU) instead of OOMing.
        command = [
            _tool("llama-imatrix"),
            "-m", str(gguf.resolve()),
            "-f", text.name,
            "-o", str(partial.resolve()),
            "-lzm", "auto",
            "-fit", "on",
            "-c", "512",
        ]
        if use_parse_special:
            command.append("--parse-special")
        if effective_chunks is not None:
            command += ["--chunks", str(effective_chunks)]

        offset = log.stat().st_size if log.exists() else 0
        _run(command, log, cwd=text.parent)
        if not partial.exists():
            raise SystemExit(f"llama-imatrix exited cleanly without writing {partial}; see {log}")

        ppl = parse_imatrix_ppl(_read_log_since(log, offset))
        if ppl is not None and not math.isfinite(ppl):
            partial.unlink(missing_ok=True)
            raise SystemExit(f"imatrix calibration PPL is non-finite ({ppl!r}); see {log}")
        if effective_max_ppl is not None:
            if ppl is None:
                partial.unlink(missing_ok=True)
                raise SystemExit(f"imatrix calibration PPL missing from log; see {log}")
            if ppl > effective_max_ppl:
                partial.unlink(missing_ok=True)
                raise SystemExit(
                    f"imatrix calibration PPL too high ({ppl:.2f} > {effective_max_ppl:.2f}); "
                    f"calibration text is out of distribution or special tokens were not parsed; see {log}"
                )

        try:
            validate_imatrix(partial, min_expert_count=min_expert_count, allow_zero_experts=allow_zero_experts)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        partial.replace(out)
    return out


def needs_imatrix(qtype: str) -> bool:
    return qtype.upper() not in HIGH_PRECISION


def _gguf_py():
    if str(ensure() / "gguf-py") not in sys.path:
        sys.path.insert(0, str(ensure() / "gguf-py"))
    import gguf as gguf_py

    return gguf_py


_ACTIVE_READERS = threading.local()


def _gguf_reader(gguf: Path):
    """Return a cached GGUFReader when inside `_reuse_reader()`, else parse `gguf`."""
    cache = getattr(_ACTIVE_READERS, "cache", None)
    key = str(gguf)
    if cache is not None and key in cache:
        return cache[key]
    reader = _gguf_py().GGUFReader(key)
    if cache is not None:
        cache[key] = reader
    return reader


@contextlib.contextmanager
def _reuse_reader():
    """Reuse a single parsed `GGUFReader` per path across helper calls, releasing on exit."""
    owns = getattr(_ACTIVE_READERS, "cache", None) is None
    if owns:
        _ACTIVE_READERS.cache = {}
    try:
        yield
    finally:
        if owns:
            _ACTIVE_READERS.cache = None


def is_routed_expert_tensor(name: str) -> bool:
    """Whether a GGUF tensor name belongs to routed MoE experts (`_exps.` or `_chexps.`)."""
    return _ROUTED_EXPERT_RE.search(name) is not None


def has_routed_experts(gguf: Path) -> bool:
    return any(is_routed_expert_tensor(t.name) for t in _gguf_reader(gguf).tensors)


def _is_gguf_router_type(model_tensor) -> bool:
    """Whether a `gguf.MODEL_TENSOR` enum represents an architecture router (kept F32 by llama.cpp)."""
    name = getattr(model_tensor, "name", "")
    return "GATE_INP" in name or "EXP_PROBS_B" in name or "ROUTER" in name


def gguf_names(gguf: Path, keys: list[str]) -> list[str]:
    """The GGUF tensors `keys` (checkpoint names) became, through the name map llama.cpp's
    converter uses; one per-expert key maps to its layer's merged expert tensor. Uses
    gguf-py's canonical `MODEL_TENSOR` roles to skip architecture routers automatically
    (kept F32 by llama.cpp) regardless of Hugging Face naming, and fails loudly if any
    other edited key cannot be mapped."""
    gguf_py = _gguf_py()
    reader = _gguf_reader(gguf)

    def field(name: str):
        f = reader.fields[name]
        return f.contents() if hasattr(f, "contents") else f.parts[f.data[0]].tolist()[0]

    arch = field("general.architecture")
    arch = arch if isinstance(arch, str) else bytes(arch).decode()
    archs = {v: k for k, v in gguf_py.MODEL_ARCH_NAMES.items()}
    names = gguf_py.get_tensor_name_map(archs[arch], int(field(f"{arch}.block_count")))
    get_type_and_name = getattr(names, "get_type_and_name", None)
    present = {t.name for t in reader.tensors}
    found, unmapped = set(), []
    for key in keys:
        merged = re.sub(r"\.experts\.\d+\.", ".experts.", key)
        matched = False
        for candidate in (merged, merged.replace("model.language_model.", "model.", 1),
                          merged.replace("language_model.model.", "model.", 1)):
            if get_type_and_name is not None:
                res = get_type_and_name(candidate, try_suffixes=(".weight", ".bias"))
                mtype, name = res if res is not None else (None, None)
            else:
                mtype, name = None, names.get_name(candidate, try_suffixes=(".weight", ".bias"))
            if name is None:
                continue
            if _is_gguf_router_type(mtype):
                matched = True
                break
            for resolved in (name, f"{name}.weight"):
                if resolved in present:
                    found.add(resolved)
                    matched = True
                    break
            if matched:
                break
        if not matched:
            unmapped.append(key)
    if unmapped:
        raise SystemExit(
            f"--protect-edited: could not map {len(unmapped)} edited weights to GGUF tensors, "
            f"e.g. {unmapped[:3]}"
        )
    return sorted(found)


def default_recipe(gguf: Path, qtype: str) -> list[str]:
    """Below 8 bits, a MoE keeps everything but its routed experts at Q8_0: attention, shared
    experts, dense layers, embeddings, the output head and MTP run for every token, so they
    cost little and matter most. Routed experts take the requested type with llama.cpp's usual
    mixture. A model without routed experts gets llama.cpp's mixture for the type throughout."""
    if not needs_imatrix(qtype) or not has_routed_experts(gguf):
        return []
    return ["--tensor-type", DEFAULT_MOE_TENSOR_TYPE, "--token-embedding-type", "q8_0", "--output-tensor-type", "q8_0"]


def _quantize_options(
    gguf: Path,
    qtype: str,
    recipe: list[str] | None,
    protect: list[str] | None,
    *,
    allow_protect_experts: bool = False,
    quiet: bool = False,
) -> tuple[list[str], list[str]]:
    """Build `llama-quantize` tensor-type options and return `(options, all_protected_names)`.

    Deduplicates CLI `--tensor-type` flags when MoE `default_recipe()` already covers edited
    non-expert tensors, while still returning every mapped tensor in `all_protected_names` so
    post-quant GGUF verification audits all of them.
    """
    using_moe_default = False
    if recipe is None:
        options = default_recipe(gguf, qtype)
        using_moe_default = DEFAULT_MOE_TENSOR_TYPE in options
    else:
        options = list(recipe)
        if not quiet and needs_imatrix(qtype) and gguf.exists() and has_routed_experts(gguf):
            if DEFAULT_MOE_TENSOR_TYPE not in options:
                print(
                    "quantize warning: custom --gguf-recipe replaces the MoE default_recipe Q8_0 non-expert floor",
                    flush=True,
                )

    all_protected: list[str] = []
    if protect and needs_imatrix(qtype):
        mapped = gguf_names(gguf, protect)
        expert_hits = [n for n in mapped if is_routed_expert_tensor(n)]
        if expert_hits and not allow_protect_experts:
            raise SystemExit(
                f"--protect-edited matched {len(expert_hits)} merged MoE routed-expert tensors "
                f"(e.g. {expert_hits[:3]}), which would promote entire expert layers to Q8_0 and "
                "defeat sub-8-bit MoE quantization; pass --allow-protect-experts (or "
                "allow_protect_experts=True) to opt in"
            )
        all_protected = mapped
        if using_moe_default:
            covered = [n for n in mapped if not is_routed_expert_tensor(n)]
            if covered and not quiet:
                print(
                    f"--protect-edited: {len(covered)} edited non-expert tensors already covered at Q8_0 "
                    "by MoE default_recipe",
                    flush=True,
                )
            to_prepend = [n for n in mapped if is_routed_expert_tensor(n)]
        else:
            to_prepend = mapped
        if to_prepend:
            options = [
                a for name in to_prepend for a in ("--tensor-type", f"^{re.escape(name)}$=q8_0")
            ] + options
    return options, all_protected


def verify_quantize_log(log_text: str, *, allow_fallback: bool = False) -> dict:
    """Audit `llama-quantize` log output for tensor-shape fallbacks.

    Standard block-size-256 -> block-size-32 upward precision fallbacks (e.g. Gemma-4 26B-A4B
    `moe_intermediate_size=704`: `q4_K -> q5_0`, `q6_K -> q8_0`) are logged and allowed by
    default. Unusual-shape `F16` (`ncols % 32 != 0`) or unexpected fallbacks fail unless
    `allow_fallback=True`.
    """
    upward: list[str] = []
    unexpected: list[str] = []
    for name, src, middle, dst in _FALLBACK_RE.findall(log_text):
        entry = f"{name}({src}->{dst})"
        if "unusual shape" in middle.lower() or (src.lower(), dst.lower()) not in _SAFE_UPWARD_FALLBACKS:
            unexpected.append(entry)
        else:
            upward.append(entry)
    if upward:
        print(
            f"llama-quantize: {len(upward)} tensors used upward block-32 fallback (e.g. {upward[:3]})",
            flush=True,
        )
    if unexpected and not allow_fallback:
        raise SystemExit(
            f"llama-quantize hit {len(unexpected)} unexpected tensor fallbacks (e.g. {unexpected[:3]}); "
            "add explicit --tensor-type rules or pass --allow-gguf-fallback / allow_fallback=True"
        )
    return {"upward_fallbacks": upward, "unexpected_fallbacks": unexpected}


def dry_run(
    gguf: Path,
    qtype: str,
    log: Path,
    matrix: Path | None = None,
    recipe: list[str] | None = None,
    protect: list[str] | None = None,
    *,
    allow_protect_experts: bool = False,
    allow_fallback: bool = False,
) -> dict:
    """Preview `llama-quantize --dry-run` tensor assignments and fail early on unexpected fallbacks."""
    with _reuse_reader():
        options, _ = _quantize_options(
            gguf, qtype, recipe, protect, allow_protect_experts=allow_protect_experts, quiet=True
        )
    command = [_tool("llama-quantize"), "--allow-requantize", "--dry-run", *options]
    if matrix is not None:
        command += ["--imatrix", str(matrix)]
    command += [str(gguf), qtype.upper()]
    offset = log.stat().st_size if log.exists() else 0
    _run(command, log)
    return verify_quantize_log(_read_log_since(log, offset), allow_fallback=allow_fallback)


def quantize(
    gguf: Path,
    out: Path,
    qtype: str,
    log: Path,
    matrix: Path | None = None,
    recipe: list[str] | None = None,
    protect: list[str] | None = None,
    *,
    allow_protect_experts: bool = False,
    allow_fallback: bool = False,
    overwrite: bool = False,
    verify_fn: Callable[[Path, list[str]], None] | None = None,
) -> Path:
    """`recipe` replaces the default per-tensor choices with llama-quantize options. Below
    8 bits, the tensors `protect` names (checkpoint keys) are kept at Q8_0, ahead of any
    recipe (llama-quantize takes the first --tensor-type that matches).

    Writes to a `.partial.gguf` sibling and runs `verify_fn(partial, all_protected)` before
    atomically replacing `out`, so a failed gate never publishes a poisoned GGUF or destroys
    a prior valid file.
    """
    if overwrite or not out.exists():
        partial = _partial_gguf(out)
        partial.unlink(missing_ok=True)
        with _reuse_reader():
            options, all_protected = _quantize_options(
                gguf, qtype, recipe, protect, allow_protect_experts=allow_protect_experts
            )
        # A source with quantized tensors (MXFP4 experts) needs this; from the release's own
        # FP4 values it loses nothing a BF16 copy of them would keep.
        command = [_tool("llama-quantize"), "--allow-requantize", *options]
        if matrix is not None:
            command += ["--imatrix", str(matrix)]
        command += [str(gguf), str(partial), qtype.upper()]
        offset = log.stat().st_size if log.exists() else 0
        _run(command, log)
        try:
            verify_quantize_log(_read_log_since(log, offset), allow_fallback=allow_fallback)
            if verify_fn is not None:
                verify_fn(partial, all_protected)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        partial.replace(out)
    return out


def verify_gguf(
    gguf: Path,
    *,
    ref_gguf: Path | None = None,
    expected_high_precision: list[str] | None = None,
) -> dict:
    """Verify GGUF tensor completeness, finiteness of float tensors, and protected tensor types."""
    import numpy as np

    reader = _gguf_py().GGUFReader(str(gguf))
    if not reader.tensors:
        raise SystemExit(f"GGUF verification failed: {gguf} has 0 tensors")

    by_name = {t.name: t for t in reader.tensors}

    if ref_gguf is not None:
        if not ref_gguf.exists():
            raise SystemExit(f"GGUF verification failed: reference GGUF {ref_gguf} does not exist")
        ref_reader = _gguf_reader(ref_gguf)
        missing_tensors: list[str] = []
        shape_mismatches: list[str] = []
        for rt in ref_reader.tensors:
            qt = by_name.get(rt.name)
            if qt is None:
                missing_tensors.append(rt.name)
            elif tuple(int(x) for x in qt.shape) != tuple(int(x) for x in rt.shape):
                shape_mismatches.append(f"{rt.name}({tuple(qt.shape)}!={tuple(rt.shape)})")
        if missing_tensors or shape_mismatches:
            raise SystemExit(
                f"GGUF verification failed for {gguf.name}: missing={missing_tensors[:3]}, "
                f"shape_mismatches={shape_mismatches[:3]}"
            )

    if expected_high_precision:
        bad_prot: list[str] = []
        for name in expected_high_precision:
            qt = by_name.get(name)
            if qt is None:
                bad_prot.append(f"{name}=missing")
            elif qt.tensor_type.name.upper() not in HIGH_PRECISION:
                bad_prot.append(f"{name}={qt.tensor_type.name}")
        if bad_prot:
            raise SystemExit(
                f"GGUF verification failed: {len(bad_prot)} protected tensors were not kept at "
                f">=Q8_0 in {gguf.name} (e.g. {bad_prot[:3]}); note that llama-quantize demotes "
                "unused shared-KV k/v layers to Q4_0 regardless of --tensor-type"
            )

    bad_float: list[str] = []
    checked_float = 0
    for tensor in reader.tensors:
        tname = tensor.tensor_type.name
        if tname in ("F32", "F16"):
            checked_float += 1
            arr = np.asarray(tensor.data)
            if not np.isfinite(arr).all():
                bad_float.append(f"{tensor.name}({tname})")
        elif tname == "BF16":
            checked_float += 1
            raw = np.asarray(tensor.data).view(np.uint16)
            if bool(((raw & np.uint16(0x7F80)) == np.uint16(0x7F80)).any()):
                bad_float.append(f"{tensor.name}(BF16)")
    if bad_float:
        raise SystemExit(
            f"GGUF verification failed: {len(bad_float)} tensors in {gguf} contain NaN/Inf, e.g. {bad_float[:3]}"
        )
    return {"tensors": len(reader.tensors), "checked_float_tensors": checked_float}


def kld_check(
    ref_gguf: Path,
    quant_gguf: Path,
    text: Path,
    log: Path,
    *,
    chunks: int = 8,
    ctx: int = 512,
    max_mean_kld: float | None = None,
    base_kld: Path | None = None,
) -> dict:
    """Measure KL divergence of `quant_gguf` against `ref_gguf` (BF16 or Q8_0 GGUF) via
    `llama-perplexity --kl-divergence`. Note: `llama-perplexity` does not parse GGUF
    CONTROL tokens, so pass raw prose/code text rather than `<|turn>`-framed chats."""
    perp = _tool("llama-perplexity")
    owns_base = base_kld is None
    kld_file = base_kld if base_kld is not None else quant_gguf.with_suffix(".ref.kld")
    try:
        if not kld_file.exists():
            kld_partial = kld_file.with_suffix(".partial.kld")
            kld_partial.unlink(missing_ok=True)
            _run(
                [perp, "-m", str(ref_gguf), "-f", str(text), "-lzm", "auto", "-fit", "on",
                 "-c", str(ctx), "--chunks", str(chunks), "--kl-divergence-base", str(kld_partial)],
                log,
            )
            if not kld_partial.exists():
                raise SystemExit(f"llama-perplexity did not write {kld_partial}; see {log}")
            kld_partial.replace(kld_file)
        offset = log.stat().st_size if log.exists() else 0
        _run(
            [perp, "-m", str(quant_gguf), "-f", str(text), "-lzm", "auto", "-fit", "on",
             "-c", str(ctx), "--chunks", str(chunks), "--kl-divergence-base", str(kld_file), "--kl-divergence"],
            log,
        )
        slice_txt = _read_log_since(log, offset)
    finally:
        if owns_base:
            kld_file.unlink(missing_ok=True)

    def _grab(pattern: str) -> float | None:
        m = re.findall(pattern, slice_txt, re.IGNORECASE)
        return float(m[-1]) if m else None

    result = {
        "mean_kld": _grab(rf"Mean\s+KLD:\s*{_FLOAT_TOKEN}"),
        "median_kld": _grab(rf"Median\s+KLD:\s*{_FLOAT_TOKEN}"),
        "p95_kld": _grab(rf"95\.0%\s+KLD:\s*{_FLOAT_TOKEN}"),
        "p99_kld": _grab(rf"99\.0%\s+KLD:\s*{_FLOAT_TOKEN}"),
        "max_kld": _grab(rf"Maximum\s+KLD:\s*{_FLOAT_TOKEN}"),
        "same_top1_pct": _grab(rf"Same top p:\s*{_FLOAT_TOKEN}"),
    }
    mean_kld = result["mean_kld"]
    if mean_kld is None or not math.isfinite(mean_kld):
        raise SystemExit(
            f"GGUF KLD check failed for {quant_gguf.name}: mean_kld missing or non-finite ({mean_kld!r}); see {log}"
        )
    if max_mean_kld is not None and mean_kld > max_mean_kld:
        raise SystemExit(
            f"GGUF KLD gate failed for {quant_gguf.name}: mean_kld={mean_kld:.5f} > {max_mean_kld:.5f}"
        )
    return result


def _delim_stutter_pattern(checkpoint: Path | None) -> re.Pattern[str]:
    """Build a delimiter-stutter regex from the checkpoint's thinking spec (fallback Gemma 4)."""
    from .. import models as _models

    spec = _models.thinking_spec_for_path(checkpoint) if checkpoint is not None else None
    parts: list[str] = []
    if spec is not None:
        for open_m in (spec.think_open_markers or ((spec.open_tag,) if spec.open_tag else ())):
            if open_m:
                esc = re.escape(open_m)
                parts.append(rf"{esc}[^<]{{0,20}}{esc}")
        for close_m in (spec.close_tags or ()):
            if close_m:
                esc = re.escape(close_m)
                parts.append(rf"{esc}[^<]{{0,20}}{esc}")
    if not parts:
        return re.compile(r"<\|channel>thought[^<]{0,20}<\|channel>thought|<channel\|>[^<]{0,20}<channel\|>")
    return re.compile("|".join(parts))


def _has_anomalous_joins(text: str) -> bool:
    """Detect egregious prose word-joining anomalies outside code blocks/inline code."""
    stripped = _CODE_SPAN_RE.sub(" ", text)
    return len(_ANOMALOUS_JOIN_RE.findall(stripped)) >= 2


def smoke_check(
    gguf: Path,
    log: Path,
    *,
    checkpoint: Path | None = None,
    prompts: list[str] | None = None,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 64,
) -> dict:
    """Uncapped live generation smoke check against `llama-server` for loops, length
    truncation, delimiter stutter, anomalous word joins, and empty replies."""
    from ..evals import generate, loops, thinking

    test_prompts = prompts or [
        "Explain the difference between symmetric and asymmetric cryptography in three concise paragraphs.",
        "Write a short atmospheric paragraph describing a coastal lighthouse during a storm.",
    ]
    tokenizer = generate.load_tokenizer(str(checkpoint)) if checkpoint is not None and checkpoint.exists() else None
    stutter_re = _delim_stutter_pattern(checkpoint)
    failures: list[str] = []

    with serve(str(gguf), log, parallel=1) as base_url:
        for idx, prompt in enumerate(test_prompts):
            for effort in ("off", "on"):
                body = {
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "seed": idx,
                    "stream": True,
                    **thinking.openai_effort_request_fields(effort, model_path=checkpoint),
                }
                req = urllib.request.Request(
                    f"{base_url}/chat/completions",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                rc_parts: list[str] = []
                ct_parts: list[str] = []
                watch = loops.LoopWatch()
                vocab_map: dict[str, int] = {}
                looped = False
                finish_reason = None
                with urllib.request.urlopen(req, timeout=240) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data: "):
                            continue
                        payload = line[6:]
                        if payload == "[DONE]":
                            break
                        obj = json.loads(payload)
                        choice = obj.get("choices", [{}])[0]
                        delta = choice.get("delta", {})
                        rc = delta.get("reasoning_content") or ""
                        ct = delta.get("content") or ""
                        if rc:
                            rc_parts.append(rc)
                        if ct:
                            ct_parts.append(ct)
                        chunk = rc + ct
                        if chunk:
                            if tokenizer is not None:
                                ids = tokenizer.encode(chunk, add_special_tokens=False)
                            else:
                                ids = [vocab_map.setdefault(w, len(vocab_map) + 1) for w in re.findall(r"\S+|\s+", chunk)]
                            if ids and watch.extend(ids):
                                looped = True
                                break
                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]
                            break
                full = "".join(rc_parts) + "\n" + "".join(ct_parts)
                ct_text = "".join(ct_parts).strip()
                tag = f"prompt{idx}/think={effort}"
                if looped or watch.degenerate:
                    failures.append(f"{tag}: loop")
                if finish_reason == "length":
                    failures.append(f"{tag}: truncated_length")
                if not ct_text:
                    failures.append(f"{tag}: empty_reply")
                if stutter_re.search(full):
                    failures.append(f"{tag}: delimiter_stutter")
                if _has_anomalous_joins(full):
                    failures.append(f"{tag}: anomalous_joins")
    if failures:
        raise SystemExit(f"GGUF smoke check failed for {gguf.name}: {', '.join(failures)}")
    return {"checked": len(test_prompts) * 2, "failures": failures}


def _checkpoint_fingerprint(checkpoint: Path) -> str:
    """Metadata fingerprint of `checkpoint` (path, weights, config, tokenizer) to detect stale caches."""
    h = hashlib.sha256()
    h.update(str(checkpoint.resolve()).encode())
    if checkpoint.exists() and checkpoint.is_dir():
        for name in (
            "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "tokenizer.model", "tiktoken.model", "chat_template.jinja", "special_tokens_map.json",
            "added_tokens.json", "model.safetensors.index.json",
        ):
            p = checkpoint / name
            if p.exists():
                st = p.stat()
                h.update(f"{name}:{st.st_size}:{st.st_mtime_ns}".encode())
        for shard in sorted(checkpoint.glob("*.safetensors")):
            st = shard.stat()
            h.update(f"{shard.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def _manifest_sig(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _write_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    partial.replace(path)


def gguf_name(stem: str, qtype: str) -> str:
    return f"{stem}-{re.sub(r'[^A-Za-z0-9_]', '_', qtype.upper())}.gguf"


def build(
    checkpoint: Path,
    folder: Path,
    stem: str,
    qtypes: list[str],
    recipe: list[str] | None = None,
    keep_full: bool = False,
    protect: list[str] | None = None,
    *,
    chat_calibration: bool = True,
    imatrix_chunks: int | None = None,
    max_ppl: float | None = None,
    allow_zero_experts: bool = False,
    allow_protect_experts: bool = False,
    allow_fallback: bool = False,
    run_dry_run: bool = False,
    verify: bool = True,
    verify_kld: bool = False,
    max_mean_kld: float | None = None,
    verify_smoke: bool = False,
) -> dict[str, Path]:
    """GGUF quants of `checkpoint` in `folder`: {type: file}. Its full-precision GGUF is made
    only while a quant is missing or stale (or a newly requested KLD gate needs it), and removed
    afterwards unless `keep_full`; the importance matrix is kept beside the quants.

    Tracks build inputs and passed gates in `<stem>-manifest.json` with strict signature matching
    so changes to `checkpoint`, `TAG`, calibration framing, `recipe`, `protect`, or requested
    verification gates never silently bypass validation or publish poisoned artifacts.
    """
    files = {t.upper(): folder / gguf_name(stem, t) for t in qtypes}
    manifest_path = folder / f"{stem}-manifest.json"
    manifest: dict = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    ckpt_fp = _checkpoint_fingerprint(checkpoint)

    full_sig = _manifest_sig({"tag": TAG, "checkpoint": ckpt_fp})
    im_sig = _manifest_sig({
        "tag": TAG,
        "checkpoint": ckpt_fp,
        "calibration": list(CALIBRATION),
        "calibration_version": CALIBRATION_FORMAT_VERSION,
        "chat_calibration": chat_calibration,
        "imatrix_chunks": imatrix_chunks,
        "allow_zero_experts": allow_zero_experts,
    })
    im_path = folder / f"{stem}-imatrix.gguf"
    im_stale = (not im_path.exists()) or (manifest.get("imatrix_sig") != im_sig)

    q_sigs: dict[str, str] = {}
    missing: list[str] = []
    cached_needing_gates: list[str] = []
    need_kld_run = False
    for t, f in files.items():
        q_sig = _manifest_sig({
            "tag": TAG,
            "checkpoint": ckpt_fp,
            "qtype": t,
            "recipe": recipe,
            "protect": sorted(protect) if protect else None,
            "allow_protect_experts": allow_protect_experts,
            "allow_fallback": allow_fallback,
            "imatrix_sig": im_sig if needs_imatrix(t) else None,
        })
        q_sigs[t] = q_sig
        cached_sig = manifest.get("quants", {}).get(t)
        if (not f.exists()) or (cached_sig != q_sig):
            missing.append(t)
            continue
        gates = manifest.get("gates", {}).get(t, {})
        prev_kld = manifest.get("kld", {}).get(t, {}).get("mean_kld")
        need_v = verify and not gates.get("verify")
        need_s = verify_smoke and not gates.get("verify_smoke")
        missing_kld = verify_kld and (prev_kld is None or not math.isfinite(prev_kld))
        exceeds_kld = verify_kld and not missing_kld and max_mean_kld is not None and prev_kld > max_mean_kld
        if missing_kld:
            need_kld_run = True
        if need_v or need_s or missing_kld or exceeds_kld:
            cached_needing_gates.append(t)

    full = folder / f"{stem}-full.gguf"
    log = folder / "llama.cpp.log"
    need_full = bool(missing) or need_kld_run
    if need_full or cached_needing_gates:
        full_stale = (not full.exists()) or (manifest.get("full_sig") != full_sig)
        shared_kld = folder / f"{stem}-full.ref.kld" if (verify_kld and (missing or need_kld_run)) else None
        if shared_kld is not None:
            shared_kld.unlink(missing_ok=True)
        raw_cal = calibration_text(folder / "calibration-raw.txt") if (verify_kld and (missing or need_kld_run)) else None
        try:
            if need_full:
                convert(checkpoint, full, log, overwrite=full_stale)
                manifest["full_sig"] = full_sig
                _write_manifest(manifest_path, manifest)

            matrix = None
            if any(map(needs_imatrix, missing)):
                matrix = imatrix(
                    full, im_path, log,
                    checkpoint=checkpoint,
                    chat_calibration=chat_calibration,
                    chunks=imatrix_chunks,
                    max_ppl=max_ppl,
                    allow_zero_experts=allow_zero_experts,
                    overwrite=im_stale,
                )
                manifest["imatrix_sig"] = im_sig
                _write_manifest(manifest_path, manifest)

            with _reuse_reader():
                for t in missing:
                    mat = matrix if needs_imatrix(t) else None
                    if run_dry_run:
                        dry_run(
                            full, t, log, mat, recipe, protect,
                            allow_protect_experts=allow_protect_experts, allow_fallback=allow_fallback,
                        )

                    kld_metrics: dict | None = None

                    def _verify_candidate(candidate: Path, protected_names: list[str]) -> None:
                        nonlocal kld_metrics
                        if verify:
                            verify_gguf(
                                candidate,
                                ref_gguf=full,
                                expected_high_precision=protected_names or None,
                            )
                        if verify_kld and raw_cal is not None:
                            kld_metrics = kld_check(
                                full, candidate, raw_cal, log,
                                max_mean_kld=max_mean_kld, base_kld=shared_kld,
                            )
                        if verify_smoke:
                            smoke_check(candidate, log, checkpoint=checkpoint)

                    quantize(
                        full, files[t], t, log, mat, recipe, protect,
                        allow_protect_experts=allow_protect_experts,
                        allow_fallback=allow_fallback,
                        overwrite=True,
                        verify_fn=_verify_candidate if (verify or verify_kld or verify_smoke) else None,
                    )
                    manifest.setdefault("quants", {})[t] = q_sigs[t]
                    manifest.setdefault("gates", {})[t] = {
                        "verify": bool(verify),
                        "verify_smoke": bool(verify_smoke),
                    }
                    if kld_metrics is not None:
                        manifest.setdefault("kld", {})[t] = kld_metrics
                    else:
                        manifest.get("kld", {}).pop(t, None)
                    _write_manifest(manifest_path, manifest)

                # Run any newly requested gates on already-cached quants without requantizing.
                for t in cached_needing_gates:
                    gates = manifest.setdefault("gates", {}).setdefault(t, {})
                    if verify and not gates.get("verify"):
                        prot_names = (
                            gguf_names(files[t], protect)
                            if protect and needs_imatrix(t)
                            else None
                        )
                        verify_gguf(
                            files[t],
                            ref_gguf=full if need_full else None,
                            expected_high_precision=prot_names,
                        )
                        gates["verify"] = True
                    if verify_kld:
                        prev_kld = manifest.get("kld", {}).get(t, {}).get("mean_kld")
                        if prev_kld is None or not math.isfinite(prev_kld):
                            manifest.setdefault("kld", {})[t] = kld_check(
                                full, files[t], raw_cal, log,
                                max_mean_kld=max_mean_kld, base_kld=shared_kld,
                            )
                        elif max_mean_kld is not None and prev_kld > max_mean_kld:
                            raise SystemExit(
                                f"GGUF KLD gate failed for cached {files[t].name}: "
                                f"mean_kld={prev_kld:.5f} > {max_mean_kld:.5f}"
                            )
                    if verify_smoke and not gates.get("verify_smoke"):
                        smoke_check(files[t], log, checkpoint=checkpoint)
                        gates["verify_smoke"] = True
                    _write_manifest(manifest_path, manifest)
        finally:
            if shared_kld is not None:
                shared_kld.unlink(missing_ok=True)
            if not keep_full:
                full.unlink(missing_ok=True)
                if "full_sig" in manifest:
                    manifest.pop("full_sig", None)
                    _write_manifest(manifest_path, manifest)
    elif not keep_full and full.exists():
        full.unlink(missing_ok=True)
    for lic in ("LICENSE", "LICENSE.md", "LICENSE.txt"):
        src_lic = checkpoint / lic
        dst_lic = folder / lic
        if src_lic.is_file() and not dst_lic.exists():
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_lic, dst_lic)
    return files


@contextlib.contextmanager
def serve(
    gguf: str,
    log: Path,
    chat_template_kwargs: dict | None = None,
    context: int | None = None,
    parallel: int = 8,
    extra_args: list[str] | None = None,
):
    """llama-server on `gguf`, on a free local port; yields its OpenAI base URL.
    `chat_template_kwargs` are the template's defaults for every request.

    When `context` is None, respects `llama_context` / `SPELLBREAKER_LLAMA_CONTEXT` if > 0;
    otherwise omits `-c` and passes `-fit on --fit-ctx 4096` so llama-server dynamically fits
    the largest context that fits in VRAM (explicit `-c 0` disables `--fit` reduction).
    """
    from .. import config as _config

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log.parent.mkdir(parents=True, exist_ok=True)
    if context is None:
        cfg_ctx = _config.runtime_int("llama_context", 0, env_var="SPELLBREAKER_LLAMA_CONTEXT")
        if cfg_ctx > 0:
            ctx_args = ["-ngl", "999", "-c", str(cfg_ctx * parallel)]
        else:
            # Omit -ngl 999 alongside -fit on so llama-server can spill overflow layers to CPU if needed.
            ctx_args = ["-fit", "on", "--fit-ctx", "4096"]
    else:
        ctx_args = ["-ngl", "999", "-c", str(context * parallel)]
    cmd = [
        _tool("llama-server"), "-m", gguf, "--host", "127.0.0.1", "--port", str(port),
        "-lzm", "auto", *ctx_args, "-np", str(parallel),
        "--jinja", "--no-webui",
        "--chat-template-kwargs", json.dumps(chat_template_kwargs or {}),
    ]
    if extra_args:
        cmd.extend(extra_args)
    with open(log, "a") as f:
        # With explicit context/env, each slot gets the full context; with --fit, llama-server
        # sizes total context to fit VRAM down to --fit-ctx.
        server = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    try:
        url = f"http://127.0.0.1:{port}"
        deadline = time.time() + 3600  # a big model loads for a while
        while True:
            if server.poll() is not None:
                raise SystemExit(f"llama-server exited ({server.returncode}); see {log}")
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=5) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            if time.time() > deadline:
                raise SystemExit(f"llama-server did not come up within an hour; see {log}")
            time.sleep(2)
        yield f"{url}/v1"
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
