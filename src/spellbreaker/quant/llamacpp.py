# SPDX-License-Identifier: MIT
"""GGUF quants with llama.cpp: convert a checkpoint, calibrate an importance matrix,
quantize, and serve a GGUF so evals can qualify it.

llama.cpp is pinned to one release tag and built on first use (CUDA when nvcc is
there), in SPELLBREAKER_LLAMA_CPP or ~/.cache/spellbreaker. Its converter runs in
this Python environment, from the same checkout.
"""

import contextlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

TAG = "b12994"  # has Qwen4 (`qwen4exp`, `-lzm auto`), DeepSeek-V4, and GLM-5.3-Flash support
REPO = "https://github.com/ggml-org/llama.cpp"
TOOLS = ("llama-quantize", "llama-imatrix", "llama-server")

# The importance matrix's calibration text: eaddario/imatrix-calibration's mixed set
# (many languages, code, math and tool calls; MIT), at a pinned revision.
CALIBRATION = ("eaddario/imatrix-calibration", "combined_all_small.parquet", "e87ed55dcb")

# Types at 8 bits or more are left to llama.cpp's own choices.
HIGH_PRECISION = {"Q8_0", "BF16", "F16", "F32"}


def root() -> Path:
    from .. import config as _config

    return (
        _config.path_setting("llama_cpp_dir", env_var="SPELLBREAKER_LLAMA_CPP")
        or Path.home() / ".cache" / "spellbreaker" / f"llama.cpp-{TAG}"
    )


def ensure() -> Path:
    """The llama.cpp checkout, cloned and built if its tools are missing."""
    path = root()
    if all((path / "build" / "bin" / tool).exists() for tool in TOOLS):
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
    gen = ["-G", "Ninja"] if (shutil.which("ninja") and not (path / "build" / "CMakeCache.txt").exists()) else []
    print(f"building llama.cpp ({'CUDA' if cuda else 'CPU'})", flush=True)
    log = path / "build.log"
    with open(log, "w") as f:
        for command in (
            ["cmake", "-B", "build", *gen, *cuda, "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"],
            ["cmake", "--build", "build", "-j", str(os.cpu_count() or 8), "--target", *TOOLS],
        ):
            if subprocess.run(command, cwd=path, stdout=f, stderr=subprocess.STDOUT).returncode != 0:
                raise SystemExit(f"building llama.cpp failed; see {log}")
    return path


def _tool(name: str) -> str:
    return str(ensure() / "build" / "bin" / name)


def _run(command: list[str], log: Path, **kwargs) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write("$ " + shlex.join(command) + "\n")
        f.flush()
        if subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                          **kwargs).returncode != 0:
            raise SystemExit(f"{Path(command[0]).name} failed; see {log}")


def convert(checkpoint: Path, out: Path, log: Path) -> Path:
    """A full-precision GGUF of a Hugging Face checkpoint. Weights the release stores
    quantized keep that precision where llama.cpp has the format (DeepSeek-V4's FP4
    experts become MXFP4); the rest is BF16."""
    if not out.exists():
        partial = out.with_suffix(".partial")
        _run([sys.executable, str(ensure() / "convert_hf_to_gguf.py"), str(checkpoint), "--outfile", str(partial),
              "--outtype", "bf16"], log)
        partial.rename(out)
    return out


def calibration_text(out: Path) -> Path:
    if not out.exists():
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        repo, filename, revision = CALIBRATION
        table = pq.read_table(hf_hub_download(repo, filename, repo_type="dataset", revision=revision))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(table.column(0).to_pylist()))
    return out


def imatrix(gguf: Path, out: Path, log: Path, gpus: int = 1) -> Path:
    """The importance matrix: which weights matter most, measured on the calibration text,
    so a low-bit quant spends its precision where the model uses it."""
    if not out.exists():
        text = calibration_text(out.parent / "calibration.txt")
        _run([_tool("llama-imatrix"), "-m", str(gguf), "-f", str(text), "-o", str(out), "-ngl", "999", "-c", "512"],
             log)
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


def has_routed_experts(gguf: Path) -> bool:
    return any("_exps." in t.name for t in _gguf_reader(gguf).tensors)


def gguf_names(gguf: Path, keys: list[str]) -> list[str]:
    """The GGUF tensors `keys` (checkpoint names) became, through the name map llama.cpp's
    converter uses; one per-expert key maps to its layer's merged expert tensor."""
    gguf_py = _gguf_py()
    reader = _gguf_reader(gguf)

    def field(name: str):
        f = reader.fields[name]
        return f.contents() if hasattr(f, "contents") else f.parts[f.data[0]].tolist()[0]

    arch = field("general.architecture")
    arch = arch if isinstance(arch, str) else bytes(arch).decode()
    archs = {v: k for k, v in gguf_py.MODEL_ARCH_NAMES.items()}
    names = gguf_py.get_tensor_name_map(archs[arch], int(field(f"{arch}.block_count")))
    present = {t.name for t in reader.tensors}
    found, unmapped = set(), []
    for key in keys:
        merged = re.sub(r"\.experts\.\d+\.", ".experts.", key)
        for candidate in (merged, merged.replace("model.language_model.", "model.", 1),
                          merged.replace("language_model.model.", "model.", 1)):
            name = names.get_name(candidate, try_suffixes=(".weight", ".bias"))
            if name in present:
                found.add(name)
                break
        else:
            unmapped.append(key)
    if unmapped:
        print(f"--protect-edited: no GGUF tensor for {len(unmapped)} edited weights, e.g. {unmapped[:3]}",
              flush=True)
    return sorted(found)


def default_recipe(gguf: Path, qtype: str) -> list[str]:
    """Below 8 bits, a MoE keeps everything but its routed experts at Q8_0: attention, shared
    experts, dense layers, embeddings, the output head and MTP run for every token, so they
    cost little and matter most. Routed experts take the requested type with llama.cpp's usual
    mixture. A model without routed experts gets llama.cpp's mixture for the type throughout."""
    if not needs_imatrix(qtype) or not has_routed_experts(gguf):
        return []
    return ["--tensor-type", r"^(?!.*_exps\.)=q8_0", "--token-embedding-type", "q8_0", "--output-tensor-type", "q8_0"]


def quantize(gguf: Path, out: Path, qtype: str, log: Path, matrix: Path | None = None,
             recipe: list[str] | None = None, protect: list[str] | None = None) -> Path:
    """`recipe` replaces the default per-tensor choices with llama-quantize options. Below
    8 bits, the tensors `protect` names (checkpoint keys) are kept at Q8_0, ahead of any
    recipe (llama-quantize takes the first --tensor-type that matches)."""
    if not out.exists():
        partial = out.with_suffix(".partial")
        with _reuse_reader():
            options = default_recipe(gguf, qtype) if recipe is None else recipe
            if protect and needs_imatrix(qtype):
                options = [a for name in gguf_names(gguf, protect)
                           for a in ("--tensor-type", f"^{re.escape(name)}$=q8_0")] + options
        # A source with quantized tensors (MXFP4 experts) needs this; from the release's own
        # FP4 values it loses nothing a BF16 copy of them would keep.
        command = [_tool("llama-quantize"), "--allow-requantize", *options]
        if matrix is not None:
            command += ["--imatrix", str(matrix)]
        command += [str(gguf), str(partial), qtype.upper()]
        _run(command, log)
        partial.rename(out)
    return out


def gguf_name(stem: str, qtype: str) -> str:
    return f"{stem}-{re.sub(r'[^A-Za-z0-9_]', '_', qtype.upper())}.gguf"


def build(checkpoint: Path, folder: Path, stem: str, qtypes: list[str], recipe: list[str] | None = None,
          keep_full: bool = False, protect: list[str] | None = None) -> dict[str, Path]:
    """GGUF quants of `checkpoint` in `folder`: {type: file}. Its full-precision GGUF is made
    only while a quant is missing, and removed afterwards unless `keep_full`; the importance
    matrix is kept beside the quants (it is small, and worth publishing with them)."""
    files = {t.upper(): folder / gguf_name(stem, t) for t in qtypes}
    missing = [t for t, f in files.items() if not f.exists()]
    full = folder / f"{stem}-full.gguf"
    log = folder / "llama.cpp.log"
    if missing:
        convert(checkpoint, full, log)
        matrix = imatrix(full, folder / f"{stem}-imatrix.gguf", log) if any(map(needs_imatrix, missing)) else None
        with _reuse_reader():
            for t in missing:
                quantize(full, files[t], t, log, matrix if needs_imatrix(t) else None, recipe, protect)
    if not keep_full:
        full.unlink(missing_ok=True)
    return files


@contextlib.contextmanager
def serve(gguf: str, log: Path, chat_template_kwargs: dict | None = None, context: int = 16384, parallel: int = 8,
          extra_args: list[str] | None = None):
    """llama-server on `gguf`, on a free local port; yields its OpenAI base URL.
    `chat_template_kwargs` are the template's defaults for every request."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [_tool("llama-server"), "-m", gguf, "--host", "127.0.0.1", "--port", str(port),
           "-ngl", "999", "-lzm", "auto", "-c", str(context * parallel), "-np", str(parallel),
           "--jinja", "--no-webui",
           "--chat-template-kwargs", json.dumps(chat_template_kwargs or {})]
    if extra_args:
        cmd.extend(extra_args)
    with open(log, "a") as f:
        # Every slot gets the whole context: longest eval replies plus the prompt.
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
