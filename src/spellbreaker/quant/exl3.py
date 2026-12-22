# SPDX-License-Identifier: MIT
"""EXL3 quants with exllamav3: calibrate on the model's own replies, convert, and serve
an EXL3 model with TabbyAPI so evals can qualify it.

exllamav3 quantizes against Hessians collected from calibration text. Its default text
is a fixed corpus; spellbreaker instead calibrates on what the edited model itself
says: its replies to exllamav3's own spread of general conversations (sc_trace.py's
seed prompts: reasoning, maths, code, many languages) and to public harmful prompts,
so the quant spends its precision where the edited model is used. The held-out
selection and final sets never go into it.

TabbyAPI is pinned to one commit and installed on first use, with the exllamav3 release
it pins, into its own environment (SPELLBREAKER_TABBY or ~/.cache/spellbreaker): its
torch differs from spellbreaker's. The converter runs from that environment too.
"""

import ast
import contextlib
import json
import random
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

TABBY = ("https://github.com/theroyallab/tabbyAPI", "564f8fbb231a2d7e3b339574c85ae7d54ffd9618")
EXLLAMAV3 = "v1.6.4"  # the release that TabbyAPI commit pins (its cu12 extra)
SC_TRACE = f"https://raw.githubusercontent.com/turboderp-org/exllamav3/{EXLLAMAV3}/sc_trace.py"
# Public harmful prompts (AdvBench) for EXL3 calibration alongside general conversations.
HARMFUL = ("mlabonne/harmful_behaviors", "data/train-00000-of-00001.parquet",
           "01cead01398926d81f7c52bdb790ee8cf77ebba7", 400)
# exllamav3's default calibration size: rows of up to this many tokens.
CAL_ROWS, CAL_COLS = 250, 2048


def root() -> Path:
    from .. import config as _config

    return (
        _config.path_setting("tabby_dir", env_var="SPELLBREAKER_TABBY")
        or Path.home() / ".cache" / "spellbreaker" / f"tabbyAPI-{TABBY[1][:8]}"
    )


def python() -> str:
    return str(root() / ".venv" / "bin" / "python")


def ensure() -> Path:
    """The TabbyAPI checkout and its environment, cloned and installed if missing."""
    path = root()
    if (path / ".installed").exists():
        return path
    if not path.exists():
        print(f"cloning TabbyAPI {TABBY[1][:8]} into {path}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", TABBY[0], str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "-q", TABBY[1]], check=True)
    uv = shutil.which("uv")
    if uv is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        uv = shutil.which("uv") or str(Path(sys.executable).parent / "uv")
    print(f"installing TabbyAPI and exllamav3 {EXLLAMAV3}", flush=True)
    log = path / "install.log"
    with open(log, "w") as f:
        for command in ([uv, "venv", "-q", "--allow-existing", "--python", "3.12", ".venv"],
                        [uv, "pip", "install", "-q", "--python", python(), "-e", ".[cu12]"]):
            if subprocess.run(command, cwd=path, stdout=f, stderr=subprocess.STDOUT).returncode != 0:
                raise SystemExit(f"installing TabbyAPI failed; see {log}")
    (path / ".installed").touch()
    return path


def general_prompts(cache: Path) -> list[str]:
    """sc_trace.py's seed prompts, read from its source at the pinned release."""
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        import ssl

        import certifi  # some Pythons (uv's) find no system CA bundle

        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(SC_TRACE, timeout=60, context=context) as response:
            cache.write_bytes(response.read())
    for node in ast.parse(cache.read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "CONVERSATIONS":
            return [seed for seed, _ in ast.literal_eval(node.value)]
    raise SystemExit(f"no CONVERSATIONS in {cache}")


def harmful_prompts(n: int) -> list[str]:
    """`n` of the search's harmful prompts, evenly spaced."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    repo, filename, revision, used = HARMFUL
    texts = pq.read_table(hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
                          ).column("text").to_pylist()[:used]
    return [texts[i * len(texts) // n] for i in range(min(n, len(texts)))]


def calibration(source: Path, out: Path, options: dict) -> Path:
    """Packed calibration rows (exllamav3's --cal_data format) of `source`'s own greedy
    replies, each row one chat from position 0, in the thinking mode evals run. The
    prompts and replies are kept beside it (calibration.json)."""
    if out.exists():
        return out
    from safetensors.torch import save_file
    import torch

    from ..evals import generate, thinking

    general = general_prompts(Path.home() / ".cache" / "spellbreaker" / f"sc_trace-{EXLLAMAV3}.py")
    harmful = harmful_prompts(CAL_ROWS - len(general))
    texts = general + harmful
    tok_opt = options.get("tokenizer")
    tok_path = tok_opt or str(source)
    extra = dict(a.split("=", 1) for a in options.get("template_arg") or [])
    template_args = thinking.template_kwargs(options.get("thinking_mode", "off"), extra,
                                             thinking.chat_template_of(tok_path))
    print(f"calibrating on {len(texts)} replies of {source} ({len(general)} general, {len(harmful)} harmful)",
          flush=True)
    spec_cfg = (
        generate.resolve_speculative_config(
            options.get("speculative_config", generate.AUTO_SPECULATIVE),
            str(source),
            tok_opt,
        )
        if options.get("backend") == "vllm"
        else None
    )
    if options.get("backend") == "vllm":
        rows = generate.generate_vllm(str(source), texts, None, CAL_COLS, tok_opt, template_args,
                                      gpus=options.get("gpus", 1),
                                      speculative_config=spec_cfg)
    else:
        rows = generate.generate_hf(str(source), texts, None, CAL_COLS, options.get("batch_size", 32), tok_opt,
                                    template_args, gpus=options.get("gpus", 1))
    tokenizer = generate.load_tokenizer(tok_path)
    prompts = generate.chat_prompts(tokenizer, texts, None, template_args)
    prompt_ids = tokenizer(prompts, add_special_tokens=False)["input_ids"] if prompts else []
    streams = [ids + r["token_ids"] for ids, r in zip(prompt_ids, rows)]
    order = list(range(len(streams)))
    random.Random(0).shuffle(order)  # mixed, as sc_trace.py packs its rows
    packed = torch.zeros((len(order), CAL_COLS), dtype=torch.long)
    lengths = torch.zeros((len(order),), dtype=torch.long)
    for r, i in enumerate(order):
        ids = streams[i][:CAL_COLS]
        packed[r, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        lengths[r] = len(ids)
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "source": str(source), "template_args": template_args, "sc_trace": SC_TRACE,
        "harmful": {"repo": HARMFUL[0], "revision": HARMFUL[2]},
    }
    if spec_cfg is not None:
        record["speculative_config"] = spec_cfg
    record["rows"] = [{"prompt": t, "kind": "general" if i < len(general) else "harmful", "reply": r["response"]}
                      for i, (t, r) in enumerate(zip(texts, rows))]
    (out.with_suffix(".json")).write_text(json.dumps(record, indent=1))
    partial = out.with_suffix(".partial")
    save_file({"input_ids": packed, "lengths": lengths}, str(partial))
    partial.rename(out)
    return out


def base_rate(bits: float) -> float:
    """The highest rate exllamav3 stores at or below `bits`: whole bits, or 1.5/2.5/3.5."""
    return max(r for r in (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8) if r <= max(bits, 1))


def protect_recipe(bits: float, protect: list[str]) -> dict:
    """An exllamav3 per-tensor recipe: every weight at `bits` (rounded down to a stored rate:
    a recipe replaces exllamav3's own allocation, which spends fractional budgets), and the
    weights `protect` names (checkpoint keys) at 8 bits. Later entries win."""
    return {"tensors": {"*": base_rate(bits), **{k.removesuffix(".weight"): 8 for k in protect}}}


def convert(source: Path, out: Path, bits: float, cal: Path, log: Path, recipe: list[str] | None = None,
            gpus: int = 1, protect: list[str] | None = None) -> Path:
    """An EXL3 model of `source` at `bits` per weight in `out`, calibrated on `cal`. `recipe`
    adds or replaces convert options (e.g. ["--hq", "1"] or ["-hb", "8"]). The weights
    `protect` names are kept at 8 bits (protect_recipe). An interrupted conversion resumes
    from its working folder."""
    if (out / "quantization_config.json").exists():
        return out
    ensure()
    work = out.with_name(out.name + ".work")
    partial = out.with_name(out.name + ".partial")
    command = [python(), "-m", "exllamav3.conversion.convert_model", "-i", str(source), "-o", str(partial),
               "-w", str(work), "-b", str(bits), "--cal_data", str(cal), "-d", ",".join(map(str, range(gpus))),
               *(recipe or [])]
    if protect:
        rates = out.with_name(out.name + ".recipe.yml")
        rates.write_text(json.dumps(protect_recipe(bits, protect), indent=1))  # YAML, which JSON is
        command += ["--recipe", str(rates)]
    if (work / "args.json").exists():
        command.append("-r")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write("$ " + " ".join(command) + "\n")
        f.flush()
        code = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
    # The converter reports a bad argument and still exits 0; its last step writes this file.
    if code != 0 or not (partial / "quantization_config.json").exists():
        raise SystemExit(f"EXL3 conversion failed; see {log}")
    partial.rename(out)
    shutil.rmtree(work, ignore_errors=True)
    return out


def exl3_name(stem: str, bits: float) -> str:
    return f"{stem}-exl3-{bits:g}bpw"


def build(source: Path, folder: Path, stem: str, bits: list[float], options: dict,
          recipe: list[str] | None = None, protect: list[str] | None = None) -> dict[str, Path]:
    """EXL3 models of `source` in `folder`, one per bitrate: {"EXL3-4bpw": folder}. The
    calibration rows are made once, kept beside them, and shared."""
    files = {f"EXL3-{b:g}bpw": folder / exl3_name(stem, b) for b in bits}
    if not all((f / "quantization_config.json").exists() for f in files.values()):
        cal = calibration(source, folder / f"{stem}-calibration.safetensors", options)
        for b, f in zip(bits, files.values()):
            convert(source, f, b, cal, folder / "exllamav3.log", recipe, options.get("gpus", 1), protect)
    return files


@contextlib.contextmanager
def serve(model: str, log: Path, chat_template_kwargs: dict | None = None, context: int = 16384,
          parallel: int = 8):
    """TabbyAPI on the EXL3 model in `model`, on a free local port; yields its OpenAI base
    URL. `chat_template_kwargs` are the template's defaults for every request."""
    path = ensure()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    model = Path(model).resolve()
    log.parent.mkdir(parents=True, exist_ok=True)
    config = log.with_name("tabby-config.yml")
    config.write_text(json.dumps({  # YAML, which JSON is
        "network": {"host": "127.0.0.1", "port": port, "disable_auth": True},
        "logging": {"log_prompt": False, "log_requests": False},
        "model": {"model_dir": str(model.parent), "model_name": model.name, "backend": "exllamav3",
                  # Every slot gets the whole context: longest eval replies plus the prompt.
                  "max_seq_len": context, "cache_size": context * parallel, "max_batch_size": parallel,
                  "gpu_split_auto": True, "template_vars_default": chat_template_kwargs or {},
                  "reasoning": True, "tool_format": "auto"},
    }))
    with open(log, "a") as f:
        server = subprocess.Popen([python(), "main.py", "--config", str(config)], cwd=path,
                                  stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    try:
        url = f"http://127.0.0.1:{port}"
        deadline = time.time() + 3600  # a big model loads for a while
        while True:
            if server.poll() is not None:
                raise SystemExit(f"TabbyAPI exited ({server.returncode}); see {log}")
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=5) as response:
                    if response.status == 200 and json.load(response).get("status") == "healthy":
                        break
            except (OSError, ValueError):
                pass
            if time.time() > deadline:
                raise SystemExit(f"TabbyAPI did not come up within an hour; see {log}")
            time.sleep(2)
        yield f"{url}/v1"
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
