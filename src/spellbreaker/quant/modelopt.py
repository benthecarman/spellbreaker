# SPDX-License-Identifier: MIT
"""NVFP4 quants with NVIDIA ModelOpt, for models NVIDIA has not released one of.

The checkpoint is loaded with transformers, calibrated on the same pinned text as
the GGUF importance matrix and quantized. The release is the source checkpoint
with only the quantized weights swapped for ModelOpt's packed NVFP4 ones, in
ModelOpt's layout (what vLLM, SGLang and TensorRT-LLM load): ModelOpt's own
export names some tensors as transformers holds them in memory rather than as
the release stores them, and leaves out what transformers never loads (MTP).
Calibration runs in its own process: ModelOpt patches modules process-wide, and
the model takes most of the GPUs.

Needs spellbreaker[nvfp4]. ModelOpt's [hf] extra pins transformers below the
5.18 that GLM-5.3 and DeepSeek-V4 need, so only its core is installed; it warns
about the newer transformers and works with it.
"""

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Calibration: windows of the calibration text, as ModelOpt's own hf_ptq defaults.
SAMPLES, SEQ_LEN = 512, 512
CALIBRATION_BATCH_SIZE = 8


# Multimodal embedders/towers ModelOpt's built-in configs miss (e.g. Gemma 4 Unified's
# encoder-free `vision_embedder` and `embed_audio`), which must stay BF16 for vLLM and
# multimodal fidelity.
MULTIMODAL_EXCLUDE_PATTERNS = (
    "*vision_embedder*",
    "*embed_vision*",
    "*embed_audio*",
    "*audio_tower*",
    "*audio_model*",
)


def default_config(has_experts: bool) -> str:
    """A MoE quantizes only its routed experts, as NVIDIA's own MoE releases do: attention,
    shared experts, the router, embeddings, the head and MTP run for every token and stay
    as they are. A dense model quantizes every linear layer but the head."""
    return "NVFP4_EXPERTS_ONLY_CFG" if has_experts else "NVFP4_DEFAULT_CFG"


def build(checkpoint: Path, out: Path, log: Path, recipe: str | None = None, protect: list[str] | None = None) -> Path:
    """An NVFP4 checkpoint of `checkpoint` in `out`. `recipe` names a ModelOpt config
    (e.g. NVFP4_AWQ_LITE_CFG) in place of the default. The weights `protect` names
    (checkpoint keys) stay unquantized (protected_patterns).

    Checkpoints that already store packed OCP MXFP4 weights (HF `config.json` or
    Mistral consolidated `params.json`) are repacked directly via `mxfp4_to_nvfp4`
    (`compressed-tensors` W4A16_NVFP4, keeping all non-MXFP4 weights bit-exact).
    """
    from . import llamacpp, mxfp4_to_nvfp4

    if mxfp4_to_nvfp4.has_packed_mxfp4_weights(checkpoint):
        sig = llamacpp._manifest_sig({
            "checkpoint": llamacpp._checkpoint_fingerprint(checkpoint),
            "converter": "mxfp4_to_nvfp4_w4a16",
            "recipe": recipe,
            "protect": sorted(protect) if protect else None,
        })
        meta_path = out / "nvfp4.json"
        cached_sig = None
        if (out / ".exported").exists() and meta_path.exists():
            try:
                cached_sig = json.loads(meta_path.read_text()).get("manifest_sig")
            except (OSError, json.JSONDecodeError):
                cached_sig = None
        if cached_sig != sig:
            log.parent.mkdir(parents=True, exist_ok=True)
            summary = mxfp4_to_nvfp4.build(checkpoint, out, protect=protect, verify=True)
            summary["manifest_sig"] = sig
            meta_path.write_text(json.dumps(summary, indent=2))
            (out / ".exported").touch()
        return out

    sig = llamacpp._manifest_sig({
        "checkpoint": llamacpp._checkpoint_fingerprint(checkpoint),
        "recipe": recipe,
        "protect": sorted(protect) if protect else None,
        "calibration": list(llamacpp.CALIBRATION),
        "calibration_version": llamacpp.CALIBRATION_FORMAT_VERSION,
    })
    meta_path = out / "nvfp4.json"
    cached_sig = None
    if (out / ".exported").exists() and meta_path.exists():
        try:
            cached_sig = json.loads(meta_path.read_text()).get("manifest_sig")
        except (OSError, json.JSONDecodeError):
            cached_sig = None
    if cached_sig != sig:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as f:
            command = [sys.executable, "-m", "spellbreaker.quant.modelopt", str(checkpoint), str(out), recipe or "",
                       json.dumps(protected_patterns(protect or [])), sig]
            if subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode:
                raise SystemExit(f"NVFP4 quantization failed; see {log}")
    return out


def protected_patterns(keys: list[str]) -> list[str]:
    """ModelOpt quantizer patterns that leave the weights `keys` names unquantized. A routed
    expert's edit keeps its layer's experts unquantized together: vLLM runs a layer's experts
    as one fused kernel, in one format."""
    from .protect import layer_tail

    patterns = []
    for key in keys:
        tail = layer_tail(key)
        experts = re.match(r"(.*\.(?:local_)?experts)\b", tail)
        pattern = f"*{experts[1]}*" if experts else f"*{tail}*"
        if pattern not in patterns:
            patterns.append(pattern)
    return patterns


def _calibration_windows(checkpoint: Path, tokenizer, device):
    import torch

    from . import llamacpp

    cache_dir = Path.home() / ".cache" / "spellbreaker"
    fp = llamacpp._checkpoint_fingerprint(checkpoint)
    cal_path, _ = llamacpp.chat_calibration_text(
        checkpoint,
        cache_dir / f"modelopt-cal-{fp}-v{llamacpp.CALIBRATION_FORMAT_VERSION}.txt",
        raw_path=cache_dir / "calibration.txt",
    )
    text = cal_path.read_text()
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    step = max(SEQ_LEN, (len(ids) - SEQ_LEN) // SAMPLES)
    windows = [ids[i:i + SEQ_LEN] for i in range(0, len(ids) - SEQ_LEN, step)][:SAMPLES]
    if not windows:
        return torch.empty((0, SEQ_LEN), dtype=ids.dtype, device=device)
    return torch.stack(windows).to(device)


def _probe_calibration_batch_size(model, windows, max_batch_size: int = CALIBRATION_BATCH_SIZE) -> int:
    """Probe the largest batch size <= `max_batch_size` that fits in memory by running a
    single dry forward before `mtq.quantize` installs any calibrator hooks."""
    import torch

    if len(windows) == 0:
        return 1
    cur_bs = min(max(1, max_batch_size), len(windows))
    with torch.no_grad():
        while True:
            oom = False
            out = None
            chunk = windows[:cur_bs]
            try:
                out = model(chunk, use_cache=False)
            except RuntimeError as e:
                if cur_bs == 1 or "out of memory" not in str(e).lower():
                    raise
                oom = True
            del out, chunk
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if not oom:
                return cur_bs
            cur_bs = max(1, cur_bs // 2)


def _calibration_forward(model, windows, batch_size: int = CALIBRATION_BATCH_SIZE) -> None:
    """Run calibration forward passes at fixed `batch_size` with `use_cache=False`,
    feeding every calibration window strictly once."""
    import torch

    if len(windows) == 0:
        return
    bs = max(1, batch_size)
    with torch.no_grad():
        for i in range(0, len(windows), bs):
            out = model(windows[i:i + bs], use_cache=False)
            del out


def _shard_keys(folder: Path) -> dict[str, str]:
    """Every tensor key in a checkpoint folder → its shard file."""
    from safetensors import safe_open

    index = folder / "model.safetensors.index.json"
    if index.exists():
        return json.loads(index.read_text())["weight_map"]
    found = {}
    for shard in sorted(folder.glob("*.safetensors")):
        with safe_open(shard, "pt") as f:
            found.update(dict.fromkeys(f.keys(), shard.name))
    return found


QUANT_SUFFIXES = ("weight_scale", "weight_scale_2", "input_scale")


def _placements(src: Path, export: Path, model_class: str) -> dict[str, str]:
    """Each weight ModelOpt quantized (export key) → the source key it replaces. The export
    names the experts it splits out as the release does, but may name other tensors as
    transformers holds them in memory; those go through transformers' load-time renaming."""
    source, exported = _shard_keys(src), _shard_keys(export)
    quantized = [k for k in exported if k.endswith(".weight") and k[: -len("weight")] + "weight_scale" in exported]
    placed = {k: k for k in quantized if k in source}
    rest = [k for k in quantized if k not in source]
    if rest:
        from .. import models as _models

        mapped = _models.map_to_release_keys(rest, set(source), release=src)
        placed.update(mapped)
    return placed


def _unloaded(src: Path, keys) -> list[str]:
    """Ignore patterns for what transformers never loads, so ModelOpt never saw: the MTP
    layers past num_hidden_layers (and DeepSeek's mtp.*). They stay as the source has them,
    named both as the checkpoint stores them and as vLLM loads them, as NVIDIA's releases do."""
    import re

    config = json.loads((src / "config.json").read_text())
    layers = config.get("text_config", config).get("num_hidden_layers")
    found = set()
    for key in keys:
        layer = re.match(r"(.*?)layers\.(\d+)\.", key)
        if layers is not None and layer and int(layer[2]) >= layers:
            found.add(f"{layer[1]}layers.{layer[2]}*")
            if layer[1] == "model.language_model.":
                found.add(f"model.layers.{layer[2]}*")
        elif key.startswith("mtp."):
            found.add("mtp.*")
    return sorted(found)


def _unquantized_multimodal(keys, placed_sources: set[str]) -> list[str]:
    """Ignore patterns for unquantized multimodal embedders/towers present in the checkpoint.

    ModelOpt's exporter can omit disabled non-language modules (such as Gemma 4 Unified's
    `model.vision_embedder.patch_dense`) from `exclude_modules`/`ignore` even though their
    weights stay BF16, causing vLLM to expect quantized weights or silently cast BF16->FP8.
    """
    names = tuple(p.strip("*") for p in MULTIMODAL_EXCLUDE_PATTERNS)
    found: set[str] = set()
    for key in keys:
        if key in placed_sources:
            continue
        for name in names:
            m = re.match(rf"^(.*?\b{re.escape(name)})\.", key)
            if m:
                found.add(f"{m[1]}*")
    return sorted(found)


def _link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink a shard when on the same filesystem, else copy."""
    try:
        os.link(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def _verify_shard_keys(shard: str, actual: set[str], indexed: set[str]) -> None:
    if actual != indexed:
        unindexed = sorted(actual - indexed)[:3]
        missing = sorted(indexed - actual)[:3]
        raise RuntimeError(f"shard {shard} keys do not match index (unindexed={unindexed}, missing={missing})")


def _assemble(src: Path, export: Path, out: Path, model_class: str) -> int:
    """The release: the source checkpoint as it is (its names, MTP and every tensor ModelOpt
    left alone, bit for bit), with each quantized weight swapped for ModelOpt's packed NVFP4
    weight and its scales. Returns how many weights were swapped."""
    from ..safetensors_io import SAFE_TO_TORCH, StreamingWriter, read_safetensors_header

    placed = _placements(src, export, model_class)
    by_source = {v: k for k, v in placed.items()}
    if len(by_source) != len(placed):
        raise RuntimeError("multiple ModelOpt quantized weights mapped to the same source tensor")
    src_keys = _shard_keys(src)
    exported = _shard_keys(export)
    out.mkdir(parents=True, exist_ok=True)

    shard_to_keys: dict[str, list[str]] = {}
    for key, shard in src_keys.items():
        shard_to_keys.setdefault(shard, []).append(key)
    export_shard_to_keys: dict[str, set[str]] = {}
    for key, shard in exported.items():
        export_shard_to_keys.setdefault(shard, set()).add(key)

    shards = sorted(shard_to_keys)
    untouched_shards = [s for s in shards if not any(k in by_source for k in shard_to_keys[s])]
    touched_shards = [s for s in shards if any(k in by_source for k in shard_to_keys[s])]

    def assemble_shard(shard: str) -> tuple[str, list[str], set[str]]:
        src_path = src / shard
        src_data_start, src_header = read_safetensors_header(src_path)
        f_keys = sorted(src_header, key=lambda n: src_header[n]["data_offsets"][0])
        _verify_shard_keys(shard, set(f_keys), set(shard_to_keys[shard]))

        entries = []
        plan: list[tuple[str, str | None, int, int]] = []
        exp_headers: dict[str, tuple[int, dict[str, dict]]] = {}
        shard_placed: set[str] = set()

        for key in f_keys:
            if key not in by_source:
                meta = src_header[key]
                start_off, end_off = meta["data_offsets"]
                entries.append((key, SAFE_TO_TORCH[meta["dtype"]], list(meta["shape"])))
                plan.append((key, None, src_data_start + start_off, end_off - start_off))
                continue
            shard_placed.add(key)
            q = by_source[key]
            prefix = key[: -len("weight")]
            q_prefix = q[: -len("weight")]
            for suffix in ("weight", *QUANT_SUFFIXES):
                name = q_prefix + suffix
                exp_shard = exported.get(name)
                if exp_shard is not None:
                    exp_info = exp_headers.get(exp_shard)
                    if exp_info is None:
                        exp_data_start, exp_header = read_safetensors_header(export / exp_shard)
                        _verify_shard_keys(exp_shard, set(exp_header), export_shard_to_keys[exp_shard])
                        exp_info = (exp_data_start, exp_header)
                        exp_headers[exp_shard] = exp_info
                    exp_data_start, exp_header = exp_info
                    meta = exp_header[name]
                    start_off, end_off = meta["data_offsets"]
                    out_name = prefix + suffix
                    entries.append((out_name, SAFE_TO_TORCH[meta["dtype"]], list(meta["shape"])))
                    plan.append((out_name, exp_shard, exp_data_start + start_off, end_off - start_off))

        partial = out / (shard + ".partial")
        with contextlib.ExitStack() as stack:
            src_fp = stack.enter_context(open(src_path, "rb"))
            exp_fps = {exp_shard: stack.enter_context(open(export / exp_shard, "rb")) for exp_shard in exp_headers}
            writer = StreamingWriter(partial, entries, metadata={"format": "pt"})
            try:
                for out_name, exp_shard, abs_offset, nbytes in plan:
                    fp = src_fp if exp_shard is None else exp_fps[exp_shard]
                    writer.write_raw_from_file(out_name, fp, abs_offset, nbytes)
                writer.close()
            except BaseException:
                writer.file.close()
                partial.unlink(missing_ok=True)
                raise
        os.replace(partial, out / shard)
        return shard, [name for name, _, _ in entries], shard_placed

    weight_map = {}
    placed_sources: set[str] = set()
    for shard in untouched_shards:
        _, src_header = read_safetensors_header(src / shard)
        _verify_shard_keys(shard, set(src_header), set(shard_to_keys[shard]))
        _link_or_copy(src / shard, out / shard)
        weight_map.update(dict.fromkeys(shard_to_keys[shard], shard))

    if len(touched_shards) <= 1:
        for shard in touched_shards:
            sh, out_keys, shard_placed = assemble_shard(shard)
            weight_map.update(dict.fromkeys(out_keys, sh))
            placed_sources.update(shard_placed)
    else:
        with ThreadPoolExecutor(max_workers=min(4, len(touched_shards))) as pool:
            for sh, out_keys, shard_placed in pool.map(assemble_shard, touched_shards):
                weight_map.update(dict.fromkeys(out_keys, sh))
                placed_sources.update(shard_placed)

    unplaced = set(by_source) - placed_sources
    if unplaced:
        raise RuntimeError(f"quantized weights were not placed during assembly: {sorted(unplaced)[:5]}")

    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map},
                                                                 indent=2))
    extra_ignored = _unloaded(src, weight_map) + _unquantized_multimodal(src_keys, placed_sources)
    config = json.loads((src / "config.json").read_text())
    config["quantization_config"] = json.loads((export / "config.json").read_text())["quantization_config"]
    config["quantization_config"]["ignore"] += [
        p for p in extra_ignored if p not in config["quantization_config"]["ignore"]
    ]
    (out / "config.json").write_text(json.dumps(config, indent=2))
    hf_quant = json.loads((export / "hf_quant_config.json").read_text())
    excluded = hf_quant["quantization"].setdefault("exclude_modules", [])
    excluded += [p for p in extra_ignored if p not in excluded]
    (out / "hf_quant_config.json").write_text(json.dumps(hf_quant, indent=4))
    for f in [*export.iterdir(), *src.iterdir()]:  # hf_quant_config.json, then the source's small files
        if f.is_file() and f.suffix != ".safetensors" and not (out / f.name).exists() \
                and f.name not in ("model.safetensors.index.json", "config.json"):
            shutil.copy2(f, out / f.name)
    return len(placed)


def _ptq(checkpoint: str, out_dir: str, recipe: str, protected: list[str], manifest_sig: str = "") -> None:
    import copy

    import torch
    import transformers

    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint

    src, out = Path(checkpoint), Path(out_dir)
    export = out.with_name(out.name + ".modelopt")
    for folder in (out, export):  # an interrupted run
        if folder.exists():
            shutil.rmtree(folder)
    from . import __name__ as _qname  # noqa: F401
    from ..evals.generate import load_tokenizer, model_config

    config = model_config(str(src))
    model_class = config.architectures[0]
    model = getattr(transformers, model_class).from_pretrained(src, dtype=torch.bfloat16, device_map="auto").eval()
    tokenizer = load_tokenizer(str(src))
    has_experts = any(re.search(r"(?:^|\.)(?:local_)?experts(?:\.|$)", n) for n, _ in model.named_modules())
    name = recipe or default_config(has_experts)
    print(f"quantizing with {name} ({'routed experts' if has_experts else 'dense'})", flush=True)
    windows = _calibration_windows(src, tokenizer, model.device)
    n_samples = len(windows)
    batch_size = _probe_calibration_batch_size(model, windows, max_batch_size=CALIBRATION_BATCH_SIZE)

    def forward_loop(m):
        _calibration_forward(m, windows, batch_size=batch_size)

    config = copy.deepcopy(getattr(mtq, name))
    extra_disabled = list(MULTIMODAL_EXCLUDE_PATTERNS) + [p for p in protected if p not in MULTIMODAL_EXCLUDE_PATTERNS]
    config["quant_cfg"] = list(config["quant_cfg"]) + [{"quantizer_name": p, "enable": False} for p in extra_disabled]
    if protected:
        print(f"left unquantized (--protect-edited): {', '.join(protected)}", flush=True)
    mtq.quantize(model, config, forward_loop)
    with torch.inference_mode():
        export_hf_checkpoint(model, export_dir=export)
    del model
    swapped = _assemble(src, export, out, model_class)
    shutil.rmtree(export)
    print(f"{swapped} weights in NVFP4; every other tensor as in {src}", flush=True)
    (out / "nvfp4.json").write_text(json.dumps({
        "source": str(src), "config": name, "samples": n_samples,
        "seq_len": SEQ_LEN, "calibration_batch_size": batch_size,
        "quantized_weights": swapped, "protected": protected,
        "manifest_sig": manifest_sig,
    }, indent=1))
    (out / ".exported").touch()


if __name__ == "__main__":
    _ptq(sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else "")
