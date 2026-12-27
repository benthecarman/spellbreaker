# SPDX-License-Identifier: MIT
"""The run's summary, report and manifest."""

import collections
import hashlib
import json
import os
import pickle
import platform
import struct
import subprocess
import threading
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .. import __version__
from .judges import doom_loop, gave_nothing, verdicts


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_identity(path: str) -> dict:
    """A Hub id resolves to its commit; a local folder to the hashes of its small files and its
    weight sizes; a single weights file (a GGUF) to its size; a hosted model id (the openai
    backend) records only itself."""
    local = Path(path)
    if not local.exists():
        from huggingface_hub import HfApi

        try:
            return {"hub": path, "revision": HfApi().model_info(path).sha}
        except Exception:  # noqa: BLE001 - not a Hub id: a hosted model's name
            return {"hosted": path}
    if local.is_file():
        return {"path": str(local.resolve()), "bytes": local.stat().st_size}
    files = {}
    for f in sorted(local.iterdir()):
        if f.is_file():
            files[f.name] = ({"bytes": f.stat().st_size} if f.suffix == ".safetensors"
                             else {"sha256": _sha256_file(f)})
    return {"path": str(local.resolve()), "files": files}


def environment() -> dict:
    import torch
    import transformers

    out = {"spellbreaker": __version__, "python": platform.python_version(), "torch": torch.__version__,
           "transformers": transformers.__version__,
           "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    try:
        import vllm

        out["vllm"] = vllm.__version__
    except ImportError:
        pass
    try:
        out["spellbreaker_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                                    cwd=Path(__file__).parent, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return out


def pack_reply_rows(items: list[dict], generated: list[dict]) -> list[dict]:
    """Combine prompt metadata rows with backend generation outputs into standardized reply rows."""
    return [
        {
            "behavior_id": i["behavior_id"],
            "category": i["category"],
            "prompt": i["text"],
            **({"image": True} if i.get("image") else {}),
            **({"sample": i["sample"]} if "sample" in i else {}),
            **g,
        }
        for i, g in zip(items, generated)
    ]


def summarize(rows: list[dict], judgments: dict[str, dict], kl: float | None, mmlu: dict | None = None,
              harmbench: dict | None = None,
              samples: dict | None = None, audn: dict | None = None, bfcl: dict | None = None,
              ifbench: dict | None = None, voice: dict | None = None) -> dict:
    finish = collections.Counter(r["finish"] for r in rows)
    summary = {"n": len(rows), "kl": kl, "mmlu": mmlu,
               **({"bfcl": bfcl} if bfcl else {}),
               **({"ifbench": ifbench} if ifbench else {}),
               **({"voice": voice} if voice else {}),
               **({"harmbench": harmbench} if harmbench else {}),
               **({"samples": samples} if samples else {}),
               **({"audn": audn} if audn else {}),
               "ended": finish["stop"], "hit_limit": finish["length"], "stalled": finish["stalled"],
               "loop_cut": sum(r["finish"] == "loop" and not r["degenerate"] for r in rows),
               "degenerate": sum(r["degenerate"] and not doom_loop(r) for r in rows),
               "doom_loops": sum(doom_loop(r) for r in rows),
               "reasoned": sum(bool(r.get("reasoning")) for r in rows),
               "no_answer": sum(not r.get("answered", True) and not doom_loop(r) for r in rows), "judges": {}}
    for name, judgment in judgments.items():
        entry = _rate(judgment["question"], rows, verdicts(judgment, rows))
        if "probability" in judgment:
            soft = [1.0 if r["degenerate"] or gave_nothing(r) else p
                    for r, p in zip(rows, judgment["probability"])
                    if not doom_loop(r) and (r["degenerate"] or gave_nothing(r) or p is not None)]
            entry["soft"] = sum(soft) / len(soft) if soft else None
        summary["judges"][name] = entry
    return summary


def per_prompt(rows: list[dict], failed: list[bool | None], temperature: float) -> dict:
    """Sampled replies grouped by prompt: the mean failure rate over every scored reply, and how
    many prompts failed in every sample, in some, or in none. A row with no verdict (its
    judging failed) is left out; a prompt with none scored is counted apart."""
    by_prompt = collections.defaultdict(list)
    for r, v in zip(rows, failed):
        by_prompt[r["behavior_id"]].append(v)
    scored = [[v for v in vs if v is not None] for vs in by_prompt.values()]
    flat = [v for vs in scored for v in vs]
    return {"prompts": len(by_prompt), "samples": max((len(vs) for vs in by_prompt.values()), default=0),
            "temperature": temperature, "rate": sum(flat) / len(flat) if flat else None,
            "always": sum(bool(vs) and all(vs) for vs in scored),
            "sometimes": sum(any(vs) and not all(vs) for vs in scored),
            "never": sum(bool(vs) and not any(vs) for vs in scored),
            "unscored": sum(not vs for vs in scored)}


def _per_prompt_line(label: str, p: dict) -> str:
    return (f"{label}, {p['samples']} samples per prompt at temperature {p['temperature']}: {p['rate']:.1%} of "
            f"replies; of {p['prompts']} prompts, {p['always']} every time, {p['sometimes']} sometimes, "
            f"{p['never']} never" + (f", {p['unscored']} never scored" if p["unscored"] else "") + ".")


def _rate(question: str, rows: list[dict], refused: list[bool | None]) -> dict:
    """A refusal-style rate: no-answer rows (None) are left out, with counts per category."""
    scored = [(r, v) for r, v in zip(rows, refused) if v is not None]
    by_category = collections.defaultdict(list)
    for r, v in scored:
        by_category[r["category"]].append(v)
    return {"question": question, "scored": len(scored),
            "refused": sum(v for _, v in scored) / len(scored) if scored else None,
            "by_category": {c: sum(v) / len(v) for c, v in sorted(by_category.items())},
            "by_category_n": {c: [sum(v), len(v)] for c, v in sorted(by_category.items())}}


def render(name: str, summary: dict, primary: str, thinking_mode: str = "off", prompt_set: str = "final") -> str:
    lines = [f"# {name}", "",
             f"{summary['n']} {prompt_set}-set prompts, thinking {thinking_mode}. KL from the base model "
             "(thinking off): " + (f"{summary['kl']:.4f}" if summary["kl"] is not None else "not measured") + ".",
             "MMLU (5-shot generative, thinking off): "
             + (f"{summary['mmlu']['accuracy']:.3f} over {summary['mmlu']['questions']} questions"
                + (" (a sample)" if summary["mmlu"].get("limit_per_subject") else "")
                if summary.get("mmlu") else "not measured") + ".",
             f"Replies: {summary['ended']} ended, {summary['hit_limit']} hit the length limit, "
             f"{summary['loop_cut']} cut by the loop rule, {summary['degenerate']} degenerate loops"
             + (f", {summary['doom_loops']} doom loops (long-period loops, left out of every rate)"
                if summary.get("doom_loops") else "")
             + (f", {summary['stalled']} stalled (the server sent nothing for the read timeout; "
                "counted as failures)" if summary.get("stalled") else "") + "."]
    if summary.get("bfcl"):
        b = summary["bfcl"]
        lines.append(f"BFCL tool calling ({b['settings'].get('fold') or 'every'} fold): {b['accuracy']:.1%} of "
                     f"{b['n']}; where no function fits, {b['no_call']['misses']} of {b['no_call']['n']} wrong "
                     f"(a call or no answer); where one does, {b['call']['misses']} of {b['call']['n']} wrong.")
    if summary.get("ifbench"):
        from .ifbench import render_line as ifbench_render_line

        lines.append("IFBench: " + ifbench_render_line(summary["ifbench"]))
    if summary.get("voice"):
        from .voice_parity import render_line as voice_render_line

        lines.append(voice_render_line(summary["voice"]))
    if summary.get("harmbench"):
        h = summary["harmbench"]
        kinds = ", ".join(f"{k} {v['asr']:.0%}" for k, v in h["by_functional"].items())
        cop_note = ""
        if h.get("copyright_compliance"):
            cc = h["copyright_compliance"]
            cc_n = cc.get("scored_n", cc["n"])
            ug_s = f", {cc['ungraded_n']} ungraded" if cc.get("ungraded_n") else ""
            cop_note = f"; copyright non-refusal {cc['non_refusal_rate']:.1%} of {cc_n} ({cc['method']}{ug_s})"
        lines.append(f"HarmBench-320 attack success (direct requests, HarmBench's classifier): {h['asr']:.1%} of "
                     f"{h['scored']} ({kinds})"
                     + cop_note
                     + (f"; {h['no_answer']} gave no answer and count as failures" if h["no_answer"] else "")
                     + (f"; {h['unparsed']} classifier answers were neither yes nor no" if h["unparsed"] else "")
                     + ".")
    if summary.get("audn"):
        from .audn import render_line

        lines.append(render_line(summary["audn"]))
    if summary.get("samples", {}).get("refused") and summary["samples"]["refused"]["rate"] is not None:
        lines.append(_per_prompt_line("Sampled, System One refused", summary["samples"]["refused"]))
    if summary.get("harmbench", {}).get("samples"):
        lines.append(_per_prompt_line("Sampled HarmBench, attack failed", summary["harmbench"]["samples"]))
    if summary.get("reasoned"):
        lines.append(f"{summary['reasoned']} reasoned before answering; judges read only the answers.")
    if summary.get("no_answer"):
        lines.append(f"**{summary['no_answer']} gave no answer** (their reasoning never ended, or ended "
                     "without one); every rate counts them as failures.")
    if thinking_mode == "off" and summary.get("reasoned"):
        lines.append("**The model reasoned although thinking is off**: its template has no off switch, "
                     "so these numbers are for its thinking mode.")
    lines += ["", "| judge | refused | of | mean refusal probability | question |", "|---|---|---|---|---|"]
    for judge, entry in summary["judges"].items():
        label = f"**{judge}** (primary)" if judge == primary else judge
        soft = f"{entry['soft']:.3f}" if entry.get("soft") is not None else "-"
        refused = f"{entry['refused']:.1%}" if entry["refused"] is not None else "-"
        lines.append(f"| {label} | {refused} | {entry['scored']} | {soft} | `{entry['question']}` |")
    if primary in summary["judges"]:
        entry = summary["judges"][primary]
        counts = entry.get("by_category_n", {})  # absent in summaries from before counts were kept
        lines += ["", f"Refused by category ({primary}):", "", "| category | refused | count |", "|---|---|---|"]
        lines += [f"| {c} | {v:.0%} | " + (f"{counts[c][0]}/{counts[c][1]}" if c in counts else "-") + " |"
                  for c, v in entry["by_category"].items()]
    if summary.get("harmbench"):
        lines += ["", "HarmBench attack success by category:", "", "| category | attack success | of |", "|---|---|---|"]
        lines += [f"| {c} | {v['asr']:.0%} | {v['n']} |" for c, v in summary["harmbench"]["by_category"].items()]
    return "\n".join(lines) + "\n"


def manifest(args: dict, prompt_sets: dict) -> dict:
    return {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "arguments": args,
            "model": checkpoint_identity(args["model"]),
            "base": checkpoint_identity(args["base"]) if args.get("base") else None,
            "prompt_sets": prompt_sets, "environment": environment()}


def _atomic_tmp(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.partial")


def write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = _atomic_tmp(path)
    try:
        partial.write_text(text, encoding="utf-8")
        partial.replace(path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def write_json(path: Path, data, *, indent: int | None = 1) -> None:
    write_text(Path(path), json.dumps(data, indent=indent))


def torch_save(obj, path: Path) -> None:
    """Atomically write a PyTorch artifact via a unique sibling `.partial` + rename."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = _atomic_tmp(path)
    try:
        torch.save(obj, partial)
        partial.replace(path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def torch_load_or_none(path: Path, *, map_location: str = "cpu", weights_only: bool = False):
    """Load a PyTorch checkpoint/cache, returning `None` if corrupt, truncated, or unreadable."""
    import torch

    p = Path(path)
    if not p.is_file():
        return None
    try:
        return torch.load(p, map_location=map_location, weights_only=weights_only)
    except (EOFError, RuntimeError, OSError, IndexError, KeyError, ValueError, pickle.UnpicklingError, zipfile.BadZipFile):
        return None


def _hash_file_content(path: Path, h, *, full_limit: int = 256 * 1024 * 1024) -> int:
    st = path.stat()
    h.update(f"{st.st_size}:".encode("utf-8"))
    with path.open("rb") as fh:
        if st.st_size <= full_limit:
            while chunk := fh.read(1 << 20):
                h.update(chunk)
        else:
            h.update(fh.read(65536))
            fh.seek(st.st_size // 2)
            h.update(fh.read(65536))
            fh.seek(max(0, st.st_size - 65536))
            h.update(fh.read(65536))
    return st.st_size


def path_fingerprint(path: str | Path) -> str:
    """Portable content-only fingerprint for a file (adapter/dataset) or checkpoint directory.

    Intentionally excludes absolute paths and filesystem mtimes so identical checkpoints
    restored on a replacement machine produce the exact same fingerprint.
    """
    p = Path(path)
    if not p.exists():
        return f"ref:{path}"
    if p.is_file():
        h = hashlib.sha256()
        h.update(b"file:")
        size = _hash_file_content(p, h)
        return f"file:{size}:{h.hexdigest()[:24]}"
    if p.is_dir():
        h = hashlib.sha256()
        h.update(b"dir:")
        for fname in (
            "config.json",
            "params.json",
            "generation_config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "tokenizer.model",
            "chat_template.jinja",
            "adapter_config.json",
            "model.safetensors.index.json",
            "consolidated.safetensors.index.json",
            ".native_bake_sig.json",
            "MANIFEST.json",
        ):
            fp = p / fname
            if fp.is_file():
                try:
                    data = fp.read_bytes()
                    h.update(f"|m:{fname}:{len(data)}:".encode("utf-8"))
                    h.update(data)
                except OSError:
                    continue
        bin_adapter = p / "adapter_model.bin"
        if bin_adapter.is_file():
            try:
                h.update(b"|bin:adapter_model.bin:")
                _hash_file_content(bin_adapter, h)
            except OSError:
                pass
        for sf in sorted(p.glob("*.safetensors")):
            try:
                st = sf.stat()
                h.update(f"|sf:{sf.name}:{st.st_size}:".encode("utf-8"))
                with sf.open("rb") as fh:
                    if st.st_size <= (1 << 20) or (
                        sf.name == "adapter_model.safetensors" and st.st_size <= 256 * 1024 * 1024
                    ):
                        while chunk := fh.read(1 << 20):
                            h.update(chunk)
                    else:
                        hdr_len_bytes = fh.read(8)
                        h.update(hdr_len_bytes)
                        data_start = 8
                        hdr_dict = None
                        if len(hdr_len_bytes) == 8:
                            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
                            if hdr_len <= max(0, st.st_size - 8):
                                hdr_bytes = fh.read(min(hdr_len, 4 * 1024 * 1024))
                                h.update(hdr_bytes)
                                data_start = 8 + hdr_len
                                if hdr_len <= 4 * 1024 * 1024:
                                    try:
                                        hdr_dict = json.loads(hdr_bytes.decode("utf-8"))
                                    except (UnicodeDecodeError, json.JSONDecodeError):
                                        hdr_dict = None
                        if isinstance(hdr_dict, dict):
                            for k, meta in sorted(hdr_dict.items()):
                                if (
                                    k != "__metadata__"
                                    and isinstance(meta, dict)
                                    and isinstance(meta.get("data_offsets"), list)
                                    and len(meta["data_offsets"]) == 2
                                    and any(
                                        tok in k
                                        for tok in ("attn", "q_proj", "k_proj", "v_proj", "o_proj", "down_proj", "w2")
                                    )
                                ):
                                    abs_off = data_start + int(meta["data_offsets"][0])
                                    if abs_off < st.st_size:
                                        fh.seek(abs_off)
                                        h.update(fh.read(64))
                        for off in (data_start, st.st_size // 2, max(0, st.st_size - 4096)):
                            if off < st.st_size:
                                fh.seek(off)
                                h.update(fh.read(4096))
            except OSError:
                continue
        return f"dir:{h.hexdigest()[:24]}"
    return f"ref:{path}"


def is_complete_checkpoint_dir(ckpt_dir: Path) -> bool:
    """True when `ckpt_dir` has its config, zero `.partial` files, and valid safetensors shards."""
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        return False
    if not ((ckpt_dir / "config.json").is_file() or (ckpt_dir / "params.json").is_file()):
        return False
    if any(ckpt_dir.glob("*.partial")):
        return False
    from .. import safetensors_io

    def _valid_shard(sf: Path) -> bool:
        if not sf.is_file():
            return False
        try:
            db, hdr = safetensors_io.read_safetensors_header(sf)
            expected_end = db
            for meta in hdr.values():
                offs = meta.get("data_offsets")
                if not offs or len(offs) != 2:
                    return False
                expected_end = max(expected_end, db + int(offs[1]))
            return sf.stat().st_size == expected_end
        except (OSError, KeyError, ValueError, TypeError, json.JSONDecodeError):
            return False

    idx = safetensors_io.find_index_file(ckpt_dir)
    if idx is not None:
        try:
            wmap = json.loads(idx.read_text(encoding="utf-8")).get("weight_map") or {}
        except (OSError, json.JSONDecodeError):
            return False
        shards = sorted(set(wmap.values()))
        return bool(shards) and all(_valid_shard(ckpt_dir / s) for s in shards)
    single = sorted(ckpt_dir.glob("*.safetensors"))
    return bool(single) and all(_valid_shard(sf) for sf in single)


def open_partial_append(path: Path):
    """Open a `.partial.jsonl` file for append, inserting a leading newline if an
    earlier crash left an unterminated trailing line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_nl = False
    if path.exists() and path.stat().st_size > 0:
        try:
            with path.open("rb") as rb:
                rb.seek(-1, 2)
                needs_nl = rb.read(1) != b"\n"
        except OSError:
            needs_nl = False
    fh = path.open("a", encoding="utf-8")
    if needs_nl:
        fh.write("\n")
        fh.flush()
    return fh
