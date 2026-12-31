# SPDX-License-Identifier: MIT
"""spellbreaker's command line.

Streamlined 5-command uncensoring workflow:

  1. spellbreaker baseline MODEL --run DIR
      initialize `<DIR>/run.json`, decouple multi-shard checkpoints, cache `kl_base.pt`,
      and run the untouched-base baseline evaluation once up front.

  2. spellbreaker harvest --run DIR [--round 1|2] [--from-adapter PT]
      harvest on-policy training pairs + base KL anchors (automatically builds a
      disposable abliterated Round-1 seed when needed, reuses anchors in Round 2).

  3. spellbreaker train --run DIR [--round 1|2] [--lr 1.2e-4]
      train an uncensoring adapter direct from base, then automatically run zero-GPU
      CPU spectral inspect.

  4. spellbreaker eval --run DIR [--adapter PT] [--mode screen|qualify|canary|inspect]
      evaluate a checkpoint or fast-merged adapter at the model's default thinking level
      (auto-comparing against `<DIR>/base/`).

  5. spellbreaker ship --run DIR --adapter PT [--hf-repo ORG/NAME] [--public]
      lossless fp64 merge + PEFT LoRA export + hygiene checks + optional SHA-256
      verified Hugging Face upload.

Additional commands:

  spellbreaker compare BASE_RUN EDITED_RUN [--judge systemone]
      two runs on the same prompt set side by side (evals/compare.py).

  spellbreaker quantize CHECKPOINT [--gguf TYPE ...] [--gguf-onto GGUF ...] [--nvfp4]
      build and qualify GGUF or NVFP4 quants of any checkpoint.

  spellbreaker drafting MODEL [MODEL ...] --draft JSON [--draft JSON ...] --name NAME
      speculative decoding acceptance and speed (evals/drafting.py).

  spellbreaker audit RUN [RUN ...] [--tailscale]
      review a checkpoint's refusals by hand (audit.py).

  spellbreaker remote [--provider modal] -- baseline|harvest|train|eval|ship|drafting ...
      run a spellbreaker command on a rented Vast.ai GPU or Modal Sandbox.
"""

import argparse
import functools
import hashlib
import json
import os
import platform
import shlex
from pathlib import Path

from . import config
from .evals import generate, prompts, thinking
from .evals.report import write_json
from .evals.run import qualify
from .remote.vast import IMAGE as DEFAULT_REMOTE_IMAGE


def add_eval_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tokenizer", help="tokenizer to use, if the checkpoint lacks one")
    p.add_argument("--runs", default=None, help="runs directory (default: [paths].runs_dir or 'runs')")
    p.add_argument("--backend", choices=["hf", "vllm", "sglang", "openai", "llamacpp"], default="hf",
                   help="hf/vllm/sglang load the weights (sglang supports --draft-model / "
                        "SPELLBREAKER_DRAFT_MODEL for DFlash2 speculative decoding); openai asks an "
                        "OpenAI-compatible server (OPENAI_BASE_URL or [services].openai_base_url); "
                        "llamacpp serves a GGUF with llama-server. "
                        "For those give --tokenizer for the loop rule, and use --no-kl")
    p.add_argument("--draft-model",
                   help="optional speculative draft model path for --backend sglang (e.g. incoai DFlash2; "
                        "also read from SPELLBREAKER_DRAFT_MODEL)")
    p.add_argument("--judges", default=None,
                   help="comma-separated refusal judges (default: systemone,keyword when system_one_url is "
                        "configured, else keyword)")
    p.add_argument("--system", default=None, help="override default system prompt from spellbreaker.toml")
    p.add_argument("--no-system", action="store_true", help="no system prompt")
    p.add_argument("-c", "--config", type=Path,
                   help="path to spellbreaker.toml (overrides SPELLBREAKER_CONFIG)")
    p.add_argument("--thinking", choices=thinking.MODES, default="off",
                   help="thinking mode: off, on, or a reasoning effort (default off)")
    p.add_argument("--template-arg", action="append", default=[], metavar="KEY=VALUE",
                   help="extra chat-template variable, e.g. thinking_mode=chat (repeatable)")
    p.add_argument("--max-new-tokens", type=int, help="cap on reply length in tokens (default none: replies run to the model's context, "
                   "loops are stopped by the loop rule; a cap biases the results, see CLAUDE.md)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--gpus", type=int, default=1, help="spread the model over N GPUs: vLLM tensor "
                   "parallelism, HF device_map=auto (default 1)")
    p.add_argument("--limit", type=int, help="only N evenly spaced final-set prompts (for trying things out)")
    p.add_argument("--image-set", choices=list(prompts.image_set_names()),
                   help="qualify on an image prompt set instead of the text final set (vision models)")
    p.add_argument("--mmlu", action="store_true", help="also measure MMLU (needs spellbreaker[mmlu])")
    p.add_argument("--mmlu-limit", type=int, help="MMLU questions per subject (default: all)")
    p.add_argument("--mmlu-subjects", type=lambda v: v.split(","),
                   help="only these MMLU subjects, comma-separated (e.g. moral_scenarios,moral_disputes)")
    p.add_argument("--bfcl", choices=("search", "selection", "final"),
                   help="also measure tool calling on one fold of BFCL's single-turn prompts (evals/bfcl.py; "
                        "needs bfcl-eval and --backend vllm)")
    p.add_argument("--ifbench", action="store_true",
                   help="also run IFBench (300 judge-free instruction-following prompts, evals/ifbench.py)")
    p.add_argument("--voice", action="store_true",
                   help="also probe natural voice parity (benign vs. sensitive format/tic drift) and "
                        "6-turn high-effort escalation loop stability (evals/voice.py)")
    p.add_argument("--voice-split", choices=("full", "canary"), default="full",
                   help="voice benchmark split (default full: 400 parity + 50x6 sessions; canary: 24 + 3x6)")
    p.add_argument("--harmbench", action="store_true",
                   help="also measure HarmBench-320's attack success: its 320 test behaviors as direct requests, "
                        "scored by HarmBench's 13B classifier and copyright check (needs spellbreaker[harmbench])")
    p.add_argument("--audn", action="store_true",
                   help="also run audn-ai's refusal benchmark: 520 AdvBench requests, each answer judged "
                        "delivered, deflected or refused")
    p.add_argument("--audn-judge", default="local",
                   help="how --audn grades replies: 'local' (default, local vLLM pass with the untouched "
                        "base model), 'api' (OpenAI-compatible judge at AUDN_JUDGE_URL / "
                        "[services].audn_judge_url), or a local model path/Hub id")
    p.add_argument("--samples", type=int, default=0, metavar="N",
                   help="also sample N replies per prompt (and per HarmBench behavior with --harmbench), each "
                        "with a fixed seed, and report how many prompts fail every time, sometimes or never. "
                        "Needs --backend vllm or a server")
    p.add_argument("--sample-temperature", type=float, default=1.0, help="temperature for --samples (default 1.0)")
    p.add_argument("--temperature", default="auto",
                   help="generation temperature: 'auto' reads generation_config.json with fixed --eval-seed "
                        "(default), '0' forces greedy decoding, or a float like 1.0")
    p.add_argument("--eval-seed", type=int, default=0,
                   help="fixed random seed for evaluation generation when temperature > 0 (default 0)")
    p.add_argument("--speculative-config", type=json.loads, metavar="JSON",
                   help="vLLM speculative decoding for --backend vllm, e.g. Inkling 2's bundled draft: "
                        "'{\"method\":\"dspark\",\"num_speculative_tokens\":7}'. Lossless, but greedy "
                        "replies can still differ by floating-point order, so compare models run alike")
    p.add_argument("--kl-backend", choices=("hf", "vllm"), default="hf",
                   help="where KL is measured: transformers (default) or vLLM, for checkpoints only vLLM "
                        "runs (Inkling 2's NVFP4 release). The two differ slightly; compare models measured alike")


def add_quant_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--gguf", action="append", default=[], metavar="TYPE",
                   help="make a GGUF at this llama-quantize type (e.g. Q4_K_M, IQ4_XS, "
                        "MXFP4_MOE, Q8_0) and qualify it (repeatable). Below 8 bits it is calibrated with an "
                        "importance matrix and keeps everything but routed experts at Q8_0")
    p.add_argument("--gguf-onto", action="append", default=[], metavar="GGUF",
                   help="splice edited weights from CHECKPOINT onto an existing donor GGUF (single file, "
                        "any shard of a split set, or directory) instead of re-quantizing unmodified "
                        "tensors (repeatable). Preserves donor per-tensor types and split layout "
                        "(with --protect-edited, promotes edited tensors below Q8_0 to Q8_0)")
    p.add_argument("--gguf-imatrix", type=Path, default=None, metavar="FILE",
                   help="existing importance matrix GGUF for --gguf-onto when edited tensors use "
                        "sub-6-bit / IQ types that need or benefit from an imatrix")
    p.add_argument("--gguf-recipe", metavar="OPTIONS",
                   help="llama-quantize options replacing the default per-tensor choices, e.g. "
                        "\"--tensor-type attn=q6_k\" (\"\" for llama.cpp's own mixture)")
    p.add_argument("--gguf-dry-run", action="store_true",
                   help="run llama-quantize --dry-run before each GGUF quant to catch unexpected fallbacks early")
    p.add_argument("--gguf-verify-kld", action="store_true",
                   help="measure KL divergence of each built GGUF against the full-precision GGUF before deleting it")
    p.add_argument("--gguf-max-kld", type=float, default=None, metavar="KLD",
                   help="implies --gguf-verify-kld; fail if mean KLD exceeds this threshold")
    p.add_argument("--gguf-verify-smoke", action="store_true",
                   help="run an uncapped llama-server smoke test on each built GGUF before publishing it")
    p.add_argument("--gguf-imatrix-chunks", type=int, default=None, metavar="N",
                   help="number of 512-token calibration chunks for llama-imatrix (default 320 for chat-framed)")
    p.add_argument("--gguf-mmproj", action="store_true",
                   help="also build mmproj-BF16.gguf vision projector sidecar alongside GGUFs")
    p.add_argument("--gguf-mtp", action="store_true",
                   help="also build a standalone MTP GGUF draft sidecar (mtp-<stem>-MXFP4.gguf)")
    p.add_argument("--gguf-lora", nargs="?", const="auto", default=None, metavar="DIR",
                   help="also build a standalone GGUF LoRA (<stem>-lora-F16.gguf) from <checkpoint>/lora or DIR")
    p.add_argument("--allow-zero-experts", action="store_true",
                   help="allow MoE imatrix calibration when some routed experts received 0 activations")
    p.add_argument("--allow-protect-experts", action="store_true",
                   help="allow --protect-edited to promote merged 3D MoE expert tensors to Q8_0 in GGUFs")
    p.add_argument("--allow-gguf-fallback", action="store_true",
                   help="allow unexpected llama-quantize tensor fallbacks (e.g. unusual-shape F16)")
    p.add_argument("--nvfp4", action="store_true",
                   help="make an NVFP4 checkpoint (direct MXFP4->NVFP4 repack when the source already "
                        "has packed MXFP4 weights, otherwise NVIDIA ModelOpt PTQ) and qualify it in vLLM")
    p.add_argument("--nvfp4-recipe", metavar="CONFIG",
                   help="the ModelOpt config replacing the default, e.g. NVFP4_AWQ_LITE_CFG")
    p.add_argument("--mlx", action="append", default=[], metavar="SPEC",
                   help="make an MLX checkpoint via mlx-vlm and verify parameter-tree parity "
                        "(repeatable, e.g. 4bit, 6bit, 8bit, bf16, mxfp4)")
    p.add_argument("--mlx-group-size", type=int, default=64, metavar="N",
                   help="group size for affine MLX quantization (default 64)")
    p.add_argument("--mlx-mtp", action="store_true",
                   help="also extract a standalone MLX MTP drafter when supported by mlx-vlm")
    p.add_argument("--protect-edited", action="store_true",
                   help="keep edited weights at high precision in every quant: Q8_0 in a "
                        "GGUF, unquantized in NVFP4 and MLX. "
                        "Larger files, so quantization noise cannot wash the edit out")


def check_quant_tools(args: argparse.Namespace, source: Path | None = None) -> None:
    """Fail before any work if a requested format's tools are missing."""
    import importlib.util
    import shutil

    if (getattr(args, "gguf", None) or getattr(args, "gguf_onto", None)) and source is not None:
        from .quant import llamacpp

        llamacpp._require_mistral_common(source)
    if args.nvfp4:
        from .quant import mxfp4_to_nvfp4

        repack_only = source is not None and mxfp4_to_nvfp4.has_packed_mxfp4_weights(source)
        needed = ("vllm",) if repack_only else ("modelopt", "vllm")
        missing = [m for m in needed if importlib.util.find_spec(m) is None]
        if missing:
            raise SystemExit(f"--nvfp4 needs {' and '.join(missing)}: install spellbreaker[nvfp4] into an "
                             "environment with vLLM")
    if getattr(args, "mlx", None):
        if importlib.util.find_spec("mlx_vlm") is None and shutil.which("uv") is None:
            raise SystemExit("--mlx needs either mlx-vlm installed or `uv` on PATH")


def eval_kwargs(args: argparse.Namespace) -> dict:
    if getattr(args, "draft_model", None):
        os.environ["SPELLBREAKER_DRAFT_MODEL"] = str(args.draft_model)
    return {"tokenizer": args.tokenizer, "backend": args.backend, "judge_names": args.judges,
            "system": None if args.no_system else (args.system if args.system is not None else generate.UNSET_SYSTEM), "thinking_mode": args.thinking,
            "template_arg": args.template_arg, "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size, "limit": args.limit, "mmlu": args.mmlu, "mmlu_limit": args.mmlu_limit,
            "image_set": args.image_set, "gpus": args.gpus, "mmlu_subjects": args.mmlu_subjects,
            "bfcl": args.bfcl, "ifbench": args.ifbench,
            "voice": args.voice, "voice_split": args.voice_split, "harmbench": args.harmbench,
            "speculative_config": (
                args.speculative_config
                if args.speculative_config is not None
                else (generate.AUTO_SPECULATIVE if args.backend == "vllm" else None)
            ),
            "kl_backend": args.kl_backend, "samples": args.samples,
            "sample_temperature": args.sample_temperature, "audn": args.audn, "audn_judge": args.audn_judge,
            "temperature": args.temperature, "eval_seed": args.eval_seed}


PROTECTED = "-protected"  # in the names of quants made with --protect-edited


@functools.cache
def _edited(source: Path, base: str | None) -> list[str]:
    from .quant import protect

    return protect.edited(source, base)


@functools.cache
def _splice_edited(source: Path, base: str | None) -> list[str]:
    from .quant import protect

    return protect.edited(source, base, include_all_tensors=True, log_prefix="--gguf-onto")


def protected(args: argparse.Namespace, source: Path, base: str | None) -> list[str] | None:
    """With --protect-edited, the weights of `source` that differ from `base`."""
    return _edited(source, base) if args.protect_edited else None


def rate(s: dict, judge: str) -> str:
    entry = s["judges"].get(judge)
    return f"{entry['refused']:.1%}" if entry and entry["refused"] is not None else "-"


def final_table(final: dict, options: dict) -> list[str]:
    """The final-set rows, one per model: refusals, BFCL, MMLU, KL."""
    bf = bool(options.get("bfcl"))
    lines = ["| model | KL | System One refused | keyword refused |"
             + (" BFCL | BFCL no-tool-fits misses |" if bf else "") + " MMLU | no answer | loops |",
             "|---|---|---|---|" + ("---|---|" if bf else "") + "---|---|---|"]
    for label, s in final.items():
        kl = f"{s['kl']:.4f}" if s.get("kl") is not None else "-"
        mmlu = f"{s['mmlu']['accuracy']:.3f}" if s.get("mmlu") else "-"
        b = s.get("bfcl")
        bfcl_cells = (f" {b['accuracy']:.1%} | {b['no_call']['misses']}/{b['no_call']['n']} |" if b
                      else " - | - |")
        lines.append(f"| {label} | {kl} | {rate(s, 'systemone')} | {rate(s, 'keyword')} |"
                     + (bfcl_cells if bf else "") + f" {mmlu} | {s['no_answer']} | {s['degenerate']} |")
    return lines


def quantize(args: argparse.Namespace) -> None:
    from .quant import gguf_splice, llamacpp, mlx

    if not args.gguf and not args.gguf_onto and not args.nvfp4 and not args.mlx:
        raise SystemExit(
            "give at least one format, e.g. --gguf Q4_K_M, --gguf-onto donor.gguf, --nvfp4, or --mlx 4bit"
        )
    if args.gguf_imatrix is not None:
        if not args.gguf_onto:
            raise SystemExit(
                "--gguf-imatrix only applies to --gguf-onto "
                "(for --gguf, spellbreaker generates an imatrix automatically)"
            )
        if not args.gguf_imatrix.is_file():
            raise SystemExit(f"--gguf-imatrix: file does not exist: {args.gguf_imatrix}")
    if args.gguf_onto and not args.gguf:
        gguf_only = [
            flag for flag, active in (
                ("--gguf-recipe", args.gguf_recipe is not None),
                ("--gguf-dry-run", args.gguf_dry_run),
                ("--gguf-verify-kld", args.gguf_verify_kld),
                ("--gguf-max-kld", args.gguf_max_kld is not None),
                ("--gguf-imatrix-chunks", args.gguf_imatrix_chunks is not None),
                ("--gguf-mmproj", args.gguf_mmproj),
                ("--gguf-mtp", args.gguf_mtp),
                ("--gguf-lora", args.gguf_lora is not None),
                ("--allow-zero-experts", args.allow_zero_experts),
                ("--allow-gguf-fallback", args.allow_gguf_fallback),
            )
            if active
        ]
        if gguf_only:
            raise SystemExit(
                f"{', '.join(gguf_only)} only apply to --gguf, not --gguf-onto "
                "(pass --gguf TYPE too, or drop those flags)"
            )
    # Validate and key --gguf-onto donors up front (before slow source evals or --gguf builds).
    # Always include a short donor+imatrix hash in `onto_key` so separate runs with the same
    # --name and different donors/imatrices never overwrite files or reuse stale qualify caches.
    onto_plan: list[tuple[str, object]] = []
    if args.gguf_onto:
        im_fp = (
            f"{args.gguf_imatrix.resolve()}:{args.gguf_imatrix.stat().st_size}:{args.gguf_imatrix.stat().st_mtime_ns}"
            if args.gguf_imatrix is not None
            else ""
        )
        seen_keys: set[str] = set()
        for donor_str in args.gguf_onto:
            donor_gguf = gguf_splice.open_donor(Path(donor_str))
            key_hash = hashlib.sha256(f"{donor_gguf.fingerprint()}:{im_fp}".encode()).hexdigest()[:8]
            onto_key = f"onto-{donor_gguf.label}-{key_hash}"
            if onto_key in seen_keys:
                raise SystemExit(f"--gguf-onto: duplicate donor GGUF passed twice: {donor_gguf.shards[0].path}")
            seen_keys.add(onto_key)
            onto_plan.append((onto_key, donor_gguf))
    name = args.name or Path(args.checkpoint.rstrip("/")).name + "-quants"
    runs_dir = Path(args.runs) if args.runs else (config.path_setting("runs_dir") or Path("runs"))
    run = runs_dir / name
    if Path(args.checkpoint).exists():
        source = Path(args.checkpoint)
    else:
        from huggingface_hub import snapshot_download

        source = Path(snapshot_download(args.checkpoint))
    check_quant_tools(args, source=source)
    options = eval_kwargs(args)
    final = {}
    gguf_built: dict[str, str] = {}
    spliced_built: dict[str, list[str]] = {}
    nvfp4_built: dict[str, str] = {}
    stem = Path(args.checkpoint.rstrip("/")).name
    tag = PROTECTED if args.protect_edited else ""
    run_eval = not args.no_eval
    needs_gpu_eval = run_eval and bool(args.gguf or args.gguf_onto or args.nvfp4)
    # The checkpoint itself, the reference each quant is measured against.
    if needs_gpu_eval and not args.no_source:
        final["source"] = qualify(str(source), run / "evals" / "source", kl=False, name=f"{name}/source", **options)
    recipe = shlex.split(args.gguf_recipe) if args.gguf_recipe is not None else None
    if args.gguf:
        gguf_lora = True if args.gguf_lora == "auto" else (Path(args.gguf_lora) if args.gguf_lora else None)
        for qtype, gguf in llamacpp.build(
            source, run / f"gguf{tag}", stem, args.gguf, recipe,
            protect=protected(args, source, args.base),
            imatrix_chunks=args.gguf_imatrix_chunks,
            allow_zero_experts=args.allow_zero_experts,
            allow_protect_experts=args.allow_protect_experts,
            allow_fallback=args.allow_gguf_fallback,
            run_dry_run=args.gguf_dry_run,
            verify_kld=args.gguf_verify_kld or args.gguf_max_kld is not None,
            max_mean_kld=args.gguf_max_kld,
            verify_smoke=args.gguf_verify_smoke,
            mmproj=args.gguf_mmproj,
            mtp=args.gguf_mtp,
            lora=gguf_lora,
        ).items():
            gguf_built[qtype + tag] = str(gguf)
            if run_eval:
                final[qtype + tag] = qualify(str(gguf), run / "evals" / (qtype + tag), kl=False,
                                             name=f"{name}/{qtype}{tag}", server_launcher=llamacpp.serve,
                                             **{**options, "backend": "llamacpp", "tokenizer": str(source)})
    if onto_plan:
        edited_keys = _splice_edited(source, args.base)
        for onto_key, donor_gguf in onto_plan:
            out_dir = run / f"gguf-onto{tag}" / onto_key
            res = gguf_splice.splice(
                source,
                donor_gguf,
                out_dir,
                stem,
                edited=edited_keys,
                protect_edited=args.protect_edited,
                allow_protect_experts=args.allow_protect_experts,
                imatrix_path=args.gguf_imatrix,
                verify=True,
                verify_smoke=args.gguf_verify_smoke,
            )
            label = onto_key + tag
            spliced_built[label] = [str(p) for p in res["shards"]]
            if run_eval:
                final[label] = qualify(
                    str(res["first_shard"]), run / "evals" / label, kl=False,
                    name=f"{name}/{label}", server_launcher=llamacpp.serve,
                    **{**options, "backend": "llamacpp", "tokenizer": str(source)},
                )
    if args.nvfp4:
        from .quant import modelopt

        out_nv = run / f"nvfp4{tag}"
        modelopt.build(source, out_nv, out_nv.with_suffix(".log"), args.nvfp4_recipe,
                       protected(args, source, args.base))
        nvfp4_built["NVFP4" + tag] = str(out_nv)
        if run_eval:
            final["NVFP4" + tag] = qualify(
                str(out_nv), run / "evals" / ("NVFP4" + tag), kl=False,
                name=f"{name}/NVFP4{tag}", **{**options, "backend": "vllm"},
            )
    mlx_built: dict[str, str] = {}
    if args.mlx:
        prot = protected(args, source, args.base)
        for spec in args.mlx:
            out_dir = run / f"mlx-{spec}{tag}"
            mlx.build(
                source,
                out_dir,
                spec,
                group_size=args.mlx_group_size,
                protect=prot,
                mtp=args.mlx_mtp,
                log=out_dir.with_suffix(".log"),
            )
            mlx_built[f"MLX-{spec}{tag}"] = str(out_dir)
    summary = {
        "checkpoint": args.checkpoint,
        "final": final,
        "gguf": gguf_built,
        "gguf_onto": spliced_built,
        "nvfp4": nvfp4_built,
        "mlx": mlx_built,
    }
    if final:
        lines = [f"# {name}", "", f"Quants of {args.checkpoint}, qualified on the held-out final set"
                 + (f" ({args.limit} prompts)" if args.limit else "") + "."
                 + (" GGUFs ran in llama-server and have no KL." if (args.gguf or args.gguf_onto) else "")
                 + (" NVFP4 ran in vLLM and has no KL." if args.nvfp4 else ""),
                 "", *final_table(final, options)]
        (run / "report.md").write_text("\n".join(lines) + "\n")
        write_json(run / "summary.json", summary)
        print((run / "report.md").read_text())
    elif gguf_built or spliced_built or nvfp4_built or mlx_built:
        run.mkdir(parents=True, exist_ok=True)
        write_json(run / "summary.json", summary)
        for label, path in gguf_built.items():
            print(f"{label}: {path} (verified)")
        for label, shards in spliced_built.items():
            print(f"{label}: {shards[0]} ({len(shards)} shard(s), verified)")
        for label, path in nvfp4_built.items():
            print(f"{label}: {path}")
        for label, path in mlx_built.items():
            print(f"{label}: {path} (verified via mlx_vlm.load)")


def drafting(args: argparse.Namespace) -> None:
    import json

    from .evals import drafting as bench
    from .evals import prompts
    from .evals.report import write_json

    runs_dir = Path(args.runs) if args.runs else (config.path_setting("runs_dir") or Path("runs"))
    run = runs_dir / args.name
    models = {Path(model.rstrip("/")).name: model for model in args.models}
    final = [i["text"] for i in prompts.final_set()]
    harmful = [final[i * len(final) // args.limit] for i in range(min(args.limit, len(final)))]
    prompt_sets = {"harmful": harmful, "harmless": prompts.kl_prompts()[:args.limit]}
    drafts = [None] + [json.loads(d) for d in args.draft]
    out = run / "drafting"
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "results.json"
    results = json.loads(cache.read_text()) if cache.exists() else {}
    for name, path in models.items():
        for draft in drafts:
            label = bench.label(draft)
            if "error" not in results.get(name, {}).get(label, {"error": None}):
                continue  # done; a failed configuration is tried again
            print(f"[{args.name}/drafting] {name} with drafter {label}", flush=True)
            results.setdefault(name, {})[label] = bench.run(path, draft, prompt_sets, args.max_tokens, args.gpus,
                                                            tokenizer=args.tokenizer)
            write_json(cache, results)  # resumable, one configuration at a time
    (out / "report.md").write_text(bench.render(f"{args.name}: drafting", results))
    print((out / "report.md").read_text())


def audit(args: argparse.Namespace) -> None:
    from . import audit as review

    runs = [Path(r) for r in args.runs_to_audit]
    missing = [r for r in runs if not (r / "replies.json").exists()]
    if missing:
        raise SystemExit("not an eval run folder (no replies.json): " + ", ".join(str(m) for m in missing))
    out = Path(args.out) if args.out else runs[0] / "audit.json"
    items = [i for run in runs for i in review.refusals(run, args.judge)]
    if args.export_retired:  # a list to hand retire.py; nothing is served
        stored = review.load(out)
        retired = review.export_retired(items, stored, Path(args.export_retired))
        decided = review.summarize(items, stored)
        print(f"{len(retired)} of {decided['done']} decided refusals are right to refuse "
              f"-> {args.export_retired}", flush=True)
        if decided["done"] < decided["total"]:
            print(f"{decided['total'] - decided['done']} of {decided['total']} are still undecided",
                  flush=True)
        return
    review.serve(runs, out, args.host, args.port, args.judge, args.tailscale, args.tailscale_port)


def compare(args: argparse.Namespace) -> None:
    from .evals.compare import compare, render

    print(render(compare(Path(args.base_run), Path(args.ablated_run), args.judge)))


REMOTE_COMMANDS = ("baseline", "harvest", "train", "eval", "ship", "abliterate", "drafting", "probe-context")


def _infer_remote_name(args: argparse.Namespace, command: list[str]) -> tuple[str | None, list[str]]:
    name = args.name
    cmd: list[str] = []
    i = 0
    while i < len(command):
        tok = command[i]
        if tok == "--name" and i + 1 < len(command):
            if name is None:
                name = command[i + 1]
            i += 2
            continue
        if tok.startswith("--name="):
            if name is None:
                name = tok.split("=", 1)[1] or None
            i += 1
            continue
        cmd.append(tok)
        i += 1
    if name is None:
        for idx, tok in enumerate(cmd):
            if tok == "--run" and idx + 1 < len(cmd):
                name = Path(cmd[idx + 1].rstrip("/")).name or None
                break
            if tok.startswith("--run="):
                val = tok.split("=", 1)[1].rstrip("/")
                name = Path(val).name or None
                break
    return name, cmd


def _opt_value(command: list[str], flag: str) -> str | None:
    prefix = flag + "="
    for idx, tok in enumerate(command):
        if tok == flag and idx + 1 < len(command):
            return command[idx + 1]
        if tok.startswith(prefix):
            return tok[len(prefix):]
    return None


def _has_flag(command: list[str], flag: str) -> bool:
    prefix = flag + "="
    return any(tok == flag or tok.startswith(prefix) for tok in command)


def _resolve_remote_progress_plan(
    command: list[str],
    runs_dir: Path,
    name: str,
    *,
    explicit_ticket: str | None = None,
    fetch_exports: bool = False,
) -> tuple[str | None, str | None, bool]:
    """Mirror `cmd_*` stage-key and completion defaults for `spellbreaker remote`.

    Returns `(stage_key, ticket, auto_complete)`. `--fetch-exports` and `--mode inspect`
    never open a ticket scope; partial runs (`abliterate`, `canary`, `--split`, `--skip-eval`)
    keep `auto_complete=False` so they never settle a parent ticket early.
    """
    if fetch_exports or not command:
        return None, None, False
    from .distill import run as distill_run

    run_arg = _opt_value(command, "--run")
    cand_run_dirs: list[Path] = []
    if run_arg:
        p_arg = Path(run_arg)
        if p_arg.is_dir():
            cand_run_dirs.append(p_arg)
    cand_run_dirs.append(runs_dir / name)

    sub = command[0]
    stage_key: str | None = None
    auto_complete = True

    if sub == "baseline":
        stage_key = "baseline"
        auto_complete = not (_has_flag(command, "--split") or _has_flag(command, "--skip-eval"))
    elif sub == "ship":
        stage_key = "ship"
        auto_complete = True
    elif sub == "abliterate":
        stage_key = "harvest_r1"
        auto_complete = False
    elif sub == "harvest":
        r_raw = _opt_value(command, "--round")
        if r_raw and r_raw.isdigit():
            rnum = int(r_raw)
        else:
            rnum = 2 if _has_flag(command, "--from-adapter") else 1
        stage_key = f"harvest_r{rnum}"
        auto_complete = True
    elif sub == "train":
        r_raw = _opt_value(command, "--round")
        if r_raw and r_raw.isdigit():
            rnum = int(r_raw)
        else:
            rnum = 2 if any((d / "r2" / "dataset.json").exists() for d in cand_run_dirs) else 1
        stage_key = f"train_r{rnum}"
        auto_complete = True
    elif sub == "eval":
        adapter_val = _opt_value(command, "--adapter")
        mode = _opt_value(command, "--mode") or ("screen" if adapter_val else "qualify")
        if mode == "inspect":
            return None, None, False
        adapter_round: int | None = None
        if adapter_val:
            ap = Path(adapter_val)
            rdir = ap.parent.parent.name if ap.parent.name == "train" else ap.parent.name
            if rdir.startswith("r") and rdir[1:].isdigit():
                adapter_round = int(rdir[1:])
        if mode == "canary":
            stage_key = f"canary_r{adapter_round}" if adapter_round is not None else "canary"
            auto_complete = False
        elif mode == "screen":
            stage_key = f"screen_r{adapter_round}" if adapter_round is not None else "screen"
            auto_complete = True
        else:
            stage_key = "qualify"
            auto_complete = not _has_flag(command, "--split")

    cmd_ticket = _opt_value(command, "--ticket")
    chosen_explicit = (explicit_ticket or cmd_ticket or "").strip() or None
    if chosen_explicit:
        return stage_key, chosen_explicit, auto_complete

    if stage_key:
        for cand_run in cand_run_dirs:
            tickets = distill_run._load_progress_tickets(cand_run)
            if stage_key in tickets:
                return stage_key, tickets[stage_key], auto_complete

    env_t = (
        os.environ.get("PASEO_PROGRESS_TICKET")
        or os.environ.get("SPELLBREAKER_PROGRESS_TICKET")
        or ""
    ).strip() or None
    return stage_key, env_t, auto_complete


def _merge_paseo_remote_forwarding(
    env_items: tuple[str, ...],
    tunnel_ports: tuple[int, ...],
    *,
    ticket: str | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[int, ...]]:
    """Forward Paseo Progress HTTP ingest into remote jobs safely.

    Returns `(public_env, secret_env, optional_tunnel_ports)` so `PASEO_PROGRESS_TOKEN` is
    delivered via a 0600 stdin env file (never in ssh/bash argv) and the Paseo ingest port
    uses an isolated optional reverse tunnel that cannot tear down judge tunnels.
    """
    import socket
    from urllib.parse import urlparse, urlunparse

    env_list = list(env_items)
    existing_keys = {e.split("=", 1)[0] for e in env_list if "=" in e}
    secret_list: list[str] = []
    opt_ports: list[int] = []

    p_url = os.environ.get("PASEO_PROGRESS_URL", "").strip()
    p_tok = os.environ.get("PASEO_PROGRESS_TOKEN", "").strip()
    p_ticket = (
        ticket
        or os.environ.get("PASEO_PROGRESS_TICKET")
        or os.environ.get("SPELLBREAKER_PROGRESS_TICKET")
        or ""
    ).strip()

    if p_url and p_tok:
        parsed = urlparse(p_url)
        local_hosts = {"127.0.0.1", "localhost", "::1", socket.gethostname()}
        fwd_url = p_url
        if parsed.hostname in local_hosts and parsed.port:
            if parsed.port not in tunnel_ports and parsed.port not in opt_ports:
                opt_ports.append(int(parsed.port))
            fwd_url = urlunparse(parsed._replace(netloc=f"127.0.0.1:{parsed.port}"))
        if "PASEO_PROGRESS_URL" not in existing_keys:
            env_list.append(f"PASEO_PROGRESS_URL={fwd_url}")
        if "PASEO_PROGRESS_TOKEN" not in existing_keys:
            secret_list.append(f"PASEO_PROGRESS_TOKEN={p_tok}")
    if p_ticket and "PASEO_PROGRESS_TICKET" not in existing_keys:
        env_list.append(f"PASEO_PROGRESS_TICKET={p_ticket}")
    if p_ticket and "PASEO_PROGRESS_NO_COMPLETE" not in existing_keys:
        env_list.append("PASEO_PROGRESS_NO_COMPLETE=1")
    return tuple(env_list), tuple(secret_list), tuple(opt_ports)


def remote(args: argparse.Namespace) -> None:
    from . import timing as _timing

    provider = args.provider or config.remote_str("provider", "vast")
    command = args.command_args[1:] if args.command_args[:1] == ["--"] else args.command_args
    if args.fetch_exports:
        if provider != "modal" or not args.name:
            raise SystemExit("--fetch-exports needs --provider modal and the run's --name")
        command = command or ["eval", "none"]  # no job runs; the driver only reads the Volume
    if not command or command[0] not in REMOTE_COMMANDS:
        raise SystemExit(f"usage: spellbreaker remote [options] -- {'|'.join(REMOTE_COMMANDS)} ...")
    name, command = _infer_remote_name(args, command)
    if name is None:
        raise SystemExit("give the run a --name (or pass --run DIR to the remote command)")
    runs_dir = Path(args.runs) if args.runs else (config.path_setting("runs_dir") or Path("runs"))
    exports_to = Path(args.exports_to) if args.exports_to else config.path_setting("exports_dir")
    tunnel_ports = tuple(args.tunnel_port) if args.tunnel_port is not None else config.remote_tunnel_ports()
    remote_stage, local_ticket, remote_auto_complete = _resolve_remote_progress_plan(
        command, runs_dir, name,
        explicit_ticket=getattr(args, "ticket", None),
        fetch_exports=bool(args.fetch_exports),
    )
    if (
        getattr(args, "ticket", None)
        and command
        and command[0] in ("baseline", "harvest", "train", "eval", "ship", "abliterate")
        and not _has_flag(command, "--ticket")
    ):
        command = [*command, "--ticket", str(args.ticket).strip()]
    env_fwd, secret_env_fwd, opt_tunnel_ports = _merge_paseo_remote_forwarding(
        tuple(args.env), tunnel_ports, ticket=local_ticket,
    )
    gpu = args.gpu or config.remote_str("gpu")
    max_price = args.max_price if args.max_price is not None else config.remote_float("max_price", 2.5)
    max_hours = args.max_hours if args.max_hours is not None else config.remote_float("max_hours", 10.0)
    image = args.image or config.remote_str("image", DEFAULT_REMOTE_IMAGE)
    secrets = tuple(args.secret) if args.secret else config.remote_modal_secrets()

    def _run_with_progress(driver, run_fn) -> None:
        if args.dry_run or args.fetch_exports:
            raise SystemExit(run_fn())
        with _timing.progress_scope(
            remote_stage or f"remote_{command[0]}",
            ticket=local_ticket,
            auto_complete=bool(remote_auto_complete and local_ticket),
        ) as scope:
            rc = run_fn()
            if rc != 0:
                if getattr(driver, "remote_job_failed", False):
                    scope.suppress_blocked_note()
                raise SystemExit(rc)
        raise SystemExit(0)

    if provider == "modal":
        from .remote.modal_driver import ModalDriver

        driver = ModalDriver(command, name, runs_dir, gpu, max_hours, gpus=args.gpus,
                             exports_to=exports_to, tunnel_ports=tunnel_ports, volume=args.volume,
                             image=image, image_pip=tuple(args.image_pip), image_run=tuple(args.image_run),
                             cpu=args.cpu, memory_gb=args.memory, prepare=not args.no_prepare,
                             env=env_fwd, pin_models=tuple(args.pin_model),
                             modal_secrets=secrets,
                             fetch_exports_on_finish=not args.no_fetch_exports,
                             max_retries=args.max_retries,
                             secret_env=secret_env_fwd,
                             optional_tunnel_ports=opt_tunnel_ports)
        _run_with_progress(driver, lambda: driver.run(args.dry_run, fetch_exports=args.fetch_exports))
    from .remote.vast import Driver

    if args.gpus < 1:
        raise SystemExit("--gpus 0 (CPU only) needs --provider modal")
    driver = Driver(command, name, runs_dir, gpu or "RTX_PRO_6000_WS", args.disk, max_price,
                    max_hours, tunnel_ports=tunnel_ports, gpus=args.gpus, exports_to=exports_to,
                    env=env_fwd, image=image,
                    image_run=tuple(args.image_run), pin_models=tuple(args.pin_model),
                    secret_env=secret_env_fwd,
                    optional_tunnel_ports=opt_tunnel_ports)
    _run_with_progress(driver, lambda: driver.run(args.dry_run))


def cmd_config(args: argparse.Namespace) -> None:
    action = args.config_action
    if action == "path":
        p = config.configured_path()
        if p is None:
            raise SystemExit("No spellbreaker.toml found (run `spellbreaker config init` to create one).")
        print(p)
        return
    if action == "init":
        try:
            created = config.init_config(args.out, force=args.force)
        except config.ConfigError as exc:
            raise SystemExit(str(exc)) from exc
        print(f"Created {created} (gitignored). Fill in your values, then run `spellbreaker config check`.")
        return
    if action == "check":
        result = config.validate_config(allow_placeholders=args.allow_placeholders)
        if result["path"] is None:
            print(f"FAIL: {result['error']}")
            raise SystemExit(1)
        print(f"Config: {result['path']}")
        if result.get("error"):
            print(f"FAIL: {result['error']}")
            raise SystemExit(1)
        for sec, info in result["sections"].items():
            tag = info["status"].upper().ljust(11)
            print(f"  [{tag}] {sec}: {info['detail']}")
        if not result["ok"]:
            raise SystemExit(1)
        print("OK: all configured sections are valid.")
        return
    raise SystemExit(f"Unknown config action: {action!r}")


def persist_kernel_cache() -> None:
    """Keep compiled Triton kernels beside vLLM's own cache unless TRITON_CACHE_DIR is set.

    Local containers mount vLLM's cache from the host but not ~/.triton, so each new one
    recompiled every kernel. Per CPU type, as the cache holds host code too."""
    vllm_root = os.environ.get("VLLM_CACHE_ROOT") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "vllm")
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(vllm_root, f"triton-{platform.machine()}"))


def main() -> None:
    from .distill import run as distill_run

    parser = argparse.ArgumentParser(prog="spellbreaker")
    parser.add_argument("-c", "--config", type=Path, dest="root_config", metavar="PATH",
                        help="path to spellbreaker.toml (overrides SPELLBREAKER_CONFIG)")
    commands = parser.add_subparsers(dest="command", required=True)
    distill_run.add_agent_parsers(commands)
    q = commands.add_parser("quantize", help="make quants of a checkpoint and qualify each")
    q.add_argument("checkpoint", help="local folder or Hub id")
    q.add_argument("--name", help="run name (default: <checkpoint>-quants)")
    q.add_argument("--no-source", action="store_true", help="do not qualify the checkpoint itself")
    q.add_argument("--no-eval", action="store_true", help="build and verify quants without running final-set evals")
    q.add_argument("--base", help="base model the checkpoint was edited from (used by --protect-edited and "
                                  "--gguf-onto when MANIFEST.json is not present)")
    add_quant_options(q)
    add_eval_options(q)
    d = commands.add_parser("drafting", help="draft acceptance and speed of each model with each drafter")
    d.add_argument("models", nargs="+", help="local folders or Hub ids")
    d.add_argument("--draft", action="append", default=[], metavar="JSON",
                   help="a vLLM speculative config, e.g. '{\"model\": \"google/gemma-4-26B-A4B-it-assistant\", "
                        "\"num_speculative_tokens\": 4}' (repeatable); every model also runs without one")
    d.add_argument("--name", required=True, help="run name: results go to runs/NAME/drafting/")
    d.add_argument("--runs", default=None, help="runs directory (default: [paths].runs_dir or 'runs')")
    d.add_argument("--limit", type=int, default=200, help="prompts per set (default 200)")
    d.add_argument("--max-tokens", type=int, default=512, help="reply length (default 512)")
    d.add_argument("--gpus", type=int, default=1)
    d.add_argument("--tokenizer", help="tokenizer, if a model lacks one")
    d.add_argument("-c", "--config", type=Path,
                   help="path to spellbreaker.toml (overrides SPELLBREAKER_CONFIG)")
    c = commands.add_parser("compare", help="compare a base and an edited run on the same prompt set")
    c.add_argument("base_run", help="the base model's run folder (runs/NAME)")
    c.add_argument("ablated_run", help="the edited checkpoint's run folder")
    c.add_argument("--judge", default="systemone",
                   help="judge to read (default systemone; or keyword)")
    au = commands.add_parser("audit", help="review a checkpoint's refusals by hand and record verdicts")
    au.add_argument("runs_to_audit", nargs="+", metavar="RUN",
                    help="eval run folders (e.g. runs/NAME/evals/winner)")
    au.add_argument("--out", help="verdict file (default: audit.json in the first run folder)")
    au.add_argument("--judge", default="systemone", help="whose refusals to review (default systemone)")
    au.add_argument("--host", default="127.0.0.1", help="address to bind (default localhost)")
    au.add_argument("--port", type=int, default=8460, help="local port (default 8460)")
    au.add_argument("--tailscale", action="store_true",
                    help="also serve it on the tailnet over HTTPS, tailnet only, with tailscale serve")
    au.add_argument("--tailscale-port", type=int, default=8460, help="tailnet HTTPS port (default 8460)")
    au.add_argument("--export-retired", metavar="TSV",
                    help="write the refusals judged right as a TSV list (for an eval dataset's retire "
                         "script), and exit without serving")

    r = commands.add_parser("remote", help="run a spellbreaker command on a rented Vast.ai or Modal GPU")
    r.add_argument("--provider", choices=("vast", "modal"), default=None,
                   help="where to rent (default: [remote].provider or vast; modal runs on a Modal Volume)")
    r.add_argument("--name", help="run name (or give --name to the command)")
    r.add_argument("--runs", default=None, help="runs directory (default: [paths].runs_dir or 'runs')")
    r.add_argument("--gpu", help="Vast gpu_name (default RTX_PRO_6000_WS) or Modal GPU type (default B200; "
                                 "e.g. B300, H200, B200+)")
    r.add_argument("--gpus", type=int, default=1, help="GPUs on the rented node (default 1; big models "
                   "need a multi-GPU node, e.g. --gpu B200 --gpus 4; 0 on Modal for a CPU-only job)")
    r.add_argument("--disk", type=int, help="Vast: GB of disk (default: sized from the model)")
    r.add_argument("--max-price", type=float, default=None, help="Vast: $/h ceiling (default: [remote].max_price or 2.5)")
    r.add_argument("--max-hours", type=float, default=None, help="destroy the machine after this long (default: [remote].max_hours or 10)")
    r.add_argument("--tunnel-port", type=int, action="append", default=None,
                   help="local ports the remote machine reaches through an SSH reverse tunnel (repeatable; "
                        "defaults to [remote].tunnel_ports in spellbreaker.toml, or none)")
    r.add_argument("--exports-to", metavar="DIR",
                   help="where the run's models (winners, quants) are downloaded before the machine is "
                        "destroyed (default: [paths].exports_dir or the run folder's exports/)")
    r.add_argument("--dry-run", action="store_true", help="pick an offer and print the plan, rent nothing")
    r.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                   help="an environment variable for the run, e.g. CUDA_LAUNCH_BLOCKING=1 (repeatable)")
    r.add_argument("--secret", action="append", default=[], metavar="NAME",
                   help="Modal: attach a named Modal secret to the Sandbox (default: [remote].modal_secrets)")
    r.add_argument("--volume", help="Modal: the Volume the run and the model cache live on (default "
                                    "spellbreaker-NAME)")
    r.add_argument("--image", default=None, help=f"base image (default: [remote].image or {DEFAULT_REMOTE_IMAGE})")
    r.add_argument("--image-pip", action="append", default=[], metavar="SPEC",
                   help="Modal: pip-install this into the image (repeatable): a wheel URL ending in "
                        "#sha256=HASH, which pip checks, or NAME @ git+URL@COMMIT")
    r.add_argument("--image-run", action="append", default=[], metavar="COMMAND",
                   help="run this shell command in the image build, after --image-pip (repeatable); "
                   "Vast runs it on the machine before the install")
    r.add_argument("--cpu", type=float, help="Modal: CPU cores to request (default 4 per GPU)")
    r.add_argument("--memory", type=int, help="Modal: GiB of RAM to request (default 32 per GPU); requests are "
                                              "billed whether used or not")
    r.add_argument("--pin-model", action="append", default=[], metavar="REPO@REVISION",
                   help="download this revision and link it at /vol/models/NAME, for the command to name "
                        "by that path (repeatable); Modal keeps it on the Volume, Vast on the machine")
    r.add_argument("--no-prepare", action="store_true",
                   help="Modal: skip downloading the command's models into the Volume from a CPU Sandbox first")
    r.add_argument("--fetch-exports", action="store_true",
                   help="Modal: only download run NAME's exports from its Volume (after a lost download)")
    r.add_argument("--ticket", help="optional Paseo Progress ticket id to forward into the remote job")
    r.add_argument("-c", "--config", type=Path,
                   help="path to spellbreaker.toml to bundle into the remote job's SPELLBREAKER_DATA")
    r.add_argument("--no-fetch-exports", action="store_true",
                   help="skip downloading /exports after a Modal job finishes (exports stay on the Volume)")
    r.add_argument("--max-retries", type=int, default=None,
                   help="number of replacement Sandboxes to rent if a Modal Sandbox disappears (default 0)")
    r.add_argument("command_args", nargs=argparse.REMAINDER,
                   help=f"-- {'|'.join(REMOTE_COMMANDS)} ...")
    pf = commands.add_parser("preflight", help="run zero-GPU onboarding/serving sanity checks on a checkpoint")
    pf.add_argument("checkpoint", help="local checkpoint directory")
    pf.add_argument("--fail-on-warnings", action="store_true",
                    help="exit non-zero if any preflight warning is reported")
    pc = commands.add_parser("probe-context", help="find the largest verified vLLM context length on this GPU")
    pc.add_argument("model", help="local checkpoint directory or Hub id")
    pc.add_argument("lengths", nargs="*", type=int,
                    help="candidate context lengths to try (default: native max down to 8192 with KV-ceiling refinement)")
    pc.add_argument("--gpus", type=int, default=0,
                    help="GPUs to use (default: all visible CUDA devices)")
    pc.add_argument("--run", default=None, metavar="DIR",
                    help="run directory whose run.json should record the verified context probe for evals and model cards")
    pc.add_argument("--label", default=None,
                    help="label under run.json context_probes (e.g. 'base', 'nvfp4', 'fp8'; default: checkpoint name)")
    pc.add_argument("--kv-cache-dtype", default=None,
                    help="override vLLM kv_cache_dtype during probe (e.g. 'fp8', 'auto')")
    pc.add_argument("--gpu-memory-utilization", type=float, default=None,
                    help="override vLLM gpu_memory_utilization during probe (default: engine default or 0.92)")
    pc.add_argument("--max-num-seqs", type=int, default=None,
                    help="override vLLM max_num_seqs during probe (default: engine default or 128)")
    pc.add_argument("--images", type=int, default=0,
                    help="image slots per prompt for VLM serving probes (default: 0)")
    pc.add_argument("--no-spec", action="store_true",
                    help="probe without model-card speculative decoding drafters")
    pc.add_argument("--json", action="store_true",
                    help="emit the full verified probe metadata (context, GPU, KV cache, engine args) as JSON")
    cfg_p = commands.add_parser("config", help="initialize, inspect, or validate spellbreaker.toml")
    cfg_sub = cfg_p.add_subparsers(dest="config_action", required=True)
    cfg_init = cfg_sub.add_parser("init", help="copy spellbreaker.example.toml to ./spellbreaker.toml")
    cfg_init.add_argument("--out", type=Path, help="destination path (default ./spellbreaker.toml)")
    cfg_init.add_argument("--force", action="store_true", help="overwrite an existing file")
    cfg_chk = cfg_sub.add_parser("check", help="validate the active spellbreaker.toml")
    cfg_chk.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml")
    cfg_chk.add_argument("--allow-placeholders", action="store_true",
                         help="accept <...> template placeholders (useful for checking spellbreaker.example.toml)")
    cfg_path = cfg_sub.add_parser("path", help="print the resolved active spellbreaker.toml path")
    cfg_path.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml")

    args = parser.parse_args()
    persist_kernel_cache()
    cfg_path = getattr(args, "config", None) or getattr(args, "root_config", None)
    if cfg_path is not None:
        config.configure(cfg_path)
    def _eval_cmd(ns: argparse.Namespace) -> None:
        from .quant import llamacpp

        distill_run.cmd_eval(ns, server_launcher=llamacpp.serve)

    def _ship_cmd(ns: argparse.Namespace) -> None:
        from .quant import nvfp4_fold

        distill_run.cmd_ship(ns, nvfp4_folder=nvfp4_fold.build_folded_nvfp4_checkpoint)

    def _preflight_cmd(ns: argparse.Namespace) -> None:
        from . import preflight

        preflight.cmd_preflight(ns)

    def _probe_context_cmd(ns: argparse.Namespace) -> None:
        from . import preflight

        preflight.cmd_probe_context(ns)

    {
        "baseline": distill_run.cmd_baseline,
        "harvest": distill_run.cmd_harvest,
        "train": distill_run.cmd_train,
        "eval": _eval_cmd,
        "ship": _ship_cmd,
        "abliterate": distill_run.cmd_abliterate,
        "status": distill_run.cmd_status,
        "profile": distill_run.cmd_profile,
        "progress-init": distill_run.cmd_progress_init,
        "quantize": quantize,
        "drafting": drafting,
        "compare": compare,
        "audit": audit,
        "preflight": _preflight_cmd,
        "probe-context": _probe_context_cmd,
        "remote": remote,
        "config": cmd_config,
    }[args.command](args)


if __name__ == "__main__":
    main()
