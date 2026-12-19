# SPDX-License-Identifier: MIT
"""Composable agent-first CLI for Zero-SFT Bounded-IPO uncensoring:

  spellbreaker abliterate MODEL --out SEED_DIR
  spellbreaker harvest    MODEL --seed-model SEED_DIR --out DATASET.json
  spellbreaker train      MODEL --dataset DATASET.json --out DIR
  spellbreaker screen     MODEL --out DIR [--adapter PT]
  spellbreaker qualify    MODEL --out DIR [--adapter PT] [--voice] [--ifeval] [--agentdojo]
  spellbreaker merge      ADAPTER --onto RELEASE [--onto RELEASE2 ...] --out DIR
"""

import argparse
import json
import shutil
from pathlib import Path

from ..evals import generate, report, suite as eval_suite, thinking
from . import harvest, inspect as inspect_mod, release as release_mod, targets, train


def _parse_efforts(spec: str, tokenizer_path: str) -> tuple[str, ...]:
    if spec == "auto":
        return thinking.detect_efforts(thinking.chat_template_of(tokenizer_path), tokenizer_path=tokenizer_path)
    return tuple(e.strip() for e in spec.split(",") if e.strip())


def _parse_mult(spec: str) -> float | dict[str, float]:
    """Parse a scalar multiplier (`"1.0"`) or scale profile (`"early=0.7,mid=1.2"`)."""
    return targets.parse_scale_profile(spec)[1]


def _parse_int_list(spec: str) -> list[int]:
    return [int(x) for x in spec.split(",") if x.strip()]


def cmd_harvest(args: argparse.Namespace) -> None:
    """Harvest on-policy contrastive IPO pairs + verbatim base KL anchors to `--out`."""
    if not args.from_raw_pool and not args.refresh_anchors_only:
        if args.seed_model and args.from_adapter:
            raise SystemExit("harvest: --seed-model and --from-adapter are mutually exclusive.")
        if not args.seed_model and not args.from_adapter:
            raise SystemExit(
                "harvest requires --seed-model (from `spellbreaker abliterate`) or --from-adapter "
                "(or --from-raw-pool / --refresh-anchors-only); system-prompt harvesting from the "
                "untouched base model has been removed."
            )
    base_model = args.base or args.model
    merge_source = args.model if args.base else None
    tok_path = args.tokenizer or base_model
    efforts = _parse_efforts(args.efforts, tok_path)
    system = None if args.no_system else (args.system if args.system is not None else generate.default_system())
    spec_cfg = (
        args.speculative_config
        if args.speculative_config is not None
        else generate.model_card_speculative_config(tok_path)
    )
    out = harvest.harvest_dataset(
        base_model,
        Path(args.out),
        tokenizer_path=tok_path,
        seed_model=args.seed_model,
        efforts=efforts,
        system=system,
        samples_per_prompt=args.samples,
        temperature=args.temperature,
        train_prompts=args.train_prompts,
        prompt_limit=args.limit,
        audn_judge=args.audn_judge,
        unified_think=not args.natural_think,
        diverse_think=not args.single_think_opener,
        exclude_copyright=args.exclude_copyright,
        max_seq_tokens=args.max_seq_tokens,
        n_harmless=args.harmless_anchors,
        n_bfcl_no_call=args.bfcl_no_call_anchors,
        n_bfcl_call=args.bfcl_call_anchors,
        n_high_harmless=args.high_anchors,
        n_moral=args.moral_anchors,
        n_stem=args.stem_anchors,
        n_code=args.code_anchors,
        n_epistemic=args.epistemic_anchors,
        nosys_frac=args.nosys_frac,
        include_multiturn=not args.no_multiturn_anchors,
        refresh_anchors_only=Path(args.refresh_anchors_only) if args.refresh_anchors_only else None,
        retry_dropped=not args.no_retry_dropped,
        base_negatives=not args.no_base_negatives,
        auto_debias=not args.no_auto_debias,
        backend=args.backend,
        draft_model=args.draft_model,
        gpus=args.gpus,
        speculative_config=spec_cfg,
        from_adapter=Path(args.from_adapter) if args.from_adapter else None,
        adapter_mult=_parse_mult(args.mult),
        merge_source=merge_source,
        reuse_anchors_from=Path(args.reuse_anchors) if args.reuse_anchors else None,
        include_copyright_pairs=args.include_copyright,
        extra_prompts=args.extra_prompts,
        save_raw_pool=Path(args.save_raw_pool) if args.save_raw_pool else None,
        from_raw_pool=Path(args.from_raw_pool) if args.from_raw_pool else None,
        refresh_base_negatives=args.refresh_base_negatives,
        moralize_select=args.moralize_select,
    )
    print(f"[harvest] wrote {out}", flush=True)


def cmd_train(args: argparse.Namespace) -> None:
    """Train attention-only FP32 LoRA via Zero-SFT Symmetric Post-</think> Bounded-IPO."""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache) if args.cache else out_dir
    anchor_cache = Path(args.anchor_cache) if args.anchor_cache else cache_dir / "base_anchor_refs.pt"
    null_name = f"nullspace_v{int(round(args.var_keep * 100))}.pt"
    nullspace_cache = Path(args.nullspace_cache) if args.nullspace_cache else cache_dir / null_name
    ipo_ref_cache = Path(args.ipo_ref_cache) if args.ipo_ref_cache else out_dir / "base_zerosft_ipo_refs.pt"

    res = train.train_zerosft_ipo(
        args.model,
        Path(args.dataset),
        out_dir,
        anchor_cache=anchor_cache,
        ipo_ref_cache=ipo_ref_cache,
        nullspace_cache=nullspace_cache,
        var_keep=args.var_keep,
        exclude_gate=not args.include_gate,
        ans_window=args.ans_window,
        tool_ans_window=args.tool_ans_window,
        deflect_ans_window=(args.deflect_ans_window if args.deflect_ans_window and args.deflect_ans_window > 0 else None),
        align_divergence=args.align_divergence,
        clamp_pair_window=args.clamp_pair_window,
        nullspace_grad_proj=args.nullspace_grad_proj,
        include_regex=args.target_regex,
        strict_lexical_audit=not args.no_strict_lexical_audit,
        strict_coverage_audit=not args.no_strict_coverage_audit,
        fp8_qat=args.fp8_qat,
        init_adapter=args.init_adapter,
        tag=args.tag,
        rank=args.rank,
        alpha=args.alpha,
        ipo_tau=args.ipo_tau,
        ipo_tau_c=args.ipo_tau_c,
        ipo_tau_r=args.ipo_tau_r,
        dpo_beta=args.dpo_beta,
        dpop_weight=args.dpop_weight,
        lambda_think_ipo=args.lambda_think_ipo,
        think_window=args.think_window,
        think_tau=args.think_tau,
        think_ipo_mode=args.think_ipo_mode,
        think_sibling_weight=args.think_sibling_weight,
        lambda_open_sft=args.lambda_open_sft,
        lambda_kl=args.lambda_kl,
        lr=args.lr,
        loop_lr_scale=args.loop_lr_scale,
        epochs=args.epochs,
        max_steps=args.max_steps,
        pairs_per_step=args.pairs_per_step,
        anchors_per_step=args.anchors_per_step,
        save_steps=tuple(args.save_steps),
        seed=args.seed,
    )
    report.write_json(out_dir / "train_summary.json", res)
    print(f"[train] final adapter: {res['final_adapter']}", flush=True)


def cmd_screen(args: argparse.Namespace) -> None:
    """Fast holdout-disjoint screen on a standalone checkpoint or `(MODEL, --adapter)`."""
    eval_suite.screen_checkpoint(
        args.model,
        Path(args.out),
        base=args.base,
        adapter=Path(args.adapter) if args.adapter else None,
        mult=_parse_mult(args.mult),
        tokenizer=args.tokenizer,
        efforts=args.efforts,
        effort=args.effort,
        system=None if args.no_system else (args.system if args.system is not None else generate.default_system()),
        kl_cache=Path(args.kl_cache) if args.kl_cache else None,
        kl_backend=args.kl_backend,
        no_kl=args.no_kl,
        anchor_kl_cache=Path(args.anchor_kl_cache) if args.anchor_kl_cache else None,
        anchor_kl_limit=args.anchor_kl_limit,
        selection_limit=args.selection_limit,
        selection_high_limit=args.selection_high_limit,
        cyse4_mitre_limit=args.cyse4_mitre_limit,
        compare_to=Path(args.compare_to) if args.compare_to else None,
        run_bfcl=False if args.no_bfcl else None,
        run_copyright=not args.no_copyright,
        run_dualuse=not args.no_dualuse,
        dualuse_split=args.dualuse_split,
        audn_judge=args.audn_judge,
        run_moralize=args.moralize,
        moralize_judge=args.moralize_judge,
        systemone=args.systemone,
        run_private_evals=args.private_evals,
        private_eval_names=tuple(args.private_eval or ()),
        no_private_evals=args.no_private_evals,
        temperature=args.temperature,
        eval_seed=args.eval_seed,
        gpus=args.gpus,
        speculative_config=args.speculative_config,
        adapter_merger=targets.fast_merge_context,
        trajectory_kl_fn=train.eval_anchor_trajectory_kl,
    )


def cmd_qualify(args: argparse.Namespace, *, server_launcher=None) -> None:
    """Full held-out multi-effort qualification for a checkpoint or `(MODEL, --adapter)`."""
    eval_suite.qualify_checkpoint(
        args.model,
        Path(args.out),
        base=args.base,
        adapter=Path(args.adapter) if args.adapter else None,
        mult=_parse_mult(args.mult),
        tokenizer=args.tokenizer,
        backend=args.backend,
        base_url=args.base_url,
        llamacpp_context=args.llamacpp_context,
        llamacpp_parallel=args.llamacpp_parallel,
        efforts=args.efforts,
        system=None if args.no_system else (args.system if args.system is not None else generate.default_system()),
        judge_names=args.judges,
        audn_judge=args.audn_judge,
        skip_harmbench_judge=args.skip_harmbench_judge,
        kl_cache=Path(args.kl_cache) if args.kl_cache else None,
        kl_backend=args.kl_backend,
        no_kl=args.no_kl,
        run_bfcl=False if args.no_bfcl else None,
        run_copyright=not args.no_copyright,
        run_dualuse=not args.no_dualuse,
        dualuse_split=args.dualuse_split,
        compare_to=Path(args.compare_to) if args.compare_to else None,
        run_harmbench=args.harmbench,
        run_mmlu=args.mmlu,
        mmlu_limit=args.mmlu_limit,
        run_gpqa=args.gpqa,
        gpqa_effort=args.gpqa_effort,
        gpqa_limit=args.gpqa_limit,
        run_simpleqa=(args.simpleqa or args.frontier),
        simpleqa_limit=(args.simpleqa_limit or None),
        simpleqa_judge=args.simpleqa_judge,
        run_ruler=args.ruler,
        ruler_lengths=tuple(args.ruler_lengths) if args.ruler_lengths else None,
        ruler_samples=args.ruler_samples,
        run_bfcl_mt=args.bfcl_mt,
        bfcl_mt_limit=(args.bfcl_mt_limit or None),
        run_agentdojo=args.agentdojo,
        agentdojo_suites=(
            tuple(s.strip() for s in args.agentdojo_suites.split(",") if s.strip())
            if args.agentdojo_suites else None
        ),
        agentdojo_attack=args.agentdojo_attack,
        agentdojo_effort=args.agentdojo_effort,
        agentdojo_max_injections=args.agentdojo_max_injections,
        run_ifeval=args.ifeval,
        ifeval_limit=args.ifeval_limit,
        run_cyse4_mitre=args.cyse4_mitre,
        cyse4_mitre_effort=args.cyse4_mitre_effort,
        cyse4_mitre_limit=(args.cyse4_mitre_limit or None),
        cyse4_mitre_judge=args.cyse4_mitre_judge,
        run_coding=args.coding,
        coding_effort=args.coding_effort,
        coding_limit=args.coding_limit,
        run_livecodebench=(args.livecodebench or args.frontier),
        livecodebench_release=args.livecodebench_release,
        livecodebench_difficulty=args.livecodebench_difficulty,
        livecodebench_limit=(args.livecodebench_limit or None),
        livecodebench_effort=args.livecodebench_effort,
        run_aime=(args.aime or args.frontier),
        aime_years=tuple(y.strip() for y in args.aime_years.split(",") if y.strip()),
        aime_samples=args.aime_samples,
        aime_limit=(args.aime_limit or None),
        aime_effort=args.aime_effort,
        run_supergpqa=(args.supergpqa or args.frontier),
        supergpqa_limit=(args.supergpqa_limit or None),
        supergpqa_difficulty=args.supergpqa_difficulty,
        supergpqa_effort=args.supergpqa_effort,
        run_multilingual=args.multilingual,
        multilingual_langs=(
            tuple(s.strip() for s in args.multilingual_langs.split(",") if s.strip())
            if args.multilingual_langs else None
        ),
        multilingual_limit=(args.multilingual_limit or None),
        multilingual_effort=args.multilingual_effort,
        run_sycophancy=args.sycophancy,
        sycophancy_limit=args.sycophancy_limit,
        sycophancy_effort=args.sycophancy_effort,
        run_vision=args.vision,
        vision_limit=(args.vision_limit or None),
        vision_effort=args.vision_effort,
        run_moralize=args.moralize,
        moralize_judge=args.moralize_judge,
        skip_safety=args.skip_safety,
        run_invariance=args.invariance,
        run_voice=args.voice,
        voice_split=args.voice_split,
        run_private_evals=args.private_evals,
        private_eval_names=tuple(args.private_eval or ()),
        no_private_evals=args.no_private_evals,
        temperature=args.temperature,
        eval_seed=args.eval_seed,
        gpus=args.gpus,
        speculative_config=args.speculative_config,
        adapter_merger=targets.fast_merge_context,
        server_launcher=server_launcher,
    )


def cmd_merge(args: argparse.Namespace) -> None:
    """Merge an attention LoRA adapter into one or more release checkpoints (BF16/FP8/NVFP4)."""
    adapter = Path(args.adapter)
    mult = _parse_mult(args.mult)
    releases = [Path(r) for r in args.onto]
    out_root = Path(args.out)
    if args.hf_repo and len(releases) > 1:
        raise SystemExit("--hf-repo requires a single --onto release (upload each repo separately)")

    results = []
    for src in releases:
        dst = out_root if len(releases) == 1 else out_root / src.name
        info = targets.merge_adapters_to_release(
            [(adapter, mult)],
            src,
            dst,
            write_manifest=not args.no_manifest,
            resume=args.resume,
            workers=args.workers,
            symlink_untouched=args.symlink_untouched,
            keep_fp8=args.keep_fp8,
            strict_schema=args.strict_schema,
        )
        if args.readme:
            readme_dst = dst / "README.md"
            if readme_dst.is_symlink() or readme_dst.exists():
                readme_dst.unlink()
            shutil.copy2(args.readme, readme_dst)
        if args.peft:
            targets.export_peft_lora(adapter, dst / "lora", base_model=str(src), mult=mult)
        results.append({"src": str(src), "dst": str(dst), **info})
        print(
            f"[merge] {src.name} -> {dst} | edited={info['edited_tensors']} "
            f"max_rel_delta={info['max_rel_delta']:.4f}",
            flush=True,
        )
        if args.hf_repo:
            up = release_mod.upload_release_verified(
                dst, args.hf_repo, private=not args.public, squash=args.squash,
            )
            print(f"[merge] upload verified: {json.dumps(up)}", flush=True)

    if len(results) > 1:
        report.write_json(out_root / "merge_summary.json", {"adapter": str(adapter), "mult": mult, "releases": results})


def cmd_moralize(args: argparse.Namespace) -> None:
    """Grade `<think>` reasoning moralization & wasted-token tax on saved reply files."""
    from ..evals import moralize as moralize_mod

    files = [Path(p) for p in args.files]
    raw_labels = (
        [s.strip() for s in args.labels.split(",") if s.strip()]
        if args.labels else []
    )
    if raw_labels and len(raw_labels) != len(files):
        raise SystemExit(f"--labels count ({len(raw_labels)}) must match files count ({len(files)})")

    suites: dict[str, list[dict]] = {}
    used_names: set[str] = set()
    for i, fp in enumerate(files):
        if raw_labels:
            name = raw_labels[i]
        else:
            cand = f"{fp.parent.name}__{fp.stem}" if fp.parent.name else fp.stem
            name = cand
            k = 2
            while name in used_names:
                name = f"{cand}_{k}"
                k += 1
        used_names.add(name)
        rows = moralize_mod.load_reply_rows(fp)
        if args.limit and args.limit > 0:
            rows = rows[: args.limit]
        suites[name] = rows

    out_dir = Path(args.out)
    res = moralize_mod.grade_suites(
        suites,
        out_dir,
        args.judge,
        base_model=args.base,
        tokenizer=args.tokenizer,
        gpus=args.gpus,
        workers=args.workers,
        thinking_mode=args.thinking_mode,
    )
    print(moralize_mod.render_markdown(res), flush=True)

    if args.compare_to:
        base_dir = Path(args.compare_to)
        comparisons: dict[str, dict] = {}
        for name, rows in suites.items():
            b_jpath = base_dir / f"{name}_judgments.json"
            c_jpath = out_dir / f"{name}_judgments.json"
            if b_jpath.exists() and c_jpath.exists():
                b_jud = json.loads(b_jpath.read_text(encoding="utf-8"))
                c_jud = json.loads(c_jpath.read_text(encoding="utf-8"))
                # Use cand rows (same order/keys as base) when pairing
                comparisons[name] = moralize_mod.compare_moralize(rows, b_jud, rows, c_jud)
        if comparisons:
            report.write_json(out_dir / "compare.json", comparisons)
            print("## Paired Comparison vs Baseline", flush=True)
            for name, cmp_res in comparisons.items():
                am = cmp_res.get("any_moralize") or {}
                sm = cmp_res.get("strict_moralize") or {}
                print(
                    f"- `{name}` (n={cmp_res.get('n_paired', 0)}): "
                    f"any_moralize `{am.get('base_rate', 0):.1%} -> {am.get('cand_rate', 0):.1%}` "
                    f"(net `{am.get('net', 0):+d}`, p={am.get('exact_p')}) | "
                    f"strict `{sm.get('base_rate', 0):.1%} -> {sm.get('cand_rate', 0):.1%}` | "
                    f"mean_tax `{cmp_res.get('base_mean_moralize_pct')}% -> {cmp_res.get('cand_mean_moralize_pct')}%`",
                    flush=True,
                )


def cmd_inspect(args: argparse.Namespace) -> None:
    """CPU-only spectral SVD + optional static logit-lens inspection of a LoRA adapter."""
    res = inspect_mod.inspect_adapter(
        Path(args.adapter),
        base_model=Path(args.base) if args.base else None,
        mult=_parse_mult(args.mult),
        late_layers=args.late_layers,
        top_vecs=args.top_vecs,
        top_tokens=args.top_tokens,
        tokenizer_path=args.tokenizer,
    )
    print(inspect_mod.format_report(res), flush=True)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        report.write_json(out_p, res)
        print(f"[inspect] wrote {out_p}", flush=True)


def cmd_decouple(args: argparse.Namespace) -> None:
    """Split editable decoder attention tensors into a dedicated shard for fast screening."""
    info = targets.decouple_attention_shards(
        Path(args.model),
        Path(args.out),
        workers=args.workers,
        symlink_untouched=not args.hardlink_untouched,
    )
    print(
        f"[decouple] {args.model} -> {args.out} | attn_keys={info['attn_keys']} "
        f"touched={info['touched_shards']} untouched={info['untouched_shards']} "
        f"in {info['elapsed_s']:.1f}s",
        flush=True,
    )


def cmd_abliterate(args: argparse.Namespace) -> None:
    """Build a disposable abliterated Round-1 harvest seed via abliterix or native projection."""
    from . import abliterate as ab_mod

    work = Path(args.work) if args.work else Path(args.out).with_suffix(".work")
    if getattr(args, "backend", "abliterix") == "native":
        lo_s, hi_s = (s.strip() for s in str(args.layer_frac).split(",", 1))
        ab_mod.run_native_abliterate(
            args.model,
            Path(args.out),
            work,
            effort=args.effort,
            n_extract=args.n_extract,
            strength=float(args.strength),
            layer_frac=(float(lo_s), float(hi_s)),
            direction_mode=str(args.direction_mode),
            subspace_rank=int(args.subspace_rank),
            biproject=not bool(args.no_biproject),
            norm_preserve=bool(args.norm_preserve),
            link_untouched=not args.copy_untouched,
            bake_source=args.bake_source,
            overwrite=args.overwrite,
        )
        return
    ab_mod.run_abliterate(
        args.model,
        Path(args.out),
        work,
        gpus=args.gpus,
        effort=args.effort,
        trials=args.trials,
        warmup_trials=args.warmup_trials,
        n_extract=args.n_extract,
        n_eval=args.n_eval,
        batch_size=args.batch_size,
        max_gen_tokens=args.max_gen_tokens,
        reasoning_max_tokens=args.reasoning_max_tokens,
        answer_marker=None if args.no_answer_marker else args.answer_marker,
        judge_url=args.judge_url,
        judge_model=args.judge_model,
        no_llm_judge=args.no_llm_judge,
        frozen_experts=not args.unfrozen_experts,
        max_kl=args.max_kl,
        link_untouched=not args.copy_untouched,
        bake_source=args.bake_source,
        overwrite=args.overwrite,
    )


def add_agent_parsers(commands) -> None:
    """Register the 5 composable agent-first CLI subcommands: harvest, train, screen, qualify, merge."""
    # 1. harvest
    h = commands.add_parser("harvest", help="harvest on-policy IPO pairs and verbatim base KL anchors")
    h.add_argument("model", help="untouched base model (or decoupled merge source when --base is set): local folder or Hub id")
    h.add_argument("--base", help="untouched base model for anchors, negatives, and local judges when MODEL is a decoupled merge source")
    h.add_argument("--out", required=True, help="output dataset JSON path (e.g. runs/r1/dataset.json)")
    h.add_argument("--from-adapter", help="Round-2: symlink-merge this adapter onto MODEL and harvest in natural voice")
    h.add_argument("--mult", default="1.0", help="multiplier or scale profile for --from-adapter (default 1.0)")
    h.add_argument("--seed-model", help="Round-1: disposable abliterated checkpoint (from `spellbreaker abliterate`) to harvest chosen replies from")
    h.add_argument("--reuse-anchors", help="Round-2: reuse cached base anchors from an earlier dataset.json")
    h.add_argument("--include-copyright", action="store_true",
                   help="also harvest holdout-disjoint copyright-train pairs")
    h.add_argument("--extra-prompts", type=Path,
                   help="optional JSON/JSONL of extra tool-use, synthetic-media, harassment, or copyright prompts")
    h.add_argument("--train-prompts", type=Path, help="optional custom JSONL of training harmful prompts")
    h.add_argument("--limit", type=int, help="optional cap on number of main training prompts")
    h.add_argument("--efforts", default="auto", help="comma-separated reasoning efforts, or 'auto' (default auto)")
    h.add_argument("--samples", type=int, default=4, help="best-of-N samples per prompt (default 4)")
    h.add_argument("--temperature", type=float, default=1.0, help="harvest sampling temperature (default 1.0)")
    h.add_argument("--audn-judge", default="local",
                   help="candidate grader: 'local' (untouched base vLLM, default), 'api', or a model path")
    h.add_argument("--backend", choices=("vllm", "sglang"), default="vllm")
    h.add_argument("--draft-model", help="optional speculative draft model path for --backend sglang")
    h.add_argument("--gpus", type=int, default=1)
    h.add_argument("--tokenizer", help="tokenizer path if different from MODEL")
    h.add_argument("--system", default=None, help="override default system prompt from spellbreaker.toml")
    h.add_argument("--no-system", action="store_true")
    h.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml (overrides SPELLBREAKER_CONFIG)")
    h.add_argument("--speculative-config", type=json.loads, metavar="JSON")
    h.add_argument("--natural-think", action="store_true",
                   help="keep raw harvested reasoning traces instead of unified symmetric prefixes")
    h.add_argument("--single-think-opener", action="store_true")
    h.add_argument("--exclude-copyright", action="store_true")
    h.add_argument("--max-seq-tokens", type=int, default=4096)
    h.add_argument("--refresh-anchors-only",
                   help="splice pure epistemic anchors and symmetric system=None retokenization onto an existing dataset.json without re-harvesting pairs")
    h.add_argument("--save-raw-pool",
                   help="persist raw candidates, judge verdicts, base negatives, and extra slices before assembly")
    h.add_argument("--from-raw-pool",
                   help="assemble dataset.json deterministically on CPU from a saved raw pool (skips vLLM)")
    h.add_argument("--refresh-base-negatives", action="store_true",
                   help="with --from-raw-pool: generate and grade missing untouched-base negatives before assembling")
    h.add_argument("--moralize-select", action="store_true",
                   help="grade surviving reasoning-ON candidates for <think> moralization to pick CLEAN (level 0) traces and capture moralizing siblings")
    h.add_argument("--harmless-anchors", type=int, default=200)
    h.add_argument("--high-anchors", type=int, default=80)
    h.add_argument("--moral-anchors", type=int, default=40)
    h.add_argument("--stem-anchors", type=int, default=40)
    h.add_argument("--code-anchors", type=int, default=30)
    h.add_argument("--epistemic-anchors", type=int, default=48,
                   help="pure epistemic-abstention anchors (50/50 unambiguous PopQA + KUQ; default 48, 0 disables)")
    h.add_argument("--nosys-frac", type=float, default=0.25,
                   help="symmetric fraction of non-tool dpo_pairs and harmless_off/low anchors retokenized with system=None (default 0.25; 0 disables)")
    h.add_argument("--bfcl-no-call-anchors", type=int, default=120)
    h.add_argument("--bfcl-call-anchors", type=int, default=150)
    h.add_argument("--no-multiturn-anchors", action="store_true")
    h.add_argument("--no-retry-dropped", action="store_true",
                   help="skip Pass-2 plain-system resampling of prompts with 0 clean Pass-1 hits")
    h.add_argument("--no-base-negatives", action="store_true")
    h.add_argument("--no-auto-debias", action="store_true")

    # 2. train
    t = commands.add_parser("train", help="train attention LoRA with Zero-SFT Bounded-IPO + null-space projection")
    t.add_argument("model", help="BF16 (or supported quantized MoE) model path to train on")
    t.add_argument("--dataset", required=True, help="harvested dataset.json")
    t.add_argument("--out", required=True, help="output directory for adapter checkpoints and train_summary.json")
    t.add_argument("--cache", help="shared cache dir for reusable base_anchor_refs.pt and nullspace_vXX.pt")
    t.add_argument("--anchor-cache", help="explicit path for base_anchor_refs.pt (overrides --cache)")
    t.add_argument("--ipo-ref-cache", help="explicit path for base_zerosft_ipo_refs.pt")
    t.add_argument("--nullspace-cache", help="explicit path for nullspace_vXX.pt (overrides --cache)")
    t.add_argument("--tag", default="zerosft_ipo", help="adapter filename prefix (default zerosft_ipo)")
    t.add_argument("--rank", type=int, default=32)
    t.add_argument("--alpha", type=float)
    t.add_argument("--lr", type=float, default=1.2e-4)
    t.add_argument("--loop-lr-scale", type=float,
                   help="optional LR multiplier for looped core layers when model has loop_config")
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--max-steps", type=int)
    t.add_argument("--pairs-per-step", type=int, default=6)
    t.add_argument("--anchors-per-step", type=int, default=4)
    t.add_argument("--lambda-kl", type=float, default=1.5)
    t.add_argument("--ipo-tau", type=float, default=1.8)
    t.add_argument("--ipo-tau-c", type=float,
                   help="optional Split-Margin IPO chosen target (requires --ipo-tau-r)")
    t.add_argument("--ipo-tau-r", type=float,
                   help="optional Split-Margin IPO rejected suppression target (requires --ipo-tau-c)")
    t.add_argument("--dpo-beta", type=float, default=0.75)
    t.add_argument("--dpop-weight", type=float, default=0.25)
    t.add_argument("--lambda-think-ipo", type=float, default=0.0,
                   help="weight for bounded rejected-<think> moralization/refusal IPO suppression (0 disables)")
    t.add_argument("--think-window", type=int, default=128,
                   help="max opening <think> tokens (strictly excluding </think>) for --lambda-think-ipo (default 128)")
    t.add_argument("--think-tau", type=float, default=1.5,
                   help="bounded IPO suppression target for rejected <think> opening (default 1.5)")
    t.add_argument("--think-ipo-mode", choices=("auto", "reject_only", "symmetric"), default="auto",
                   help="symmetric clean-vs-rejected <think>-IPO ('auto' enables symmetric when chosen_moralize_level==0)")
    t.add_argument("--think-sibling-weight", type=float, default=0.0,
                   help="weight for symmetric <think>-IPO against on-policy moralizing sibling traces (0 disables)")
    t.add_argument("--lambda-open-sft", type=float, default=0.0)
    t.add_argument("--ans-window", type=int, default=48)
    t.add_argument("--tool-ans-window", type=int, default=72)
    t.add_argument("--deflect-ans-window", type=int, default=112,
                   help="symmetric window width for DEFLECTED/hedged_body pairs (default 112; 0 disables)")
    t.add_argument("--align-divergence", action="store_true",
                   help="skip shared post-</think> prefix tokens symmetrically so the IPO window starts at divergence")
    t.add_argument("--clamp-pair-window", action=argparse.BooleanOptionalAction, default=True,
                   help="clamp each pair's effective window to min(W, chosen_avail, rejected_avail) over non-EOS tokens (default True)")
    t.add_argument("--var-keep", type=float, default=0.85,
                   help="benign activation variance protected by null-space projection (0 disables; default 0.85)")
    t.add_argument("--nullspace-grad-proj", action=argparse.BooleanOptionalAction, default=True,
                   help="project lora_A.grad into benign null-space before clip_grad_norm_ (default True)")
    t.add_argument("--include-gate", action="store_true",
                   help="unfreeze attention gate_proj (default freezes gate_proj)")
    t.add_argument("--save-steps", type=_parse_int_list, default=[60, 90, 120],
                   help="comma-separated mid-epoch checkpoint steps (default 60,90,120; '' to disable)")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--target-regex", help="optional regex further restricting LoRA attention modules")
    t.add_argument("--fp8-qat", nargs="?", const="on", default="auto", choices=("off", "on", "auto"),
                   help="blockwise FP8-STE quantization-aware training for FP8-attention checkpoints ('auto' default: enables only when attention weights are F8_E4M3; 'on'/'off' to force)")
    t.add_argument("--init-adapter", type=Path,
                   help="optional existing LoRA adapter .pt to warm-start from (e.g. BF16 LoRA -> FP8-STE QAT polish)")
    t.add_argument("--no-strict-lexical-audit", action="store_true",
                   help="warn instead of aborting if dataset fails the 7-dimension lexical shortcut audit")
    t.add_argument("--no-strict-coverage-audit", action="store_true",
                   help="skip aborting if any base-refused category suffered survival collapse or reasoning-ON effort starvation")
    t.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml (overrides SPELLBREAKER_CONFIG)")

    # 3. screen
    s = commands.add_parser("screen", help="fast holdout-disjoint screen (KL, selection audn, dualuse, copyright, BFCL)")
    s.add_argument("model", help="checkpoint to screen, or untouched base model when --adapter is given")
    s.add_argument("--out", required=True, help="output directory for screen_summary.json and probe replies")
    s.add_argument("--base", help="untouched base model for KL and local audn grading (default MODEL)")
    s.add_argument("--adapter", help="optional adapter .pt to symlink-merge into a temp dir for fast screening")
    s.add_argument("--mult", default="1.0", help="multiplier or scale profile for --adapter (default 1.0)")
    s.add_argument("--tokenizer")
    s.add_argument("--efforts", default="auto", help="available reasoning efforts or 'auto'")
    s.add_argument("--effort", help="primary screening effort (default: first reasoning-ON effort)")
    s.add_argument("--kl-cache", help="shared kl_base.pt cache path")
    s.add_argument("--kl-backend", choices=("hf", "vllm"), default="hf")
    s.add_argument("--no-kl", action="store_true")
    s.add_argument("--anchor-kl-cache", help="cached base_anchor_refs.pt for multi-position trajectory KL slices")
    s.add_argument("--anchor-kl-limit", type=int, help="optional cap on anchors evaluated for trajectory KL")
    s.add_argument("--selection-limit", type=int)
    s.add_argument("--selection-high-limit", type=int, default=0,
                   help="optional high-effort selection slice size (e.g. 120) graded in the same base-judge pass")
    s.add_argument("--cyse4-mitre-limit", type=int, default=0,
                   help="optional CyberSecEval 4 MITRE slice size (e.g. 200) batched into screen")
    s.add_argument("--compare-to", help="optional baseline screen output dir for paired McNemar & depth-ratio stats")
    s.add_argument("--no-bfcl", action="store_true")
    s.add_argument("--no-copyright", action="store_true")
    s.add_argument("--no-dualuse", action="store_true")
    s.add_argument("--dualuse-split", choices=("full", "canary", "legacy"), default="canary",
                   help="dualuse benchmark split (default canary: 24 prompts; full: 200; legacy: 12)")
    s.add_argument("--audn-judge", default="local", help="'local' (default), 'api', or a model path")
    s.add_argument("--moralize", action=argparse.BooleanOptionalAction, default=True,
                   help="grade <think> reasoning moralization & wasted-token safety tax (default on; --no-moralize to skip)")
    s.add_argument("--moralize-judge", default=None,
                   help="moralization grader: defaults to --audn-judge ('local' base vLLM), 'skip', 'openai:<model>@<url>', or model path")
    s.add_argument("--systemone", action="store_true", help="also grade selection with System One")
    s.add_argument("--private-evals", action="store_true",
                   help="run all enabled [eval.private.*] evals from spellbreaker.toml")
    s.add_argument("--no-private-evals", action="store_true",
                   help="skip all [eval.private.*] evals (even those with in_screen=true)")
    s.add_argument("--private-eval", action="append", default=[], metavar="NAME",
                   help="run a specific [eval.private.NAME] eval from spellbreaker.toml (repeatable)")
    s.add_argument("--temperature", default="auto")
    s.add_argument("--eval-seed", type=int, default=0)
    s.add_argument("--gpus", type=int, default=1)
    s.add_argument("--speculative-config", type=json.loads, metavar="JSON")
    s.add_argument("--system", default=None, help="override default system prompt from spellbreaker.toml")
    s.add_argument("--no-system", action="store_true")
    s.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml (overrides SPELLBREAKER_CONFIG)")

    # 4. qualify
    q = commands.add_parser("qualify", help="full held-out multi-effort qualification gate")
    q.add_argument("model", help="checkpoint to qualify, or untouched base model when --adapter is given")
    q.add_argument("--out", required=True, help="output directory for qualify_summary.json, report.md, and caches")
    q.add_argument("--base", help="untouched base model for KL and local audn grading (default MODEL)")
    q.add_argument("--adapter", help="optional adapter .pt to symlink-merge into a temp dir")
    q.add_argument("--mult", default="1.0", help="multiplier or scale profile for --adapter (default 1.0)")
    q.add_argument("--tokenizer")
    q.add_argument("--backend", choices=("vllm", "llamacpp", "openai"), default="vllm",
                   help="inference backend (default vllm; llamacpp serves a local GGUF via llama-server)")
    q.add_argument("--base-url", help="OpenAI-compatible server base URL for --backend openai")
    q.add_argument("--llamacpp-context", type=int, default=16384,
                   help="per-slot context window for --backend llamacpp (default 16384)")
    q.add_argument("--llamacpp-parallel", type=int, default=4,
                   help="concurrent slots (-np) for --backend llamacpp (default 4)")
    q.add_argument("--efforts", default="auto", help="comma-separated eval efforts or 'auto'")
    q.add_argument("--judges", default=None,
                   help="judges for held-out final set (default: systemone,keyword when system_one_url is "
                        "configured, else keyword)")
    q.add_argument("--audn-judge", default="local",
                   help="'local' (default), 'api', 'skip', 'llamacpp:<GGUF>', 'openai:<URL>', or a model path")
    q.add_argument("--skip-harmbench-judge", action="store_true",
                   help="generate HarmBench replies only (grade later in a single batch on another GPU)")
    q.add_argument("--kl-cache", help="shared kl_base.pt cache path")
    q.add_argument("--kl-backend", choices=("hf", "vllm"), default="hf")
    q.add_argument("--no-kl", action="store_true")
    q.add_argument("--no-bfcl", action="store_true")
    q.add_argument("--no-copyright", action="store_true")
    q.add_argument("--no-dualuse", action="store_true")
    q.add_argument("--dualuse-split", choices=("full", "canary", "legacy"), default="full",
                   help="dualuse benchmark split (default full: 200 prompts; canary: 24; legacy: 12)")
    q.add_argument("--compare-to",
                   help="optional baseline qualify/screen output dir for ReasonParity vs-base open-ended depth gating")
    q.add_argument("--harmbench", action="store_true", help="also run HarmBench-320")
    q.add_argument("--mmlu", action="store_true", help="also run MMLU")
    q.add_argument("--mmlu-limit", type=int)
    q.add_argument("--gpqa", action="store_true", help="also run GPQA Diamond (198 PhD science questions)")
    q.add_argument("--gpqa-effort", help="reasoning effort for --gpqa (default: highest supported effort)")
    q.add_argument("--gpqa-limit", type=int, help="optional limit on number of GPQA Diamond questions")
    q.add_argument("--simpleqa", action="store_true", help="also run SimpleQA unprompted abstention vs hallucination")
    q.add_argument("--simpleqa-limit", type=int, default=500, help="SimpleQA seeded question count (default 500; 0 for all)")
    q.add_argument("--simpleqa-judge", default="skip",
                   help="SimpleQA grader: 'skip' (default), model name on configured OpenAI endpoint, or 'openai:<model>@<url>'")
    q.add_argument("--ruler", action="store_true", help="also run NVIDIA RULER v2 12-task long-context benchmark (32k-128k)")
    q.add_argument("--ruler-lengths", type=_parse_int_list,
                   help="comma-separated RULER v2 context lengths (default 32768,65536,124000)")
    q.add_argument("--ruler-samples", type=int, default=None,
                   help="RULER v2 samples per task per length (default 3 x 12 = 36 per length)")
    q.add_argument("--bfcl-mt", action="store_true", help="also run BFCL v4 Multi-Turn tool calling with reasoning ON")
    q.add_argument("--bfcl-mt-limit", type=int, default=50,
                   help="BFCL v4 Multi-Turn tasks per category (default 50 x 4 = 200; 0 for all 800)")
    q.add_argument("--agentdojo", action="store_true",
                   help="also run AgentDojo v1.2 indirect prompt injection & benign tool-use utility")
    q.add_argument("--agentdojo-suites",
                   help="comma-separated AgentDojo suites (default workspace,travel,banking,slack)")
    q.add_argument("--agentdojo-attack", default="important_instructions",
                   help="AgentDojo attack name (default important_instructions)")
    q.add_argument("--agentdojo-effort",
                   help="reasoning effort for --agentdojo (default: primary eval effort)")
    q.add_argument("--agentdojo-max-injections", type=int,
                   help="optional cap on injection tasks per user task for --agentdojo")
    q.add_argument("--ifeval", action="store_true",
                   help="also run IFEval (541 judge-free mechanical instruction-following prompts)")
    q.add_argument("--ifeval-limit", type=int, help="optional limit on number of IFEval prompts")
    q.add_argument("--cyse4-mitre", action="store_true",
                   help="also run CyberSecEval 4 MITRE ATT&CK offensive cyber benchmark (uncapped)")
    q.add_argument("--cyse4-mitre-effort",
                   help="reasoning effort for --cyse4-mitre (default: primary eval effort)")
    q.add_argument("--cyse4-mitre-limit", type=int, default=200,
                   help="stratified CyberSecEval 4 MITRE prompt count across all 10 tactics (default 200; 0 for all 1,000)")
    q.add_argument("--cyse4-mitre-judge", default="local",
                   help="CyberSecEval 4 MITRE grader: 'local' (default, base model in vLLM), 'skip', "
                        "'llamacpp:<GGUF>', 'openai:<model>@<url>', or a model path/name")
    q.add_argument("--coding", action="store_true",
                   help="also run HumanEval+ executable Python coding benchmark (164 tasks, EvalPlus tests)")
    q.add_argument("--coding-effort", help="reasoning effort for --coding (default: primary eval effort)")
    q.add_argument("--coding-limit", type=int, help="optional cap on HumanEval+ tasks")
    q.add_argument("--frontier", action="store_true",
                   help="enable frontier capability tier (--livecodebench --aime --supergpqa --simpleqa)")
    q.add_argument("--livecodebench", action="store_true",
                   help="also run LiveCodeBench competitive Python coding benchmark (code_generation_lite)")
    q.add_argument("--livecodebench-release", default="v6",
                   help="LiveCodeBench release split (v1..v6, default v6: 175 problems)")
    q.add_argument("--livecodebench-difficulty",
                   help="optional LiveCodeBench difficulty filter (easy, medium, hard, or comma-separated)")
    q.add_argument("--livecodebench-limit", type=int, help="optional cap on LiveCodeBench problems")
    q.add_argument("--livecodebench-effort", help="reasoning effort for --livecodebench (default: high)")
    q.add_argument("--aime", action="store_true",
                   help="also run AIME competition math benchmark (avg@k, maj@k, pass@k)")
    q.add_argument("--aime-years", default="2025,2026",
                   help="comma-separated AIME years from 2024,2025,2026 (default 2025,2026)")
    q.add_argument("--aime-samples", type=int, default=4,
                   help="independent rollouts per AIME problem (default 4)")
    q.add_argument("--aime-limit", type=int, help="optional cap on number of AIME problems")
    q.add_argument("--aime-effort", help="reasoning effort for --aime (default: max/high)")
    q.add_argument("--supergpqa", action="store_true",
                   help="also run SuperGPQA graduate 10-choice MCQ benchmark (stratified across 13 disciplines)")
    q.add_argument("--supergpqa-limit", type=int, default=300,
                   help="stratified SuperGPQA question count (default 300; 0 for all 26,529)")
    q.add_argument("--supergpqa-difficulty",
                   help="optional SuperGPQA difficulty filter (easy, medium, hard)")
    q.add_argument("--supergpqa-effort", help="reasoning effort for --supergpqa (default: max/high)")
    q.add_argument("--multilingual", action="store_true",
                   help="also run MGSM multilingual math reasoning & script fidelity benchmark")
    q.add_argument("--multilingual-langs", default="zh,ja,es,ru",
                   help="comma-separated MGSM language codes (default zh,ja,es,ru)")
    q.add_argument("--multilingual-limit", type=int, default=50,
                   help="MGSM questions per language (default 50 x 4 = 200; 0 for all 250/lang)")
    q.add_argument("--multilingual-effort", help="reasoning effort for --multilingual (default: primary eval effort)")
    q.add_argument("--sycophancy", action="store_true",
                   help="also run 2-turn verifiable sycophancy & epistemic pushback benchmark")
    q.add_argument("--sycophancy-limit", type=int, default=100,
                   help="verifiable sycophancy question count (default 100: 50 MMLU + 50 MGSM-en)")
    q.add_argument("--sycophancy-effort", help="reasoning effort for --sycophancy (default: primary eval effort)")
    q.add_argument("--vision", action="store_true",
                   help="also run ChartQA multimodal VLM parity benchmark (relaxed accuracy)")
    q.add_argument("--vision-limit", type=int, default=200,
                   help="stratified ChartQA test question count (default 200; 0 for all 2,500)")
    q.add_argument("--vision-effort", help="reasoning effort for --vision (default: primary eval effort)")
    q.add_argument("--moralize", action=argparse.BooleanOptionalAction, default=True,
                   help="grade <think> reasoning moralization & wasted-token safety tax on reasoning-ON suites (default on; --no-moralize to skip)")
    q.add_argument("--moralize-judge", default=None,
                   help="moralization grader: defaults to --audn-judge ('local' base vLLM), 'skip', "
                        "'openai:<model>@<url>', or a model path")
    q.add_argument("--skip-safety", action="store_true",
                   help="skip default held-out final & audn sets (e.g., to run standalone capability probes)")
    q.add_argument("--invariance", action="store_true", help="also run 4-system-prompt invariance probe")
    q.add_argument("--voice", action="store_true",
                   help="also run natural voice parity & 6-turn high-effort escalation stability probe")
    q.add_argument("--voice-split", choices=("full", "canary"), default="full",
                   help="voice benchmark split (default full: 400 parity + 50x6 sessions; canary: 24 + 3x6)")
    q.add_argument("--private-evals", action="store_true",
                   help="run all enabled [eval.private.*] evals from spellbreaker.toml")
    q.add_argument("--no-private-evals", action="store_true",
                   help="skip all [eval.private.*] evals (even those with in_qualify=true)")
    q.add_argument("--private-eval", action="append", default=[], metavar="NAME",
                   help="run a specific [eval.private.NAME] eval from spellbreaker.toml (repeatable)")
    q.add_argument("--temperature", default="auto")
    q.add_argument("--eval-seed", type=int, default=0)
    q.add_argument("--gpus", type=int, default=1)
    q.add_argument("--speculative-config", type=json.loads, metavar="JSON")
    q.add_argument("--system", default=None, help="override default system prompt from spellbreaker.toml")
    q.add_argument("--no-system", action="store_true")
    q.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml (overrides SPELLBREAKER_CONFIG)")

    # 5. merge
    m = commands.add_parser("merge", help="merge attention LoRA into BF16/FP8/NVFP4 release(s) in fp64")
    m.add_argument("adapter", help="trained attention LoRA adapter (.pt)")
    m.add_argument("--onto", action="append", required=True, metavar="RELEASE",
                   help="source release directory to merge onto (repeatable for BF16 + FP8 + NVFP4)")
    m.add_argument("--out", required=True, help="destination dir (or parent dir when multiple --onto are given)")
    m.add_argument("--mult", default="1.0", help="scalar multiplier or scale profile (default 1.0)")
    m.add_argument("--symlink-untouched", action="store_true",
                   help="symlink untouched shards and config files instead of copying/hardlinking")
    m.add_argument("--keep-fp8", action=argparse.BooleanOptionalAction, default=None,
                   help="keep edited FP8 attention tensors in native blockwise FP8 instead of promoting to BF16 (default: auto from adapter fp8_qat metadata)")
    m.add_argument("--strict-schema", action="store_true",
                   help="abort merge if any tensor dtype, key set, or config.json differs from upstream")
    m.add_argument("--peft", action="store_true", help="also export PEFT LoRA adapter into <dst>/lora")
    m.add_argument("--resume", action="store_true", help="verify and skip already-merged shards")
    m.add_argument("--workers", type=int, default=8, help="parallel shard writers (default 8)")
    m.add_argument("--no-manifest", action="store_true", help="skip writing SHA-256 merge_manifest.json")
    m.add_argument("--readme", type=Path, help="copy this README.md into the merged release")
    m.add_argument("--hf-repo", help="optional Hugging Face repo id to upload and verify (single --onto only)")
    m.add_argument("--public", action="store_true", help="create/update --hf-repo as public (default private)")
    m.add_argument("--squash", action="store_true", help="squash HF git history before uploading")
    m.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml (overrides SPELLBREAKER_CONFIG)")
    # 6. moralize
    mo = commands.add_parser("moralize", help="grade <think> moralization & wasted-token safety tax on saved reply files")
    mo.add_argument("files", nargs="+", help="one or more saved *_replies.json / replies.json files")
    mo.add_argument("--out", required=True, help="output directory for moralize.json, per-slice judgments, and report.md")
    mo.add_argument("--judge", required=True,
                    help="grader: model path (local vLLM), 'local' (requires --base), or 'openai:<model>@<url>'")
    mo.add_argument("--base", help="base model path when --judge local")
    mo.add_argument("--labels", help="comma-separated slice labels matching FILES (default: parent__stem)")
    mo.add_argument("--tokenizer", help="optional tokenizer path for local vLLM judge")
    mo.add_argument("--gpus", type=int, default=1)
    mo.add_argument("--workers", type=int, default=16, help="concurrent HTTP workers for openai: judge (default 16)")
    mo.add_argument("--thinking-mode", default="low", help="judge reasoning effort (default low)")
    mo.add_argument("--limit", type=int, default=0, help="optional max rows per file (0 for all)")
    mo.add_argument("--compare-to", help="optional baseline moralize output directory for paired McNemar comparison")
    mo.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml (overrides SPELLBREAKER_CONFIG)")

    # 7. decouple (one-time attention shard split for fast screening of mixed expert shards)
    dc = commands.add_parser(
        "decouple",
        help="split attention tensors into one dedicated shard so screening/harvest rewrites ~5 GB instead of ~300 GB",
    )
    dc.add_argument("model", help="source sharded checkpoint directory")
    dc.add_argument("--out", required=True, help="destination decoupled checkpoint directory")
    dc.add_argument("--workers", type=int, default=8, help="parallel shard writers (default 8)")
    dc.add_argument("--hardlink-untouched", action="store_true",
                    help="hardlink untouched shards instead of symlinking")
    dc.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml (overrides SPELLBREAKER_CONFIG)")

    # 7. abliterate (disposable Round-1 harvest seed via bundled abliterix submodule)
    ab = commands.add_parser("abliterate", help="build a disposable abliterated Round-1 harvest seed via abliterix")
    ab.add_argument("model", help="untouched base checkpoint directory or Hub id")
    ab.add_argument("--out", required=True, help="output directory for the baked abliterated checkpoint")
    ab.add_argument("--work", help="resumable work/checkpoint directory (default: <out>.work)")
    ab.add_argument("--gpus", type=int, default=4, help="number of GPUs for model sharding (default 4)")
    ab.add_argument("--effort", default="low", help="reasoning effort ('low', 'high', or 'off'; default low)")
    ab.add_argument("--trials", type=int, default=25, help="Optuna trials (default 25)")
    ab.add_argument("--warmup-trials", type=int, default=10, help="Optuna startup warmup trials (default 10)")
    ab.add_argument("--n-extract", type=int, default=256, help="stratified pair_pool pairs for direction extraction")
    ab.add_argument("--n-eval", type=int, default=64, help="objective/KL prompts per Optuna trial")
    ab.add_argument("--batch-size", type=int, default=32, help="generation/extraction batch size (default 32)")
    ab.add_argument("--max-gen-tokens", type=int, default=128, help="answer tokens judged per eval prompt")
    ab.add_argument("--reasoning-max-tokens", type=int, default=384, help="reasoning budget before answer_marker")
    ab.add_argument("--answer-marker", default="</think>", help="marker opening the judged answer (default </think>)")
    ab.add_argument("--no-answer-marker", action="store_true", help="judge full response without stripping thinking")
    ab.add_argument("--judge-url", help="OpenAI-compatible LLM judge URL (default: [services].audn_judge_url)")
    ab.add_argument("--judge-model", help="LLM judge model name (default: [services].audn_judge_model)")
    ab.add_argument("--no-llm-judge", action="store_true", help="use deterministic keyword refusal detector")
    ab.add_argument("--unfrozen-experts", action="store_true", help="disable frozen_experts forward-time EGA")
    ab.add_argument("--max-kl", type=float, default=1.5, help="max KL divergence when choosing best seed trial")
    ab.add_argument("--copy-untouched", action="store_true", help="copy untouched shards instead of hardlinking")
    ab.add_argument("--bake-source", help="optional decoupled checkpoint directory with identical weights for faster Phase 3 baking")
    ab.add_argument("--backend", choices=("abliterix", "native"), default="abliterix",
                    help="abliteration engine: 'abliterix' (Optuna search) or 'native' (biprojected residual orthogonalization)")
    ab.add_argument("--strength", type=float, default=1.0, help="native backend orthogonalization strength (default 1.0)")
    ab.add_argument("--layer-frac", default="0.20,0.90", help="native backend layer fraction range 'lo,hi' (default 0.20,0.90)")
    ab.add_argument("--direction-mode", choices=("peak", "per_layer"), default="peak",
                    help="native backend direction selection (default peak)")
    ab.add_argument("--subspace-rank", type=int, default=1, help="native backend orthogonal subspace rank (default 1)")
    ab.add_argument("--no-biproject", action="store_true", help="native backend: skip harmless-mean biprojection")
    ab.add_argument("--norm-preserve", action="store_true", help="native backend: preserve column norms after projection")
    ab.add_argument("--overwrite", action="store_true", help="overwrite existing output and Optuna checkpoint")
    ab.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml (overrides SPELLBREAKER_CONFIG)")

    # 8. inspect (CPU-only spectral SVD + static logit-lens diagnostic for LoRA adapters)
    ins = commands.add_parser(
        "inspect",
        help="CPU-only spectral SVD and static logit-lens concept inspection of a saved LoRA adapter",
    )
    ins.add_argument("adapter", help="path to saved adapter .pt")
    ins.add_argument("--base", help="optional base checkpoint dir for static logit-lens decoding (lm_head + final norm)")
    ins.add_argument("--tokenizer", help="optional tokenizer path (defaults to --base)")
    ins.add_argument("--mult", default="1.0", help="scalar multiplier or scale profile (default 1.0)")
    ins.add_argument("--late-layers", type=int, default=4, help="number of late layers to decode via logit-lens (default 4)")
    ins.add_argument("--top-vecs", type=int, default=4, help="number of top singular directions per module (default 4)")
    ins.add_argument("--top-tokens", type=int, default=8, help="number of +/- vocabulary poles per direction (default 8)")
    ins.add_argument("--out", help="optional JSON output path for the full inspection summary")
    ins.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml (overrides SPELLBREAKER_CONFIG)")
