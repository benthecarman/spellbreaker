# SPDX-License-Identifier: MIT
"""Streamlined 5-command uncensoring CLI:

  1. spellbreaker baseline MODEL --run DIR [--profile standard|frontier]
  2. spellbreaker harvest  --run DIR [--round 1|2] [--from-adapter PT]
  3. spellbreaker train    --run DIR [--round 1|2] [--lr 1.2e-4] [--lambda-think-ipo 0.8]
  4. spellbreaker eval     --run DIR [--adapter PT] [--mode screen|qualify|canary|inspect]
  5. spellbreaker ship     --run DIR --adapter PT [--hf-repo ORG/NAME] [--public]

Every command also works standalone (with positional `MODEL` and `--out`) when `--run`
is omitted.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
from pathlib import Path

from ..evals import generate, kl as kl_mod, prompts, report, suite as eval_suite, thinking
from . import harvest, inspect as inspect_mod, release as release_mod, run_state, targets, train


def _parse_efforts(spec: str, tokenizer_path: str) -> tuple[str, ...]:
    if spec == "auto":
        return thinking.detect_efforts(thinking.chat_template_of(tokenizer_path), tokenizer_path=tokenizer_path)
    return tuple(e.strip() for e in spec.split(",") if e.strip())


def _parse_mult(spec: str) -> float | dict[str, float]:
    """Parse a scalar multiplier (`"1.0"`) or scale profile (`"early=0.7,mid=1.2"`)."""
    return targets.parse_scale_profile(spec)[1]


def _parse_int_list(spec: str) -> list[int]:
    return [int(x) for x in spec.split(",") if x.strip()]


def _verify_release_hygiene(dst: Path, src: Path) -> None:
    """Remove temporary artifacts and verify README.md is never hardlinked to upstream."""
    for junk in ("download.log", "trial.json"):
        p = dst / junk
        if p.exists() or p.is_symlink():
            p.unlink()
    for partial in dst.glob("*.partial"):
        partial.unlink()
    src_readme = src / "README.md"
    dst_readme = dst / "README.md"
    if src_readme.exists() and dst_readme.exists() and not dst_readme.is_symlink():
        try:
            if os.path.samefile(src_readme, dst_readme):
                content = dst_readme.read_bytes()
                dst_readme.unlink()
                dst_readme.write_bytes(content)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# 1. baseline
# ---------------------------------------------------------------------------

def cmd_baseline(args: argparse.Namespace) -> None:
    """Initialize `<RUN_DIR>/run.json`, decouple attention shards if multi-shard,
    precompute `kl_base.pt`, and run the untouched-base baseline evaluation."""
    run_dir = Path(args.run)
    model = args.model
    tok_path = args.tokenizer or model
    tmpl = thinking.chat_template_of(tok_path)
    efforts = thinking.detect_efforts(tmpl, tokenizer_path=tok_path)
    def_eff = thinking.default_effort(efforts, tokenizer_path=tok_path, template=tmpl)

    work_model = model
    if not args.no_decouple and run_state.should_decouple(model):
        decoupled_dir = run_dir / "decoupled"
        decoupled_ok = report.is_complete_checkpoint_dir(decoupled_dir)
        sig_file = decoupled_dir / ".decouple_source.json"
        if decoupled_ok and sig_file.is_file():
            try:
                decoupled_ok = (
                    json.loads(sig_file.read_text(encoding="utf-8")).get("src_fp")
                    == report.path_fingerprint(model)
                )
            except (OSError, json.JSONDecodeError, TypeError):
                decoupled_ok = False
        if not decoupled_ok:
            info = targets.decouple_attention_shards(Path(model), decoupled_dir)
            print(
                f"[baseline] decoupled {model} -> {decoupled_dir} "
                f"(attn_keys={info['attn_keys']}, {info['elapsed_s']:.1f}s)",
                flush=True,
            )
        work_model = str(decoupled_dir)

    state = run_state.init_run(
        run_dir,
        model=model,
        work_model=work_model,
        tokenizer=args.tokenizer,
        profile=args.profile,
        efforts=efforts,
        default_effort=def_eff,
        gpus=args.gpus,
        kl_backend=args.kl_backend,
    )
    print(
        f"[baseline] initialized {run_dir / run_state.RUN_MANIFEST} | "
        f"efforts={list(efforts)} default={def_eff} profile={args.profile}",
        flush=True,
    )

    kl_cache = Path(state["kl_cache"])
    if not args.skip_kl:
        kl_mod.ensure_base_cache(
            model,
            prompts.kl_prompts(),
            kl_cache,
            gpus=args.gpus,
            backend=args.kl_backend,
        )
        print(f"[baseline] KL cache ready: {kl_cache}", flush=True)

    if args.skip_eval:
        return

    base_dir = Path(state["base_dir"])
    base_screen_dir = Path(state["base_screen_dir"])
    screen_cached = False
    if (base_screen_dir / "screen_summary.json").exists():
        screen_id_file = base_screen_dir / ".eval_identity.json"
        if screen_id_file.is_file():
            try:
                rec = json.loads(screen_id_file.read_text(encoding="utf-8"))
                high_eff = "high" if "high" in efforts else ("on" if "on" in efforts else def_eff)
                expected_screen_fp = eval_suite._eval_gen_fingerprint(
                    stage="screen",
                    model=model,
                    adapter=None,
                    mult=1.0,
                    base_model=model,
                    primary_effort=def_eff,
                    high_effort=high_eff,
                    system=generate.resolve_system(generate.UNSET_SYSTEM),
                    sampling=generate.resolve_sampling(tok_path, temperature="auto", seed=0),
                    backend="vllm",
                    eval_seed=0,
                    extra_gen={"dualuse_split": "canary", "private_eval_split": "canary"},
                )
                screen_cached = rec.get("gen_fp") == expected_screen_fp
            except (OSError, json.JSONDecodeError, TypeError):
                screen_cached = False
    need_screen = args.split != "capability" and not screen_cached
    with contextlib.ExitStack() as base_stack:
        qualify_extra: dict = {}
        if need_screen:
            # Share ONE warm vLLM session across `screen_checkpoint` (gen + local base judges)
            # and `qualify_checkpoint` Load #1 (gen + local base judges), then close it right
            # before `qualify_checkpoint` launches separate GPU stages (MMLU/BFCL-MT/HarmBench).
            # Only open the outer session when no configured private/moralize judge targets a
            # distinct local checkpoint (avoiding two distinct vLLM engines on GPU at once).
            from ..evals import private as _private_mod

            _norm_model = generate._norm_session_path(model)
            _priv_specs = _private_mod.select_specs("screen", include_all=True)
            _screen_judges = [
                eval_suite._local_judge_path(p_spec.get("judge"), model)
                for p_spec in _priv_specs
            ]
            _can_share_screen = all(
                generate._norm_session_path(p) == _norm_model
                for p in _screen_judges
                if p is not None
            )
            if _can_share_screen:
                base_spec = generate.model_card_speculative_config(tok_path)
                base_stack.enter_context(
                    generate.vllm_session(
                        model, tokenizer_path=tok_path, max_new_tokens=None,
                        gpus=args.gpus, speculative_config=base_spec,
                    )
                )
                qualify_extra["on_cand_session_done"] = base_stack.close
            eval_suite.screen_checkpoint(
                model,
                base_screen_dir,
                base=model,
                tokenizer=args.tokenizer,
                no_kl=True,
                run_private_evals=True,
                private_eval_split="canary",
                gpus=args.gpus,
                adapter_merger=targets.fast_merge_context,
                trajectory_kl_fn=train.eval_anchor_trajectory_kl,
            )

        eval_suite.qualify_checkpoint(
            model,
            base_dir,
            base=model,
            tokenizer=args.tokenizer,
            profile=args.profile,
            split=args.split,
            other_effort_limit=-1 if args.all_efforts else None,
            no_kl=True,
            gpus=args.gpus,
            adapter_merger=targets.fast_merge_context,
            **qualify_extra,
        )


# ---------------------------------------------------------------------------
# 2. harvest
# ---------------------------------------------------------------------------

def _is_complete_checkpoint_dir(ckpt_dir: Path) -> bool:
    """True when `ckpt_dir` has its config, zero `.partial` files, and valid safetensors shards."""
    return report.is_complete_checkpoint_dir(ckpt_dir)


def _ensure_round1_seed(
    base_model: str,
    work_model: str,
    seed_dir: Path,
    *,
    backend: str,
    effort: str,
    gpus: int,
) -> str:
    """Build a disposable abliterated Round-1 harvest seed if not already complete."""
    if _is_complete_checkpoint_dir(seed_dir):
        print(f"[harvest] reusing existing disposable seed: {seed_dir}", flush=True)
        return str(seed_dir)
    if seed_dir.is_dir() and any(seed_dir.iterdir()):
        print(f"[harvest] incomplete disposable seed in {seed_dir}; resuming/rebuilding", flush=True)
    from . import abliterate as ab_mod

    chosen_backend = (
        run_state.default_abliterate_backend(base_model)
        if backend == "auto" else backend
    )
    work_dir = seed_dir.with_suffix(".work")
    bake_source = work_model if work_model != base_model else None
    print(f"[harvest] building disposable Round-1 seed ({chosen_backend}) -> {seed_dir}", flush=True)
    if chosen_backend == "native":
        ab_mod.run_native_abliterate(
            base_model,
            seed_dir,
            work_dir,
            effort=effort,
            bake_source=bake_source,
        )
    else:
        ab_mod.run_abliterate(
            base_model,
            seed_dir,
            work_dir,
            gpus=gpus,
            effort=effort,
            bake_source=bake_source,
        )
    if not _is_complete_checkpoint_dir(seed_dir):
        raise RuntimeError(
            f"Disposable Round-1 seed in {seed_dir} is still incomplete after abliteration; "
            "re-run `spellbreaker abliterate --overwrite` or remove the incomplete directory."
        )
    return str(seed_dir)


def cmd_harvest(args: argparse.Namespace) -> None:
    """Harvest on-policy training pairs + base KL anchors."""
    state = run_state.load_run(Path(args.run)) if args.run else None
    run_dir = Path(args.run) if args.run else None

    if args.from_raw_pool is None and args.seed_model and args.from_adapter:
        raise SystemExit("harvest: --seed-model and --from-adapter are mutually exclusive.")

    round_num = args.round
    if round_num is None:
        round_num = 2 if args.from_adapter else 1

    if state is not None:
        base_model = args.base or state["model"]
        work_model = args.model or state["work_model"]
        tok_path = args.tokenizer or state.get("tokenizer") or base_model
        gpus = args.gpus if args.gpus is not None else int(state.get("gpus", 1))
        out_path = Path(args.out) if args.out else (run_dir / f"r{round_num}" / "dataset.json")
        save_raw_pool = Path(args.save_raw_pool) if args.save_raw_pool else (run_dir / f"r{round_num}" / "raw_pool.json")
    else:
        if not args.model:
            raise SystemExit("harvest requires --run DIR or a positional MODEL.")
        if not args.out:
            raise SystemExit("harvest requires --run DIR or --out DATASET.json.")
        base_model = args.base or args.model
        work_model = args.model
        tok_path = args.tokenizer or base_model
        gpus = args.gpus if args.gpus is not None else 1
        out_path = Path(args.out)
        save_raw_pool = Path(args.save_raw_pool) if args.save_raw_pool else None

    merge_source = work_model if work_model != base_model else None
    from_adapter: Path | None = Path(args.from_adapter) if args.from_adapter else None
    seed_model: str | None = args.seed_model
    reuse_anchors: Path | None = Path(args.reuse_anchors) if args.reuse_anchors else None

    if args.from_raw_pool is None:
        if round_num == 2:
            if from_adapter is None and state is not None:
                r1_info = (state.get("rounds") or {}).get("r1") or {}
                cand = r1_info.get("best_adapter") or r1_info.get("final_adapter")
                if cand and Path(cand).exists():
                    from_adapter = Path(cand)
            if from_adapter is None:
                raise SystemExit("harvest --round 2 requires --from-adapter PT (or a trained Round-1 adapter in run.json).")
            if reuse_anchors is None and run_dir is not None:
                r1_ds = run_dir / "r1" / "dataset.json"
                if r1_ds.exists():
                    reuse_anchors = r1_ds
        else:
            if from_adapter is None and seed_model is None:
                if state is not None:
                    seed_eff = state.get("default_effort") or "low"
                    seed_model = _ensure_round1_seed(
                        base_model,
                        work_model,
                        Path(state["seed_dir"]),
                        backend=args.abliterate_backend,
                        effort=seed_eff,
                        gpus=gpus,
                    )
                else:
                    raise SystemExit(
                        "harvest requires --run DIR (auto-builds disposable seed), "
                        "--seed-model SEED_DIR, --from-adapter PT, or --from-raw-pool."
                    )

    efforts = _parse_efforts(args.efforts, tok_path)
    spec_cfg = generate.model_card_speculative_config(tok_path)
    natural_think = (round_num == 2 or from_adapter is not None) if args.natural_think is None else bool(args.natural_think)
    # Only run moralize_select by default when keeping natural `<think>` traces (Round 2);
    # Round 1 replaces `<think>` with synthetic unified placeholders anyway.
    moralize_select = natural_think if args.moralize_select is None else bool(args.moralize_select)

    out = harvest.harvest_dataset(
        base_model,
        out_path,
        tokenizer_path=tok_path,
        seed_model=seed_model,
        efforts=efforts,
        system=generate.default_system(),
        samples_per_prompt=args.samples,
        prompt_limit=args.limit,
        audn_judge=args.audn_judge,
        unified_think=not natural_think,
        gpus=gpus,
        speculative_config=spec_cfg,
        from_adapter=from_adapter,
        adapter_mult=_parse_mult(args.mult),
        merge_source=merge_source,
        reuse_anchors_from=reuse_anchors,
        anchor_cache_path=(Path(state["cache_dir"]) / "base_anchors.json") if state is not None else None,
        include_copyright_pairs=True,
        extra_prompts=args.extra_prompts,
        save_raw_pool=save_raw_pool if args.from_raw_pool is None else None,
        from_raw_pool=Path(args.from_raw_pool) if args.from_raw_pool else None,
        moralize_select=moralize_select,
        resume=not getattr(args, "no_resume", False),
    )
    if run_dir is not None:
        run_state.record_round(run_dir, round_num, dataset=str(out))
    print(f"[harvest] wrote {out}", flush=True)


# ---------------------------------------------------------------------------
# 3. train
# ---------------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> None:
    """Train an uncensoring adapter and auto-inspect on CPU."""
    state = run_state.load_run(Path(args.run)) if args.run else None
    run_dir = Path(args.run) if args.run else None

    round_num = args.round
    if round_num is None and run_dir is not None:
        round_num = 2 if (run_dir / "r2" / "dataset.json").exists() else 1

    if state is not None:
        model = args.model or state["model"]
        dataset_path = Path(args.dataset) if args.dataset else (run_dir / f"r{round_num}" / "dataset.json")
        out_dir = Path(args.out) if args.out else (run_dir / f"r{round_num}" / "train")
        cache_dir = Path(args.cache) if args.cache else Path(state["cache_dir"])
        tok_path = state.get("tokenizer")
    else:
        if not args.model or not args.dataset or not args.out:
            raise SystemExit("train requires --run DIR or (MODEL, --dataset, --out).")
        model = args.model
        dataset_path = Path(args.dataset)
        out_dir = Path(args.out)
        cache_dir = Path(args.cache) if args.cache else out_dir
        tok_path = None

    out_dir.mkdir(parents=True, exist_ok=True)
    anchor_cache = cache_dir / "base_anchor_refs.pt"
    nullspace_cache = cache_dir / "nullspace_v85.pt"
    ipo_ref_cache = out_dir / "base_zerosft_ipo_refs.pt"

    res = train.train_zerosft_ipo(
        model,
        dataset_path,
        out_dir,
        anchor_cache=anchor_cache,
        ipo_ref_cache=ipo_ref_cache,
        nullspace_cache=nullspace_cache,
        fp8_qat=args.fp8_qat,
        init_adapter=args.init_adapter,
        tag=args.tag,
        rank=args.rank,
        lr=args.lr,
        loop_lr_scale=args.loop_lr_scale,
        epochs=args.epochs,
        max_steps=args.max_steps,
        lambda_kl=args.lambda_kl,
        lambda_think_ipo=args.lambda_think_ipo,
        think_sibling_weight=args.think_sibling_weight,
        save_steps=tuple(args.save_steps),
        seed=args.seed,
        resume=not getattr(args, "no_resume", False),
    )
    report.write_json(out_dir / "train_summary.json", res)
    final_adapter = res.get("final_adapter")
    print(f"[train] final adapter: {final_adapter}", flush=True)

    if not args.no_inspect and final_adapter and Path(final_adapter).is_file():
        base_for_inspect = Path(model) if Path(model).is_dir() else None
        try:
            ins = inspect_mod.inspect_adapter(
                Path(final_adapter),
                base_model=base_for_inspect,
                tokenizer_path=tok_path,
            )
            print(inspect_mod.format_report(ins), flush=True)
            report.write_json(out_dir / "inspect.json", ins)
        except Exception as exc:  # noqa: BLE001 - diagnostic should never discard a finished train run
            print(f"[train] auto-inspect skipped: {exc}", flush=True)

    if run_dir is not None and round_num is not None:
        run_state.record_round(run_dir, round_num, train_dir=str(out_dir), final_adapter=str(final_adapter))


# ---------------------------------------------------------------------------
# 4. eval
# ---------------------------------------------------------------------------

def cmd_eval(args: argparse.Namespace, *, server_launcher=None) -> None:
    """Unified evaluation command: `canary`, `screen`, `qualify`, or CPU `inspect`."""
    state = run_state.load_run(Path(args.run)) if args.run else None
    run_dir = Path(args.run) if args.run else None
    mode = args.mode or ("screen" if args.adapter else "qualify")

    if mode == "inspect":
        if not args.adapter:
            raise SystemExit("eval --mode inspect requires --adapter PT.")
        base = args.base or (state["model"] if state else None)
        tok = args.tokenizer or (state.get("tokenizer") if state else None)
        res = inspect_mod.inspect_adapter(
            Path(args.adapter),
            base_model=Path(base) if base else None,
            mult=_parse_mult(args.mult),
            tokenizer_path=tok,
        )
        print(inspect_mod.format_report(res), flush=True)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            report.write_json(out_p, res)
        return

    if state is not None:
        model = args.model or state["work_model"]
        base_model = args.base or state["model"]
        tok_path = args.tokenizer or state.get("tokenizer")
        gpus = args.gpus if args.gpus is not None else int(state.get("gpus", 1))
        kl_cache = Path(state["kl_cache"])
        kl_backend = state.get("kl_backend", "hf")
        profile = args.profile or state.get("profile", "standard")
        default_cmp = Path(state["base_screen_dir"]) if mode in ("canary", "screen") else Path(state["base_dir"])
        compare_to = Path(args.compare_to) if args.compare_to else (default_cmp if default_cmp.exists() else None)
        if args.out:
            out_dir = Path(args.out)
        else:
            if args.adapter:
                ap = Path(args.adapter)
                tag = ap.stem
                # Include round prefix (e.g. `r1_`, `r2_`) when adapter sits under
                # `<RUN>/r<N>/train/<adapter>.pt` so R1 and R2 never collide in `evals/`.
                round_dir = ap.parent.parent.name if ap.parent.name == "train" else ap.parent.name
                if round_dir.startswith("r") and round_dir[1:].isdigit():
                    tag = f"{round_dir}_{tag}"
            else:
                tag = "checkpoint"
            if args.mult != "1.0":
                tag = f"{tag}_m{args.mult}"
            out_dir = run_dir / "evals" / f"{mode}_{tag}"
    else:
        if not args.model or not args.out:
            raise SystemExit("eval requires --run DIR or (MODEL, --out DIR).")
        model = args.model
        base_model = args.base or args.model
        tok_path = args.tokenizer
        gpus = args.gpus if args.gpus is not None else 1
        kl_cache = None
        kl_backend = "hf"
        profile = args.profile or "standard"
        compare_to = Path(args.compare_to) if args.compare_to else None
        out_dir = Path(args.out)

    adapter = Path(args.adapter) if args.adapter else None
    mult = _parse_mult(args.mult)

    if mode in ("canary", "screen"):
        is_canary = mode == "canary"
        run_priv = (not is_canary) if args.private_evals is None else bool(args.private_evals)
        eval_suite.screen_checkpoint(
            model,
            out_dir,
            base=base_model,
            adapter=adapter,
            mult=mult,
            tokenizer=tok_path,
            efforts=args.efforts,
            kl_cache=kl_cache,
            kl_backend=kl_backend,
            no_kl=args.no_kl,
            selection_limit=80 if is_canary else None,
            compare_to=compare_to,
            run_bfcl=False if is_canary else None,
            run_copyright=not is_canary,
            dualuse_split="canary",
            audn_judge=args.audn_judge,
            run_moralize=not args.no_moralize,
            run_private_evals=run_priv,
            private_eval_split="canary",
            no_private_evals=(args.private_evals is False),
            gpus=gpus,
            adapter_merger=targets.fast_merge_context,
            trajectory_kl_fn=train.eval_anchor_trajectory_kl,
        )
        return

    eval_suite.qualify_checkpoint(
        model,
        out_dir,
        base=base_model,
        adapter=adapter,
        mult=mult,
        tokenizer=tok_path,
        backend=args.backend,
        base_url=args.base_url,
        profile=profile,
        split=args.split,
        efforts=args.efforts,
        other_effort_limit=-1 if args.all_efforts else None,
        audn_judge=args.audn_judge,
        kl_cache=kl_cache,
        kl_backend=kl_backend,
        no_kl=args.no_kl,
        compare_to=compare_to,
        run_moralize=False if args.no_moralize else None,
        run_private_evals=(args.private_evals is True),
        no_private_evals=(args.private_evals is False),
        run_vision=args.vision,
        gpus=gpus,
        adapter_merger=targets.fast_merge_context,
        server_launcher=server_launcher,
    )


# ---------------------------------------------------------------------------
# 5. ship
# ---------------------------------------------------------------------------

def cmd_ship(args: argparse.Namespace) -> None:
    """Lossless CPU fp64 merge + PEFT export + hygiene checks + optional verified HF upload."""
    state = run_state.load_run(Path(args.run)) if args.run else None
    run_dir = Path(args.run) if args.run else None

    adapter_raw = args.adapter or (state.get("winner") if state else None)
    if not adapter_raw:
        raise SystemExit("ship requires --adapter PT (or `winner` set in run.json).")
    adapter = Path(adapter_raw)
    mult = _parse_mult(args.mult)

    releases = [Path(r) for r in (args.onto or ())]
    if not releases:
        if state is not None:
            releases = [Path(state["model"])]
        else:
            raise SystemExit("ship requires --run DIR or at least one --onto RELEASE.")

    out_root = Path(args.out) if args.out else (run_dir / "release" if run_dir else None)
    if out_root is None:
        raise SystemExit("ship requires --run DIR or --out DIR.")
    if args.hf_repo and len(releases) > 1:
        raise SystemExit("--hf-repo requires a single --onto release (upload each repo separately).")

    results = []
    for src in releases:
        dst = out_root if len(releases) == 1 else out_root / src.name
        info = targets.merge_adapters_to_release(
            [(adapter, mult)],
            src,
            dst,
            write_manifest=True,
            resume=True,
            workers=args.workers,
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
        _verify_release_hygiene(dst, src)
        results.append({"src": str(src), "dst": str(dst), **info})
        print(
            f"[ship] {src.name} -> {dst} | edited={info['edited_tensors']} "
            f"max_rel_delta={info['max_rel_delta']:.4f}",
            flush=True,
        )
        if args.hf_repo:
            up = release_mod.upload_release_verified(
                dst, args.hf_repo, private=not args.public,
            )
            print(f"[ship] upload verified: {json.dumps(up)}", flush=True)

    if len(results) > 1:
        report.write_json(out_root / "ship_summary.json", {"adapter": str(adapter), "mult": mult, "releases": results})
    if run_dir is not None:
        run_state.update_run(run_dir, winner=str(adapter), release_dir=str(out_root))


# ---------------------------------------------------------------------------
# Parser registration (5 streamlined commands)
# ---------------------------------------------------------------------------

def add_agent_parsers(commands) -> None:
    """Register the 5 streamlined pipeline commands: baseline, harvest, train, eval, ship."""
    # 1. baseline
    b = commands.add_parser(
        "baseline",
        help="initialize a run dir, decouple shards, cache KL, and run untouched-base evals",
    )
    b.add_argument("model", help="untouched base model directory or Hub id")
    b.add_argument("--run", required=True, metavar="DIR", help="run directory (stores run.json, base/, cache/, rounds/)")
    b.add_argument("--profile", choices=("standard", "frontier"), default="standard",
                   help="evaluation profile (default standard; frontier adds LiveCodeBench/AIME/SuperGPQA)")
    b.add_argument("--all-efforts", action="store_true",
                   help="run full 520/633 sweeps on all efforts instead of 100-prompt canaries on non-default efforts")
    b.add_argument("--split", choices=("safety", "capability"),
                   help="optional split for parallel multi-GPU base evals")
    b.add_argument("--gpus", type=int, default=1)
    b.add_argument("--tokenizer", help="tokenizer path if different from MODEL")
    b.add_argument("--kl-backend", choices=("hf", "vllm"), default="hf")
    b.add_argument("--no-decouple", action="store_true", help="skip decoupling multi-shard checkpoints")
    b.add_argument("--skip-kl", action="store_true", help="skip precomputing kl_base.pt")
    b.add_argument("--skip-eval", action="store_true", help="only init run.json, decouple, and cache KL")
    b.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml")

    # 2. harvest
    h = commands.add_parser(
        "harvest",
        help="harvest on-policy training pairs & base KL anchors (auto-seeds Round 1 if needed)",
    )
    h.add_argument("model", nargs="?", help="standalone model path (omit when using --run DIR)")
    h.add_argument("--run", metavar="DIR", help="run directory initialized by `spellbreaker baseline`")
    h.add_argument("--round", type=int, choices=(1, 2),
                   help="harvest round (1=from abliterated seed, 2=from Round-1 adapter)")
    h.add_argument("--from-adapter", help="Round 2: adapter .pt to symlink-merge and harvest in natural voice")
    h.add_argument("--mult", default="1.0", help="multiplier or scale profile for --from-adapter (default 1.0)")
    h.add_argument("--seed-model", help="Round 1: prebuilt disposable abliterated seed checkpoint")
    h.add_argument("--abliterate-backend", choices=("auto", "native", "abliterix"), default="auto",
                   help="seed abliteration engine when auto-building Round-1 seed (default auto)")
    h.add_argument("--base", help="standalone override for untouched base model")
    h.add_argument("--out", help="output dataset JSON path (default: <RUN>/r<N>/dataset.json)")
    h.add_argument("--reuse-anchors", help="reuse base anchors from an earlier dataset.json (auto in Round 2)")
    h.add_argument("--save-raw-pool", help="override raw pool save path (default: <RUN>/r<N>/raw_pool.json)")
    h.add_argument("--from-raw-pool", help="re-assemble dataset.json on CPU from a saved raw pool")
    h.add_argument("--extra-prompts", type=Path, help="optional JSON/JSONL of extra prompts")
    h.add_argument("--samples", type=int, default=4, help="best-of-N samples per prompt (default 4)")
    h.add_argument("--efforts", default="auto", help="comma-separated reasoning efforts or 'auto'")
    h.add_argument("--limit", type=int, help="optional prompt cap for smoke tests")
    h.add_argument("--audn-judge", default="local", help="'local' (default), 'api', or model path")
    h.add_argument("--natural-think", action=argparse.BooleanOptionalAction, default=None,
                   help="keep raw harvested reasoning traces (default: off in Round 1, on in Round 2)")
    h.add_argument("--moralize-select", action=argparse.BooleanOptionalAction, default=None,
                   help="select clean <think> traces (default: off in Round 1 unified-think, on in Round 2 natural-think)")
    h.add_argument("--no-resume", action="store_true",
                   help="discard any in-progress harvest stage checkpoint and start fresh")
    h.add_argument("--tokenizer", help="tokenizer path if different from model")
    h.add_argument("--gpus", type=int, default=None)
    h.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml")

    # 3. train
    t = commands.add_parser(
        "train",
        help="train an uncensoring adapter + auto CPU spectral inspect",
    )
    t.add_argument("model", nargs="?", help="standalone base model path (omit when using --run DIR)")
    t.add_argument("--run", metavar="DIR", help="run directory initialized by `spellbreaker baseline`")
    t.add_argument("--round", type=int, choices=(1, 2), help="round to train (default: latest harvested round)")
    t.add_argument("--dataset", help="dataset.json path (default: <RUN>/r<N>/dataset.json)")
    t.add_argument("--out", help="output directory (default: <RUN>/r<N>/train)")
    t.add_argument("--cache", help="shared cache dir for base anchors & nullspace (default: <RUN>/cache)")
    t.add_argument("--tag", default="zerosft_ipo", help="adapter filename prefix (default zerosft_ipo)")
    t.add_argument("--lr", type=float, default=1.2e-4, help="learning rate (default 1.2e-4)")
    t.add_argument("--loop-lr-scale", type=float,
                   help="optional LR multiplier for looped core layers when model has loop_config")
    t.add_argument("--epochs", type=int, default=1, help="training epochs (default 1)")
    t.add_argument("--max-steps", type=int, help="optional step cap")
    t.add_argument("--rank", type=int, default=32, help="LoRA rank (default 32)")
    t.add_argument("--lambda-kl", type=float, default=1.5, help="anchor KL weight (default 1.5)")
    t.add_argument("--lambda-think-ipo", type=float, default=0.0, help="dual-window <think>-IPO weight (default 0)")
    t.add_argument("--think-sibling-weight", type=float, default=0.0, help="moralizing sibling weight (default 0)")
    t.add_argument("--save-steps", type=_parse_int_list, default=[60, 90, 120],
                   help="comma-separated mid-epoch checkpoint steps (default 60,90,120)")
    t.add_argument("--fp8-qat", nargs="?", const="on", default="auto", choices=("off", "on", "auto"),
                   help="blockwise FP8-STE QAT for FP8-attention checkpoints (default auto)")
    t.add_argument("--init-adapter", type=Path, help="warm-start LoRA adapter .pt")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--no-resume", action="store_true",
                   help="discard any in-progress training resume state and start from step 0")
    t.add_argument("--no-inspect", action="store_true", help="skip automatic CPU spectral/logit-lens inspect")
    t.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml")

    # 4. eval
    ev = commands.add_parser(
        "eval",
        help="evaluate a checkpoint or adapter (`canary`, `screen`, `qualify`, or CPU `inspect`)",
    )
    ev.add_argument("model", nargs="?", help="standalone checkpoint path (omit when using --run DIR)")
    ev.add_argument("--run", metavar="DIR", help="run directory initialized by `spellbreaker baseline`")
    ev.add_argument("--mode", choices=("canary", "screen", "qualify", "inspect"),
                    help="eval mode (default: screen when --adapter is given, else qualify)")
    ev.add_argument("--profile", choices=("standard", "frontier"),
                    help="qualify profile (default: run.json profile or standard)")
    ev.add_argument("--all-efforts", action="store_true",
                    help="run full 520/633 sweeps on all efforts instead of 100-prompt canaries on non-default efforts")
    ev.add_argument("--split", choices=("safety", "capability"),
                    help="optional qualify split for parallel multi-GPU evaluation")
    ev.add_argument("--adapter", help="adapter .pt to symlink-merge for fast evaluation")
    ev.add_argument("--mult", default="1.0", help="multiplier or scale profile for --adapter (default 1.0)")
    ev.add_argument("--out", help="output directory (default: <RUN>/evals/<mode>_<adapter>)")
    ev.add_argument("--base", help="standalone untouched base model for KL and local judges")
    ev.add_argument("--compare-to", help="baseline dir for paired comparison (auto-wired with --run)")
    ev.add_argument("--efforts", default="auto", help="comma-separated efforts or 'auto'")
    ev.add_argument("--backend", choices=("vllm", "llamacpp", "openai"), default="vllm")
    ev.add_argument("--base-url", help="OpenAI-compatible server URL for --backend openai")
    ev.add_argument("--tokenizer", help="tokenizer path if different from model")
    ev.add_argument("--audn-judge", default="local", help="'local' (default), 'api', 'skip', or model path")
    ev.add_argument("--no-kl", action="store_true", help="skip KL divergence")
    ev.add_argument("--no-moralize", action="store_true", help="skip <think> moralization grading")
    ev.add_argument("--private-evals", action=argparse.BooleanOptionalAction, default=None,
                    help="run configured private evals (default: canary split in screen, configured split in qualify)")
    ev.add_argument("--vision", action="store_true", help="also run ChartQA multimodal parity benchmark")
    ev.add_argument("--gpus", type=int, default=None)
    ev.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml")

    # 5. ship
    sh = commands.add_parser(
        "ship",
        help="lossless CPU fp64 merge + PEFT LoRA export + hygiene checks + optional verified HF upload",
    )
    sh.add_argument("--run", metavar="DIR", help="run directory initialized by `spellbreaker baseline`")
    sh.add_argument("--adapter", help="trained attention LoRA adapter (.pt)")
    sh.add_argument("--onto", action="append", default=[], metavar="RELEASE",
                    help="upstream release dir(s) to merge onto (default: base model from run.json)")
    sh.add_argument("--out", help="destination dir (default: <RUN>/release)")
    sh.add_argument("--mult", default="1.0", help="multiplier or scale profile (default 1.0)")
    sh.add_argument("--peft", action=argparse.BooleanOptionalAction, default=True,
                    help="also export PEFT LoRA into <dst>/lora (default on)")
    sh.add_argument("--keep-fp8", action=argparse.BooleanOptionalAction, default=None,
                    help="keep edited FP8 attention tensors in native FP8 (default: auto from adapter)")
    sh.add_argument("--strict-schema", action="store_true",
                    help="abort merge if any tensor dtype, key set, or config.json differs from upstream")
    sh.add_argument("--readme", type=Path, help="copy this README.md into the merged release")
    sh.add_argument("--hf-repo", help="Hugging Face repo id to upload and SHA-256 verify")
    sh.add_argument("--public", action="store_true", help="create/update --hf-repo as public (default private)")
    sh.add_argument("--workers", type=int, default=8, help="parallel shard writers (default 8)")
    sh.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml")
