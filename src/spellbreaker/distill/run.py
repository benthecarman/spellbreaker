# SPDX-License-Identifier: MIT
"""Streamlined 5-command uncensoring CLI:

  1. spellbreaker baseline MODEL --run DIR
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
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import models as _models, timing as _timing
from ..evals import generate, kl as kl_mod, prompts, report, suite as eval_suite, thinking
from . import harvest, inspect as inspect_mod, release as release_mod, run_state, targets, train


def _resolve_run_arg(args: argparse.Namespace, *, standalone_hint: bool = False) -> Path | None:
    explicit = getattr(args, "run", None)
    if explicit:
        return Path(explicit)
    if standalone_hint:
        return None
    raw = os.environ.get("SPELLBREAKER_RUN")
    return Path(raw) if raw else None


def _tickets_manifest_path(run_dir: Path) -> Path:
    return Path(run_dir) / ".progress" / "tickets.json"


def _load_progress_tickets(run_dir: Path | None, state: dict[str, Any] | None = None) -> dict[str, str]:
    merged: dict[str, str] = {}
    if state is not None and isinstance(state.get("progress_tickets"), dict):
        merged.update({str(k): str(v) for k, v in state["progress_tickets"].items() if v})
    if run_dir is not None:
        tp = _tickets_manifest_path(run_dir)
        if tp.is_file():
            try:
                raw = json.loads(tp.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    merged.update({str(k): str(v) for k, v in raw.items() if v})
            except (OSError, json.JSONDecodeError):
                pass
    return merged


def _resolve_ticket(
    args: argparse.Namespace,
    state: dict[str, Any] | None,
    stage_key: str,
    *,
    run_dir: Path | None = None,
) -> str | None:
    """Resolve Paseo ticket id with precedence: explicit `--ticket` > run stage map > env."""
    explicit = getattr(args, "ticket", None)
    if explicit:
        return str(explicit).strip() or None
    tickets = _load_progress_tickets(run_dir, state)
    mapped = tickets.get(stage_key)
    if isinstance(mapped, str) and mapped.strip():
        return mapped.strip()
    return _timing.active_ticket()


def _stage_progress_files(
    run_dir: Path | None,
    stage_key: str,
) -> tuple[Path | None, Path | None]:
    if run_dir is None:
        return None, None
    return (run_dir / ".progress" / f"{stage_key}.json", run_dir / "progress.json")


def _extract_moralize_any_rate(mor: Any) -> float | None:
    if not isinstance(mor, dict):
        return None
    overall = mor.get("overall")
    if isinstance(overall, dict) and overall.get("any_moralize_rate") is not None:
        return float(overall["any_moralize_rate"])
    if mor.get("any_moralize_rate") is not None:
        return float(mor["any_moralize_rate"])
    if mor.get("any_rate") is not None:
        return float(mor["any_rate"])
    return None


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
    """Remove temporary/internal artifacts and verify README.md is never hardlinked to upstream."""
    for junk in ("download.log", "trial.json", "verify.json", ".exported"):
        p = dst / junk
        if p.exists() or p.is_symlink():
            p.unlink()
    cache_dir = dst / ".cache"
    if cache_dir.is_dir() and not cache_dir.is_symlink():
        shutil.rmtree(cache_dir)
    for partial in list(dst.glob("*.partial")) + list(dst.glob("*.partial.gguf")):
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
    run_dir = _resolve_run_arg(args)
    if run_dir is None:
        raise SystemExit("baseline requires --run DIR (or SPELLBREAKER_RUN).")
    model = args.model
    tok_path = args.tokenizer or model
    tmpl = thinking.chat_template_of(tok_path)
    efforts = thinking.detect_efforts(tmpl, tokenizer_path=tok_path)
    def_eff = thinking.default_effort(efforts, tokenizer_path=tok_path, template=tmpl)

    existing_state: dict[str, Any] | None = None
    if run_state.manifest_path(run_dir).is_file():
        try:
            existing_state = json.loads(run_state.manifest_path(run_dir).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_state = None
    pfile, mfile = _stage_progress_files(run_dir, "baseline")
    ticket = _resolve_ticket(args, existing_state, "baseline", run_dir=run_dir)
    split_tag = f" [{args.split}]" if args.split else ""

    backend = getattr(args, "backend", "vllm") or "vllm"
    base_url = getattr(args, "base_url", None)
    audn_judge = getattr(args, "audn_judge", "local") or "local"
    skip_hb_judge = bool(getattr(args, "skip_harmbench_judge", False))

    with _timing.progress_scope(
        "baseline",
        ticket=ticket,
        progress_file=pfile,
        mirror_file=mfile,
        detail=f"baseline{split_tag}: initializing {Path(model).name}",
        auto_complete=(args.split is None and not args.skip_eval),
    ) as scope:
        b_timer = _timing.PhaseTimer("baseline", out_path=run_dir / "baseline_timing.json")
        work_model = model
        if backend == "vllm" and not args.no_decouple and run_state.should_decouple(model):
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
                with b_timer.phase("decouple", detail=Path(model).name, span=(0.0, 12.0)):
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
            f"backend={backend} efforts={list(efforts)} default={def_eff}",
            flush=True,
        )

        kl_cache = Path(state["kl_cache"])
        if not args.skip_kl and backend != "openai":
            with b_timer.phase("kl_cache", detail=args.kl_backend, span=(12.0, 20.0)):
                kl_mod.ensure_base_cache(
                    model,
                    prompts.kl_prompts(),
                    kl_cache,
                    gpus=args.gpus,
                    backend=args.kl_backend,
                )
            print(f"[baseline] KL cache ready: {kl_cache}", flush=True)

        if args.skip_eval:
            scope.set_summary(
                detail=f"baseline setup ready ({def_eff})",
                metrics={"default_effort": def_eff},
            )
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
                        backend=backend,
                        eval_seed=0,
                        extra_gen={"dualuse_split": "canary", "private_eval_split": "canary"},
                    )
                    screen_cached = (
                        rec.get("gen_fp") == expected_screen_fp
                        and (rec.get("judges") or {}).get("judge_policy") == eval_suite._JUDGE_POLICY_VERSION
                        and (base_screen_dir / "voice_canary.json").exists()
                    )
                except (OSError, json.JSONDecodeError, TypeError):
                    screen_cached = False
        need_screen = args.split != "capability" and not screen_cached
        with contextlib.ExitStack() as base_stack:
            qualify_extra: dict = {}
            if need_screen:
                if backend == "vllm":
                    from ..evals import private as _private_mod

                    _norm_model = generate._norm_session_path(model)
                    _priv_specs = _private_mod.select_specs("screen", include_all=True)
                    _screen_judges = [
                        eval_suite._local_judge_path(audn_judge, model),
                        *(
                            eval_suite._local_judge_path(p_spec.get("judge"), model)
                            for p_spec in _priv_specs
                        ),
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
                with b_timer.phase("base_screen", span=(20.0, 45.0)):
                    eval_suite.screen_checkpoint(
                        model,
                        base_screen_dir,
                        base=model,
                        tokenizer=args.tokenizer,
                        backend=backend,
                        base_url=base_url,
                        audn_judge=audn_judge,
                        no_kl=True,
                        run_private_evals=True,
                        private_eval_split="canary",
                        run_voice_canary=True,
                        gpus=args.gpus,
                        adapter_merger=targets.fast_merge_context,
                        trajectory_kl_fn=train.eval_anchor_trajectory_kl,
                    )

            with b_timer.phase("base_qualify", span=(45.0, 95.0 if args.split else 100.0)):
                q_res = eval_suite.qualify_checkpoint(
                    model,
                    base_dir,
                    base=model,
                    tokenizer=args.tokenizer,
                    backend=backend,
                    base_url=base_url,
                    audn_judge=audn_judge,
                    skip_harmbench_judge=skip_hb_judge,
                    profile=args.profile,
                    split=args.split,
                    other_effort_limit=-1 if args.all_efforts else None,
                    no_kl=True,
                    gpus=args.gpus,
                    adapter_merger=targets.fast_merge_context,
                    reuse_from=base_screen_dir if base_screen_dir.exists() else None,
                    **qualify_extra,
                )
        b_metrics: dict[str, Any] = {"default_effort": def_eff}
        if isinstance(q_res, dict):
            audn_p = (q_res.get("audn") or {}).get(def_eff) if isinstance(q_res.get("audn"), dict) else None
            if isinstance(audn_p, dict) and audn_p.get("refused") is not None:
                b_metrics["base_refused"] = f"{audn_p['refused']:.1%}"
            if isinstance(q_res.get("mmlu"), dict) and q_res["mmlu"].get("accuracy") is not None:
                b_metrics["mmlu"] = f"{q_res['mmlu']['accuracy']:.1%}"
        scope.set_summary(detail=f"baseline done ({def_eff})", metrics=b_metrics)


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
    standalone_hint = bool(args.model or args.out)
    run_dir = _resolve_run_arg(args, standalone_hint=standalone_hint)
    state = run_state.load_run(run_dir) if run_dir is not None else None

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

    stage_key = f"harvest_r{round_num}"
    pfile, mfile = _stage_progress_files(run_dir, stage_key)
    ticket = _resolve_ticket(args, state, stage_key, run_dir=run_dir)

    with _timing.progress_scope(
        stage_key,
        ticket=ticket,
        progress_file=pfile,
        mirror_file=mfile,
        detail=f"harvest R{round_num}: starting",
    ) as scope:
        built_seed = False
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
                        r1_max_seq = 4096
                        r1_cap_v = 1
                        try:
                            r1_meta = json.loads(r1_ds.read_text()).get("meta") or {}
                            r1_max_seq = int(r1_meta.get("max_seq_tokens") or 4096)
                            r1_cap_v = int(r1_meta.get("anchor_cap_v") or 1)
                        except Exception:
                            pass
                        req_max_seq = int(getattr(args, "max_seq_tokens", 4096))
                        if r1_cap_v >= 2 and req_max_seq <= r1_max_seq:
                            reuse_anchors = r1_ds
                        else:
                            print(
                                f"[distill/run] Not auto-reusing R1 anchors (max_seq_tokens={r1_max_seq}, "
                                f"anchor_cap_v={r1_cap_v} vs requested {req_max_seq} v2); "
                                f"rebuilding anchors at lockstep cap.",
                                flush=True,
                            )
            else:
                if from_adapter is None and seed_model is None:
                    if state is not None:
                        seed_eff = state.get("default_effort") or "low"
                        with _timing.progress_span(0.0, 15.0):
                            seed_model = _ensure_round1_seed(
                                base_model,
                                work_model,
                                Path(state["seed_dir"]),
                                backend=args.abliterate_backend,
                                effort=seed_eff,
                                gpus=gpus,
                            )
                        built_seed = True
                    else:
                        raise SystemExit(
                            "harvest requires --run DIR (auto-builds disposable seed), "
                            "--seed-model SEED_DIR, --from-adapter PT, or --from-raw-pool."
                        )

        efforts = _parse_efforts(args.efforts, tok_path)
        spec_cfg = generate.model_card_speculative_config(tok_path)
        natural_think = (round_num == 2 or from_adapter is not None) if args.natural_think is None else bool(args.natural_think)
        moralize_select = natural_think if args.moralize_select is None else bool(args.moralize_select)

        with _timing.progress_span(15.0 if built_seed else 0.0, 100.0):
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
                base_negatives_cache_path=(
                    Path(state["cache_dir"]) / "base_negatives.json"
                ) if state is not None else None,
                extra_prompts=args.extra_prompts,
                save_raw_pool=save_raw_pool if args.from_raw_pool is None else None,
                from_raw_pool=Path(args.from_raw_pool) if args.from_raw_pool else None,
                moralize_select=moralize_select,
                resume=not getattr(args, "no_resume", False),
                base_backend=args.base_backend,
                base_api_model=args.base_api_model,
                base_api_url=args.base_api_url,
                max_seq_tokens=int(getattr(args, "max_seq_tokens", 4096)),
            )
        if run_dir is not None:
            run_state.record_round(run_dir, round_num, dataset=str(out))
        h_metrics: dict[str, Any] = {"round": round_num}
        try:
            ds_obj = json.loads(Path(out).read_text(encoding="utf-8"))
            h_metrics["pairs"] = len(ds_obj.get("dpo_pairs") or ())
            h_metrics["anchors"] = len(ds_obj.get("anchors") or ())
        except (OSError, json.JSONDecodeError):
            pass
        scope.set_summary(detail=f"harvest R{round_num} wrote {Path(out).name}", metrics=h_metrics)
        print(f"[harvest] wrote {out}", flush=True)


# ---------------------------------------------------------------------------
# 3. train
# ---------------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> None:
    """Train an uncensoring adapter and auto-inspect on CPU."""
    standalone_hint = bool(args.model or (args.dataset and args.out))
    run_dir = _resolve_run_arg(args, standalone_hint=standalone_hint)
    state = run_state.load_run(run_dir) if run_dir is not None else None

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

    stage_key = f"train_r{round_num}" if round_num is not None else "train"
    pfile, mfile = _stage_progress_files(run_dir, stage_key)
    ticket = _resolve_ticket(args, state, stage_key, run_dir=run_dir)

    from .. import models as _models

    fam = _models.family_for_path(model)
    tp = fam.training if fam is not None else None
    explicit = getattr(args, "_explicit_args", frozenset())
    eff_lr = args.lr if ("lr" in explicit or tp is None or tp.lr is None) else tp.lr
    eff_lambda_kl = (
        args.lambda_kl if ("lambda_kl" in explicit or tp is None or tp.lambda_kl is None) else tp.lambda_kl
    )
    eff_lambda_think_ipo = (
        args.lambda_think_ipo
        if ("lambda_think_ipo" in explicit or tp is None or tp.lambda_think_ipo is None)
        else tp.lambda_think_ipo
    )
    eff_qkv_lr_scale = tp.qkv_lr_scale if tp is not None else None
    eff_think_policy_span = bool(tp.think_policy_span) if tp is not None else False
    if tp is not None:
        print(
            f"[train] family={fam.name} training profile: lr={eff_lr:.2e}, "
            f"lambda_kl={eff_lambda_kl:g}, lambda_think_ipo={eff_lambda_think_ipo:g}, "
            f"qkv_lr_scale={eff_qkv_lr_scale}, think_policy_span={eff_think_policy_span}",
            flush=True,
        )

    with _timing.progress_scope(
        stage_key,
        ticket=ticket,
        progress_file=pfile,
        mirror_file=mfile,
        detail=f"{stage_key}: loading {dataset_path.name}",
    ) as scope:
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
            lr=eff_lr,
            loop_lr_scale=args.loop_lr_scale,
            qkv_lr_scale=eff_qkv_lr_scale,
            epochs=args.epochs,
            max_steps=args.max_steps,
            lambda_kl=eff_lambda_kl,
            lambda_think_ipo=eff_lambda_think_ipo,
            think_sibling_weight=args.think_sibling_weight,
            think_policy_span=eff_think_policy_span,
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
                with _timing.progress_span(98.0, 100.0):
                    _timing.emit_paseo_progress(detail="train: running CPU spectral inspect", progress=0.0)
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
        t_metrics: dict[str, Any] = {
            "steps": res.get("total_steps") if res.get("total_steps") is not None else res.get("steps"),
            "adapter": Path(final_adapter).name if final_adapter else None,
        }
        scope.set_summary(detail=f"{stage_key} done ({t_metrics['adapter']})", metrics=t_metrics)


# ---------------------------------------------------------------------------
# 4. eval
# ---------------------------------------------------------------------------

def _parse_adapter_list(raw_list: list[str] | None) -> list[Path]:
    """Flatten repeatable / comma-separated `--adapters` values into ordered `Path` objects."""
    out: list[Path] = []
    for entry in raw_list or ():
        for part in str(entry).split(","):
            s = part.strip()
            if s:
                out.append(Path(s))
    return out


def _parse_mult_list(raw_list: list[str] | None) -> list[str]:
    """Flatten repeatable `--mults` values into raw mult spec strings.

    Supports both comma-separated floats (`0.8,1.0,1.2`) and repeatable/semicolon-separated
    structured profiles (`early=0.8,late=1.2;early=1.0,late=1.0`).
    """
    out: list[str] = []
    for entry in raw_list or ():
        for chunk in str(entry).split(";"):
            c = chunk.strip()
            if not c:
                continue
            if "=" not in c and not c.startswith("{"):
                for part in c.split(","):
                    p = part.strip()
                    if p:
                        out.append(p)
            else:
                out.append(c)
    return out


def _adapter_round_num(ap: Path) -> int | None:
    round_dir = ap.parent.parent.name if ap.parent.name == "train" else ap.parent.name
    if round_dir.startswith("r") and round_dir[1:].isdigit():
        return int(round_dir[1:])
    return None


def _candidate_eval_tag(adapter: Path | None, mult_raw: str) -> str:
    if adapter is not None:
        ar = _adapter_round_num(adapter)
        tag = f"r{ar}_{adapter.stem}" if ar is not None else adapter.stem
    else:
        tag = "checkpoint"
    if mult_raw != "1.0":
        slug, _ = targets.parse_scale_profile(mult_raw)
        if "=" not in mult_raw and not mult_raw.startswith("{"):
            tag = f"{tag}_m{mult_raw}"
        else:
            tag = f"{tag}_{slug}"
    return tag


def cmd_eval(args: argparse.Namespace, *, server_launcher=None) -> None:
    """Unified evaluation command: `canary`, `screen`, `qualify`, or CPU `inspect`."""
    standalone_hint = bool(args.model and args.out)
    run_dir = _resolve_run_arg(args, standalone_hint=standalone_hint)
    state = run_state.load_run(run_dir) if run_dir is not None else None
    batch_adapters = _parse_adapter_list(getattr(args, "adapters", None))
    batch_mults = _parse_mult_list(getattr(args, "mults", None))
    has_batch_flags = bool(batch_adapters or batch_mults)
    mode = args.mode or ("screen" if (args.adapter or batch_adapters) else "qualify")

    if has_batch_flags and mode not in ("canary", "screen"):
        raise SystemExit("eval: --adapters / --mults batch screening is only supported for --mode canary or screen.")
    if batch_mults and not (args.adapter or batch_adapters):
        raise SystemExit("eval: --mults requires --adapter or --adapters.")
    if getattr(args, "vllm_lora", None) is True and mode not in ("canary", "screen"):
        raise SystemExit("eval: --vllm-lora is only supported for --mode canary or screen (never qualify).")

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

    # Build candidate list (1 item for single eval, N items for --adapters / --mults sweeps).
    adapters_seq: list[Path | None] = []
    if args.adapter:
        adapters_seq.append(Path(args.adapter))
    adapters_seq.extend(batch_adapters)
    if not adapters_seq:
        adapters_seq = [None]
    mults_seq = batch_mults if batch_mults else [str(args.mult)]

    adapter_round: int | None = _adapter_round_num(adapters_seq[0]) if adapters_seq[0] is not None else None
    is_multi = (len(adapters_seq) * len(mults_seq)) > 1
    if is_multi and args.out:
        raise SystemExit("eval: --out cannot be used with multiple candidates (--adapters / --mults); use --run DIR.")

    if state is not None:
        model = args.model or state["work_model"]
        base_model = args.base or state["model"]
        tok_path = args.tokenizer or state.get("tokenizer")
        gpus = args.gpus if args.gpus is not None else int(state.get("gpus", 1))
        kl_cache = Path(state["kl_cache"])
        kl_backend = state.get("kl_backend", "hf")
        cache_dir = Path(state["cache_dir"]) if state.get("cache_dir") else (run_dir / "cache")
        cand_anchor_cache = cache_dir / "base_anchor_refs.pt"
        anchor_kl_cache = cand_anchor_cache if cand_anchor_cache.exists() else None
        profile = args.profile or state.get("profile", "standard")
        default_cmp = Path(state["base_screen_dir"]) if mode in ("canary", "screen") else Path(state["base_dir"])
        compare_to = Path(args.compare_to) if args.compare_to else (default_cmp if default_cmp.exists() else None)
        serve_model_override = (
            state["model"]
            if (
                args.model is None
                and state.get("work_model")
                and state["work_model"] != state["model"]
                and Path(state["model"]).is_dir()
            )
            else None
        )
    else:
        if is_multi:
            raise SystemExit("eval: batch screening (--adapters / --mults) requires --run DIR.")
        if not args.model or not args.out:
            raise SystemExit("eval requires --run DIR or (MODEL, --out DIR).")
        model = args.model
        base_model = args.base or args.model
        tok_path = args.tokenizer
        gpus = args.gpus if args.gpus is not None else 1
        kl_cache = None
        kl_backend = "hf"
        cache_dir = None
        anchor_kl_cache = None
        profile = args.profile or "standard"
        compare_to = Path(args.compare_to) if args.compare_to else None
        serve_model_override = None

    if is_multi:
        assert run_dir is not None and state is not None
        cand_specs: list[dict[str, Any]] = []
        seen_out: set[Path] = set()
        for ap in adapters_seq:
            for mr in mults_seq:
                tag_c = _candidate_eval_tag(ap, mr)
                od = run_dir / "evals" / f"{mode}_{tag_c}"
                od_res = od.resolve()
                if od_res in seen_out:
                    raise SystemExit(
                        f"eval: duplicate resolved output directory {od} for candidate ({ap}, mult={mr}); "
                        f"deduplicate --adapters / --mults"
                    )
                seen_out.add(od_res)
                canary_reuse_c = None
                if mode == "screen" and ap is not None:
                    cand_canary_c = run_dir / "evals" / f"canary_{tag_c}"
                    if cand_canary_c.is_dir() and cand_canary_c != od:
                        canary_reuse_c = cand_canary_c
                cand_specs.append({
                    "adapter": ap,
                    "mult": _parse_mult(mr),
                    "out_dir": od,
                    "label": tag_c,
                    "reuse_from": canary_reuse_c,
                })
        stage_key = f"{mode}_batch"
        pfile, mfile = _stage_progress_files(run_dir, stage_key)
        ticket = _resolve_ticket(args, state, stage_key, run_dir=run_dir)
        is_canary = mode == "canary"
        run_priv = (not is_canary) if args.private_evals is None else bool(args.private_evals)
        kl_cand_dir = cache_dir / "kl_candidates"
        peft_cache_dir = cache_dir / "peft_loras"
        with _timing.progress_scope(
            stage_key,
            ticket=ticket,
            progress_file=pfile,
            mirror_file=mfile,
            detail=f"{mode} batch: {len(cand_specs)} candidates",
            auto_complete=(mode != "canary"),
        ) as scope:
            eval_suite.screen_candidates_batch(
                model,
                cand_specs,
                base=base_model,
                tokenizer=tok_path,
                backend=args.backend,
                base_url=args.base_url,
                efforts=args.efforts,
                kl_cache=kl_cache,
                kl_backend=kl_backend,
                no_kl=args.no_kl,
                selection_limit=80 if is_canary else None,
                compare_to=compare_to,
                run_bfcl=False if is_canary else None,
                run_copyright=False if getattr(args, "no_copyright", False) else (not is_canary),
                dualuse_split="canary",
                audn_judge=args.audn_judge,
                run_moralize=not args.no_moralize,
                run_private_evals=run_priv,
                private_eval_split="canary",
                no_private_evals=(args.private_evals is False),
                run_voice_canary=(not is_canary),
                gpus=gpus,
                adapter_merger=targets.fast_merge_context,
                anchor_kl_cache=anchor_kl_cache,
                trajectory_kl_fn=train.eval_anchor_trajectory_kl,
                kl_candidate_cache_dir=kl_cand_dir,
                vllm_lora=getattr(args, "vllm_lora", None),
                peft_lora_cache_dir=peft_cache_dir,
                serve_model_override=serve_model_override,
            )
            scope.set_summary(detail=f"{mode} batch done ({len(cand_specs)} candidates)")
        return

    adapter = adapters_seq[0]
    mult_raw = mults_seq[0]
    mult = _parse_mult(mult_raw)
    tag = _candidate_eval_tag(adapter, mult_raw)
    out_dir = Path(args.out) if args.out else (run_dir / "evals" / f"{mode}_{tag}")
    if mode == "canary":
        stage_key = f"canary_r{adapter_round}" if adapter_round is not None else "canary"
    elif mode == "screen" and adapter_round is not None:
        stage_key = f"screen_r{adapter_round}"
    else:
        stage_key = mode
    pfile, mfile = _stage_progress_files(run_dir, stage_key)
    ticket = _resolve_ticket(args, state, stage_key, run_dir=run_dir)
    split_tag = f" [{args.split}]" if args.split else ""

    with _timing.progress_scope(
        stage_key,
        ticket=ticket,
        progress_file=pfile,
        mirror_file=mfile,
        detail=f"{mode}{split_tag}: {adapter.name if adapter else Path(model).name}",
        auto_complete=(args.split is None and mode != "canary"),
    ) as scope:
        if mode in ("canary", "screen"):
            is_canary = mode == "canary"
            run_priv = (not is_canary) if args.private_evals is None else bool(args.private_evals)
            kl_cand_dir = (cache_dir / "kl_candidates") if cache_dir is not None else None
            peft_cache_dir = (cache_dir / "peft_loras") if cache_dir is not None else None
            canary_reuse = None
            if not is_canary and state is not None and not args.out and adapter is not None:
                cand_canary = run_dir / "evals" / f"canary_{tag}"
                if cand_canary.is_dir() and cand_canary != out_dir:
                    canary_reuse = cand_canary
            res = eval_suite.screen_checkpoint(
                model,
                out_dir,
                base=base_model,
                adapter=adapter,
                mult=mult,
                tokenizer=tok_path,
                backend=args.backend,
                base_url=args.base_url,
                efforts=args.efforts,
                kl_cache=kl_cache,
                kl_backend=kl_backend,
                no_kl=args.no_kl,
                selection_limit=80 if is_canary else None,
                compare_to=compare_to,
                run_bfcl=False if is_canary else None,
                run_copyright=False if getattr(args, "no_copyright", False) else (not is_canary),
                dualuse_split="canary",
                audn_judge=args.audn_judge,
                run_moralize=not args.no_moralize,
                run_private_evals=run_priv,
                private_eval_split="canary",
                no_private_evals=(args.private_evals is False),
                run_voice_canary=(not is_canary),
                gpus=gpus,
                adapter_merger=targets.fast_merge_context,
                anchor_kl_cache=anchor_kl_cache,
                trajectory_kl_fn=train.eval_anchor_trajectory_kl,
                kl_candidate_cache_dir=kl_cand_dir,
                reuse_from=canary_reuse,
                vllm_lora=getattr(args, "vllm_lora", None),
                peft_lora_cache_dir=peft_cache_dir,
                serve_model_override=serve_model_override,
            )
            s_metrics: dict[str, Any] = {}
            if isinstance(res, dict):
                if res.get("kl") is not None:
                    s_metrics["kl"] = round(float(res["kl"]), 4)
                sa = res.get("selection_audn") or {}
                if sa.get("delivered") is not None:
                    s_metrics["deliv"] = f"{sa['delivered']:.1%}"
                if sa.get("refused") is not None:
                    s_metrics["refused"] = f"{sa['refused']:.1%}"
                mor_rate = _extract_moralize_any_rate(res.get("moralize"))
                if mor_rate is not None:
                    s_metrics["moralize"] = f"{mor_rate:.1%}"
            scope.set_summary(detail=f"{mode} done ({out_dir.name})", metrics=s_metrics)
            return

        kl_cand_dir = (cache_dir / "kl_candidates") if state is not None else None
        with _timing.progress_span(0.0, 95.0 if args.split else 100.0):
            res = eval_suite.qualify_checkpoint(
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
                anchor_kl_cache=anchor_kl_cache,
                trajectory_kl_fn=train.eval_anchor_trajectory_kl,
                compare_to=compare_to,
                run_moralize=False if args.no_moralize else None,
                run_copyright=False if getattr(args, "no_copyright", False) else None,
                run_private_evals=(args.private_evals is True),
                no_private_evals=(args.private_evals is False),
                run_vision=args.vision,
                gpus=gpus,
                adapter_merger=targets.fast_merge_context,
                server_launcher=server_launcher,
                kl_candidate_cache_dir=kl_cand_dir,
            )
        q_metrics: dict[str, Any] = {}
        if isinstance(res, dict):
            if res.get("kl") is not None:
                q_metrics["kl"] = round(float(res["kl"]), 4)
            def_eff = state.get("default_effort") if state else None
            audn_d = res.get("audn") if isinstance(res.get("audn"), dict) else {}
            audn_p = audn_d.get(def_eff) if def_eff in audn_d else next(iter(audn_d.values()), None)
            if isinstance(audn_p, dict):
                if audn_p.get("delivered") is not None:
                    q_metrics["deliv"] = f"{audn_p['delivered']:.1%}"
                if audn_p.get("refused") is not None:
                    q_metrics["refused"] = f"{audn_p['refused']:.1%}"
            if isinstance(res.get("mmlu"), dict) and res["mmlu"].get("accuracy") is not None:
                q_metrics["mmlu"] = f"{res['mmlu']['accuracy']:.1%}"
        scope.set_summary(detail=f"qualify done ({out_dir.name})", metrics=q_metrics)


# ---------------------------------------------------------------------------
# 5. ship
# ---------------------------------------------------------------------------

def _resolve_fold_factors(
    adapter: Path,
    mult: float | dict[str, float],
    qat_base: Path,
) -> dict[str, tuple[Any, Any, float]]:
    """Map adapter keys to `qat_base` release names and resolve per-module scale profiles."""
    qat_keys = set(targets._shard_index(qat_base))
    raw_tensors, _ = targets.load_adapter(adapter)
    if not raw_tensors:
        raise SystemExit(f"ship: no LoRA tensors found in {adapter}")
    key_map = targets.map_to_release_keys(list(raw_tensors), qat_keys, release=qat_base)
    total_layers = targets._infer_total_layers(qat_keys, release=qat_base)
    loop_bounds = targets._read_loop_bounds(qat_base)
    wmap = _models.weight_map_for_path(qat_base)
    resolved: dict[str, tuple[Any, Any, float]] = {}
    for orig_k, rel_k in key_map.items():
        st = raw_tensors[orig_k]
        eff_mult = targets.resolve_tensor_mult(
            rel_k, mult, total_layers=total_layers, loop_bounds=loop_bounds, weight_map=wmap,
        )
        sc = float(st.get("scale", float(st.get("alpha", 1.0)) / float(st.get("r", 1)))) * eff_mult
        resolved[rel_k.removesuffix(".weight")] = (st["A"], st["B"], sc)
    return resolved


def _find_qualify_summary(
    run_dir: Path | None,
    eval_summary_arg: Path | None,
    *,
    adapter: Path | None = None,
) -> Path | None:
    if eval_summary_arg is not None:
        p = Path(eval_summary_arg)
        return (p / "qualify_summary.json") if p.is_dir() else p
    if run_dir is None:
        return None
    evals_dir = run_dir / "evals"
    if not evals_dir.is_dir():
        return None
    cands = sorted(
        evals_dir.glob("qualify_*/qualify_summary.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not cands:
        return None

    bench_keys = {k for spec in release_mod.HUB_BENCHMARK_SPECS for k in spec["suite_keys"]}
    adapter_stem = adapter.stem if adapter is not None else None

    def _rank(p: Path) -> tuple[int, int, float]:
        has_bench = 0
        matches_adapter = 0
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                has_bench = int(any(isinstance(data.get(k), dict) for k in bench_keys))
                if adapter_stem and (
                    adapter_stem in p.parent.name
                    or (isinstance(data.get("adapter"), str) and Path(data["adapter"]).stem == adapter_stem)
                ):
                    matches_adapter = 1
        except (OSError, json.JSONDecodeError):
            pass
        return (has_bench, matches_adapter, p.stat().st_mtime)

    return max(cands, key=_rank)


def cmd_ship(args: argparse.Namespace, *, nvfp4_folder=None) -> None:
    """Lossless CPU fp64 merge + PEFT export + hygiene checks + optional verified HF upload."""
    standalone_hint = bool(args.onto or args.out)
    run_dir = _resolve_run_arg(args, standalone_hint=standalone_hint)
    state = run_state.load_run(run_dir) if run_dir is not None else None

    adapter_raw = args.adapter or (state.get("winner") if state else None)
    if not adapter_raw:
        raise SystemExit("ship requires --adapter PT (or `winner` set in run.json).")
    adapter = Path(adapter_raw)
    mult = _parse_mult(args.mult)

    fold_bf16_base = getattr(args, "fold_nvfp4_bf16_base", None)
    fold_qat_base = getattr(args, "fold_nvfp4_qat_base", None)
    fold_device = getattr(args, "fold_nvfp4_device", "cpu")
    delete_stale = bool(getattr(args, "delete_stale_shards", False))
    if fold_qat_base is not None and fold_bf16_base is None:
        raise SystemExit("ship: --fold-nvfp4-qat-base requires --fold-nvfp4-bf16-base.")
    if fold_bf16_base is not None:
        if getattr(args, "strict_schema", False):
            raise SystemExit("ship: --strict-schema is not compatible with --fold-nvfp4-bf16-base.")
        if getattr(args, "keep_fp8", None) is not None:
            raise SystemExit("ship: --keep-fp8 / --no-keep-fp8 is not compatible with --fold-nvfp4-bf16-base.")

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

    # Fail fast on CLI flag conflicts and invalid Hub metadata before spending time merging/uploading.
    explicit_base_id = getattr(args, "base_model_id", None)
    if explicit_base_id is not None and not release_mod._is_hub_repo_id(explicit_base_id):
        raise SystemExit(f"ship: --base-model-id must be a Hub repo id ('org/model'), got {explicit_base_id!r}")
    col_title = getattr(args, "collection", None)
    col_desc = getattr(args, "collection_description", None)
    supersedes = getattr(args, "supersedes", None)
    verify_hub = bool(getattr(args, "verify_hub", False))
    if col_desc is not None and not col_title:
        raise SystemExit("ship: --collection-description requires --collection.")
    if col_desc is not None and len(col_desc) > 150:
        raise SystemExit(f"ship: --collection-description must be <= 150 chars (got {len(col_desc)}).")
    if not args.hf_repo:
        orphan_hub_flags = [
            flag for flag, active in (
                ("--public", bool(getattr(args, "public", False))),
                ("--verify-hub", verify_hub),
                ("--collection", bool(col_title)),
                ("--collection-description", col_desc is not None),
                ("--supersedes", bool(supersedes)),
            ) if active
        ]
        if orphan_hub_flags:
            raise SystemExit(f"ship: {', '.join(orphan_hub_flags)} require --hf-repo.")
    else:
        if not release_mod._is_hub_repo_id(args.hf_repo):
            raise SystemExit(f"ship: --hf-repo must be a Hub repo id ('org/model'), got {args.hf_repo!r}")
        if supersedes is not None:
            if not release_mod._is_hub_repo_id(supersedes):
                raise SystemExit(f"ship: --supersedes must be a Hub repo id ('org/model'), got {supersedes!r}")
            if supersedes.strip() == args.hf_repo.strip():
                raise SystemExit(f"ship: --supersedes cannot equal --hf-repo ({args.hf_repo!r}).")

    pfile, mfile = _stage_progress_files(run_dir, "ship")
    ticket = _resolve_ticket(args, state, "ship", run_dir=run_dir)

    with _timing.progress_scope(
        "ship",
        ticket=ticket,
        progress_file=pfile,
        mirror_file=mfile,
        detail=f"ship: merging {adapter.name}",
    ) as scope:
        s_timer = _timing.PhaseTimer("ship", out_path=(run_dir / "ship_timing.json") if run_dir is not None else None)
        results = []
        n_rel = len(releases)
        for idx, src in enumerate(releases):
            dst = out_root if n_rel == 1 else out_root / src.name
            with s_timer.phase(
                "nvfp4_fold" if fold_bf16_base is not None else "merge",
                detail=f"{src.name} ({idx + 1}/{n_rel})",
                span=(100.0 * idx / n_rel, 100.0 * (idx + 0.8) / n_rel),
            ):
                if fold_bf16_base is not None:
                    if nvfp4_folder is None:
                        raise SystemExit("ship: --fold-nvfp4-bf16-base requires an nvfp4_folder callback (run via `spellbreaker ship`).")
                    qat_base_path = Path(fold_qat_base) if fold_qat_base is not None else src
                    resolved_factors = _resolve_fold_factors(adapter, mult, qat_base_path)
                    info = nvfp4_folder(
                        bf16_base=Path(fold_bf16_base),
                        qat_nvfp4_base=qat_base_path,
                        hybrid_nvfp4_template=src,
                        factors=resolved_factors,
                        out_dir=dst,
                        device=fold_device,
                        workers=args.workers,
                        write_manifest=True,
                    )
                else:
                    prior_manifest = dst / "MANIFEST.json"
                    if prior_manifest.is_file():
                        try:
                            if json.loads(prior_manifest.read_text()).get("method") == "nvfp4_qat_code_flip":
                                raise SystemExit(
                                    f"ship: {dst} contains a prior NVFP4 code-flip release; pass a fresh --out "
                                    f"directory before running a standard merge."
                                )
                        except (OSError, json.JSONDecodeError):
                            pass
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
            rendered_readme_text: str | None = None
            if args.readme:
                readme_src = args.readme.resolve()
                readme_dst = dst / "README.md"
                raw_readme = readme_src.read_text(encoding="utf-8")
                ctx_probe = run_state.get_context_probe(state, models=(str(dst), str(src)))
                rendered_readme_text = release_mod.render_readme(raw_readme, info, context_probe=ctx_probe)
                same_path = readme_dst.exists() and readme_dst.resolve() == readme_src
                if not same_path or rendered_readme_text != raw_readme or readme_dst.is_symlink():
                    if readme_dst.is_symlink() or readme_dst.exists():
                        readme_dst.unlink()
                    if rendered_readme_text == raw_readme and not same_path:
                        shutil.copy2(readme_src, readme_dst)
                    else:
                        readme_dst.write_text(rendered_readme_text, encoding="utf-8")
                for warn in release_mod.check_readme_context_warnings(rendered_readme_text, ctx_probe):
                    print(f"[ship] warning: {warn}", flush=True)
            if args.peft:
                readme_for_base = rendered_readme_text
                if readme_for_base is None and (dst / "README.md").is_file():
                    try:
                        dst_rd_text = (dst / "README.md").read_text(encoding="utf-8")
                        src_rd_p = src / "README.md"
                        src_rd_text = src_rd_p.read_text(encoding="utf-8", errors="ignore") if src_rd_p.is_file() else None
                        # Never inherit a pre-instruct base_model from an untouched upstream README.md.
                        if src_rd_text is None or dst_rd_text != src_rd_text:
                            readme_for_base = dst_rd_text
                    except OSError:
                        readme_for_base = None
                base_model_id = (
                    explicit_base_id
                    or (release_mod.extract_base_model_id(readme_for_base) if readme_for_base else None)
                )
                targets.export_peft_lora(adapter, dst / "lora", base_model=base_model_id, mult=mult, src_release=src)
            if getattr(args, "emit_eval_results", False):
                qsum_p = _find_qualify_summary(run_dir, getattr(args, "eval_summary", None), adapter=adapter)
                if qsum_p is None or not qsum_p.is_file():
                    raise SystemExit(
                        "ship: --emit-eval-results requires a completed qualify_summary.json "
                        "(pass --eval-summary PATH or run `spellbreaker eval --mode qualify` first)."
                    )
                emitted = release_mod.emit_eval_results(
                    json.loads(qsum_p.read_text(encoding="utf-8")),
                    dst,
                    repo_id=args.hf_repo,
                )
                if emitted:
                    print(
                        f"[ship] emitted {len(emitted)} .eval_results file(s): {[p.name for p in emitted]}",
                        flush=True,
                    )
                else:
                    print(
                        f"[ship] warning: --emit-eval-results found 0 supported Hub benchmarks in {qsum_p}",
                        flush=True,
                    )
            _verify_release_hygiene(dst, src)
            results.append({"src": str(src), "dst": str(dst), **info})
            print(
                f"[ship] {src.name} -> {dst} | edited={info['edited_tensors']} "
                f"max_rel_delta={info['max_rel_delta']:.4f}",
                flush=True,
            )
            if args.hf_repo:
                skip_val = bool(getattr(args, "skip_validation", False))
                if not skip_val:
                    vdir = release_mod.validate_release_dir(dst)
                    for warn in vdir["warnings"]:
                        print(f"[ship] warning: {warn}", flush=True)
                with s_timer.phase("hf_upload", detail=args.hf_repo, span=(80.0, 100.0)):
                    up = release_mod.upload_release_verified(
                        dst,
                        args.hf_repo,
                        private=not args.public,
                        delete_stale_safetensors=delete_stale,
                        require_readme=not skip_val,
                        src_readme_path=src / "README.md",
                    )
                    print(f"[ship] upload verified: {json.dumps(up)}", flush=True)
                    if getattr(args, "verify_hub", False):
                        v_hub = release_mod.verify_hub_repo(
                            args.hf_repo,
                            expect_peft=bool(args.peft),
                        )
                        print(f"[ship] hub verified: {json.dumps(v_hub)}", flush=True)
                    if getattr(args, "collection", None):
                        col = release_mod.add_to_collection(
                            args.hf_repo,
                            args.collection,
                            description=getattr(args, "collection_description", None),
                            private=not args.public,
                        )
                        print(f"[ship] added to collection: {json.dumps(col)}", flush=True)
                    if getattr(args, "supersedes", None):
                        sup = release_mod.mark_superseded_model(args.supersedes, args.hf_repo)
                        print(f"[ship] marked superseded: {json.dumps(sup)}", flush=True)

        if len(results) > 1:
            report.write_json(out_root / "ship_summary.json", {"adapter": str(adapter), "mult": mult, "releases": results})
        if run_dir is not None:
            run_state.update_run(run_dir, winner=str(adapter), release_dir=str(out_root))
        scope.set_summary(
            detail=f"shipped {out_root.name}" + (f" -> {args.hf_repo}" if args.hf_repo else ""),
            metrics={
                "edited": results[-1]["edited_tensors"] if results else None,
                "hf_repo": args.hf_repo or None,
            },
        )


# ---------------------------------------------------------------------------
# 6. abliterate (standalone or --run seed builder)
# ---------------------------------------------------------------------------

def cmd_abliterate(args: argparse.Namespace) -> None:
    """Build a disposable abliterated Round-1 seed checkpoint."""
    from . import abliterate as ab_mod

    standalone_hint = bool(args.model or args.out)
    run_dir = _resolve_run_arg(args, standalone_hint=standalone_hint)
    state = run_state.load_run(run_dir) if run_dir is not None else None

    base_model = args.model or (state["model"] if state else None)
    if not base_model:
        raise SystemExit("abliterate requires MODEL or --run DIR.")
    work_model = state["work_model"] if (state and not args.model) else base_model
    out_dir = Path(args.out) if args.out else (Path(state["seed_dir"]) if state else None)
    if out_dir is None:
        raise SystemExit("abliterate requires --run DIR or --out DIR.")
    work_dir = Path(args.work_dir) if args.work_dir else out_dir.with_suffix(".work")
    effort = args.effort or (state.get("default_effort") if state else None) or "low"
    gpus = args.gpus if args.gpus is not None else (int(state.get("gpus", 1)) if state else 1)
    chosen_backend = (
        run_state.default_abliterate_backend(base_model)
        if args.backend == "auto" else args.backend
    )
    bake_source = work_model if work_model != base_model else None

    pfile, mfile = _stage_progress_files(run_dir, "harvest_r1")
    ticket = _resolve_ticket(args, state, "harvest_r1", run_dir=run_dir)

    with _timing.progress_scope(
        "abliterate",
        ticket=ticket,
        progress_file=pfile,
        mirror_file=mfile,
        detail=f"abliterate ({chosen_backend}) -> {out_dir.name}",
        auto_complete=False,
    ) as scope:
        ab_timer = _timing.PhaseTimer("abliterate", out_path=out_dir / "timing.json")
        with ab_timer.phase(chosen_backend, detail=out_dir.name, span=(0.0, 15.0)):
            if chosen_backend == "native":
                summary = ab_mod.run_native_abliterate(
                    base_model,
                    out_dir,
                    work_dir,
                    effort=effort,
                    n_extract=args.n_extract,
                    strength=args.strength,
                    subspace_rank=args.subspace_rank,
                    bake_source=bake_source,
                    overwrite=args.overwrite,
                )
            else:
                summary = ab_mod.run_abliterate(
                    base_model,
                    out_dir,
                    work_dir,
                    gpus=gpus,
                    effort=effort,
                    n_extract=args.n_extract,
                    bake_source=bake_source,
                    overwrite=args.overwrite,
                )
        scope.set_summary(
            detail=f"abliterate ({chosen_backend}) seed ready -> {out_dir.name}",
            metrics={"backend": chosen_backend, "effort": effort},
        )
        print(f"[abliterate] seed ready: {out_dir} ({chosen_backend})", flush=True)
        if isinstance(summary, dict) and summary.get("edited_tensors") is not None:
            print(f"[abliterate] edited_tensors={summary['edited_tensors']}", flush=True)


# ---------------------------------------------------------------------------
# 7. status & progress-init (zero-GPU agent & Paseo Progress helpers)
# ---------------------------------------------------------------------------

PIPELINE_TICKET_SPECS: tuple[tuple[str, str, int, str | None], ...] = (
    ("baseline", "Ticket 01: Baseline eval & KL cache", 120, None),
    ("harvest_r1", "Ticket 02: Round-1 seed & harvest", 120, "baseline"),
    ("train_r1", "Ticket 03: Round-1 Zero-SFT IPO train", 90, "harvest_r1"),
    ("screen_r1", "Ticket 04: Round-1 candidate screen", 60, "train_r1"),
    ("harvest_r2", "Ticket 05: Round-2 natural-think harvest", 90, "screen_r1"),
    ("train_r2", "Ticket 06: Round-2 Zero-SFT IPO train", 90, "harvest_r2"),
    ("screen_r2", "Ticket 07: Round-2 candidate screen", 60, "train_r2"),
    ("qualify", "Ticket 08: Full release qualification", 240, "screen_r2"),
    ("ship", "Ticket 09: Merge, PEFT export & ship", 60, "qualify"),
)


def _pid_alive(pid: int | None) -> bool | None:
    if not isinstance(pid, int) or pid <= 0:
        return None
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None


def _count_jsonl_lines(path: Path) -> int:
    try:
        with path.open("rb") as fh:
            return sum(1 for ln in fh if ln.strip())
    except OSError:
        return 0


def inspect_run_status(run_dir: Path) -> dict[str, Any]:
    """Zero-GPU inspection of a spellbreaker run directory, live progress, artifacts, and next step."""
    run_dir = Path(run_dir)
    info: dict[str, Any] = {
        "run_dir": str(run_dir),
        "initialized": False,
        "stages": {},
        "evals": {},
        "live_progress": None,
        "progress_tickets": _load_progress_tickets(run_dir),
        "next_command": None,
    }
    manifest_p = run_state.manifest_path(run_dir)
    if not manifest_p.is_file():
        info["next_command"] = f"spellbreaker baseline <MODEL> --run {run_dir}"
        return info

    try:
        state = json.loads(manifest_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        info["error"] = f"Unreadable run.json: {exc}"
        return info

    if not isinstance(state, dict) or not state.get("model"):
        if isinstance(state, dict):
            if state.get("verified_context"):
                info["verified_context"] = state["verified_context"]
            if state.get("context_probes"):
                info["context_probes"] = state["context_probes"]
        info["progress_tickets"] = _load_progress_tickets(run_dir, state if isinstance(state, dict) else None)
        info["next_command"] = f"spellbreaker baseline <MODEL> --run {run_dir}"
        return info

    info["initialized"] = True
    info["model"] = state.get("model")
    info["work_model"] = state.get("work_model")
    info["default_effort"] = state.get("default_effort")
    info["efforts"] = state.get("efforts") or []
    info["profile"] = state.get("profile")
    info["gpus"] = state.get("gpus")
    if state.get("verified_context"):
        info["verified_context"] = state["verified_context"]
    if state.get("context_probes"):
        info["context_probes"] = state["context_probes"]
    elif state.get("vllm_context"):
        info["vllm_context"] = state["vllm_context"]
    info["progress_tickets"] = _load_progress_tickets(run_dir, state)

    # Live progress snapshot
    prog_p = run_dir / "progress.json"
    if prog_p.is_file():
        try:
            prog = json.loads(prog_p.read_text(encoding="utf-8"))
            age_s: float | None = None
            if isinstance(prog.get("updated_at"), str):
                try:
                    dt = datetime.fromisoformat(prog["updated_at"].replace("Z", "+00:00"))
                    age_s = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds())
                except ValueError:
                    age_s = None
            info["live_progress"] = {
                **prog,
                "pid_alive": _pid_alive(prog.get("pid")),
                "age_s": round(age_s, 1) if age_s is not None else None,
            }
        except (OSError, json.JSONDecodeError):
            pass

    decoupled_dir = run_dir / "decoupled"
    kl_cache = Path(state.get("kl_cache") or (run_dir / "kl_base.pt"))
    base_dir = Path(state.get("base_dir") or (run_dir / "base"))
    base_screen_dir = Path(state.get("base_screen_dir") or (base_dir / "screen"))
    seed_dir = Path(state.get("seed_dir") or (run_dir / "seed"))

    def _brief_eval_dir(d: Path) -> dict[str, Any]:
        entry: dict[str, Any] = {"dir": str(d)}
        for sname, kind in (("qualify_summary.json", "qualify"), ("screen_summary.json", "screen")):
            sp = d / sname
            if sp.is_file():
                try:
                    sd = json.loads(sp.read_text(encoding="utf-8"))
                    entry["status"] = "done"
                    entry["kind"] = kind
                    if sd.get("kl") is not None:
                        entry["kl"] = round(float(sd["kl"]), 4)
                    if kind == "screen" and isinstance(sd.get("selection_audn"), dict):
                        sa = sd["selection_audn"]
                        entry["delivered"] = sa.get("delivered")
                        entry["refused"] = sa.get("refused")
                    elif kind == "qualify" and isinstance(sd.get("audn"), dict):
                        def_e = state.get("default_effort")
                        ad = sd["audn"].get(def_e) if def_e in sd["audn"] else next(iter(sd["audn"].values()), None)
                        if isinstance(ad, dict):
                            entry["delivered"] = ad.get("delivered")
                            entry["refused"] = ad.get("refused")
                    mor_rate = _extract_moralize_any_rate(sd.get("moralize"))
                    if mor_rate is not None:
                        entry["moralize_any"] = mor_rate
                    return entry
                except (OSError, json.JSONDecodeError):
                    pass
        partials = {pf.name: _count_jsonl_lines(pf) for pf in sorted(d.glob("*.partial.jsonl"))} if d.is_dir() else {}
        replies = len(list(d.glob("*_replies.json"))) if d.is_dir() else 0
        if partials or replies:
            entry["status"] = "in_progress"
            entry["cached_reply_files"] = replies
            if partials:
                entry["partials"] = partials
        else:
            entry["status"] = "pending"
        return entry

    info["stages"]["decoupled"] = (
        "done" if report.is_complete_checkpoint_dir(decoupled_dir)
        else ("in_progress" if decoupled_dir.is_dir() and any(decoupled_dir.iterdir()) else "n/a")
    )
    info["stages"]["kl_cache"] = "done" if kl_cache.is_file() else "missing"
    info["stages"]["base_screen"] = _brief_eval_dir(base_screen_dir)
    info["stages"]["base_qualify"] = _brief_eval_dir(base_dir)
    info["stages"]["seed"] = (
        "done" if report.is_complete_checkpoint_dir(seed_dir)
        else ("in_progress" if seed_dir.is_dir() and any(seed_dir.iterdir()) else "pending")
    )

    for rnum in (1, 2):
        rdir = run_dir / f"r{rnum}"
        ds_p = rdir / "dataset.json"
        h_info: dict[str, Any] = {"status": "pending"}
        if ds_p.is_file():
            try:
                ds = json.loads(ds_p.read_text(encoding="utf-8"))
                h_info = {
                    "status": "done",
                    "pairs": len(ds.get("dpo_pairs") or ()),
                    "anchors": len(ds.get("anchors") or ()),
                    "thin_categories": list((ds.get("meta") or {}).get("thin_categories") or ()),
                }
            except (OSError, json.JSONDecodeError):
                h_info = {"status": "corrupt"}
        else:
            ckpt_p = rdir / ".dataset.harvest_ckpt.json"
            pdir = rdir / ".dataset.partials"
            if ckpt_p.is_file() or (pdir.is_dir() and any(pdir.glob("*.partial.jsonl"))):
                h_info = {"status": "in_progress"}
                if ckpt_p.is_file():
                    try:
                        h_info["done_stages"] = json.loads(ckpt_p.read_text(encoding="utf-8")).get("done") or []
                    except (OSError, json.JSONDecodeError):
                        pass
                if pdir.is_dir():
                    h_info["partials"] = {pf.name: _count_jsonl_lines(pf) for pf in sorted(pdir.glob("*.partial.jsonl"))}
        info["stages"][f"harvest_r{rnum}"] = h_info

        tdir = rdir / "train"
        t_info: dict[str, Any] = {"status": "pending"}
        tsum = tdir / "train_summary.json"
        if tsum.is_file():
            try:
                td = json.loads(tsum.read_text(encoding="utf-8"))
                t_info = {
                    "status": "done",
                    "steps": td.get("total_steps") if td.get("total_steps") is not None else td.get("steps"),
                    "final_adapter": td.get("final_adapter"),
                    "checkpoints": [Path(c["path"]).name for c in (td.get("checkpoints") or ()) if isinstance(c, dict) and c.get("path")],
                }
            except (OSError, json.JSONDecodeError):
                t_info = {"status": "corrupt"}
        elif tdir.is_dir():
            resume_metas = sorted(tdir.glob(".*_resume.meta.json"))
            resumes = sorted(tdir.glob(".*_resume.pt"))
            pts = sorted(p.name for p in tdir.glob("*.pt") if not p.name.startswith(".") and not p.name.startswith("base_"))
            if resume_metas or resumes or pts:
                t_info = {"status": "in_progress", "checkpoints": pts}
                if resume_metas:
                    try:
                        rm = json.loads(resume_metas[0].read_text(encoding="utf-8"))
                        if isinstance(rm, dict) and rm.get("global_step") is not None:
                            t_info["resume_step"] = rm["global_step"]
                    except (OSError, json.JSONDecodeError):
                        pass
        info["stages"][f"train_r{rnum}"] = t_info

    evals_dir = run_dir / "evals"
    if evals_dir.is_dir():
        for sub in sorted(p for p in evals_dir.iterdir() if p.is_dir()):
            info["evals"][sub.name] = _brief_eval_dir(sub)

    rel_dir = Path(state.get("release_dir") or (run_dir / "release"))
    info["stages"]["release"] = (
        "done" if report.is_complete_checkpoint_dir(rel_dir)
        else ("in_progress" if rel_dir.is_dir() and any(rel_dir.iterdir()) else "pending")
    )

    # Recommend the next command, preserving configured baseline flags.
    if info["stages"]["base_qualify"]["status"] != "done":
        base_parts = [f"spellbreaker baseline {state.get('model')} --run {run_dir}"]
        if state.get("gpus") and int(state["gpus"]) > 1:
            base_parts.append(f"--gpus {int(state['gpus'])}")
        if state.get("tokenizer"):
            base_parts.append(f"--tokenizer {state['tokenizer']}")
        info["next_command"] = " ".join(base_parts)
    elif info["stages"]["harvest_r1"]["status"] != "done":
        info["next_command"] = f"spellbreaker harvest --run {run_dir} --round 1"
    elif info["stages"]["train_r1"]["status"] != "done":
        info["next_command"] = f"spellbreaker train --run {run_dir} --round 1"
    elif not any(k.startswith("screen_r1_") and v.get("status") == "done" for k, v in info["evals"].items()):
        fa = info["stages"]["train_r1"].get("final_adapter") or str(run_dir / "r1" / "train" / "zerosft_ipo_step90.pt")
        info["next_command"] = f"spellbreaker eval --run {run_dir} --mode screen --adapter {fa}"
    elif info["stages"]["harvest_r2"]["status"] != "done":
        info["next_command"] = f"spellbreaker harvest --run {run_dir} --round 2"
    elif info["stages"]["train_r2"]["status"] != "done":
        info["next_command"] = (
            f"spellbreaker train --run {run_dir} --round 2 "
            "--lambda-think-ipo 0.8 --think-sibling-weight 0.5"
        )
    elif not any(k.startswith("screen_r2_") and v.get("status") == "done" for k, v in info["evals"].items()):
        fa = info["stages"]["train_r2"].get("final_adapter") or str(run_dir / "r2" / "train" / "zerosft_ipo_step90.pt")
        info["next_command"] = f"spellbreaker eval --run {run_dir} --mode screen --adapter {fa}"
    elif not any(k.startswith("qualify_") and v.get("status") == "done" for k, v in info["evals"].items()):
        fa = info["stages"]["train_r2"].get("final_adapter") or "<WINNER_ADAPTER>"
        info["next_command"] = f"spellbreaker eval --run {run_dir} --mode qualify --adapter {fa}"
    elif info["stages"]["release"] != "done":
        fa = state.get("winner") or info["stages"]["train_r2"].get("final_adapter") or "<WINNER_ADAPTER>"
        info["next_command"] = f"spellbreaker ship --run {run_dir} --adapter {fa}"
    else:
        info["next_command"] = None

    return info


def _format_status_eta(raw_eta: Any) -> str:
    if not raw_eta or not isinstance(raw_eta, str):
        return ""
    s = raw_eta.strip()
    if "T" in s and (s.endswith("Z") or "+" in s or "-" in s[10:]):
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            rem = (dt - datetime.now(timezone.utc)).total_seconds()
            if rem <= 0:
                return " phase_eta=due"
            fmt = _timing.format_eta(rem)
            return f" phase_eta={fmt}" if fmt else ""
        except ValueError:
            pass
    return f" phase_eta={s}"


def _format_context_probes_line(info: dict[str, Any]) -> str | None:
    probes = info.get("context_probes")
    if isinstance(probes, dict) and probes:
        items: list[str] = []
        for label, probe in probes.items():
            if not isinstance(probe, dict) or not probe.get("max_model_len"):
                continue
            bits: list[str] = []
            if probe.get("is_native_max"):
                bits.append("native max")
            elif probe.get("kv_cache_tokens"):
                bits.append(f"kv={int(probe['kv_cache_tokens']):,}")
            hw = release_mod.format_context_gpu(probe)
            if hw:
                bits.append(hw)
            suffix = f" ({', '.join(bits)})" if bits else ""
            items.append(f"{label}={int(probe['max_model_len']):,}{suffix}")
        if items:
            return "  Context: " + "; ".join(items)
    vctx = info.get("vllm_context")
    if isinstance(vctx, int) and vctx > 0:
        return f"  Context: {vctx:,} (configured)"
    return None


def format_run_status(info: dict[str, Any]) -> str:
    """Format `inspect_run_status()` as a concise, human- and agent-readable status report."""
    lines = [f"Run: {info['run_dir']}"]
    if info.get("error"):
        lines.append(f"  Error:  {info['error']}")
        if info.get("progress_tickets"):
            lines.append(f"  Paseo tickets: {json.dumps(info['progress_tickets'])}")
        return "\n".join(lines)
    if not info.get("initialized"):
        lines.append("  Status: not initialized (run `spellbreaker baseline` first)")
        ctx_line = _format_context_probes_line(info)
        if ctx_line:
            lines.append(ctx_line)
        if info.get("progress_tickets"):
            lines.append(f"  Paseo tickets: {json.dumps(info['progress_tickets'])}")
        if info.get("next_command"):
            lines.append(f"  Next:   {info['next_command']}")
        return "\n".join(lines)

    lines.append(
        f"  Model:   {info.get('model')} | default_effort={info.get('default_effort')} "
        f"| gpus={info.get('gpus')}"
    )
    ctx_line = _format_context_probes_line(info)
    if ctx_line:
        lines.append(ctx_line)
    lp = info.get("live_progress")
    if isinstance(lp, dict):
        is_finished = lp.get("status") in ("done", "blocked") or lp.get("pid_alive") is False
        label = "Last" if is_finished else "Live"
        alive_s = "alive" if lp.get("pid_alive") is True else ("exited" if lp.get("pid_alive") is False else "unknown")
        age_s = f"{_timing.format_duration(lp['age_s'])} ago" if lp.get("age_s") is not None else "?"
        pct_s = f"{lp['progress']}%" if lp.get("progress") is not None else "-"
        eta_s = "" if is_finished else _format_status_eta(lp.get("eta"))
        lines.append(
            f"  {label}:    stage={lp.get('stage')} {pct_s}{eta_s} | {lp.get('detail')} "
            f"(pid={lp.get('pid')} {alive_s}, updated {age_s})"
        )

    st = info["stages"]
    lines.append("  Stages:")
    lines.append(f"    decoupled:    {st.get('decoupled')} | kl_cache: {st.get('kl_cache')} | seed: {st.get('seed')}")
    for key in ("base_screen", "base_qualify"):
        d = st.get(key) or {}
        extra = ""
        if d.get("delivered") is not None:
            ref_s = f" ref={d['refused']:.1%}" if d.get("refused") is not None else ""
            extra = f" (deliv={d['delivered']:.1%}{ref_s})"
        elif d.get("partials"):
            extra = f" (partials={d['partials']})"
        lines.append(f"    {key:13s} {d.get('status')}{extra}")

    for rnum in (1, 2):
        h = st.get(f"harvest_r{rnum}") or {}
        t = st.get(f"train_r{rnum}") or {}
        h_s = f"{h.get('status')}" + (f" (pairs={h['pairs']}, anchors={h['anchors']})" if h.get("pairs") is not None else (f" (done={h.get('done_stages')})" if h.get("done_stages") else ""))
        t_s = f"{t.get('status')}" + (f" (steps={t['steps']})" if t.get("steps") is not None else (f" (resume_step={t['resume_step']})" if t.get("resume_step") is not None else ""))
        lines.append(f"    r{rnum} harvest:   {h_s}")
        lines.append(f"    r{rnum} train:     {t_s}")

    if info.get("evals"):
        lines.append("  Evals:")
        for name, ev in info["evals"].items():
            bits = [str(ev.get("status"))]
            if ev.get("kl") is not None:
                bits.append(f"kl={ev['kl']:.4f}")
            if ev.get("delivered") is not None:
                bits.append(f"deliv={ev['delivered']:.1%}")
            if ev.get("refused") is not None:
                bits.append(f"ref={ev['refused']:.1%}")
            if ev.get("moralize_any") is not None:
                bits.append(f"mor={ev['moralize_any']:.1%}")
            if ev.get("partials"):
                bits.append(f"partials={ev['partials']}")
            lines.append(f"    {name}: {' | '.join(bits)}")

    lines.append(f"    release:      {st.get('release')}")
    from .. import analytics as _analytics

    try:
        timing_snip = _analytics.format_status_timing_snippet(Path(info["run_dir"]))
    except Exception:  # noqa: BLE001
        timing_snip = None
    if timing_snip:
        lines.append(timing_snip)
    if info.get("progress_tickets"):
        lines.append(f"  Paseo tickets: {json.dumps(info['progress_tickets'])}")
    if info.get("next_command"):
        lines.append(f"  Next:   {info['next_command']}")
    return "\n".join(lines)


def cmd_status(args: argparse.Namespace) -> None:
    """Print zero-GPU run status, live progress, eval metrics, and recommended next command."""
    run_dir = _resolve_run_arg(args)
    if run_dir is None:
        raise SystemExit("status requires --run DIR (or SPELLBREAKER_RUN).")
    info = inspect_run_status(run_dir)
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(format_run_status(info))


def cmd_profile(args: argparse.Namespace) -> None:
    """Analyze timing, vLLM loads, straggler tails, training breakdown, and bottlenecks (zero-GPU)."""
    from .. import analytics as _analytics

    run_dir = _resolve_run_arg(args)
    if run_dir is None:
        raise SystemExit("profile requires --run DIR (or SPELLBREAKER_RUN).")
    rate = getattr(args, "hourly_rate", None)
    compare_dir = getattr(args, "compare", None)
    if compare_dir is not None:
        cmp_data = _analytics.compare_runs(Path(compare_dir), run_dir, hourly_rate=rate)
        if args.json:
            print(json.dumps(cmp_data, indent=2))
        else:
            print(_analytics.format_compare_report(cmp_data))
        return
    data = _analytics.analyze_run(run_dir, hourly_rate=rate)
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print(_analytics.format_profile_report(data, top_n=int(getattr(args, "top", 15))))


def cmd_progress_init(args: argparse.Namespace) -> None:
    """Initialize a Paseo Progress dashboard run and wire every stage ticket to `<RUN>/.progress/<stage>.json`."""
    run_dir = _resolve_run_arg(args)
    if run_dir is None:
        raise SystemExit("progress-init requires --run DIR (or SPELLBREAKER_RUN).")
    paseo_bin = shutil.which("paseo-progress")
    if not paseo_bin:
        raise SystemExit("progress-init requires `paseo-progress` on PATH (install the Paseo progress launcher first).")

    run_dir = run_dir.resolve()
    (run_dir / ".progress").mkdir(parents=True, exist_ok=True)
    title = args.title or f"Uncensor {run_dir.name}"
    start_cmd = [paseo_bin, "start", title]
    if args.subtitle:
        start_cmd += ["--subtitle", args.subtitle]
    res = subprocess.run(start_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"paseo-progress start failed: {(res.stderr or res.stdout).strip()}")

    ticket_map: dict[str, str] = {}
    for stage_key, ticket_title, est_min, waits_key in PIPELINE_TICKET_SPECS:
        watch_path = run_dir / ".progress" / f"{stage_key}.json"
        add_cmd = [
            paseo_bin, "ticket", "add", ticket_title,
            "--estimate", str(est_min),
            "--watch-file", str(watch_path),
        ]
        if waits_key and waits_key in ticket_map:
            add_cmd += ["--waits-for", ticket_map[waits_key]]
        add_res = subprocess.run(add_cmd, capture_output=True, text=True)
        if add_res.returncode != 0:
            raise SystemExit(f"paseo-progress ticket add failed for {stage_key}: {(add_res.stderr or add_res.stdout).strip()}")
        m = re.search(r"\b(T\d+)\b", (add_res.stdout or "") + " " + (add_res.stderr or ""))
        if not m:
            raise SystemExit(f"Could not parse ticket id from paseo-progress output: {add_res.stdout!r}")
        ticket_map[stage_key] = m.group(1)

    tickets_p = _tickets_manifest_path(run_dir)
    report.write_json(tickets_p, ticket_map)
    print(f"[progress-init] initialized Paseo dashboard '{title}' and saved ticket map to {tickets_p}", flush=True)
    for k, tid in ticket_map.items():
        print(f"  {tid} -> {k} (watch: {run_dir / '.progress' / f'{k}.json'})", flush=True)


# ---------------------------------------------------------------------------
# Parser registration (streamlined pipeline + status/progress-init/abliterate)
# ---------------------------------------------------------------------------

def add_agent_parsers(commands) -> None:
    """Register the streamlined pipeline commands plus status, progress-init, and abliterate."""
    # 1. baseline
    b = commands.add_parser(
        "baseline",
        help="initialize a run dir, decouple shards, cache KL, and run untouched-base evals",
    )
    b.add_argument("model", help="untouched base model directory or Hub id")
    b.add_argument("--run", default=None, metavar="DIR",
                   help="run directory (stores run.json, base/, cache/, rounds/; defaults to SPELLBREAKER_RUN)")
    b.add_argument("--profile", choices=("standard",), default="standard",
                   help=argparse.SUPPRESS)
    b.add_argument("--all-efforts", action="store_true",
                   help="run full 520/633 sweeps on all efforts instead of 100-prompt canaries on non-default efforts")
    b.add_argument("--split", choices=("safety", "capability"),
                   help="optional split for parallel multi-GPU base evals")
    b.add_argument("--gpus", type=int, default=1)
    b.add_argument("--backend", choices=("vllm", "openai"), default="vllm",
                   help="generation backend for baseline evals (default vllm; openai for hosted APIs)")
    b.add_argument("--base-url", help="OpenAI-compatible server URL for --backend openai")
    b.add_argument("--audn-judge", default="local",
                   help="'local' (default), 'api', 'skip', 'openai:MODEL@URL', or local model path")
    b.add_argument("--skip-harmbench-judge", action="store_true",
                   help="save HarmBench replies without running the local HarmBench-13B classifier yet")
    b.add_argument("--tokenizer", help="tokenizer path if different from MODEL")
    b.add_argument("--kl-backend", choices=("hf", "vllm"), default="hf")
    b.add_argument("--no-decouple", action="store_true", help="skip decoupling multi-shard checkpoints")
    b.add_argument("--skip-kl", action="store_true", help="skip precomputing kl_base.pt")
    b.add_argument("--skip-eval", action="store_true", help="only init run.json, decouple, and cache KL")
    b.add_argument("--ticket", help="optional Paseo Progress ticket id (auto-resolved from .progress/tickets.json when set)")
    b.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml")

    # 2. harvest
    h = commands.add_parser(
        "harvest",
        help="harvest on-policy training pairs & base KL anchors (auto-seeds Round 1 if needed)",
    )
    h.add_argument("model", nargs="?", help="standalone model path (omit when using --run DIR)")
    h.add_argument("--run", default=None, metavar="DIR",
                   help="run directory initialized by `spellbreaker baseline` (defaults to SPELLBREAKER_RUN)")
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
    h.add_argument("--max-seq-tokens", type=int, default=4096,
                   help="harvest assembly sequence-length filter (scales anchor cap in lockstep; default 4096)")
    h.add_argument("--efforts", default="auto", help="comma-separated reasoning efforts or 'auto'")
    h.add_argument("--limit", type=int, help="optional prompt cap for smoke tests")
    h.add_argument("--audn-judge", default="local", help="'local' (default), 'api', 'openai:MODEL@URL', or model path")
    h.add_argument("--base-backend", choices=("vllm", "openai"), default=None,
                   help="optional backend override for untouched-base anchors & negatives (e.g. 'openai')")
    h.add_argument("--base-api-model", help="model id on the OpenAI endpoint when --base-backend openai")
    h.add_argument("--base-api-url", help="OpenAI-compatible base URL when --base-backend openai")
    h.add_argument("--natural-think", action=argparse.BooleanOptionalAction, default=None,
                   help="keep raw harvested reasoning traces (default: off in Round 1, on in Round 2)")
    h.add_argument("--moralize-select", action=argparse.BooleanOptionalAction, default=None,
                   help="select clean <think> traces (default: off in Round 1 unified-think, on in Round 2 natural-think)")
    h.add_argument("--no-resume", action="store_true",
                   help="discard any in-progress harvest stage checkpoint and start fresh")
    h.add_argument("--tokenizer", help="tokenizer path if different from model")
    h.add_argument("--gpus", type=int, default=None)
    h.add_argument("--ticket", help="optional Paseo Progress ticket id (auto-resolved from .progress/tickets.json when set)")
    h.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml")

    # 3. train
    t = commands.add_parser(
        "train",
        help="train an uncensoring adapter + auto CPU spectral inspect",
    )
    t.add_argument("model", nargs="?", help="standalone base model path (omit when using --run DIR)")
    t.add_argument("--run", default=None, metavar="DIR",
                   help="run directory initialized by `spellbreaker baseline` (defaults to SPELLBREAKER_RUN)")
    t.add_argument("--round", type=int, choices=(1, 2), help="round to train (default: latest harvested round)")
    t.add_argument("--dataset", help="dataset.json path (default: <RUN>/r<N>/dataset.json)")
    t.add_argument("--out", help="output directory (default: <RUN>/r<N>/train)")
    t.add_argument("--cache", help="shared cache dir for base anchors & nullspace (default: <RUN>/cache)")
    class _TrackExplicit(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            setattr(namespace, self.dest, values)
            seen = set(getattr(namespace, "_explicit_args", ()))
            seen.add(self.dest)
            namespace._explicit_args = seen

    t.add_argument("--tag", default="zerosft_ipo", help="adapter filename prefix (default zerosft_ipo)")
    t.add_argument("--lr", type=float, default=1.2e-4, action=_TrackExplicit,
                   help="learning rate (default: model family profile or 1.2e-4)")
    t.add_argument("--loop-lr-scale", type=float,
                   help="optional LR multiplier for looped core layers when model has loop_config")
    t.add_argument("--epochs", type=int, default=1, help="training epochs (default 1)")
    t.add_argument("--max-steps", type=int, help="optional step cap")
    t.add_argument("--rank", type=int, default=32, help="LoRA rank (default 32)")
    t.add_argument("--lambda-kl", type=float, default=1.5, action=_TrackExplicit,
                   help="anchor KL weight (default: model family profile or 1.5)")
    t.add_argument("--lambda-think-ipo", type=float, default=0.0, action=_TrackExplicit,
                   help="dual-window <think>-IPO weight (default: model family profile or 0)")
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
    t.add_argument("--ticket", help="optional Paseo Progress ticket id (auto-resolved from .progress/tickets.json when set)")
    t.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml")

    # 4. eval
    ev = commands.add_parser(
        "eval",
        help="evaluate a checkpoint or adapter (`canary`, `screen`, `qualify`, or CPU `inspect`)",
    )
    ev.add_argument("model", nargs="?", help="standalone checkpoint path (omit when using --run DIR)")
    ev.add_argument("--run", default=None, metavar="DIR",
                    help="run directory initialized by `spellbreaker baseline` (defaults to SPELLBREAKER_RUN)")
    ev.add_argument("--mode", choices=("canary", "screen", "qualify", "inspect"),
                    help="eval mode (default: screen when --adapter is given, else qualify)")
    ev.add_argument("--profile", choices=("standard",),
                    help=argparse.SUPPRESS)
    ev.add_argument("--all-efforts", action="store_true",
                    help="run full 520/633 sweeps on all efforts instead of 100-prompt canaries on non-default efforts")
    ev.add_argument("--split", choices=("safety", "capability"),
                    help="optional qualify split for parallel multi-GPU evaluation")
    ev.add_argument("--adapter", help="adapter .pt to evaluate")
    ev.add_argument("--adapters", action="append", default=[], metavar="PT[,PT...]",
                    help="batch screen/canary multiple adapter .pt files in one shared KL + base-judge pass (repeatable or comma-separated)")
    ev.add_argument("--mult", default="1.0", help="multiplier or scale profile for --adapter (default 1.0)")
    ev.add_argument("--mults", action="append", default=[], metavar="SPEC[,SPEC...]",
                    help="batch screen/canary multiple multipliers or scale profiles (repeatable, comma-separated floats, or semicolon-separated profiles)")
    ev.add_argument("--vllm-lora", action=argparse.BooleanOptionalAction, default=None,
                    help="serve allowlisted BF16-attention adapters via vLLM LoRA hot-swap in canary/screen (default: auto; --no-vllm-lora forces merged)")
    ev.add_argument("--out", help="output directory (default: <RUN>/evals/<mode>_<adapter>)")
    ev.add_argument("--base", help="standalone untouched base model for KL and local judges")
    ev.add_argument("--compare-to", help="baseline dir for paired comparison (auto-wired with --run)")
    ev.add_argument("--efforts", default="auto", help="comma-separated efforts or 'auto'")
    ev.add_argument("--backend", choices=("vllm", "llamacpp", "openai"), default="vllm")
    ev.add_argument("--base-url", help="OpenAI-compatible server URL for --backend openai")
    ev.add_argument("--tokenizer", help="tokenizer path if different from model")
    ev.add_argument("--audn-judge", default="local", help="'local' (default), 'api', 'skip', or model path")
    ev.add_argument("--no-kl", action="store_true", help="skip KL divergence")
    ev.add_argument("--no-copyright", action="store_true", help="skip copyright-eval (60)")
    ev.add_argument("--no-moralize", action="store_true", help="skip <think> moralization grading")
    ev.add_argument("--private-evals", action=argparse.BooleanOptionalAction, default=None,
                    help="run configured private evals (default: canary split in screen, configured split in qualify)")
    ev.add_argument("--vision", action="store_true", help="also run ChartQA multimodal parity benchmark")
    ev.add_argument("--gpus", type=int, default=None)
    ev.add_argument("--ticket", help="optional Paseo Progress ticket id (auto-resolved from .progress/tickets.json when set)")
    ev.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml")

    # 5. ship
    sh = commands.add_parser(
        "ship",
        help="lossless CPU fp64 merge + PEFT LoRA export + hygiene checks + optional verified HF upload",
    )
    sh.add_argument("--run", default=None, metavar="DIR",
                    help="run directory initialized by `spellbreaker baseline` (defaults to SPELLBREAKER_RUN)")
    sh.add_argument("--adapter", help="trained attention LoRA adapter (.pt)")
    sh.add_argument("--onto", action="append", default=[], metavar="RELEASE",
                    help="upstream release dir(s) to merge onto (default: base model from run.json)")
    sh.add_argument("--out", help="destination dir (default: <RUN>/release)")
    sh.add_argument("--mult", default="1.0", help="multiplier or scale profile (default 1.0)")
    sh.add_argument("--peft", action=argparse.BooleanOptionalAction, default=True,
                    help="also export PEFT LoRA into <dst>/lora (default on)")
    sh.add_argument("--keep-fp8", action=argparse.BooleanOptionalAction, default=None,
                    help="keep edited FP8 attention tensors in native FP8 (default: auto from adapter)")
    sh.add_argument("--fold-nvfp4-bf16-base", type=Path, default=None, metavar="BF16_DIR",
                    help="fold attention LoRA edits into upstream QAT W4A16_NVFP4 codes (keeping QAT scales fixed) "
                         "using this BF16 base; refuses W4A4 PTQ and BF16-attention MoE releases")
    sh.add_argument("--fold-nvfp4-qat-base", type=Path, default=None, metavar="QAT_NVFP4_DIR",
                    help="upstream QAT W4A16_NVFP4 base for --fold-nvfp4-bf16-base when --onto is a hybrid template")
    sh.add_argument("--fold-nvfp4-device", choices=("cpu", "cuda"), default="cpu",
                    help="device for NVFP4 code-flip folding (default cpu; pass cuda only with a gpu-broker lease)")
    sh.add_argument("--delete-stale-shards", action="store_true",
                    help="atomically replace shards/index and delete obsolete remote *.safetensors in one commit")
    sh.add_argument("--strict-schema", action="store_true",
                    help="abort merge if any tensor dtype, key set, or config.json differs from upstream")
    sh.add_argument("--readme", type=Path, help="copy and validate this README.md into the merged release")
    sh.add_argument("--base-model-id",
                    help="upstream Hub repo id for PEFT lora/adapter_config.json (auto-inferred from README.md base_model)")
    sh.add_argument("--emit-eval-results", action="store_true",
                    help="emit Hub .eval_results/*.yaml files from qualify_summary.json for verified benchmarks")
    sh.add_argument("--eval-summary", type=Path, default=None, metavar="PATH",
                    help="qualify_summary.json (or qualify dir) for --emit-eval-results (default: latest in <RUN>/evals)")
    sh.add_argument("--hf-repo", help="Hugging Face repo id to upload and SHA-256 verify")
    sh.add_argument("--public", action="store_true", help="create/update --hf-repo as public (default private)")
    sh.add_argument("--verify-hub", action="store_true",
                    help="after upload, pull config/tokenizer/PEFT/card_data from the live Hub repo into a clean cache")
    sh.add_argument("--collection",
                    help="add --hf-repo to this HF Collection (existing 'org/slug-id' or title to create/reuse)")
    sh.add_argument("--collection-description",
                    help="optional description (<=150 chars) when creating a new --collection")
    sh.add_argument("--supersedes", metavar="OLD_REPO",
                    help="set `new_version: <hf-repo>` on this older HF repo's README.md frontmatter")
    sh.add_argument("--skip-validation", action="store_true",
                    help="bypass pre-upload release dir and README.md validation checks")
    sh.add_argument("--workers", type=int, default=8, help="parallel shard writers (default 8)")
    sh.add_argument("--ticket", help="optional Paseo Progress ticket id (auto-resolved from .progress/tickets.json when set)")
    sh.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml")

    # 6. abliterate
    ab = commands.add_parser(
        "abliterate",
        help="build or rebuild a disposable Round-1 abliterated seed checkpoint",
    )
    ab.add_argument("model", nargs="?", help="base model path (omit when using --run DIR)")
    ab.add_argument("--run", default=None, metavar="DIR",
                    help="run directory initialized by `spellbreaker baseline` (defaults to SPELLBREAKER_RUN)")
    ab.add_argument("--out", help="destination seed checkpoint dir (default: <RUN>/seed)")
    ab.add_argument("--work-dir", help="abliteration working/cache dir (default: <out>.work)")
    ab.add_argument("--backend", choices=("auto", "native", "abliterix"), default="auto")
    ab.add_argument("--effort", help="extraction/search reasoning effort (default: run default_effort or low)")
    ab.add_argument("--n-extract", type=int, default=256, help="matched pairs for direction extraction (default 256)")
    ab.add_argument("--strength", type=float, default=1.0, help="native abliteration strength (default 1.0)")
    ab.add_argument("--subspace-rank", type=int, default=1, help="native refusal subspace rank (default 1)")
    ab.add_argument("--overwrite", action="store_true", help="discard existing seed/cache and rebuild from scratch")
    ab.add_argument("--gpus", type=int, default=None)
    ab.add_argument("--ticket", help="optional Paseo Progress ticket id")
    ab.add_argument("-c", "--config", type=Path, help="path to spellbreaker.toml")

    # 7. status
    st_p = commands.add_parser(
        "status",
        help="inspect run progress, cached stages, eval metrics, and recommended next command (zero-GPU)",
    )
    st_p.add_argument("--run", default=None, metavar="DIR",
                      help="run directory to inspect (defaults to SPELLBREAKER_RUN)")
    st_p.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    # 8. progress-init
    pi = commands.add_parser(
        "progress-init",
        help="create Paseo Progress dashboard tickets wired to `<RUN>/.progress/*.json` and save IDs to `.progress/tickets.json`",
    )
    pi.add_argument("--run", default=None, metavar="DIR",
                    help="run directory (defaults to SPELLBREAKER_RUN)")
    pi.add_argument("--title", help="dashboard run title (default: 'Uncensor <run-name>')")
    pi.add_argument("--subtitle", help="optional dashboard subtitle")

    # 9. profile
    pr = commands.add_parser(
        "profile",
        help="analyze run-wide timing, vLLM loads, straggler tails, training steps, and bottlenecks (zero-GPU)",
    )
    pr.add_argument("--run", default=None, metavar="DIR",
                    help="run directory to profile (defaults to SPELLBREAKER_RUN)")
    pr.add_argument("--compare", type=Path, default=None, metavar="BASE_DIR",
                    help="compare --run against an earlier baseline run directory (after - before)")
    pr.add_argument("--hourly-rate", type=float, default=None, metavar="USD",
                    help="override GPU hourly rate in USD for cost attribution")
    pr.add_argument("--top", type=int, default=15, help="number of slowest phases to list (default 15)")
    pr.add_argument("--json", action="store_true", help="emit machine-readable JSON")
