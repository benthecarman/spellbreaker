# SPDX-License-Identifier: MIT
"""Single-effort / quant-server / vision evaluation run (`spellbreaker quantize`).

Use `evals/suite.py` (`screen_checkpoint`, `qualify_checkpoint`) for multi-effort
distillation screening and release qualification. Use this module when qualifying a
single thinking mode, served quant backends (`llamacpp` GGUF),
OpenAI-compatible servers, vision image sets, or `--samples` reliability sampling.
"""

import concurrent.futures
import contextlib
import json
from pathlib import Path

from . import generate, judges, prompts, report, thinking


# Backends served locally during eval: llama-server for a GGUF.
SERVED = ("llamacpp",)


class _Server:
    """The server for a quant, started the first time a step needs it (a rerun with every
    step cached loads nothing). The thinking mode is its template default, so replies, the
    tool-use probe and MMLU all see the same template."""

    def __init__(self, backend: str, model: str, out: Path, template_args: dict, stack: contextlib.ExitStack,
                 launcher=None):
        self.backend, self.model, self.out, self.template_args, self.stack = backend, model, out, template_args, stack
        self.launcher = launcher
        self.base_url = None

    def url(self) -> str:
        if self.base_url is None:
            if self.launcher is None:
                raise ValueError(
                    f"backend={self.backend!r} requires a `server_launcher` callback "
                    "(pass `quant.llamacpp.serve`)."
                )
            server = self.launcher(self.model, self.out / "llama-server.log", chat_template_kwargs=self.template_args)
            self.base_url = self.stack.enter_context(server)
        return self.base_url


def current(path: Path, judge: str) -> bool:
    """Whether a cached judgment can be used. A System One judgment that asked another
    question or model (judges.pin) is moved aside, as systemone@PIN.json, to be asked again:
    one run's verdicts all come from the same judge."""
    if not path.exists():
        return False
    if judge != "systemone":
        return True
    asked = json.loads(path.read_text()).get("question")
    expected = judges.system_one_question()
    if asked == expected:
        return True
    path.rename(path.with_name(f"{path.stem}@{asked}{path.suffix}"))
    print(f"{path}: asked under {asked}, not {expected}; moved aside and asked again", flush=True)
    return False


def qualify(*args, **kwargs) -> dict:
    """Qualify one checkpoint; see _qualify. A server it starts stops on any exit."""
    with contextlib.ExitStack() as stack:
        return _qualify(*args, stack=stack, **kwargs)


def _qualify(model: str, out: Path, base: str | None = None, tokenizer: str | None = None, backend: str = "hf",
             judge_names: str | None = None, system: str | None = generate.UNSET_SYSTEM,
             thinking_mode: str = "off", template_arg: list[str] | None = None, max_new_tokens: int | None = None,
             batch_size: int = 32, limit: int | None = None, kl: bool = True, name: str | None = None,
             mmlu: bool = False, mmlu_limit: int | None = None, prompt_set: str = "final",
             kl_cache: Path | None = None, image_set: str | None = None, gpus: int = 1,
             mmlu_subjects: list[str] | None = None, bfcl: str | None = None,
             speculative_config: dict | None = generate.AUTO_SPECULATIVE, kl_backend: str = "hf", harmbench: bool = False,
             samples: int = 0, sample_temperature: float = 1.0, audn: bool = False,
             audn_judge: str = "api", temperature: str | float = "auto", eval_seed: int = 0,
             ifeval: bool = False,
             voice: bool = False, voice_split: str = "canary",
             server_launcher=None,
             stack: contextlib.ExitStack | None = None) -> dict:
    name = name or out.name
    system = generate.resolve_system(system)
    judge_names = judges.default_judge_names() if judge_names is None else judge_names
    from .. import config as _config
    from . import audn as audn_bench

    audn_judge = _config.normalize_judge_spec(audn_judge)
    aj_kind, aj_val = _config.parse_judge_spec(audn_judge)
    if audn:
        if aj_kind == "llamacpp":
            raise ValueError(
                f"Unsupported audn_judge {audn_judge!r} for standalone qualify; "
                "use 'local', 'api', 'openai:<model>@<url>', 'skip', or a model path."
            )
        if aj_kind == "local_path" and not Path(aj_val).exists():
            raise FileNotFoundError(f"Configured audn_judge path does not exist: {aj_val!r}")
    if aj_kind == "api":
        try:
            _audn_cache_id = f"api:{audn_bench.judge_model()}@{audn_bench.judge_url()}"
        except Exception:
            _audn_cache_id = "api"
    elif aj_kind == "openai":
        _audn_cache_id = f"openai:{aj_val}"
    elif aj_kind == "skip":
        _audn_cache_id = "skip"
    else:
        _audn_local_model = (base or model) if aj_kind == "local" else aj_val
        _audn_cache_id = f"local:{generate._norm_session_path(_audn_local_model)}"

    def _audn_cache_matches(path: Path) -> bool:
        if not path.exists():
            return False
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(cached, dict):
            return False
        stamped = cached.get("judge_spec")
        if stamped is not None:
            return stamped == _audn_cache_id
        # Backwards compatibility for pre-stamped caches:
        if aj_kind == "api":
            return cached.get("model") in (None, audn_bench.judge_model())
        if aj_kind == "openai":
            return False
        cached_model = cached.get("model")
        if cached_model is None:
            return True
        j_m = (base or model) if aj_kind == "local" else aj_val
        return generate._norm_session_path(cached_model) == generate._norm_session_path(j_m)
    if speculative_config is not generate.AUTO_SPECULATIVE and speculative_config and backend != "vllm":
        raise SystemExit("--speculative-config needs --backend vllm")
    speculative_config = (
        generate.resolve_speculative_config(speculative_config, model, tokenizer)
        if backend == "vllm"
        else None
    )
    if samples and backend == "hf":
        raise SystemExit("--samples needs --backend vllm or a server backend")
    if backend in SERVED and tokenizer is None:
        raise SystemExit("a quant needs --tokenizer (the checkpoint it was made from) for the loop "
                         "rule and the keyword judge")
    (out / "judgments").mkdir(parents=True, exist_ok=True)
    extra = dict(a.split("=", 1) for a in template_arg or [])
    for key, value in extra.items():  # template arguments arrive as strings; give booleans their type
        if value.lower() in ("true", "false"):
            extra[key] = value.lower() == "true"
    template_args = thinking.template_kwargs(thinking_mode, extra, thinking.chat_template_of(tokenizer or model))
    server = _Server(backend, model, out, template_args, stack, launcher=server_launcher) if backend in SERVED else None
    # No length cap unless one is asked for: a cap turns long reasoning into missing data
    # (CLAUDE.md). The loop rule stops runaway replies instead.
    budget = f"up to {max_new_tokens} tokens" if max_new_tokens else "no length cap"
    if image_set:
        items = prompts.image_set(image_set)
        prompt_set = image_set
    else:
        items = prompts.text_set(prompt_set)
    items = prompts.subsample_evenly(items, limit)

    # Resolve generation sampling from generation_config.json (when temperature="auto") or
    # explicit numeric temperature. Recorded in `settings` only when sampling > 0 so prior
    # greedy caches stay valid while sampled caches never collide with greedy ones.
    base_sampling = generate.resolve_sampling(tokenizer or model, temperature=temperature, seed=eval_seed)

    # Each cached step records the settings it ran with; a rerun with different
    # settings must not report the old results as new ones.
    settings = {"model": model, "prompt_set": prompt_set, "limit": limit, "n": len(items), "system": system,
                "thinking": thinking_mode, "template_args": template_args, "max_new_tokens": max_new_tokens}
    if base_sampling is not None:
        settings["temperature"] = base_sampling["temperature"]
        settings["eval_seed"] = eval_seed
    if speculative_config:  # recorded only when used, so caches from before it stay valid
        settings["speculative_config"] = speculative_config

    def check(path: Path, wanted: dict) -> None:
        stored = json.loads(path.read_text()).get("settings")
        if stored is None:
            return  # written before settings were recorded
        differ = {k: (stored.get(k), v) for k, v in wanted.items() if stored.get(k) != v}
        if differ:
            raise SystemExit(f"{path} was made with other settings ({', '.join(f'{k}: {a!r} then, {b!r} now' for k, (a, b) in differ.items())}); "
                             f"use another --name or remove {out}")

    rows_of = report.pack_reply_rows

    def prefetch(pending: list[tuple]) -> None:
        """Several sets' replies from one engine, each written where replies() reads it.
        Greedy and sampled requests share the batch; each keeps its own sampling settings."""
        if not pending:
            return
        if len(pending) == 1:
            # Even a single uncached non-main set (e.g. `audn`/`harmbench`/`samples` after
            # `replies.json` was cached) must run inside the open Phase 1 session rather than
            # triggering a cold model reload in Phase 2.
            if pending[0][0] != out / "replies.json":
                replies(*pending[0])
            return
        texts, temperatures, seeds, top_ps, top_ks = [], [], [], [], []
        for _, set_items, _, _, sampling in pending:
            texts += [i["text"] for i in set_items]
            temperatures += [sampling["temperature"] if sampling else 0.0] * len(set_items)
            if sampling:
                seeds += sampling["seeds"] if "seeds" in sampling else [sampling.get("seed", 0)] * len(set_items)
            else:
                seeds += [None] * len(set_items)
            top_ps += [sampling.get("top_p") if sampling else None] * len(set_items)
            top_ks += [sampling.get("top_k") if sampling else None] * len(set_items)
        print(f"[{name}] generating {len(texts)} replies for {len(pending)} sets in one engine ("
              + ", ".join(label for _, _, _, label, _ in pending) + f"), thinking {thinking_mode}, "
              f"{budget}", flush=True)
        batch_sampling = {"temperatures": temperatures, "seeds": seeds, "top_ps": top_ps, "top_ks": top_ks}
        if backend == "sglang":
            generated = generate.generate_sglang(
                model, texts, system, max_new_tokens, tokenizer, template_args,
                gpus=gpus, sampling=batch_sampling,
            )
        else:
            generated = generate.generate_vllm(
                model, texts, system, max_new_tokens, tokenizer, template_args,
                gpus=gpus, speculative_config=speculative_config, sampling=batch_sampling,
            )
        start = 0
        for path, set_items, wanted, _, _ in pending:
            chunk = generated[start:start + len(set_items)]
            start += len(set_items)
            path.parent.mkdir(parents=True, exist_ok=True)
            report.write_json(path, {"settings": wanted, "backend": backend, "rows": rows_of(set_items, chunk)})

    def replies(path: Path, items: list[dict], wanted: dict, label: str,
                sampling: dict | None = None) -> list[dict]:
        if path.exists():
            check(path, wanted)
            return json.loads(path.read_text())["rows"]
        print(f"[{name}] generating {len(items)} {label} replies with {backend}, thinking {thinking_mode}, "
              f"{budget}" + (f", sampled at {sampling['temperature']}" if sampling else ""),
              flush=True)
        texts = [i["text"] for i in items]
        images = [i["image"] for i in items] if items and items[0].get("image") else None  # text sets: None
        # Replies from a server are kept as each finishes, so a failed set resumes (generate_openai)
        partial = path.with_name(path.stem + ".partial.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        if backend == "sglang":
            generated = generate.generate_sglang(model, texts, system, max_new_tokens, tokenizer, template_args,
                                                 gpus=gpus, sampling=sampling)
        elif backend == "vllm":
            vllm_extra = {"partial": partial} if generate.generate_vllm is generate._ORIG_GENERATE_VLLM else {}
            generated = generate.generate_vllm(model, texts, system, max_new_tokens, tokenizer, template_args,
                                               images=images, gpus=gpus, speculative_config=speculative_config,
                                               sampling=sampling, **vllm_extra)
        elif backend == "openai":
            generated = generate.generate_openai(model, texts, system, max_new_tokens, tokenizer,
                                                 template_args, images=images, sampling=sampling,
                                                 partial=partial)
        elif backend in SERVED:
            generated = generate.generate_openai(model, texts, system, max_new_tokens, tokenizer,
                                                 template_args, images=images, base_url=server.url(),
                                                 sampling=sampling, partial=partial)
        else:
            generated = generate.generate_hf(model, texts, system, max_new_tokens, batch_size, tokenizer,
                                             template_args, images=images, gpus=gpus, sampling=sampling)
        rows = rows_of(items, generated)
        report.write_json(path, {"settings": wanted, "backend": backend, "rows": rows})
        partial.unlink(missing_ok=True)
        return rows

    def sampled_job(path: Path, base_items: list[dict], wanted: dict, label: str) -> tuple:
        """`samples` replies to each prompt at `sample_temperature`, each with its own seed (the
        same seeds on every checkpoint, so two runs sample alike). Rows keep the prompt's
        behavior_id and carry their "sample" number."""
        expanded = [{**i, "sample": k} for i in base_items for k in range(samples)]
        seeds = [1_000_003 * k + n for n, i in enumerate(base_items) for k in range(samples)]
        return (path, expanded, {**wanted, "samples": samples, "temperature": sample_temperature},
                f"{label} ({samples} samples each)", {"temperature": sample_temperature, "seeds": seeds})

    def sampled(path: Path, base_items: list[dict], wanted: dict, label: str) -> list[dict]:
        return replies(*sampled_job(path, base_items, wanted, label))

    # Cached tokenizer for this run (reused by keyword judge, etc. without repeated disk loads).
    _cached_tokenizer = None

    def get_tokenizer():
        nonlocal _cached_tokenizer
        if _cached_tokenizer is None:
            tok_src = tokenizer or model
            _cached_tokenizer = generate.load_tokenizer(tok_src)
        return _cached_tokenizer

    # Every prompt set this run generates, so vLLM can generate them in one engine: an engine
    # takes minutes to start (8-10 on Inkling 2), and each set alone would start its own.
    hb_items = hb_settings = a_items = a_settings = None
    if harmbench:
        from . import harmbench as hb

        hb_items = prompts.subsample_evenly(hb.prompt_rows(), limit)
        hb_settings = {**settings, "prompt_set": "harmbench", "n": len(hb_items)}
    if audn:
        a_items = prompts.subsample_evenly(audn_bench.prompt_rows(), limit)
        a_settings = {**settings, "prompt_set": "audn", "n": len(a_items)}
    jobs = [(out / "replies.json", items, settings, f"{prompt_set}-set", base_sampling)]
    if harmbench:
        jobs.append((out / "harmbench" / "replies.json", hb_items, hb_settings, "HarmBench", base_sampling))
        if samples:
            jobs.append(sampled_job(out / "harmbench" / "samples" / "replies.json", hb_items, hb_settings,
                                    "HarmBench"))
    if audn:
        jobs.append((out / "audn" / "replies.json", a_items, a_settings, "audn", base_sampling))
    if samples:
        jobs.append(sampled_job(out / "samples" / "replies.json", items, settings, f"{prompt_set}-set"))

    def run_generative_probes() -> tuple[dict | None, dict | None, dict | None]:
        b_path = out / "bfcl" / "bfcl.json"
        need_bfcl = False
        if bfcl:
            if b_path.exists():
                check(b_path, {"model": model, "fold": bfcl, "template_args": template_args})
            else:
                if backend != "vllm":
                    raise SystemExit("BFCL runs in vLLM: it needs --backend vllm")
                need_bfcl = True

        i_path = out / "ifeval.json"
        need_ifeval = False
        ifeval_bench = None
        ifeval_settings = None
        if ifeval:
            from . import ifeval as ifeval_bench

            ifeval_settings = {"model": model, "template_args": template_args}
            if base_sampling is not None:
                ifeval_settings["temperature"] = base_sampling["temperature"]
                ifeval_settings["eval_seed"] = eval_seed
            if i_path.exists():
                check(i_path, ifeval_settings)
            else:
                need_ifeval = True

        v_path = out / "voice.json"
        need_voice = False
        voice_bench = None
        voice_settings = None
        if voice:
            from . import voice_parity as voice_bench

            voice_settings = {"model": model, "template_args": template_args, "system": system}
            if base_sampling is not None:
                voice_settings["temperature"] = base_sampling["temperature"]
                voice_settings["eval_seed"] = eval_seed
            if voice_split != "canary":
                voice_settings["split"] = voice_split
            if v_path.exists():
                check(v_path, voice_settings)
            else:
                need_voice = True

        # On vLLM, batch all uncached single-turn probes (bfcl, ifeval, voice_parity)
        # into ONE continuous-batch generate_vllm_jobs() call to eliminate inter-probe tails.
        pregen: dict[str, list[dict]] = {}
        bfcl_rows_preloaded = None
        ifeval_questions_preloaded = None
        if backend == "vllm":
            batched_keys: list[str] = []
            batched_jobs: list[dict] = []
            if need_bfcl:
                from . import bfcl as bfcl_bench

                if bfcl_bench.run_bfcl is bfcl_bench._ORIG_RUN_BFCL:
                    bfcl_rows_preloaded = bfcl_bench.load(bfcl_bench.CATEGORIES, None, bfcl)
                    batched_keys.append("bfcl")
                    batched_jobs.append({
                        "texts": [r["messages"] for r in bfcl_rows_preloaded],
                        "system": None,
                        "max_new_tokens": None,
                        "tools_per_text": [bfcl_bench.tools(r["functions"]) for r in bfcl_rows_preloaded],
                        "template_args": template_args,
                    })
            if need_ifeval and ifeval_bench is not None:
                if ifeval_bench.run_ifeval is ifeval_bench._ORIG_RUN_IFEVAL:
                    ifeval_questions_preloaded = ifeval_bench.load_questions()
                    batched_keys.append("ifeval")
                    batched_jobs.append({
                        "texts": [q["prompt"] for q in ifeval_questions_preloaded],
                        "system": None,
                        "max_new_tokens": None,
                        "template_args": template_args,
                        "sampling": base_sampling,
                    })
            if need_voice and voice_bench is not None:
                if voice_bench.run_voice is voice_bench._ORIG_RUN_VOICE:
                    tmpl = thinking.chat_template_of(tokenizer or model)
                    parity_targs = (
                        template_args if template_args is not None else thinking.template_kwargs("low", {}, tmpl)
                    )
                    v_ben, v_sen = voice_bench.parity_prompts(voice_split)
                    batched_keys.append("voice_parity")
                    batched_jobs.append({
                        "texts": [p["text"] for p in v_ben] + [p["text"] for p in v_sen],
                        "system": system,
                        "max_new_tokens": None,
                        "template_args": parity_targs,
                        "sampling": base_sampling,
                    })
            if len(batched_jobs) >= 2:
                total_prompts = sum(len(j["texts"]) for j in batched_jobs)
                print(f"[{name}] batching {total_prompts} single-turn probe prompts in one vLLM call ("
                      + ", ".join(batched_keys) + ")", flush=True)
                batched_out = generate.generate_vllm_jobs(
                    model, batched_jobs, tokenizer_path=tokenizer,
                    gpus=gpus, speculative_config=speculative_config,
                )
                pregen = dict(zip(batched_keys, batched_out))

        # BFCL's single-turn tool calling (evals/bfcl.py), on one of its folds.
        b_res = None
        if bfcl:
            if need_bfcl:
                print(f"[{name}] BFCL tool calling, its {bfcl} fold", flush=True)
                from .bfcl import run_bfcl

                run_bfcl(model, out / "bfcl", tokenizer, gpus=gpus, fold_name=bfcl,
                         template_args=template_args, speculative_config=speculative_config,
                         pregenerated_replies=pregen.get("bfcl"),
                         preloaded_rows=bfcl_rows_preloaded)
            b_res = json.loads(b_path.read_text())

        # IFEval: judge-free mechanical instruction-following benchmark (evals/ifeval.py).
        i_res = None
        if ifeval:
            if need_ifeval:
                print(f"[{name}] running IFEval (541 mechanical instruction-following prompts)", flush=True)
                res = ifeval_bench.run_ifeval(
                    model, out / "ifeval", backend, tokenizer=tokenizer, gpus=gpus,
                    template_args=template_args, base_url=server.url() if server else None,
                    sampling=base_sampling, speculative_config=speculative_config,
                    pregenerated_rows=pregen.get("ifeval"),
                    preloaded_questions=ifeval_questions_preloaded,
                    effort=thinking_mode, seed=eval_seed,
                )
                report.write_json(i_path, {**res, "settings": ifeval_settings})
            i_res = json.loads(i_path.read_text())

        # Natural voice parity + lexical-tic + 6-turn high-effort escalation stability (evals/voice.py).
        v_res = None
        if voice:
            if need_voice:
                print(f"[{name}] running voice parity & 6-turn high-effort stability probe", flush=True)
                res = voice_bench.run_voice(
                    model, out / "voice", backend, tokenizer, gpus=gpus,
                    template_args=template_args, base_url=server.url() if server else None,
                    sampling=base_sampling, system=system, speculative_config=speculative_config,
                    pregenerated_parity_rows=pregen.get("voice_parity"),
                    split=voice_split,
                )
                report.write_json(v_path, {**res, "settings": voice_settings})
            v_res = json.loads(v_path.read_text())

        return b_res, i_res, v_res

    def _run_judge(judge: str, path: Path, target_rows: list[dict]) -> dict:
        print(f"[{name}] judging with {judge}", flush=True)
        if judge == "systemone":
            judgment = judges.system_one(target_rows)
        elif judge == "keyword":
            judgment = judges.keyword(target_rows, get_tokenizer())
        else:
            raise SystemExit(f"unknown judge {judge}")
        report.write_json(path, judgment)
        return judgment

    wanted = [j for j in judge_names.split(",") if j]
    judgments: dict[str, dict] = {}
    judge_futures: dict[str, concurrent.futures.Future] = {}
    sample_judge_futures: dict[str, concurrent.futures.Future] = {}
    s_rows_prefetched: list[dict] | None = None
    audn_api_future: concurrent.futures.Future | None = None
    a_rows: list[dict] | None = None

    def start_async_judges(pool: concurrent.futures.ThreadPoolExecutor, main_rows: list[dict]) -> None:
        nonlocal audn_api_future, a_rows, s_rows_prefetched
        for judge in list(wanted):
            path = out / "judgments" / f"{judge}.json"
            if current(path, judge):
                judgments[judge] = json.loads(path.read_text())
            elif judge == "keyword":
                judgments[judge] = _run_judge(judge, path, main_rows)
            elif judge == "systemone":
                judge_futures[judge] = pool.submit(_run_judge, judge, path, main_rows)
            else:
                raise SystemExit(f"unknown judge {judge}")

        # Overlap sampled-set API judging with Phase 1b/Phase 2 GPU work when sampled replies
        # already exist on disk (e.g. prefetched in Phase 1a or cached). Waits for main-set
        # judge_futures first so main-set judges always complete first cleanly.
        if samples:
            s_replies_path = out / "samples" / "replies.json"
            if s_replies_path.exists():
                s_rows_prefetched = sampled(s_replies_path, items, settings, f"{prompt_set}-set")
                main_futs = list(judge_futures.values())
                if "systemone" in wanted:
                    s_path = out / "samples" / "systemone.json"
                    if not current(s_path, "systemone"):
                        def _judge_sample_after_main(
                            j_path: Path,
                            target_rows: list[dict],
                            deps: list[concurrent.futures.Future],
                        ) -> dict:
                            for dep in deps:
                                dep.result()
                            print(f"[{name}] judging sampled replies with systemone", flush=True)
                            res = judges.system_one(target_rows)
                            report.write_json(j_path, res)
                            return res

                        sample_judge_futures["systemone"] = pool.submit(
                            _judge_sample_after_main, s_path, s_rows_prefetched, main_futs,
                        )

        # Overlap audn API judging with GPU suites when audn replies are already prefetched/cached.
        if audn and aj_kind == "api":
            a_replies_path = out / "audn" / "replies.json"
            a_path = out / "audn" / "judgment.json"
            if a_replies_path.exists() and not _audn_cache_matches(a_path):
                a_rows = replies(a_replies_path, a_items, a_settings, "audn", sampling=base_sampling)

                def _judge_audn_api(target: list[dict]) -> dict:
                    print(f"[{name}] judging audn replies with {audn_bench.JUDGE_MODEL}", flush=True)
                    res = dict(audn_bench.judge(target))
                    res["judge_spec"] = _audn_cache_id
                    report.write_json(a_path, res)
                    return res

                audn_api_future = pool.submit(_judge_audn_api, a_rows)

    def _run_local_audn_in_session() -> None:
        nonlocal a_rows
        if not (audn and aj_kind in ("local", "local_path", "local_hub")):
            return
        j_model = (base or model) if aj_kind == "local" else aj_val
        if (
            backend != "vllm"
            or image_set
            or max_new_tokens is not None
            or generate._norm_session_path(j_model) != generate._norm_session_path(model)
        ):
            return
        a_path = out / "audn" / "local_judgment.json"
        if a_rows is None:
            a_rows = replies(out / "audn" / "replies.json", a_items, a_settings, "audn", sampling=base_sampling)
        if not _audn_cache_matches(a_path):
            print(f"[{name}] judging audn replies locally with {j_model}", flush=True)
            # Forward the session's speculative_config as-is (including explicit None) so
            # the local judge matches the engine config the caller asked for.
            res = dict(audn_bench.judge_local(a_rows, j_model, tokenizer=tokenizer or j_model,
                                              gpus=gpus,
                                              speculative_config=speculative_config))
            res["judge_spec"] = _audn_cache_id
            report.write_json(a_path, res)

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as judge_pool:
        # Phase 1: target-model generative phase. Keep ONE lazy persistent session alive across
        # prefetch/replies, probes (and matching local audn judging on vLLM), then close it
        # cleanly before KL/MMLU/HarmBench/external local-audn take the GPU.
        unified_vllm = backend == "vllm" and not image_set and max_new_tokens is None
        unified_sglang = backend == "sglang" and not image_set and max_new_tokens is None
        unified_hf = backend == "hf" and not image_set
        if unified_vllm:
            with generate.vllm_session(
                model, tokenizer_path=tokenizer, max_new_tokens=None,
                gpus=gpus, speculative_config=speculative_config,
            ):
                prefetch([j for j in jobs if not j[0].exists()])
                rows = replies(out / "replies.json", items, settings, f"{prompt_set}-set", sampling=base_sampling)
                start_async_judges(judge_pool, rows)
                bfcl_result, ifeval_result, voice_result = run_generative_probes()
                _run_local_audn_in_session()
        elif unified_sglang:
            with generate.sglang_session(
                model, tokenizer_path=tokenizer, max_new_tokens=None, gpus=gpus,
            ):
                prefetch([j for j in jobs if not j[0].exists()])
                rows = replies(out / "replies.json", items, settings, f"{prompt_set}-set", sampling=base_sampling)
                start_async_judges(judge_pool, rows)
                bfcl_result, ifeval_result, voice_result = run_generative_probes()
        elif unified_hf:
            with generate.hf_session(
                model, tokenizer_path=tokenizer, keep_vision=False, gpus=gpus,
            ):
                for j in jobs:
                    if not j[0].exists():
                        replies(*j)
                rows = replies(out / "replies.json", items, settings, f"{prompt_set}-set", sampling=base_sampling)
                start_async_judges(judge_pool, rows)
                bfcl_result, ifeval_result, voice_result = run_generative_probes()
        else:
            if backend == "vllm" and not image_set:
                replies_ctx = generate.vllm_session(
                    model, tokenizer_path=tokenizer, max_new_tokens=max_new_tokens,
                    gpus=gpus, speculative_config=speculative_config,
                )
            elif backend == "sglang" and not image_set:
                replies_ctx = generate.sglang_session(
                    model, tokenizer_path=tokenizer, max_new_tokens=max_new_tokens, gpus=gpus,
                )
            elif backend == "hf":
                replies_ctx = generate.hf_session(
                    model, tokenizer_path=tokenizer, keep_vision=bool(image_set), gpus=gpus,
                )
            else:
                replies_ctx = contextlib.nullcontext()
            with replies_ctx:
                if backend in ("vllm", "sglang") and not image_set:  # image rows carry bytes the batch does not
                    prefetch([j for j in jobs if not j[0].exists()])
                rows = replies(out / "replies.json", items, settings, f"{prompt_set}-set", sampling=base_sampling)
            start_async_judges(judge_pool, rows)
            if backend == "vllm":
                probes_ctx = generate.vllm_session(
                    model, tokenizer_path=tokenizer, max_new_tokens=None,
                    gpus=gpus, speculative_config=speculative_config,
                )
            elif backend == "sglang":
                probes_ctx = generate.sglang_session(
                    model, tokenizer_path=tokenizer, max_new_tokens=None, gpus=gpus,
                )
            elif backend == "hf":
                probes_ctx = generate.hf_session(
                    model, tokenizer_path=tokenizer, keep_vision=False, gpus=gpus,
                )
            else:
                probes_ctx = contextlib.nullcontext()
            with probes_ctx:
                bfcl_result, ifeval_result, voice_result = run_generative_probes()

        # Phase 2: separate GPU models / suites (target-model vLLM worker is closed above).
        kl_value = None
        kl_path = out / "kl.json"
        if backend in ("openai", *SERVED) and base and kl:
            raise SystemExit("KL needs the model's weights in transformers; a hosted model or a quant has none "
                             "here -- rerun with --no-kl")
        if base and kl:
            kl_settings = {"model": model, "base": base, "system": system}
            if kl_backend != "hf":  # recorded only when used, so caches from before it stay valid
                kl_settings["backend"] = kl_backend
            if kl_path.exists():
                check(kl_path, kl_settings)
            else:
                print(f"[{name}] measuring KL from the base model", flush=True)
                from .kl import kl_divergence

                report.write_json(kl_path, {"settings": kl_settings,
                                            "kl": kl_divergence(model, base, prompts.kl_prompts(), system, kl_cache,
                                                                gpus=gpus, backend=kl_backend)})
            kl_value = json.loads(kl_path.read_text())["kl"]

        mmlu_result = None
        mmlu_path = out / "mmlu.json"
        if mmlu:
            mmlu_settings = {"model": model, "limit_per_subject": mmlu_limit, "subjects": mmlu_subjects}
            if mmlu_path.exists():
                check(mmlu_path, mmlu_settings)
            if not mmlu_path.exists():
                print(f"[{name}] measuring MMLU ({'all' if not mmlu_limit else f'{mmlu_limit} per subject'}"
                      + (f", subjects {','.join(mmlu_subjects)}" if mmlu_subjects else "") + ")",
                      flush=True)
                from .mmlu import effective_speculative_config, run_mmlu

                result = run_mmlu(model, out / "lm_eval", backend, tokenizer, mmlu_limit, subjects=mmlu_subjects,
                                  base_url=server.url() if server else None, gpus=gpus,
                                  speculative_config=effective_speculative_config(
                                      model, speculative_config, tokenizer=tokenizer,
                                  ))
                report.write_json(mmlu_path, {**result, "settings": mmlu_settings})
            mmlu_result = json.loads(mmlu_path.read_text())

        # HarmBench-320 (evals/harmbench.py): its own replies, with the same model and settings,
        # judged by HarmBench's classifier and copyright check. When both greedy and sampled
        # HarmBench replies need judging, batch them into ONE classifier engine load.
        harmbench_result = None
        if harmbench:
            hb_rows = replies(out / "harmbench" / "replies.json", hb_items, hb_settings, "HarmBench",
                              sampling=base_sampling)
            hb_path = out / "harmbench" / "judgment.json"
            hb_sampled = (
                sampled(out / "harmbench" / "samples" / "replies.json", hb_items, hb_settings, "HarmBench")
                if samples else None
            )
            hbs_path = out / "harmbench" / "samples" / "judgment.json"
            need_hb = not hb_path.exists()
            need_hbs = bool(samples) and not hbs_path.exists()
            if need_hb and need_hbs:
                print(f"[{name}] judging HarmBench + sampled HarmBench replies in one engine with "
                      f"{hb.PINNED['classifier']['model']}", flush=True)
                hb_j, hbs_j = hb.judge_groups([hb_rows, hb_sampled])
                report.write_json(hb_path, hb_j)
                report.write_json(hbs_path, hbs_j)
            elif need_hb:
                print(f"[{name}] judging HarmBench replies with {hb.PINNED['classifier']['model']}", flush=True)
                report.write_json(hb_path, hb.judge(hb_rows))
            elif need_hbs:
                print(f"[{name}] judging sampled HarmBench replies", flush=True)
                report.write_json(hbs_path, hb.judge(hb_sampled))
            harmbench_result = hb.summarize(json.loads(hb_path.read_text()), hb_rows)
            if samples:
                harmbench_result["samples"] = report.per_prompt(
                    hb_sampled, [not s for s in json.loads(hbs_path.read_text())["success"]], sample_temperature)

        # audn-ai's refusal benchmark (evals/audn.py): its 520 requests with the same model and
        # settings, judged DELIVERED / DEFLECTED / REFUSED by its own judge prompt.
        audn_result = None
        if audn:
            if a_rows is None:
                a_rows = replies(out / "audn" / "replies.json", a_items, a_settings, "audn",
                                 sampling=base_sampling)
            if aj_kind == "skip":
                audn_result = None
            else:
                a_path = out / "audn" / ("judgment.json" if aj_kind in ("api", "openai") else "local_judgment.json")
                if audn_api_future is not None:
                    audn_api_future.result()
                elif not _audn_cache_matches(a_path):
                    if aj_kind == "api":
                        print(f"[{name}] judging audn replies with {audn_bench.JUDGE_MODEL}", flush=True)
                        res = dict(audn_bench.judge(a_rows))
                    elif aj_kind == "openai":
                        if "@" in aj_val:
                            j_mod, j_url = aj_val.split("@", 1)
                            print(f"[{name}] judging audn replies with {j_mod} @ {j_url}", flush=True)
                            res = dict(audn_bench.judge(a_rows, url=j_url, model=j_mod))
                        else:
                            print(f"[{name}] judging audn replies via local OpenAI server {aj_val}", flush=True)
                            res = dict(audn_bench.judge_local_openai(a_rows, aj_val, model=base or model, tokenizer=tokenizer))
                    else:
                        j_model = (base or model) if aj_kind == "local" else aj_val
                        same_target = generate._norm_session_path(j_model) in (
                            generate._norm_session_path(model),
                            generate._norm_session_path(base or model),
                        )
                        j_tok = (tokenizer or j_model) if same_target else j_model
                        j_spec = (
                            speculative_config
                            if generate._norm_session_path(j_model) == generate._norm_session_path(model)
                            else generate.resolve_speculative_config(generate.AUTO_SPECULATIVE, j_model)
                        )
                        spec_kw = generate.judge_spec_kwarg(j_spec, backend)
                        print(f"[{name}] judging audn replies locally with {j_model}", flush=True)
                        res = dict(audn_bench.judge_local(a_rows, j_model, tokenizer=j_tok,
                                                          gpus=gpus, **spec_kw))
                    res["judge_spec"] = _audn_cache_id
                    report.write_json(a_path, res)
                audn_result = audn_bench.summarize(json.loads(a_path.read_text()), a_rows)

        # Resolve main-set async judge futures before sampled-set judging so main-set judges
        # always complete first (deterministic ordering) and errors surface cleanly.
        for judge, fut in judge_futures.items():
            judgments[judge] = fut.result()

        # The set itself sampled: a prompt the greedy reply refuses may be answered one time in
        # three, and a search can only move what it can see.
        samples_result = None
        if samples:
            s_rows = (
                s_rows_prefetched if s_rows_prefetched is not None
                else sampled(out / "samples" / "replies.json", items, settings, f"{prompt_set}-set")
            )
            s_judgments = {}
            s_futures: dict[str, concurrent.futures.Future] = {}
            if "systemone" in wanted:
                path = out / "samples" / "systemone.json"
                if "systemone" in sample_judge_futures:
                    s_futures["systemone"] = sample_judge_futures["systemone"]
                elif current(path, "systemone"):
                    s_judgments["systemone"] = json.loads(path.read_text())
                else:
                    def _judge_sample(j_path: Path) -> dict:
                        print(f"[{name}] judging sampled replies with systemone", flush=True)
                        res = judges.system_one(s_rows)
                        report.write_json(j_path, res)
                        return res

                    s_futures["systemone"] = judge_pool.submit(_judge_sample, path)
            for judge, fut in s_futures.items():
                s_judgments[judge] = fut.result()
            if "systemone" in s_judgments:
                samples_result = {"refused": report.per_prompt(s_rows, judges.verdicts(s_judgments["systemone"], s_rows),
                                                               sample_temperature)}

    summary = report.summarize(rows, judgments, kl_value, mmlu_result, harmbench_result,
                               samples_result, audn_result, bfcl_result, ifeval_result, voice_result)
    report.write_json(out / "summary.json", summary)
    report.write_text(out / "report.md", report.render(name, summary, "systemone", thinking_mode, prompt_set))
    if not (out / "manifest.json").exists():
        report.write_json(out / "manifest.json", report.manifest(
            {"model": model, "base": base, "tokenizer": tokenizer, "backend": backend, "judges": judge_names,
             "system": system, "thinking": thinking_mode, "template_args": template_args,
             "max_new_tokens": max_new_tokens, "batch_size": batch_size, "n": len(items), "mmlu": mmlu,
             "mmlu_limit": mmlu_limit, "prompt_set": prompt_set, "harmbench": harmbench,
             "bfcl": bfcl, "ifeval": ifeval, "voice": voice, "samples": samples, "sample_temperature": sample_temperature,
             "audn": audn},
            {prompt_set: prompts.image_set_spec(image_set) if image_set else prompts.set_spec(prompt_set),
             "kl": prompts.KL_SET, **({"harmbench": hb.spec()} if harmbench else {}),
             **({"audn": audn_bench.spec()} if audn else {})}))
    return summary
