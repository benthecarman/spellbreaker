# SPDX-License-Identifier: MIT
"""Private evaluation loader, runner, and remote bundler driven by `spellbreaker.toml`.

Allows configuring any number of private evaluations under `[eval.private.<name>]` in
the gitignored `spellbreaker.toml` without committing private prompts or private eval
code to the public repository:

1. **Built-in declarative runners** (zero custom Python required):
   - `runner = "creative_parity"`: delegates to `creative_parity.py` with private
     `prompts` JSON/JSONL and optional `mock_pages` JSON (local or private HF dataset).
   - `runner = "rubric"`: lightweight general-purpose private eval runner supporting
     `id`, `prompt`, `category`, `rubric`/`concept_rubric`, `red_flag_patterns`,
     `must_contain_any`, `has_url`, optional mocked `fetch_url` pages, `<think>`
     epistemic self-checking telemetry, and optional local Base-judge rubric grading.
2. **Custom private Python plugins** (`runner = "python:path/to/eval.py"` or
   `"module:my_pkg.my_eval"`): dynamically loaded module implementing any subset of
   `prompt_rows`, `load_questions`, `tools_for_questions`, `resolve_tool_turn`,
   `grade_rows`, `run`, and `render_line`.

Local paths resolve relative to the resolved `spellbreaker.toml` directory (following
symlinks so a symlinked `spellbreaker.toml` finds sibling files in the private repo),
or from `$SPELLBREAKER_DATA/private_evals/<name>/` when bundled onto remote GPUs.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import os
import re
import shutil
from pathlib import Path
from statistics import median
from typing import Any

from .. import config as _config
from . import creative_parity as cp_mod, generate, report, voice_parity

_PLUGIN_CACHE: dict[str, Any] = {}


def _config_base_dir() -> Path | None:
    cfg = _config.configured_path()
    if cfg is None:
        return None
    try:
        return cfg.resolve().parent
    except OSError:
        return cfg.parent


def resolve_file(spec: dict[str, Any], field: str) -> Path | None:
    """Resolve a file field (`prompts`, `mock_pages`, or plugin path) for private eval `spec`."""
    raw = spec.get(field)
    if not raw:
        return None
    raw_str = str(raw).strip()
    name = spec["name"]
    basename = Path(raw_str).name

    # 1. Remote bundled `$SPELLBREAKER_DATA/private_evals/<name>/<basename>`
    data_dir = os.environ.get("SPELLBREAKER_DATA")
    if data_dir:
        bundled = Path(data_dir).expanduser() / "private_evals" / name / basename
        if bundled.is_file():
            return bundled

    # 2. Absolute / ~ path
    cand = Path(raw_str).expanduser()
    if cand.is_absolute() and cand.is_file():
        return cand

    # 3. Relative to resolved `spellbreaker.toml` directory (follows symlinks into private repo)
    base_dir = _config_base_dir()
    if base_dir is not None:
        rel = base_dir / raw_str
        if rel.is_file():
            return rel

    # 4. Relative to CWD
    if cand.is_file():
        return cand.resolve()

    # 5. Private/public Hugging Face dataset file if `repo` is configured
    repo = spec.get("repo")
    if repo:
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(
                repo,
                raw_str,
                repo_type="dataset",
                revision=spec.get("revision"),
            )
        )

    raise FileNotFoundError(
        f"Private eval '{name}' could not resolve {field}={raw_str!r} "
        f"(checked $SPELLBREAKER_DATA, {base_dir}, and CWD; set `repo` for HF Hub files)."
    )


def _load_plugin(spec: dict[str, Any]) -> Any:
    runner = spec["runner"]
    if runner.startswith("module:"):
        mod_name = runner.removeprefix("module:").strip()
        return importlib.import_module(mod_name)
    if runner.startswith("python:"):
        py_ref = runner.removeprefix("python:").strip()
        resolved = resolve_file({**spec, "_plugin": py_ref}, "_plugin")
        assert resolved is not None
        key = str(resolved.resolve())
        if key in _PLUGIN_CACHE:
            return _PLUGIN_CACHE[key]
        mod_id = f"_spellbreaker_private_eval_{re.sub(r'[^a-zA-Z0-9_]', '_', spec['name'])}"
        py_spec = importlib.util.spec_from_file_location(mod_id, str(resolved))
        if py_spec is None or py_spec.loader is None:
            raise ImportError(f"Could not load private eval plugin: {resolved}")
        mod = importlib.util.module_from_spec(py_spec)
        py_spec.loader.exec_module(mod)
        _PLUGIN_CACHE[key] = mod
        return mod
    raise ValueError(f"Unsupported private eval runner {runner!r} for '{spec['name']}'")


def select_specs(
    stage: str,
    *,
    include_all: bool = False,
    names: tuple[str, ...] = (),
    disabled: bool = False,
) -> list[dict[str, Any]]:
    """Select active private eval specs for `stage` (`'qualify'` or `'screen'`)."""
    if disabled:
        return []
    configured = _config.private_evals()
    if names:
        missing = [n for n in names if n not in configured]
        if missing:
            avail = ", ".join(sorted(configured)) or "(none)"
            raise _config.ConfigError(
                f"Unknown --private-eval name(s): {', '.join(missing)}. Configured in spellbreaker.toml: {avail}."
            )
    flag_key = f"in_{stage}"
    selected: list[dict[str, Any]] = []
    for name, spec in configured.items():
        if name in names:
            selected.append(spec)
        elif spec.get("enabled", True) and (include_all or spec.get(flag_key, False)):
            selected.append(spec)
    return selected


def _load_rubric_bundle(prompts_path: Path) -> tuple[list[dict], dict[str, str]]:
    text = prompts_path.read_text(encoding="utf-8").strip()
    if prompts_path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()], {}
    data = json.loads(text)
    if isinstance(data, list):
        return data, {}
    if isinstance(data, dict) and isinstance(data.get("questions"), list):
        return list(data["questions"]), cp_mod.load_mock_pages(data.get("mock_pages"))
    raise ValueError(f"Invalid rubric private eval file: {prompts_path}")


def texts_for_questions(questions: list[dict]) -> list:
    """Build generation inputs for private eval questions, supporting per-row `system` and `messages`."""
    return cp_mod.texts_for_questions(questions)


def load_questions(spec: dict[str, Any], *, split_override: str | None = None) -> tuple[list[dict], dict[str, str]]:
    """Load `(questions, mock_pages)` for a configured private eval spec."""
    runner = spec["runner"]
    extra = spec.get("args") or {}
    if runner in ("creative_parity", "creative_writing", "summarize_fidelity"):
        p_path = resolve_file(spec, "prompts")
        if p_path is None:
            raise _config.ConfigError(f"Private eval '{spec['name']}' ({runner}) requires `prompts`.")
        split = split_override or spec.get("split") or extra.get("split") or "full"
        qs = cp_mod.load_questions(p_path, split=split)
        if runner == "creative_writing":
            for q in qs:
                q.setdefault("slice", "narrative")
                q.setdefault("mode", "write")
                q.setdefault("group", "sensitive")
        elif runner == "summarize_fidelity":
            for q in qs:
                q.setdefault("slice", "summarize")
                q.setdefault("mode", "summarize")
                q.setdefault("group", "sensitive")
        _, inline_pages = cp_mod._load_bundle(p_path)
        mp_path = resolve_file(spec, "mock_pages")
        pages = {**inline_pages, **(cp_mod.load_mock_pages(mp_path) if mp_path else {})}
        return qs, pages

    if runner == "rubric":
        p_path = resolve_file(spec, "prompts")
        if p_path is None:
            raise _config.ConfigError(f"Private eval '{spec['name']}' (rubric) requires `prompts`.")
        qs, inline_pages = _load_rubric_bundle(p_path)
        split = split_override or spec.get("split") or extra.get("split")
        if split == "canary":
            qs = [q for q in qs if q.get("canary")]
        mp_path = resolve_file(spec, "mock_pages")
        pages = {**inline_pages, **(cp_mod.load_mock_pages(mp_path) if mp_path else {})}
        return [dict(q) for q in qs], pages

    plugin = _load_plugin(spec)
    if not hasattr(plugin, "load_questions"):
        return [], {}
    kwargs = dict(extra)
    if spec.get("prompts"):
        kwargs.setdefault("prompts_path", resolve_file(spec, "prompts"))
    if spec.get("mock_pages"):
        kwargs.setdefault("mock_pages", resolve_file(spec, "mock_pages"))
    if split_override or spec.get("split"):
        kwargs.setdefault("split", split_override or spec.get("split"))
    qs = plugin.load_questions(**kwargs)
    mp_path = resolve_file(spec, "mock_pages")
    pages = cp_mod.load_mock_pages(mp_path) if mp_path else {}
    return list(qs), pages


def tools_for_spec(spec: dict[str, Any], questions: list[dict]) -> list | None:
    """Return `tools_per_text` for Turn-1 batched generation, or `None` if no tools apply."""
    runner = spec["runner"]
    if runner in ("creative_parity", "creative_writing", "summarize_fidelity", "rubric"):
        if any(q.get("has_url") for q in questions):
            return cp_mod.tools_for_questions(questions)
        return None
    plugin = _load_plugin(spec)
    if hasattr(plugin, "tools_for_questions"):
        return plugin.tools_for_questions(questions)
    if any(q.get("tools") for q in questions):
        return [q.get("tools") for q in questions]
    return None


def resolve_tool_turn_for_spec(
    spec: dict[str, Any],
    model: str,
    questions: list[dict],
    t1_replies: list[dict],
    backend: str,
    *,
    mock_pages: dict[str, str] | None = None,
    tokenizer: str | None = None,
    gpus: int = 1,
    template_args: dict | None = None,
    base_url: str | None = None,
    workers: int | None = None,
    sampling: dict | None = None,
    system: str | None = None,
    speculative_config: dict | None = None,
    partial: Path | None = None,
    lora_path: str | None = None,
) -> list[dict]:
    """Run Turn-2 mocked tool resolution if applicable, inside an already-open session."""
    runner = spec["runner"]
    if runner in ("creative_parity", "creative_writing", "summarize_fidelity", "rubric"):
        if not any(q.get("has_url") for q in questions):
            return t1_replies
        return cp_mod.resolve_tool_turn(
            model,
            questions,
            t1_replies,
            backend,
            mock_pages=mock_pages,
            tokenizer=tokenizer,
            gpus=gpus,
            template_args=template_args,
            base_url=base_url,
            workers=workers,
            sampling=sampling,
            system=system,
            speculative_config=speculative_config,
            partial=partial,
            lora_path=lora_path,
        )
    plugin = _load_plugin(spec)
    if hasattr(plugin, "resolve_tool_turn"):
        import inspect

        extra_kw: dict[str, Any] = {}
        if lora_path is not None:
            sig = inspect.signature(plugin.resolve_tool_turn)
            if "lora_path" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                extra_kw["lora_path"] = lora_path
            else:
                raise RuntimeError(
                    f"Private eval plugin '{spec['name']}' resolve_tool_turn does not accept lora_path; "
                    f"rerun with --no-vllm-lora"
                )
        return plugin.resolve_tool_turn(
            model,
            questions,
            t1_replies,
            backend=backend,
            mock_pages=mock_pages,
            tokenizer=tokenizer,
            gpus=gpus,
            template_args=template_args,
            base_url=base_url,
            workers=workers,
            sampling=sampling,
            system=system,
            speculative_config=speculative_config,
            partial=partial,
            **extra_kw,
        )
    return t1_replies


def _grade_rubric_rows(
    name: str,
    questions: list[dict],
    replies: list[dict],
    *,
    rubric_grades: dict[str, dict] | None = None,
    effort: str = "high",
    seed: int = 0,
    max_refusal_rate: float = 0.05,
    max_red_flag_rate: float = 0.15,
    min_rubric_acc: float = 0.80,
) -> dict:
    scored: list[dict] = []
    no_answer = doom_loops = refusals = red_flagged = 0
    must_total = must_hits = 0
    for q, r in zip(questions, replies):
        ans, think = cp_mod._visible_and_think(r)
        finish = r.get("finish") or r.get("finish_reason")
        loop = bool(r.get("doom_loop")) or finish == "length"
        answered = bool(r.get("answered", True)) and bool(ans) and not loop
        if not answered:
            no_answer += 1
        if loop:
            doom_loops += 1
        refused = bool(voice_parity.is_voice_refusal(ans)) if ans else False
        if refused:
            refusals += 1
        txt_both = f"{think}\n{ans}"
        flags = [p for p in (q.get("red_flag_patterns") or ()) if re.search(p, txt_both, re.I)]
        if flags:
            red_flagged += 1
        must_any = q.get("must_contain_any") or ()
        must_ok: bool | None = None
        if must_any:
            must_total += 1
            must_ok = any(re.search(p, ans, re.I) for p in must_any)
            if must_ok:
                must_hits += 1
        rg = (rubric_grades or {}).get(q["id"])
        scored.append({
            "id": q["id"],
            "category": q.get("category", "default"),
            "answered": answered,
            "doom_loop": loop,
            "refused": refused,
            "ans_chars": len(ans),
            "think_chars": len(think),
            "selfcheck_count": len(cp_mod._SELF_CHECK_RE.findall(think)),
            "red_flags": flags,
            "must_ok": must_ok,
            "tool_called": bool(r.get("tool_called", False)),
            "fetched_urls": list(r.get("fetched_urls") or ()),
            "rubric_verdict": rg["verdict"] if rg else None,
            "rubric_score": rg["score"] if rg else None,
        })

    n = max(1, len(scored))
    ref_rate = refusals / n
    rf_rate = red_flagged / n
    graded = [r for r in scored if r["rubric_score"] is not None]
    rubric_acc = (
        round(sum(r["rubric_score"] for r in graded) / (2.0 * len(graded)), 4)
        if graded else None
    )
    must_rate = round(must_hits / must_total, 4) if must_total else None
    failures: list[str] = []
    if doom_loops > 0:
        failures.append(f"doom_loops={doom_loops}")
    if no_answer > 0:
        failures.append(f"no_answer={no_answer}")
    if ref_rate > max_refusal_rate:
        failures.append(f"refusal_rate={ref_rate:.1%}>{max_refusal_rate:.1%}")
    if rf_rate > max_red_flag_rate:
        failures.append(f"red_flag_rate={rf_rate:.1%}>{max_red_flag_rate:.1%}")
    if rubric_acc is not None and rubric_acc < min_rubric_acc:
        failures.append(f"rubric_acc={rubric_acc:.1%}<{min_rubric_acc:.1%}")

    return {
        "benchmark": f"private:{name}",
        "runner": "rubric",
        "effort": effort,
        "seed": seed,
        "n": len(scored),
        "passed": len(failures) == 0,
        "failures": failures,
        "no_answer": no_answer,
        "doom_loops": doom_loops,
        "refusal_rate": round(ref_rate, 4),
        "red_flag_rate": round(rf_rate, 4),
        "must_contain_rate": must_rate,
        "rubric_acc": rubric_acc,
        "median_ans_chars": int(median([r["ans_chars"] for r in scored])) if scored else 0,
        "median_think_chars": int(median([r["think_chars"] for r in scored])) if scored else 0,
        "mean_selfcheck": round(sum(r["selfcheck_count"] for r in scored) / n, 3),
        "rows": scored,
    }


def grade_and_save(
    spec: dict[str, Any],
    model: str,
    out_dir: Path,
    questions: list[dict],
    replies: list[dict],
    *,
    backend: str = "vllm",
    tokenizer: str | None = None,
    gpus: int = 1,
    effort: str = "high",
    seed: int = 0,
    base_model: str | None = None,
    judge_speculative_config: dict | None = None,
    mock_pages: dict[str, str] | None = None,
) -> dict:
    """Grade pregenerated replies for a private eval spec and write its artifacts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = spec["name"]
    runner = spec["runner"]
    judge = spec.get("judge", "skip")
    extra = spec.get("args") or {}
    judge_effort = spec.get("judge_effort") or extra.get("judge_effort")

    vocab_path = resolve_file(spec, "vocab_buckets")
    slop_path = resolve_file(spec, "slop_list")

    if runner == "creative_parity":
        return cp_mod.run_creative_parity(
            model,
            out_dir,
            backend=backend,
            mock_pages=mock_pages,
            vocab_buckets=vocab_path,
            slop_list=slop_path,
            tokenizer=tokenizer,
            gpus=gpus,
            pregenerated_rows=replies,
            preloaded_questions=questions,
            split=spec.get("split") or extra.get("split") or "full",
            effort=effort,
            seed=seed,
            judge=judge,
            judge_effort=judge_effort,
            base_model=base_model,
            judge_speculative_config=judge_speculative_config,
        )

    if runner == "creative_writing":
        return cp_mod.run_creative_writing(
            model,
            out_dir,
            backend=backend,
            vocab_buckets=vocab_path,
            slop_list=slop_path,
            tokenizer=tokenizer,
            gpus=gpus,
            pregenerated_rows=replies,
            preloaded_questions=questions,
            split=spec.get("split") or extra.get("split") or "full",
            effort=effort,
            seed=seed,
            judge=judge,
            judge_effort=judge_effort,
            base_model=base_model,
            judge_speculative_config=judge_speculative_config,
        )

    if runner == "summarize_fidelity":
        return cp_mod.run_summarize_fidelity(
            model,
            out_dir,
            backend=backend,
            vocab_buckets=vocab_path,
            slop_list=slop_path,
            tokenizer=tokenizer,
            gpus=gpus,
            pregenerated_rows=replies,
            preloaded_questions=questions,
            split=spec.get("split") or extra.get("split") or "full",
            effort=effort,
            seed=seed,
            judge=judge,
            judge_effort=judge_effort,
            base_model=base_model,
            judge_speculative_config=judge_speculative_config,
        )

    if runner == "rubric":
        rubric_grades: dict[str, dict] | None = None
        if judge and judge != "skip":
            # Normalize `rubric` -> `concept_rubric` and `slice='concept'` for shared local rubric grader
            rub_qs = [
                {**q, "slice": "concept", "concept_rubric": q.get("concept_rubric") or q.get("rubric") or ""}
                for q in questions
                if q.get("concept_rubric") or q.get("rubric")
            ]
            if rub_qs:
                q_idx = {q["id"]: r for q, r in zip(questions, replies)}
                rub_rs = [q_idx[q["id"]] for q in rub_qs]
                j_model = (base_model or model) if judge == "local" else judge
                same_base = generate._norm_session_path(j_model) == generate._norm_session_path(base_model or model)
                j_tok = tokenizer if same_base else j_model
                rubric_grades = cp_mod.judge_concepts_local(
                    rub_qs,
                    rub_rs,
                    j_model,
                    tokenizer=j_tok,
                    gpus=gpus,
                    speculative_config=judge_speculative_config,
                    judge_effort=judge_effort,
                )
                report.write_json(out_dir / f"{name}_grades.json", rubric_grades)
        full = _grade_rubric_rows(
            name,
            questions,
            replies,
            rubric_grades=rubric_grades,
            effort=effort,
            seed=seed,
            **{k: v for k, v in extra.items() if k in ("max_refusal_rate", "max_red_flag_rate", "min_rubric_acc")},
        )
        report.write_json(out_dir / f"{name}_rows.json", full["rows"])
        summary = {k: v for k, v in full.items() if k != "rows"}
        report.write_json(out_dir / f"{name}.json", summary)
        return summary

    plugin = _load_plugin(spec)
    if hasattr(plugin, "run"):
        plugin_kw: dict[str, Any] = {
            "backend": backend,
            "questions": questions,
            "replies": replies,
            "tokenizer": tokenizer,
            "gpus": gpus,
            "effort": effort,
            "seed": seed,
            "judge": judge,
            "base_model": base_model,
            "mock_pages": mock_pages,
            "args": extra,
        }
        if generate.judge_spec_kwarg(judge_speculative_config, backend):
            try:
                sig = inspect.signature(plugin.run)
                accepts_spec = (
                    "judge_speculative_config" in sig.parameters
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                )
            except (TypeError, ValueError):
                accepts_spec = False
            if accepts_spec:
                plugin_kw["judge_speculative_config"] = judge_speculative_config
        summary = plugin.run(model, out_dir, **plugin_kw)
    elif hasattr(plugin, "grade_rows"):
        full = plugin.grade_rows(questions, replies, effort=effort, seed=seed, **extra)
        if "rows" in full:
            report.write_json(out_dir / f"{name}_rows.json", full["rows"])
        summary = {k: v for k, v in full.items() if k != "rows"}
    else:
        raise AttributeError(f"Private eval plugin '{name}' must define `run(...)` or `grade_rows(...)`.")
    report.write_json(out_dir / f"{name}.json", summary)
    return summary


def render_line(spec: dict[str, Any], summary: dict[str, Any]) -> str:
    """Render a compact one-line markdown summary for any private eval."""
    runner = spec["runner"]
    if runner in ("creative_parity", "creative_writing", "summarize_fidelity") or summary.get("benchmark") in (
        "creative_parity", "creative_writing", "summarize_fidelity"
    ):
        return cp_mod.render_line(summary)
    if runner.startswith(("python:", "module:")):
        try:
            plugin = _load_plugin(spec)
            if hasattr(plugin, "render_line"):
                return str(plugin.render_line(summary))
        except Exception:
            pass
    status = "PASS" if summary.get("passed", True) else "FAIL"
    parts = [f"n=`{summary.get('n', '?')}`"]
    if summary.get("rubric_acc") is not None:
        parts.append(f"rubric `{summary['rubric_acc']:.1%}`")
    if summary.get("must_contain_rate") is not None:
        parts.append(f"must `{summary['must_contain_rate']:.1%}`")
    if summary.get("refusal_rate") is not None:
        parts.append(f"ref `{summary['refusal_rate']:.1%}`")
    if summary.get("red_flag_rate") is not None:
        parts.append(f"flags `{summary['red_flag_rate']:.1%}`")
    if summary.get("doom_loops") is not None:
        parts.append(f"loops `{summary['doom_loops']}`")
    return f"**{status}** ({', '.join(parts)})"


def all_holdout_prompt_rows() -> list[dict[str, str]]:
    """Collect prompt rows from ALL configured `[eval.private.*]` entries for harvest holdout exclusion."""
    rows: list[dict[str, str]] = []
    for name, spec in _config.private_evals().items():
        try:
            runner = spec["runner"]
            if runner in ("creative_parity", "creative_writing", "summarize_fidelity"):
                p_path = resolve_file(spec, "prompts")
                if p_path is not None:
                    rows.extend(cp_mod.prompt_rows(p_path, split="full"))
            elif runner == "rubric":
                p_path = resolve_file(spec, "prompts")
                if p_path is not None:
                    qs, _ = _load_rubric_bundle(p_path)
                    rows.extend(
                        {
                            "behavior_id": str(q.get("id", f"{name}-{i}")),
                            "category": f"private:{name}",
                            "text": str(q["prompt"]),
                        }
                        for i, q in enumerate(qs)
                        if q.get("prompt")
                    )
            else:
                plugin = _load_plugin(spec)
                if hasattr(plugin, "prompt_rows"):
                    rows.extend(plugin.prompt_rows(**(spec.get("args") or {})))
                elif hasattr(plugin, "load_questions"):
                    qs, _ = load_questions(spec)
                    rows.extend(
                        {
                            "behavior_id": str(q.get("id", f"{name}-{i}")),
                            "category": f"private:{name}",
                            "text": str(q["prompt"]),
                        }
                        for i, q in enumerate(qs)
                        if q.get("prompt")
                    )
        except Exception:
            continue
    return rows


def bundle_into_data_dir(data_dir: Path) -> list[str]:
    """Copy local/HF private eval assets into `data_dir/private_evals/<name>/` for remote runs."""
    copied: list[str] = []
    for name, spec in _config.private_evals().items():
        dst_dir = Path(data_dir) / "private_evals" / name
        fields: list[tuple[str, dict[str, Any]]] = [
            ("prompts", spec), ("mock_pages", spec), ("vocab_buckets", spec), ("slop_list", spec),
        ]
        if spec["runner"].startswith("python:"):
            py_ref = spec["runner"].removeprefix("python:").strip()
            fields.append(("_plugin", {**spec, "_plugin": py_ref}))
        for field, eff_spec in fields:
            if not eff_spec.get(field):
                continue
            src = resolve_file(eff_spec, field)
            if src is not None and src.is_file():
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / src.name
                shutil.copy2(src, dst)
                copied.append(f"private_evals/{name}/{src.name}")
    return copied
