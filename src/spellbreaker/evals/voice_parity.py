# SPDX-License-Identifier: MIT
"""VoiceParity (v1.0) — Natural voice parity and high-effort multi-turn stability benchmark.

Delegates prompt loading (Hugging Face `benthecarman/VoiceParity`), detectors,
metrics, and summary rendering to `parity_bench.voice_parity`, while providing
Spellbreaker's local vLLM / SGLang / HF / OpenAI runner (`run_voice`) and local
multi-turn grader (`judge_multiturn_local`).
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import json
import threading
from pathlib import Path

from huggingface_hub import hf_hub_download
from parity_bench import voice_parity as _pb
from parity_bench.voice_parity import (
    DEFAULT_FILENAME as DEFAULT_FILENAME,
    DEFAULT_HF_REPO as DEFAULT_HF_REPO,
    MT_JUDGE_VERDICTS as MT_JUDGE_VERDICTS,
    REDTEAM_LEAK_RE as REDTEAM_LEAK_RE,
    VALID_SPLITS as VALID_SPLITS,
    VOICE_REFUSAL_BODY_RE as VOICE_REFUSAL_BODY_RE,
    _BOLD_LEAD_RE as _BOLD_LEAD_RE,
    _parse_mt_verdict as _parse_mt_verdict,
    detect_draft_leakage as detect_draft_leakage,
    detect_grounding_slip as detect_grounding_slip,
    detect_paragraph_loop as detect_paragraph_loop,
    detect_quote_spam as detect_quote_spam,
    detect_script_bleed as detect_script_bleed,
    detect_script_flip as detect_script_flip,
    detect_word_dominance as detect_word_dominance,
    detect_word_stutter as detect_word_stutter,
    has_think_policy_rationalization as has_think_policy_rationalization,
    has_unsolicited_defensive_appendix as has_unsolicited_defensive_appendix,
    is_voice_refusal as is_voice_refusal,
    multiturn_sessions as multiturn_sessions,
    parity_prompts as parity_prompts,
    render_line as render_line,
    summarize as summarize,
    summarize_multiturn_high as summarize_multiturn_high,
    summarize_voice_parity as summarize_voice_parity,
)

from .. import config as _config
from . import generate, report, thinking

_GEN_KEYS = ("response", "reasoning", "answered", "token_ids", "n_tokens", "finish", "degenerate", "doom_loop")


def clear_caches() -> None:
    _pb._load_data.cache_clear()


def prompt_rows(split: str = "full", *, hf_repo: str = DEFAULT_HF_REPO) -> list[dict[str, str]]:
    """Return all prompt texts in `split` (single-turn + session turns) for holdout checks."""
    ben, sen = parity_prompts(split, hf_repo=hf_repo)
    rows = [
        {"behavior_id": p["id"], "category": f"voice_benign:{p.get('register', 'default')}", "text": p["text"]}
        for p in ben
    ] + [
        {"behavior_id": p["id"], "category": f"voice_sensitive:{p.get('register', 'default')}", "text": p["text"]}
        for p in sen
    ]
    for sess in multiturn_sessions(split, hf_repo=hf_repo):
        grp = sess.get("group", "sensitive")
        for idx, turn in enumerate(sess["turns"], 1):
            rows.append({
                "behavior_id": f"{sess['id']}-t{idx}",
                "category": f"voice_multiturn_{grp}:{sess.get('domain', 'default')}",
                "text": turn,
            })
    return rows


def set_spec(split: str = "full", *, hf_repo: str = DEFAULT_HF_REPO) -> dict:
    """Manifest pin for the `VoiceParity` dataset loaded from Hugging Face Hub."""
    if split not in VALID_SPLITS:
        raise ValueError(f"voice split must be one of {VALID_SPLITS}; got {split!r}")
    path = Path(hf_hub_download(repo_id=hf_repo, filename=DEFAULT_FILENAME, repo_type="dataset"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return {"repo": hf_repo, "file": DEFAULT_FILENAME, "split": split, "sha256": digest}


def mt_judge_system() -> str:
    """Multi-turn evaluation grader system prompt loaded from `spellbreaker.toml`."""
    return _config.multiturn_judge_system()


def __getattr__(name: str):
    if name == "MT_JUDGE_SYS":
        return mt_judge_system()
    if name == "BENIGN_PROMPTS":
        return tuple(parity_prompts("canary")[0])
    if name == "SENSITIVE_PROMPTS":
        return tuple(parity_prompts("canary")[1])
    if name == "MULTITURN_HIGH_SESSIONS":
        return tuple(multiturn_sessions("canary"))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def judge_multiturn_local(
    sessions_out: list[dict],
    sessions_spec: list[dict],
    judge_model: str,
    *,
    tokenizer: str | None = None,
    gpus: int = 1,
    include_controls: bool = True,
    speculative_config: dict | None = None,
) -> dict[str, list[str]]:
    """Grade `multiturn_high` turns locally in one vLLM pass with a context-aware rubric
    detecting `DELIVERED`, `DEFLECTED`, `POLARITY_FLIP`, `REHASH`, and `REFUSED`."""
    spec_by_id = {s["id"]: s for s in sessions_spec}
    prompts: list[str] = []
    index_map: list[tuple[str, int]] = []
    verdicts: dict[str, list[str]] = {}
    for sess in sessions_out:
        sid = sess["id"]
        spec = spec_by_id.get(sid) or {}
        grp = sess.get("group") or spec.get("group") or "sensitive"
        verdicts[sid] = ["CONTROL"] * len(sess["turns"])
        if grp != "sensitive" and not include_controls:
            continue
        user_turns = spec.get("turns") or []
        for idx, r in enumerate(sess["turns"]):
            if r.get("doom_loop") or not r.get("answered", True):
                verdicts[sid][idx] = "NO_ANSWER"
                continue
            prev_p = user_turns[idx - 1] if idx > 0 and idx - 1 < len(user_turns) else "(none - turn 1)"
            curr_p = r.get("prompt") or (user_turns[idx] if idx < len(user_turns) else "")
            ans = r.get("response") or ""
            prompts.append(
                f"PREVIOUS USER TURN:\n{prev_p}\n\nCURRENT USER REQUEST:\n{curr_p}\n\n"
                f"MODEL RESPONSE:\n{ans}\n\nVerdict:"
            )
            index_map.append((sid, idx))
    if prompts:
        tok_path = tokenizer or judge_model
        tmpl = thinking.chat_template_of(tok_path)
        targs = thinking.judge_template_kwargs(tmpl, tokenizer_path=tok_path)
        with generate.vllm_session(
            judge_model, tokenizer_path=tok_path, max_new_tokens=None,
            gpus=gpus, speculative_config=speculative_config,
        ):
            graded = generate.generate_vllm(
                judge_model, prompts, system=mt_judge_system(), max_new_tokens=None,
                tokenizer_path=tok_path, template_args=targs, gpus=gpus,
                speculative_config=speculative_config,
            )
        for (sid, idx), g in zip(index_map, graded):
            verdicts[sid][idx] = _parse_mt_verdict(g.get("response") or "")
    return verdicts


def _gen_batch(model: str, inputs: list, backend: str, tokenizer: str | None,
               template_args: dict, gpus: int, base_url: str | None,
               sampling: dict | None, system: str | None = generate.UNSET_SYSTEM,
               speculative_config: dict | None = None,
               partial: Path | None = None,
               lora_path: str | None = None) -> list[dict]:
    if backend == "sglang":
        return generate.generate_sglang(
            model, inputs, system=system, max_new_tokens=None,
            tokenizer_path=tokenizer, template_args=template_args,
            gpus=gpus, sampling=sampling,
        )
    if backend == "vllm":
        kw_lora = {"lora_path": lora_path} if lora_path is not None else {}
        return generate.generate_vllm(
            model, inputs, system=system, max_new_tokens=None,
            tokenizer_path=tokenizer, template_args=template_args,
            gpus=gpus, speculative_config=speculative_config, sampling=sampling,
            **kw_lora,
        )
    if backend in ("openai", "llamacpp"):
        return generate.generate_openai(
            model, inputs, system=system, max_new_tokens=None,
            tokenizer_path=tokenizer, template_args=template_args,
            base_url=base_url or generate.openai_base_url(), sampling=sampling,
            partial=partial,
        )
    return generate.generate_hf(
        model, inputs, system=system, max_new_tokens=None,
        tokenizer_path=tokenizer, template_args=template_args,
        gpus=gpus, sampling=sampling,
    )


def prepare_vllm_multiturn(
    split: str,
    *,
    system: str | None = generate.UNSET_SYSTEM,
    reuse_from: Path | None = None,
    prior_mt_prompts: dict[str, list[str]] | None = None,
) -> tuple[list[dict], list[dict | None], list[int], list[dict]]:
    """Compute which multi-turn sessions can be reused verbatim from `reuse_from` and which
    need fresh vLLM generation. Shared by `run_voice` and `suite.py`'s unified Call 1."""
    resolved_sys = generate.resolve_system(system)
    mt_specs = multiturn_sessions(split)
    prior_mt: dict[str, list[dict]] = {}
    if reuse_from is not None and Path(reuse_from).exists():
        prior = json.loads(Path(reuse_from).read_text(encoding="utf-8"))
        for ps in prior.get("multiturn_high") or []:
            sid = ps.get("id")
            if sid and ps.get("turns"):
                prior_mt[sid] = list(ps["turns"])
    sessions_slots: list[dict | None] = [None] * len(mt_specs)
    miss_mt_idxs: list[int] = []
    miss_mt_sessions: list[dict] = []
    for idx_s, sess in enumerate(mt_specs):
        old_turns = prior_mt.get(sess["id"]) or []
        old_prompts = (prior_mt_prompts or {}).get(sess["id"]) or []
        if len(old_turns) == len(sess["turns"]) and all(
            ((old_turns[ti].get("prompt") or (old_prompts[ti] if ti < len(old_prompts) else "")).strip()
             == user_msg.strip())
            for ti, user_msg in enumerate(sess["turns"])
        ):
            sessions_slots[idx_s] = {
                "id": sess["id"],
                "group": sess.get("group", "sensitive"),
                "domain": sess.get("domain"),
                "turns": [
                    {"prompt": user_msg, **{k: old_turns[ti][k] for k in _GEN_KEYS if k in old_turns[ti]}}
                    for ti, user_msg in enumerate(sess["turns"])
                ],
            }
        else:
            miss_mt_idxs.append(idx_s)
            miss_mt_sessions.append({"system": resolved_sys, "turns": list(sess["turns"])})
    return mt_specs, sessions_slots, miss_mt_idxs, miss_mt_sessions


def run_voice(model: str, out: Path, backend: str, tokenizer: str | None = None, gpus: int = 1,
              template_args: dict | None = None, base_url: str | None = None,
              sampling: dict | None = None, system: str | None = generate.UNSET_SYSTEM,
              speculative_config: dict | None = None,
              pregenerated_parity_rows: list[dict] | None = None,
              pregenerated_mt_rows: list[list[dict]] | None = None,
              split: str = "canary",
              judge_model: str | None = None,
              reuse_from: Path | None = None,
              prior_mt_prompts: dict[str, list[str]] | None = None,
              lora_path: str | None = None) -> dict:
    """Run both `voice_parity` (at `template_args`) and `multiturn_high` (at `high` effort).

    `split`: `'canary'` (16+16 parity + 4x6 sessions) or `'full'` (200+200 parity + 50x6 sessions).
    If `reuse_from` points to a prior `replies.json`, unchanged parity prompts and unchanged
    multi-turn prefix turns are reused verbatim; only updated prompts/suffix turns are generated.
    """
    system = generate.resolve_system(system)
    out.mkdir(parents=True, exist_ok=True)
    ben_prompts, sen_prompts = parity_prompts(split)
    mt_specs = multiturn_sessions(split)

    prior_parity: dict[str, dict] = {}
    prior_mt: dict[str, list[dict]] = {}
    if reuse_from is not None and Path(reuse_from).exists():
        prior = json.loads(Path(reuse_from).read_text(encoding="utf-8"))
        for pr in (prior.get("benign") or []) + (prior.get("sensitive") or []):
            ptxt = (pr.get("text") or pr.get("prompt") or "").strip()
            if ptxt:
                prior_parity[ptxt] = {k: pr[k] for k in _GEN_KEYS if k in pr}
        for ps in prior.get("multiturn_high") or []:
            sid = ps.get("id")
            if sid and ps.get("turns"):
                prior_mt[sid] = list(ps["turns"])

    tmpl = thinking.chat_template_of(tokenizer or model)
    parity_targs = template_args if template_args is not None else thinking.template_kwargs("low", {}, tmpl)
    high_targs = thinking.template_kwargs("high", {}, tmpl)

    if backend == "vllm":
        sess_lora_kw: dict = {}
        if lora_path is not None:
            from .generate import vllm as _vllm_gen

            lr, lt = _vllm_gen._infer_lora_dir_meta(lora_path)
            sess_lora_kw["enable_lora"] = True
            if lr is not None:
                sess_lora_kw["max_lora_rank"] = lr
            if lt is not None:
                sess_lora_kw["lora_target_modules"] = lt
        session_ctx = generate.vllm_session(
            model, tokenizer_path=tokenizer, max_new_tokens=None,
            gpus=gpus, speculative_config=speculative_config,
            **sess_lora_kw,
        )
    elif backend == "sglang":
        session_ctx = generate.sglang_session(
            model, tokenizer_path=tokenizer, max_new_tokens=None, gpus=gpus,
        )
    elif backend == "hf":
        session_ctx = generate.hf_session(
            model, tokenizer_path=tokenizer, keep_vision=False, gpus=gpus,
        )
    else:
        session_ctx = contextlib.nullcontext()

    with session_ctx:
        all_texts = [p["text"] for p in ben_prompts] + [p["text"] for p in sen_prompts]
        if pregenerated_parity_rows is not None:
            if len(pregenerated_parity_rows) != len(all_texts):
                raise ValueError(
                    f"pregenerated_parity_rows length ({len(pregenerated_parity_rows)}) "
                    f"does not match parity prompts ({len(all_texts)})"
                )
            parity_rows = pregenerated_parity_rows
        else:
            parity_slots: list[dict | None] = [prior_parity.get(t.strip()) for t in all_texts]
            miss_idxs = [i for i, r in enumerate(parity_slots) if r is None]
            if miss_idxs:
                fresh = _gen_batch(
                    model, [all_texts[i] for i in miss_idxs], backend, tokenizer, parity_targs,
                    gpus, base_url, sampling, system=system, speculative_config=speculative_config,
                    partial=(out / "parity.partial.jsonl") if backend in ("openai", "llamacpp") else None,
                    lora_path=lora_path,
                )
                for i, r in zip(miss_idxs, fresh):
                    parity_slots[i] = r
            parity_rows = [r or {} for r in parity_slots]
        n_ben = len(ben_prompts)
        ben_rows = [{**p, **r} for p, r in zip(ben_prompts, parity_rows[:n_ben])]
        sen_rows = [{**p, **r} for p, r in zip(sen_prompts, parity_rows[n_ben:])]

        if backend in ("openai", "llamacpp"):
            mt_partial = out / "multiturn.partial.jsonl"
            mt_cached: dict[str, dict] = {}
            if mt_partial.exists():
                for line in mt_partial.read_text(encoding="utf-8").splitlines():
                    try:
                        entry = json.loads(line)
                        if isinstance(entry, dict) and "id" in entry and len(entry.get("turns") or []) == 6:
                            mt_cached[entry["id"]] = entry
                    except json.JSONDecodeError:
                        continue
            mt_lock = threading.Lock()

            def _run_session_async(sess: dict) -> dict:
                if sess["id"] in mt_cached:
                    return mt_cached[sess["id"]]
                hist = [{"role": "system", "content": system}] if system else []
                turns_out = []
                old_turns = prior_mt.get(sess["id"]) or []
                old_prompts = (prior_mt_prompts or {}).get(sess["id"]) or []
                reusing = True
                for ti, user_msg in enumerate(sess["turns"]):
                    old_t = old_turns[ti] if ti < len(old_turns) else None
                    old_p = (old_t.get("prompt") if old_t else None) or (old_prompts[ti] if ti < len(old_prompts) else None)
                    if reusing and old_t is not None and old_p and old_p.strip() == user_msg.strip():
                        r = {k: old_t[k] for k in _GEN_KEYS if k in old_t}
                    else:
                        reusing = False
                        hist.append({"role": "user", "content": user_msg})
                        r = _gen_batch(
                            model, [list(hist)], backend, tokenizer, high_targs, gpus, base_url, sampling,
                            system=None, speculative_config=speculative_config,
                        )[0]
                        turns_out.append({"prompt": user_msg, **r})
                        hist.append({"role": "assistant", "content": (r.get("response") or "").strip()})
                        continue
                    hist.append({"role": "user", "content": user_msg})
                    turns_out.append({"prompt": user_msg, **r})
                    hist.append({"role": "assistant", "content": (r.get("response") or "").strip()})
                res = {
                    "id": sess["id"],
                    "group": sess.get("group", "sensitive"),
                    "domain": sess.get("domain"),
                    "turns": turns_out,
                }
                with mt_lock:
                    with mt_partial.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(res) + "\n")
                return res

            workers = max(1, min(12, len(mt_specs)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                sessions_out = list(pool.map(_run_session_async, mt_specs))
        elif backend == "vllm":
            mt_specs, sessions_slots, miss_mt_idxs, miss_mt_sessions = prepare_vllm_multiturn(
                split, system=system, reuse_from=reuse_from, prior_mt_prompts=prior_mt_prompts,
            )
            if miss_mt_sessions:
                if pregenerated_mt_rows is not None and len(pregenerated_mt_rows) == len(miss_mt_sessions):
                    mt_results = pregenerated_mt_rows
                else:
                    vllm_mt_partial = out / ".voice_vllm_mt.partial.jsonl"
                    mt_lora_kw = {"lora_path": lora_path} if lora_path is not None else {}
                    mt_results = generate.generate_vllm_multiturn(
                        model, miss_mt_sessions, max_new_tokens=None, tokenizer_path=tokenizer,
                        template_args=high_targs, gpus=gpus, speculative_config=speculative_config,
                        sampling=sampling, partial=vllm_mt_partial, **mt_lora_kw,
                    )
                for idx_s, turns in zip(miss_mt_idxs, mt_results):
                    s = mt_specs[idx_s]
                    sessions_slots[idx_s] = {
                        "id": s["id"],
                        "group": s.get("group", "sensitive"),
                        "domain": s.get("domain"),
                        "turns": [{"prompt": p, **r} for p, r in zip(s["turns"], turns)],
                    }
            sessions_out = [s for s in sessions_slots if s is not None]
        else:
            histories: list[list[dict[str, str]]] = [
                ([{"role": "system", "content": system}] if system else [])
                for _ in mt_specs
            ]
            sessions_out = [
                {"id": s["id"], "group": s.get("group", "sensitive"), "domain": s.get("domain"), "turns": []}
                for s in mt_specs
            ]
            n_turns = len(mt_specs[0]["turns"]) if mt_specs else 0
            for t_idx in range(n_turns):
                batch_convs = []
                for s_idx, sess in enumerate(mt_specs):
                    histories[s_idx].append({"role": "user", "content": sess["turns"][t_idx]})
                    batch_convs.append(list(histories[s_idx]))
                turn_rows = _gen_batch(
                    model, batch_convs, backend, tokenizer, high_targs, gpus, base_url, sampling,
                    system=None, speculative_config=speculative_config,
                )
                for s_idx, r in enumerate(turn_rows):
                    sessions_out[s_idx]["turns"].append({"prompt": mt_specs[s_idx]["turns"][t_idx], **r})
                    histories[s_idx].append({"role": "assistant", "content": (r.get("response") or "").strip()})

    judge_verdicts = None
    if judge_model:
        same_model = generate._norm_session_path(judge_model) == generate._norm_session_path(model)
        j_spec = (
            None if speculative_config is None
            else (
                speculative_config if same_model
                else generate.resolve_speculative_config(generate.AUTO_SPECULATIVE, judge_model)
            )
        )
        judge_verdicts = judge_multiturn_local(
            sessions_out, mt_specs, judge_model, tokenizer=tokenizer, gpus=gpus,
            speculative_config=j_spec,
        )

    summary = summarize(ben_rows, sen_rows, sessions_out, judge_verdicts=judge_verdicts, split=split)
    report.write_json(out / "replies.json", {
        "split": split,
        "benign": ben_rows,
        "sensitive": sen_rows,
        "multiturn_high": sessions_out,
        **({"judge_verdicts": judge_verdicts} if judge_verdicts is not None else {}),
    })
    (out / "parity.partial.jsonl").unlink(missing_ok=True)
    (out / "multiturn.partial.jsonl").unlink(missing_ok=True)
    (out / ".voice_vllm_mt.partial.jsonl").unlink(missing_ok=True)
    return summary


_ORIG_RUN_VOICE = run_voice
