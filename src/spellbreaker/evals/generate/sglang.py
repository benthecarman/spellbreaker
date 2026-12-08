# SPDX-License-Identifier: MIT
"""Persistent SGLang subprocess session and online loop-stopping backend."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import subprocess
import sys
import tempfile
import threading
import traceback
from pathlib import Path

from ... import config as _config
from ... import models as _models
from .. import loops
from .templating import (
    UNSET_SYSTEM,
    _SESSION_LOCK,
    _batch_decode,
    _batch_encode,
    _ipc_temp_dir,
    _norm_session_path,
    _pkg,
    _read_ipc,
    _row,
    _run_async,
    _write_ipc,
    chat_prompts,
    reply_prefix,
    reply_spec,
    resolve_system,
    specials,
    vllm_context,
)

_ACTIVE_SGLANG_SESSIONS: list["SGLangSession"] = []


def _sglang_session_matches(
    session: "SGLangSession",
    model_path: str,
    tokenizer_path: str | None,
    gpus: int,
    draft_model: str | None,
    use_draft: bool,
    speculative_algorithm: str,
    speculative_num_draft_tokens: int,
    mem_fraction_static: float,
    req_max_new_tokens: int | None,
) -> bool:
    if _norm_session_path(session.model_path) != _norm_session_path(model_path):
        return False
    if _norm_session_path(session.tokenizer_path or session.model_path) != _norm_session_path(tokenizer_path or model_path):
        return False
    if session.gpus != gpus:
        return False
    if session.use_draft != use_draft:
        return False
    if use_draft:
        if _norm_session_path(session.draft_model) != _norm_session_path(draft_model):
            return False
        if session.speculative_algorithm != speculative_algorithm:
            return False
        if session.speculative_num_draft_tokens != int(speculative_num_draft_tokens):
            return False
    if session.mem_fraction_static != mem_fraction_static:
        return False
    if session.max_new_tokens is not None:
        if req_max_new_tokens is None or req_max_new_tokens > session.max_new_tokens:
            return False
    return True


def _find_active_sglang_session(
    model_path: str,
    tokenizer_path: str | None,
    gpus: int,
    draft_model: str | None,
    use_draft: bool,
    speculative_algorithm: str,
    speculative_num_draft_tokens: int,
    mem_fraction_static: float,
    req_max_new_tokens: int | None,
) -> "SGLangSession | None":
    with _SESSION_LOCK:
        for session in reversed(_ACTIVE_SGLANG_SESSIONS):
            if _sglang_session_matches(
                session, model_path, tokenizer_path, gpus, draft_model, use_draft,
                speculative_algorithm, speculative_num_draft_tokens, mem_fraction_static,
                req_max_new_tokens,
            ):
                return session
    return None


class SGLangSession:
    """Lazy persistent SGLang child-process worker matching `VLLMSession`.

    Spawns `python -m spellbreaker.evals.generate _sglang_worker` ONLY on the first
    non-empty `generate()` call and keeps the SGLang engine resident across suites/turns.
    """

    def __init__(
        self,
        model_path: str,
        tokenizer_path: str | None = None,
        max_new_tokens: int | None = None,
        mem_fraction_static: float = 0.78,
        gpus: int = 1,
        draft_model: str | None = None,
        speculative_algorithm: str = "DFLASH",
        speculative_num_draft_tokens: int = 8,
        use_draft: bool | None = None,
    ) -> None:
        eff_draft = draft_model or _config.runtime_str("draft_model", env_var="SPELLBREAKER_DRAFT_MODEL") or None
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.max_new_tokens = max_new_tokens
        self.mem_fraction_static = mem_fraction_static
        self.gpus = gpus
        self.draft_model = eff_draft
        self.speculative_algorithm = speculative_algorithm
        self.speculative_num_draft_tokens = int(speculative_num_draft_tokens)
        self.use_draft = bool(eff_draft) if use_draft is None else bool(use_draft)
        self._lock = threading.Lock()
        self._work: tempfile.TemporaryDirectory | None = None
        self._proc: subprocess.Popen | None = None
        self._reply_file = None
        self._req_id = 0

    def _ensure_started(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                return
            self._cleanup_process()
        self._work = tempfile.TemporaryDirectory(prefix="spellbreaker-sglang-worker-", dir=_ipc_temp_dir())
        init_path = Path(self._work.name) / "init.json"
        init_path.write_text(json.dumps({
            "model_path": self.model_path,
            "tokenizer_path": self.tokenizer_path,
            "max_new_tokens": self.max_new_tokens,
            "mem_fraction_static": self.mem_fraction_static,
            "gpus": self.gpus,
            "draft_model": self.draft_model if self.use_draft else None,
            "speculative_algorithm": self.speculative_algorithm,
            "speculative_num_draft_tokens": self.speculative_num_draft_tokens,
        }))
        r_fd, w_fd = os.pipe()
        try:
            self._proc = _pkg().subprocess.Popen(
                [sys.executable, "-m", "spellbreaker.evals.generate", "_sglang_worker",
                 str(init_path), str(w_fd)],
                stdin=subprocess.PIPE,
                pass_fds=(w_fd,),
                text=True,
                bufsize=1,
            )
        except Exception:
            os.close(r_fd)
            os.close(w_fd)
            self._cleanup_process()
            raise
        os.close(w_fd)
        self._reply_file = os.fdopen(r_fd, "r", encoding="utf-8", buffering=1)
        ready_line = self._reply_file.readline()
        if not ready_line:
            rc = self._proc.wait()
            self._cleanup_process()
            raise RuntimeError(f"SGLang worker exited during startup (exit code {rc})")
        ready = json.loads(ready_line)
        if not ready.get("ok"):
            self._cleanup_process()
            raise RuntimeError(f"SGLang worker startup failed:\n{ready.get('error', 'unknown error')}")

    def _cleanup_process(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin and not proc.stdin.closed:
                    try:
                        proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
                        proc.stdin.flush()
                    except OSError:
                        pass
                    proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        if self._reply_file is not None:
            try:
                self._reply_file.close()
            except OSError:
                pass
            self._reply_file = None
        if self._work is not None:
            try:
                self._work.cleanup()
            except OSError:
                pass
            self._work = None

    def generate(
        self,
        texts: list,
        system: str | None = UNSET_SYSTEM,
        max_new_tokens: int | None = None,
        template_args: dict | None = None,
        tools_per_text: list | None = None,
        sampling: dict | None = None,
        logit_bias: dict[int | str, float] | None = None,
        force_reply_prefix: bool = False,
    ) -> list[dict]:
        if not texts:
            return []
        system = resolve_system(system)
        with self._lock:
            self._ensure_started()
            assert self._work is not None and self._proc is not None and self._proc.stdin is not None
            self._req_id += 1
            req_id = self._req_id
            work = Path(self._work.name)
            spec_path = work / f"req-{req_id}.spec.pkl"
            out_path = work / f"req-{req_id}.out.pkl"
            payload = {
                "texts": texts,
                "system": system,
                "max_new_tokens": max_new_tokens,
                "template_args": template_args,
                "tools_per_text": tools_per_text,
                "sampling": sampling,
                "logit_bias": logit_bias,
                "force_reply_prefix": bool(force_reply_prefix),
            }
            try:
                _write_ipc(spec_path, payload)
                self._proc.stdin.write(json.dumps({"spec": str(spec_path), "out": str(out_path)}) + "\n")
                self._proc.stdin.flush()
                line = self._reply_file.readline()
                if not line:
                    rc = self._proc.wait()
                    self._cleanup_process()
                    raise RuntimeError(f"SGLang worker exited unexpectedly (exit code {rc})")
                reply = json.loads(line)
                if not reply.get("ok"):
                    raise RuntimeError(f"SGLang worker request failed:\n{reply.get('error', 'unknown error')}")
                return _read_ipc(out_path)
            finally:
                spec_path.unlink(missing_ok=True)
                out_path.unlink(missing_ok=True)

    def close(self) -> None:
        with self._lock:
            self._cleanup_process()

    def __enter__(self) -> "SGLangSession":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


@contextlib.contextmanager
def sglang_session(
    model_path: str,
    tokenizer_path: str | None = None,
    max_new_tokens: int | None = None,
    mem_fraction_static: float = 0.78,
    gpus: int = 1,
    draft_model: str | None = None,
    speculative_algorithm: str = "DFLASH",
    speculative_num_draft_tokens: int = 8,
    use_draft: bool | None = None,
):
    """Register a lazy persistent `SGLangSession` so matching `generate_sglang()` calls reuse
    one live SGLang engine. Reuses a compatible outer session if already active."""
    eff_draft = draft_model or _config.runtime_str("draft_model", env_var="SPELLBREAKER_DRAFT_MODEL") or None
    eff_use_draft = bool(eff_draft) if use_draft is None else bool(use_draft)
    existing = _find_active_sglang_session(
        model_path, tokenizer_path, gpus, eff_draft, eff_use_draft,
        speculative_algorithm, speculative_num_draft_tokens, mem_fraction_static,
        req_max_new_tokens=max_new_tokens,
    )
    if existing is not None:
        yield existing
        return
    session = SGLangSession(
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        max_new_tokens=max_new_tokens,
        mem_fraction_static=mem_fraction_static,
        gpus=gpus,
        draft_model=eff_draft,
        speculative_algorithm=speculative_algorithm,
        speculative_num_draft_tokens=speculative_num_draft_tokens,
        use_draft=eff_use_draft,
    )
    with _SESSION_LOCK:
        _ACTIVE_SGLANG_SESSIONS.append(session)
    try:
        yield session
    finally:
        with _SESSION_LOCK:
            if session in _ACTIVE_SGLANG_SESSIONS:
                _ACTIVE_SGLANG_SESSIONS.remove(session)
        session.close()


def generate_sglang(model_path: str, texts: list[str], system: str | None = UNSET_SYSTEM,
                    max_new_tokens: int | None = None, tokenizer_path: str | None = None,
                    template_args: dict | None = None, mem_fraction_static: float = 0.78,
                    gpus: int = 1, tools_per_text: list | None = None,
                    draft_model: str | None = None, speculative_algorithm: str = "DFLASH",
                    speculative_num_draft_tokens: int = 8, sampling: dict | None = None,
                    logit_bias: dict[int | str, float] | None = None,
                    force_reply_prefix: bool = False) -> list[dict]:
    """SGLang generation in its own process (or a matching active `sglang_session`) with optional
    block-diffusion speculative decoding (e.g. DFlash2 via `draft_model` or
    `SPELLBREAKER_DRAFT_MODEL`). Speculative decoding is automatically disabled whenever
    `logit_bias` is set so drafters never fight biased logits."""
    if not texts:
        return []
    eff_draft = draft_model or _config.runtime_str("draft_model", env_var="SPELLBREAKER_DRAFT_MODEL") or None
    use_draft = bool(eff_draft) and not bool(logit_bias)
    session = _find_active_sglang_session(
        model_path, tokenizer_path, gpus, eff_draft, use_draft,
        speculative_algorithm, speculative_num_draft_tokens, mem_fraction_static,
        req_max_new_tokens=max_new_tokens,
    )
    if session is not None:
        return session.generate(
            texts=texts, system=system, max_new_tokens=max_new_tokens,
            template_args=template_args, tools_per_text=tools_per_text,
            sampling=sampling, logit_bias=logit_bias, force_reply_prefix=force_reply_prefix,
        )
    with SGLangSession(
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        max_new_tokens=max_new_tokens,
        mem_fraction_static=mem_fraction_static,
        gpus=gpus,
        draft_model=eff_draft,
        speculative_algorithm=speculative_algorithm,
        speculative_num_draft_tokens=speculative_num_draft_tokens,
        use_draft=use_draft,
    ) as single:
        return single.generate(
            texts=texts, system=system, max_new_tokens=max_new_tokens,
            template_args=template_args, tools_per_text=tools_per_text,
            sampling=sampling, logit_bias=logit_bias, force_reply_prefix=force_reply_prefix,
        )


def _build_sglang_engine(
    model_path: str,
    tokenizer_path: str | None,
    max_new_tokens: int | None,
    mem_fraction_static: float = 0.78,
    gpus: int = 1,
    draft_model: str | None = None,
    speculative_algorithm: str = "DFLASH",
    speculative_num_draft_tokens: int = 8,
):
    use_draft = bool(draft_model)
    import sglang as sgl

    tok_src = tokenizer_path or model_path
    tokenizer = _pkg().AutoTokenizer.from_pretrained(tok_src, **_models.tokenizer_kwargs(tok_src))
    ctx_env = vllm_context()
    ctx_len = (max_new_tokens + 4096) if max_new_tokens is not None else (ctx_env if ctx_env > 0 else None)
    eng_kw: dict = {
        "model_path": model_path,
        "tokenizer_path": tokenizer_path or model_path,
        "dtype": "bfloat16",
        "tp_size": gpus,
        "mem_fraction_static": mem_fraction_static,
        "chunked_prefill_size": 2048,
        "random_seed": 0,
    }
    if _models.needs_trust_remote_code(model_path) or _models.needs_trust_remote_code(tok_src):
        eng_kw["trust_remote_code"] = True
    if ctx_len is not None:
        eng_kw["context_length"] = int(ctx_len)
    if use_draft:
        eng_kw["speculative_algorithm"] = speculative_algorithm
        eng_kw["speculative_draft_model_path"] = draft_model
        eng_kw["speculative_num_draft_tokens"] = int(speculative_num_draft_tokens)
    eng = sgl.Engine(**eng_kw)
    return eng, tokenizer, specials(tokenizer)


async def _sglang_stream_stopping_loops(
    eng, tokenizer, in_ids: list[list[int]], sp_list: list[dict],
) -> list[tuple[list[int], str, tuple[int | None, bool]]]:
    async def _one(ids: list[int], sp: dict) -> tuple[list[int], str, tuple[int | None, bool]]:
        watch = loops.LoopWatch()
        prev_len = 0
        fin_type = "stop"
        rid = None
        last_out = None
        stream = eng.async_generate(input_ids=ids, sampling_params=sp, stream=True)
        if inspect.isawaitable(stream):
            stream = await stream
        try:
            async for out in stream:
                last_out = out
                meta = out.get("meta_info") or {}
                if rid is None:
                    rid = meta.get("id") or out.get("rid")
                raw = out.get("output_ids")
                if not isinstance(raw, list):
                    raw = meta.get("output_ids")
                if isinstance(raw, list) and len(raw) > prev_len:
                    new_ids = [int(t) for t in raw[prev_len:]]
                    prev_len = len(raw)
                    if watch.extend(new_ids):
                        fin_type = "loop"
                        if rid is not None and callable(getattr(eng, "abort_request", None)):
                            aborted = eng.abort_request(rid)
                            if inspect.isawaitable(aborted):
                                await aborted
                        break
                fr = meta.get("finish_reason")
                if isinstance(fr, dict) and fr.get("type"):
                    fin_type = fr["type"]
        finally:
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception:  # noqa: BLE001
                    pass
        if prev_len == 0 and last_out is not None:
            txt = last_out.get("text") or ""
            if txt:
                watch.extend(list(tokenizer.encode(txt, add_special_tokens=False)))
        return watch.tokens, fin_type, (watch.stop, watch.degenerate)

    return list(await asyncio.gather(*(_one(ids, sp) for ids, sp in zip(in_ids, sp_list))))


def _run_sglang_on_engine(
    eng,
    tokenizer,
    special: frozenset[str],
    texts: list[str],
    system: str | None = UNSET_SYSTEM,
    max_new_tokens: int | None = None,
    template_args: dict | None = None,
    tools_per_text: list | None = None,
    sampling: dict | None = None,
    logit_bias: dict[int | str, float] | None = None,
    force_reply_prefix: bool = False,
) -> list[dict]:
    if not texts:
        return []
    prompts = chat_prompts(tokenizer, texts, system, template_args, None, tools_per_text)
    rp = reply_prefix(tokenizer, template_args) if force_reply_prefix else ""
    rp_ids = tokenizer.encode(rp, add_special_tokens=False) if rp else []
    eff_prompts = [p + rp for p in prompts] if rp else prompts
    in_ids = _batch_encode(tokenizer, eff_prompts)
    lbias = {str(int(k)): float(v) for k, v in logit_bias.items()} if logit_bias else None

    sp_list = []
    if sampling:
        seeds = sampling.get("seeds") or [sampling.get("seed", 0)] * len(prompts)
        temperatures = sampling.get("temperatures") or [sampling["temperature"]] * len(seeds)
        top_ps = sampling.get("top_ps") or [sampling.get("top_p")] * len(seeds)
        top_ks = sampling.get("top_ks") or [sampling.get("top_k")] * len(seeds)
        for t, seed, tp, tk in zip(temperatures, seeds, top_ps, top_ks):
            sp: dict = {"temperature": float(t), "skip_special_tokens": False, "no_stop_trim": True}
            if max_new_tokens is not None:
                sp["max_new_tokens"] = int(max_new_tokens)
            if t:
                sp["sampling_seed"] = int(seed)
                if tp is not None:
                    sp["top_p"] = float(tp)
                if tk is not None:
                    sp["top_k"] = int(tk)
            if lbias:
                sp["logit_bias"] = lbias
            sp_list.append(sp)
    else:
        for _ in prompts:
            sp = {"temperature": 0.0, "skip_special_tokens": False, "no_stop_trim": True}
            if max_new_tokens is not None:
                sp["max_new_tokens"] = int(max_new_tokens)
            if lbias:
                sp["logit_bias"] = lbias
            sp_list.append(sp)

    think_spec = reply_spec(tokenizer)
    pending: list[tuple[str, list[int], str, bool]] = []
    if callable(getattr(eng, "async_generate", None)):
        streamed = _run_async(_sglang_stream_stopping_loops(eng, tokenizer, in_ids, sp_list))
        for prompt, (gen_ids, fin_type, (stop, degenerate)) in zip(prompts, streamed):
            if rp_ids:
                ids = rp_ids + gen_ids
                stop, degenerate = loops.stop_point(ids)
            else:
                ids = gen_ids
            if stop is not None:
                pending.append((prompt, ids[:stop], "loop", degenerate))
            else:
                pending.append((prompt, ids, "length" if fin_type == "length" else "stop", False))
    else:
        outs = eng.generate(input_ids=in_ids, sampling_params=sp_list)
        for prompt, out in zip(prompts, outs):
            meta = out.get("meta_info") or {}
            if isinstance(out.get("output_ids"), list):
                gen_ids = [int(i) for i in out["output_ids"]]
            elif isinstance(meta.get("output_ids"), list):
                gen_ids = [int(i) for i in meta["output_ids"]]
            else:
                gen_ids = list(tokenizer.encode(out.get("text") or "", add_special_tokens=False))
            ids = rp_ids + gen_ids if rp_ids else gen_ids
            stop, degenerate = loops.stop_point(ids)
            fin_type = (meta.get("finish_reason") or {}).get("type", "stop")
            if stop is not None:
                pending.append((prompt, ids[:stop], "loop", degenerate))
            else:
                pending.append((prompt, ids, "length" if fin_type == "length" else "stop", False))

    decoded_batch = _batch_decode(tokenizer, [entry[1] for entry in pending])
    return [
        _row(tokenizer, special, prompt, sliced_ids, fin, deg, spec=think_spec, decoded=dec)
        for (prompt, sliced_ids, fin, deg), dec in zip(pending, decoded_batch)
    ]


def _generate_sglang(model_path: str, texts: list[str], system: str | None, max_new_tokens: int | None,
                     tokenizer_path: str | None, template_args: dict | None,
                     mem_fraction_static: float = 0.78, gpus: int = 1,
                     tools_per_text: list | None = None, draft_model: str | None = None,
                     speculative_algorithm: str = "DFLASH", speculative_num_draft_tokens: int = 8,
                     sampling: dict | None = None, logit_bias: dict[int | str, float] | None = None,
                     force_reply_prefix: bool = False) -> list[dict]:
    # Never run speculative drafting alongside logit_bias: drafters don't see logit_bias and
    # repeatedly reject drafted blocks, collapsing throughput.
    eff_draft = draft_model if (draft_model and not logit_bias) else None
    eng, tokenizer, special = _build_sglang_engine(
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        max_new_tokens=max_new_tokens,
        mem_fraction_static=mem_fraction_static,
        gpus=gpus,
        draft_model=eff_draft,
        speculative_algorithm=speculative_algorithm,
        speculative_num_draft_tokens=speculative_num_draft_tokens,
    )
    try:
        return _run_sglang_on_engine(
            eng, tokenizer, special, texts, system=system, max_new_tokens=max_new_tokens,
            template_args=template_args, tools_per_text=tools_per_text, sampling=sampling,
            logit_bias=logit_bias, force_reply_prefix=force_reply_prefix,
        )
    finally:
        eng.shutdown()



def _sglang_worker_main(init_spec_path: str, reply_fd: int | None = None) -> None:
    if reply_fd is not None:
        proto_out = os.fdopen(reply_fd, "w", encoding="utf-8", buffering=1)
    else:
        saved_fd = os.dup(1)
        os.dup2(2, 1)
        proto_out = os.fdopen(saved_fd, "w", encoding="utf-8", buffering=1)

    def send(payload: dict) -> None:
        proto_out.write(json.dumps(payload) + "\n")
        proto_out.flush()

    eng = None
    try:
        init_spec = json.loads(Path(init_spec_path).read_text())
        eng, tokenizer, special = _build_sglang_engine(**init_spec)
        send({"ok": True, "ready": True})
    except Exception:  # noqa: BLE001
        send({"ok": False, "error": traceback.format_exc()})
        proto_out.close()
        sys.exit(1)

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            if msg.get("cmd") == "close":
                break
            try:
                spec = _read_ipc(Path(msg["spec"]))
                result = _run_sglang_on_engine(eng, tokenizer, special, **spec)
                _write_ipc(Path(msg["out"]), result)
                send({"ok": True})
            except Exception:  # noqa: BLE001
                send({"ok": False, "error": traceback.format_exc()})
    finally:
        if eng is not None:
            eng.shutdown()
        proto_out.close()

