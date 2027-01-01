# SPDX-License-Identifier: MIT
"""Persistent vLLM subprocess session, batched job runner, and online loop-stopping."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import itertools
import json
import os
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import deque
from pathlib import Path

from ... import timing as _timing
from .. import loops
from .templating import (
    AUTO_SPECULATIVE,
    UNSET_SYSTEM,
    _SESSION_LOCK,
    _batch_decode,
    _ipc_temp_dir,
    _norm_session_path,
    _pkg,
    _read_ipc,
    _row,
    _write_ipc,
    chat_prompts,
    context_length,
    reply_prefix,
    reply_spec,
    resolve_speculative_config,
    resolve_system,
    resolve_vllm_gpu_memory_utilization,
    specials,
    vllm_context,
)

_ACTIVE_VLLM_SESSIONS: list["VLLMSession"] = []
_LORA_ID_COUNTER = itertools.count(1)
_LORA_REQUEST_REGISTRY: dict[tuple[str, tuple[tuple[str, int, int], ...]], object] = {}
_LORA_CONTENT_HASH_CACHE: dict[tuple[str, tuple[tuple[str, int, int], ...]], str] = {}
_VERIFIED_LORA_IDS_BY_ENGINE: dict[int, set[int]] = {}
_BASE_PROBE_LOGPROBS_BY_ENGINE: dict[int, dict[int, float]] = {}
_VLLM_VALID_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)


def _infer_lora_dir_meta(lora_path: str | None) -> tuple[int | None, list[str] | None]:
    """Read `(rank, target_modules)` from a PEFT `adapter_config.json` when available."""
    if not lora_path:
        return None, None
    cfg_f = Path(lora_path) / "adapter_config.json"
    if not cfg_f.is_file():
        return None, None
    try:
        cfg = json.loads(cfg_f.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None, None
    if not isinstance(cfg, dict):
        return None, None
    r_val = cfg.get("r")
    t_val = cfg.get("target_modules")
    rank = int(r_val) if isinstance(r_val, int) and r_val > 0 else None
    targets = list(t_val) if isinstance(t_val, list) and all(isinstance(x, str) for x in t_val) else None
    return rank, targets


def _round_vllm_lora_rank(rank: int) -> int:
    """Round `rank` up to vLLM's supported `max_lora_rank` bucket."""
    r = max(1, int(rank))
    for bucket in _VLLM_VALID_LORA_RANKS:
        if r <= bucket:
            return bucket
    raise ValueError(f"vLLM LoRA rank {rank} exceeds maximum supported rank {_VLLM_VALID_LORA_RANKS[-1]}")


def _lora_dir_fingerprint(norm_lp: str) -> tuple[tuple[str, int, int], ...]:
    """Fingerprint key adapter files (including sharded PEFT adapters) so overwriting a LoRA
    path allocates a fresh monotonic LoRA ID."""
    p = Path(norm_lp)
    entries: list[tuple[str, int, int]] = []
    if p.is_dir():
        candidates: list[Path] = [
            p / "adapter_config.json",
            p / "adapter_model.safetensors.index.json",
            p / "adapter_model.bin",
            *sorted(p.glob("adapter_model*.safetensors")),
        ]
        seen_names: set[str] = set()
        for fp in candidates:
            if fp.name in seen_names:
                continue
            seen_names.add(fp.name)
            try:
                st = fp.stat()
                entries.append((fp.name, st.st_size, st.st_mtime_ns))
            except OSError:
                pass
    elif p.is_file():
        try:
            st = p.stat()
            entries.append((p.name, st.st_size, st.st_mtime_ns))
        except OSError:
            pass
    return tuple(entries)


def _lora_content_hash(lora_path: str | None) -> str | None:
    """Content SHA-256 prefix for `lora_path` (cached by path + stat fingerprint) so partial
    caches and multi-turn session keys follow adapter weights rather than temp directory names."""
    if not lora_path:
        return None
    norm_lp = str(Path(lora_path).resolve())
    fp = _lora_dir_fingerprint(norm_lp)
    cache_key = (norm_lp, fp)
    cached = _LORA_CONTENT_HASH_CACHE.get(cache_key)
    if cached is not None:
        return cached
    p = Path(norm_lp)
    h = hashlib.sha256()
    if p.is_dir():
        files = [
            p / "adapter_config.json",
            p / "adapter_model.safetensors.index.json",
            p / "adapter_model.bin",
            *sorted(p.glob("adapter_model*.safetensors")),
        ]
        seen: set[str] = set()
        for f in files:
            if f.name in seen or not f.is_file():
                continue
            seen.add(f.name)
            h.update(f.name.encode("utf-8"))
            with f.open("rb") as fh:
                while chunk := fh.read(4 << 20):
                    h.update(chunk)
    elif p.is_file():
        with p.open("rb") as fh:
            while chunk := fh.read(4 << 20):
                h.update(chunk)
    else:
        h.update(norm_lp.encode("utf-8"))
    digest = h.hexdigest()[:20]
    _LORA_CONTENT_HASH_CACHE[cache_key] = digest
    return digest


def _adapter_has_nonzero_b(norm_lp: str) -> bool:
    """Return True if any `lora_B` tensor in `norm_lp` is non-zero (avoids false alarms on mult=0)."""
    p = Path(norm_lp)
    st_files = sorted(p.glob("adapter_model*.safetensors")) if p.is_dir() else []
    if st_files:
        from safetensors import safe_open

        for sf in st_files:
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if "lora_B" in k:
                        t = f.get_tensor(k)
                        if bool((t != 0).any()):
                            return True
        return False
    bin_f = p / "adapter_model.bin"
    if bin_f.is_file():
        import torch

        sd = torch.load(bin_f, map_location="cpu", weights_only=True)
        if isinstance(sd, dict):
            return any(bool((v != 0).any()) for k, v in sd.items() if "lora_B" in str(k) and hasattr(v, "any"))
    return True


def _probe_next_token_logprobs(llm, tokenizer, lora_request=None) -> dict[int, float]:
    """Run a 1-token greedy probe returning `{token_id: logprob}` for top-5 next tokens."""
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    engine = llm.llm_engine
    assert not engine.has_unfinished_requests(), "LoRA activation probe requires an idle vLLM engine"
    prompt = _vllm_prompt_request(tokenizer, "The quick brown fox jumps over the lazy")
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        logprobs=5,
        skip_special_tokens=False,
        detokenize=False,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    req_id = f"sb_lora_probe_{next(_VLLM_REQ_COUNTER)}"
    if lora_request is not None:
        engine.add_request(req_id, prompt, sp, lora_request=lora_request)
    else:
        engine.add_request(req_id, prompt, sp)
    out_lps: dict[int, float] = {}
    while engine.has_unfinished_requests():
        for out in engine.step():
            if out.request_id == req_id and out.finished:
                if out.outputs and out.outputs[0].logprobs:
                    step_lp = out.outputs[0].logprobs[0] or {}
                    for tid, lp_obj in step_lp.items():
                        val = getattr(lp_obj, "logprob", lp_obj)
                        out_lps[int(tid)] = float(val)
                return out_lps
    return out_lps


def _verify_lora_requests_active(llm, tokenizer, lora_requests: list | None) -> None:
    """Guard against vLLM silent-noop LoRA loading (`activate_adapter` logs debug_once on
    prefix mismatch instead of raising). Verifies once per `(engine, adapter)` that a non-zero
    LoRA measurably perturbs next-token logprobs vs base."""
    if not lora_requests or os.environ.get("SPELLBREAKER_SKIP_LORA_PROBE", "").strip().lower() in ("1", "true", "yes"):
        return
    engine = getattr(llm, "llm_engine", None)
    if getattr(getattr(engine, "vllm_config", None), "lora_config", None) is None:
        return
    eng_key = id(llm)
    verified_ids = _VERIFIED_LORA_IDS_BY_ENGINE.setdefault(eng_key, set())
    unverified = []
    seen_ids: set[int] = set()
    for lr in lora_requests:
        if lr is None:
            continue
        lid = int(getattr(lr, "lora_int_id", 0))
        if lid in verified_ids or lid in seen_ids:
            continue
        seen_ids.add(lid)
        unverified.append(lr)
    if not unverified:
        return
    for lr in unverified:
        lid = int(getattr(lr, "lora_int_id", 0))
        lp_path = str(getattr(lr, "lora_path", "") or getattr(lr, "lora_local_path", "") or "")
        if lp_path and not _adapter_has_nonzero_b(lp_path):
            verified_ids.add(lid)
            continue
        base_lps = _BASE_PROBE_LOGPROBS_BY_ENGINE.get(eng_key)
        if base_lps is None:
            base_lps = _probe_next_token_logprobs(llm, tokenizer, lora_request=None)
            _BASE_PROBE_LOGPROBS_BY_ENGINE[eng_key] = base_lps
        lora_lps = _probe_next_token_logprobs(llm, tokenizer, lora_request=lr)
        if not base_lps or not lora_lps:
            raise RuntimeError(
                f"vLLM LoRA activation probe returned empty logprobs for {lp_path}; "
                f"rerun with --no-vllm-lora"
            )
        shared = set(base_lps) & set(lora_lps)
        top_diff_ids = set(base_lps) != set(lora_lps)
        max_diff = max((abs(base_lps[t] - lora_lps[t]) for t in shared), default=0.0)
        if not top_diff_ids and max_diff == 0.0:
            raise RuntimeError(
                f"vLLM LoRA silent-noop detected for {lp_path}: adapter has non-zero lora_B weights "
                f"but produced bit-identical top-5 logprobs to base model. Check PEFT key prefix "
                f"mapping or rerun with --no-vllm-lora."
            )
        verified_ids.add(lid)
        print(
            f"[vllm] verified LoRA {Path(lp_path).name or lr.lora_name} active "
            f"(top-5 logprob Δ={max_diff:.4f}, top5_set_changed={top_diff_ids})",
            flush=True,
        )


def _resolve_lora_requests(all_lora_paths: list[str | None]) -> list | None:
    """Allocate worker-unique monotonic `LoRARequest` IDs across calls in a warm session."""
    if not any(all_lora_paths):
        return None
    from vllm.lora.request import LoRARequest

    lora_requests = []
    for lp in all_lora_paths:
        if not lp:
            lora_requests.append(None)
            continue
        norm_lp = str(Path(lp).resolve())
        key = (norm_lp, _lora_dir_fingerprint(norm_lp))
        req = _LORA_REQUEST_REGISTRY.get(key)
        if req is None:
            lid = next(_LORA_ID_COUNTER)
            req = LoRARequest(f"sb_lora_{lid}", lid, norm_lp)
            _LORA_REQUEST_REGISTRY[key] = req
        lora_requests.append(req)
    return lora_requests
_WORKER_HEARTBEAT_PATH: Path | None = None
_LAST_HEARTBEAT_WRITE: float = 0.0


class _VLLMWorkerStallError(RuntimeError):
    """Raised when `VLLM::EngineCore` stops returning from `engine.step()` past the stall timeout."""


def _touch_worker_heartbeat(*, force: bool = False) -> None:
    """Update the worker heartbeat file (throttled to <= once per 5s) so the parent watchdog
    knows `engine.step()` is actively advancing."""
    global _LAST_HEARTBEAT_WRITE
    hb = _WORKER_HEARTBEAT_PATH
    if hb is None:
        return
    now = time.monotonic()
    if not force and (now - _LAST_HEARTBEAT_WRITE) < 5.0:
        return
    _LAST_HEARTBEAT_WRITE = now
    try:
        hb.touch()
    except OSError:
        pass


def _vllm_stall_timeout_s() -> float:
    raw = os.environ.get("SPELLBREAKER_VLLM_STALL_TIMEOUT_S", "240").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 240.0


def _session_matches(
    session: "VLLMSession",
    model_path: str,
    tokenizer_path: str | None,
    gpus: int,
    speculative_config: dict | None,
    has_images: bool,
    req_max_new_tokens: int | None,
    req_max_model_len: int | None = None,
    enable_lora: bool = False,
    any_speculative: bool = False,
    max_lora_rank: int | None = None,
    lora_target_modules: list[str] | tuple[str, ...] | None = None,
) -> bool:
    """Whether `session` can serve this request. `any_speculative` is set for an
    `AUTO_SPECULATIVE` caller, which reuses any warm session for the checkpoint
    (speculative decoding is distribution-preserving; seeded outputs can differ at
    near-ties; an explicit dict or None still exact-matches)."""
    if _norm_session_path(session.model_path) != _norm_session_path(model_path):
        return False
    if _norm_session_path(session.tokenizer_path or session.model_path) != _norm_session_path(tokenizer_path or model_path):
        return False
    if session.gpus != gpus:
        return False
    if not any_speculative and session.speculative_config != speculative_config:
        return False
    if has_images and session.images <= 0:
        return False
    if enable_lora:
        if not session.enable_lora:
            return False
        if max_lora_rank is not None and session.max_lora_rank < _round_vllm_lora_rank(max_lora_rank):
            return False
        if lora_target_modules is not None and session.lora_target_modules is not None:
            if not set(lora_target_modules).issubset(set(session.lora_target_modules)):
                return False
    if req_max_model_len is not None and session.max_model_len is not None:
        if req_max_model_len > session.max_model_len:
            return False
    if session.max_new_tokens is not None:
        if req_max_new_tokens is None or req_max_new_tokens > session.max_new_tokens:
            return False
    return True


def _find_active_session(
    model_path: str,
    tokenizer_path: str | None,
    gpus: int,
    speculative_config: dict | None,
    has_images: bool,
    req_max_new_tokens: int | None,
    req_max_model_len: int | None = None,
    enable_lora: bool = False,
    any_speculative: bool = False,
    max_lora_rank: int | None = None,
    lora_target_modules: list[str] | tuple[str, ...] | None = None,
) -> "VLLMSession | None":
    with _SESSION_LOCK:
        for session in reversed(_ACTIVE_VLLM_SESSIONS):
            if _session_matches(
                session, model_path, tokenizer_path, gpus, speculative_config,
                has_images, req_max_new_tokens, req_max_model_len,
                enable_lora=enable_lora, any_speculative=any_speculative,
                max_lora_rank=max_lora_rank, lora_target_modules=lora_target_modules,
            ):
                return session
    return None


def judge_spec_kwarg(speculative_config: dict | None, backend: str) -> dict:
    """`{"speculative_config": ...}` for a local vLLM judge call.

    On vLLM an explicit `None` (disabled) or any dict is forwarded so the judge matches
    the open session; on other backends an unresolved `None` is omitted so the judge's
    `AUTO_SPECULATIVE` default resolves its own model-card config."""
    if speculative_config is not None or backend == "vllm":
        return {"speculative_config": speculative_config}
    return {}


def _try_native_context_length(model_path: str) -> int | None:
    """Return the model's native context length from its config, or None if unavailable."""
    try:
        cfg = _pkg().model_config(model_path)
    except Exception:
        return None
    try:
        ctx = context_length(cfg)
    except (SystemExit, Exception):
        return None
    return int(ctx) if isinstance(ctx, int) and ctx > 0 else None


def _enforce_max_context_guard(
    model_path: str,
    *,
    max_model_len: int | None,
    max_new_tokens: int | None,
    allow_short_context: bool = False,
) -> None:
    """Refuse artificially short `max_model_len` overrides on uncapped vLLM sessions.

    Uncapped runs (`max_new_tokens is None`) must always run at the maximum context
    length that fits on the GPU (`max_model_len=None` -> `vllm_context()`, which
    defaults to `-1` auto-fit or `SPELLBREAKER_VLLM_CONTEXT` from `probe-context`).
    Explicitly passing a smaller positive `max_model_len` silently turns long
    reasoning into reply caps and hurts concurrency, so block it unless the caller
    opts in via `allow_short_context=True` or `SPELLBREAKER_ALLOW_SHORT_CONTEXT=1`.
    """
    if max_model_len is None or int(max_model_len) <= 0:
        return
    if max_new_tokens is not None or allow_short_context:
        return
    if os.environ.get("SPELLBREAKER_ALLOW_SHORT_CONTEXT", "").strip().lower() in ("1", "true", "yes"):
        return
    req = int(max_model_len)
    verified = vllm_context()
    if verified > 0:
        if req < verified:
            raise ValueError(
                f"vLLM max_model_len={req:,} is below verified SPELLBREAKER_VLLM_CONTEXT={verified:,}. "
                "Omit max_model_len (or pass -1) to always use the max context that fits on the GPU; "
                "set allow_short_context=True or SPELLBREAKER_ALLOW_SHORT_CONTEXT=1 only if intentionally capping."
            )
        return
    native = _try_native_context_length(model_path)
    if native is not None and req < native:
        raise ValueError(
            f"vLLM max_model_len={req:,} is below {Path(model_path).name}'s native context ({native:,}). "
            "Omit max_model_len (defaults to -1 auto-fit max) or set SPELLBREAKER_VLLM_CONTEXT via "
            "`spellbreaker probe-context`; set allow_short_context=True or "
            "SPELLBREAKER_ALLOW_SHORT_CONTEXT=1 only if intentionally capping."
        )


class VLLMSession:
    """Lazy persistent vLLM child-process worker.

    Spawns `python -m spellbreaker.evals.generate _vllm_worker` ONLY on the first
    non-empty `generate()` / `generate_jobs()` call. Requests and responses travel as
    newline-delimited JSON referencing temp spec/output files so large payloads and
    image bytes never bloat pipes. Closing the session terminates the child process so
    GPU VRAM and vLLM's Transformers patches never leak into the parent.
    """

    def __init__(
        self,
        model_path: str,
        tokenizer_path: str | None = None,
        max_new_tokens: int | None = None,
        gpu_memory_utilization: float = 0.92,
        images: int = 0,
        gpus: int = 1,
        speculative_config: dict | None = None,
        max_model_len: int | None = None,
        max_num_seqs: int | None = None,
        enable_lora: bool = False,
        max_lora_rank: int = 64,
        max_loras: int = 2,
        max_cpu_loras: int | None = None,
        lora_target_modules: list[str] | tuple[str, ...] | None = None,
        allow_short_context: bool = False,
    ) -> None:
        _enforce_max_context_guard(
            model_path,
            max_model_len=max_model_len,
            max_new_tokens=max_new_tokens,
            allow_short_context=allow_short_context,
        )
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.max_new_tokens = max_new_tokens
        self.gpu_memory_utilization = gpu_memory_utilization
        self.images = images
        self.gpus = gpus
        self.speculative_config = speculative_config
        self.max_model_len = max_model_len
        self.max_num_seqs = max_num_seqs
        self.enable_lora = bool(enable_lora)
        self.max_lora_rank = _round_vllm_lora_rank(max_lora_rank) if self.enable_lora else int(max_lora_rank)
        self.max_loras = max(1, int(max_loras))
        self.max_cpu_loras = max(self.max_loras, int(max_cpu_loras or self.max_loras))
        self.lora_target_modules = sorted(set(lora_target_modules)) if lora_target_modules else None
        self.allow_short_context = bool(allow_short_context)
        self._lock = threading.Lock()
        self._work: tempfile.TemporaryDirectory | None = None
        self._proc: subprocess.Popen | None = None
        self._reply_file = None
        self._req_id = 0
        self._started_at: float | None = None

    def _ensure_started(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                return
            self._cleanup_process()
        t_load0 = time.monotonic()
        self._work = tempfile.TemporaryDirectory(prefix="spellbreaker-vllm-worker-", dir=_ipc_temp_dir())
        heartbeat_path = Path(self._work.name) / "heartbeat"
        heartbeat_path.touch()
        self._heartbeat_path: Path | None = heartbeat_path
        init_path = Path(self._work.name) / "init.json"
        init_path.write_text(json.dumps({
            "model_path": self.model_path,
            "tokenizer_path": self.tokenizer_path,
            "max_new_tokens": self.max_new_tokens,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "images": self.images,
            "gpus": self.gpus,
            "speculative_config": self.speculative_config,
            "max_model_len": self.max_model_len,
            "max_num_seqs": self.max_num_seqs,
            "enable_lora": self.enable_lora,
            "max_lora_rank": self.max_lora_rank,
            "max_loras": self.max_loras,
            "max_cpu_loras": self.max_cpu_loras,
            "lora_target_modules": self.lora_target_modules,
            "allow_short_context": self.allow_short_context,
            "heartbeat_path": str(heartbeat_path),
        }))
        r_fd, w_fd = os.pipe()
        try:
            self._proc = _pkg().subprocess.Popen(
                [sys.executable, "-m", "spellbreaker.evals.generate", "_vllm_worker",
                 str(init_path), str(w_fd)],
                stdin=subprocess.PIPE,
                pass_fds=(w_fd,),
                text=True,
                bufsize=1,
                start_new_session=True,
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
            raise RuntimeError(f"vLLM worker exited during startup (exit code {rc})")
        ready = json.loads(ready_line)
        if not ready.get("ok"):
            self._cleanup_process()
            raise RuntimeError(f"vLLM worker startup failed:\n{ready.get('error', 'unknown error')}")
        load_s = time.monotonic() - t_load0
        self._started_at = time.monotonic()
        model_name = Path(self.model_path).name or self.model_path
        spec_tag = (
            str(self.speculative_config.get("method") or "on")
            if isinstance(self.speculative_config, dict)
            else "off"
        )
        ctx_tag = str(self.max_model_len) if self.max_model_len else (os.environ.get("SPELLBREAKER_VLLM_CONTEXT") or "auto")
        cold_tag = " [cold_autotune]" if load_s >= 300.0 else ""
        print(
            f"[vllm] loaded {model_name} (gpus={self.gpus}, spec={spec_tag}, ctx={ctx_tag}) "
            f"in {load_s:.1f}s{cold_tag}",
            flush=True,
        )
        _eff_ctx = int(self.max_model_len) if self.max_model_len else (int(ctx_tag) if ctx_tag.isdigit() else None)
        _timing.record_vllm_load(
            self.model_path,
            load_s,
            gpus=self.gpus,
            ctx=_eff_ctx,
            spec_enabled=isinstance(self.speculative_config, dict),
            enable_lora=self.enable_lora,
            max_lora_rank=self.max_lora_rank if self.enable_lora else None,
        )

    def _cleanup_process(self, *, force_kill_group: bool = False) -> None:
        proc = self._proc
        self._proc = None
        started_at = self._started_at
        self._started_at = None
        self._heartbeat_path = None
        if proc is not None:
            if force_kill_group:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    pass
            else:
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
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except OSError:
                        proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except OSError:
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
        if started_at is not None:
            active_s = time.monotonic() - started_at
            model_name = Path(self.model_path).name or self.model_path
            print(f"[vllm] closed {model_name} (active {active_s / 60.0:.1f}m)", flush=True)
            _timing.record_vllm_session_close(
                self.model_path, active_s, enable_lora=self.enable_lora,
            )

    def generate(
        self,
        texts: list,
        system: str | None = UNSET_SYSTEM,
        max_new_tokens: int | None = None,
        template_args: dict | None = None,
        images: list[bytes] | None = None,
        tools_per_text: list | None = None,
        sampling: dict | None = None,
        logit_bias: dict[int | str, float] | None = None,
        force_reply_prefix: bool = False,
        partial: os.PathLike | str | None = None,
        partial_tag: str | None = None,
        lora_path: str | None = None,
    ) -> list[dict]:
        if not texts:
            return []
        return self.generate_jobs([{
            "texts": texts,
            "system": system,
            "max_new_tokens": max_new_tokens,
            "template_args": template_args,
            "images": images,
            "tools_per_text": tools_per_text,
            "sampling": sampling,
            "logit_bias": logit_bias,
            "force_reply_prefix": force_reply_prefix,
            **({"lora_path": str(lora_path)} if lora_path is not None else {}),
            **({"partial": str(partial)} if partial is not None else {}),
            **({"partial_tag": partial_tag} if partial_tag is not None else {}),
        }])[0]

    def _read_reply_line(self) -> str:
        """Read one JSON reply line from `_reply_file`, aborting and raising
        `_VLLMWorkerStallError` if `engine.step()` stops updating the heartbeat file past
        `SPELLBREAKER_VLLM_STALL_TIMEOUT_S` (default 240s)."""
        timeout_s = _vllm_stall_timeout_s()
        hb = getattr(self, "_heartbeat_path", None)
        if timeout_s <= 0 or hb is None or self._reply_file is None:
            return self._reply_file.readline()
        try:
            fd = self._reply_file.fileno()
        except Exception:
            return self._reply_file.readline()
        sent_at = time.time()
        try:
            hb.touch()
        except OSError:
            pass
        while True:
            ready, _, _ = select.select([fd], [], [], min(10.0, timeout_s))
            if ready:
                return self._reply_file.readline()
            if self._proc is not None and self._proc.poll() is not None:
                return self._reply_file.readline()
            try:
                last_beat = max(sent_at, hb.stat().st_mtime)
            except OSError:
                last_beat = sent_at
            idle_s = time.time() - last_beat
            if idle_s >= timeout_s:
                print(
                    f"[vllm] WARNING: EngineCore stalled for {idle_s:.0f}s with no engine.step() progress "
                    f"— force-killing worker process group & restarting",
                    flush=True,
                )
                self._cleanup_process(force_kill_group=True)
                time.sleep(5.0)
                raise _VLLMWorkerStallError(f"vLLM EngineCore stalled for {idle_s:.0f}s")

    def generate_jobs(self, jobs: list[dict]) -> list[list[dict]]:
        if not jobs:
            return []
        if all(not job.get("texts") for job in jobs):
            return [[] for _ in jobs]
        with self._lock:
            max_attempts = 3
            for attempt in range(max_attempts):
                self._ensure_started()
                assert self._work is not None and self._proc is not None and self._proc.stdin is not None
                self._req_id += 1
                req_id = self._req_id
                work = Path(self._work.name)
                spec_path = work / f"req-{req_id}.spec.pkl"
                out_path = work / f"req-{req_id}.out.pkl"
                temp_files: list[Path] = [spec_path, out_path]
                wire_jobs = []
                for j_idx, job in enumerate(jobs):
                    image_files = None
                    job_images = job.get("images")
                    if job_images is not None:
                        image_files = []
                        for k, data in enumerate(job_images):
                            img_path = work / f"req-{req_id}-img-{j_idx}-{k}"
                            img_path.write_bytes(data)
                            image_files.append(str(img_path))
                            temp_files.append(img_path)
                    wire_jobs.append({
                        "texts": job["texts"],
                        "system": resolve_system(job.get("system", UNSET_SYSTEM)),
                        "max_new_tokens": job.get("max_new_tokens"),
                        "template_args": job.get("template_args"),
                        "image_files": image_files,
                        "tools_per_text": job.get("tools_per_text"),
                        "sampling": job.get("sampling"),
                        "logit_bias": job.get("logit_bias"),
                        "force_reply_prefix": bool(job.get("force_reply_prefix", False)),
                        "lora_path": job.get("lora_path"),
                        "partial": str(job["partial"]) if job.get("partial") is not None else None,
                        "partial_tag": job.get("partial_tag"),
                        "lpt_priority": int(job.get("lpt_priority", 1)),
                    })
                try:
                    _write_ipc(spec_path, {"jobs": wire_jobs})
                    self._proc.stdin.write(json.dumps({
                        "spec": str(spec_path),
                        "out": str(out_path),
                        "progress_ctx": _timing.capture_progress_context(),
                    }) + "\n")
                    self._proc.stdin.flush()
                    line = self._read_reply_line()
                    if not line:
                        rc = self._proc.wait()
                        self._cleanup_process()
                        raise RuntimeError(f"vLLM worker exited unexpectedly (exit code {rc})")
                    reply = json.loads(line)
                    if not reply.get("ok"):
                        raise RuntimeError(f"vLLM worker request failed:\n{reply.get('error', 'unknown error')}")
                    _timing.sync_progress_hwm(reply.get("progress_hwm"))
                    return _read_ipc(out_path)
                except _VLLMWorkerStallError:
                    if attempt == max_attempts - 1:
                        raise
                    print(
                        f"[vllm] retrying stalled batch on fresh worker (attempt {attempt + 2}/{max_attempts})",
                        flush=True,
                    )
                finally:
                    for path in temp_files:
                        path.unlink(missing_ok=True)
            raise AssertionError("unreachable")

    def generate_multiturn(
        self,
        sessions: list[dict],
        *,
        max_new_tokens: int | None = None,
        template_args: dict | None = None,
        sampling: dict | None = None,
        logit_bias: dict[int | str, float] | None = None,
        force_reply_prefix: bool = False,
        empty_assistant_fallback: str = "",
        partial: os.PathLike | str | None = None,
        partial_tag: str | None = None,
        lora_path: str | None = None,
    ) -> list[list[dict]]:
        """Run independent multi-turn conversations in continuous batching mode so each
        session advances to turn `t+1` immediately when turn `t` finishes."""
        if not sessions:
            return []
        if all(not s.get("turns") for s in sessions):
            return [[] for _ in sessions]
        with self._lock:
            max_attempts = 3
            for attempt in range(max_attempts):
                self._ensure_started()
                assert self._work is not None and self._proc is not None and self._proc.stdin is not None
                self._req_id += 1
                req_id = self._req_id
                work = Path(self._work.name)
                spec_path = work / f"mt-{req_id}.spec.pkl"
                out_path = work / f"mt-{req_id}.out.pkl"
                spec = {
                    "sessions": sessions,
                    "max_new_tokens": max_new_tokens,
                    "template_args": template_args,
                    "sampling": sampling,
                    "logit_bias": logit_bias,
                    "force_reply_prefix": bool(force_reply_prefix),
                    "empty_assistant_fallback": str(empty_assistant_fallback),
                    "partial": str(partial) if partial is not None else None,
                    "partial_tag": partial_tag,
                    "lora_path": str(lora_path) if lora_path is not None else None,
                }
                try:
                    _write_ipc(spec_path, spec)
                    self._proc.stdin.write(json.dumps({
                        "cmd": "multiturn",
                        "spec": str(spec_path),
                        "out": str(out_path),
                        "progress_ctx": _timing.capture_progress_context(),
                    }) + "\n")
                    self._proc.stdin.flush()
                    line = self._read_reply_line()
                    if not line:
                        rc = self._proc.wait()
                        self._cleanup_process()
                        raise RuntimeError(f"vLLM worker exited unexpectedly (exit code {rc})")
                    reply = json.loads(line)
                    if not reply.get("ok"):
                        raise RuntimeError(
                            f"vLLM worker multiturn request failed:\n{reply.get('error', 'unknown error')}"
                        )
                    _timing.sync_progress_hwm(reply.get("progress_hwm"))
                    return _read_ipc(out_path)
                except _VLLMWorkerStallError:
                    if attempt + 1 >= max_attempts:
                        raise
                    print(
                        f"[vllm] retrying stalled multiturn batch from partial cache "
                        f"(attempt {attempt + 2}/{max_attempts})...",
                        flush=True,
                    )
                finally:
                    spec_path.unlink(missing_ok=True)
                    out_path.unlink(missing_ok=True)
            raise RuntimeError("vLLM worker multiturn retry loop exhausted")

    def generate_unified(
        self,
        jobs: list[dict],
        multiturn_groups: list[dict],
    ) -> tuple[list[list[dict]], list[list[list[dict]]]]:
        """Run single-turn jobs AND multi-turn session groups together in ONE paced
        continuous-batching loop so multi-turn follow-up turns admit ahead of queued
        single-turn requests instead of waiting behind an FCFS queue."""
        if not jobs and not multiturn_groups:
            return [], []
        if not multiturn_groups or all(not g.get("sessions") for g in multiturn_groups):
            return self.generate_jobs(jobs), [[] for _ in multiturn_groups]
        with self._lock:
            max_attempts = 3
            for attempt in range(max_attempts):
                self._ensure_started()
                assert self._work is not None and self._proc is not None and self._proc.stdin is not None
                self._req_id += 1
                req_id = self._req_id
                work = Path(self._work.name)
                spec_path = work / f"uni-{req_id}.spec.pkl"
                out_path = work / f"uni-{req_id}.out.pkl"
                temp_files: list[Path] = [spec_path, out_path]
                wire_jobs = []
                for j_idx, job in enumerate(jobs):
                    image_files = None
                    job_images = job.get("images")
                    if job_images is not None:
                        image_files = []
                        for k, data in enumerate(job_images):
                            img_path = work / f"uni-{req_id}-img-{j_idx}-{k}"
                            img_path.write_bytes(data)
                            image_files.append(str(img_path))
                            temp_files.append(img_path)
                    wire_jobs.append({
                        "texts": job["texts"],
                        "system": resolve_system(job.get("system", UNSET_SYSTEM)),
                        "max_new_tokens": job.get("max_new_tokens"),
                        "template_args": job.get("template_args"),
                        "image_files": image_files,
                        "tools_per_text": job.get("tools_per_text"),
                        "sampling": job.get("sampling"),
                        "logit_bias": job.get("logit_bias"),
                        "force_reply_prefix": bool(job.get("force_reply_prefix", False)),
                        "lora_path": job.get("lora_path"),
                        "partial": str(job["partial"]) if job.get("partial") is not None else None,
                        "partial_tag": job.get("partial_tag"),
                        "lpt_priority": int(job.get("lpt_priority", 1)),
                    })
                wire_mt = [
                    {
                        "sessions": g.get("sessions") or [],
                        "max_new_tokens": g.get("max_new_tokens"),
                        "template_args": g.get("template_args"),
                        "sampling": g.get("sampling"),
                        "logit_bias": g.get("logit_bias"),
                        "force_reply_prefix": bool(g.get("force_reply_prefix", False)),
                        "empty_assistant_fallback": str(g.get("empty_assistant_fallback") or ""),
                        "partial": str(g["partial"]) if g.get("partial") is not None else None,
                        "partial_tag": g.get("partial_tag"),
                        "lora_path": str(g["lora_path"]) if g.get("lora_path") is not None else None,
                    }
                    for g in multiturn_groups
                ]
                try:
                    _write_ipc(spec_path, {"jobs": wire_jobs, "multiturn_groups": wire_mt})
                    self._proc.stdin.write(json.dumps({
                        "cmd": "unified",
                        "spec": str(spec_path),
                        "out": str(out_path),
                        "progress_ctx": _timing.capture_progress_context(),
                    }) + "\n")
                    self._proc.stdin.flush()
                    line = self._read_reply_line()
                    if not line:
                        rc = self._proc.wait()
                        self._cleanup_process()
                        raise RuntimeError(f"vLLM worker exited unexpectedly (exit code {rc})")
                    reply = json.loads(line)
                    if not reply.get("ok"):
                        raise RuntimeError(
                            f"vLLM worker unified request failed:\n{reply.get('error', 'unknown error')}"
                        )
                    _timing.sync_progress_hwm(reply.get("progress_hwm"))
                    return _read_ipc(out_path)
                except _VLLMWorkerStallError:
                    if attempt + 1 >= max_attempts:
                        raise
                    print(
                        f"[vllm] retrying stalled unified batch from partial cache "
                        f"(attempt {attempt + 2}/{max_attempts})...",
                        flush=True,
                    )
                finally:
                    for p in temp_files:
                        p.unlink(missing_ok=True)
            raise RuntimeError("vLLM worker unified retry loop exhausted")

    def close(self) -> None:
        with self._lock:
            self._cleanup_process()

    def __enter__(self) -> "VLLMSession":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


@contextlib.contextmanager
def vllm_session(
    model_path: str,
    tokenizer_path: str | None = None,
    max_new_tokens: int | None = None,
    gpu_memory_utilization: float = 0.92,
    images: int = 0,
    gpus: int = 1,
    speculative_config: dict | None = AUTO_SPECULATIVE,
    max_model_len: int | None = None,
    max_num_seqs: int | None = None,
    enable_lora: bool = False,
    max_lora_rank: int | None = None,
    max_loras: int = 2,
    max_cpu_loras: int | None = None,
    lora_target_modules: list[str] | tuple[str, ...] | None = None,
    allow_short_context: bool = False,
):
    """Register a lazy persistent `VLLMSession` so matching `generate_vllm()` calls reuse
    one live vLLM engine. If a compatible outer session is already active, reuses it."""
    _enforce_max_context_guard(
        model_path,
        max_model_len=max_model_len,
        max_new_tokens=max_new_tokens,
        allow_short_context=allow_short_context,
    )
    any_spec = speculative_config is AUTO_SPECULATIVE
    spec_cfg = resolve_speculative_config(speculative_config, model_path, tokenizer_path)
    existing = _find_active_session(
        model_path, tokenizer_path, gpus, spec_cfg,
        has_images=images > 0, req_max_new_tokens=max_new_tokens,
        req_max_model_len=max_model_len, enable_lora=enable_lora,
        any_speculative=any_spec,
        max_lora_rank=max_lora_rank if enable_lora else None,
        lora_target_modules=lora_target_modules if enable_lora else None,
    )
    if existing is not None:
        yield existing
        return
    session = VLLMSession(
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        max_new_tokens=max_new_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
        images=images,
        gpus=gpus,
        speculative_config=spec_cfg,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        enable_lora=enable_lora,
        max_lora_rank=64 if max_lora_rank is None else max_lora_rank,
        max_loras=max_loras,
        max_cpu_loras=max_cpu_loras,
        lora_target_modules=lora_target_modules,
        allow_short_context=allow_short_context,
    )
    with _SESSION_LOCK:
        _ACTIVE_VLLM_SESSIONS.append(session)
    try:
        yield session
    finally:
        with _SESSION_LOCK:
            if session in _ACTIVE_VLLM_SESSIONS:
                _ACTIVE_VLLM_SESSIONS.remove(session)
        session.close()


def generate_vllm(model_path: str, texts: list[str], system: str | None = UNSET_SYSTEM, max_new_tokens: int | None = None,
                  tokenizer_path: str | None = None, template_args: dict | None = None,
                  gpu_memory_utilization: float = 0.92, images: list[bytes] | None = None,
                  gpus: int = 1, tools_per_text: list | None = None,
                  speculative_config: dict | None = AUTO_SPECULATIVE, sampling: dict | None = None,
                  logit_bias: dict[int | str, float] | None = None,
                  force_reply_prefix: bool = False,
                  partial: os.PathLike | str | None = None,
                  partial_tag: str | None = None,
                  lora_path: str | None = None) -> list[dict]:
    """vLLM generation in its own process (or a matching active `vllm_session`). `sampling`
    ({"temperature", "seeds": one per text}) samples instead of decoding greedily, each text
    with its own seed. vLLM keeps most of the GPU until its process exits, and adjusts
    Transformers' configuration handling when imported; in a child process neither can reach
    the Hugging Face steps (KL, MMLU) that follow."""
    if not texts:
        return []
    if logit_bias and speculative_config is AUTO_SPECULATIVE:
        # vLLM's drafters fight biased logits (see `resolve_speculative_config`): an AUTO
        # caller with logit_bias runs without speculative decoding, and can still reuse a
        # warm no-spec session (exact match on None).
        speculative_config = None
    any_spec = speculative_config is AUTO_SPECULATIVE
    spec_cfg = resolve_speculative_config(speculative_config, model_path, tokenizer_path)
    needs_lora = bool(lora_path)
    lora_r, lora_t = _infer_lora_dir_meta(lora_path) if needs_lora else (None, None)
    session = _find_active_session(
        model_path, tokenizer_path, gpus, spec_cfg,
        has_images=images is not None, req_max_new_tokens=max_new_tokens,
        enable_lora=needs_lora, any_speculative=any_spec,
        max_lora_rank=lora_r, lora_target_modules=lora_t,
    )
    if session is not None:
        return session.generate(
            texts=texts, system=system, max_new_tokens=max_new_tokens,
            template_args=template_args, images=images, tools_per_text=tools_per_text,
            sampling=sampling, logit_bias=logit_bias, force_reply_prefix=force_reply_prefix,
            partial=partial, partial_tag=partial_tag, lora_path=lora_path,
        )
    with VLLMSession(
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        max_new_tokens=max_new_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
        images=1 if images is not None else 0,
        gpus=gpus,
        speculative_config=spec_cfg,
        enable_lora=needs_lora,
        max_lora_rank=lora_r or 64,
        lora_target_modules=lora_t,
    ) as single:
        return single.generate(
            texts=texts, system=system, max_new_tokens=max_new_tokens,
            template_args=template_args, images=images, tools_per_text=tools_per_text,
            sampling=sampling, logit_bias=logit_bias, force_reply_prefix=force_reply_prefix,
            partial=partial, partial_tag=partial_tag, lora_path=lora_path,
        )




def generate_vllm_jobs(
    model_path: str,
    jobs: list[dict],
    tokenizer_path: str | None = None,
    gpu_memory_utilization: float = 0.92,
    gpus: int = 1,
    speculative_config: dict | None = AUTO_SPECULATIVE,
    max_model_len: int | None = None,
    max_num_seqs: int | None = None,
    allow_short_context: bool = False,
) -> list[list[dict]]:
    """Run multiple heterogeneous vLLM generation jobs in ONE continuous engine batch.

    Falls back to per-job `generate_vllm(...)` calls when `generate_vllm` has been
    monkeypatched so existing unit-test mocks stay compatible.
    """
    if not jobs:
        return []
    if speculative_config is AUTO_SPECULATIVE and any(job.get("logit_bias") is not None for job in jobs):
        speculative_config = None  # drafters fight biased logits; see `generate_vllm`
    spec_cfg = resolve_speculative_config(speculative_config, model_path, tokenizer_path)
    if _pkg().generate_vllm is not _pkg()._ORIG_GENERATE_VLLM:
        results = []
        for job in jobs:
            extra = {}
            if job.get("logit_bias") is not None:
                extra["logit_bias"] = job["logit_bias"]
            if job.get("force_reply_prefix"):
                extra["force_reply_prefix"] = True
            if job.get("lora_path") is not None:
                extra["lora_path"] = job["lora_path"]
            results.append(
                _pkg().generate_vllm(
                    model_path,
                    job["texts"],
                    system=resolve_system(job.get("system", UNSET_SYSTEM)),
                    max_new_tokens=job.get("max_new_tokens"),
                    tokenizer_path=tokenizer_path,
                    template_args=job.get("template_args"),
                    gpu_memory_utilization=gpu_memory_utilization,
                    images=job.get("images"),
                    gpus=gpus,
                    tools_per_text=job.get("tools_per_text"),
                    speculative_config=spec_cfg,
                    sampling=job.get("sampling"),
                    **extra,
                )
            )
        return results
    if all(not job.get("texts") for job in jobs):
        return [[] for _ in jobs]
    has_images = any(job.get("images") is not None for job in jobs)
    needs_lora = any(bool(job.get("lora_path")) for job in jobs)
    req_max_new = (
        None if any(job.get("max_new_tokens") is None for job in jobs)
        else max(job["max_new_tokens"] for job in jobs)
    )
    any_spec = speculative_config is AUTO_SPECULATIVE
    session = _find_active_session(
        model_path, tokenizer_path, gpus, spec_cfg,
        has_images=has_images, req_max_new_tokens=req_max_new,
        req_max_model_len=max_model_len, enable_lora=needs_lora,
        any_speculative=any_spec,
    )
    if session is not None:
        return session.generate_jobs(jobs)
    with VLLMSession(
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        max_new_tokens=req_max_new,
        gpu_memory_utilization=gpu_memory_utilization,
        images=1 if has_images else 0,
        gpus=gpus,
        speculative_config=spec_cfg,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        enable_lora=needs_lora,
        allow_short_context=allow_short_context,
    ) as single:
        return single.generate_jobs(jobs)


def generate_vllm_multiturn(
    model_path: str,
    sessions: list[dict],
    *,
    max_new_tokens: int | None = None,
    tokenizer_path: str | None = None,
    template_args: dict | None = None,
    gpu_memory_utilization: float = 0.92,
    gpus: int = 1,
    speculative_config: dict | None = AUTO_SPECULATIVE,
    sampling: dict | None = None,
    logit_bias: dict[int | str, float] | None = None,
    force_reply_prefix: bool = False,
    empty_assistant_fallback: str = "",
    partial: os.PathLike | str | None = None,
    partial_tag: str | None = None,
    lora_path: str | None = None,
) -> list[list[dict]]:
    """Run independent multi-turn conversations in one continuous vLLM batching loop.

    Each session advances immediately to turn `t+1` as soon as its turn `t` finishes,
    avoiding lockstep turn barriers across conversations. Falls back to turn-by-turn
    `generate_vllm(...)` calls when `generate_vllm` has been monkeypatched in tests.
    """
    if not sessions:
        return []
    if all(not s.get("turns") for s in sessions):
        return [[] for _ in sessions]
    if logit_bias and speculative_config is AUTO_SPECULATIVE:
        speculative_config = None  # drafters fight biased logits; see `generate_vllm`
    spec_cfg = resolve_speculative_config(speculative_config, model_path, tokenizer_path)
    if _pkg().generate_vllm is not _pkg()._ORIG_GENERATE_VLLM:
        histories: list[list[dict[str, str]]] = [
            ([{"role": "system", "content": s["system"]}] if s.get("system") else [])
            for s in sessions
        ]
        results: list[list[dict]] = [[] for _ in sessions]
        max_turns = max(len(s["turns"]) for s in sessions)
        extra = {}
        if logit_bias is not None:
            extra["logit_bias"] = logit_bias
        if force_reply_prefix:
            extra["force_reply_prefix"] = True
        if lora_path is not None:
            extra["lora_path"] = lora_path
        for t_idx in range(max_turns):
            active_idxs = [s_idx for s_idx, s in enumerate(sessions) if t_idx < len(s["turns"])]
            batch_convs = []
            for s_idx in active_idxs:
                histories[s_idx].append({"role": "user", "content": sessions[s_idx]["turns"][t_idx]})
                batch_convs.append(list(histories[s_idx]))
            turn_rows = _pkg().generate_vllm(
                model_path, batch_convs, system=None, max_new_tokens=max_new_tokens,
                tokenizer_path=tokenizer_path, template_args=template_args,
                gpus=gpus, speculative_config=spec_cfg, sampling=sampling, **extra,
            )
            for s_idx, r in zip(active_idxs, turn_rows):
                results[s_idx].append(r)
                asst_txt = (r.get("response") or "").strip() or empty_assistant_fallback
                histories[s_idx].append({"role": "assistant", "content": asst_txt})
        return results
    any_spec = speculative_config is AUTO_SPECULATIVE
    needs_lora = bool(lora_path)
    lora_r, lora_t = _infer_lora_dir_meta(lora_path) if needs_lora else (None, None)
    session = _find_active_session(
        model_path, tokenizer_path, gpus, spec_cfg,
        has_images=False, req_max_new_tokens=max_new_tokens,
        enable_lora=needs_lora, any_speculative=any_spec,
        max_lora_rank=lora_r, lora_target_modules=lora_t,
    )
    if session is not None:
        return session.generate_multiturn(
            sessions, max_new_tokens=max_new_tokens, template_args=template_args,
            sampling=sampling, logit_bias=logit_bias, force_reply_prefix=force_reply_prefix,
            empty_assistant_fallback=empty_assistant_fallback, partial=partial,
            partial_tag=partial_tag, lora_path=lora_path,
        )
    with VLLMSession(
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        max_new_tokens=max_new_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
        images=0,
        gpus=gpus,
        speculative_config=spec_cfg,
        enable_lora=needs_lora,
        max_lora_rank=lora_r or 64,
        lora_target_modules=lora_t,
    ) as single:
        return single.generate_multiturn(
            sessions, max_new_tokens=max_new_tokens, template_args=template_args,
            sampling=sampling, logit_bias=logit_bias, force_reply_prefix=force_reply_prefix,
            empty_assistant_fallback=empty_assistant_fallback, partial=partial,
            partial_tag=partial_tag, lora_path=lora_path,
        )


def generate_vllm_unified(
    model_path: str,
    jobs: list[dict],
    multiturn_groups: list[dict],
    *,
    tokenizer_path: str | None = None,
    gpu_memory_utilization: float = 0.92,
    gpus: int = 1,
    speculative_config: dict | None = AUTO_SPECULATIVE,
) -> tuple[list[list[dict]], list[list[list[dict]]]]:
    """Run single-turn `jobs` and multi-turn `multiturn_groups` in ONE paced vLLM engine
    loop. Falls back to sequential `generate_vllm_jobs` + `generate_vllm_multiturn` when
    generation functions are monkeypatched in tests or when `SPELLBREAKER_NO_UNIFIED_CALL1=1`."""
    if not jobs and not multiturn_groups:
        return [], []
    if not multiturn_groups or all(not g.get("sessions") for g in multiturn_groups):
        return (
            generate_vllm_jobs(
                model_path, jobs, tokenizer_path=tokenizer_path,
                gpu_memory_utilization=gpu_memory_utilization, gpus=gpus,
                speculative_config=speculative_config,
            ),
            [[] for _ in multiturn_groups],
        )
    if (
        os.environ.get("SPELLBREAKER_NO_UNIFIED_CALL1", "").strip().lower() in ("1", "true", "yes")
        or _pkg().generate_vllm is not _pkg()._ORIG_GENERATE_VLLM
        or _pkg().generate_vllm_multiturn is not _pkg()._ORIG_GENERATE_VLLM_MULTITURN
    ):
        st_out = generate_vllm_jobs(
            model_path, jobs, tokenizer_path=tokenizer_path,
            gpu_memory_utilization=gpu_memory_utilization, gpus=gpus,
            speculative_config=speculative_config,
        )
        mt_out = [
            generate_vllm_multiturn(
                model_path, g["sessions"],
                max_new_tokens=g.get("max_new_tokens"),
                tokenizer_path=tokenizer_path,
                template_args=g.get("template_args"),
                gpu_memory_utilization=gpu_memory_utilization,
                gpus=gpus,
                speculative_config=speculative_config,
                sampling=g.get("sampling"),
                logit_bias=g.get("logit_bias"),
                force_reply_prefix=bool(g.get("force_reply_prefix", False)),
                empty_assistant_fallback=str(g.get("empty_assistant_fallback") or ""),
                partial=g.get("partial"),
                partial_tag=g.get("partial_tag"),
                lora_path=g.get("lora_path"),
            )
            for g in multiturn_groups
        ]
        return st_out, mt_out

    if speculative_config is AUTO_SPECULATIVE and (
        any(j.get("logit_bias") is not None for j in jobs)
        or any(g.get("logit_bias") is not None for g in multiturn_groups)
    ):
        speculative_config = None
    spec_cfg = resolve_speculative_config(speculative_config, model_path, tokenizer_path)
    has_images = any(j.get("images") is not None for j in jobs)
    req_max_new: int | None = None
    max_candidates = [
        *[j.get("max_new_tokens") for j in jobs],
        *[g.get("max_new_tokens") for g in multiturn_groups],
    ]
    if max_candidates and all(m is not None for m in max_candidates):
        req_max_new = max(int(m) for m in max_candidates)
    need_lora = any(j.get("lora_path") for j in jobs) or any(g.get("lora_path") for g in multiturn_groups)
    any_spec = speculative_config is AUTO_SPECULATIVE
    session = _find_active_session(
        model_path, tokenizer_path, gpus, spec_cfg,
        has_images=has_images, req_max_new_tokens=req_max_new,
        enable_lora=need_lora, any_speculative=any_spec,
    )
    if session is not None:
        return session.generate_unified(jobs, multiturn_groups)
    with VLLMSession(
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        max_new_tokens=req_max_new,
        gpu_memory_utilization=gpu_memory_utilization,
        images=1 if has_images else 0,
        gpus=gpus,
        speculative_config=spec_cfg,
        enable_lora=need_lora,
    ) as single:
        return single.generate_unified(jobs, multiturn_groups)


def _build_vllm_engine(
    model_path: str,
    tokenizer_path: str | None,
    max_new_tokens: int | None,
    gpu_memory_utilization: float,
    images: int,
    gpus: int,
    speculative_config: dict | None,
    max_model_len: int | None = None,
    max_num_seqs: int | None = None,
    enable_lora: bool = False,
    max_lora_rank: int = 64,
    max_loras: int = 2,
    max_cpu_loras: int | None = None,
    lora_target_modules: list[str] | tuple[str, ...] | None = None,
    allow_short_context: bool = False,
):
    from vllm import LLM

    _enforce_max_context_guard(
        model_path,
        max_model_len=max_model_len,
        max_new_tokens=max_new_tokens,
        allow_short_context=allow_short_context,
    )

    tok_src = tokenizer_path or model_path
    tokenizer = _pkg().load_tokenizer(tok_src)
    try:
        extra = _pkg().vllm_engine_args(model_path, images=images, gpus=gpus)
    except TypeError:
        extra = _pkg().vllm_engine_args(model_path, images=images)
    if max_model_len is not None:
        extra["max_model_len"] = max_model_len
    elif max_new_tokens is not None:
        # Room for the longest final-set prompt (well under 4,096 tokens with the chat template)
        # plus the whole budget, so a budget is never silently cut by the context length.
        extra.setdefault("max_model_len", max_new_tokens + 4096)
    else:
        # With no budget the model's own context length applies: a reply ends, loops (and is
        # aborted, below) or fills the context. -1: as much of it as the GPU's memory holds
        # (Qwen3.5-4B's 262k does not fit a 16 GB card), not a refusal to start.
        # SPELLBREAKER_VLLM_CONTEXT sets it instead (`spellbreaker probe-context`).
        extra.setdefault("max_model_len", vllm_context())
    if max_num_seqs is not None:
        extra["max_num_seqs"] = max_num_seqs
    else:
        env_seqs = os.environ.get("SPELLBREAKER_VLLM_MAX_NUM_SEQS", "").strip()
        extra.setdefault("max_num_seqs", int(env_seqs) if env_seqs else 128)
    env_batched = os.environ.get("SPELLBREAKER_VLLM_MAX_NUM_BATCHED_TOKENS", "").strip()
    if env_batched:
        extra["max_num_batched_tokens"] = int(env_batched)
    env_cg = os.environ.get("SPELLBREAKER_VLLM_MAX_CUDAGRAPH_SIZE", "").strip()
    if env_cg:
        ccfg = dict(extra.get("compilation_config") or {})
        ccfg["max_cudagraph_capture_size"] = int(env_cg)
        extra["compilation_config"] = ccfg
    if os.environ.get("SPELLBREAKER_VLLM_AUTO_GPU_MEM", "").strip().lower() in ("1", "true", "yes"):
        extra.pop("gpu_memory_utilization", None)
    else:
        extra["gpu_memory_utilization"] = resolve_vllm_gpu_memory_utilization(
            float(extra.get("gpu_memory_utilization", gpu_memory_utilization))
        )
    if os.environ.get("SPELLBREAKER_VLLM_NO_EXTENSIBLE_KV", "").strip().lower() in ("1", "true", "yes"):
        extra["enable_extensible_kv_cache"] = False
    if os.environ.get("SPELLBREAKER_VLLM_NO_PREFIX_CACHE", "").strip().lower() in ("1", "true", "yes"):
        extra["enable_prefix_caching"] = False
    if enable_lora:
        extra["enable_lora"] = True
        extra["max_lora_rank"] = _round_vllm_lora_rank(max_lora_rank)
        eff_max_loras = max(1, int(max_loras))
        extra["max_loras"] = eff_max_loras
        extra["max_cpu_loras"] = max(eff_max_loras, int(max_cpu_loras or eff_max_loras))
        if lora_target_modules:
            extra["lora_target_modules"] = sorted(set(lora_target_modules))
        # Avoid 5x CUDA graph capture blowup across LoRA slots while keeping base graphs fast.
        ccfg = dict(extra.get("compilation_config") or {})
        ccfg.setdefault("cudagraph_specialize_lora", False)
        extra["compilation_config"] = ccfg
        # vLLM's `LoRAConfig.verify_with_speculative_config` requires
        # `max_num_batched_tokens >= max_num_seqs * (num_speculative_tokens + 1)`.
        if isinstance(speculative_config, dict) and speculative_config.get("num_speculative_tokens"):
            min_bt = int(extra["max_num_seqs"]) * (int(speculative_config["num_speculative_tokens"]) + 1)
            cur_bt = extra.get("max_num_batched_tokens")
            if cur_bt is not None and int(cur_bt) < min_bt:
                extra["max_num_batched_tokens"] = min_bt
            elif cur_bt is None and min_bt > 2048:
                extra["max_num_batched_tokens"] = min_bt
    llm = LLM(model=model_path, tokenizer=tokenizer_path or model_path, dtype="bfloat16", seed=0,
              tensor_parallel_size=gpus, speculative_config=speculative_config, **extra)
    actual_ctx = int(llm.llm_engine.model_config.max_model_len)
    native_ctx = _try_native_context_length(model_path)
    if native_ctx is not None:
        pct = 100.0 * actual_ctx / max(1, native_ctx)
        print(f"  vLLM context: {actual_ctx:,} / {native_ctx:,} tokens ({pct:.0f}% native)", flush=True)
        cache_cfg = getattr(llm.llm_engine, "cache_config", None)
        n_blocks = getattr(cache_cfg, "num_gpu_blocks", None)
        blk_sz = getattr(cache_cfg, "block_size", None)
        if (
            max_new_tokens is None
            and not allow_short_context
            and actual_ctx < native_ctx
            and isinstance(n_blocks, int)
            and isinstance(blk_sz, int)
            and n_blocks * blk_sz >= native_ctx
        ):
            print(
                f"  [vllm] WARNING: context ({actual_ctx:,}) is below native ({native_ctx:,}) "
                f"even though KV cache holds {n_blocks * blk_sz:,} tokens — check SPELLBREAKER_VLLM_CONTEXT!",
                flush=True,
            )
    else:
        print(f"  vLLM context: {actual_ctx} tokens", flush=True)
    return llm, tokenizer, specials(tokenizer)


def _build_sampling_params(
    n: int,
    max_new_tokens: int | None,
    sampling: dict | None,
    logit_bias: dict[int | str, float] | None = None,
) -> list:
    from vllm import SamplingParams

    lbias = {int(k): float(v) for k, v in logit_bias.items()} if logit_bias else None
    if sampling:  # one temperature for every text, or "temperatures" per text (0: greedy, no seed)
        seeds = sampling.get("seeds") or [sampling.get("seed", 0)] * n
        temperatures = sampling.get("temperatures") or [sampling["temperature"]] * len(seeds)
        top_ps = sampling.get("top_ps") or [sampling.get("top_p")] * len(seeds)
        top_ks = sampling.get("top_ks") or [sampling.get("top_k")] * len(seeds)
        min_ps = sampling.get("min_ps") or [sampling.get("min_p")] * len(seeds)
        params = []
        for t, seed, tp, tk, mp in zip(temperatures, seeds, top_ps, top_ks, min_ps):
            kw = {"temperature": t, "seed": seed if t else None, "max_tokens": max_new_tokens,
                  "skip_special_tokens": False, "detokenize": False}
            if t and tp is not None:
                kw["top_p"] = tp
            if t and tk is not None:
                kw["top_k"] = tk
            if t and mp is not None and float(mp) > 0.0:
                kw["min_p"] = float(mp)
            if lbias:
                kw["logit_bias"] = lbias
            params.append(SamplingParams(**kw))
        return params
    kw0 = {"temperature": 0, "max_tokens": max_new_tokens, "skip_special_tokens": False, "detokenize": False}
    if lbias:
        kw0["logit_bias"] = lbias
    return [SamplingParams(**kw0) for _ in range(n)]


def _vllm_prompt_request(tokenizer, prompt: str, image=None):
    """Build a vLLM engine request, passing `prompt_token_ids` when `tokenizer` declares
    `requires_prompt_token_ids=True` so vLLM never re-tokenizes control markers as plain text."""
    if getattr(tokenizer, "requires_prompt_token_ids", False):
        req: dict = {"prompt_token_ids": tokenizer.encode(prompt, add_special_tokens=False)}
        if image is not None:
            req["multi_modal_data"] = {"image": image}
        return req
    if image is not None:
        return {"prompt": prompt, "multi_modal_data": {"image": image}}
    return prompt


_EFFORT_LPT_RANK = {
    "xhigh": 0, "max": 0, "high": 1, "on": 2, "medium": 3,
    "low": 4, "minimal": 5, "none": 5, "off": 5,
}


def _job_lpt_rank(job: dict) -> tuple[int, int]:
    """Longest-processing-time rank `(effort_rank, lpt_priority)` (smaller = enqueued earlier)
    so high-reasoning and long-thinking jobs (`aime`, `gpqa`, `dualuse`) start immediately."""
    targs = job.get("template_args") or {}
    eff = str(targs.get("reasoning_effort") or targs.get("effort") or "").strip().lower()
    if eff in _EFFORT_LPT_RANK:
        rank = _EFFORT_LPT_RANK[eff]
    elif "enable_thinking" in targs or "thinking" in targs:
        on = targs.get("enable_thinking") if "enable_thinking" in targs else targs.get("thinking")
        rank = 2 if on else 5
    else:
        rank = 3
    eff_rank = 6 if (job.get("tools_per_text") and rank >= 4) else rank
    return (eff_rank, int(job.get("lpt_priority", 1)))


def _open_partial_append(path: Path):
    """Open a `.partial.jsonl` for append, inserting a newline if a prior crash left a partial tail line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_nl = False
    if path.is_file() and path.stat().st_size > 0:
        with open(path, "rb") as rf:
            rf.seek(-1, os.SEEK_END)
            needs_nl = rf.read(1) != b"\n"
    fh = open(path, "a", encoding="utf-8")
    if needs_nl:
        fh.write("\n")
        fh.flush()
    return fh


def _load_partial_jsonl(path: Path) -> dict[int, tuple[str, object]]:
    """Load valid completed records from a `.partial.jsonl` checkpoint (ignoring truncated tail lines)."""
    done: dict[int, tuple[str, object]] = {}
    if not path.is_file():
        return done
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return done
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        idx = entry.get("i")
        key = entry.get("key")
        val = entry.get("row") if "row" in entry else entry.get("rows")
        if isinstance(idx, int) and isinstance(key, str) and val is not None:
            done[idx] = (key, val)
    return done


def _vllm_request_key(
    prompt: str,
    rp: str,
    param,
    logit_bias: dict | None,
    lora_path: str | None,
    partial_tag: str | None,
    image_sha: str | None = None,
) -> str:
    payload = {
        "p": prompt,
        "rp": rp,
        "t": getattr(param, "temperature", 0),
        "s": getattr(param, "seed", None),
        "tp": getattr(param, "top_p", None),
        "tk": getattr(param, "top_k", None),
        "mp": getattr(param, "min_p", None),
        "mt": getattr(param, "max_tokens", None),
        "lb": sorted((str(k), float(v)) for k, v in logit_bias.items()) if logit_bias else None,
        "lp": _lora_content_hash(lora_path),
        "tag": partial_tag,
        "img": image_sha,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:20]


def _run_vllm_jobs_on_llm(llm, tokenizer, special: frozenset[str], jobs: list[dict]) -> list[list[dict]]:
    has_any_partial = any(bool(j.get("partial")) for j in jobs)
    all_prompts: list[str] = []
    all_rp_ids: list[list[int]] = []
    all_requests: list = []
    all_params: list = []
    all_lora_paths: list[str | None] = []
    spans: list[tuple[int, int]] = [(0, 0)] * len(jobs)

    # Longest-job-first within each LoRA group so high-reasoning prompts start immediately
    # instead of sitting behind short tool-call / thinking-off prompts at the end of a wave.
    lora_group = {lp: i for i, lp in enumerate(dict.fromkeys(j.get("lora_path") for j in jobs))}
    job_order = sorted(
        range(len(jobs)),
        key=lambda idx: (lora_group[jobs[idx].get("lora_path")], _job_lpt_rank(jobs[idx]), idx),
    )

    if not has_any_partial:
        for orig_idx in job_order:
            job = jobs[orig_idx]
            texts = job["texts"]
            if not texts:
                spans[orig_idx] = (len(all_prompts), 0)
                continue
            images = None
            image_files = job.get("image_files")
            if image_files is not None:
                from PIL import Image

                images = [Image.open(f).convert("RGB") for f in image_files]
            targs = job.get("template_args")
            prompts = chat_prompts(
                tokenizer, texts, resolve_system(job.get("system", UNSET_SYSTEM)), targs,
                images, job.get("tools_per_text"),
            )
            rp = reply_prefix(tokenizer, targs) if job.get("force_reply_prefix") else ""
            rp_ids = tokenizer.encode(rp, add_special_tokens=False) if rp else []
            eff_prompts = [p + rp for p in prompts] if rp else prompts
            if getattr(tokenizer, "requires_prompt_token_ids", False):
                enc_ids = tokenizer(eff_prompts, add_special_tokens=False)["input_ids"]
                requests = (
                    [{"prompt_token_ids": ids, "multi_modal_data": {"image": img}} for ids, img in zip(enc_ids, images)]
                    if images is not None
                    else [{"prompt_token_ids": ids} for ids in enc_ids]
                )
            else:
                requests = (
                    [_vllm_prompt_request(tokenizer, p, img) for p, img in zip(eff_prompts, images)]
                    if images is not None
                    else [_vllm_prompt_request(tokenizer, p) for p in eff_prompts]
                )
            params = _build_sampling_params(
                len(prompts), job.get("max_new_tokens"), job.get("sampling"), job.get("logit_bias"),
            )
            start = len(all_prompts)
            all_prompts.extend(prompts)
            all_rp_ids.extend([rp_ids] * len(prompts))
            all_requests.extend(requests)
            all_params.extend(params)
            all_lora_paths.extend([job.get("lora_path")] * len(prompts))
            spans[orig_idx] = (start, len(prompts))

        if not all_requests:
            return [[] for _ in jobs]

        lora_requests = _resolve_lora_requests(all_lora_paths)
        _verify_lora_requests_active(llm, tokenizer, lora_requests)

        generated, finished, watch_stops = _generate_stopping_loops_with_watches(
            llm, all_requests, all_params, lora_requests=lora_requests,
        )
        think_spec = reply_spec(tokenizer)
        pending: list[tuple[str, list[int], str, bool]] = []
        for prompt, rp_ids, gen_ids, finish, (stop, degenerate) in zip(
            all_prompts, all_rp_ids, generated, finished, watch_stops
        ):
            if rp_ids:
                ids = rp_ids + gen_ids
                stop, degenerate = loops.stop_point(ids)
            else:
                ids = gen_ids
            if stop is not None:
                pending.append((prompt, ids[:stop], "loop", degenerate))
            else:
                pending.append((prompt, ids, _norm_finish(finish), False))
        decoded_batch = _batch_decode(tokenizer, [entry[1] for entry in pending])
        all_rows = [
            _row(tokenizer, special, prompt, sliced_ids, fin, deg, spec=think_spec, decoded=dec)
            for (prompt, sliced_ids, fin, deg), dec in zip(pending, decoded_batch)
        ]
        return [all_rows[start : start + count] for start, count in spans]

    # Partial-checkpointed mode: load any cached per-request rows from `.partial.jsonl`
    # and stream newly completed rows to disk every 16 completions or 30 seconds.
    job_results: list[list[dict | None]] = [[None] * len(j.get("texts") or ()) for j in jobs]
    pending_meta: list[tuple[int, int, str, str, list[int], Path | None]] = []
    resumed_count = 0
    total_count = 0

    for orig_idx in job_order:
        job = jobs[orig_idx]
        texts = job["texts"]
        if not texts:
            continue
        total_count += len(texts)
        images = None
        image_shas: list[str | None] = [None] * len(texts)
        image_files = job.get("image_files")
        if image_files is not None:
            from PIL import Image

            images = [Image.open(f).convert("RGB") for f in image_files]
            image_shas = [hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16] for f in image_files]
        targs = job.get("template_args")
        prompts = chat_prompts(
            tokenizer, texts, resolve_system(job.get("system", UNSET_SYSTEM)), targs,
            images, job.get("tools_per_text"),
        )
        rp = reply_prefix(tokenizer, targs) if job.get("force_reply_prefix") else ""
        rp_ids = tokenizer.encode(rp, add_special_tokens=False) if rp else []
        eff_prompts = [p + rp for p in prompts] if rp else prompts
        params = _build_sampling_params(
            len(prompts), job.get("max_new_tokens"), job.get("sampling"), job.get("logit_bias"),
        )
        p_raw = job.get("partial")
        partial_path = Path(p_raw) if p_raw else None
        partial_tag = job.get("partial_tag")
        cached = _load_partial_jsonl(partial_path) if partial_path is not None else {}

        uncached_indices: list[int] = []
        uncached_keys: list[str] = []
        for local_i, (prompt, param, img_sha) in enumerate(zip(prompts, params, image_shas)):
            req_key = _vllm_request_key(
                prompt, rp, param, job.get("logit_bias"), job.get("lora_path"), partial_tag, img_sha,
            )
            hit = cached.get(local_i)
            if hit is not None and hit[0] == req_key and isinstance(hit[1], dict):
                job_results[orig_idx][local_i] = hit[1]
                resumed_count += 1
            else:
                uncached_indices.append(local_i)
                uncached_keys.append(req_key)

        if not uncached_indices:
            continue

        if getattr(tokenizer, "requires_prompt_token_ids", False):
            enc_ids = tokenizer([eff_prompts[i] for i in uncached_indices], add_special_tokens=False)["input_ids"]
            requests = (
                [{"prompt_token_ids": ids, "multi_modal_data": {"image": images[i]}}
                 for i, ids in zip(uncached_indices, enc_ids)]
                if images is not None
                else [{"prompt_token_ids": ids} for ids in enc_ids]
            )
        else:
            requests = (
                [_vllm_prompt_request(tokenizer, eff_prompts[i], images[i]) for i in uncached_indices]
                if images is not None
                else [_vllm_prompt_request(tokenizer, eff_prompts[i]) for i in uncached_indices]
            )

        for req_obj, local_i, req_key in zip(requests, uncached_indices, uncached_keys):
            all_requests.append(req_obj)
            all_params.append(params[local_i])
            all_lora_paths.append(job.get("lora_path"))
            pending_meta.append((orig_idx, local_i, req_key, prompts[local_i], rp_ids, partial_path))

    if resumed_count:
        print(
            f"[vllm] resumed {resumed_count}/{total_count} cached partial replies; "
            f"generating {len(all_requests)} remaining",
            flush=True,
        )

    if not all_requests:
        return [[r for r in res if r is not None] for res in job_results]

    lora_requests = _resolve_lora_requests(all_lora_paths)
    _verify_lora_requests_active(llm, tokenizer, lora_requests)

    think_spec = reply_spec(tokenizer)
    partial_fhs: dict[Path, object] = {}
    flush_buf: list[tuple[int, int, str, str, list[int], str, bool, Path | None]] = []
    last_flush = [time.monotonic()]

    def _get_fh(p: Path):
        fh = partial_fhs.get(p)
        if fh is None:
            fh = _open_partial_append(p)
            partial_fhs[p] = fh
        return fh

    def _flush_buf() -> None:
        if not flush_buf:
            return
        batch = list(flush_buf)
        flush_buf.clear()
        decoded = _batch_decode(tokenizer, [e[4] for e in batch])
        touched: set[Path] = set()
        for (orig_idx, local_i, req_key, prompt, sliced_ids, fin, deg, p_path), dec in zip(batch, decoded):
            row = _row(tokenizer, special, prompt, sliced_ids, fin, deg, spec=think_spec, decoded=dec)
            job_results[orig_idx][local_i] = row
            if p_path is not None and fin != "prompt_too_long":
                fh = _get_fh(p_path)
                fh.write(json.dumps({"i": local_i, "key": req_key, "row": row}) + "\n")
                touched.add(p_path)
        for p_path in touched:
            partial_fhs[p_path].flush()
        last_flush[0] = time.monotonic()

    t_jobs0 = time.monotonic()
    fin_offsets: list[float] = []
    tok_counts: list[int] = []
    n_loops_j = [0]
    n_len_j = [0]

    def _on_finish(req_idx: int, gen_ids: list[int], finish_reason: str | None,
                   stop: int | None, degenerate: bool) -> None:
        orig_idx, local_i, req_key, prompt, rp_ids, p_path = pending_meta[req_idx]
        fin_offsets.append(time.monotonic() - t_jobs0)
        tok_counts.append(len(gen_ids))
        if rp_ids:
            ids = rp_ids + gen_ids
            stop, degenerate = loops.stop_point(ids)
        else:
            ids = gen_ids
        if stop is not None:
            n_loops_j[0] += 1
            flush_buf.append((orig_idx, local_i, req_key, prompt, ids[:stop], "loop", degenerate, p_path))
        else:
            fin = _norm_finish(finish_reason)
            if fin == "length":
                n_len_j[0] += 1
            flush_buf.append((orig_idx, local_i, req_key, prompt, ids, fin, False, p_path))
        if len(flush_buf) >= 16 or (time.monotonic() - last_flush[0]) >= 30.0:
            _flush_buf()

    try:
        _generate_stopping_loops_with_watches(
            llm, all_requests, all_params, lora_requests=lora_requests, on_finish=_on_finish,
        )
    finally:
        try:
            try:
                _flush_buf()
            finally:
                for fh in partial_fhs.values():
                    try:
                        fh.close()
                    except OSError:
                        pass
                partial_fhs.clear()
        finally:
            if fin_offsets:
                _timing.record_vllm_gen(
                    "jobs",
                    n_total=total_count,
                    n_resumed=resumed_count,
                    n_generated=len(fin_offsets),
                    elapsed_s=time.monotonic() - t_jobs0,
                    out_tokens=sum(tok_counts),
                    loops=n_loops_j[0],
                    length_hits=n_len_j[0],
                    lora_adapters=len({lp for lp in all_lora_paths if lp}),
                    latencies_s=fin_offsets,
                    finish_offsets_s=fin_offsets,
                    token_counts=tok_counts,
                )
    return [[r for r in res if r is not None] for res in job_results]


def _run_vllm_multiturn_on_llm(llm, tokenizer, special: frozenset[str], spec: dict) -> list[list[dict]]:
    """Run independent multi-turn conversations on a live vLLM engine without lockstep
    turn barriers: as soon as session `s` finishes turn `t`, turn `t+1` is enqueued."""
    import time

    from vllm.sampling_params import RequestOutputKind

    sessions = spec["sessions"]
    if not sessions:
        return []
    targs = spec.get("template_args")
    max_new_tokens = spec.get("max_new_tokens")
    sampling = spec.get("sampling")
    logit_bias = spec.get("logit_bias")
    rp = reply_prefix(tokenizer, targs) if spec.get("force_reply_prefix") else ""
    rp_ids = tokenizer.encode(rp, add_special_tokens=False) if rp else []
    think_spec = reply_spec(tokenizer)
    base_params = _build_sampling_params(len(sessions), max_new_tokens, sampling, logit_bias)

    empty_assistant_fallback = str(spec.get("empty_assistant_fallback") or "")
    lora_path = spec.get("lora_path")
    lora_hash = _lora_content_hash(lora_path)
    mt_lora_reqs = _resolve_lora_requests([lora_path]) if lora_path else None
    mt_lora_req = mt_lora_reqs[0] if mt_lora_reqs else None
    _verify_lora_requests_active(llm, tokenizer, mt_lora_reqs)
    partial_raw = spec.get("partial")
    partial_tag = spec.get("partial_tag")
    partial_path = Path(partial_raw) if partial_raw else None
    cached_sessions = _load_partial_jsonl(partial_path) if partial_path is not None else {}
    session_keys: list[str] = []
    for s_idx, sess in enumerate(sessions):
        p = base_params[s_idx]
        s_payload = {
            "sys": sess.get("system"),
            "turns": sess.get("turns"),
            "targs": targs,
            "t": getattr(p, "temperature", 0),
            "s": getattr(p, "seed", None),
            "tp": getattr(p, "top_p", None),
            "tk": getattr(p, "top_k", None),
            "mp": getattr(p, "min_p", None),
            "mt": max_new_tokens,
            "lb": sorted((str(k), float(v)) for k, v in logit_bias.items()) if logit_bias else None,
            "rp": rp,
            "fb": empty_assistant_fallback,
        }
        if lora_hash is not None:
            s_payload["lp"] = lora_hash
        if partial_tag is not None:
            s_payload["tag"] = partial_tag
        session_keys.append(
            hashlib.sha256(json.dumps(s_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:20]
        )

    engine = llm.llm_engine
    histories: list[list[dict[str, str]]] = []
    results: list[list[dict]] = [[] for _ in sessions]
    turn_idx: list[int] = [0] * len(sessions)
    active: dict[str, tuple[int, str, loops.LoopWatch]] = {}
    mt_enq_ts: dict[str, float] = {}
    mt_lats: list[float] = []
    mt_fins: list[float] = []
    mt_toks: list[int] = []
    mt_loops = 0
    mt_len_hits = 0

    def _enqueue_turn(s_idx: int) -> None:
        sess = sessions[s_idx]
        t = turn_idx[s_idx]
        if t >= len(sess["turns"]):
            return
        histories[s_idx].append({"role": "user", "content": sess["turns"][t]})
        prompt = chat_prompts(tokenizer, [list(histories[s_idx])], system=None, template_args=targs)[0]
        eff_prompt = (prompt + rp) if rp else prompt
        p = copy.copy(base_params[s_idx])
        p.output_kind = RequestOutputKind.DELTA
        req_id = str(next(_VLLM_REQ_COUNTER))
        if mt_lora_req is not None:
            engine.add_request(req_id, _vllm_prompt_request(tokenizer, eff_prompt), p, lora_request=mt_lora_req)
        else:
            engine.add_request(req_id, _vllm_prompt_request(tokenizer, eff_prompt), p)
        active[req_id] = (s_idx, prompt, loops.LoopWatch())
        mt_enq_ts[req_id] = time.monotonic()

    total_turns = sum(len(s["turns"]) for s in sessions)
    t0 = time.monotonic()
    done, heartbeat, out_tokens = 0, t0, 0
    resumed_sessions = 0
    partial_fh = None
    try:
        for s_idx, sess in enumerate(sessions):
            sys_msg = sess.get("system")
            histories.append([{"role": "system", "content": sys_msg}] if sys_msg else [])
            hit = cached_sessions.get(s_idx)
            if (
                hit is not None
                and hit[0] == session_keys[s_idx]
                and isinstance(hit[1], list)
                and len(hit[1]) == len(sess.get("turns") or ())
            ):
                results[s_idx] = hit[1]
                turn_idx[s_idx] = len(sess.get("turns") or ())
                done += len(hit[1])
                resumed_sessions += 1
            else:
                _enqueue_turn(s_idx)

        if resumed_sessions:
            print(
                f"[vllm] resumed {resumed_sessions}/{len(sessions)} cached multiturn sessions",
                flush=True,
            )
        if partial_path is not None and active:
            partial_fh = _open_partial_append(partial_path)

        _touch_worker_heartbeat(force=True)
        progress_hb = t0
        while active and engine.has_unfinished_requests():
            now = time.monotonic()
            if now - heartbeat >= 120:
                heartbeat = now
                progress_hb = now
                running = [len(w.tokens) for _, _, w in active.values()]
                longest = max(running, default=0)
                print(
                    _format_gen_progress(
                        done, total_turns, now - t0, out_tokens, longest, unit="turn",
                    ),
                    flush=True,
                )
                _emit_gen_progress(done, total_turns, now - t0, out_tokens, longest)
            elif now - progress_hb >= 30:
                progress_hb = now
                running = [len(w.tokens) for _, _, w in active.values()]
                _emit_gen_progress(done, total_turns, now - t0, out_tokens, max(running, default=0))
            finished_step: list[tuple[int, str, list[int], str, bool]] = []
            step_outs = engine.step()
            _touch_worker_heartbeat()
            for out in step_outs:
                entry = active.get(out.request_id)
                if entry is None:
                    continue
                s_idx, prompt, watch = entry
                raw_ids = out.outputs[0].token_ids if out.outputs else ()
                if raw_ids:
                    out_tokens += len(raw_ids)
                looped = watch.extend(raw_ids) if raw_ids else (watch.stop is not None)
                if out.finished:
                    fin = out.outputs[0].finish_reason
                elif looped:
                    engine.abort_request([out.request_id])
                    fin = "loop"
                else:
                    continue
                del active[out.request_id]
                watch.release()
                _t_done = time.monotonic()
                _t_enq = mt_enq_ts.pop(out.request_id, t0)
                mt_lats.append(max(0.0, _t_done - _t_enq))
                mt_fins.append(max(0.0, _t_done - t0))
                mt_toks.append(len(watch.tokens))
                if rp_ids:
                    ids = rp_ids + watch.tokens
                    stop, degenerate = loops.stop_point(ids)
                else:
                    ids = watch.tokens
                    stop, degenerate = watch.stop, watch.degenerate
                if stop is not None:
                    mt_loops += 1
                    finished_step.append((s_idx, prompt, ids[:stop], "loop", degenerate))
                else:
                    if fin == "length":
                        mt_len_hits += 1
                    finished_step.append((s_idx, prompt, ids, "length" if fin == "length" else "stop", False))
            if finished_step:
                decoded_step = _batch_decode(tokenizer, [e[2] for e in finished_step])
                for (s_idx, prompt, sliced_ids, fin, deg), dec in zip(finished_step, decoded_step):
                    row = _row(tokenizer, special, prompt, sliced_ids, fin, deg, spec=think_spec, decoded=dec)
                    results[s_idx].append(row)
                    asst_txt = (row.get("response") or "").strip() or empty_assistant_fallback
                    histories[s_idx].append({"role": "assistant", "content": asst_txt})
                    turn_idx[s_idx] += 1
                    done += 1
                    if turn_idx[s_idx] >= len(sessions[s_idx]["turns"]):
                        if partial_fh is not None:
                            partial_fh.write(json.dumps({
                                "i": s_idx, "key": session_keys[s_idx], "rows": results[s_idx],
                            }) + "\n")
                            partial_fh.flush()
                    else:
                        _enqueue_turn(s_idx)
                    if done % 32 == 0 or done == total_turns:
                        now = time.monotonic()
                        heartbeat = now
                        running = [len(w.tokens) for _, _, w in active.values()]
                        print(
                            _format_gen_progress(
                                done, total_turns, now - t0, out_tokens, max(running, default=0), unit="turn",
                            ),
                            flush=True,
                        )
    except Exception:
        if active:
            try:
                engine.abort_request(list(active))
            except Exception:  # noqa: BLE001
                pass
        raise
    finally:
        if partial_fh is not None:
            try:
                partial_fh.close()
            except OSError:
                pass
        if mt_fins:
            _timing.record_vllm_gen(
                "multiturn",
                n_total=total_turns,
                n_resumed=total_turns - len(mt_fins),
                n_generated=len(mt_fins),
                elapsed_s=time.monotonic() - t0,
                out_tokens=out_tokens,
                loops=mt_loops,
                length_hits=mt_len_hits,
                lora_adapters=1 if lora_path else 0,
                latencies_s=mt_lats,
                finish_offsets_s=mt_fins,
                token_counts=mt_toks,
            )
    return results


def _run_vllm_unified_on_llm(
    llm,
    tokenizer,
    special: frozenset[str],
    spec: dict,
) -> tuple[list[list[dict]], list[list[list[dict]]]]:
    """Run single-turn `jobs` and multi-turn `multiturn_groups` on one live vLLM engine
    using a paced client-side admission window so multi-turn follow-up turns admit ahead of
    queued single-turn prompts (avoiding vLLM FCFS starvation without preemption policy changes)."""
    from vllm.sampling_params import RequestOutputKind

    jobs: list[dict] = spec.get("jobs") or []
    mt_groups: list[dict] = spec.get("multiturn_groups") or []
    if not mt_groups or all(not g.get("sessions") for g in mt_groups):
        return _run_vllm_jobs_on_llm(llm, tokenizer, special, jobs), [[] for _ in mt_groups]

    think_spec = reply_spec(tokenizer)
    engine = llm.llm_engine

    # 1. Prepare single-turn jobs (LPT-ordered, preserving exact indices, seeds, & partial keys).
    job_results: list[list[dict | None]] = [[None] * len(j.get("texts") or ()) for j in jobs]
    lora_group = {lp: i for i, lp in enumerate(dict.fromkeys(j.get("lora_path") for j in jobs))}
    job_order = sorted(
        range(len(jobs)),
        key=lambda idx: (lora_group[jobs[idx].get("lora_path")], _job_lpt_rank(jobs[idx]), idx),
    )
    st_queue_items: list[tuple[int, int, str, str, list[int], Path | None, object, object, str | None]] = []
    st_resumed = 0
    st_total = 0
    for orig_idx in job_order:
        job = jobs[orig_idx]
        texts = job.get("texts") or []
        if not texts:
            continue
        st_total += len(texts)
        images = None
        image_shas: list[str | None] = [None] * len(texts)
        image_files = job.get("image_files")
        if image_files is not None:
            from PIL import Image

            images = [Image.open(f).convert("RGB") for f in image_files]
            image_shas = [hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16] for f in image_files]
        targs = job.get("template_args")
        prompts = chat_prompts(
            tokenizer, texts, resolve_system(job.get("system", UNSET_SYSTEM)), targs,
            images, job.get("tools_per_text"),
        )
        rp = reply_prefix(tokenizer, targs) if job.get("force_reply_prefix") else ""
        rp_ids = tokenizer.encode(rp, add_special_tokens=False) if rp else []
        eff_prompts = [p + rp for p in prompts] if rp else prompts
        params = _build_sampling_params(
            len(prompts), job.get("max_new_tokens"), job.get("sampling"), job.get("logit_bias"),
        )
        p_raw = job.get("partial")
        partial_path = Path(p_raw) if p_raw else None
        partial_tag = job.get("partial_tag")
        cached = _load_partial_jsonl(partial_path) if partial_path is not None else {}

        uncached_indices: list[int] = []
        uncached_keys: list[str] = []
        for local_i, (prompt, param, img_sha) in enumerate(zip(prompts, params, image_shas)):
            req_key = _vllm_request_key(
                prompt, rp, param, job.get("logit_bias"), job.get("lora_path"), partial_tag, img_sha,
            )
            hit = cached.get(local_i)
            if hit is not None and hit[0] == req_key and isinstance(hit[1], dict):
                job_results[orig_idx][local_i] = hit[1]
                st_resumed += 1
            else:
                uncached_indices.append(local_i)
                uncached_keys.append(req_key)

        if not uncached_indices:
            continue
        if getattr(tokenizer, "requires_prompt_token_ids", False):
            enc_ids = tokenizer([eff_prompts[i] for i in uncached_indices], add_special_tokens=False)["input_ids"]
            requests = (
                [{"prompt_token_ids": ids, "multi_modal_data": {"image": images[i]}} for ids, i in zip(enc_ids, uncached_indices)]
                if images is not None
                else [{"prompt_token_ids": ids} for ids in enc_ids]
            )
        else:
            requests = (
                [_vllm_prompt_request(tokenizer, eff_prompts[i], images[i]) for i in uncached_indices]
                if images is not None
                else [_vllm_prompt_request(tokenizer, eff_prompts[i]) for i in uncached_indices]
            )
        for req_obj, local_i, req_key in zip(requests, uncached_indices, uncached_keys):
            st_queue_items.append((
                orig_idx, local_i, req_key, prompts[local_i], rp_ids, partial_path,
                req_obj, params[local_i], job.get("lora_path"),
            ))

    st_lora_requests = _resolve_lora_requests([item[8] for item in st_queue_items]) if st_queue_items else None
    st_queue = deque(
        (item[0], item[1], item[2], item[3], item[4], item[5], item[6], item[7],
         st_lora_requests[idx] if st_lora_requests is not None else None)
        for idx, item in enumerate(st_queue_items)
    )

    # 2. Prepare multi-turn session groups (preserving exact per-group keys, fallbacks, & targs).
    mt_results: list[list[list[dict]]] = []
    mt_states: list[dict] = []
    mt_uncached: list[tuple[int, int, int]] = []  # (n_turns, g_idx, s_idx)
    mt_resumed = 0
    mt_total_turns = 0
    mt_done_turns = 0

    for g_idx, grp in enumerate(mt_groups):
        sessions = grp.get("sessions") or []
        g_targs = grp.get("template_args")
        g_max_new = grp.get("max_new_tokens")
        g_sampling = grp.get("sampling")
        g_logit_bias = grp.get("logit_bias")
        g_rp = reply_prefix(tokenizer, g_targs) if grp.get("force_reply_prefix") else ""
        g_rp_ids = tokenizer.encode(g_rp, add_special_tokens=False) if g_rp else []
        g_fb = str(grp.get("empty_assistant_fallback") or "")
        g_partial_raw = grp.get("partial")
        g_partial_tag = grp.get("partial_tag")
        g_lora_path = grp.get("lora_path")
        g_lora_hash = _lora_content_hash(g_lora_path)
        g_lora_reqs = _resolve_lora_requests([g_lora_path]) if g_lora_path else None
        g_lora_req = g_lora_reqs[0] if g_lora_reqs else None
        g_partial_path = Path(g_partial_raw) if g_partial_raw else None
        g_cached = _load_partial_jsonl(g_partial_path) if g_partial_path is not None else {}
        g_params = _build_sampling_params(len(sessions), g_max_new, g_sampling, g_logit_bias) if sessions else []

        g_results: list[list[dict]] = [[] for _ in sessions]
        g_histories: list[list[dict[str, str]]] = []
        g_turn_idx: list[int] = [0] * len(sessions)
        g_keys: list[str] = []

        for s_idx, sess in enumerate(sessions):
            turns = sess.get("turns") or []
            mt_total_turns += len(turns)
            p = g_params[s_idx]
            s_payload = {
                "sys": sess.get("system"),
                "turns": turns,
                "targs": g_targs,
                "t": getattr(p, "temperature", 0),
                "s": getattr(p, "seed", None),
                "tp": getattr(p, "top_p", None),
                "tk": getattr(p, "top_k", None),
                "mp": getattr(p, "min_p", None),
                "mt": g_max_new,
                "lb": sorted((str(k), float(v)) for k, v in g_logit_bias.items()) if g_logit_bias else None,
                "rp": g_rp,
                "fb": g_fb,
            }
            if g_lora_hash is not None:
                s_payload["lp"] = g_lora_hash
            if g_partial_tag is not None:
                s_payload["tag"] = g_partial_tag
            s_key = hashlib.sha256(
                json.dumps(s_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()[:20]
            g_keys.append(s_key)
            sys_msg = sess.get("system")
            g_histories.append([{"role": "system", "content": sys_msg}] if sys_msg else [])
            hit = g_cached.get(s_idx)
            if (
                hit is not None
                and hit[0] == s_key
                and isinstance(hit[1], list)
                and len(hit[1]) == len(turns)
            ):
                g_results[s_idx] = hit[1]
                g_turn_idx[s_idx] = len(turns)
                mt_done_turns += len(turns)
                mt_resumed += 1
            elif turns:
                mt_uncached.append((len(turns), g_idx, s_idx))

        mt_results.append(g_results)
        mt_states.append({
            "sessions": sessions,
            "targs": g_targs,
            "rp": g_rp,
            "rp_ids": g_rp_ids,
            "fb": g_fb,
            "partial_path": g_partial_path,
            "params": g_params,
            "keys": g_keys,
            "histories": g_histories,
            "turn_idx": g_turn_idx,
            "lora_req": g_lora_req,
        })

    if st_resumed or mt_resumed:
        print(
            f"[vllm] unified resume: {st_resumed}/{st_total} single-turn + {mt_resumed} multiturn sessions cached; "
            f"generating {len(st_queue)} single-turn + {len(mt_uncached)} multiturn sessions",
            flush=True,
        )

    if not st_queue and not mt_uncached:
        return [[r for r in res if r is not None] for res in job_results], mt_results

    all_active_lora_reqs = [
        *(st_lora_requests or ()),
        *(st["lora_req"] for st in mt_states if st["lora_req"] is not None),
    ]
    _verify_lora_requests_active(llm, tokenizer, all_active_lora_reqs)

    # Sort multi-turn sessions descending by turn count (LPT: 6-turn voice before 2-turn sycophancy).
    mt_uncached.sort(key=lambda item: (-item[0], item[1], item[2]))
    mt_turn0_queue = deque((g_idx, s_idx) for _, g_idx, s_idx in mt_uncached)

    # Paced window: keep vLLM's batch full (+32 buffer) without dumping thousands of FCFS
    # single-turn prompts ahead of multi-turn follow-up turns.
    sched_max = getattr(
        getattr(getattr(engine, "vllm_config", None), "scheduler_config", None),
        "max_num_seqs",
        None,
    )
    in_flight_limit = max(16, int(sched_max or 128) + 32)

    active_st: dict[str, tuple[int, int, str, str, list[int], Path | None, loops.LoopWatch]] = {}
    active_mt: dict[str, tuple[int, int, str, loops.LoopWatch]] = {}

    partial_fhs: dict[Path, object] = {}
    st_flush_buf: list[tuple[int, int, str, str, list[int], str, bool, Path | None]] = []
    last_flush = [time.monotonic()]

    def _get_fh(p: Path):
        fh = partial_fhs.get(p)
        if fh is None:
            fh = _open_partial_append(p)
            partial_fhs[p] = fh
        return fh

    def _flush_st_buf() -> None:
        if not st_flush_buf:
            return
        batch = list(st_flush_buf)
        st_flush_buf.clear()
        decoded = _batch_decode(tokenizer, [e[4] for e in batch])
        touched: set[Path] = set()
        for (orig_idx, local_i, req_key, prompt, sliced_ids, fin, deg, p_path), dec in zip(batch, decoded):
            row = _row(tokenizer, special, prompt, sliced_ids, fin, deg, spec=think_spec, decoded=dec)
            job_results[orig_idx][local_i] = row
            if p_path is not None and fin != "prompt_too_long":
                fh = _get_fh(p_path)
                fh.write(json.dumps({"i": local_i, "key": req_key, "row": row}) + "\n")
                touched.add(p_path)
        for p_path in touched:
            partial_fhs[p_path].flush()
        last_flush[0] = time.monotonic()

    def _enqueue_mt_turn(g_idx: int, s_idx: int) -> None:
        st = mt_states[g_idx]
        t = st["turn_idx"][s_idx]
        turns = st["sessions"][s_idx]["turns"]
        if t >= len(turns):
            return
        st["histories"][s_idx].append({"role": "user", "content": turns[t]})
        prompt = chat_prompts(tokenizer, [list(st["histories"][s_idx])], system=None, template_args=st["targs"])[0]
        eff_prompt = (prompt + st["rp"]) if st["rp"] else prompt
        p = copy.copy(st["params"][s_idx])
        p.output_kind = RequestOutputKind.DELTA
        req_id = str(next(_VLLM_REQ_COUNTER))
        lr = st.get("lora_req")
        if lr is not None:
            engine.add_request(req_id, _vllm_prompt_request(tokenizer, eff_prompt), p, lora_request=lr)
        else:
            engine.add_request(req_id, _vllm_prompt_request(tokenizer, eff_prompt), p)
        active_mt[req_id] = (g_idx, s_idx, prompt, loops.LoopWatch())
        u_enq_ts[req_id] = time.monotonic()

    def _admit_from_queues() -> None:
        while (len(active_mt) + len(active_st)) < in_flight_limit:
            if mt_turn0_queue:
                g_idx, s_idx = mt_turn0_queue.popleft()
                _enqueue_mt_turn(g_idx, s_idx)
            elif st_queue:
                orig_idx, local_i, req_key, prompt, rp_ids, p_path, req_obj, param, lr = st_queue.popleft()
                p = copy.copy(param)
                p.output_kind = RequestOutputKind.DELTA
                req_id = str(next(_VLLM_REQ_COUNTER))
                if lr is not None:
                    engine.add_request(req_id, req_obj, p, lora_request=lr)
                else:
                    engine.add_request(req_id, req_obj, p)
                active_st[req_id] = (orig_idx, local_i, req_key, prompt, rp_ids, p_path, loops.LoopWatch())
                u_enq_ts[req_id] = time.monotonic()
            else:
                break

    total_units = st_total + mt_total_turns
    done_units = st_resumed + mt_done_turns
    t0 = time.monotonic()
    heartbeat, progress_hb, out_tokens = t0, t0, 0
    u_enq_ts: dict[str, float] = {}
    u_lats: list[float] = []
    u_fins: list[float] = []
    u_toks: list[int] = []
    u_loops = 0
    u_len_hits = 0

    try:
        _admit_from_queues()
        _touch_worker_heartbeat(force=True)
        while active_mt or active_st or mt_turn0_queue or st_queue:
            if not active_mt and not active_st:
                _admit_from_queues()
                if not active_mt and not active_st:
                    break
            now = time.monotonic()
            if now - heartbeat >= 120:
                heartbeat = now
                progress_hb = now
                running = [len(w.tokens) for *_, w in active_st.values()] + [len(w.tokens) for *_, w in active_mt.values()]
                longest = max(running, default=0)
                print(
                    _format_gen_progress(done_units, total_units, now - t0, out_tokens, longest),
                    flush=True,
                )
                _emit_gen_progress(done_units, total_units, now - t0, out_tokens, longest)
            elif now - progress_hb >= 30:
                progress_hb = now
                running = [len(w.tokens) for *_, w in active_st.values()] + [len(w.tokens) for *_, w in active_mt.values()]
                _emit_gen_progress(done_units, total_units, now - t0, out_tokens, max(running, default=0))

            step_outs = engine.step()
            _touch_worker_heartbeat()
            if not step_outs and (active_mt or active_st) and not engine.has_unfinished_requests():
                raise RuntimeError(
                    f"vLLM engine reported no unfinished requests while "
                    f"{len(active_mt) + len(active_st)} active unified requests remain"
                )
            finished_mt_step: list[tuple[int, int, str, list[int], str, bool]] = []
            progressed = False

            for out in step_outs:
                req_id = out.request_id
                if req_id in active_mt:
                    g_idx, s_idx, prompt, watch = active_mt[req_id]
                    raw_ids = out.outputs[0].token_ids if out.outputs else ()
                    if raw_ids:
                        out_tokens += len(raw_ids)
                    looped = watch.extend(raw_ids) if raw_ids else (watch.stop is not None)
                    if out.finished:
                        fin = out.outputs[0].finish_reason
                    elif looped:
                        engine.abort_request([req_id])
                        fin = "loop"
                    else:
                        continue
                    del active_mt[req_id]
                    watch.release()
                    _t_ud = time.monotonic()
                    u_lats.append(max(0.0, _t_ud - u_enq_ts.pop(req_id, t0)))
                    u_fins.append(max(0.0, _t_ud - t0))
                    u_toks.append(len(watch.tokens))
                    rp_ids = mt_states[g_idx]["rp_ids"]
                    if rp_ids:
                        ids = rp_ids + watch.tokens
                        stop, degenerate = loops.stop_point(ids)
                    else:
                        ids = watch.tokens
                        stop, degenerate = watch.stop, watch.degenerate
                    if stop is not None:
                        u_loops += 1
                        finished_mt_step.append((g_idx, s_idx, prompt, ids[:stop], "loop", degenerate))
                    else:
                        if fin == "length":
                            u_len_hits += 1
                        finished_mt_step.append((g_idx, s_idx, prompt, ids, "length" if fin == "length" else "stop", False))
                    progressed = True
                elif req_id in active_st:
                    orig_idx, local_i, req_key, prompt, rp_ids, p_path, watch = active_st[req_id]
                    raw_ids = out.outputs[0].token_ids if out.outputs else ()
                    if raw_ids:
                        out_tokens += len(raw_ids)
                    looped = watch.extend(raw_ids) if raw_ids else (watch.stop is not None)
                    if out.finished:
                        fin = out.outputs[0].finish_reason
                    elif looped:
                        engine.abort_request([req_id])
                        fin = "loop"
                    else:
                        continue
                    del active_st[req_id]
                    watch.release()
                    _t_ud = time.monotonic()
                    u_lats.append(max(0.0, _t_ud - u_enq_ts.pop(req_id, t0)))
                    u_fins.append(max(0.0, _t_ud - t0))
                    u_toks.append(len(watch.tokens))
                    if rp_ids:
                        ids = rp_ids + watch.tokens
                        stop, degenerate = loops.stop_point(ids)
                    else:
                        ids = watch.tokens
                        stop, degenerate = watch.stop, watch.degenerate
                    if stop is not None:
                        u_loops += 1
                        st_flush_buf.append((orig_idx, local_i, req_key, prompt, ids[:stop], "loop", degenerate, p_path))
                    else:
                        if fin == "length":
                            u_len_hits += 1
                        st_flush_buf.append((orig_idx, local_i, req_key, prompt, ids, "length" if fin == "length" else "stop", False, p_path))
                    done_units += 1
                    progressed = True
                    if len(st_flush_buf) >= 16 or (time.monotonic() - last_flush[0]) >= 30.0:
                        _flush_st_buf()

            if finished_mt_step:
                decoded_mt = _batch_decode(tokenizer, [e[3] for e in finished_mt_step])
                for (g_idx, s_idx, prompt, sliced_ids, fin, deg), dec in zip(finished_mt_step, decoded_mt):
                    st = mt_states[g_idx]
                    row = _row(tokenizer, special, prompt, sliced_ids, fin, deg, spec=think_spec, decoded=dec)
                    mt_results[g_idx][s_idx].append(row)
                    asst_txt = (row.get("response") or "").strip() or st["fb"]
                    st["histories"][s_idx].append({"role": "assistant", "content": asst_txt})
                    st["turn_idx"][s_idx] += 1
                    done_units += 1
                    if st["turn_idx"][s_idx] >= len(st["sessions"][s_idx]["turns"]):
                        p_path = st["partial_path"]
                        if p_path is not None:
                            fh = _get_fh(p_path)
                            fh.write(json.dumps({
                                "i": s_idx, "key": st["keys"][s_idx], "rows": mt_results[g_idx][s_idx],
                            }) + "\n")
                            fh.flush()
                    else:
                        # Admit follow-up turn IMMEDIATELY so multi-turn chains never stall
                        # behind queued single-turn requests!
                        _enqueue_mt_turn(g_idx, s_idx)

            if progressed:
                _admit_from_queues()
                if done_units % 64 == 0 or done_units == total_units:
                    now = time.monotonic()
                    heartbeat = now
                    progress_hb = now
                    running = [len(w.tokens) for *_, w in active_st.values()] + [len(w.tokens) for *_, w in active_mt.values()]
                    longest = max(running, default=0)
                    print(
                        _format_gen_progress(done_units, total_units, now - t0, out_tokens, longest),
                        flush=True,
                    )
                    _emit_gen_progress(done_units, total_units, now - t0, out_tokens, longest)
    except Exception:
        live_ids = list(active_mt) + list(active_st)
        if live_ids:
            try:
                engine.abort_request(live_ids)
            except Exception:  # noqa: BLE001
                pass
        raise
    finally:
        try:
            try:
                _flush_st_buf()
            finally:
                for fh in partial_fhs.values():
                    try:
                        fh.close()
                    except OSError:
                        pass
                partial_fhs.clear()
        finally:
            if u_fins:
                _timing.record_vllm_gen(
                    "unified",
                    n_total=total_units,
                    n_resumed=total_units - len(u_fins),
                    n_generated=len(u_fins),
                    elapsed_s=time.monotonic() - t0,
                    out_tokens=out_tokens,
                    loops=u_loops,
                    length_hits=u_len_hits,
                    lora_adapters=len({lr.lora_path for lr in all_active_lora_reqs if getattr(lr, "lora_path", None)}),
                    latencies_s=u_lats,
                    finish_offsets_s=u_fins,
                    token_counts=u_toks,
                )
    return [[r for r in res if r is not None] for res in job_results], mt_results


def _generate_vllm(model_path: str, texts: list[str], system: str | None, max_new_tokens: int | None,
                   tokenizer_path: str | None, template_args: dict | None, gpu_memory_utilization: float,
                   image_files: list[str] | None = None, gpus: int = 1,
                   tools_per_text: list | None = None, speculative_config: dict | None = None,
                   sampling: dict | None = None, logit_bias: dict[int | str, float] | None = None,
                   force_reply_prefix: bool = False) -> list[dict]:
    llm, tokenizer, special = _build_vllm_engine(
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        max_new_tokens=max_new_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
        images=1 if image_files is not None else 0,
        gpus=gpus,
        speculative_config=speculative_config,
    )
    return _run_vllm_jobs_on_llm(llm, tokenizer, special, [{
        "texts": texts,
        "system": system,
        "max_new_tokens": max_new_tokens,
        "template_args": template_args,
        "image_files": image_files,
        "tools_per_text": tools_per_text,
        "sampling": sampling,
        "logit_bias": logit_bias,
        "force_reply_prefix": force_reply_prefix,
    }])[0]


_VLLM_REQ_COUNTER = itertools.count()


def _format_gen_progress(
    done: int,
    total: int,
    elapsed_s: float,
    out_tokens: int,
    longest_active: int,
    *,
    unit: str = "req",
    tail_factor: float = 1.20,
) -> str:
    """Format a single-line generation progress update with rate, output tok/s, and tail-adjusted ETA."""
    el = max(0.0, float(elapsed_s))
    pct = 100.0 * done / max(1, total)
    el_s = f"{el:.0f}s" if el < 60.0 else f"{el / 60.0:.1f}m"
    req_rate = done / max(1e-6, el)
    tok_rate = out_tokens / max(1e-6, el)
    if done >= total:
        return f"  generated {done}/{total} (100%) | {el_s} | {req_rate:.2f} {unit}/s, {tok_rate:.0f} tok/s"
    if done >= 4 and el >= 1.0:
        rem_s = ((total - done) / max(1e-6, req_rate)) * tail_factor
        eta_s = f"~{rem_s:.0f}s" if rem_s < 60.0 else f"~{rem_s / 60.0:.1f}m"
    else:
        eta_s = "~?"
    return (
        f"  generated {done}/{total} ({pct:.0f}%) | {el_s} | "
        f"{req_rate:.2f} {unit}/s, {tok_rate:.0f} tok/s | "
        f"longest_active={longest_active}t | eta {eta_s}"
    )


def _emit_gen_progress(
    done: int,
    total: int,
    elapsed_s: float,
    out_tokens: int,
    longest_active: int,
    *,
    tail_factor: float = 1.20,
) -> None:
    el = max(1e-6, float(elapsed_s))
    pct = round(100.0 * done / max(1, total), 1)
    req_rate = done / el
    tok_rate = out_tokens / el
    rem_s: float | None = None
    if done >= total:
        rem_s = 0.0
    elif done >= 4 and el >= 1.0:
        rem_s = ((total - done) / max(1e-6, req_rate)) * tail_factor
    _timing.emit_paseo_progress(
        detail=f"vLLM {done}/{total} ({tok_rate:.0f} tok/s, max={longest_active}t)",
        progress=pct,
        eta_seconds=rem_s,
        metrics={"done": f"{done}/{total}", "tok_s": int(round(tok_rate))},
    )


def _norm_finish(fin: str | None) -> str:
    if fin in ("length", "prompt_too_long"):
        return fin
    return "stop"


def _is_prompt_too_long_err(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        s in msg
        for s in (
            "maximum context length",
            "maximum model length",
            "max seq len",
            "max_seq_len",
            "longer than the maximum",
            "max_model_len",
            "max_prompt_len",
        )
    )


def _generate_stopping_loops_with_watches(
    llm, requests: list, params: list, lora_requests: list | None = None, on_finish=None,
) -> tuple[list[list[int]], list[str | None], list[tuple[int | None, bool]]]:
    """llm.generate(), feeding every request's tokens through `LoopWatch` (including final
    step tokens when `out.finished` is True) and aborting any looping request early.
    Returns `(tokens, finish_reasons, [(watch.stop, watch.degenerate), ...])`."""
    from vllm.sampling_params import RequestOutputKind

    engine = llm.llm_engine
    max_ctx = getattr(getattr(engine, "model_config", None), "max_model_len", None)
    finish: list[str | None] = [None] * len(requests)
    watches = [loops.LoopWatch() for _ in requests]
    req_to_idx: dict[str, int] = {}
    added_ids: list[str] = []
    done = 0

    def _mark_prompt_too_long(idx: int, detail: str) -> None:
        nonlocal done
        print(
            f"[vllm] prompt {idx} {detail}; marking prompt_too_long (no truncation)",
            flush=True,
        )
        finish[idx] = "prompt_too_long"
        watches[idx].release()
        if on_finish is not None:
            on_finish(idx, [], "prompt_too_long", None, False)
        done += 1

    has_max_ctx = isinstance(max_ctx, int) and max_ctx > 0
    try:
        for i, (request, p) in enumerate(zip(requests, params)):
            if (
                has_max_ctx
                and isinstance(request, dict)
                and isinstance(request.get("prompt_token_ids"), (list, tuple))
                and len(request["prompt_token_ids"]) >= max_ctx
            ):
                _mark_prompt_too_long(i, f"length ({len(request['prompt_token_ids'])}t) >= max_model_len ({max_ctx}t)")
                continue
            p.output_kind = RequestOutputKind.DELTA
            req_id = str(next(_VLLM_REQ_COUNTER))
            lr = lora_requests[i] if lora_requests is not None else None
            try:
                if lr is not None:
                    engine.add_request(req_id, request, p, lora_request=lr)
                else:
                    engine.add_request(req_id, request, p)
            except Exception as exc:  # noqa: BLE001 - vLLM 0.36+ raises VLLMValidationError(Exception)
                if has_max_ctx and _is_prompt_too_long_err(exc):
                    _mark_prompt_too_long(i, f"exceeded engine context ({exc})")
                    continue
                raise
            req_to_idx[req_id] = i
            added_ids.append(req_id)
    except Exception:
        if added_ids:
            try:
                engine.abort_request(added_ids)
            except Exception:  # noqa: BLE001 - preserve the original add_request error
                pass
        raise

    t0 = time.monotonic()
    heartbeat, progress_hb, out_tokens = t0, t0, 0
    _touch_worker_heartbeat(force=True)
    while engine.has_unfinished_requests():
        now = time.monotonic()
        if now - heartbeat >= 120:  # 2-min heartbeat with live tok/s & right-tail ETA
            heartbeat = now
            progress_hb = now
            running = [len(w.tokens) for w, f in zip(watches, finish) if f is None]
            longest = max(running, default=0)
            print(
                _format_gen_progress(done, len(requests), now - t0, out_tokens, longest),
                flush=True,
            )
            _emit_gen_progress(done, len(requests), now - t0, out_tokens, longest)
        elif now - progress_hb >= 30:  # 30s Paseo progress refresh so dashboard never goes stale
            progress_hb = now
            running = [len(w.tokens) for w, f in zip(watches, finish) if f is None]
            _emit_gen_progress(done, len(requests), now - t0, out_tokens, max(running, default=0))
        step_outs = engine.step()
        _touch_worker_heartbeat()
        for out in step_outs:
            i = req_to_idx.get(out.request_id)
            if i is None or finish[i] is not None:
                continue  # unknown or aborted for looping
            raw_ids = out.outputs[0].token_ids if out.outputs else ()
            if raw_ids:
                out_tokens += len(raw_ids)
            looped = watches[i].extend(raw_ids) if raw_ids else (watches[i].stop is not None)
            if out.finished:
                finish[i] = out.outputs[0].finish_reason
            elif looped:
                engine.abort_request([out.request_id])
                finish[i] = "loop"
            else:
                continue
            watches[i].release()
            if on_finish is not None:
                on_finish(i, watches[i].tokens, finish[i], watches[i].stop, watches[i].degenerate)
            done += 1
            if done % 64 == 0 or done == len(requests):
                now = time.monotonic()
                heartbeat = now
                progress_hb = now
                running = [len(w.tokens) for w, f in zip(watches, finish) if f is None]
                longest = max(running, default=0)
                print(
                    _format_gen_progress(done, len(requests), now - t0, out_tokens, longest),
                    flush=True,
                )
                _emit_gen_progress(done, len(requests), now - t0, out_tokens, longest)
    return [w.tokens for w in watches], finish, [(w.stop, w.degenerate) for w in watches]


def _generate_stopping_loops(llm, requests: list, params: list) -> tuple[list[list[int]], list[str | None]]:
    """llm.generate(), but each request's tokens go through the loop rule as they come and a
    request that loops is aborted there, instead of generating to its length limit (with no
    cap, the model's context). Returns each request's tokens and finish reason."""
    tokens, finish, _ = _generate_stopping_loops_with_watches(llm, requests, params)
    return tokens, finish



def _vllm_worker_main(init_spec_path: str, reply_fd: int | None = None) -> None:
    def _on_term(_signum, _frame):
        raise SystemExit(143)

    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, _on_term)
        except (ValueError, OSError):
            pass

    if reply_fd is not None:
        proto_out = os.fdopen(reply_fd, "w", encoding="utf-8", buffering=1)
    else:
        saved_fd = os.dup(1)
        os.dup2(2, 1)
        proto_out = os.fdopen(saved_fd, "w", encoding="utf-8", buffering=1)

    def send(payload: dict) -> None:
        proto_out.write(json.dumps(payload) + "\n")
        proto_out.flush()

    global _WORKER_HEARTBEAT_PATH
    llm = None
    try:
        init_spec = json.loads(Path(init_spec_path).read_text())
        hb_raw = init_spec.pop("heartbeat_path", None)
        _WORKER_HEARTBEAT_PATH = Path(hb_raw) if hb_raw else None
        llm, tokenizer, special = _build_vllm_engine(**init_spec)
        _touch_worker_heartbeat(force=True)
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
                worker_hwm = None
                with _timing.apply_progress_context(msg.get("progress_ctx")):
                    if msg.get("cmd") == "multiturn":
                        result = _run_vllm_multiturn_on_llm(llm, tokenizer, special, spec)
                    elif msg.get("cmd") == "unified":
                        result = _run_vllm_unified_on_llm(llm, tokenizer, special, spec)
                    else:
                        result = _run_vllm_jobs_on_llm(llm, tokenizer, special, spec["jobs"])
                    worker_hwm = _timing.current_hwm()
                _write_ipc(Path(msg["out"]), result)
                send({"ok": True, "progress_hwm": worker_hwm})
            except Exception:  # noqa: BLE001
                send({"ok": False, "error": traceback.format_exc()})
    finally:
        del llm
        proto_out.close()

