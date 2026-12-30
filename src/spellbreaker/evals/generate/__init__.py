# SPDX-License-Identifier: MIT
"""Generation backends and prompt templating for `spellbreaker.evals`.

Submodules:
  - `templating.py`: prompt formatting, model/config inspection, sampling, IPC
  - `hf.py`:         in-process Hugging Face `transformers` backend & session
  - `vllm.py`:       persistent vLLM subprocess session, batched jobs, loop-stopping
  - `sglang.py`:     persistent SGLang subprocess session and loop-stopping
  - `openai.py`:     OpenAI-compatible streaming client and HTTP connection pool
"""

from __future__ import annotations

import shutil as shutil
import subprocess as subprocess
from typing import Any

from transformers import (
    AutoConfig as AutoConfig,
    AutoModelForCausalLM as AutoModelForCausalLM,
    AutoModelForImageTextToText as AutoModelForImageTextToText,
    AutoTokenizer as AutoTokenizer,
)

from .. import loops as loops, thinking as thinking

from .hf import (
    _ACTIVE_HF_SESSIONS as _ACTIVE_HF_SESSIONS,
    HFSession as HFSession,
    _find_active_hf_session as _find_active_hf_session,
    _hf_session_matches as _hf_session_matches,
    generate_hf as generate_hf,
    hf_session as hf_session,
)
from .openai import (
    _HTTP_POOL as _HTTP_POOL,
    _HTTP_POOL_LOCK as _HTTP_POOL_LOCK,
    _ORIG_URLOPEN as _ORIG_URLOPEN,
    _STREAM_WATCH_CHARS as _STREAM_WATCH_CHARS,
    _Urllib3Read1Raw as _Urllib3Read1Raw,
    _data_url as _data_url,
    _http_pool as _http_pool,
    _is_local_non_proxy_url as _is_local_non_proxy_url,
    _streamed_row as _streamed_row,
    generate_openai as generate_openai,
    http_json as http_json,
)
from .sglang import (
    _ACTIVE_SGLANG_SESSIONS as _ACTIVE_SGLANG_SESSIONS,
    SGLangSession as SGLangSession,
    _build_sglang_engine as _build_sglang_engine,
    _find_active_sglang_session as _find_active_sglang_session,
    _generate_sglang as _generate_sglang,
    _run_sglang_on_engine as _run_sglang_on_engine,
    _sglang_session_matches as _sglang_session_matches,
    _sglang_worker_main as _sglang_worker_main,
    generate_sglang as generate_sglang,
    sglang_session as sglang_session,
)
from .templating import (
    AUTO_SPECULATIVE as AUTO_SPECULATIVE,
    UNSET_SYSTEM as UNSET_SYSTEM,
    _SESSION_LOCK as _SESSION_LOCK,
    _SYSTEM_ROLE_SUPPORTED as _SYSTEM_ROLE_SUPPORTED,
    _batch_decode as _batch_decode,
    _batch_encode as _batch_encode,
    _causal_lm_weights_compatible as _causal_lm_weights_compatible,
    _fold_system_messages as _fold_system_messages,
    _gpu_compute_capability as _gpu_compute_capability,
    _gpu_memory_gib as _gpu_memory_gib,
    _ipc_temp_dir as _ipc_temp_dir,
    _norm_session_path as _norm_session_path,
    _read_ipc as _read_ipc,
    _row as _row,
    _run_async as _run_async,
    _write_ipc as _write_ipc,
    chat_prompts as chat_prompts,
    context_length as context_length,
    default_system as default_system,
    load_model as load_model,
    load_tokenizer as load_tokenizer,
    model_card_speculative_config as model_card_speculative_config,
    model_config as model_config,
    multimodal as multimodal,
    openai_base_url as openai_base_url,
    reply_prefix as reply_prefix,
    reply_spec as reply_spec,
    resolve_sampling as resolve_sampling,
    resolve_speculative_config as resolve_speculative_config,
    resolve_system as resolve_system,
    resolve_vllm_gpu_memory_utilization as resolve_vllm_gpu_memory_utilization,
    specials as specials,
    to_pil as to_pil,
    vllm_context as vllm_context,
    vllm_engine_args as vllm_engine_args,
)
from .vllm import (
    _ACTIVE_VLLM_SESSIONS as _ACTIVE_VLLM_SESSIONS,
    VLLMSession as VLLMSession,
    _build_sampling_params as _build_sampling_params,
    _build_vllm_engine as _build_vllm_engine,
    _find_active_session as _find_active_session,
    _generate_stopping_loops as _generate_stopping_loops,
    _generate_stopping_loops_with_watches as _generate_stopping_loops_with_watches,
    _generate_vllm as _generate_vllm,
    _run_vllm_jobs_on_llm as _run_vllm_jobs_on_llm,
    _run_vllm_multiturn_on_llm as _run_vllm_multiturn_on_llm,
    _run_vllm_unified_on_llm as _run_vllm_unified_on_llm,
    _session_matches as _session_matches,
    _vllm_worker_main as _vllm_worker_main,
    generate_vllm as generate_vllm,
    generate_vllm_jobs as generate_vllm_jobs,
    generate_vllm_unified as generate_vllm_unified,
    judge_spec_kwarg as judge_spec_kwarg,
    generate_vllm_multiturn as generate_vllm_multiturn,
    vllm_session as vllm_session,
)

_ORIG_GENERATE_VLLM = generate_vllm
_ORIG_GENERATE_VLLM_MULTITURN = generate_vllm_multiturn


def __getattr__(name: str) -> Any:
    if name == "SYSTEM":
        return default_system()
    if name == "OPENAI_BASE_URL":
        return openai_base_url()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def generate_rows(backend: str, model_path: str, texts: list, system: str | None = UNSET_SYSTEM,
                  max_new_tokens: int | None = None, tokenizer_path: str | None = None,
                  template_args: dict | None = None, gpus: int = 1,
                  tools_per_text: list | None = None, sampling: dict | None = None,
                  logit_bias: dict[int | str, float] | None = None,
                  force_reply_prefix: bool = False, draft_model: str | None = None,
                  base_url: str | None = None) -> list[dict]:
    """Unified backend dispatch (`vllm`, `sglang`, `hf`, `openai`)."""
    if backend == "sglang":
        return generate_sglang(
            model_path, texts, system=system, max_new_tokens=max_new_tokens,
            tokenizer_path=tokenizer_path, template_args=template_args, gpus=gpus,
            tools_per_text=tools_per_text, draft_model=draft_model, sampling=sampling,
            logit_bias=logit_bias, force_reply_prefix=force_reply_prefix,
        )
    if backend == "vllm":
        return generate_vllm(
            model_path, texts, system=system, max_new_tokens=max_new_tokens,
            tokenizer_path=tokenizer_path, template_args=template_args, gpus=gpus,
            tools_per_text=tools_per_text, sampling=sampling, logit_bias=logit_bias,
            force_reply_prefix=force_reply_prefix,
        )
    if backend == "openai":
        return generate_openai(
            model_path, texts, system=system, max_new_tokens=max_new_tokens,
            tokenizer_path=tokenizer_path, template_args=template_args,
            base_url=base_url or openai_base_url(), tools_per_text=tools_per_text,
            sampling=sampling,
        )
    return generate_hf(
        model_path, texts, system=system, max_new_tokens=max_new_tokens,
        tokenizer_path=tokenizer_path, template_args=template_args,
        tools_per_text=tools_per_text, sampling=sampling,
    )

