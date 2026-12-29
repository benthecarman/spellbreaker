# SPDX-License-Identifier: MIT
"""HF-compatible tokenizer wrapper for Mistral native `tekken.json` (v15 / NemoChonk) checkpoints.

Mistral 5 (`NemoChonk`) checkpoints ship `params.json` + `tekken.json` without
`config.json` / `tokenizer.json` / `tokenizer_config.json`, so `AutoTokenizer.from_pretrained`
cannot load them directly.

This wrapper exposes the HF tokenizer interface used across `spellbreaker` (`encode`,
`decode`, `batch_decode`, `__call__`, `apply_chat_template`, `convert_tokens_to_ids`,
`all_special_tokens`, `all_special_ids`, `added_tokens_decoder`, `eos_token*`,
`bos_token*`, `pad_token*`, `name_or_path`, `chat_template`):

- Tokenization uses `tiktoken.Encoding` directly over `tekken.json`'s `pattern`,
  `special_tokens`, and base64 `vocab` (100% bit-exact Tekken v15 BPE, zero extra deps).
- `apply_chat_template` delegates to `mistral_common` (`>=2.0.0rc1`) when installed so
  chat encoding matches Mistral's vLLM server byte-for-byte, and falls back to the
  v15 Tekken wire format (`<s>[MODEL_SETTINGS]...[SYSTEM_PROMPT]...[AVAILABLE_TOOLS]...[INST]...[/INST]`)
  on CPU-only environments without `mistral_common`.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any


@dataclass(frozen=True)
class _AddedToken:
    content: str
    special: bool = False
    normalized: bool = False


class _BatchEncoding(dict):
    """Minimal HF `BatchEncoding`-compatible dict supporting attribute access and `.to(device)`."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def to(self, device: Any) -> "_BatchEncoding":
        return _BatchEncoding({k: (v.to(device) if hasattr(v, "to") else v) for k, v in self.items()})


def is_mistral_tekken_dir(path: str | Path | None) -> bool:
    """Whether `path` is a local Mistral-native checkpoint dir with `tekken.json` and no HF tokenizer files."""
    if not path:
        return False
    p = Path(path)
    if not p.is_dir():
        return False
    if not (p / "tekken.json").is_file():
        return False
    return not (p / "tokenizer_config.json").is_file() and not (p / "tokenizer.json").is_file()


can_load = is_mistral_tekken_dir


def load(path: str | Path) -> MistralTekkenTokenizer:
    """`ModelFamily.tokenizer_loader` entry point."""
    return MistralTekkenTokenizer(path)


def _format_v15_messages(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
    add_generation_prompt: bool = True,
) -> str:
    """Render Mistral Tekken v15 wire text matching `mistral_common` (`InstructTokenizerV15`)."""
    parts: list[str] = ["<s>"]

    sys_chunks: list[str] = []
    turns: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "system":
            c = m.get("content", "")
            if isinstance(c, list):
                c = "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            if c:
                sys_chunks.append(str(c))
        else:
            turns.append(m)

    if sys_chunks:
        parts.append(f"[SYSTEM_PROMPT]{''.join(sys_chunks)}[/SYSTEM_PROMPT]")
    if tools:
        parts.append(f"[AVAILABLE_TOOLS]{json.dumps(tools)}[/AVAILABLE_TOOLS]")
    if reasoning_effort is not None:
        settings_payload = json.dumps({"reasoning_effort": reasoning_effort})
        parts.append(f"[MODEL_SETTINGS]{settings_payload}[/MODEL_SETTINGS]")

    last_idx = len(turns) - 1
    for idx, m in enumerate(turns):
        role = m.get("role")
        content = m.get("content", "")
        if isinstance(content, list):
            chunks = []
            for p in content:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "image":
                    chunks.append("[IMG]")
                elif p.get("type") == "text":
                    chunks.append(str(p.get("text", "")))
            content_str = "".join(chunks)
        else:
            content_str = "" if content is None else str(content)

        if role == "user":
            parts.append(f"[INST]{content_str}[/INST]")
        elif role == "assistant":
            close_eos = "" if (idx == last_idx and not add_generation_prompt) else "</s>"
            reasoning = m.get("reasoning_content") or m.get("thinking")
            if reasoning:
                content_str = f"[THINK]{reasoning}[/THINK]{content_str}"
            tool_calls = m.get("tool_calls") or []
            if tool_calls:
                tc_parts = []
                for tc in tool_calls:
                    fn = tc.get("function") if isinstance(tc, dict) else {}
                    name = (fn or {}).get("name", "")
                    raw_args = (fn or {}).get("arguments", "{}")
                    if not isinstance(raw_args, str):
                        raw_args = json.dumps(raw_args)
                    tc_parts.append(f"[TOOL_CALLS]{name}[ARGS]{raw_args}")
                parts.append(content_str + "".join(tc_parts) + close_eos)
            else:
                parts.append(f"{content_str}{close_eos}")
        elif role == "tool":
            parts.append(f"[TOOL_RESULTS]{content_str}[/TOOL_RESULTS]")

    return "".join(parts)


class MistralTekkenTokenizer:
    """HF-compatible wrapper over a local Mistral `tekken.json` tokenizer."""

    requires_prompt_token_ids = True

    def __init__(self, path: str | Path) -> None:
        self.name_or_path = str(path)
        tekken_path = Path(path) / "tekken.json" if Path(path).is_dir() else Path(path)
        self._tekken_path = tekken_path
        data = json.loads(tekken_path.read_text(encoding="utf-8"))
        cfg = data.get("config") or {}
        self._num_special = int(cfg.get("default_num_special_tokens", 1000))
        self._vocab_size = int(cfg.get("default_vocab_size", 262144))
        self._pattern = str(cfg.get("pattern", r"\S+|\s+"))
        self._model_settings_builder = data.get("model_settings_builder") or {}

        special_tokens = data.get("special_tokens") or []
        self._special_id_to_str: dict[int, str] = {}
        self._special_str_to_id: dict[str, int] = {}
        self.added_tokens_decoder: dict[int, _AddedToken] = {}
        self.all_special_tokens: list[str] = []
        self.all_special_ids: list[int] = []

        for entry in special_tokens:
            tid = int(entry["rank"])
            tstr = str(entry["token_str"])
            is_ctrl = bool(entry.get("is_control", True))
            self._special_id_to_str[tid] = tstr
            self._special_str_to_id[tstr] = tid
            self.added_tokens_decoder[tid] = _AddedToken(content=tstr, special=is_ctrl, normalized=False)
            if is_ctrl:
                self.all_special_tokens.append(tstr)
                self.all_special_ids.append(tid)

        self._special_id_set = set(self.all_special_ids)
        self.unk_token = "<unk>"
        self.unk_token_id = self._special_str_to_id.get("<unk>", 0)
        self.bos_token = "<s>"
        self.bos_token_id = self._special_str_to_id.get("<s>", 1)
        self.eos_token = "</s>"
        self.eos_token_id = self._special_str_to_id.get("</s>", 2)
        self.pad_token = "<pad>"
        self.pad_token_id = self._special_str_to_id.get("<pad>", 11)
        self.padding_side = "right"
        self.chat_template = None

        # Build exact tiktoken BPE encoder/decoder over `vocab` (ranks shifted by `_num_special`).
        import tiktoken

        mergeable_ranks: dict[bytes, int] = {}
        self._id_to_bytes: dict[int, bytes] = {}
        for item in data.get("vocab") or []:
            raw = base64.b64decode(item["token_bytes"])
            rank = int(item["rank"])
            mergeable_ranks[raw] = rank
            self._id_to_bytes[rank + self._num_special] = raw
        self._bpe = tiktoken.Encoding(
            name=f"tekken-{tekken_path.parent.name}",
            pat_str=self._pattern,
            mergeable_ranks=mergeable_ranks,
            special_tokens={},
        )
        # Match every named special/control token (longest first) before BPE encoding.
        named_specials = sorted(
            (s for s in self._special_str_to_id if s and not s.startswith("<SPECIAL_")),
            key=len,
            reverse=True,
        )
        self._special_re = re.compile("|".join(re.escape(s) for s in named_specials)) if named_specials else None

        # Optional `mistral_common` backend for exact v15 chat encoding when installed.
        self._mc_tokenizer = None
        try:
            from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

            self._mc_tokenizer = MistralTokenizer.from_file(str(tekken_path))
        except Exception:
            self._mc_tokenizer = None

    def __len__(self) -> int:
        return self._vocab_size

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def convert_tokens_to_ids(self, token: str) -> int:
        if token in self._special_str_to_id:
            return self._special_str_to_id[token]
        raw = token.encode("utf-8")
        try:
            ids = self._bpe.encode(token, disallowed_special=())
            if len(ids) == 1:
                return ids[0] + self._num_special
        except Exception:
            pass
        _ = raw
        return self.unk_token_id

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = [self.bos_token_id] if add_special_tokens else []
        if not text:
            return out
        if self._special_re is None:
            out.extend(t + self._num_special for t in self._bpe.encode(text, disallowed_special=()))
            return out
        pos = 0
        for m in self._special_re.finditer(text):
            if m.start() > pos:
                chunk = text[pos : m.start()]
                out.extend(t + self._num_special for t in self._bpe.encode(chunk, disallowed_special=()))
            out.append(self._special_str_to_id[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(t + self._num_special for t in self._bpe.encode(text[pos:], disallowed_special=()))
        return out

    def _split_decode_runs(
        self, token_ids: list[int] | Any, skip_special_tokens: bool,
    ) -> list[str | list[int]]:
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        parts: list[str | list[int]] = []
        bpe_run: list[int] = []
        n_sp = self._num_special
        sp_map = self._special_id_to_str
        sp_set = self._special_id_set
        id_bytes = self._id_to_bytes
        for tid in token_ids:
            tid = int(tid)
            sp = sp_map.get(tid)
            if sp is not None:
                if bpe_run:
                    parts.append(bpe_run)
                    bpe_run = []
                if not (skip_special_tokens and tid in sp_set):
                    parts.append(sp)
            elif tid in id_bytes:
                bpe_run.append(tid - n_sp)
        if bpe_run:
            parts.append(bpe_run)
        return parts

    def decode(self, token_ids: list[int] | Any, skip_special_tokens: bool = False) -> str:
        parts = self._split_decode_runs(token_ids, skip_special_tokens)
        return "".join(
            p if isinstance(p, str) else self._bpe.decode(p, errors="replace")
            for p in parts
        )

    def batch_decode(self, sequences: list[list[int]], skip_special_tokens: bool = False) -> list[str]:
        if len(sequences) == 0:
            return []
        all_parts = [self._split_decode_runs(seq, skip_special_tokens) for seq in sequences]
        runs = [p for parts in all_parts for p in parts if isinstance(p, list)]
        decoded_runs = iter(self._bpe.decode_batch(runs, errors="replace")) if runs else iter(())
        return [
            "".join(p if isinstance(p, str) else next(decoded_runs) for p in parts)
            for parts in all_parts
        ]

    def _encode_batch(self, texts: list[str], add_special_tokens: bool) -> list[list[int]]:
        n_sp = self._num_special
        if self._special_re is None:
            encoded = self._bpe.encode_batch(texts, disallowed_special=())
            prefix = [self.bos_token_id] if add_special_tokens else []
            return [prefix + [t + n_sp for t in ids] for ids in encoded]
        # Collect all non-special chunks across the batch for one Rust `encode_batch` call.
        plans: list[list[int | None]] = []  # int = special id, None = next BPE chunk
        chunks: list[str] = []
        for text in texts:
            plan: list[int | None] = [self.bos_token_id] if add_special_tokens else []
            if text:
                pos = 0
                for m in self._special_re.finditer(text):
                    if m.start() > pos:
                        chunks.append(text[pos : m.start()])
                        plan.append(None)
                    plan.append(self._special_str_to_id[m.group(0)])
                    pos = m.end()
                if pos < len(text):
                    chunks.append(text[pos:])
                    plan.append(None)
            plans.append(plan)
        chunk_ids = iter(self._bpe.encode_batch(chunks, disallowed_special=())) if chunks else iter(())
        out: list[list[int]] = []
        for plan in plans:
            row: list[int] = []
            for item in plan:
                if item is None:
                    row.extend(t + n_sp for t in next(chunk_ids))
                else:
                    row.append(item)
            out.append(row)
        return out

    def __call__(
        self,
        text: str | list[str],
        *,
        add_special_tokens: bool = True,
        padding: bool = False,
        return_tensors: str | None = None,
        **_kwargs,
    ) -> dict[str, Any]:
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        encoded = (
            [self.encode(texts[0], add_special_tokens=add_special_tokens)]
            if single
            else self._encode_batch(texts, add_special_tokens=add_special_tokens)
        )
        if padding and len(encoded) > 1:
            max_len = max(len(x) for x in encoded)
            if getattr(self, "padding_side", "right") == "left":
                attn = [[0] * (max_len - len(x)) + [1] * len(x) for x in encoded]
                encoded = [[self.pad_token_id] * (max_len - len(x)) + x for x in encoded]
            else:
                attn = [[1] * len(x) + [0] * (max_len - len(x)) for x in encoded]
                encoded = [x + [self.pad_token_id] * (max_len - len(x)) for x in encoded]
        else:
            attn = [[1] * len(x) for x in encoded]
        if return_tensors == "pt":
            import torch

            return _BatchEncoding(
                input_ids=torch.tensor(encoded, dtype=torch.long),
                attention_mask=torch.tensor(attn, dtype=torch.long),
            )
        if single:
            return _BatchEncoding(input_ids=encoded[0], attention_mask=attn[0])
        return _BatchEncoding(input_ids=encoded, attention_mask=attn)

    def _resolve_reasoning_effort(self, kwargs: dict[str, Any]) -> str | None:
        cfg = self._model_settings_builder.get("reasoning_effort") or {}
        valid = [str(v).lower() for v in (cfg.get("values") or ("low", "high", "max"))]
        default = str(cfg.get("default") or (valid[0] if valid else "high")).lower()
        lowest = "low" if "low" in valid else (valid[0] if valid else default)

        eff = kwargs.get("reasoning_effort")
        if eff is not None:
            eff_s = str(eff).lower()
            if eff_s in valid:
                return eff_s
            if eff_s in ("off", "none", "minimal"):
                return lowest
            if eff_s == "medium":
                return "high" if "high" in valid else default
            if eff_s == "xhigh":
                return "max" if "max" in valid else default
            if eff_s == "on":
                return default
            return default
        if kwargs.get("enable_thinking") is False or kwargs.get("thinking") is False:
            return lowest
        if kwargs.get("enable_thinking") is True or kwargs.get("thinking") is True:
            return default
        return default

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        **kwargs,
    ) -> str | list[int]:
        effort = self._resolve_reasoning_effort(kwargs)
        if self._mc_tokenizer is not None:
            try:
                from mistral_common.protocol.instruct.request import ChatCompletionRequest

                mc_kwargs: dict[str, Any] = {}
                if effort is not None:
                    mc_kwargs["reasoning_effort"] = effort
                req = ChatCompletionRequest.from_openai(
                    messages=conversation,
                    tools=tools,
                    continue_final_message=not add_generation_prompt,
                    **mc_kwargs,
                )
                enc = self._mc_tokenizer.encode_chat_completion(req)
                if tokenize:
                    return list(enc.tokens)
                return self.decode(enc.tokens, skip_special_tokens=False)
            except Exception:
                pass
        rendered = _format_v15_messages(
            conversation,
            tools=tools,
            reasoning_effort=effort,
            add_generation_prompt=add_generation_prompt,
        )
        return self.encode(rendered, add_special_tokens=False) if tokenize else rendered
