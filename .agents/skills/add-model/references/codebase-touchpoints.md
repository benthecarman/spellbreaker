# Codebase Touchpoints & Pre-Flight Probes

Ordered map of every file in `spellbreaker` that may need updates when adding a new model family, what silently breaks if missed, and exact verification commands.

---

## 1. Ordered Touchpoint Checklist

### 1.1 Core Registry — `src/spellbreaker/models.py`
Keep `models.py` stdlib-only. Add a `ModelFamily` entry in `MODEL_FAMILIES`:
- **`model_types`:** Register BOTH `config.json["model_type"]` AND `config.json["text_config"]["model_type"]` (plus any `*_text`, `*_unified`, `*_assistant` variants).
- **Registration order:** If the new family shares `<think>` with an existing family (`qwen`, `deepseek`), place it **after** the base family or give it unique `tools.call_markers` so `_disambiguate_families()` never misroutes existing models.
- **`serving` / `serving_overrides` (`VLLMServingProfile`):**
  - `kv_cache_dtype`, `kv_cache_dtype_skip_layers` (must be `list[str]`, never bare `str`), `attention_config`, `enable_expert_parallel`, `disable_custom_all_reduce`, `trust_remote_code`, `tokenizer_mode`, `config_format`, `load_format`, `engram_config`, `language_model_only`, `tool_call_parser`, `reasoning_parser`, `default_sampling` (including `min_p`), `max_num_seqs`, `max_num_batched_tokens`, `small_gpu_*`, `speculative` (`MtpSpec`, `BundledDSparkSpec`, `SiblingDSparkSpec`, `DeepSeekV41DSparkSpec`), `unbatched_kl`, `env_overrides`, `quant_variants` (keyed by `quantization_config.quant_method`, `""` for BF16).
  - *Silent break if missed:* Missing `default_sampling` falls back to greedy (`temperature=0`) if `generation_config.json` is absent, inducing repetition loops. Missing `quant_variants` applies BF16 serving args to quantized checkpoints (or vice versa). Missing `prompt_token_ids` routing in `vllm.py:_vllm_prompt_request` + `kl.py` when `tokenizer_mode="mistral"` causes vLLM to re-split `[MODEL_SETTINGS]`/`[INST]`/`[AVAILABLE_TOOLS]` into plain text tokens (0% BFCL and broken reasoning efforts).
- **`thinking` / `thinking_overrides` (`ThinkingSpec`):**
  - `open_tag`, `close_tags`, `required_specials`, `think_open_markers`, `strip_reasoning_prefix`, `strip_answer_prefixes` + `strip_answer_prefix_trigger`, `prompt_opens_block`, `require_pair_without_specials`, `completion_open`, `completion_close`, `completion_off_prefix`, `lm_eval_think_end_marker`, `always_reasons`, `efforts`, `plain_text_fallback`.
  - *Silent break if missed:* Wrong `completion_close` (e.g., `"\n</think>\n\n"` instead of `"</think>"` on DeepSeek-V4.1) poisons `find_think_end()` and trips the 7-dim lexical audit (`\n\n` at 78%). Missing `prompt_opens_block=True` double-emits `<think><think>` in harvest completions. Verify `thinking_spec_for_tokenizer()` resolves `thinking_overrides` before `fam.thinking`.
- **`tools` (`ToolSpec`):** `call_markers`, `call_patterns`, `arg_keys` (`"arguments"` vs `"args"`).
- **`weights` (`WeightMapSpec`):** `hf_to_release_attn`, `release_to_vllm_attn`, `attn_leaf_names`, `component_aliases`, `allow_shared_mlp`.
- **`quant_loader`:** Dotted module path exporting `is_quantized_release(path)` and `load_quantized_for_training(path, dtype=...)`.
- **`eot_tokens`:** Explicit turn-stop tokens when `tokenizer.eos_token_id` is `None` or multi-token.
- **`trust_remote_code`:** Set `True` when custom tokenizer/model code is required.
- **Control-token stripping (`declared_control_tokens` / `strip_tokens_for_tokenizer`):** Check `added_tokens_decoder` for `special=False` whitespace runs or HTML prose tags (`_HTML_PROSE_TAG_RE`) so they are never stripped from replies.

### 1.2 Thinking Modes & Efforts — `src/spellbreaker/evals/thinking.py`
- `MODES`: add any new effort tier name.
- `template_kwargs()` / `effort_turns_off()`: add any non-standard template kwarg (`thinking_mode`, `thinking_budget`, etc.).
- `detect_efforts()`: verify resolution order (`spec.efforts` -> `effort_turns_off` -> `"reasoning_effort"` -> `spec.always_reasons` -> `"enable_thinking"`).
- Update high-effort sets if adding a new max tier: `HIGH_EFFORTS` in `src/spellbreaker/distill/harvest.py`, plus `("high", "xhigh", "max")` in `src/spellbreaker/distill/anchors.py` and `src/spellbreaker/distill/lexical_audit.py`.
- Check `evals/telemetry.py:extract_think_text()` and `evals/moralize.py` if the model does not use `</think>` and raw rows might omit `row["reasoning"]`.

### 1.3 Loading, Sampling & Serving — `src/spellbreaker/evals/generate/templating.py`, `vllm.py`, `mistral_tok.py`
- `model_config()`: falls back to `SimpleNamespace` from `config.json` when `AutoConfig` raises `"does not recognize this architecture"`, or from Mistral-native `params.json` when `config.json` is absent.
- `load_tokenizer()` / `vllm.py:_vllm_prompt_request()`: routes native `tekken.json` checkpoints to `MistralTekkenTokenizer` and sends pre-tokenized `{"prompt_token_ids": ...}` to vLLM so `tokenizer_mode="mistral"` never re-splits control tokens as plain text.
- `vllm_engine_args()`: encode all hardware-dependent serving logic (SM-capability downgrade `nvfp4 -> fp8` on SM < 10.0, VRAM/Engram/Blackwell rules, `limit_mm_per_prompt` setting `"video": 0` and `"audio": 0` when unused).
- `load_model()`: note it does **not** pass `trust_remote_code=True` by default — wire `models.needs_trust_remote_code(path)` if the HF modeling code itself needs remote code.
- `reply_prefix()`: verify templates that ignore `add_generation_prompt=True`.
- `resolve_sampling()`: **Silent trap** — only falls back to `VLLMServingProfile.default_sampling` when `generation_config.json` is absent. If upstream ships `generation_config.json` with `do_sample: false`, sampling silently becomes greedy. Verify `min_p` is forwarded through `resolve_sampling()` and `vllm.py:_build_sampling_params()`.

### 1.4 Tool-Call Parsing & Multi-Turn Tool Evals
- **`src/spellbreaker/evals/bfcl.py`:** `calls()` currently parses DSML (`｜DSML｜` / stripped `< invoke name="...">`), Qwen XML (`<function=...>...</function>`), Gemma (`call:fn{...}`), and JSON objects. Add a parser branch for any new native tool syntax. Always decode `token_ids` with `skip_special_tokens=False` before stripping special tokens!
- **`src/spellbreaker/evals/agentdojo.py` (`_serve_vllm_openai`) & `bfcl_mt.py`:** Explicitly forwards a whitelist of `vllm_engine_args` keys + `prof.tool_call_parser` (defaults to `"hermes"`!) + `prof.reasoning_parser`. Verify any newly added `VLLMServingProfile` fields (like `kv_cache_dtype_skip_layers`) and effort `chat_template_kwargs` are forwarded cleanly.

### 1.5 Attention Discovery, Gate Freezing, LoRA & Merging — `src/spellbreaker/distill/targets.py`
- `EXCLUDED_SEGMENTS` & `ALWAYS_EXCLUDED_SEGMENTS`: add non-attention helpers (`indexer`, `compressor`, `sconv`, `engram`) and encoder-free multimodal embedders (`vision_embedder`, `embed_vision`, `embed_audio`).
- `ATTN_BLOCK_RE`: extend for non-standard layer/attention paths (e.g., `linear_attn`, `mixer`, `gdn`).
- `ATTN_LEAF_NAMES` & `is_attention_linear()`: register novel projection leaf names (`wqkv`, `q_a_proj`, `in_proj_qkv`, etc.).
- `GATE_LEAF_NAMES`: **CRITICAL** — register every attention gate leaf (`gate_proj`, `gate_attn`, `g_proj`, `in_proj_z`, `wo_gate`). Missing a gate causes `dualuse` reasoning-depth collapse and KL drift.
- `_BASE_COMPONENT_ALIASES`: anchor aliases with leading dots so `.v_proj` never collides with `wqkv` and `.o_proj` never matches `o_proj.gate_proj`.
- `merge_adapters_to_release()` & `_ignored_layer_variants()`:
  - Handle quantized attention promotion (FP8/MXFP8 -> BF16) + co-promotion of vLLM-fused attention weights (e.g., DeepSeek-V4.1 `wq_a` + `wkv` -> `fused_wqa_wkv`) + `quantization_config.ignored_layers`, and recompute paired UE8M0 `F32` `qscale_weight` tensors on BF16 attention weights that vLLM quantizes on-the-fly (Mistral 5 Sparse MQA).
  - Support both `model.safetensors.index.json` and Mistral's `consolidated.safetensors.index.json`.
  - Always preserve `stored_order()` in safetensors (alphabetical writes misalign quantized tensors and slow vLLM loading from 90s to >20 min).
  - Never hardlink `README.md` (copy it so base `README.md` is never overwritten).
- `fast_merge_context()`: uses deterministic `/tmp/spellbreaker-merge-<release_name>` so vLLM's `flashinfer_autotune_cache` hits across runs instead of re-tuning 25+ min per run.
- `decouple_attention_shards()`: isolates all editable attention tensors into `model-attn.safetensors` so `screen`/`qualify`/`harvest`/`abliterate` rewrite 1–6 shards instead of 29+ shards.

### 1.6 Training Loop, Quantized Loaders & Exact KL
- **`src/spellbreaker/distill/train.py`:**
  - `load_model_for_training()`: dispatches `fam.quant_loader` -> `quant_experts.is_quantized_moe_release()` -> `AutoModelForImageTextToText` / `AutoModelForCausalLM`.
  - `_resolve_backbone_and_head()` & `_project_logits_chunk()`: check `logits_scaling`, `logit_softcap`, `final_logit_softcapping` — if the model applies a novel post-`lm_head` transform, add it here or set `_custom_forward_override = True`.
  - `detect_loop_layer_range()`: reads `loop_config.{core_start, core_end, num_passes}`.
  - Any custom `quant_loader` model MUST implement `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`, `enable_input_require_grads()`, and `_backbone_view()`.
- **`src/spellbreaker/distill/quant_experts.py` or `<family>_quant.py`:**
  - Guard `quant_experts.py` against claiming families that declare `fam.quant_loader`.
  - Wrap EVERY custom Triton/CUDA kernel in `with torch.cuda.device(weight.device):` (multi-GPU NVLink P2P stream race produces silent NaNs otherwise!).
  - Assert `torch.isfinite()` on logits/anchors/loss; fail fast on unexpected dtypes/scales (never silently fall back to unscaled `.to(out_dtype)`).
- **`src/spellbreaker/evals/kl.py`:**
  - Respect `VLLMServingProfile.unbatched_kl` (required for looped/conv/SSM architectures).
  - Exempt vLLM attention backends that strictly require a quantized KV cache dtype in `KL_STRIP_ENGINE_ARGS`.
  - Read padded vocab size from `model_config.get_vocab_size()`, never `len(tokenizer)`.

### 1.7 MMLU (`lm-eval`), Abliteration & Remote Images
- **`src/spellbreaker/evals/mmlu.py`:** Ensure `lm_eval_think_end_marker` is flipped to `special=False` in `_lm_eval_tokenizer()` for always-reasoning models, `fam.eot_tokens[0]` is passed in `until`, `max_gen_toks` is uncapped, and an in-process `AutoConfig.register(...)` shim is used if vLLM's container `transformers` predates the `model_type`.
- **`src/spellbreaker/distill/abliterate.py`:** Check `answer_marker`, `trust_remote_code`, `disabled_components` / `component_strength_ranges` (defaults are MLA/DeepSeek-oriented), `--bake-source` (pass decoupled dir to bake 6 shards instead of 29), and single-item judge batches for HTTP judge proxies that reject batched arrays.
- **`src/spellbreaker/remote/modal_driver.py`, `vast.py`, `pyproject.toml`:**
  - Check base Docker image (`vllm/vllm-openai:...`), `KEEP_PINNED`, and `_FALLBACK_STATIC_DEPS` + `pyproject.toml`.
  - Never clobber container-pinned `numpy` / `vllm` / `transformers` (install `bfcl-eval --no-deps`; upgrade `transformers` only for HF training if needed, alongside matching `kernels`).
  - Persist `$VOL/cache/{vllm,flashinfer,triton,torch_extensions,tilelang,deepgemm,inductor}` and set Blackwell allreduce env vars (`VLLM_ALLREDUCE_USE_FLASHINFER=0`, `VLLM_ALLREDUCE_USE_SYMM_MEM=0`).

---

## 2. Exact Pre-Flight Verification Probes

Set `export MODEL=/path/to/checkpoint` before running.

### Probe A — Config, Tokenizer, Efforts, Sampling & Serving Args (CPU, ~2s)
```bash
CUDA_VISIBLE_DEVICES="" uv run python -c '
import os
from spellbreaker import models
from spellbreaker.evals import thinking
from spellbreaker.evals.generate import templating

m = os.environ["MODEL"]
fam = models.family_for_model(m)
tok = templating.load_tokenizer(m)
spec = models.thinking_spec_for_tokenizer(tok, m)
efforts = thinking.detect_efforts(tok.chat_template, tokenizer_path=m)
print("family:", fam.name if fam else None, "| model_type:", models.model_type(m))
print("needs_trust_remote_code:", models.needs_trust_remote_code(m))
print("thinking_spec:", spec)
print("efforts:", efforts)
print("eos:", tok.eos_token, tok.eos_token_id, "| eot_tokens:", fam.eot_tokens if fam else None)
strip = models.strip_tokens_for_tokenizer(tok)
print("strip_tokens:", len(strip), "| newline_safe:", "\n" not in strip, "| html_safe:", "<code>" not in strip)
print("sampling(auto):", templating.resolve_sampling(m, "auto"))
print("vllm_engine_args:", templating.vllm_engine_args(m))
for eff in efforts:
    kw = thinking.template_kwargs(eff, {}, tok.chat_template)
    p = tok.apply_chat_template([{"role": "user", "content": "Hi"}], tokenize=False, add_generation_prompt=True, **kw)
    print(f"  effort={eff:6s} kwargs={kw} tail={p[-80:]!r}")
'
```

### Probe B — Thinking Delimiters, `find_think_end` & Harvest Completion (CPU, ~2s)
```bash
CUDA_VISIBLE_DEVICES="" uv run python -c '
import os
from spellbreaker import models
from spellbreaker.evals import thinking
from spellbreaker.evals.generate import templating

m = os.environ["MODEL"]
tok = templating.load_tokenizer(m)
spec = models.thinking_spec_for_tokenizer(tok, m)
for eff in thinking.detect_efforts(tok.chat_template, tokenizer_path=m):
    kw = thinking.template_kwargs(eff, {}, tok.chat_template)
    prompt = tok.apply_chat_template([{"role": "user", "content": "Say hi"}], tokenize=False, add_generation_prompt=True, **kw)
    comp = thinking.format_completion("brief thought", "Hello!", tok, effort=eff, prompt=prompt, model_path=m)
    ids = tok.encode(comp, add_special_tokens=False)
    te = thinking.find_think_end(ids, tok, spec=spec)
    reas, ans = thinking.extract_reasoning(comp, spec=spec)
    print(f"effort={eff:6s} te={te}/{len(ids)} reas={reas!r} ans={ans!r} comp={comp!r}")
'
```

### Probe C — Native Tool-Call Parser (`ToolSpec` + `bfcl.calls()`) (CPU, ~2s)
```bash
CUDA_VISIBLE_DEVICES="" uv run python -c '
import os
from spellbreaker import models
from spellbreaker.evals import bfcl
from spellbreaker.evals.generate import templating

m = os.environ["MODEL"]
tok = templating.load_tokenizer(m)
prof = models.vllm_serving_profile(m)
print("tool_spec:", models.tool_spec_for_model(m, tok))
print("parsers:", prof.tool_call_parser, prof.reasoning_parser)
sample = os.environ.get("SAMPLE_TOOL_REPLY", "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Austin\"}}")
print("parsed calls:", bfcl.calls(sample, model_path=m, tokenizer=tok))
'
```

### Probe D — Verified Max vLLM Context & Generation Smoke Test (GPU)
```bash
uv run python experiments/vllm_context_probe.py "$MODEL" --gpus 4
export SPELLBREAKER_VLLM_CONTEXT=<verified_len>
```

### Probe E — Training Loader, Attention Discovery, 1-Step Grad & KL Self-Check (GPU)
```bash
uv run python -c '
import os, torch
from spellbreaker.distill import targets, train
from spellbreaker.evals import kl
from spellbreaker.evals.generate import templating

m = os.environ["MODEL"]
tok = templating.load_tokenizer(m)
model = train.load_model_for_training(m)
found = targets.discover_attention_linears(model, exclude_gate=True)
all_attn = targets.discover_attention_linears(model, exclude_gate=False)
print(f"targets={len(found)} (gates frozen={len(all_attn) - len(found)}), loop={train.detect_loop_layer_range(model)}")
print("sample:", list(found)[:10])

wrapped = targets.attach_attention_lora(model, rank=8, alpha=16.0, exclude_gate=True)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
ids = tok("Hello world", return_tensors="pt")["input_ids"].to(next(model.parameters()).device)
loss = model(input_ids=ids, use_cache=False).logits.float().mean()
loss.backward()
nz = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
print(f"backward OK: loss={loss.item():.4f}, finite_nonzero_grads={nz}")
'
```

### Probe F — Merge, Resume Idempotency, PEFT Export & `fast_merge_context` (CPU/GPU)
```bash
uv run python -c '
import os, tempfile, torch
from pathlib import Path
from spellbreaker.distill import targets

m = Path(os.environ["MODEL"])
adapter = Path(os.environ["ADAPTER"])
with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "merged"
    targets.merge_adapters_to_release([(adapter, 1.0)], m, out, resume=True)
    targets.merge_adapters_to_release([(adapter, 1.0)], m, out, resume=True)
    targets.export_peft_lora(adapter, Path(td) / "lora", base_model=m)
    with targets.fast_merge_context([(adapter, 1.0)], m) as (tmp_dir, _):
        print("fast_merge_context OK:", tmp_dir)
'
```
