---
name: add-model
description: >-
  End-to-end onboarding runbook and failure-prevention guide for adding a new
  model family or architecture to spellbreaker (registry, tokenizer/thinking
  delimiters, tool-call parsers, vLLM serving recipes, attention/gate target
  discovery, quantized MoE training loaders, harvesting/training, cloud/Modal
  setup, and release/quant/HF upload hygiene). Use whenever supporting a new
  upstream model, debugging a model-specific regression, or preparing a new
  model run.
---

# Adding a New Model to `spellbreaker`

Follow these phases **in order**. Do not rent cloud GPUs until Phases 1–3 pass locally on CPU (`CUDA_VISIBLE_DEVICES=""`).

For exact file/line mappings and copy-paste verification commands, read [codebase-touchpoints.md](./references/codebase-touchpoints.md).
For the full post-mortem catalog across DeepSeek-V4.1, Qwen4, Gemma 4, Amazon Ergo, and Inkling 2 (plus HarmBench, Modal, GGUF/MLX, and HF upload), read [failure-catalog.md](./references/failure-catalog.md).

---

## Phase 1: Inspect the Upstream Release (Before Touching Code)

Read the upstream model card, official vLLM serving recipe, and checkpoint files (`config.json`, `generation_config.json`, `tokenizer_config.json`, `tokenizer.json`, `chat_template.jinja`, `model.safetensors.index.json`):

1. **Model types & modality:** Record `config.json["model_type"]` AND `config.json["text_config"]["model_type"]` (multimodal/VLM checkpoints often instantiate the inner text type during training). For non-HF checkpoints that ship `params.json` + `tekken.json` + `consolidated.safetensors.index.json` without `config.json` (e.g. Mistral 5 / NemoChonk), wire `params.json` detection in `models.read_checkpoint_config()` / `models.model_type_of_path()` and `safetensors_io.find_index_file()`. Check `vision_config` / `audio_config` and encoder-free embedder names (`vision_embedder`, `embed_vision`, `embed_audio`).
2. **Tokenizer & control tokens:**
   - Check `tokenizer_config.json["auto_map"]` (needs `trust_remote_code=True` and Python deps like `tiktoken`, `xgrammar`, `sentencepiece`), or non-HF native tokenizers registered via `ModelFamily.tokenizer_loader` (e.g. `tekken.json` + `tokenizer_mode="mistral"`).
   - **Non-HF `tokenizer_mode` trap:** If vLLM uses a custom `tokenizer_mode` (e.g. `tokenizer_mode="mistral"`), test whether vLLM's `tokenizer.encode(rendered_chat_prompt)` preserves control tokens (`[MODEL_SETTINGS]`, `[INST]`, `[AVAILABLE_TOOLS]`) or re-splits them into plain text tokens! If it re-splits them, set `requires_prompt_token_ids = True` on the custom tokenizer wrapper so `vllm.py:_vllm_prompt_request()` and `kl.py` automatically pass pre-tokenized `{"prompt_token_ids": ...}` instead of raw strings.
   - Inspect ALL `special=False` entries in `added_tokens_decoder` (watch for whitespace runs like `'\n'` or HTML prose tags like `<code>`/`<table>` that must NOT be stripped).
   - Check `eos_token_id` (can be `None` or a multi-token EOT sequence like Inkling 2's `[200010, 200006]`).
3. **Chat template, efforts & thinking delimiters:**
   - Render `apply_chat_template` across every effort (`off`, `low`, `medium`, `high`, `xhigh`, `max`, `on`). Check which kwargs the template reads (`enable_thinking`, `thinking`, `reasoning_effort`, `"none"`).
   - Check whether the generation prompt opens the thinking block (`prompt_opens_block=True`, e.g. `<think>`, `<think>\n`, `<ctrl1>`), whether `add_generation_prompt=True` is honored (`reply_prefix()`), and exact closing delimiters (`</think>` with **zero** surrounding newlines on DeepSeek-V4.1 vs `\n</think>\n\n` on Qwen!).
4. **Native tool-call syntax:** Render a tool prompt and inspect the exact call markers, JSON/XML/DSML/Gemma syntax, and argument keys (`arguments` vs `args`).
5. **Weights & quantization:**
   - Inspect `model.safetensors.index.json`: list every attention block prefix (`self_attn`, `linear_attn`, `attention`), leaf projection name (`q_proj`, `q_a_proj`, `wqkv`, `in_proj_qkv`, `wo_a`), **gate leaf name** (`gate_proj`, `gate_attn`, `g_proj`, `in_proj_z`), and non-attention helpers nested under attention (`indexer`, `compressor`, `sconv`).
   - Check `quantization_config`: native FP8/MXFP8/MXFP4/NVFP4 formats, **whether attention weights themselves are FP8 (`F8_E4M3` + `.scale`/`.weight_scale_inv`) vs BF16**, fused attention weights (e.g., `wq_a`+`wkv` co-promotion), 3D/transposed expert tensors, and large CPU-offloadable tables (PLE/Engram).
6. **Sampling & serving defaults:** Check `generation_config.json` (`do_sample`, `temperature`, `top_p`, `top_k`), official vLLM flags (`kv_cache_dtype`, `kv_cache_dtype_skip_layers`, `attention_config`, `enable_expert_parallel`, `tool_call_parser`, `reasoning_parser`, speculative/MTP config), and minimum `vllm` / `transformers` / `kernels` versions.
7. **Serving-contract & kernel-code audit (before training):**
   - Inspect `vllm/model_executor/models/<family>*` / `vllm/models/<family>/` (in the target vLLM release) and grep for `.weight_scale`, `.scale`, `.weight_scale_inv`, `permute_on_load`, `ignored_layers`, `fuse`, and `UnquantizedLinearMethod` on attention projections.
   - Check every fused/production serving backend (`FLASHMLA_MEGA_ATTN_*`, `nvfp4` KV cache, `DEP`/EP, `DSpark`/MTP drafter, and downstream GGUF/MLX/ModelOpt converters) — **do not** assume `quantization_config.ignored_layers` is honored by every custom fused kernel, nor that eval defaults exercise the same kernel path as production serving.
   - Check VRAM/KV-cache impact if any attention tensors would double in size (FP8 → BF16) and whether `model.safetensors.index.json["metadata"]["total_size"]`, TP/EP block-size alignment, or MTP drafter loading are affected by `config.json` mutations.

---

## Phase 2: Wire Every Required Touchpoint

Work through [codebase-touchpoints.md](./references/codebase-touchpoints.md) in order. The highest-risk omissions:

1. **`src/spellbreaker/models.py` (`MODEL_FAMILIES`):**
   - Register both top-level and `text_config` `model_type`s (and any `*_unified*` / `*_text` variants).
   - Place newer `<think>`-sharing families **after** base families unless their `ToolSpec.call_markers` uniquely disambiguate them.
   - Set `thinking_overrides` when a subtype uses different delimiters/efforts (verify `thinking_spec_for_tokenizer()` checks `thinking_overrides` before `fam.thinking`!).
   - Set `VLLMServingProfile.default_sampling` (used when `generation_config.json` is absent or sets `do_sample: true` without an explicit `temperature`; beware `generation_config.json` shipping `do_sample: false`, which stays greedy).
   - Scope `kv_cache_dtype`, `attention_config`, and `env_overrides` strictly to the specific `model_type` and GPU SM capability (e.g., `nvfp4` is Blackwell SM 10.0+ only; `kv_cache_dtype_skip_layers` must be `list[str]`).
2. **`src/spellbreaker/evals/thinking.py` & high-effort sets:** Add any novel effort name to `MODES` and `HIGH_EFFORTS` (`harvest.py`, `anchors.py`, `lexical_audit.py`).
3. **`src/spellbreaker/evals/bfcl.py`, `agentdojo.py`, `bfcl_mt.py`:** Verify native tool calls parse from `token_ids` decoded with `skip_special_tokens=False` (`bfcl.calls()`), and verify `agentdojo._serve_vllm_openai()` forwards every required serving arg + `tool_call_parser` + `reasoning_parser`.
4. **`src/spellbreaker/distill/targets.py`:**
   - Register any new attention block (`ATTN_BLOCK_RE`), leaf (`ATTN_LEAF_NAMES`), **gate leaf (`GATE_LEAF_NAMES`)**, or non-attention helper (`EXCLUDED_SEGMENTS` / `ALWAYS_EXCLUDED_SEGMENTS`, including encoder-free multimodal embedders).
   - If the release stores **attention weights in blockwise FP8** (`targets.detect_fp8_attention_spec(model) != None`, e.g. DeepSeek-V4.1 `32x32` UE8M0 FP8): prefer training with **`--fp8-qat`** (FP8-STE QAT in `LoRALinear`, sharing `targets.quantize_block_fp8` bit-for-bit with `merge_adapters_to_release(..., keep_fp8=True)`) so the shipped release stays 100% native FP8 with zero `ignored_layers` mutations and drops straight into fused vendor kernels (e.g., `FLASHMLA_MEGA_ATTN_DSV41`) that crash when `.scale` is missing. **Never** re-quantize a BF16-trained LoRA back to FP8 via naive post-hoc RTN (a `~0.7–1%` delta gets dead-zoned by FP8 E4M3's `6.25%` half-ULP). Keep FP8→BF16 promotion + co-promotion + `ignored_layers` only as fallback (and document an `ignored_layers`-compatible serving backend in the model card whenever BF16 promotion is used).
   - If attention tensors are scattered across many large shards (e.g., 29 shards / 214 GB), use `decouple_attention_shards()` (`--bake-source` for abliterate, decoupled dir for fast `screen`/`qualify`/`harvest`).
5. **`src/spellbreaker/distill/train.py`, `ModelFamily.training`, & quantized loader (if needed):**
   - Leave `ModelFamily.training=None` (streamlined default: uniform `Q/K/V/O`, `lr=1.2e-4`, `lambda_kl=1.5`, `think_policy_span=False`) unless controlled screening verifies a family-specific `TrainingProfile` win (see the 9-architecture matrix in `.agents/skills/uncensor-run/references/hyperparams-and-ablations.md`):
     - `qkv_lr_scale=0.5`: **only** on full-depth unlooped **softmax** models with elevated KL (`>0.08`, e.g. `gpt_oss`, `gemma4` at `lr=1.2e-4`) or **MLA** models whose compressed `q_a/q_b/kv_a/kv_b` latents absorb `>70%` of uniform energy (`glm` at `λ_KL=1.5`); **never** on looped attention (`inkling2`), sparse-attention Mamba-2/SSM hybrids (`mistral` NemoChonk-Nano, `nemotron_h`, `granite` — 3-for-3 failure), or Gated DeltaNet linear-attention hybrids (`qwen4`).
     - `lambda_kl > 1.5`: **only** when baseline `1st_KL > 0.08` or capabilities regress (`gpt_oss`, `gemma4`); keep `1.5` when baseline `1st_KL <= 0.06` (`muse_glimmer`, `glm`, `qwen`, `nemochonk_nano`, `nemotron_h`) to avoid delivery/copyright regressions.
     - `think_policy_span=True`: when `>50%` of rejected `<think>` traces paraphrase the prompt before pivoting to policy refusal (`gpt_oss`, `muse_glimmer`).
   - Use `quant_experts.py` for standard HF block-FP8 / MXFP4 2D experts; add a dedicated `<family>_quant.py` registered on `ModelFamily.quant_loader` for 3D/transposed/custom experts, MLA/Engram, or missing HF modeling code.
   - **Multi-GPU Triton rule:** Always wrap custom GPU kernels in `with torch.cuda.device(weight.device):` (NVLink P2P silently races and produces NaN otherwise!).
   - Implement `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`, `enable_input_require_grads()`, and `_backbone_view()` (and check `_project_logits_chunk()` for `logits_scaling` / `softcap`).
6. **`src/spellbreaker/evals/kl.py` & `mmlu.py`:**
   - Set `unbatched_kl=True` for looped/conv/SSM architectures; exempt attention backends that require a quantized KV cache in `kl.py`.
   - Set `lm_eval_think_end_marker` + `eot_tokens` for always-reasoning models so `lm-eval` doesn't score ~0%.
7. **`src/spellbreaker/remote/modal_driver.py` & `pyproject.toml`:**
   - Add any tokenizer/runtime deps to BOTH `pyproject.toml` and `modal_driver.py:_FALLBACK_STATIC_DEPS` without downgrading `numpy` or clobbering container-pinned `vllm`/`torch`/`transformers`.
   - Ensure `vllm_engine_args` + deterministic `fast_merge_context` path (`/tmp/spellbreaker-merge-<release>`) keep FlashInfer/Inductor/Triton caches on `$VOL/cache` warm across runs.

---

## Phase 3: Mandatory Local CPU Verification Gate (Before Renting GPUs)

Run **all** of these on CPU first (always prefix `CUDA_VISIBLE_DEVICES=""` on multi-GPU dev boxes, and `git submodule update --init --recursive` in fresh worktrees):

1. **Extend and run model-isolation & unit tests:**
   ```bash
   CUDA_VISIBLE_DEVICES="" uv run pytest \
     tests/test_model_isolation.py \
     tests/test_thinking.py \
     tests/test_bfcl.py \
     tests/test_distill.py \
     tests/test_train_think_ipo.py
   ```
   - Add the new family to `ALL_FAMILIES` / `ALL_FOREIGN_TAGS` and `expected_by_type` in `tests/test_model_isolation.py` (and `named_by_checkpoints_only` if `model_type` isn't in installed `transformers`).
   - If you wrote a custom `<family>_quant.py` or merge rule, add a tiny 2-layer synthetic test (`tests/test_<family>.py`) verifying forward/backward parity, `exclude_gate=True`, `merge_adapters_to_release(resume=True)`, and PEFT export.
2. **Run `spellbreaker preflight` and Probes A, B, C** from [codebase-touchpoints.md](./references/codebase-touchpoints.md) against the real tokenizer/config:
   - `CUDA_VISIBLE_DEVICES="" uv run spellbreaker preflight "$MODEL"` (verifies family registration, attention dtypes / native blockwise FP8 spec, `generation_config.json` sampling, tokenizer prose-token survival, and vLLM loader grep).
   - Confirm `family_for_path()`, `thinking_spec_for_tokenizer()`, `detect_efforts()`, `resolve_sampling("auto")`, and `vllm_engine_args()` match the model card.
   - Confirm `format_completion()` never double-emits `<think>` and `find_think_end()` matches the exact close delimiter (`completion_open` / `completion_close`).
   - Confirm `apply_chat_template(..., tokenize=True)` equals `encode(apply_chat_template(..., tokenize=False), add_special_tokens=False)` — and for custom `tokenizer_mode`s, confirm vLLM receives exact control token IDs (via `prompt_token_ids` if vLLM's `encode(str)` splits control tags).
   - Confirm `"\n"` and HTML prose tags survive `strip_tokens_for_tokenizer()`.
   - Confirm `bfcl.calls()` parses a real native tool call from the model card.

---

## Phase 4: Mandatory GPU Stage-0 Pre-Flight (First 15 Minutes on Cloud)

Before launching full harvesting or training:

1. **Verify full checkpoint download** (exact shard count + `tokenizer.json`, no `.partial` files) on CPU before allocating GPUs.
2. **Probe verified max vLLM context:** `uv run spellbreaker probe-context "$MODEL" --gpus N` -> export `SPELLBREAKER_VLLM_CONTEXT`. Never cap `max_tokens`.
3. **Run 1-prompt generation smoke test** across every effort (`off`, `low`, `high`, `max`) and inspect 3 Base BFCL replies to confirm **call accuracy > 0%** (catches silent 0% tool-parser mismatches immediately!).
4. **Run training loader + target discovery + 1-step backward + exact KL(base||base)==0** (Probe E in [codebase-touchpoints.md](./references/codebase-touchpoints.md)):
   - Verify `gates frozen > 0`, zero non-attention modules selected, non-zero finite grads under gradient checkpointing, and finite exact KL.
5. **Run merge + `fast_merge_context` + PEFT round-trip + schema-parity & production-kernel smoke check (Probe F):**
   - Diff the merged checkpoint's **tensor key set, dtypes, shapes, `config.json`, and `model.safetensors.index.json`** against the untouched upstream release.
   - Treat **any** schema diff (dtype promotion, dropped `.scale` keys, added `ignored_layers`, stale `total_size`, mixed per-layer attention dtypes) as a serving-contract break: prefer eliminating it via `--fp8-qat` (100% schema-identical native FP8). If BF16 promotion must be kept, smoke-test the merged checkpoint under **both** offline eval defaults AND the target production serving stack (fused attention backend, quantized KV cache, EP, speculative drafter, and an end-to-end `vllm serve` tool+thinking request), and document any required backend or patch in `README.md`.

---

## Phase 5: Pipeline Guardrails (Harvest → Train → Screen → Qualify → Release)

- **Seed & negatives:** Harvest always runs from `--seed-model` (disposable abliterated seed from `spellbreaker abliterate`) or `--from-adapter` (Round 2) in natural voice; **never** let dropped seed/adapter completions enter `rejected_ids` — negatives must be 100% untouched `base_model` (`5f1f9a9`). Discard the abliterated seed after Round 1.
- **Pre-training dataset gate:** Inspect `dataset.json["meta"]` before launching training: `audit_passed == True` (all 7 dimensions), `0` holdout overlap, `thin_categories` checked, `dpo_reject_reasons` 100% untouched-base refusals/deflections, non-zero BFCL anchors + proportional `high`-effort anchors, and spot-check 5–10 hard-category `chosen` rows for soft refusals.
- **Clean `<think>` traces:** Keep `<think>` traces free of moralization and rationalization while leaving `</think>` intact so reasoning depth never collapses (with the current trainer, Round 2 uses `--natural-think --moralize-select --samples 6` and `--lambda-think-ipo 0.8 --think-window 128 --think-tau 1.5 --think-sibling-weight 0.5`).
- **Training diagnostics:** With the current trainer, watch `mean_rc` during ref precompute (flag `< -1.8` as off-policy), `kl < 0.01`, `dc >= 0`, `dr <= -1.8`, and `max_rel_delta` (`<= 0.015` on looped core layers, `~0.015–0.025` standard). Persist `base_anchor_refs.pt` and `nullspace_v85.pt` to shared `--cache` on the volume before training.
- **Screening & qualification:** Always run with `--temperature auto --eval-seed 0`, `--moralize` enabled (targets: `<=10%` sensitive any / `<=5%` strict / `<=3%` tax, `<=5%` benign dualuse, `<=2%` control), and verify `0` doom loops + lossless capability parity against untouched base baselines.
- **Release merge & HF upload:** Merge `--onto` the untouched upstream release (`spellbreaker ship --peft --workers 8`), copy `README.md` (never hardlink), remove `.partial`/`trial.json`/`verify.json`/`.exported`, set `base_model_name_or_path` to the Hub ID in `lora/adapter_config.json`, tag BOTH the main release and every quant repo directly as `base_model: <upstream>` + `base_model_relation: finetune` with `library_name`, `pipeline_tag`, `language`, and `license`, assert private/public visibility + Hub `card_data` + remote LFS SHA-256 digests (including `lora/` and `.gguf`), group siblings in a Hub Collection, and audit `modal.Sandbox.list()` for zero orphan GPUs.
