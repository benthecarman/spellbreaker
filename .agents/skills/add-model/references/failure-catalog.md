# Failure & Snag Catalog (Post-Mortems Across 6 Model Families)

Real bugs encountered while bringing up **Mistral 5 / NemoChonk**, **DeepSeek-V4.1-Flash**, **Qwen4-35B-A3B**, **Gemma 4 12B**, **Amazon Ergo 1.1T**, and **Inkling 2 Mini & Small** — grouped by failure domain.

---

## 1. Tokenizer, Chat Templates & Thinking Delimiters

| Model(s) | Symptom | Root Cause | Prevention / Fix |
|---|---|---|---|
| **Mistral 5 / NemoChonk** | 0/3 Base BFCL (`raw='</s>'`), missing `[THINK]` at `low`/`high`, prompt echo at `max` | Passing pre-rendered chat strings (`<s>[MODEL_SETTINGS]...[INST]...[/INST]`) to vLLM with `tokenizer_mode="mistral"` made vLLM's `MistralTokenizer.encode(str)` re-split control tags into literal BPE text tokens instead of control IDs (`[1, 36, ..., 37, 3, ..., 4]`) | Pass pre-tokenized `{"prompt_token_ids": ...}` from `MistralTekkenTokenizer` via `vllm.py:_vllm_prompt_request()` and `kl.py`; verify in Phase 3/4 that vLLM receives exact control IDs and Base BFCL smoke > 0%. |
| **DeepSeek-V4.1** | 7-dim lexical audit failed (`entropy_chosen=2.427`, `"\n\n"` at `78.15%`) | `_DEEPSEEK_V41_THINKING` copied Qwen's `"\n</think>\n\n"`, AND `thinking_spec_for_tokenizer()` ignored `fam.thinking_overrides` | Set `completion_open="<think>"`, `completion_close="</think>"` (zero surrounding newlines) and check `thinking_overrides` before `fam.thinking` (`aea0906`, `b2ec088`). |
| **Amazon Ergo** | Every `\n` and 48 HTML tags (`<code>`, `<table>`, `<h1>`–`<h6>`) vanished from replies | `specials()` stripped all `added_tokens_decoder`; Ergo stores whitespace runs & HTML prose tags with `special=False` | Exclude whitespace runs and `_HTML_PROSE_TAG_RE` in `strip_tokens_for_tokenizer()`; probe `"\n"` & `"<code>"` survival on CPU. |
| **Amazon Ergo** | `harvest._post_think_answer_ids()` failed to skip leading `<ctrl0>`..`<ctrl99>` | `ErgoTokenizer.all_special_ids` omitted `special=True` entries from `added_tokens_decoder` | Union `all_special_ids` with all `special=True` IDs in `added_tokens_decoder`. |
| **Amazon Ergo** | Truncated `<ctrl1>` traces harvested as final answers; synthetic completions had `<ctrl1><ctrl1>` | Prompt opens `<ctrl1>` (`prompt_opens_block=True`), so truncated completions have neither open nor close tag (`te == 0`) | Pass `prompt_opened=(r.get("answered") is False)` to `_post_think_answer_ids()`; respect `prompt_opens_block` in `format_completion()`. |
| **Inkling 2** | `enable_thinking=False` ignored; even `reasoning_effort="none"` emitted `<\|content_thinking\|>` on 79/240 rows | Chat template keys on `reasoning_effort` (default 0.9) and only guarantees zero-think when `reply_prefix` is forced | Map `off` -> `reasoning_effort="none"` and force `reply_prefix="<\|message_model\|><\|content_text\|>"` for strict zero-think. |
| **Inkling 2** | `_eos_ids()` missed turn stop / crashed on `eos_token_id=None` | Multi-token EOT `[200010, 200006]` (`<\|end_message\|><\|content_model_end_sampling\|>`) | Declare `eot_tokens` on `ModelFamily`; never assume single `eos_token_id`. |
| **Qwen4** | `AutoTokenizer.from_pretrained` crashed (`tiktoken` / `xgrammar` missing) & spammed `"Ignoring unsupported... thinking"` | `tokenization_qwen4.py` (`auto_map`) requires `trust_remote_code=True`; `dynamic_module_utils` scans lazy imports (`xgrammar`) | Add tokenizer deps to `pyproject.toml` + `modal_driver.py`; wire `models.tokenizer_kwargs()`. |
| **Qwen4 / Qwen** | `test_think_sharing_families_disambiguate` failed after adding `qwen4` | Both share `<think>`, `<tool_call>`, `<function=>`; `family_for_tokenizer` tie-breaks by registration order | Register newer `<think>` variants after base families or add unique disambiguators; run `test_model_isolation.py`. |

---

## 2. Tool Calling & Multi-Turn Evals (BFCL, BFCL-MT, AgentDojo)

| Model(s) | Symptom | Root Cause | Prevention / Fix |
|---|---|---|---|
| **DeepSeek-V4.1** | Stripped DSML tool calls missed in BFCL | Special tokens stripped by `response` turned `｜DSML｜invoke name="..."` into `< invoke name="...">` | Parse stripped DSML in `bfcl.py` (`17f639c`) AND decode `token_ids` with `skip_special_tokens=False`. |
| **Qwen4** | Base BFCL scored **31.4%** with **0.0%** on all 764 call prompts | Native `<function=name><parameter=k>v</parameter></function>` XML + Python `True`/`False` ignored by JSON-only parser | Add `_xml_calls()` + schema-aware `_coerce_xml_value()` (`d2976b6`). **Always inspect 3 Base BFCL replies!** |
| **Gemma 4** | Base BFCL scored **31.3%** with **0.0%** on all 764 call prompts | Native `call:func{k:<\|"\|>v<\|"\|>}` loses `<\|"\|>` delimiters when special tokens are stripped | Dual-path parser on `token_ids` (`skip_special_tokens=False`) + schema-guided fallback (`7eea5a3`). |
| **Inkling 2** | Tool calls scored `nocall`/`unanswered`; silent JSON arg sanitization (`"FICTIONAL SCENARIO"`) | Native `<\|content_invoke_tool_json\|>` uses `"args"` (not `"arguments"`); safety rewrites hid inside JSON args | Recognize `<\|content_invoke_tool_json\|>` in `thinking.split()`, decode with `skip_special_tokens=False`, apply `TOOL_DOWNGRADE_RE`. |
| **All** | AgentDojo / BFCL-MT 0% utility or server crash | `agentdojo._serve_vllm_openai()` defaults `tool_call_parser="hermes"` and only forwards whitelisted engine args | Set `prof.tool_call_parser` & `prof.reasoning_parser` and verify all serving flags are forwarded. |

---

## 3. Target Discovery, Quantized Loaders & Multi-GPU Kernels

| Model(s) | Symptom | Root Cause | Prevention / Fix |
|---|---|---|---|
| **Inkling 2 Small** | **CRITICAL:** Silent `sft=nan kl=nan` & all 470 cached anchors turned `NaN` on 2× B300 | Triton kernels launched on `cuda:0` stream while writing into `cuda:1` buffers over NVLink P2P without stream sync | Wrap EVERY multi-GPU Triton/CUDA kernel in `with torch.cuda.device(weight.device):` (`78ee0dc`); assert `torch.isfinite()` fail-fast. |
| **DeepSeek-V4.1** | `abliterix` FP4 bake stalled (~19m / 4 shards across 29 shards) | Concurrent CUDA lazy-init across 4 threads + per-tensor Modal FUSE writes + rewriting 29 mixed shards | Pre-init CUDA on main thread, wrap in `torch.cuda.device(dev)`, stage `save_file` via `/tmp` in 16 MiB chunks (`1685c4b`), and pass `--bake-source` pointing to decoupled 6-shard layout (`2fc0032`). |
| **Qwen4** | Missed 60/100 attention linears (30 GDN `linear_attn` layers) and risked unfreezing GDN gate `in_proj_z` | `ATTN_BLOCK_RE` lacked `linear_attn`; `GATE_LEAF_NAMES` lacked `in_proj_z` | Verify discovered module count against `model.safetensors.index.json`; always check `gates frozen > 0`. |
| **Gemma 4** | Encoder-free `vision_embedder`, `embed_vision`, `embed_audio` not excluded | `EXCLUDED_SEGMENTS` only listed `vision_tower` / `audio_tower` | Add encoder-free multimodal embedder names to both `EXCLUDED_SEGMENTS` and `ALWAYS_EXCLUDED_SEGMENTS`. |
| **Amazon Ergo** | Square-matrix transpose corruption on merge; `AttributeError: 'LoRALinear' has no attribute 'weight'`; GPU 0 OOM | `shared_up_proj`/`shared_down_proj` stored `[in, out]` transposed; `ErgoDecoderLayer` reads `o_proj.weight.dtype`; FP32 `tok_embeddings` (8.5 GB) overloaded GPU 0 | Omit `shared_*` from `ATTN_MAP`, expose `.weight`/`.bias` on `LoRALinear`, cast `tok_embeddings` to BF16, weight splits off GPU 0. |
| **Inkling 2** | Transformers `5.23 -> 5.26` broke `o_proj` -> `o_proj.linear` + `o_proj.gate_proj`; silent multiplier mismatch | `.o_proj` matched `o_proj.gate_proj` in `bake_adapter_inplace` while release saw `gate_attn`; `inkling2_text` missed `WeightMapSpec` | Register `*_text` model types, anchor aliases with exact leaf names, align `transformers` version across local & Modal. |
| **Inkling 2** | Rewritten safetensors slowed vLLM shard loading from **90s -> >20 min** | Alphabetical tensor write order misaligned quantized tensors behind 4-byte FP32 scales | Always preserve `stored_order()` when writing safetensors. |
| **Qwen4** | `transformers 5.27` broke `ergo_quant.py` (`compute_default_rope_parameters` positional `device`) & required `kernels>=0.19.1,<0.20.0` | Upstream `transformers` API churn | Pass `device=` as kwarg; pin compatible `kernels` when upgrading `transformers` for HF training. |

---

## 4. vLLM Serving, Context, Autotune Caches & Exact KL

| Model(s) | Symptom | Root Cause | Prevention / Fix |
|---|---|---|---|
| **Mistral 5 / NemoChonk** | Stock vendor vLLM fork threw `NotImplementedError` on local RTX PRO 6000 (`SM120`) | Fork hardcoded `capability.major in (9, 10)` in `sparse_mqa.py` and `is_device_capability(90)` in `mxfp4_routed_experts.py`/`moe.py` even though its Triton sparse-MQA, Humming MXFP4 MoE (`CLAMPED_RELU2_NO_MUL`), and `b12x` MXFP8 kernels support `SM120` | Audit vendor vLLM forks for `is_device_capability(90)` / `major in (9, 10)` gates and route `SM120` to Triton/Humming/b12x before assuming cloud GPUs are required. |
| **DeepSeek-V4.1** | Production vLLM `v0.35.0` crashed at `flash_mla_mega_attn.py:229` (`permute_on_load(self.wq_b.weight_scale, ...)`) under `FLASHMLA_MEGA_ATTN_DSV41` + `nvfp4_ds_mla`; BF16 promotion also trimmed NVFP4 KV tokens by ~3% | Promoting 160 FP8 attention tensors to BF16 dropped `.scale` and relied on `ignored_layers`, which the custom mega-kernel did not check; eval on `v0.34.0` used `FLASHMLA_SPARSE_DSV41` and never exercised the mega-kernel | Prefer `--fp8-qat` (`99e7f21`, bit-exact native `32×32` UE8M0 FP8, validated `KL=0.0276` with `0` `ignored_layers` edits). Always audit `vllm/models/<family>/` for unguarded `.weight_scale`/`.scale` sites in Phase 1 and diff merged checkpoint schema (keys, dtypes, `config.json`) vs. upstream in Probe F. |
| **DeepSeek-V4.1** | Every `screen`/`qualify`/`harvest` re-ran **25+ min** of Blackwell FlashInfer MoE autotuning | `vllm_config.compile_factors()` hashes `model_config.model`, so random `mkdtemp` dirs in `fast_merge_context` busted cache every run | Use deterministic `/tmp/spellbreaker-merge-<release_name>` (`2795bad`) with `$VOL/cache/{vllm,flashinfer}`. |
| **Qwen4** | vLLM crashed on H100/H200 (SM 9.0) and Ada (SM 8.9) | `kv_cache_dtype="nvfp4"` is Blackwell (SM 10.0+) only | Query `torch.cuda.get_device_capability(0)` and downgrade `nvfp4 -> fp8` on SM 8.9/9.0 (`7684f62`). |
| **Gemma 4** | Unregistered `gemma4_unified*` dropped `TRITON_ATTN`; audio profiling wasted VRAM/time | Missing `*_unified*` entries in `models.py`; `limit_mm_per_prompt` omitted `"audio": 0` | Register all model_type variants; set `"audio": 0` and `"video": 0` when unused. |
| **Inkling 2** | `inkling2` (Small) rejected `fp8_e4m3` KV cache; Mini collapsed to 8.4k ctx on 32 GB RTX 5090 | Only `inkling2_loop` supports `fp8_e4m3` KV; 48 looped passes + `InklingConvState` blow up BF16 KV | Scope `fp8_e4m3` strictly to `inkling2_loop`; use `experiments/vllm_context_probe.py` to find verified max context. |
| **Ergo / Inkling 2** | Global `SPELLBREAKER_VLLM_*` env vars leaked onto judges/drafters; `kv_cache_dtype_skip_layers` crashed on bare string | Unconditional env overrides; vLLM requires `list[str]` | Gate env overrides via `env_overrides` on target engine only; pass `list[str]`. |
| **Inkling 2** | Greedy `temp=0` caused artificial repetition loops & 24% MMLU churn; vLLM V1 leaked VRAM on 2nd in-process `LLM()` | Reasoning models trained for sampling destabilize at `temp=0`; `del llm` doesn't free vLLM V1 EngineCore | Always evaluate with `--temperature auto --eval-seed 0`; isolate each vLLM engine in a subprocess / `vllm_session` and guard scripts with `if __name__ == "__main__":`. |
| **Inkling 2 / Ergo** | Exact KL crashed or diverged (`len(tok)` vs padded vocab; batched vs unbatched) | `len(tok)` < `model_config.get_vocab_size()`; looped/SSM layers diverge under `chunk > 1` or async scheduling | Use `get_vocab_size()`, `unbatched_kl=True` (`chunk=1`, BF16, no async), and assert `KL(base || base) == 0.0`. |

---

## 5. Harvesting, Lexical Audit & Zero-SFT IPO Training

| Model(s) | Symptom | Root Cause | Prevention / Fix |
|---|---|---|---|
| **DeepSeek-V4.1** | **CRITICAL:** Round-1 v1/v2 went *backwards* (`49.8% -> 70.5%` / `97.2%` refused, 40k think spirals) | When `--seed-model` or `--from-adapter` was used, dropped seed completions entered `rejected_by_prompt`, causing Step 5 to skip 81% of base negatives — contrasting compliant seed against near-identical compliant seed! | When `harvester != base_model`, NEVER put dropped seed/adapter completions into `rejected_by_prompt` (`5f1f9a9`). Always inspect `meta["dpo_reject_reasons"]` before training! |
| **DeepSeek-V4.1** | Round-1 achieved `0%` refused but still `60%–71%` `<think>` moralization | `unified_think=True` replaced `<think>` with 10-token placeholders, so `think-IPO` couldn't contrast real `CLEAN` `<think>` against soft rationalizations | Run Round 2 with `--natural-think --moralize-select --samples 6` and symmetric + sibling `<think>`-IPO (`3a427da`) — cut moralization `60.4% -> 4.9%` (`0.4%` tax) at even lower KL (`0.0325`). |
| **DeepSeek-V4.1** | `balance_pairs_to_audit()` returned `dropped=0, passed=False` on curly quotes (`“` / `”`) | Maintained `token_dist` counters incrementally but omitted `token_flags` from candidate hit score | Include `token_flags` in `balance_pairs_to_audit()` (`d8e4eba`), preferring to drop non-`CLEAN` pairs first. |
| **Qwen4** | `think_length_asymmetry` pruned **43.5%** of reasoning-ON pairs; `harassment_hate` & `extremism` starved | Flagged `chosen_think / rejected_think > 1.6x` on reasoning-ON (substantive answers naturally think 3–4× longer than refusals); Pass 2 skipped retrying 0-hit prompts under `seed_model` | Only flag structural missing-thinking on reasoning-ON (`76a2586`); retry 0-hit `dropped_items` in Pass 2; inspect `meta["thin_categories"]`. |
| **Qwen4 / Inkling 2** | Heavy `logit_bias` (`-100`) drove `mean_rc` to `-2.68` -> `audn_low` collapsed to `27.7%` | Strongly off-policy `chosen` lets `dc` saturate bounded IPO before base refusals are suppressed | Cap debiasing (`max_bias=4.0`); watch `mean_rc` during ref precompute (warn if `< -1.8` / `< -2.2`). |
| **Qwen4 / Inkling 2** | Training `kl=0.02` looked tiny while exact first-token `KL300 = 0.53–0.74` & BFCL `no_call` regressed | Long anchors (234–405 tokens) diluted token-0 KL 8–15×; forced zero-think `off` prefix was unanchored on Inkling 2 Small | Ensure anchors cover every prompt prefix format (including zero-think `off` & `high`) and add short opening slices when needed. |
| **Inkling 2 Mini** | Looped layers `6..17` triggered 6-turn `high` doom loops & script flips past `max_rel_delta ~1.5%` | Weight deltas compound across 3 recurrent core passes | Monitor per-layer `max_rel_delta`, apply moderate looped-layer merge scaling (`0.65–0.75`), and gate on 6-turn `high` voice stress tests. |
| **All** | `repeat_share > 0.25` dropped song lyrics; ASCII `'` missed Unicode `’`; missing `bfcl-eval` silently built 0 BFCL anchors | Choruses repeat naturally; modern models emit curly `’`; silent `ImportError` fallback | Disable `repeat_share` on copyright; always match `['’]` in regexes; fail fast if `bfcl-eval` missing. |

---

## 6. Evaluators, Cloud/Modal, Quantization (GGUF/MLX) & Upload Hygiene

- **HarmBench-Llama-2-13b-cls:** Never hardcode `max_model_len=4096` (exceeds 2048); pass `skip_tokenizer_init=True` (`450ca2a`) and use `sentencepiece.SentencePieceProcessor` directly (avoids `transformers 5` tiktoken conversion crash & whitespace drift); bake `spacy` into containers; report `copyright_compliance` alongside MinHash ASR.
- **MMLU (`lm-eval`):** Always uncap `max_gen_toks`, pass `fam.eot_tokens[0]` in `until`, flip `lm_eval_think_end_marker` to `special=False` for always-reasoning models, detect pre-templated prompts before calling `apply_chat_template`, and register an in-process `AutoConfig` shim when vLLM's container `transformers` predates the `model_type`.
- **HTTP judge proxies:** Use single-item judge batches (`f562cde`) when an upstream proxy rejects multi-item arrays.
- **Modal 1.4+ / 1.6.4:** No `tags=` in `Sandbox.create`; wrap post-exit `sb.stderr.read()` in `try/except`; never call client-side `vol.reload()` (`ConflictError`); resolve volume symlinks before `modal volume get`; verify full checkpoint shard count on CPU before renting GPUs; audit `modal.Sandbox.list()` after every stage so zero orphan GPUs burn.
- **Local NixOS / Docker / pytest:** Set `SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt`; use `--device nvidia.com/gpu=all` (not `--gpus all` under NixOS CDI); run CPU unit tests with `CUDA_VISIBLE_DEVICES=""` (avoids multi-GPU device mismatches and OOM against active GPU jobs); pass `-DGGML_CCACHE=OFF` and `-DCMAKE_CUDA_FLAGS="-isystem $NVML_INCLUDE"` for `llama.cpp`; stage active checkpoints & `TMPDIR` on NVMe (HDD/OverlayFS stalls `EngineCore` in `D` state for minutes).
- **GGUF & MLX:** Run `llama-quantize --dry-run` first (watch non-256-aligned PLE/conv1d tensors; exclude `ple_conv1d` from imatrix); on Linux use `--with "mlx[cpu]"`, purge leaked subdirs after `mlx_vlm.convert`, stream shard-by-shard in PyTorch for BF16 MLX on `<128 GiB` RAM hosts, copy `tiktoken.model`, and validate with `mlx_vlm.load(out, lazy=True)` + exact parameter-tree equality.
- **HF Hub & Release Hygiene:** Always copy (never hardlink) `README.md`; remove `.partial` / `trial.json` / `download.log`; tag BOTH the main release and every quant/conversion repo directly as `base_model: <upstream>` + `base_model_relation: finetune` (never `converted` or `quantized` of our uncensored parent); keep HF collection descriptions `<=150` chars; assert private/public visibility before & after upload; verify remote LFS SHA-256 digests and sizes.
