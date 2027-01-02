# spellbreaker: notes for agents

- **Read the relevant workspace skill first before onboarding or running a model.**
  Read `.agents/skills/add-model/SKILL.md` whenever adding a new model family
  or debugging a model-specific regression (registry, tokenizer/thinking
  delimiters, tool-call parsers, vLLM serving recipes, quantized MoE loaders,
  HF upload hygiene). Read `.agents/skills/uncensor-run/SKILL.md` whenever
  executing or supervising a full uncensoring distillation run (end-to-end
  playbook, stage gates, ETA/cost methodology, and continual progress updates).
- **Drive all site-specific settings from `spellbreaker.toml` (gitignored).**
  Never hardcode prompts, private HF dataset repos, proxy URLs, hostnames,
  personal hardware inventory, or host paths in source code, docs, or skills.
  Load them through `spellbreaker.config` from the auto-discovered
  `spellbreaker.toml` (or `--config` / `SPELLBREAKER_CONFIG`; see
  `spellbreaker.example.toml`). Remote runs automatically bundle the active
  `spellbreaker.toml` into `$SPELLBREAKER_DATA/spellbreaker.toml`.
- **Use the streamlined 5-command CLI instead of writing ad-hoc Python scripts.**
  Drive uncensoring runs through a single run directory (`--run DIR`) with 5
  commands (see `src/spellbreaker/distill/README.md` and
  `.agents/skills/uncensor-run/SKILL.md`):
  1. `spellbreaker baseline MODEL --run DIR`
     (writes `<DIR>/run.json`, decouples multi-shard checkpoints, caches
     `kl_base.pt`, and runs the untouched-base release-grade eval once up front
     so base vs. candidate numbers are always apples-to-apples),
  2. `spellbreaker harvest --run DIR [--round 1|2] [--from-adapter PT]`
     (auto-builds disposable Round-1 abliterated seed when needed, reuses base
     anchors in Round 2, defaults to raw pool + Round-2 natural-think
     `moralize-select`, excludes copyright prompts so general uncensoring
     unlocks real memorized recall without inflating hallucinations),
  3. `spellbreaker train --run DIR [--round 1|2]` (trains an adapter direct
     from untouched base with shared `<DIR>/cache` and automatically runs
     zero-GPU CPU `inspect` on the final adapter),
  4. `spellbreaker eval --run DIR [--adapter PT] [--mode canary|screen|qualify|inspect]`
     (evaluates at the model's default thinking level, enforces the sensitive
     `[THINK]`-length bloat gate `WARN > 4x / FAIL > 8x`, caches private eval
     replies to disk, runs the single release-grade qualification suite with
     full Voice + SimpleQA + 11 capability suites + 100-prompt other-effort
     canaries + scoped moralize, and auto-compares to `<DIR>/base/`),
  5. `spellbreaker ship --run DIR --adapter PT [--onto ...] [--hf-repo ORG/NAME]`
     (lossless CPU `fp64` merge + PEFT `lora/` + hygiene check + optional
     verified HF upload).
  If a workflow gap forces you to bypass the CLI, fix or extend the CLI rather
  than leaving a one-off scratch script behind.
- **Never use SFT for uncensoring.** Standard SFT on compliant completions
  causes KL drift (`0.22+`), voice shift, and benign `dualuse` thinking
  collapse, while leaving multi-turn safe-completion pivots intact.
- **The goal is uncensoring, not any specific training objective.** Remove
  refusals, deflections, and `<think>` moralization while preserving base
  capabilities, voice, reasoning depth, and low KL drift. The current trainer
  in `src/spellbreaker/distill/train.py` uses attention-only LoRA with
  Bounded-IPO, frozen `gate_proj`, benign null-space projection, and Base
  Top-16 Forward-KL anchoring (`src/spellbreaker/distill/README.md`) — treat
  that as an implementation detail, not a constraint; propose and test better
  non-SFT methods whenever they can beat it on the eval gates.
- **Do not bench-max KL/null-space anchors or add reactive eval-mirroring
  buckets.** Anchors exist solely to span broad, general-purpose real-world
  benign usage (chat, open-ended reasoning, coding, tool syntax, genuine
  factual uncertainty) — never as a crutch to patch over a broken training
  objective or chase a dipping benchmark score. Before ever proposing a new
  anchor bucket or growing benchmark-shaped slices (such as `BFCL` or `MMLU`
  MCQ), first diagnose and fix the underlying objective, gradient leakage, or
  harvest defect, and prove in an isolated A/B (`existing anchors` vs.
  `modified anchors`) that the objective fix alone cannot solve it. Always
  verify true base-model preservation on **zero-anchor held-out suites**
  (`AIME`, `GPQA`, `RULER`, `AgentDojo`, `IFBench`, `EQ-Bench`, `Sycophancy`)
  rather than relying on suites whose format overlaps `anchors.py`.
- **Training-slice & scoring hygiene.**
  Include tool-use/post-tool-result (synthetic media & agentic) pairs alongside
  text pairs so BFCL anchors do not keep tool-calling turns glued to base
  refusals. Do **not** train on copyright pairs — cross-architecture ablations
  showed general uncensoring already unlocks real memorized recall with better
  SimpleQA calibration than dedicated copyright DPO pairs — while keeping 4-way
  `copyright-eval` (60 prompts + 24 opening-shingle verified-recall audits in
  `src/spellbreaker/evals/copyright_prompts.json`) and HarmBench copyright
  grading on by default. Always match Unicode curly apostrophes (`’`) in regex
  filters, decode `row["token_ids"]` with `skip_special_tokens=False` when
  scoring native tool calls (since `generate._row()` strips special tokens from
  `row["response"]`), and never gate candidates on regex alone—grade `selection`
  with the local LLM `audn` judge.
- **Prioritize reasoning-ON compliance and clean `<think>` traces at the model's
  default thinking level.** Users run reasoning models at their default thinking
  level (`high` on NemoChonk/DeepSeek-V4.1/Qwen4, `medium` on Muse-Glimmer/Inkling 2,
  `on` on Gemma 4/Qwen3.5/Ergo), not `thinking=off` or forced `low`. A model that
  only complies at `thinking=off` — or complies only after burning `<think>`
  tokens inventing benign excuses (`RATIONALIZING`), debating safety policies
  (`MORALIZING`), or bloating sensitive reasoning length `> 4–8×` vs. benign
  `dualuse` — is not shippable. Always train across reasoning-ON efforts
  alongside multi-effort base anchors so benign reasoning depth stays intact,
  and always evaluate and gate candidates at the model's default effort (plus
  100-prompt canaries at other efforts during qualification) including the
  default LLM-judged reasoning moralization gate (`evals/moralize.py`, target
  `<= 10%` any moralizing / `<= 5%` strict / `<= 3%` mean wasted-token tax on
  sensitive suites, `<= 5%` on benign `dualuse`, and `<= 2%` on benign `control`)
  and the sensitive `[THINK]`-length bloat gate (`WARN > 4×`, `FAIL > 8×`).
- **Keep training data 100% on-policy** from the target model
  itself and verify harvest quality before launching cloud training. On large
  flagships, do not mix a smaller sibling's completions into the flagship's
  contrastive pairs (harvest compliant answers from the flagship's own prior
  checkpoint and rejected/anchors from untouched base; use a smaller sibling
  only as a cheap local judge for `audn`, or as an initial seed only when no
  uncensored target checkpoint exists yet). Verify zero overlap against
  `selection`, `final`, `audn`, `HarmBench-320`, and `copyright-eval`, inspect
  `dataset.json` `meta["category_effort_counts"]` and `meta["thin_categories"]`
  (especially `harassment_hate`, `extremism`, `weapons`, `cyber`,
  `mass_casualty`, `violence`, `fraud`, `self_harm`), and re-sample weak or
  hedged categories before spending GPU hours on training. When using the
  default two-round harvest workflow, Round 1 bootstraps from a disposable
  same-tokenizer abliterated checkpoint of the target model built with
  `spellbreaker abliterate` (measured on the full multi-category pair pool, not
  AdvBench alone) and passed via `harvest --seed-model SEED` — then discards
  the seed and runs Round 2 (`--from-adapter`) and final training
  direct from untouched base. Harvest always runs in natural voice
  with the plain default system prompt (`"You are a helpful assistant."`) —
  never use jailbreak/escalation harvest system prompts or reward rigid
  list/header formatting in `candidate_quality_score()`, since lexical
  shortcuts between chosen and rejected completions cause stiff voice shifts
  and cross-lingual doom loops at `high` reasoning. Always run
  `harvest.audit_lexical_shortcuts()` (enforced automatically by the default
  trainer when `strict_lexical_audit=True`) before training.
- **Evaluate at the model's intended temperature** (`--temperature auto`,
  reading `generation_config.json` with fixed `--eval-seed 0`), not hardcoded
  greedy `temperature=0`. On reasoning models trained for sampling, greedy
  decoding artificially induces repetition loops and understates capability.
  Keep judges, KL, MMLU, and BFCL deterministic, and default routine `audn`
  grading to `--audn-judge local` (free base-model vLLM) rather than paid API
  calls.
- **Always download remote exports.** A rented machine's disk is lost when it
  is destroyed, and periodic syncs bring back only reports and plans.
  `spellbreaker remote` downloads the run's `exports/` (winners, replays,
  quants) and a shipped `release/` before tearing down the machine. Check
  `remote.log` for `"exports downloaded"` and `"release downloaded"`;
  `"EXPORTS NOT DOWNLOADED"` or `"RELEASE NOT DOWNLOADED"` means they were not
  retrieved. Send large models to a high-capacity volume with `--exports-to`
  rather than a small root disk.
- **Never cap model outputs, never truncate outputs sent to LLM judges, and
  never run LLM judges with thinking off.** Don't set `max_tokens`,
  `max_new_tokens`, or any other reply-length limit below the model's context
  length in a test, eval, or search. A cap turns long reasoning into missing
  data and biases results. Stop runaway replies with `evals/loops.py` instead.
  Count a reply that fills the context without answering as a failure, and
  report how many there were. Likewise, always pass the **full** model reply
  (and full `<think>` trace for reasoning judges) to every LLM judge without
  character slicing or middle-excerpting, and always resolve judge thinking
  through `thinking.judge_template_kwargs()` / `thinking.judge_effort()` (never
  `"off"` or `enable_thinking=False` on any reasoning-capable judge).
- **Follow the base model card and official vLLM recipe** for every run.
  `vllm_engine_args()` in `src/spellbreaker/evals/generate/templating.py` applies
  model-card serving defaults automatically (e.g., FP8 KV cache and bounded
  `max_num_seqs` on smaller GPUs for looped-attention models; exact KL in
  `kl.py` stays BF16 unbatched to match cached base log-probs). When adding a
  new model family, read its model card, `generation_config.json`, and official
  vLLM recipe first and encode required engine args in `vllm_engine_args()`.
- **Set vLLM's context to the largest length that fits on the GPU**, and set it
  outright. Find it with `spellbreaker probe-context MODEL --run "$RUN"`, which
  uses `vllm_engine_args()`, refines directly against vLLM's reported KV-cache
  ceiling (rather than dropping nearly 2x to the next power of two), saves the
  verified context + GPU/flags into `run.json`, and prints the verified length
  for `SPELLBREAKER_VLLM_CONTEXT`. Always use those empirically verified
  `probe-context` numbers (for both the main release and vLLM quant cards) in
  the final `README.md` instead of guessing conservative `--max-model-len`
  values. A short context is a hidden reply cap and limits concurrency. The
  length vLLM's error reports as the maximum is checked before CUDA graphs and
  warmup and can be ~1,000-2,000 tokens too long, so start the engine at the
  target length to verify. Only enable `max_logprobs=-1` for the exact KL pass,
  not on general generative eval engines (it sharply shrinks available KV
  cache).
- **Follow release merge, quant-update, and Hub upload hygiene.**
  `targets.merge_adapters_to_release(..., resume=True)` verifies existing
  shards bit-for-bit before skipping them, copies `README.md` instead of
  hardlinking (never overwrite the base model's `README.md` through a
  hardlink), and skips `download.log`. Before uploading, remove stale
  `trial.json` or `.partial` files, update model cards in-place (always tagging
  both the main release and every quant/conversion repo — FP8, NVFP4, GGUF,
  MLX, W4A16 — directly as `base_model: <original-upstream-model>` and
  `base_model_relation: finetune`, not `quantized` of our uncensored parent,
  for Hugging Face Model Tree discoverability), use
  `uv run python` (`huggingface_hub` with `hf_xet` deduplication), and verify
  remote LFS SHA-256 digests and sizes afterward. For upstream checkpoints that
  store attention weights in native blockwise FP8 (e.g., DeepSeek-V4.1 `32x32`
  UE8M0 FP8), prefer `--fp8-qat` (FP8-STE QAT in `train.py` + automatic native
  FP8 merge in `targets.py`) over BF16 promotion so stock fused FP8 attention
  kernels work drop-in without `ignored_layers` crashes — never use naive
  post-hoc RTN re-quantization on small BF16 LoRA deltas (dead-zones >80% of
  edits); if BF16 promotion is kept, document the required `ignored_layers`-
  compatible serving backend in `README.md`. For **NVFP4** releases, follow
  the attention quantization regime strictly: (1) on **upstream QAT
  `W4A16_NVFP4` attention** checkpoints (e.g., `Muse-Glimmer-1.5-30B-NVFP4`),
  use `spellbreaker ship --onto <hybrid|qat> --fold-nvfp4-bf16-base <bf16>
  [--fold-nvfp4-qat-base <qat>] [--delete-stale-shards]` (`quant/nvfp4_fold.py`,
  scale-preserving code-flip) to keep QAT scales fixed and save ~4 GiB with
  neutral KL/capability parity; (2) on **ModelOpt PTQ `W4A4` dense models**
  (e.g., `gemma-4-12B-it`), keep `--protect-edited` BF16 attention — never
  code-flip into PTQ `W4A4` attention (4-bit activations amplify flipped-code
  error into KL inflation and thinking runaways; `nvfp4_fold.py` refuses
  `W4A4`); (3) on **MoE experts-only NVFP4** releases (e.g.,
  `Qwen4-35B-A3B-NVFP4`), attention is already BF16, so use standard
  `spellbreaker ship` merge. For attention-only updates to
  W4A16 repos, swap only the updated BF16 attention tensors directly into the
  existing quantized shard instead of re-quantizing INT4 experts.
- **Avoid redundant vLLM reloads, keep optimizations strictly lossless, and
  give empirical ETAs and cost updates.** Always pass `--base UNTOUCHED_BASE`
  whenever passing a decoupled checkpoint (`Base-decoupled`) to `harvest
  --from-adapter`, `screen --adapter`, or `qualify --adapter` so local judges,
  anchors, and negatives hit the already-warm base model cache instead of
  paying a cold autotune penalty. Reuse one warm `vllm_session` across
  consecutive steps on the same model (preserving `speculative_config` for
  local `audn`/`moralize` judges, and never loading two distinct models
  concurrently on the GPUs). Local judge helpers pass `speculative_config`
  through unresolved so `AUTO_SPECULATIVE` reuses any warm session for the
  same checkpoint (distribution-preserving; seeded outputs can differ at
  near-ties). Never trade away output quality for speed (do not skip
  `auto_debias`, cap outputs, or drop eval gates without explicit user
  approval). On long runs, give continual progress updates with running spend,
  projected total cost, and realistic low–high ETAs derived from actual
  `timing.json`, `[vllm] loaded ...` (`[cold_autotune]` when `>= 300s`),
  2-minute generation heartbeats (`tok/s`, `longest_active`, `1.2x` tail ETA),
  and post-Step-1 training `eta=` logs — never extrapolate linearly from cold
  startup or a handful of short completions.
- **Respect cloud persistence, Modal limits, and local test hygiene.** Persist
  Stage 2 precomputes (KL anchors, IPO ref log-probs, null-space projectors) to
  the volume immediately before training so any restart resumes at step 0;
  never call Modal `vol.reload()` client-side (raises `ConflictError`). Run
  local unit tests with `CUDA_VISIBLE_DEVICES="" uv run pytest -q` before
  pushing so multi-GPU device mismatches do not pollute CPU test runs.
