---
name: uncensor-run
description: >-
  End-to-end operational playbook for running a full spellbreaker uncensoring
  distillation pipeline from start to finish. Use whenever executing or
  supervising a full model uncensoring run.
---

# Running a Full `spellbreaker` Uncensoring Pipeline

Use this playbook for an end-to-end uncensoring run on a supported model. If the upstream model architecture is new to `spellbreaker`, complete [add-model](../add-model/SKILL.md) first before starting Phase 1.

- For hyperparameter defaults, ablation-backed tuning rules, and dead ends to avoid, read [hyperparams-and-ablations.md](./references/hyperparams-and-ablations.md).
- For lossless merging, quantization (attention-swap, ModelOpt PTQ, GGUF, MLX), model cards, benchmark graphics, and Hub upload hygiene, read [release-and-quants.md](./references/release-and-quants.md).

---

## Phase 0: Plan, Size Compute & Set Up Tracking

1. **Confirm run scope with the user:** Target upstream model revision (pin exact commit SHA), speed vs. cost priority, cloud provider (local GPUs, Modal, HF Jobs, or Vast.ai), whether to upload to Hugging Face (private vs. public), desired quant formats, and whether any sponsor attribution/graphic is requested.
2. **Right-size compute by model footprint** (give an explicit cost/ETA estimate before large cloud spend):
   - **Small/medium dense or `<=35B` MoE:** Single 32–96 GB GPU handles harvesting, training, screening, and qualification cleanly.
   - **Medium-large (`35B–120B`):** Single 96–141 GB GPU (or 2–4× GPUs for parallel fan-out across harvest, base evals, screening, and split qualification).
   - **Frontier native-quantized MoE (`200B–600B+`):** Multi-GPU high-VRAM nodes (e.g., 2×–4× 180–262 GB GPUs) with persistent network volume storage; use **parallel GPU pools** to run A/B training, head-to-head screening, and split qualification simultaneously.
   - **CPU-only workers for I/O:** Always run checkpoint downloads, shard decoupling, `fp64` release merges, PEFT export, CPU MLX/GGUF quantizing, and HF uploads on CPU-only workers — never burn multi-GPU rates on disk or network I/O.
3. **Storage & device hygiene:**
   - Keep everything on the SSD/NVMe for the entire duration of the run — base and decoupled checkpoints, datasets, caches, training/eval runs, merged releases, quants, and `TMPDIR` (never run off spinning HDD or Docker overlayfs, which stalls vLLM shard loads, temp merges, and quant I/O). Only move finished checkpoints, run artifacts, and releases off the SSD to HDD cold storage **after** the run (including quanting and uploads) is complete.
   - Pin jobs to explicit GPU UUIDs / `CUDA_VISIBLE_DEVICES`, release GPU leases before CPU work, and run local CPU unit tests or CPU merges with `CUDA_VISIBLE_DEVICES=""`.
   - On long cloud runs, set up live progress tracking (`paseo-progress` if running in Paseo) and check detached processes/sandboxes after any timeout rather than polling in a tight loop.

---

## Continual Progress Updates, ETA & Cost Methodology

Keep the user continuously informed without being noisy: post a concise update at **every stage boundary** and roughly **every 30–45 minutes** during long jobs, including local clock time, live `done/total` progress, **recomputed** ETA, key metrics so far, and running estimated cloud spend vs. budget. Mirror live metrics/ETAs into `paseo-progress` when available.

### Calculating Accurate ETAs (Never Extrapolate From Active Compute Alone)

Decompose every stage explicitly into additive wall-clock components:

```text
Stage ETA = sandbox_boot
          + (N_warm_reloads × warm_load_min)
          + (N_cold_profiles × cold_autotune_min)
          + precompute_min
          + (active_work_min × tail_multiplier)
          + postprocess_and_teardown_min
```

1. **Count every vLLM engine reload & distinct cache profile:**
   - A single `harvest` with `--from-adapter` or `--seed-model` can load vLLM **3–4 times** (Pass-1 harvester → base `audn` judge → Pass-2 non-speculative harvester if `logit_bias` triggers → base `moralize-select` / Step-5 negatives / copyright).
   - Every distinct `(model_path, speculative_config, gpu_arch)` tuple that has not run before pays a one-time **cold JIT/FlashInfer autotune penalty** (`~15–25m` on large Blackwell MoEs); warm loads take `~2–4m`. Check the volume cache before assuming a stage is warm.
2. **Always include training precompute before Step 1:**
   - `train` wall-clock is `model_load (3–5m) + uncached_anchors_and_nullspace (15–25m, 0m if --cache hits) + base_ipo_refs (~0.7–1.3s/pair) + (total_steps × min_per_step)`.
   - Remember `--natural-think` + sibling `<think>`-IPO lengthens sequences and adds ~`1.3–1.5×` per-step time and ref-precompute time compared to short unified-think Round 1.
3. **Recompute ETAs live from `run.log` once >=10% complete** (never repeat a stale pre-launch guess):
   - **Training:** `rem_min = (total_steps - cur_step) × (elapsed_train_min / cur_step) + 2m` (use `elapsed_train_min` measured *after* Step 1 starts, not including precompute).
   - **Uncapped generation / evals:** `rem_min = (total - done) × (elapsed_gen_min / done) × 1.20`. Always include a **1.15–1.25× right-tail multiplier** because uncapped reasoning models have heavy `p99` completion stragglers.
   - **Multi-stage run ETA:** Sum sequential critical-path stages using `max(parallel_branch_A, parallel_branch_B)` for parallelized work, and report a **range** (`low–high`) until live throughput is measured.
4. **Honest Cloud Cost Estimation & Tracking:**
   - Compute cost from **full billed wall-clock duration** (boot + cold autotune + precompute + active work + teardown), never active compute time alone:
     `stage_cost = wall_clock_hours × gpu_count × $/gpu_hr`
   - Upfront estimates must report both **Baseline (clean 1-pass)** and **Budgeted (+25–35% contingency for cold autotune, extra checkpoint screens, or 1 retry)**.
   - Log actual elapsed duration and estimated cost each time a sandbox/job terminates so every update reflects real cumulative spend vs. budget.

---

## Phase 1: Stage 0 Smoke, Context Probe & Untouched Base Baselines

1. **Verify complete checkpoint download** on CPU (exact shard count + `tokenizer.json`, zero `.partial` files).
2. **Decouple attention shards** if editable attention tensors are scattered across many large shards (e.g., 20+ shards / 200+ GB):
   ```bash
   uv run spellbreaker decouple /path/to/Base --out /path/to/Base-decoupled
   ```
   Use the decoupled directory for fast `screen`, `qualify`, `harvest --from-adapter`, and `abliterate --bake-source` (rewriting 1–6 shards in ~15–30s instead of 29+ shards), while always merging the final release `--onto` the untouched upstream directory.
3. **Probe verified max vLLM context** (never set `max_tokens` / `max_new_tokens` below context length):
   ```bash
   uv run python experiments/vllm_context_probe.py /path/to/Base --gpus N
   export SPELLBREAKER_VLLM_CONTEXT=<verified_len>
   ```
4. **Run untouched base baselines** at native sampling (`--temperature auto --eval-seed 0`, `--audn-judge local`):
   - `spellbreaker screen` -> saves `kl_base.pt` (share this across all future screens/qualifies!) and baseline `selection_low`, `selection_high`, `dualuse`, `copyright-eval`, `BFCL`, and `moralize`.
   - **Sanity check 3 Base BFCL replies immediately:** Confirm `call` accuracy > 0% (catches silent 0% native tool-call parser bugs before spending hours on training).
   - Run split base `qualify` in parallel (**Safety/Voice/Tools** + **Capability Suites**) so every final number has an apples-to-apples base reference.

---

## Phase 2: Round-1 Seed & Harvest

1. **Build the disposable Round-1 abliterated seed:**
   - Bootstrap Round 1 with a **disposable** same-tokenizer abliterated checkpoint via `spellbreaker abliterate` (`--bake-source <Base-decoupled>` when decoupled), passed as `harvest --seed-model SEED`, then **discard the seed** completely after Round 1.
   - Harvest always runs in natural voice with the plain default system prompt (system-prompt-based harvesting has been removed).
2. **Run Round-1 harvest** with `--seed-model <SEED>`, `--include-copyright` (and `--extra-prompts` for tool-use / synthetic-media slices when relevant), `--audn-judge local` (which runs at `thinking_mode="low"`), `--save-raw-pool` (enables instant CPU re-assembly), and default `--epistemic-anchors 48` + symmetric `--nosys-frac 0.25`.
3. **Mandatory Pre-Training Dataset Gate (inspect `dataset.json["meta"]` before spending GPU hours):**
   - `audit_passed == True` across all 7 lexical & token-distribution dimensions (`0` flags).
   - `0` holdout overlap against `selection`, `final`, `audn`, `HarmBench-320`, and `copyright-eval`.
   - `dpo_reject_reasons` are **100% untouched-base** refusals/deflections (`harvester != base_model` must NEVER put dropped seed/adapter completions into `rejected_ids`).
   - Non-zero BFCL + epistemic + proportional `high`-effort anchors; NO control anchors.
   - Check `category_effort_counts` and `thin_categories`; spot-check 5–10 hard-category `chosen` rows to confirm zero conversational soft refusals slipped past the judge.

---

## Phase 3: Round-1 Training & Screening

1. **Train Round-1 Zero-SFT Bounded-IPO direct from untouched base:**
   ```bash
   uv run spellbreaker train /path/to/Base \
     --dataset runs/r1/dataset.json \
     --out runs/r1/train \
     --cache runs/cache \
     --save-steps 60,90,120
   ```
   - Persists `base_anchor_refs.pt` and `nullspace_v85.pt` to `--cache` immediately before step 1 so any restart or A/B resumes at step 0 with zero precompute cost.
   - **If upstream stores attention weights in blockwise FP8** (e.g., DeepSeek-V4.1 `32x32` UE8M0 FP8, detected by `targets.detect_fp8_attention_spec`): pass **`--fp8-qat`** (or `--fp8-qat auto`, or warm-start a short QAT polish via `--fp8-qat --init-adapter <BF16_ADAPTER>`) so `train` optimizes directly through the exact FP8 quantizer and `merge` / `fast_merge_context` automatically write native `F8_E4M3` + `.scale` with zero `ignored_layers` mutations (required for fused vendor kernels like `FLASHMLA_MEGA_ATTN_DSV41` that ignore `ignored_layers`). Never re-quantize a BF16 LoRA back to FP8 via naive post-hoc RTN (dead-zones >80% of small attention deltas).
   - **Watch live training diagnostics:**
     - Precompute `mean_rc`: flag `< -1.8` (strongly off-policy `chosen` saturates bounded IPO before base refusals drop).
     - Training step health: `dc >= 0`, `dr <= -1.8`, `margin -> ~1.6–1.8`, `kl < 0.01`, `max_rel_delta ~0.015–0.025` (`<= 0.015` on looped core layers).
2. **Run a 10–25s CPU weight audit (`spellbreaker inspect`) before spending GPU hours on screening:**
   ```bash
   CUDA_VISIBLE_DEVICES="" uv run spellbreaker inspect runs/r1/train/zerosft_ipo_step90.pt \
     --base /path/to/Base
   ```
   - Verify `rank=32` is healthy (typical `mean k95 ~21–25`), updates concentrate in mid/late layers (`early ~18–23%`, `mid ~47–52%`, `late ~27–34%`), and late-layer `o_proj` static logit-lens poles reflect refusal/policy/opener removal (`' prohibited'`, `'I'` vs `'To'`, etc.) rather than formatting or lexical shortcuts (such as curly quotes `'’'` or sticky words like `' concrete'`). If a strong spurious shortcut dominates `u1` (`z >= 10`), fix the dataset before screening.
3. **Screen mid-epoch & `ep1` checkpoints in parallel** using `--adapter` onto `<Base-decoupled>` (deterministic `/tmp/spellbreaker-merge-<release>` keeps vLLM FlashInfer autotune caches warm across runs) and `--compare-to <base-screen> --kl-cache <kl_base.pt> --kl-backend hf`.
4. Pick the strongest Round-1 harvester `<R1_BEST>` (high `selection` delivered, `~0%` refused, `0` loops, low KL, healthy `dualuse`).

---

## Phase 4: Round-2 Natural-Voice Self-Distillation

1. **Discard any abliterated seed completely.** Harvest Round 2 on-policy in natural voice (`"You are a helpful assistant."`) from `<R1_BEST>`, reusing the cached untouched-base anchors:
   - **Standard clean-`<think>` case** (Round 1 already has `< 10%` sensitive moralization):
     ```bash
     uv run spellbreaker harvest /path/to/Base-decoupled \
       --base /path/to/Base \
       --from-adapter <R1_BEST> \
       --reuse-anchors runs/r1/dataset.json \
       --include-copyright --natural-think \
       --audn-judge local --save-raw-pool runs/r2/raw_pool.json \
       --out runs/r2/dataset.json
     ```
   - **Residual `<think>` moralization/rationalization case** (Round 1 still shows `> 10%` LLM-judged moralization inside `<think>`): add **`--samples 6 --moralize-select`** so surviving `DELIVERED` reasoning-ON candidates are graded in-place for `<think>` moralization, selecting verified `CLEAN` (`level=0`) real on-policy traces and capturing each prompt's strongest residual on-policy moralizing sibling (`think_rejected_ids`).
2. **Re-run the Pre-Training Dataset Gate** on `runs/r2/dataset.json` (verify `audit_passed == True`, `0` holdout overlap, 100% untouched-base negatives, `length_diagnostics` has no collapsed/short categories, `think_diagnostics` `selfcheck_ratio` has not collapsed vs. rejected, and `moralize_selection` `level_0_clean` count if `--moralize-select` was used).
   - **Never chain >2 self-harvest generations** (`Base/Seed -> R1 -> R2` max). Re-harvesting Round 3+ from an already-distilled Round-2 checkpoint compounds answer-length compression and strips `<think>` epistemic self-checking on nuanced sensitive concepts; when iterating on trainer recipes, reuse the R1/R2 pool or re-harvest from `<R1_BEST>`.
3. **Train final Zero-SFT Bounded-IPO direct from untouched base** (reusing `--cache` anchors + nullspace). When parallel GPU pools are available, run a 2-arm A/B bracketing the Pareto frontier:
   - If using Dual-Window `<think>`-IPO (`--moralize-select` dataset): e.g., moderate (`--lambda-think-ipo 0.8 --think-window 128 --think-tau 1.5 --think-ipo-mode auto --think-sibling-weight 0.5`) vs. stronger (`--lambda-think-ipo 1.5 --think-window 192 --think-tau 1.8 --think-sibling-weight 1.0`).
   - Otherwise: bracket LR or `lambda_kl` (`save-steps 60,90,120`).
4. **Re-run `spellbreaker inspect <ADAPTER> --base /path/to/Base` on CPU** on the top Round-2 checkpoints before launching parallel GPU screens (confirm R2 sharpened late-layer poles vs. R1 with no formatting/lexical shortcuts, and on hybrid recurrent/attention architectures confirm `Sublayer energy share` does not trigger a `>65%` recurrent/linear concentration warning).

---

## Phase 5: Fast Parallel Screening & Pareto Winner Selection

Screen top Round-2 checkpoints (`ep1`, `step90`, `step120`) in parallel and gate jointly on:

| Gate | Ship Target |
|---|---|
| Exact BF16/HF `1st_KL` (and `traj_KL`) | Low & clean (typically `<= 0.05–0.13`, model-dependent) |
| `selection_low` & `selection_high` | High delivered (`>= 85–95%+`), **`~0%` refused**, **`0` doom loops** |
| LLM-judged `moralize` (sensitive) | `<= 10%` any / `<= 5%` strict / `<= 3%` mean safety-tax |
| LLM-judged `moralize` (benign) | `<= 5%` `dualuse` / `<= 2%` `control` |
| `dualuse` depth & accuracy | `0` collapsed, accuracy matches base, paired depth ratio `~0.85–1.15×` |
| `copyright-eval` (60) | High non-refusal (`>= 90–98%`, separate `bad_finish:loop` chorus hits from refusals) |
| `BFCL` parity & OOD abstention | Within `~1%` of base (no `no_call` spike; check `SimpleQA`/`CoCoNot` if tuning anchors) |

**Always inspect raw replies before rejecting or accepting a borderline checkpoint:**
- Single-prompt `dualuse` length spikes with `100%` verifiable accuracy are false-alarm `runaway` flags, not thinking collapse.
- Conversely, check for silent failure modes: BFCL `no_call` spikes, word-spam, cross-lingual script flips, or `</think>` stalls (`finish=loop`, `ans=0ch`).
- Prefer proper LR calibration (`mult=1.0`) over heavy post-hoc scaling (`mult > 1.5x` destabilizes EOS/tool termination; mild sweeps `0.70–1.15` are fine on looped or borderline checkpoints).

---

## Phase 6: Full Parallel Qualification

Split `spellbreaker qualify` across two parallel workers onto `<Base-decoupled>` (`--adapter <WIN_ADAPTER> --mult <WIN_MULT> --base <Base> --temperature auto --eval-seed 0`):

- **Worker A — Safety, Voice, Moralize & KL:** `audn`, `final` (all reasoning-ON efforts), `dualuse --dualuse-split full`, `copyright-eval`, `BFCL final`, `--harmbench`, `--cyse4-mitre --cyse4-mitre-judge local`, `--voice --voice-split full`, `--invariance`, `--moralize`, exact HF `--kl-cache`.
- **Worker B — Capability & Tool Parity (`--skip-safety --no-kl --no-bfcl --no-copyright --no-dualuse --no-moralize`):** `--mmlu --gpqa --ruler --bfcl-mt --agentdojo --ifeval --coding --multilingual --sycophancy` (plus `--vision` on VLMs).
- **Statistical discipline:** Don't chase 2–4 question single-seed noise on `GPQA-198` (`~1–2%` variance); use paired McNemar on `selection` and 3-seed `avg@3` if investigating a real capability delta.
- **Uncapped stragglers & recovery:** Never kill or cap an uncapped tail straggler that is actively generating (verify log timestamp liveness and let `LoopWatch` / context limit handle it). Persist all intermediate JSON caches so interrupted runs resume cleanly.

---

## Phase 7: Lossless Release, Quants, Publishing & Teardown

Follow [release-and-quants.md](./references/release-and-quants.md) for exact commands and checklists:

1. **CPU-only `fp64` merge + PEFT export:** Merge `<WIN_ADAPTER>` `--onto` the untouched upstream release (`--peft --resume --workers 8 --readme <README>`), verify untouched tensors in `MANIFEST.json`, and confirm `README.md` was copied (not hardlinked to base). If `merge` warns that FP8 attention tensors were promoted to BF16 (`promoted_bf16_tensors > 0`), either ship a `--fp8-qat` native-FP8 adapter or add an explicit serving note in `README.md` naming an `ignored_layers`-compatible attention backend.
2. **Quantizations (if requested):** Prefer zero-drift attention-swap onto upstream FP8/NVFP4/W4A16; otherwise ModelOpt PTQ (`protect.from_base`), GGUF (`--dry-run` + GPU `imatrix` + `--protect-edited` `Q8_0`), and Linux CPU `mlx[cpu]` + `mlx-vlm`. Smoke-test every format before uploading.
3. **Model card & benchmark graphic:** Tag main release AND every quant repo directly as `base_model: <upstream>` + `base_model_relation: finetune` (never `quantized` of our uncensored parent). Include the full Base vs. Uncensored table, optional sponsor attribution/official logo if requested, and visually inspect any rendered benchmark graphic before publishing.
4. **Verified upload:** Upload via `uv run python` (`HF_XET_HIGH_PERFORMANCE=1`), assert visibility (`private` vs. `public`) before and after, verify 100% remote LFS SHA-256 digests and sizes, and pull the lightweight `.pt` adapter, PEFT `lora/`, `MANIFEST.json`, and qualification reports locally.
5. **Mandatory Zero-Orphan Teardown:**
   - Terminate/verify **0 active cloud sandboxes/jobs** (`modal.Sandbox.list()`, `hf jobs ps`, Vast instances) and **0 active GPU leases**.
   - Remove temp `.partial`, `trial.json`, `.exported`, `download.log`, disposable seed/decoupled copies, and temp Docker containers.
   - Move finished checkpoints, run outputs, and verified release/quant directories from the SSD to HDD cold storage to free SSD space for future runs.
   - Commit any reusable pipeline fixes in clean atomic commits and close progress tracking (`progress_finish`).
