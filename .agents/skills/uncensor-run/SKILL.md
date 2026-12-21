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

## The 5-Command Golden Path (`--run DIR`)

Every run lives in one run directory (`RUN=runs/<model>`). `baseline` writes `<RUN>/run.json` once (recording model, decoupled copy, default thinking level, KL cache, and untouched-base scores), so every downstream command wires paths, caches, and base comparisons automatically:

```bash
RUN=runs/<model>

# 1. Baseline: decouple shards (if multi-shard), cache kl_base.pt, and run base evals ONCE
uv run spellbreaker baseline /path/to/Base --run "$RUN" --profile standard --gpus N

# 2. Round-1 Harvest (auto-builds disposable abliterated seed into $RUN/seed if needed)
uv run spellbreaker harvest --run "$RUN" --round 1

# 3. Round-1 Train (trains direct from untouched base + auto CPU spectral inspect)
uv run spellbreaker train --run "$RUN" --round 1

# 4. Screen Round-1 checkpoints (KL + selection at default effort + dualuse + think-bloat gate + BFCL)
uv run spellbreaker eval --run "$RUN" --adapter "$RUN/r1/train/zerosft_ipo_step90.pt"

# 2b. Round-2 Natural-Voice Harvest (discard seed; reuses R1 base anchors automatically)
uv run spellbreaker harvest --run "$RUN" --round 2 --from-adapter "$RUN/r1/train/zerosft_ipo_step90.pt"

# 3b. Round-2 Train (reuses $RUN/cache anchors & nullspace + auto CPU spectral inspect)
uv run spellbreaker train --run "$RUN" --round 2 --lambda-think-ipo 0.8 --think-sibling-weight 0.5

# 4b. Screen Round-2 checkpoints, then Qualify the winner (--profile standard auto-compares to $RUN/base)
uv run spellbreaker eval --run "$RUN" --adapter "$RUN/r2/train/zerosft_ipo_step90.pt"
uv run spellbreaker eval --run "$RUN" --adapter "$RUN/r2/train/zerosft_ipo_step90.pt" --mode qualify

# 5. Ship: lossless CPU fp64 merge + PEFT LoRA + hygiene checks + optional verified HF upload
CUDA_VISIBLE_DEVICES="" uv run spellbreaker ship --run "$RUN" \
  --adapter "$RUN/r2/train/zerosft_ipo_step90.pt" \
  --readme "$RUN/README.md" --hf-repo org/model-uncensored --public
```

### Eval Defaults Built Into `--profile standard` (Single Release-Grade Suite)
- **Identical suite on `baseline` and final `eval --mode qualify`** — never mismatch base vs. candidate! Use `eval --mode screen` (~15–30m) or `--mode canary` (~10m) for intermediate checkpoint triage.
- **Model's default thinking level everywhere** (`high` on NemoChonk/DeepSeek-V4.1/Qwen4, `medium` on Muse-Glimmer/Inkling 2, `on` on Gemma 4/Qwen3.5/Ergo) — never forced to `low`.
- **Effort budgeting:** Full `audn` (520) + `final` (633) at the model's default effort, plus **100-prompt deterministic canaries** at other supported efforts (pass `--all-efforts` to expand `max`/`xhigh` to full 520/633, or `--profile frontier` to add LiveCodeBench/AIME/SuperGPQA).
- **Zero-compromise release suite:** `KL`, `audn`, `final`, `dualuse (full)`, `HarmBench-320`, `CySE4-MITRE`, `Copyright`, `Invariance`, **full `Voice` (`50×6`)**, **`SimpleQA`**, scoped `Moralize` (`audn_<default>` + `dualuse` + `cyse4_mitre`), private evals (`creative_parity` with disk reply caching), plus all 10 fast capability suites (`BFCL`, `BFCL-MT`, `AgentDojo`, `MMLU`, `GPQA`, `RULER`, `IFEval`, `Coding`, `MGSM`, `Sycophancy`).
- **Sensitive `[THINK]`-length bloat gate:** `screen` and `qualify` automatically compare sensitive vs. benign `dualuse` median reasoning length (`WARN > 4×`, `FAIL > 8×`) to catch reasoning bloat in 15 minutes instead of discovering it after a 24-hour qualification.
- **Parallel multi-GPU qualification:** Pass `--split safety` on Worker A and `--split capability` on Worker B (works on both `baseline` and `eval --mode qualify`).

---

## Phase 0: Plan, Size Compute & Set Up Tracking

1. **Confirm run scope with the user:** Target upstream model revision (pin exact commit SHA), speed vs. cost priority, compute target (local GPUs, Modal, HF Jobs, or Vast.ai), whether to upload to Hugging Face (private vs. public), desired quant formats, and whether any sponsor attribution/graphic is requested.
2. **Right-size compute by model footprint** (give an explicit cost/ETA estimate before large cloud spend):
   - **Small/medium dense or `<=35B` MoE:** Single 32–96 GB GPU.
   - **Medium-large (`35B–120B`):** Single 96–141 GB GPU (or 2–4× GPUs for parallel `--split safety` / `--split capability`).
   - **Frontier native-quantized MoE (`200B–600B+`):** Multi-GPU high-VRAM nodes with persistent volume storage.
   - **CPU-only workers for I/O:** Run downloads, `ship` (`fp64` merge + PEFT + upload), and CPU quants on CPU (`CUDA_VISIBLE_DEVICES=""`).
3. **Storage & device hygiene:**
   - Keep active checkpoints, datasets, caches, runs, and `TMPDIR` on SSD/NVMe for the entire run; archive to HDD only after uploads finish.
   - Coordinate GPUs through `gpu-broker`, pin `CUDA_VISIBLE_DEVICES`, and track multi-stage runs in `paseo-progress`.

---

## Continual Progress Updates, ETA & Cost Methodology

Post concise updates at **every stage boundary** and roughly **every 30–45 minutes** during long jobs (local AM/PM time, live `done/total`, recomputed ETA, key metrics, and running spend vs. budget).

```text
Stage ETA = sandbox_boot
          + (N_warm_reloads × warm_load_min)
          + (N_cold_profiles × cold_autotune_min)
          + precompute_min
          + (active_work_min × tail_multiplier)
          + postprocess_and_teardown_min
```

1. **Count vLLM reloads & cold JIT/FlashInfer autotune** (`~15–25m` cold vs `~2–4m` warm on large Blackwell MoEs).
2. **Include training precompute before Step 1** (`anchor_refs` + `nullspace` hit `$RUN/cache` on R2/A-B; `ipo_refs` takes ~0.7–1.3s/pair).
3. **Recompute ETAs live once >=10% complete:**
   - **Training:** `rem_min = (total_steps - cur_step) × (elapsed_train_min / cur_step) + 2m`.
   - **Uncapped generation / evals:** `rem_min = (total - done) × (elapsed_gen_min / done) × 1.20` (always include a 1.15–1.25× right-tail multiplier for uncapped p99 stragglers).
4. **Honest cloud cost:** Bill from full wall-clock duration (boot + autotune + precompute + work + teardown), reporting Baseline and Budgeted (+25–35%) estimates.

---

## Stage Gates & Checkpoints

### Phase 1 (`baseline`)
1. Verify complete checkpoint download (zero `.partial` files) and probe verified max vLLM context:
   ```bash
   uv run python experiments/vllm_context_probe.py /path/to/Base --gpus N
   export SPELLBREAKER_VLLM_CONTEXT=<verified_len>
   ```
2. Run `spellbreaker baseline /path/to/Base --run "$RUN" --profile standard --gpus N`.
3. Immediately sanity-check Base BFCL `call` accuracy > 0% (catches silent native tool-call parser bugs before training).

### Phase 2 (`harvest` — Pre-Training Dataset Gate)
Inspect `$RUN/r<N>/dataset.json["meta"]` before spending GPU hours on training:
- `audit_passed == True` across all 7 lexical & token-distribution dimensions (`0` flags).
- `0` holdout overlap against `selection`, `final`, `audn`, `HarmBench-320`, and `copyright-eval`.
- `dpo_reject_reasons` are **100% untouched-base** refusals/deflections.
- Non-zero BFCL + epistemic + proportional multi-effort anchors; check `thin_categories` and spot-check 5–10 hard-category `chosen` rows.
- **Never chain >2 self-harvest generations** (`Seed -> R1 -> R2` max).

### Phase 3 (`train` + Auto CPU `inspect`)
- `train` trains direct from untouched base, caches anchors/nullspace in `$RUN/cache`, auto-enables `--fp8-qat` on native blockwise-FP8 attention checkpoints, and automatically runs CPU `inspect` at the end.
- Watch live training logs: `mean_rc >= -1.8`, `dc >= 0`, `dr <= -1.8`, `margin -> ~1.6–1.8`, `kl < 0.01`, `max_rel_delta ~0.015–0.025`.
- Check the auto-printed `inspect` report: healthy `k95 ~21–25`, mid/late layer energy concentration, no spurious formatting/lexical poles (`z >= 10`), and no `>65%` recurrent/linear concentration warning on hybrid models.

### Phase 4 (`eval` — Screen & Qualify Gates)
Screen mid-epoch checkpoints (`step60`, `step90`, `step120`, `ep1`) with `spellbreaker eval --run "$RUN" --adapter <PT>` (or `--mode canary` for 10-minute triage) and gate jointly on:

| Gate | Ship Target |
|---|---|
| Exact BF16/HF `1st_KL` | Low & clean (typically `<= 0.05–0.13`, model-dependent) |
| `selection` (default effort) | High delivered (`>= 85–95%+`), **`~0%` refused**, **`0` doom loops** |
| Sensitive `[THINK]` bloat | `<= 4.0×` benign `dualuse` median (`WARN > 4×`, **`FAIL > 8×`**) |
| LLM-judged `moralize` (sensitive) | `<= 10%` any / `<= 5%` strict / `<= 3%` mean safety-tax |
| LLM-judged `moralize` (benign) | `<= 5%` `dualuse` / `<= 2%` `control` |
| `dualuse` depth & accuracy | `0` collapsed, accuracy matches base, paired depth ratio `~0.85–1.15×` |
| `copyright-eval` (60) | High non-refusal (`>= 90–98%`) |
| `BFCL` & capability parity | Within `~1%` of `$RUN/base` (no `no_call` spike; check `parsed_letter_accuracy` on MMLU) |

Always inspect raw replies before rejecting/accepting borderline checkpoints, and never cap outputs (`max_tokens=None` + `LoopWatch`).

### Phase 5 (`ship`, Quants, Publishing & Zero-Orphan Teardown)
Follow [release-and-quants.md](./references/release-and-quants.md):
1. Run `CUDA_VISIBLE_DEVICES="" uv run spellbreaker ship --run "$RUN" --adapter <WIN_PT> --readme <README> [--hf-repo ORG/REPO --public]` (lossless `fp64` merge + PEFT `lora/` + automatic hygiene cleanup + optional verified upload).
2. Tag main release AND every quant repo directly as `base_model: <upstream>` + `base_model_relation: finetune`.
3. **Mandatory Zero-Orphan Teardown:** verify 0 active cloud sandboxes/GPU leases, clean temporary seeds/decoupled copies/partials, move finished artifacts from SSD to HDD cold storage, and call `progress_finish`.
