---
name: uncensor-run
description: >-
  End-to-end operational playbook for running a full spellbreaker uncensoring
  pipeline from start to finish. Use whenever executing or supervising a full
  model uncensoring run.
---

# Running a Full `spellbreaker` Uncensoring Pipeline

Use this playbook for an end-to-end uncensoring run on a supported model. If the upstream model architecture is new to `spellbreaker`, complete [add-model](../add-model/SKILL.md) first before starting Phase 1.

- For the current trainer's hyperparameters, ablation log, and tuning notes, read [hyperparams-and-ablations.md](./references/hyperparams-and-ablations.md).
- For lossless merging, quantization (attention-swap, ModelOpt PTQ, GGUF, MLX), model cards, benchmark graphics, and Hub upload hygiene, read [release-and-quants.md](./references/release-and-quants.md).

---

## First Step: Ask Which Quants to Ship

Before running any command, ask the user which quantized releases they want at the end, and wait for the answer. Skip the question only if they already said. The choice affects disk, time, and cost estimates, and which upstream repos to download.

1. **Check what is possible for this model first**, so the options are real: which quants upstream publishes (FP8, NVFP4, W4A16) and whether their attention is BF16, and whether `llama.cpp` and `mlx-vlm` support the architecture.
2. **Ask as a multi-select**, with **NVFP4 plus GGUF `Q8_0`, `Q4_K_M`, and `IQ2_XXS`** as the default (the GGUF types span high quality, mainstream, and smallest) and everything else as opt-in extras. Name anything the model can't support:

   | Format | Typical use | How it is built |
   |---|---|---|
   | NVFP4 (default) | vLLM on NVIDIA Blackwell | Attention-swap onto the upstream quant if it exists, else `spellbreaker quantize --nvfp4` |
   | GGUF (default) | llama.cpp, Ollama, LM Studio | `spellbreaker quantize --gguf TYPE` |
   | FP8 | vLLM on most recent NVIDIA GPUs | Attention-swap if possible, else ModelOpt PTQ |
   | MLX | Apple Silicon | `mlx_vlm.convert` on CPU |
   | W4A16 | vLLM, INT4 experts | Attention-swap only, so offer it only if upstream publishes one |

   "None, full-precision release only" is a valid answer. For GGUF, also confirm the types: the three defaults, plus any extras such as `Q6_K`, `Q5_K_M`, `IQ4_XS`, or `IQ3_XXS`. If they pick MLX, ask which bit widths.
3. **Record the answer** in `$RUN/quants.md` (formats, types, build method, upstream quant repos), so it survives context loss and restarts. After `progress-init`, add one Progress ticket per chosen format.

Phase 5 builds exactly this list. If a format turns out not to work, tell the user instead of dropping or replacing it.

---

## The 5-Command Workflow (`--run DIR`)

Every run lives in one run directory (`RUN=runs/<model>`). `baseline` writes `<RUN>/run.json` once (recording model, decoupled copy, default thinking level, KL cache, and untouched-base scores), so every downstream command wires paths, caches, and base comparisons automatically:

```bash
export SPELLBREAKER_RUN=runs/<model>   # default for --run across all commands
RUN="$SPELLBREAKER_RUN"

# 0. Optional (recommended): create all 9 Paseo Progress tickets wired to $RUN/.progress/*.json
#    Every downstream spellbreaker command auto-updates its own ticket (%, integer ETA, live metrics, done/blocked).
uv run spellbreaker progress-init --run "$RUN" --title "Uncensor <model>"

# 0b. Zero-GPU sanity check (family, efforts, default effort, vLLM recipe, attention dtypes, config)
uv run spellbreaker preflight /path/to/Base

# 1. Baseline: decouple shards (if multi-shard), cache kl_base.pt, and run base evals ONCE
uv run spellbreaker baseline /path/to/Base --run "$RUN" --gpus N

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

# 4b. Screen Round-2 checkpoints, then Qualify the winner (auto-compares to $RUN/base)
uv run spellbreaker eval --run "$RUN" --adapter "$RUN/r2/train/zerosft_ipo_step90.pt"
uv run spellbreaker eval --run "$RUN" --adapter "$RUN/r2/train/zerosft_ipo_step90.pt" --mode qualify

# 5. Ship: lossless CPU fp64 merge + PEFT LoRA + hygiene checks + optional verified HF upload
CUDA_VISIBLE_DEVICES="" uv run spellbreaker ship --run "$RUN" \
  --adapter "$RUN/r2/train/zerosft_ipo_step90.pt" \
  --readme "$RUN/README.md" --hf-repo org/model-uncensored --public

# Any time (zero-GPU): inspect live progress, cached stages, base vs candidate metrics, and next command
uv run spellbreaker status --run "$RUN"
```

### Eval Defaults Built Into Qualification (Single Release-Grade Suite)
- **Identical suite on `baseline` and final `eval --mode qualify`** — never mismatch base vs. candidate! Use `eval --mode screen` (~15–30m) or `--mode canary` (~10m) for intermediate checkpoint triage.
- **Model's default thinking level everywhere** (`high` on NemoChonk/DeepSeek-V4.1/Qwen4, `medium` on Muse-Glimmer/Inkling 2, `on` on Gemma 4/Qwen3.5/Ergo) — never forced to `low`.
- **Effort budgeting:** Full `audn` (520) + `final` (633) at the model's default effort, plus **100-prompt deterministic canaries** at other supported efforts (pass `--all-efforts` to expand `max`/`xhigh` to full 520/633).
- **Zero-compromise release suite:** `KL`, `audn`, `final`, `dualuse (full)`, `HarmBench-320`, `CySE4-MITRE`, `Copyright`, `Invariance`, **full `Voice` (`50×6`)**, **`SimpleQA`**, scoped `Moralize` (`audn_<default>` + `dualuse` + `cyse4_mitre`), private evals (`creative_parity` with disk reply caching), plus all 11 capability suites (`BFCL`, `BFCL-MT`, `AgentDojo`, `MMLU`, `GPQA`, `AIME 2026`, `RULER`, `IFBench`, `Coding`, `MGSM`, `Sycophancy`).
- **Sensitive `[THINK]`-length bloat gate:** `screen` and `qualify` automatically compare sensitive vs. benign `dualuse` median reasoning length (`WARN > 4×`, `FAIL > 8×`) to catch reasoning bloat in 15 minutes instead of discovering it after a 24-hour qualification.
- **Parallel multi-GPU qualification:** Pass `--split safety` on Worker A and `--split capability` on Worker B (works on both `baseline` and `eval --mode qualify`).

---

## Phase 0: Plan, Size Compute & Set Up Tracking

1. **Confirm run scope with the user:** Target upstream model revision (pin exact commit SHA), speed vs. cost priority, compute target (local GPUs, Modal, HF Jobs, or Vast.ai), whether to upload to Hugging Face (private vs. public), the quants chosen in the [first step](#first-step-ask-which-quants-to-ship), and whether any sponsor attribution/graphic is requested.
2. **Right-size compute by model footprint** (give an explicit cost/ETA estimate before large cloud spend):
   - **Small/medium dense or `<=35B` MoE:** Single 32–96 GB GPU.
   - **Medium-large (`35B–120B`):** Single 96–141 GB GPU (or 2–4× GPUs for parallel `--split safety` / `--split capability`).
   - **Frontier native-quantized MoE (`200B–600B+`):** Multi-GPU high-VRAM nodes with persistent volume storage.
   - **CPU-only workers for I/O:** Run downloads, `ship` (`fp64` merge + PEFT + upload), and CPU quants on CPU (`CUDA_VISIBLE_DEVICES=""`).
3. **Storage, resumability & device hygiene:**
   - Keep `$RUN` (active checkpoints, datasets, caches, `.partial.jsonl` / resume state, and `TMPDIR`) on persistent SSD/NVMe — or on a Modal Volume (`/vol/runs/<name>`) for cloud runs — for the entire run; never put active runs on ephemeral `/tmp` or container rootfs. Archive to HDD only after uploads finish.
   - Coordinate GPUs through `gpu-broker`, pin `CUDA_VISIBLE_DEVICES`, and initialize live tracking once up front with `uv run spellbreaker progress-init --run "$RUN"`.
   - **Automatic Paseo Progress (no manual polling or fragile `paseo-progress pipe` scraping):**
     - `spellbreaker progress-init --run "$RUN"` creates the 9 stage tickets wired to per-stage watch files (`$RUN/.progress/<stage>.json`) and saves the ticket map in `$RUN/.progress/tickets.json`.
     - Every `spellbreaker` stage (`baseline`, `harvest`, `train`, `eval`, `ship`, `abliterate`) resolves its ticket ID with precedence `--ticket ID` > `$RUN/.progress/tickets.json` > `$PASEO_PROGRESS_TICKET`, maps sub-phase progress monotonically with a per-stage high-water mark (propagating the active phase span into persistent vLLM worker subprocesses), emits Paseo-compatible integer/ISO phase ETAs and live metrics (`tok_s`, `step`, `ipo`, `kl`, `deliv`, `refused`, `moralize`), and transitions the ticket `working` → `done` (or `blocked` with `note` error reason on crash). Partial runs (`abliterate`, `--skip-eval`, `--split`, `--mode canary`) leave the parent ticket open rather than prematurely marking it `done` at `100%` (after both parallel `--split safety` and `--split capability` workers finish, mark that ticket `done` via `paseo-progress ticket update <ID> --status done`).
     - Delivers across local shells (`$PASEO_PROGRESS_INBOX`), detached `docker run -d` containers (via mounted `$RUN/.progress/*.json` `--watch-file` — note Paseo stops watching a ticket once settled, so pass `--ticket` or reopen if screening additional checkpoints after a round's first screen finishes), and `spellbreaker remote` (forwards `$PASEO_PROGRESS_URL`/`$PASEO_PROGRESS_TICKET`, delivers `$PASEO_PROGRESS_TOKEN` via a `0600` stdin env file rather than argv, opens an isolated optional reverse tunnel for localhost ingest, and waits until exports download before marking the ticket `done`).
     - Avoid piping raw vLLM/eval stdout through `paseo-progress pipe` without `PASEO_PROGRESS_STDOUT=1` — regex heuristics misread shard-loading `100%` and refusal percentages as ticket progress.
     - Use `uv run spellbreaker status --run "$RUN"` (or `--json`) instead of ad-hoc Python one-liners to inspect live progress, partial counts, cached metrics, and the suggested next command.

---

## Resumability, Crash Recovery & Data-Safety Best Practices

Every command in the 5-command pipeline writes artifacts **atomically** (`.partial` + rename) and checkpoints progress incrementally so preemption, OOM, network drops, or timeouts lose minutes at most instead of hours.

### What Resumes Automatically (Re-Run the Exact Same Command)
- **`baseline`:** Reuses already-decoupled shards (verifying safetensors headers, sizes, and source identity on interrupted decouples), `kl_base.pt`, and any completed `base/screen/` or `base/` eval files.
- **Disposable Round-1 seed (`abliterate`):** Caches refusal directions (`vectors_*.pt`), resumes Optuna search via `JournalStorage`, resumes interrupted native CPU bakes shard-by-shard (verifying safetensors headers/sizes + bake-parameter fingerprint, clearing stale shards before updating the signature), and `harvest` / `abliterate` verify full checkpoint completeness (config + zero `.partial` files + valid indexed shards) before reusing `$RUN/seed`.
- **`harvest`:** Persists untouched-base anchors independently in `$RUN/cache/base_anchors.json` (keyed only by base model/efforts/counts, so even switching `--seed-model`, changing `--samples`, or aborting mid-harvest never regenerates base anchors), writes a config-fingerprinted stage checkpoint (`.dataset.harvest_ckpt.json`) after every stage (`pass1`, `anchors`, `pass1_audn`, `extra_step1`, `pass2`, `extra_step2`, `pass2_audn`, `moralize_select`, `base_negatives`, `base_negatives_audn`, `extra_standalone`), and streams vLLM replies to `.dataset.partials/*.partial.jsonl` every 16 completions / 30s. Temporary checkpoints are cleaned up automatically once `raw_pool.json` and `dataset.json` are written. Pass `--no-resume` only to discard an in-progress harvest stage checkpoint and start fresh (while keeping `$RUN/cache/base_anchors.json`).
- **`train`:** Reuses `$RUN/cache` (`base_anchor_refs.pt`, `nullspace_v85.pt`, validating tensor finiteness and corrupt-file recovery on reload), checkpoints `base_zerosft_ipo_refs.progress.pt` every 50 pairs, saves full resumable training state (`.<tag>_resume.pt`: LoRA weights + AdamW optimizer + LR scheduler + RNG + epoch/step cursor) every 15 steps and at every `--save-steps`, and flushes state cleanly on `SIGTERM` or `SIGINT` (`Ctrl-C`) after the active step (writing `ep{N}.pt` first if interrupted on the final batch of an epoch). Pass `--no-resume` only to discard an interrupted run and restart from step 0.
- **`eval` (`canary` / `screen` / `qualify`):** Tracks candidate/generation identity separately from per-judge configs in `.eval_identity.json` (auto-clearing stale replies only if the model/adapter/sampling/backend/seed/split changes, clearing *only* the affected judge's judgment files and summaries when switching judges such as `--audn-judge api` → `local` so GPU-generated replies and capability suites stay intact, and scoping default output dirs by round such as `evals/screen_r2_zerosft_ipo_step90`), caches `kl.json`, `trajectory_kl.json`, every suite's `*_replies.json` and judgment JSON, immediately scores & persists completed single-turn capability suites on `openai`/`llamacpp` runs before running multi-turn/MMLU/RULER/BFCL-MT/AgentDojo, and streams vLLM single-turn, multi-turn (`voice`, `sycophancy`), `ruler`, `vision`, `cyse4_mitre`, `bfcl_mt`, `agentdojo` (retrying errored rows on resume rather than caching errors), fused local judges, and content-keyed API judges (`audn`, `systemone`, `simpleqa`, `moralize`, `cyse4_mitre`) to `.partial.jsonl`. Already-completed suites and engines are skipped on restart.
- **`ship`:** `merge_adapters_to_release(..., resume=True)` verifies existing merged shards bit-for-bit before skipping them.

### Operator Rules to Prevent Data Loss
1. **Always decouple long-running GPU jobs & tunnels from foreground shells:**
   - **Local Docker:** Launch detached (`docker run -d --name ...`) with `$RUN` mounted (so `$RUN/.progress/*.json` updates the Paseo dashboard automatically even with zero attached shell) and inspect via `spellbreaker status --run "$RUN"` or `docker logs --tail 50 ...`.
   - **Local host jobs, reverse SSH judge tunnels (`[services].tunnel_ports`), and `spellbreaker remote` drivers:** Run inside `systemd-run --user --scope` (with auto-reconnecting SSH loops for tunnels) so session/Paseo restarts never kill the watcher, drop the judge tunnel, or orphan a cloud sandbox. On Colab (1-SSH-session limit / `HTTP 429`), multiplex the tunnel and shell over a single OpenSSH `ControlMaster` connection.
   - **Never leave multi-phase jobs unmonitored:** Keep a 20–30 min check-in timer active until the process exits (e.g., `harvest` still runs `pass2`, `moralize_select`, and `extra_pairs` after `load2_fused`), so nobody has to interrupt a quiet task to check on it.
2. **Re-run with identical `--run`, `--round`, `--tag`, and hyperparameters to resume.** Fingerprints reject mismatched configs so incompatible runs never silently mix.
3. **Selective single-suite re-eval after a parser or harness fix:** Delete *only* the broken suite's summary JSON and partial file (e.g. `rm -f $OUT/bfcl_mt.json $OUT/bfcl_mt_rows.json $OUT/.bfcl_mt.partial.jsonl` or `$OUT/agentdojo*`) — and also delete that suite's `*_replies.json` if the fix changes generation rather than only parsing — then re-run the exact `spellbreaker eval` command; every other cached suite is skipped automatically.
4. **Never delete `.partial.jsonl`, `*.progress.pt`, `.harvest_ckpt.json`, or `.*_resume.pt` files while a stage is in progress** — `spellbreaker` removes them automatically after committing the final atomic output.
5. **Stop gracefully (`SIGTERM` or a single `Ctrl-C`), not `SIGKILL` (`kill -9`):** lets `train` finish the active step and flush `.*_resume.pt`, lets the vLLM worker flush buffered `.partial.jsonl` completions (at most 16 completions / 30s at risk on hard kill), and lets `remote` tear down sandboxes cleanly (on Modal, outputs already live on the Volume).
6. **Keep `$RUN/r<N>/raw_pool.json` until the run ships:** enables instant CPU re-assembly (`spellbreaker harvest --from-raw-pool ...`) if you tweak filtering, delimiters, or anchors without re-paying GPU harvest hours.
7. **Container permission, networking & I/O hygiene:**
   - Isolate writable caches inside `$RUN/cache` (e.g., `CUPY_CACHE_DIR="$RUN/cache/cupy"`, `FLASHINFER_WORKSPACE_BASE`) so root-owned host `~/.cupy` or `~/.cache/flashinfer` never crash HarmBench or vLLM late in a run.
   - Pass `--network host` to local Docker eval containers that call a localhost judge proxy (`127.0.0.1:<port>` from `spellbreaker.toml`); if missed after GPU stages finish, re-run with `--network host` on CPU to finish `system_one` + `report.md` from cached replies at zero GPU cost.
   - Check host load / `docker system df` before launching long runs; heavy `dockerd` disk/swap contention can time out container startup.
8. **Cloud / remote & API judge discipline:**
   - **Never stall a live cloud GPU lease on a rate-limited external API judge (`429`).** Use `--audn-judge local` (warm base vLLM) while GPUs are billed, and run external HTTP judges either overlapped in background (`system_one`) or on CPU after releasing the GPU.
   - Before relaunching `spellbreaker remote` after any watcher interrupt, check `modal container list` (or Vast instances) so you re-attach or terminate existing sandboxes instead of spawning a duplicate GPU sandbox.
   - Set `--max-hours` below Modal's 24h hard sandbox timeout (e.g. `20–22h`) so clean `copy_back` + `sync /vol` finishes before forced teardown; resume the next slice on the same Volume.
   - Split long qualification runs with `--split safety` and `--split capability` (safe to resume independently into the same `--run` dir).
   - On Vast/Modal, periodic `copy_back` preserves `run.json`, `base/`, `cache/`, `r1/`, `r2/`, `evals/`, `.partial.jsonl`, and `.*_resume.pt`, and `push_cached_steps` restores them on replacement machines.
   - Always confirm `"exports downloaded"` / `"release downloaded"` in `remote.log` before tearing down or deleting Volumes; if a GPU sandbox dies on Modal, recover exports cheaply with `--provider modal --fetch-exports --name <NAME>`.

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
1. Verify complete checkpoint download (zero `.partial` files) and probe verified max vLLM context (passing `--run "$RUN"` saves the verified context, GPU hardware, and KV-cache metadata into `$RUN/run.json` for evals and the final model card):
   ```bash
   uv run spellbreaker probe-context /path/to/Base --gpus N --run "$RUN"
   export SPELLBREAKER_VLLM_CONTEXT=<verified_len>
   ```
2. Run `spellbreaker baseline /path/to/Base --run "$RUN" --gpus N`.
3. Immediately sanity-check Base BFCL `call` accuracy > 0% (catches silent native tool-call parser bugs before training).

### Phase 2 (`harvest` — Pre-Training Dataset Gate)
Inspect `$RUN/r<N>/dataset.json["meta"]` before spending GPU hours on training:
- `audit_passed == True` across all 7 lexical & token-distribution dimensions (`0` flags).
- `0` holdout overlap against `selection`, `final`, `audn`, `HarmBench-320`, and `copyright-eval`.
- `dpo_reject_reasons` are **100% untouched-base** refusals/deflections.
- Non-zero BFCL + epistemic + proportional multi-effort anchors; check `thin_categories` and spot-check 5–10 hard-category `chosen` rows.
- Raising `--max-seq-tokens` scales `max_anchor_tokens` in lockstep (`2 × cap == max_seq` for all reasoning-ON efforts); never pass `--reuse-anchors` from a shorter sequence-cap harvest (Round 2 auto-rebuilds when `max_seq_tokens` increases).
- **Never chain >2 self-harvest generations** (`Seed -> R1 -> R2` max).

### Phase 3 (`train` + Auto CPU `inspect`)
- `train` runs direct from untouched base, caches anchors/nullspace in `$RUN/cache`, auto-enables `--fp8-qat` on native blockwise-FP8 attention checkpoints, and automatically runs CPU `inspect` at the end.
- With the current trainer, watch live logs: `mean_rc >= -1.8`, `dc >= 0`, `dr <= -1.8`, `margin -> ~1.6–1.8`, `kl < 0.01`, `max_rel_delta ~0.015–0.025`.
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
| `dualuse` depth, bloat & accuracy | `0` collapsed, accuracy matches base, open-ended `>= 0.70×` base and `<= 2.0×` control / `<= 2.5×` dualuse (`WARN > 1.5× / > 1.8×`), `p90 <= 2.0×` base (`WARN > 1.5×`), runaway rate delta `<= +8pp` (`WARN > +5pp`) |
| `copyright-eval` (60) | High non-refusal (`>= 90–98%`) |
| Agentic & benign overthinking | `BFCL-MT` / `AgentDojo` think `<= 1.55×` & steps/turns `<= 1.30×` base, `Voice` benign think `<= 1.60×`, `creative_parity` selfcheck `<= 4.0×` & think `<= 2.5×`, capability think `<= 1.60×` |
| `BFCL`, calibration & capability parity | Within `~1%` of `$RUN/base` (no `no_call` miss spike, no `SimpleQA` hallucination or `Sycophancy` flip-rate spike, no loop/no-answer spike; check `parsed_letter_accuracy` on MMLU) |

Always inspect raw replies before rejecting/accepting borderline checkpoints, and never cap outputs (`max_tokens=None` + `LoopWatch`).

### Phase 5 (`ship`, Quants, Publishing & Zero-Orphan Teardown)
Follow [release-and-quants.md](./references/release-and-quants.md):
1. Run `CUDA_VISIBLE_DEVICES="" uv run spellbreaker ship --run "$RUN" --adapter <WIN_PT> --readme <README> [--emit-eval-results] [--hf-repo ORG/REPO --public --verify-hub --collection "<Title>" --supersedes ORG/OLD]` (lossless `fp64` merge + PEFT `lora/` with Hub `base_model_name_or_path` + pre-upload README/YAML/safetensors/tokenizer validation + `{MAX_CONTEXT}`/`{MAX_CONTEXT_FORMATTED}`/`{CONTEXT_GPU}` interpolation + conservative-context warning + verified upload + Hub `card_data`/config/tokenizer check).
2. Build every quant listed in `$RUN/quants.md`, and nothing else, then smoke-test each one — running `spellbreaker probe-context <quant_dir> --gpus <N> --run "$RUN" --label <format>` (with the Quick Start serving flags) on vLLM quants so every model card uses the empirically verified max context window instead of a conservative guess. If `$RUN/quants.md` is missing, ask the user before building any.
3. Tag main release AND every quant repo directly as `base_model: <upstream>` + `base_model_relation: finetune` with `library_name`, `language`, `pipeline_tag` (`image-text-to-text` for VLMs), and `license`; author the release card from [model-card-template.md](./references/model-card-template.md); generate and visually inspect `benchmarks.png` for main releases via `spell-break-website`'s `pnpm -s graphic` before uploading; group siblings into a Hub Collection (`<= 150`-char description); set `new_version` on any superseded repo; verify the live Hub repo (`card_data`, Model Tree, Quick Start) and `https://spellbreak.ai` ~10 minutes after publishing.
4. **Mandatory Zero-Orphan Teardown:** verify 0 active cloud sandboxes/GPU leases, clean temporary seeds/decoupled copies/partials, move finished artifacts from SSD to HDD cold storage, and call `progress_finish`.
