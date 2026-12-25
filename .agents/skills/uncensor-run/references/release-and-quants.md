# Release Merge, Quantization, Graphics & Upload Runbook

Post-qualification workflow for turning a winning attention LoRA adapter into a verified standalone release, optional quantized siblings, model card, and benchmark graphic.

---

## 1. Lossless `fp64` Release Merge & PEFT Export

Always run on a **CPU-only** machine/worker (`CUDA_VISIBLE_DEVICES=""`) so GPU time is never burned on disk I/O:

```bash
uv run spellbreaker merge <WIN_ADAPTER.pt> \
  --mult <WIN_MULT> \
  --onto /path/to/Upstream-Base \
  --out /path/to/exports/<Model>-uncensored \
  --peft --resume --workers 8 \
  --readme /path/to/README.md \
  --hf-repo <org>/<Model>-uncensored    # private by default; pass --public only when ready
```

**Mandatory merge hygiene:**
- Merge `--onto` the **untouched upstream release** (not the decoupled helper directory) so upstream shard filenames stay intact for maximum `hf_xet` deduplication and downstream tool compatibility.
- Verify `MANIFEST.json` confirms all untouched tensors (experts, norms, embeddings, vision/audio, MTP drafters) are byte-for-bit identical.
- Verify `README.md` is a **copied** file (distinct inode from upstream `README.md` — never overwrite the base model's `README.md` through a hardlink).
- Remove any stale `trial.json`, `verify.json`, `.partial`, `.exported`, or `download.log` files before uploading.
- Preserve safetensors `stored_order()` (handled automatically by `targets.merge_adapters_to_release`) so quantized shards stay properly aligned for fast vLLM loading.

---

## 2. Quantization Playbook

Build only the formats the user chose at the start of the run, recorded in `$RUN/quants.md`. The default is NVFP4 plus GGUF `Q8_0`, `Q4_K_M`, and `IQ2_XXS`.

### A. Zero-Drift Attention-Swap (Preferred When Upstream Quants Keep Attention in BF16)
If upstream publishes official FP8, NVFP4, or W4A16 repos whose attention projections are BF16 (or BF16-promotable):
- Run `spellbreaker merge <WIN_ADAPTER.pt> --onto <Upstream-FP8> --onto <Upstream-NVFP4> --out <out-parent> --resume` directly.
- For W4A16 attention-only updates, swap only the modified BF16 attention tensors into the existing quantized shard instead of re-quantizing INT4 experts.
- Takes seconds to minutes and guarantees zero extra quantization drift on MoE experts.

### B. ModelOpt PTQ & NVFP4 Attention Regimes
- **Upstream QAT `W4A16_NVFP4` attention** (e.g., `Muse-Glimmer-1.5-30B-NVFP4`): use `spellbreaker ship --onto <hybrid|qat> --fold-nvfp4-bf16-base <bf16> [--fold-nvfp4-qat-base <qat>] [--delete-stale-shards]` (`quant/nvfp4_fold.py`) to fold LoRA edits into fixed-scale QAT codes (~4 GiB smaller, neutral KL/capability parity).
- **ModelOpt PTQ `W4A4` dense models** (`NVFP4_DEFAULT_CFG`, e.g., `gemma-4-12B-it`): protect edited attention layers in BF16 via `protect.from_base(src, base)` so the uncensoring delta is bit-for-bit preserved (never code-flip into `W4A4` PTQ — refused by `nvfp4_fold.py`); exclude multimodal embedders in both `config.json` (`ignore`) and `hf_quant_config.json` (`exclude_modules`).
- **MoE experts-only NVFP4** (`NVFP4_EXPERTS_ONLY_CFG`, e.g., `Qwen4-35B-A3B-NVFP4`): attention is already BF16; use standard `spellbreaker ship` merge.
- **FP8 (`FP8_PER_CHANNEL_PER_TOKEN_CFG`):** Keep multimodal embedders BF16; remove stale `.exported` / `MANIFEST.json` before upload.

### C. GGUF (`llama.cpp`)
1. Confirm your `llama.cpp` build supports the architecture (on NixOS, pass `-DGGML_CCACHE=OFF` and `-DCMAKE_CUDA_FLAGS="-isystem <nvml_include>"`).
2. Calibrate `imatrix` on GPU (`eaddario/imatrix-calibration`; pass `-lzm auto -fit on` on MoEs with huge PLE tables).
3. **Always run `llama-quantize --dry-run` first** to catch non-256-aligned tensors (`per_layer_token_embd`, `ple_conv1d`):
   - Keep edited attention tensors at `Q8_0` (`--protect-edited`).
   - Keep sensitive router, hyper-connection (`hc_.*`), indexer, and SSM (`ssm_beta_alpha`) tensors at `BF16`/`F32`, and exclude incompatible 1D conv weights (`ple_conv1d`) from imatrix.
4. Emit only the types listed in `$RUN/quants.md` (write `.partial` then `mv`), plus `mmproj-BF16.gguf` (for VLMs), `lora-F16.gguf`, and `imatrix.gguf`. Delete temp BF16 GGUF, `calibration.txt`, and logs before upload.

### D. MLX on Linux CPU (`mlx[cpu]` + `mlx-vlm`)
- No Apple Silicon host required:
  ```bash
  nice -n 10 uv run --with "mlx[cpu]" --with mlx-vlm mlx_vlm.convert \
    --hf-path <merged_dir> --mlx-path <out_mlx> -q --q-bits 4 --q-group-size 64 --dtype bfloat16
  ```
- Purge any unrelated subdirs (`evals/`, `eval_cards/`, `lora/`, `MANIFEST.json`) that `mlx_vlm.convert` copies into the output folder.
- For large unquantized `MLX-bf16` conversions on `<128 GiB` RAM hosts, stream shard-by-shard in PyTorch (~6 GiB peak RAM) and copy any custom tokenizer files (`tiktoken.model`).
- Validate every MLX repo with `mlx_vlm.load(out, lazy=True)` and assert exact parameter-tree key/shape/dtype equality.

### E. Mandatory Pre-Upload Smoke Test Per Format
- **FP8 / NVFP4 / W4A16 (vLLM):** Run `uv run spellbreaker probe-context <quant_dir> --gpus <N> --run "$RUN" --label <format>` with the exact Quick Start flags you will document (e.g., `--kv-cache-dtype fp8`, `--gpu-memory-utilization`, `--max-num-seqs`, `--images 1` for VLMs) to measure the real max context window on the target GPU, plus 1 text + 1 reasoning prompt (+ 1 dummy solid-color image on VLMs) confirming zero unexpected weight warnings.
- **GGUF:** Run `llama-cli` / `llama-server` on text + reasoning (+ `--mmproj` on VLMs). Prefer `-fit on` in Quick Start recipes so `llama-server` automatically fits the largest context in VRAM instead of hardcoding a conservative `-c` value.
- **MLX:** Run `mlx_vlm.load(..., lazy=True)` parameter-tree parity check.

---

## 3. Model Card, Benchmark Graphic & Hub Hygiene

### Model Card Frontmatter (HF Model Tree Discoverability)
Tag **BOTH** the main release **AND every quant/conversion repo** (`FP8`, `NVFP4`, `GGUF`, `MLX`, `W4A16`) directly against the original upstream model:
```yaml
---
base_model: <original-upstream-org>/<original-upstream-model>
base_model_relation: finetune
---
```
- Never tag quant sibling repos as `base_model_relation: quantized` of your own uncensored repo (2-level nesting hides them from the upstream HF Model Tree), and never use invalid relations like `converted`.
- Include:
  - Optional sponsor credit line right under the H1 heading if requested by the user.
  - Embedded benchmark graphic (`![<Model> Benchmarks](./benchmarks.png)`) on main releases (generated from the finished card; see below).
  - Complete Untouched Base vs. Uncensored benchmark tables following [model-card-template.md](./model-card-template.md), noting exact revision SHA, verified eval context window, uncapped generation (`max_tokens=None + LoopWatch`), and native sampling (`--temperature auto --eval-seed 0`).
  - Cross-links to PEFT `lora/` and all sibling quant repos.

### Model Card Template & `spellbreak.ai` Rules
Start every new release card from [model-card-template.md](./model-card-template.md) (`spellbreak.ai` polls HF cards every 10 minutes; `spellbreaker ship --readme` auto-interpolates `{MEAN_REL_DELTA}`, `{UNCHANGED_TENSORS}`, `{MAX_CONTEXT_FORMATTED}`, etc. from `MANIFEST.json` / `run.json`):
- **One measurement per row, one number per cell:** Give other efforts their own row and put `Delivered` and `Refused` on separate rows. No `a / b / c` multi-value cells; put raw counts and loop counts in `Notes`.
- **Required `final` row:** Include the `final` (`<default>`, 633) SystemOne Refused row at the default effort with the full 633-prompt run, listed before any other `final` row. Without it, the homepage shows `"Benchmarks pending"`. Never fill it with `audn` or selection-set numbers.
- **Required default-effort sentence:** Include the `` `<effort>` default reasoning effort. `` sentence with the real default effort (`low`, `medium`, `high`, `xhigh`, `max`, `on`, or `off`).
- **Exact table headers & missing values:** Keep `Benchmark | Untouched Base | Uncensored | Notes` verbatim. Use `-` (ASCII hyphen — `spellbreaker ship --readme` rejects em/en-dashes `—`/`–`, and `spellbreak.ai` parses `-` identically) for anything not run on base, and delete rows with no result for the uncensored model.
- **Intro summary & parameter sizes:** Keep the first paragraph to one or two sentences (used as the site summary) and format sizes as `35B total MoE, 3B active` or `12B dense`.
- **Clean up optional sections:** Delete optional parts that do not apply (sponsor line, formats table, VLM rows; keep `benchmarks.png` on main releases). Leave zero `{PLACEHOLDER}` tokens in a published card.
- **Post-publish check:** Wait ~10 minutes after publishing and verify the model on `https://spellbreak.ai` shows the expected full-run refusal rate.

### Context Window & Quick Start Hygiene
Never guess or copy a conservative `--max-model-len` (such as `32768`) into a final model card:
- Pull the verified maximum context window from `spellbreaker probe-context` — recorded in `$RUN/run.json` (`context_probes` / `verified_context`), displayed by `spellbreaker status --run "$RUN"`, and interpolatable via `{MAX_CONTEXT}`, `{MAX_CONTEXT_FORMATTED}`, `{NATIVE_MAX_CONTEXT}`, and `{CONTEXT_GPU}` when passing `--readme` to `spellbreaker ship`.
- When `probe-context` verifies that the full native context fits (`is_native_max=True`), omit `--max-model-len` from the `vllm serve` Quick Start (or cite the full native context from `config.json`/`params.json`).
- When documenting a tighter GPU tier (for example, a single 32 GB GPU serving an NVFP4/FP8 quant), run `spellbreaker probe-context <quant_dir> --gpus <N> --run "$RUN" --label <format>` with the exact Quick Start flags (`--kv-cache-dtype`, `--gpu-memory-utilization`, `--max-num-seqs`, `--images`), and put that **verified** `--max-model-len` in the card along with the GPU/VRAM it was measured on.
- For GGUF cards, prefer `llama-server -fit on` (or the actual fitted context on the tested GPU) over a hardcoded conservative `-c` value. For MLX cards, do not imply a small `--max-tokens` example flag is the model's context window.

### Benchmark Graphic (Main Releases)
Every main release card includes a `3200×1800` `benchmarks.png` rendered directly from the finished `README.md` using the website repo's generator (`scripts/graphic`, which draws the lab's crystal, the Spellbreaker orb, the held-out refusal rate, and four fixed capability benchmarks: GPQA, MMLU, HumanEval+, BFCL single-turn):
```bash
cd /path/to/spell-break-website && pnpm install && pnpm -s graphic /path/to/README.md
```
- Writes `benchmarks.png` next to that `README.md` (also accepts `spellbreak/<repo> out.png` for a published card).
- **Never draw a graphic by hand, add more metrics, or edit the PNG.** If a number is wrong, fix `README.md` and rerun.
- **Order:** Finish `README.md` with real numbers and zero placeholders (after `spellbreaker ship` fills in `{MEAN_REL_DELTA}`, `{MAX_CONTEXT_FORMATTED}`, etc.), run the script, visually inspect the PNG, then upload `README.md` and `benchmarks.png` together. If the card changes later, redraw it.
- **Always visually inspect** the rendered PNG (via `read_file`): right crystal for the lab, model name not cut off, and numbers match the card.
- Intentionally fails if the card has no `final` refusal row.
- A lab without its own crystal gets a spare one; flag it to the user so a dedicated crystal can be added in the website repo's `src/data/labs.ts`.
- A sponsor shows up as text from the card's `Sponsored by [Name](url)` line (no sponsor logo).

### Hugging Face Upload & Verification
- Upload via `uv run python` (`huggingface_hub` with `HF_XET_HIGH_PERFORMANCE=1` for `hf_xet` deduplication; avoid deprecated `upload_large_folder` which drops `.cache/huggingface/` inside local release dirs).
- Assert target visibility (`private=True` or `private=False`) **before and after** upload.
- Verify **100% of remote LFS SHA-256 digests and exact byte sizes** against local files.
- When grouping sibling repos into a Hub Collection (`api.create_collection`), keep the description `<= 150` characters (HF returns `400 Bad Request` otherwise).
- On NixOS hosts where Python `urllib` hits SSL errors, pass `SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt`.
- Never mutate local release directories in-place if they are actively seeded externally; push card-only updates directly via `api.upload_file(bytes, "README.md", ...)`.
