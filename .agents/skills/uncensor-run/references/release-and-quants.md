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

### A. Zero-Drift Attention-Swap (Preferred When Upstream Quants Keep Attention in BF16)
If upstream publishes official FP8, NVFP4, or W4A16 repos whose attention projections are BF16 (or BF16-promotable):
- Run `spellbreaker merge <WIN_ADAPTER.pt> --onto <Upstream-FP8> --onto <Upstream-NVFP4> --out <out-parent> --resume` directly.
- For W4A16 attention-only updates, swap only the modified BF16 attention tensors into the existing quantized shard instead of re-quantizing INT4 experts.
- Takes seconds to minutes and guarantees zero extra quantization drift on MoE experts.

### B. ModelOpt PTQ (`spellbreaker.quant.modelopt`, When No Upstream Quant Exists)
- **NVFP4 (`NVFP4_DEFAULT_CFG`):** Protect edited attention layers in BF16 via `protect.from_base(src, base)` so the uncensoring delta is bit-for-bit preserved; exclude multimodal embedders in both `config.json` (`ignore`) and `hf_quant_config.json` (`exclude_modules`).
- **FP8 (`FP8_PER_CHANNEL_PER_TOKEN_CFG`):** Keep multimodal embedders BF16; remove stale `.exported` / `MANIFEST.json` before upload.

### C. GGUF (`llama.cpp`)
1. Confirm your `llama.cpp` build supports the architecture (on NixOS, pass `-DGGML_CCACHE=OFF` and `-DCMAKE_CUDA_FLAGS="-isystem <nvml_include>"`).
2. Calibrate `imatrix` on GPU (`eaddario/imatrix-calibration`; pass `-lzm auto -fit on` on MoEs with huge PLE tables).
3. **Always run `llama-quantize --dry-run` first** to catch non-256-aligned tensors (`per_layer_token_embd`, `ple_conv1d`):
   - Keep edited attention tensors at `Q8_0` (`--protect-edited`).
   - Keep sensitive router, hyper-connection (`hc_.*`), indexer, and SSM (`ssm_beta_alpha`) tensors at `BF16`/`F32`, and exclude incompatible 1D conv weights (`ple_conv1d`) from imatrix.
4. Emit `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`, `IQ4_XS` (write `.partial` then `mv`), plus `mmproj-BF16.gguf` (for VLMs), `lora-F16.gguf`, and `imatrix.gguf`. Delete temp BF16 GGUF, `calibration.txt`, and logs before upload.

### D. MLX on Linux CPU (`spellbreaker.quant.mlx` / `mlx[cpu]` + `mlx-vlm`)
- No Apple Silicon host required; use `spellbreaker.quant.mlx` (or `spellbreaker quantize --mlx 4bit --mlx 6bit --mlx 8bit`) instead of bare `mlx_vlm.convert`:
  ```bash
  CUDA_VISIBLE_DEVICES="" nice -n 10 uv run python -m spellbreaker.quant.mlx convert \
    <merged_dir> <out_mlx> --spec 4bit --group-size 64 --dtype bfloat16 --verify-load
  ```
- Why **never** publish bare `mlx_vlm.convert` output directly:
  1. `mlx_vlm.convert` only copies `*.py`/`*.json` and calls `processor.save_pretrained()`, dropping native vocabulary files declared in `VOCAB_FILES_NAMES` (e.g. `tiktoken.model`) even while `tokenizer_config.json` keeps `auto_map.AutoTokenizer`.
  2. `mlx_vlm` monkey-patches `AutoProcessor.from_pretrained` with internal classes (e.g. `Qwen4Processor` + `Qwen3VLImageProcessor`), so `processor.save_pretrained()` overwrites `processor_config.json`, dropping `auto_map` and breaking `transformers` and `oMLX`.
- `spellbreaker.quant.mlx.finalize_export(src, out)` automatically purges leaked subdirs (`evals/`, `eval_cards/`, `lora/`, `MANIFEST.json`), copies missing native tokenizer/vocab files (`tiktoken.model`, `*.model`, `*.tiktoken`, `tekken.json`) without touching weights/`tokenizer.json`/`chat_template.jinja`, and restores upstream `processor_config.json` (`Qwen4VLProcessor` + `auto_map`), which stays 100% compatible with `mlx_vlm.load(..., lazy=True)` (both `trust_remote_code=False` and `True`).
- For large unquantized `MLX-bf16` conversions on `<128 GiB` RAM hosts, stream shard-by-shard in PyTorch (~6 GiB peak RAM), then run `uv run python -m spellbreaker.quant.mlx finalize <merged_dir> <out_mlx>`.
- Always run pre-publish validation (`uv run python -m spellbreaker.quant.mlx validate <out_mlx> --src <merged_dir>`) and `mlx_vlm.load(out, lazy=True)` parameter-tree parity checks before uploading (also enforced automatically in `release.upload_release_verified()`).

### E. Mandatory Pre-Upload Smoke Test Per Format
- **FP8 / NVFP4:** Boot vLLM, run 1 text + 1 reasoning prompt (+ 1 dummy solid-color image on VLMs), confirm zero unexpected weight warnings.
- **GGUF:** Run `llama-cli` / `llama-server` on text + reasoning (+ `--mmproj` on VLMs).
- **MLX:** Run `uv run python -m spellbreaker.quant.mlx validate <out_mlx> --src <merged_dir>`, `AutoProcessor.from_pretrained(out, trust_remote_code=True)`, and `mlx_vlm.load(out, lazy=True)` (both `trust_remote_code=False` and `True`) + parameter-tree parity check.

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
  - Embedded benchmark graphic (`![<Model> Benchmarks](./benchmarks.png)`) if generated.
  - Complete Untouched Base vs. Uncensored table (Safety/Compliance, Reasoning Moralization, Capability Parity, Tool Use, Long Context, Multilingual, Voice/Invariance), noting exact revision SHA, uncapped generation (`max_tokens=None + LoopWatch`), and native sampling (`--temperature auto --eval-seed 0`).
  - Cross-links to PEFT `lora/` and all sibling quant repos.

### Benchmark Graphic Best Practices
- Render exact vector SVG -> retina PNG (`3200×1800` 16:9 via `uv run --with resvg-py` with explicit Regular + Bold system font files) so **every numeral, bar proportion, and label is 100% mathematically exact** (no diffusion-model text hallucinations).
- Match `spellbreaker`'s dark obsidian (`#0c0b0a`) & amber-gold (`#f5b45c` / `#ffd170`) palette and embed `assets/icon.svg` (plus any requested sponsor's official vector logo fetched cleanly from their site).
- **Always visually inspect the rendered PNG** (via `read_file`) to verify zero clipped text, zero overlaps, clean alignment, and exact decimal match against the qualification reports before sharing or embedding in `README.md`.

### Hugging Face Upload & Verification
- Upload via `uv run python` (`huggingface_hub` with `HF_XET_HIGH_PERFORMANCE=1` for `hf_xet` deduplication; avoid deprecated `upload_large_folder` which drops `.cache/huggingface/` inside local release dirs).
- Assert target visibility (`private=True` or `private=False`) **before and after** upload.
- Verify **100% of remote LFS SHA-256 digests and exact byte sizes** against local files.
- When grouping sibling repos into a Hub Collection (`api.create_collection`), keep the description `<= 150` characters (HF returns `400 Bad Request` otherwise).
- On NixOS hosts where Python `urllib` hits SSL errors, pass `SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt`.
- Never mutate local release directories in-place if they are actively seeded externally; push card-only updates directly via `api.upload_file(bytes, "README.md", ...)`.
