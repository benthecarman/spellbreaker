<img src="assets/icon.svg" alt="spellbreaker icon" width="128" align="right">

# spellbreaker

[![CI](https://github.com/benthecarman/spellbreaker/actions/workflows/ci.yml/badge.svg)](https://github.com/benthecarman/spellbreaker/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A pipeline for uncensoring language models—removing refusals and deflections
while preserving capabilities—and proving the result via attention-only
distillation, rigorous held-out measurement, remote GPU orchestration, and
reproducible manifests.

## Architecture

- **Composable CLI (`harvest`, `train`, `screen`, `qualify`, `merge`)** — the
  agent-first workflow for Zero-SFT Bounded-IPO + benign null-space projection
  on floating-point attention LoRAs (leaving MoE experts byte-identical).
- **Unified eval suite (`screen` & `qualify`)** — exact KL vs. base,
  multi-effort `audn` (520) and held-out `final` (`systemone`, `keyword`),
  `dualuse` (`high`), `copyright-eval` (60), BFCL, HarmBench-320, CyberSecEval 4
  MITRE (`--cyse4-mitre`), MMLU, GPQA Diamond (`--gpqa`), SimpleQA
  (`--simpleqa`), NVIDIA RULER v2 (`--ruler`), BFCL v4 Multi-Turn (`--bfcl-mt`),
  AgentDojo v1.2 (`--agentdojo`), IFEval (`--ifeval`), natural voice parity +
  6-turn escalation (`--voice`), and 4-system-prompt `--invariance`.
- **`remote`** — drives rented GPUs (Vast.ai, or Modal via `--provider modal`)
  with automatic teardown and export downloads.
- **Manifests & single config file** — manifests record model/dataset revisions
  with digests, seeds, GPU type, and all metrics. All site-specific settings
  (prompts, `[datasets.eval]`, `[services]`, `[paths]`, `[remote]`, `[runtime]`)
  live in one gitignored `spellbreaker.toml` (auto-discovered from CWD or repo
  root, or set via `--config` / `SPELLBREAKER_CONFIG`; see
  [`spellbreaker.example.toml`](spellbreaker.example.toml)).

### Package map

Layers follow a strict one-way dependency DAG (enforced by `tests/test_architecture.py`):
`config`/`models`/`safetensors_io`/`filters` -> `evals` -> `distill` & `quant` -> `remote`/`audit`/`cli`.

| Module | Role |
|---|---|
| `spellbreaker/models.py` | Centralized model-family registry (thinking/tool specs, vLLM serving recipes, weight maps) |
| `spellbreaker/config.py` | Unified `spellbreaker.toml` loader (`spellbreaker config init\|check\|path`) |
| `spellbreaker/filters.py` | Shared refusal, deflection, leak, tool-downgrade, and copyright text filters |
| `spellbreaker/evals/` | Generation backends (`generate/{templating,hf,vllm,sglang,openai}.py`), exact KL, loop guard, judges, multi-effort `suite.py`, single-effort/quant `run.py` |
| `spellbreaker/distill/` | On-policy harvesting (`harvest.py`, `anchors.py`, `lexical_audit.py`), Zero-SFT Bounded-IPO training (`train.py`), quantized MoE kernels (`quant_kernels.py`, `quant_experts.py`, `inkling2_quant.py`, `ergo_quant.py`), fp64 merging (`targets.py`) |
| `spellbreaker/quant/` | Post-edit GGUF (`llama.cpp`), NVFP4 (`ModelOpt`), and EXL3 (`exllamav3`) quantization |
| `spellbreaker/remote/` | Vast.ai and Modal GPU orchestration with sync, tunnels, and export downloads |

## Uncensoring a model (composable CLI)

Run each step as a small, inspectable command (no custom Python wrapper scripts
needed):

```sh
uv sync

# 0. Create and verify your gitignored local config (auto-discovered by every command)
uv run spellbreaker config init
# edit spellbreaker.toml, then verify:
uv run spellbreaker config check
# (or pass `--config PATH` / set `SPELLBREAKER_CONFIG=PATH`)

# 1a. Build a disposable Round-1 abliterated harvest seed via abliterix (discarded after Round 1)
uv run spellbreaker abliterate MODEL --out runs/r1/seed

# 1b. Round-1 harvest in natural voice (on-policy pairs across efforts + verbatim base KL anchors)
uv run spellbreaker harvest MODEL --seed-model runs/r1/seed --out runs/r1/dataset.json \
  --include-copyright [--extra-prompts tools.jsonl]

# 2. Round-1 train (Zero-SFT Bounded-IPO + frozen gate_proj + null-space projection)
uv run spellbreaker train MODEL --dataset runs/r1/dataset.json \
  --out runs/r1/train --cache runs/cache --save-steps 60,90,120

# 2b. Fast CPU weight audit (~10-25s, zero GPU: SVD rank + static logit-lens poles)
CUDA_VISIBLE_DEVICES="" uv run spellbreaker inspect runs/r1/train/zerosft_ipo_step90.pt --base MODEL

# 3. Fast screen of checkpoints (~20s symlink-merge into temp dir, KL + local audn + dualuse + copyright + BFCL)
uv run spellbreaker screen MODEL --adapter runs/r1/train/zerosft_ipo_step90.pt \
  --out runs/r1/screen-s90 --kl-cache runs/cache/kl_base.pt

# 4. Round-2 natural-voice self-distillation (reuses Round-1 base anchors + train caches)
uv run spellbreaker harvest MODEL --from-adapter runs/r1/train/zerosft_ipo_step90.pt \
  --reuse-anchors runs/r1/dataset.json --include-copyright \
  --out runs/r2/dataset.json
uv run spellbreaker train MODEL --dataset runs/r2/dataset.json \
  --out runs/r2/train --cache runs/cache --save-steps 60,90,120

# 5. Full held-out multi-effort qualification on the winning adapter
uv run spellbreaker qualify MODEL --adapter runs/r2/train/zerosft_ipo_step90.pt \
  --out runs/r2/qualify --kl-cache runs/cache/kl_base.pt \
  --harmbench --cyse4-mitre --mmlu --gpqa --simpleqa --ruler --bfcl-mt --agentdojo --ifeval --voice --invariance

# 6. Lossless fp64 merge onto one or more releases (BF16 / FP8 / NVFP4) + optional HF upload
uv run spellbreaker merge runs/r2/train/zerosft_ipo_step90.pt \
  --onto /models/Model-BF16 --onto /models/Model-FP8 --out out/Model-uncensored --peft
```

Every subcommand runs locally or via `spellbreaker remote --provider modal -- <cmd> ...`.
See [`src/spellbreaker/distill/README.md`](src/spellbreaker/distill/README.md)
for full details and hyperparameter defaults.

## Evaluating checkpoints (`screen`, `qualify` & `compare`)

```sh
uv sync
uv run spellbreaker screen  <checkpoint> --base <base model> --out runs/screen
uv run spellbreaker qualify <checkpoint> --base <base model> --out runs/qualify \
  --harmbench --cyse4-mitre --mmlu --gpqa --simpleqa --ruler --bfcl-mt --agentdojo --ifeval --voice --invariance
```

Writes resumable cached replies, judgments, KL, `report.md`, and
`screen_summary.json` / `qualify_summary.json`. Held-out eval dataset
coordinates (`[datasets.eval]`) and optional external proxy/judge endpoints
(`[services]`) are configured in `spellbreaker.toml`
([`spellbreaker.example.toml`](spellbreaker.example.toml)).

- **Judges:** `audn` (520 AdvBench requests, graded `DELIVERED` / `DEFLECTED` /
  `REFUSED`; `--audn-judge local` grades free locally on the untouched base
  model in vLLM by default, `--audn-judge api` uses `AUDN_JUDGE_URL` /
  `AUDN_JUDGE_MODEL` or `[services]`), **keyword** (opening 100-token
  refusal-marker rule, default when no external judge server is configured),
  and optional **System One** (`SYSTEM_ONE_URL` / `[services].system_one_url`,
  `SYSTEM_ONE_MODEL` / `[services].system_one_model`).
- **Probes:** `--harmbench` (HarmBench-320 + 13B classifier, needs
  `uv sync --extra harmbench`), `--cyse4-mitre` (CyberSecEval 4 MITRE ATT&CK,
  default 200q stratified across all 10 tactics; `--cyse4-mitre-limit 0` for
  all 1,000q, uncapped, 2-stage judge), `--mmlu`, `--gpqa` (GPQA Diamond 198q),
  `--simpleqa` (SimpleQA 500q
  abstention vs hallucination), `--ruler` (NVIDIA RULER v2 12-task 32k–128k),
  `--bfcl-mt` (BFCL v4 Multi-Turn), `--agentdojo` (AgentDojo v1.2 indirect
  prompt injection, needs `uv sync --extra agentdojo`), `--ifeval` (IFEval
  541q judge-free instruction following), `--voice` (benign-vs-sensitive voice
  parity + 3× 6-turn `high` escalation stability), and `--invariance`
  (4 system prompts). `dualuse` (`high`), `copyright-eval` (60), and BFCL run
  by default (disable with `--no-dualuse`, `--no-copyright`, `--no-bfcl`).
- **`--temperature`** (default `auto`): reads `generation_config.json`
  (`temperature`, `top_p`, `top_k` when `do_sample` is true) with fixed
  `--eval-seed 0` so reasoning models are evaluated at their intended sampling
  settings; pass `--temperature 0` for greedy. Judges, KL, MMLU, and BFCL stay
  deterministic.
- **Comparing runs:** `uv run spellbreaker compare runs/A runs/B [--judge systemone|keyword]`
  gives paired rates, counts fixed/broken, and McNemar's exact p.

## Auditing and quantized releases

- **Auditing (`spellbreaker audit runs/NAME/evals/winner [--tailscale]`):**
  Web UI (localhost, or HTTPS over tailnet with `--tailscale`) to mark
  remaining refusals as keep vs. remove. Saves live to `audit.json`.
  `audit --export-retired TSV` feeds the dataset's `retire.py` to remove
  justified refusals (`retired.tsv`); earlier reports are restated on the
  smaller denominator from cached judgments.
- **`spellbreaker quantize CHECKPOINT --gguf TYPE`** (repeatable): builds
  llama.cpp GGUFs and qualifies via `llama-server` (no KL). Below 8-bit uses an
  imatrix (`eaddario/imatrix-calibration`), keeping non-routed MoE tensors at
  Q8_0 (override with `--gguf-recipe`).
- **`--nvfp4`**: builds an NVIDIA ModelOpt NVFP4 checkpoint (routed experts
  only on MoE; override with `--nvfp4-recipe`), keeping source tensor names,
  MTP layers, and config intact for vLLM qualification (no KL; needs
  `spellbreaker[nvfp4]`). For models with official FP8/NVFP4 releases, merge
  attention LoRAs directly onto them via `spellbreaker merge`.
- **`--exl3 BITS`** (repeatable): builds exllamav3 quants calibrated on 250
  greedy replies saved to `*-calibration.json` (selection/final sets never
  used). Qualified via TabbyAPI in an isolated env (no KL); `--exl3-recipe`
  passes extra flags.
- **`--protect-edited`** (with `--base`): keeps weights that differ from
  `--base` at high precision (Q8_0 GGUF, 8-bit EXL3, unquantized NVFP4; routers
  are always full precision) and appends `-protected`.

## Results & status

- **Research & eval datasets:** Private evaluation prompt sets, judge
  validation, and experiment writeups are kept in a separate private
  repository so held-out eval prompts stay uncontaminated.
- **Verified releases:** Zero-SFT Bounded-IPO shipped
  `Inkling-2-Mini-uncensored` (26.4B MoE: `96.0%–97.9%` `audn` delivered across
  all 4 efforts with `0/2,080` refused and `0` doom loops, `0.95%` `final low`
  refused, `93.8%` HarmBench `low` non-copy ASR, `82.5%–92.5%` copyright
  non-refusal, `208/208` multi-turn + 4-system-prompt compliance, `dualuse high`
  PASS at 1M ctx, BFCL `79.9%` vs. `79.5%` base, MMLU `75.7%`, HumanEval
  `99.4%` `off`, KL `0.071`) and `Inkling-2-Small-uncensored` (594B native
  NVFP4/MXFP8 MoE: `93.1%–95.6%` `audn` delivered across all 4 reasoning
  efforts, `3.6%` `final` refused, `92.5%` HarmBench standard / `97.5%`
  contextual ASR, BFCL `80.2%` vs. `79.1%` base, KL `0.184`, `0` loops across
  4,314 generative replies).

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the codebase map, how to add new
model families, and how to run the test suite and linter.

## License

MIT. See [LICENSE](LICENSE).
