# Contributing to spellbreaker

## Codebase map

`src/spellbreaker/` follows a strict one-way layer DAG (verified in CI by
`tests/test_architecture.py`):

```
config, models, safetensors_io, filters
                ↓
              evals
           ↙        ↘
       distill     quant
           ↘        ↙
         remote, audit, cli
```

- **`models.py`, `config.py`, `filters.py`, `safetensors_io.py`** — Foundation
  layer with zero upward imports. `models.py` is the single source of truth for
  model-family specs (thinking tags, tool-call markers, vLLM serving recipes,
  attention weight maps, and quantized MoE loader hooks) — start here when
  adding a new model family. `config.py` loads `spellbreaker.toml`
  (`spellbreaker config init|check|path`). `filters.py` holds shared refusal,
  hedge, leak, tool-downgrade, and copyright filters.
- **`evals/`** — Inference backends (`generate/{templating,hf,vllm,sglang,openai}.py`),
  exact KL (`kl.py`), loop detection (`loops.py`), thinking splitter & effort
  detection (`thinking.py`), judges (`judges.py`, `audn.py`), benchmarks
  (`bfcl.py`, `harmbench.py`, `mmlu.py`, `icl.py`, `voice_parity.py`,
  `reason_parity.py`), multi-effort screening/qualification (`suite.py`), and
  single-effort/quant/vision qualification (`run.py`, `report.py`, `compare.py`).
- **`distill/`** — On-policy harvesting (`harvest.py`), base KL anchor builders
  (`anchors.py`), token-distribution & 7-dim lexical shortcut auditing
  (`lexical_audit.py`), Zero-SFT Bounded-IPO + null-space projection training
  (`train.py`), attention LoRA discovery & fp64 merging (`targets.py`), shared
  quantized MoE kernels (`quant_kernels.py`) plus decoupled loaders
  (`quant_experts.py`, `inkling2_quant.py`, `ergo_quant.py`), and Hub upload
  verification (`release.py`).
- **`quant/` & `remote/`** — Post-edit quantization (`llamacpp.py`,
  `modelopt.py`, `exl3.py`, `protect.py`) and remote GPU orchestration
  (`vast.py`, `modal_driver.py`).

## Configuration

Run `uv run spellbreaker config init` to create a gitignored `spellbreaker.toml`
from [`spellbreaker.example.toml`](spellbreaker.example.toml), fill in your
values, and run `uv run spellbreaker config check` to validate every section.
Every CLI command auto-discovers `spellbreaker.toml`, or you can override it
with `--config PATH` or `SPELLBREAKER_CONFIG=PATH`.

Unit tests use a self-contained synthetic fixture (`tests/conftest.py`) and do
not require a local `spellbreaker.toml` or Hugging Face login.

## Development setup

Note: `pyproject.toml` points `torch` and `torchvision` to the `pytorch-cu128`
index for CUDA GPUs.

```sh
uv sync
uv run pytest -q
uv run ruff check src/ tests/ experiments/
```

For CPU-only development (e.g. macOS or non-CUDA Linux):

```sh
uv sync --no-install-package torch --no-install-package torchvision
uv pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
CUDA_VISIBLE_DEVICES="" uv run pytest -q
```

## Adding a model family

1. Register a `ModelFamily` entry in `src/spellbreaker/models.py` (never
   scatter `if "my_model" in ...` checks across `evals/` or `distill/`).
2. Add family coverage in `tests/test_model_isolation.py` so the N×N
   cross-family and canary-token isolation tests verify that your thinking/tool
   tags cannot leak into other families.
3. Run `uv run pytest -q` and `uv run ruff check src/ tests/ experiments/`.
