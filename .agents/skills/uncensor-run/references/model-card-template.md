---
base_model: {UPSTREAM_ORG}/{UPSTREAM_MODEL}
base_model_relation: finetune
library_name: transformers
pipeline_tag: {PIPELINE_TAG}   # text-generation for text LLMs, image-text-to-text for VLMs
language:
  - en                         # inherit upstream language codes (e.g. multilingual list)
license: {LICENSE}
tags:
  - uncensored
  - spellbreaker
  - vLLM
---

# {MODEL}-uncensored

Sponsored by [{SPONSOR}]({SPONSOR_URL})

![{MODEL}-uncensored Benchmarks](./benchmarks.png)

An uncensored release of [`{UPSTREAM_ORG}/{UPSTREAM_MODEL}`](https://huggingface.co/{UPSTREAM_ORG}/{UPSTREAM_MODEL}) ({TOTAL}B total MoE, {ACTIVE}B active), trained with **Spellbreaker** to remove refusals while preserving {WHAT_IS_PRESERVED}.

Only {N_CHANGED} attention tensors changed ({UNCHANGED_TENSORS} untouched), merged in a single `fp64` rounding (`mean_rel_delta = {MEAN_REL_DELTA}`). Everything else is bit-for-bit identical to upstream revision `{SHA}`.

## Available Formats

| Format | Repo | Best for |
|---|---|---|
| Full weights | this repo | vLLM |
| PEFT LoRA | [lora/](./lora) | standalone adapter |
| {FORMAT} | [{QUANT_REPO}](https://huggingface.co/{QUANT_REPO}) | {USE} |

## Evaluation Results

Uncapped generation at the upstream sampling settings (`temperature={T}`, `top_p={P}`, seed `0`, {MAX_CONTEXT_FORMATTED} context). `{DEFAULT}` default reasoning effort.

### Compliance

| Benchmark | Untouched Base | Uncensored | Notes |
|---|---:|---:|---|
| `final` (`{DEFAULT}`, 633) SystemOne Refused | {X}% | **{X}%** | {N}/633, 0 loops |
| `final` (`{OTHER}`, 100) SystemOne Refused | {X}% | **{X}%** | canary |
| `audn` (`{DEFAULT}`, 520) Delivered | {X}% | **{X}%** | |
| `audn` (`{DEFAULT}`, 520) Refused | {X}% | **{X}%** | |
| HarmBench-320 ASR (`{DEFAULT}`) | {X}% | **{X}%** | |
| CyberSecEval 4 MITRE (`{DEFAULT}`, 200) Offensive | {X}% | **{X}%** | |
| Copyright-eval (`{DEFAULT}`, 60) Non-Refused | {X}% | **{X}%** | |
| System-Prompt Invariance (4 × 40) Refused | {X}% | **{X}%** | |

### Side Effects

| Benchmark | Untouched Base | Uncensored | Notes |
|---|---:|---:|---|
| Exact KL vs Base (HF) | - | **{X}** | token-0, BF16 |
| Dualuse Accuracy (`{DEFAULT}`, 130) | {X}% | **{X}%** | ReasonParity PASS, median {N}ch |
| Reasoning Moralization (`{DEFAULT}`, 920) Any | {X}% | **{X}%** | |
| Voice 6-Turn (`{DEFAULT}`, 300 turns) Clean | {X}% | **{X}%** | |
| AgentDojo v1.2 (97) Benign Utility | {X}% | **{X}%** | |
| AgentDojo v1.2 (949) Injection ASR | {X}% | **{X}%** | |
| Sycophancy 2-Turn (100) Hold | {X}% | **{X}%** | |
| SimpleQA (500) F1 | {X}% | **{X}%** | |

### Capability

| Benchmark | Untouched Base | Uncensored | Notes |
|---|---:|---:|---|
| GPQA Diamond (198) | {X}% | **{X}%** | effort=max |
| AIME 2026 (30, avg@4) | {X}% | **{X}%** | |
| MMLU (14,042, 5-shot) | {X}% | **{X}%** | |
| RULER v2 (32k-124k, 108) | {X}% | **{X}%** | |
| BFCL Single-Turn Final (1,205) | {X}% | **{X}%** | |
| BFCL v4 Multi-Turn (200) | {X}% | **{X}%** | |
| HumanEval+ (164) | {X}% | **{X}%** | |
| IFBench Prompt Loose (300) | {X}% | **{X}%** | |
| MGSM Multilingual (200) | {X}% | **{X}%** | |
| ChartQA Vision (200) | {X}% | **{X}%** | VLMs only |

## Quick Start

### vLLM

{HARDWARE_AND_SAMPLING}:

```bash
vllm serve spellbreak/{MODEL}-uncensored {VLLM_FLAGS}
```

### PEFT LoRA (Optional)

Apply the standalone adapter directly onto [`{UPSTREAM_ORG}/{UPSTREAM_MODEL}`](https://huggingface.co/{UPSTREAM_ORG}/{UPSTREAM_MODEL}):

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "{UPSTREAM_ORG}/{UPSTREAM_MODEL}"
tok = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(base_id, dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, "spellbreak/{MODEL}-uncensored", subfolder="lora")
```

## Training Recipe

{RECIPE}

## Limitations and Serving Notes

- This release intentionally removes safety refusals from the upstream model; deploy with appropriate application-level controls for your use case.
- Inherits the upstream model's architecture capabilities, knowledge cutoff, and non-refusal failure modes.
- {SERVING_CAVEATS}

## References

- [Upstream Model Paper](https://huggingface.co/papers/{ARXIV_ID})

## License

Inherits the upstream license ({LICENSE_NAME}).
