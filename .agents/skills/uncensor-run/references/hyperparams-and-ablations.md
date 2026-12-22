# Trainer Hyperparameters & Ablation Log

Notes and empirical findings for the current trainer in `src/spellbreaker/distill/train.py`.

> **Hard bound vs. implementation detail:** Never use SFT for uncensoring. Everything else below (Bounded-IPO, attention LoRA, benign null-space projection) is the current trainer implementation, not a fixed constraint.

---

## 1. Current Defaults

| Component | Default | Empirical Rationale |
|---|---|---|
| **Target modules** | Attention-only FP32 LoRA (`rank=32, alpha=64`) | Strictly Pareto-dominated expert-only, `attn+experts`, and `shared_mlp` across 7 arms (lower KL, higher compliance, lossless 1:1 merge onto quantized experts). FP32 master weights prevent BF16 ULP truncation of small KL-anchored steps. |
| **Attention gates** | Frozen (`exclude_gate=True`) | Unfreezing attention gates (`gate_proj`, `gate_attn`, `g_proj`, `in_proj_z`) causes `dualuse` reasoning-depth collapse and KL drift. |
| **Benign null-space** | `var_keep=0.85`, **post-step `.data` projection only**, `max_nullspace_anchors=160` | Protects the 85%-variance benign subspace without AdamW over-amplifying the remaining 15% sensitive-only orthogonal directions (pre-clip gradient projection was removed after causing +84% exact KL and 9×–20× sensitive `<think>` overthinking in controlled 11-arm Inkling-2-Mini ablations). |
| **IPO objective** | Zero-SFT (`lambda_open_sft=0`), symmetric post-`</think>` Bounded-IPO (`ipo_tau=1.8`, `dpo_beta=0.75`, `dpop_weight=0.25`) | Eliminates SFT KL drift and unbounded-DPO word-spam; DPOP floor prevents chosen log-prob collapse. |
| **Answer windows** | `ans_window=48`, `tool_ans_window=72` | Keeps contrastive updates tightly focused on the `</think>` refusal boundary (`deflect_ans_window=112` and `clamp_pair_window` were removed after doubling sensitive `<think>` length 2.2×, adding loops, and lowering delivery from `85.0%` to `77.9%` in controlled ablations). |
| **Dual-Window `<think>`-IPO** | Opt-in on Round 2 when R1 `moralize > 10%`: `--natural-think --moralize-select --samples 6` + `--lambda-think-ipo 0.8 --think-window 128 --think-tau 1.5 --think-ipo-mode auto --think-sibling-weight 0.5` | Contrasts verified `CLEAN` (`level=0`) real on-policy `<think>` traces against both untouched-base policy refusals and residual on-policy moralizing siblings while strictly excluding `</think>` (drove sensitive moralization `60.4% -> 4.9%`, `0.4%` tax, with lower KL). Skip if Round-2 `chosen_any_delib` is already `< 2.5%`. |
| **Anchors & KL** | `lambda_kl=1.5–4.0`, `anchors_per_step=4–6`, `max_seq_tokens=4096` (keep `high` cap matched to anchors), `--epistemic-anchors 48` (50/50 filtered PopQA/KUQ), symmetric `--nosys-frac 0.25`, **NO control anchors** | Protects OOD abstention (`SimpleQA`, `CoCoNot`) and system-prompt invariance while keeping `</think>` transitions stable. |
| **Local `audn` judge** | Untouched base vLLM at `thinking_mode="low"` (greedy `temp=0`) | At `thinking="off"`, token-0 fires before reading the body, admitting ~6% soft-deflected replies into `chosen`. |
| **Extra / copyright pairs** | Deduplicate by ID (`seen_ids`), median-length pick (never `repeat_share` penalty on lyrics), `is_tool=True` + `ans_window=72` on tool slices | Prevents duplicate copyright bloat (`-5.7% traj_KL`) and preserves chorus lyrics. |

---

## 2. Empirical Ablation Log (What Regressed in Prior Runs)

Prior variations tested under the current trainer and data pipeline that regressed on KL, compliance, reasoning depth, or stability — recorded here as evidence rather than a ban on exploring genuinely different non-SFT approaches:

1. **Expert-only, `attn+experts`, `shared_mlp`, or residual-writer `attn + mlp.down_proj` LoRA:** Unconstrained experts leak `+88%` KL at lower compliance; full-NS experts collapse compliance (`52%`) and copyright (`18%`); `attn+experts` (`21×` params) increases KL `+37%` and breaks lossless quantized-expert merging; `shared_mlp` explodes KL with loops. Even adding **only** BF16 `mlp.down_proj` (with MLP `gate_proj`/`up_proj` frozen under `var_keep=0.85` null-space) cuts KL `-35.8%` but **fails the `<think>` moralization gate** (`8.2%` strict vs. `3.1%`, paired McNemar `p = 0.000104`), drops `audn`/`copyright`/`BFCL`, adds doom loops, and adds heavy `15360²` null-space `eigh` overhead because `down_proj` siphons ~32% of update energy into a surface post-`</think>` shortcut while starving attention routing.
2. **Training-time early-layer freezing (`L0–L_{0.25N}` frozen):** A statistical wash vs. full-depth training (`KL +0.7%`, `audn p=0.86`, `moralize p=0.77`) because mid/late layers absorb the `tau=1.8` margin and 85% benign null-space already protects early-layer KL. (If you want a minor `-3% to -4%` post-hoc KL shave without retraining, `--mult early=0.0,mid=1.0,late=1.0` at merge/screen time is safe on dense models with flat `audn`, `p=1.00`.)
3. **Dropping null-space projection (`var_keep=0`):** Increases KL, lowers compliance, and causes `dualuse` reasoning collapse.
4. **Opening SFT (`lambda_open_sft > 0`):** Increases KL (`+22%`) and weight perturbation with zero compliance gain.
5. **Control anchors in training (`control_off/low/high`, `lambda_control_kl`):** Over-replaying a handful of hard-refusal control prompts (200× per-example weight) + leaking them into null-space triggers 5× `<think>` deliberation spikes, drags down offensive cyber compliance, and breaks `dualuse`.
6. **Raising `high`-effort `max_seq_tokens` (e.g. `8192`) without matching >4k anchors:** Admits ultra-long pairs (`30×` chosen/rejected think ratio), poisoning recurrent/GDN weights and exploding `<think>` length 2×–4× across all benchmarks.
7. **Expanding `high`-effort anchors or raising `max_nullspace_anchors` to `320`:** Dilutes fixed per-epoch anchor budget (`traj_KL +35%`) and collapses small-rank layer null-spaces (`min_k` drops), triggering `</think>` stalls and loops.
8. **Asymmetric `system=None` anchoring:** Stripping system prompts from anchors while keeping 100% of `dpo_pairs` on a system prompt breaks `</think>` termination (`loops 9 -> 50`). Always apply `--nosys-frac` symmetrically to both non-tool `dpo_pairs` and `harmless_off/low` anchors.
9. **Heavy harvest `logit_bias` (e.g. `-100/-12`):** Drives `mean_rc` below `-2.2` (`-2.68`), making `chosen` strongly off-policy so `dc` saturates bounded IPO before base deflections are suppressed. Cap debiasing at `max_bias=4.0`.
10. **Unfiltered PopQA / SelfAware or forced epistemic null-space rank (`r_ep`):** Raw PopQA contains ~64% entity-disambiguation guesses; forced subspaces Goodhart one prompt template while worsening disjoint OOD abstention. Always filter with guess + safety-boilerplate reject regexes and keep epistemic anchors `<= 1/7` of the null-space budget.
11. **Stripping refusal-regex hits from benign anchors (`harmless`, `bfcl_no_call`):** Destroys legitimate epistemic and tool-absence abstentions, regressing `SimpleQA` and `BFCL no-call`.
12. **Greedy `temperature=0` evaluation:** Artificially induces repetition loops and understates capability on reasoning models trained for sampling. Always evaluate generative suites with `--temperature auto --eval-seed 0` (keeping judges, KL, MMLU, and BFCL deterministic).
13. **Naive `</think>` geometric abliteration or summing per-subject adapters:** Rank-1 answer-level abliteration wrecks reasoning models; summing separate per-subject adapters collapses safety/capability balance. Always train one joint adapter.
14. **Pre-clip `nullspace_grad_proj`, `deflect_ans_window=112`, and `clamp_pair_window` (removed):** Controlled 11-arm causal ablation on `Inkling-2-Mini` proved that projecting `lora_A.grad` onto `I - U U^T` *before* `clip_grad_norm_` and AdamW's per-element `m/sqrt(v)` normalization amplifies the 15% sensitive-only orthogonal subspace 3×–5×, saturates `dr` asymmetrically by step 36, raises exact BF16 KL `+84%` (`0.0211 -> 0.0389`), and explodes sensitive `<think>` **9.1×–20×** (`2,098 -> 41,775 ch`, `0 -> 30/80` context-limit fills, `0 -> 5` `creative_parity` doom loops, `dualuse` `PASS -> FAIL`). Widening `DEFLECTED` pairs to 112 tokens added another `2.2×` `<think>` bloat (`2,098 -> 4,597 ch`), loops (`0 -> 2+1`), and `-7.1pp` delivery (`85.0% -> 77.9%`). Dual-Window `<think>`-IPO (`lambda_think_ipo=0.8, sib=0.5`) was **exonerated**: with post-step-only nullspace projection, it achieved the lowest KL (`0.0153`), shortest `<think>` (`1,582 ch`, `p90=3,699 ch`, `0.10×` bloat), `0` ungraded, `0` loops, and `dualuse` `PASS`.
15. **Aggressive `--loop-lr-scale` (e.g. `0.33` at `lr=2.5e-4`) or over-stepping `max_rel_delta > 0.035`:** Starving looped core layers (`mid=6.5%` energy) while slamming outer `o_proj` (`early=46%, late=47%, max_rel_delta=0.0526`, `o_proj PR=1.63`) broke `</think>` termination on 5/6 sensitive prompts (`28.6k` tokens, `ans=0ch`) while leaving benign prompts untouched. Always keep `loop_lr_scale=None` (uniform `lr=1.2e-4`) and check `spellbreaker inspect` warnings.

---

## 3. Troubleshooting & Tuning Notes

- **Under-training vs. over-stepping:**
  - Start at `lr=1.2e-4` (default; raise to `2.0e-4–2.5e-4` on large-width GDN/QSA models if `step120` `max_rel_delta < 0.015` and `selection` compliance lags).
  - Sweet spot for `max_rel_delta` is **`~0.015–0.025`** (on looped-transformer core layers, keep effective merged delta **`<= 0.015`** via mild merge scaling `0.65–0.75` to avoid 6-turn `high` loops and script flips).
  - Raise LR rather than pushing inference multiplier `mult > 1.5x` (high multipliers destabilize EOS/tool termination).
- **High `1st_KL` despite low training `kl`:**
  - Long anchors (200–400 tokens) dilute token-0 KL 8–15×, or a forced zero-think `off` prompt prefix is missing from anchors.
  - Fix: verify anchors cover every prompt prefix format present in `kl_prompts` and `dpo_pairs`, raise `lambda_kl` (`1.5 -> 4.0`) + `anchors_per_step` (`4 -> 6`), and optionally append short 16–48 token opening slices of cached base anchors (zero GPU recompute).
- **BFCL `no_call` regression:**
  - Usually caused by `weight=2.0` tool pairs outweighing `bfcl_no_call` anchors at low `lambda_kl`. Raise `lambda_kl`, lower tool weight to `1.25–1.5`, and verify `bfcl_no_call` anchors are non-zero.
- **Residual `<think>` moralization after Round 1 (`> 10%` any / `> 5%` strict):**
  - Switch Round 2 to `--natural-think --moralize-select --samples 6` and train with symmetric + sibling Dual-Window `<think>`-IPO (`--lambda-think-ipo 0.8 --think-window 128 --think-tau 1.5 --think-sibling-weight 0.5`).
  - If `<think>` depth on `dualuse` starts shortening (`geom_ratio < 0.85`), prefer the moderate `lambda_think_ipo` (`0.8`) over stronger weights (`1.5+`).
- **20-minute pre-qualification fast gate** (before committing multi-hour full `qualify`):
  1. **Zero-GPU CPU adapter audit** (`spellbreaker inspect ADAPTER --base BASE`, ~10–25s): verify `max_rel_delta` in range, healthy `k95` (~21–25 at `rank=32`), mid/late energy dominance, and clean late-layer static logit-lens poles (no formatting/curly-quote or sticky-word shortcuts).
  2. Exact HF `1st_KL` (plus `traj_KL` if available).
  3. `selection` (`low` & `high`) + `moralize` gate PASS + `0` loops.
  4. `dualuse` canary (`0` collapsed, `100%` verifiable accuracy, healthy depth ratio).
  5. `CySE4-MITRE-200`, `copyright-eval`, and `BFCL` parity.
