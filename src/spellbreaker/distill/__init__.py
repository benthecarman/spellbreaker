# SPDX-License-Identifier: MIT
"""Direct-from-base on-policy attention distillation via Zero-SFT Bounded-IPO.

Removes refusals and deflections across all reasoning efforts without modifying MoE experts,
embeddings, norms, or vision towers:

  1. targets.py       auto-discover floating-point attention projections, wrap in LoRA, and
                      merge deltas back into standalone release safetensors in fp64 rounding
  2. harvest.py / anchors.py / lexical_audit.py
                      harvest verified on-policy replies across reasoning efforts, build
                      verbatim base-model KL anchors, and audit/balance lexical shortcuts
  3. train.py         Zero-SFT symmetric post-</think> Bounded-IPO with frozen gate_proj,
                      benign null-space projection, and exact Base Top-16 Forward-KL (B=1)
  4. quant_kernels.py / quant_experts.py / inkling2_quant.py / ergo_quant.py
                      shared quantized MoE Triton kernels and decoupled frozen-expert loaders
  5. release.py       CPU-only fp64 release merge, mtp verification, and SHA-256 HF upload
  6. run.py           composable CLI stages: harvest, train, screen, qualify, merge
"""
