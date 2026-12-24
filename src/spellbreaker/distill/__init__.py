# SPDX-License-Identifier: MIT
"""Direct-from-base uncensoring pipeline.

  1. targets.py       discover attention projections, wrap in LoRA, and merge deltas
                      back into release safetensors in fp64 rounding
  2. harvest.py / anchors.py / lexical_audit.py
                      harvest on-policy replies across reasoning efforts, build base
                      KL anchors, and audit/balance lexical shortcuts
  3. train.py         adapter training primitives and the current Bounded-IPO trainer
  4. quant_kernels.py / quant_moe.py / quant_loader.py / quant_experts.py /
     inkling2_quant.py / ergo_quant.py / deepseek_v41_quant.py / nemochonk_quant.py
                      shared quantized Triton kernels, generic frozen-MoE autograd engine,
                      shared shard/multi-GPU loader, and model-specific loaders
  5. release.py       CPU-only fp64 release merge, mtp verification, and SHA-256 HF upload
  6. run.py           5-command CLI: baseline, harvest, train, eval, ship
"""
