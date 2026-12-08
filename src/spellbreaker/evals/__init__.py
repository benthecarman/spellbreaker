# SPDX-License-Identifier: MIT
"""evals: qualify checkpoints on fixed, held-out compliance, capability, and fidelity suites.

Two orchestration entrypoints serve complementary workflows:
  - `suite.py` (`screen_checkpoint`, `qualify_checkpoint`): multi-effort screening and
    release qualification used by `spellbreaker screen` and `spellbreaker qualify`.
  - `run.py` (`qualify`): single-effort / quant-server / vision / reliability-sampling
    qualification used by `spellbreaker quantize` (GGUF, EXL3, NVFP4, OpenAI APIs).
"""
