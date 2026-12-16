# SPDX-License-Identifier: MIT
"""Find the largest context a model's vLLM engine starts with on this GPU.

A run should use the longest context the GPU holds, set outright, and vLLM's own fit
(max_model_len -1) is not always it. So try lengths, largest first, each in its own
process (vLLM keeps the GPU until its process exits), and print the first that starts
and generates. vLLM's error for a length that does not fit names a longest one, but the
first such check comes before CUDA graphs and warmup, so it can be too long (Inkling 2 Mini
on a 5090: 9,968 named, 8,896 starts with 128 sequences, 8,496 with lm-eval's 256).

  python experiments/vllm_context_probe.py MODEL [LENGTH ...]   (default 1048576 ... 32768)

Pass the result to evals as SPELLBREAKER_VLLM_CONTEXT, or to a recipe as
model.max_model_len.
"""

import subprocess
import sys

TRY = """
import sys
import torch
from vllm import LLM, SamplingParams
from spellbreaker.evals.generate import vllm_engine_args
model, length, gpus = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
if gpus <= 0:
    gpus = max(1, torch.cuda.device_count())
extra = vllm_engine_args(model, gpus=gpus)
extra.setdefault("max_num_seqs", 128)
extra.setdefault("gpu_memory_utilization", 0.92)
if gpus > 1:
    extra["tensor_parallel_size"] = gpus
llm = LLM(model=model, dtype="bfloat16", seed=0, max_model_len=length, **extra)
llm.generate(["Say hello."], SamplingParams(temperature=0, max_tokens=16))
"""


def main() -> None:
    args = list(sys.argv[1:])
    gpus = 0
    if "--gpus" in args:
        idx = args.index("--gpus")
        gpus = int(args[idx + 1])
        del args[idx : idx + 2]
    model = args[0]
    lengths = [int(n) for n in args[1:]] or [1 << k for k in range(20, 14, -1)]
    for length in lengths:
        run = subprocess.run([sys.executable, "-c", TRY, model, str(length), str(gpus)], capture_output=True, text=True)
        kv = [line for line in run.stdout.splitlines() + run.stderr.splitlines() if "GPU KV cache size" in line]
        print(f"{length}: {'starts' if run.returncode == 0 else 'does not start'}"
              + (f" ({kv[-1].split('] ')[-1]})" if kv else ""), flush=True)
        if run.returncode == 0:
            print(length)
            return
    raise SystemExit("no length started")


if __name__ == "__main__":
    main()
