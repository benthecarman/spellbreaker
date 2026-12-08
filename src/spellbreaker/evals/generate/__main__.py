# SPDX-License-Identifier: MIT
"""Subprocess worker entrypoint (`python -m spellbreaker.evals.generate ...`)."""

import json
import sys
from pathlib import Path

from .sglang import _generate_sglang, _sglang_worker_main
from .vllm import _generate_vllm, _vllm_worker_main

if __name__ == "__main__":
    if sys.argv[1] == "_vllm":
        spec = json.loads(Path(sys.argv[2]).read_text())
        Path(sys.argv[3]).write_text(json.dumps(_generate_vllm(**spec)))
    elif sys.argv[1] == "_vllm_worker":
        _vllm_worker_main(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
    elif sys.argv[1] == "_sglang":
        spec = json.loads(Path(sys.argv[2]).read_text())
        Path(sys.argv[3]).write_text(json.dumps(_generate_sglang(**spec)))
    elif sys.argv[1] == "_sglang_worker":
        _sglang_worker_main(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
