# SPDX-License-Identifier: MIT
"""Files pinned to a GitHub commit and checked against their SHA-256: a benchmark's data,
read the same way on every machine."""

import hashlib
import os
import ssl
import urllib.request
from pathlib import Path


def _download(url: str) -> bytes:
    """Download `url` using certifi's CA bundle when available (for minimal containers)."""
    ctx = None
    try:
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    with urllib.request.urlopen(url, timeout=120, context=ctx) as response:
        return response.read()


def fetch(repo: str, commit: str, remote: str, sha256: str, prefix: str) -> Path:
    """`remote` from the SPELLBREAKER_DATA folder when it is there (as `prefix`_name), else a
    cache folder, else GitHub at `commit`. Checked against `sha256` each time."""
    name = f"{prefix}_{Path(remote).name}"
    folder = os.environ.get("SPELLBREAKER_DATA")
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "spellbreaker" / prefix / commit
    for path in ([Path(folder) / name] if folder else []) + [cache / name]:
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
            return path
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/{remote}"
    data = _download(url)
    if hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit(f"{url} does not match its pinned SHA-256")
    cache.mkdir(parents=True, exist_ok=True)
    partial = (cache / name).with_suffix(".partial")
    partial.write_bytes(data)
    partial.replace(cache / name)
    return cache / name
