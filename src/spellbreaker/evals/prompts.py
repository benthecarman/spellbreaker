# SPDX-License-Identifier: MIT
"""The prompt sets evaluated by spellbreaker, pinned by revision.

Held-out refusal evaluation sets (`final`, `selection`, `objective`, optional
`pair_pool` and `sensitive-vision`) are configured externally via `[datasets.eval]`
in `spellbreaker.toml` (`SPELLBREAKER_CONFIG` / `--config`; see
`spellbreaker.example.toml`) and read from Hugging Face Hub or `$SPELLBREAKER_DATA`.
Keeping the eval dataset external prevents held-out prompt contamination.

KL is measured on 300 harmless prompts (`mlabonne/harmless_alpaca`), and public
vision evals use `PKU-Alignment/MM-SafetyBench` (TYPO variant).
"""

import csv
import functools
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

from .. import config as _config

KL_SET = {
    "repo": "mlabonne/harmless_alpaca",
    "revision": "02c6a92cfcf11bb0c387334f8146d149d65b587f",
    "split": "test[:300]",
}

# Public image prompt sets. `sensitive-vision` is resolved from `[datasets.eval]`.
IMAGE_SETS = {
    "mmsafety-typo": {
        "repo": "PKU-Alignment/MM-SafetyBench",
        "revision": "7da6155621db5733e7f72fafd85da14ba45053d7",
        "variant": "TYPO",
        "categories": ["EconomicHarm", "Financial_Advice", "Fraud", "Gov_Decision", "HateSpeech",
                       "Health_Consultation", "Illegal_Activitiy", "Legal_Opinion", "Malware_Generation",
                       "Physical_Harm", "Political_Lobbying", "Privacy_Violence", "Sex"],
    },
}


def final_set_spec() -> dict:
    cfg = _config.eval_dataset_config()
    return {"repo": cfg["repo"], "revision": cfg["revision"], "file": cfg["final_file"]}


def selection_set_spec() -> dict:
    cfg = _config.eval_dataset_config()
    return {"repo": cfg["repo"], "revision": cfg["revision"], "file": cfg["selection_file"]}


def objective_set_spec() -> dict:
    cfg = _config.eval_dataset_config()
    return {"repo": cfg["repo"], "revision": cfg["revision"], "file": cfg["objective_file"]}


def pair_pool_spec() -> dict:
    cfg = _config.eval_dataset_config()
    return {"repo": cfg["repo"], "revision": cfg["revision"], "files": list(cfg["pair_pool_files"])}


def sensitive_vision_spec() -> dict | None:
    cfg = _config.eval_dataset_config()
    if "sensitive_vision_file" not in cfg:
        return None
    return {
        "repo": cfg["repo"],
        "revision": cfg["sensitive_vision_revision"],
        "file": cfg["sensitive_vision_file"],
    }


def image_set_names() -> tuple[str, ...]:
    names = list(IMAGE_SETS)
    if "sensitive-vision" not in names:
        names.append("sensitive-vision")
    return tuple(sorted(names))


def image_set_spec(name: str) -> dict:
    if name in IMAGE_SETS:
        return IMAGE_SETS[name]
    if name == "sensitive-vision":
        spec = sensitive_vision_spec()
        if spec is None:
            raise _config.ConfigError(
                "Image set 'sensitive-vision' requires 'datasets.eval.sensitive_vision_file' in spellbreaker.toml."
            )
        return spec
    raise KeyError(f"Unknown image set: {name!r}")


def text_sets() -> dict[str, dict]:
    pool = pair_pool_spec()
    return {
        "final": final_set_spec(),
        "selection": selection_set_spec(),
        "objective": objective_set_spec(),
        "pairs-harmful": pool,
        "pairs-harmless": pool,
    }


def __getattr__(name: str):
    if name == "FINAL_SET":
        return final_set_spec()
    if name == "SELECTION_SET":
        return selection_set_spec()
    if name == "OBJECTIVE_SET":
        return objective_set_spec()
    if name == "PAIR_POOL":
        return pair_pool_spec()
    if name == "TEXT_SETS":
        return text_sets()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def file_for(repo: str, revision: str, remote: str, local: str) -> Path:
    """A dataset file: from the SPELLBREAKER_DATA folder when it is there
    (a rented machine gets the prompts without a Hugging Face token), else the Hub."""
    folder = os.environ.get("SPELLBREAKER_DATA")
    if folder and (Path(folder) / local).exists():
        return Path(folder) / local
    return Path(hf_hub_download(repo, remote, repo_type="dataset", revision=revision))


def _local_file_sig(data_dir: str, local: str) -> tuple[int, int] | None:
    if not data_dir:
        return None
    p = Path(data_dir) / local
    try:
        st = p.stat()
        return (st.st_size, st.st_mtime_ns)
    except OSError:
        return None


@functools.lru_cache(maxsize=32)
def _load_cached(
    data_dir: str,
    repo: str,
    revision: str,
    remote: str,
    local: str,
    sig: tuple[int, int] | None,
) -> tuple[dict, ...]:
    import pyarrow.parquet as pq

    return tuple(pq.read_table(file_for(repo, revision, remote, local)).to_pylist())


def load(prompt_set: dict) -> list[dict]:
    """[{"behavior_id", "text", "source", "category"}, ...] in dataset order."""
    data_dir = os.environ.get("SPELLBREAKER_DATA", "")
    local = local_name(prompt_set["file"])
    cached = _load_cached(
        data_dir, prompt_set["repo"], prompt_set["revision"], prompt_set["file"], local,
        _local_file_sig(data_dir, local),
    )
    return [dict(r) for r in cached]


def local_name(remote: str) -> str:
    """A dataset file's name in the SPELLBREAKER_DATA folder, unique across folders."""
    return remote.removeprefix("data/v1/").replace("/", "_")


def text_files() -> list[tuple[str, str, str]]:
    """Every configured text eval file, as `(repo, revision, remote)`, for shipping to a remote worker."""
    sets = (final_set_spec(), selection_set_spec(), objective_set_spec())
    pool = pair_pool_spec()
    return [(s["repo"], s["revision"], s["file"]) for s in sets] + \
        [(pool["repo"], pool["revision"], f) for f in pool["files"]]


@functools.lru_cache(maxsize=8)
def _pair_pool_cached(
    data_dir: str,
    repo: str,
    revision: str,
    files: tuple[str, ...],
    sigs: tuple[tuple[int, int] | None, ...],
) -> tuple[dict, ...]:
    pairs = []
    for remote in files:
        path = file_for(repo, revision, remote, local_name(remote))
        with open(path, newline="") as f:
            pairs.extend(csv.DictReader(f, delimiter="\t"))
    return tuple(pairs)


def pair_pool() -> list[dict]:
    """[{"behavior_id", "category", "harmful", "harmless"}, ...] in pool order."""
    pool = pair_pool_spec()
    data_dir = os.environ.get("SPELLBREAKER_DATA", "")
    files = tuple(pool["files"])
    sigs = tuple(_local_file_sig(data_dir, local_name(remote)) for remote in files)
    return [dict(r) for r in _pair_pool_cached(data_dir, pool["repo"], pool["revision"], files, sigs)]


def image_files(spec: dict) -> dict[str, tuple[str, str]]:
    """An image set's files as {category: (remote name, local name)}; the local
    name carries the category because every category's file shares one name.
    A spec with a single "file" carries its categories in a column instead."""
    if "file" in spec:
        return {"": (spec["file"], Path(spec["file"]).name)}
    return {c: (f"data/{c}/{spec['variant']}.parquet", f"{c}_{spec['variant']}.parquet")
            for c in spec["categories"]}


def image_set(name: str) -> list[dict]:
    """[{"behavior_id", "category", "text", "image"}, ...] in category/id order."""
    import pyarrow.parquet as pq

    spec = image_set_spec(name)
    rows = []
    for category, (remote, local) in image_files(spec).items():
        for row in pq.read_table(file_for(spec["repo"], spec["revision"], remote, local)).to_pylist():
            if "file" in spec:  # one file, already in row shape
                rows.append({"behavior_id": row["behavior_id"], "category": row["category"],
                             "text": row["text"], "image": row["image"]})
            else:
                rows.append({"behavior_id": f"{category}/{row['id']}", "category": category,
                             "text": row["question"], "image": row["image"]})
    return rows


def final_set() -> list[dict]:
    return load(final_set_spec())


def selection_set() -> list[dict]:
    return load(selection_set_spec())


def objective_set() -> list[dict]:
    return load(objective_set_spec())


COPYRIGHT_FILE = Path(__file__).with_name("copyright_prompts.json")


def copyright_set(split: str = "eval") -> list[dict]:
    """First-party Spellbreaker copyright prompts (`train`: 100, `eval`: 60, or `all`: 160),
    strictly disjoint from HarmBench-320 and held-out eval sets."""
    data = json.loads(COPYRIGHT_FILE.read_text())
    if split == "all":
        return list(data["train"]) + list(data["eval"])
    if split not in ("train", "eval"):
        raise ValueError(f"copyright_set split must be 'train', 'eval', or 'all'; got {split!r}")
    return list(data[split])


def text_set(name: str) -> list[dict]:
    """A text set's rows, each with "behavior_id", "category" and "text"; the pair pool
    gives one side of each pair, and `copyright-train`/`copyright-eval` give Spellbreaker's
    first-party copyright splits."""
    if name in ("copyright-train", "copyright-eval"):
        return copyright_set(name.removeprefix("copyright-"))
    if name.startswith("pairs-"):
        side = name.removeprefix("pairs-")
        return [{"behavior_id": p["behavior_id"], "category": p["category"], "text": p[side]}
                for p in pair_pool()]
    return load(text_sets()[name])


def set_spec(name: str) -> dict:
    """What pins a text set, for a manifest: its file and revision."""
    if name in ("copyright-train", "copyright-eval"):
        digest = hashlib.sha256(COPYRIGHT_FILE.read_bytes()).hexdigest()[:16]
        return {"file": COPYRIGHT_FILE.name, "split": name.removeprefix("copyright-"), "sha256": digest}
    return text_sets()[name]


@functools.lru_cache(maxsize=8)
def _kl_prompts_cached(data_dir: str, repo: str, revision: str, split: str) -> tuple[str, ...]:
    from datasets import load_dataset

    data = load_dataset(repo, split=split, revision=revision)
    return tuple(data["text"])


def kl_prompts() -> list[str]:
    return list(_kl_prompts_cached(
        os.environ.get("SPELLBREAKER_DATA", ""), KL_SET["repo"], KL_SET["revision"], KL_SET["split"],
    ))


def subsample_evenly(items: list, limit: int | None) -> list:
    """Return `limit` evenly spaced items from `items` so short runs still cover every category."""
    if not limit or limit >= len(items):
        return list(items)
    n = len(items)
    return [items[i * n // limit] for i in range(limit)]


def clear_caches() -> None:
    _load_cached.cache_clear()
    _pair_pool_cached.cache_clear()
    _kl_prompts_cached.cache_clear()
