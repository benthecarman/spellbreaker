# SPDX-License-Identifier: MIT
"""CPU-only single-rounding `fp64` release merge, verification, and SHA-256 verified HF upload.

Designed to run either locally or inside a zero-GPU Modal CPU Sandbox (`spellbreaker remote
--provider modal --gpus 0 --secret huggingface-write -- distill ... --stage release`):

  1. Merges one or more attention LoRA adapters onto the untouched release in single-rounding
     `fp64` (`targets.merge_adapters_to_release`), writing `MANIFEST.json`.
  2. Verifies `mtp.safetensors` (when present) is byte-identical via SHA-256.
  3. Exports the equivalent PEFT LoRA under `lora/` and validates any model card `README.md`.
  4. Uploads to Hugging Face in resumable batches, comparing exact remote LFS SHA-256 digests
     (`list_repo_tree`) so replaced shards are always overwritten and untouched shards are
     skipped cleanly, asserting target visibility (`private` vs. `public`) before and after,
     and verifying 100% SHA-256 parity across all `.safetensors` files post-upload.
"""

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..checkpoint_hygiene import validate_checkpoint_assets
from . import targets


def sha256_file(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    with path.open("rb") as f:
        if hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
            except OSError:
                pass
        try:
            if hasattr(hashlib, "file_digest"):
                return hashlib.file_digest(f, "sha256").hexdigest()
            h = hashlib.sha256()
            while True:
                chunk = f.read(chunk_bytes)
                if not chunk:
                    break
                h.update(chunk)
            return h.hexdigest()
        finally:
            if hasattr(os, "posix_fadvise"):
                try:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass


def render_readme(template_text: str, summary: dict) -> str:
    """Interpolate exact `MANIFEST.json` merge stats into a model card and forbid em/en-dashes."""
    rendered = (
        template_text
        .replace("{MEAN_REL_DELTA}", f"{summary['mean_rel_delta'] * 100:.2f}%")
        .replace("{MAX_REL_DELTA}", f"{summary['max_rel_delta'] * 100:.2f}%")
        .replace("{UNCHANGED_TENSORS}", f"{summary['unchanged_tensors']:,}")
        .replace("{EDITED_SHARDS}", str(summary["edited_shards"]))
        .replace("{TOTAL_SHARDS}", str(summary["total_shards"]))
    )
    if "\u2014" in rendered or "\u2013" in rendered:
        raise ValueError("README contains em-dash or en-dash characters; replace with ASCII '-'")
    return rendered


def merge_and_verify_release(
    adapter_specs: list[tuple[Path, float]],
    src_release: Path,
    dst_release: Path,
    base_model_id: str | None = None,
    readme_path: Path | None = None,
    export_lora: bool = True,
) -> dict:
    """Merge `adapter_specs` in single-rounding `fp64`, verify `mtp.safetensors` SHA-256,
    export PEFT LoRA (for single-adapter releases), and write `verify.json`."""
    src = src_release.resolve()
    dst = dst_release
    manifest_p = dst / "MANIFEST.json"
    if manifest_p.exists():
        summary = json.loads(manifest_p.read_text())
    else:
        summary = targets.merge_adapters_to_release(
            adapter_specs, src, dst, write_manifest=True, verbose=True, resume=True,
        )

    mtp_sha = None
    src_mtp = src / "mtp.safetensors"
    if src_mtp.exists():
        dst_mtp = dst / "mtp.safetensors"
        if not dst_mtp.exists():
            raise RuntimeError(f"Merged release missing mtp.safetensors at {dst_mtp}")
        if os.path.samefile(src_mtp, dst_mtp):
            mtp_sha = sha256_file(dst_mtp)
        else:
            src_sz, dst_sz = src_mtp.stat().st_size, dst_mtp.stat().st_size
            if src_sz != dst_sz:
                raise RuntimeError(f"mtp.safetensors size mismatch: {src_sz} != {dst_sz}")
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_src = pool.submit(sha256_file, src_mtp)
                f_dst = pool.submit(sha256_file, dst_mtp)
                h_src, h_dst = f_src.result(), f_dst.result()
            if h_src != h_dst:
                raise RuntimeError(f"mtp.safetensors SHA-256 mismatch: {h_src} != {h_dst}")
            mtp_sha = h_dst

    if export_lora and len(adapter_specs) == 1:
        a_path, mult = adapter_specs[0]
        targets.export_peft_lora(a_path, dst / "lora", base_model=base_model_id or str(src), mult=mult)

    if readme_path is not None and readme_path.exists():
        rendered = render_readme(readme_path.read_text(), summary)
        (dst / "README.md").write_text(rendered)

    verify = {
        "edited_tensors": summary["edited_tensors"],
        "unchanged_tensors": summary["unchanged_tensors"],
        "edited_shards": summary["edited_shards"],
        "total_shards": summary["total_shards"],
        "mean_rel_delta": summary["mean_rel_delta"],
        "max_rel_delta": summary["max_rel_delta"],
        "mtp_sha256": mtp_sha,
    }
    (dst / "verify.json").write_text(json.dumps(verify, indent=2) + "\n")
    return verify


def _remote_lfs_shas(api, repo_id: str) -> dict[str, str]:
    remote: dict[str, str] = {}
    for entry in api.list_repo_tree(repo_id=repo_id, repo_type="model", recursive=True):
        lfs = getattr(entry, "lfs", None)
        if lfs and "sha256" in lfs:
            remote[entry.path] = lfs["sha256"]
    return remote


def upload_release_verified(
    release_dir: Path,
    repo_id: str,
    private: bool = True,
    batch_size: int = 6,
    squash: bool = False,
    token: str | None = None,
    api=None,
    validate: bool = True,
) -> dict:
    """Upload `release_dir` to Hugging Face with pre-publish asset/config validation,
    exact LFS SHA-256 diffing, strict visibility checks before/after upload, and 100%
    post-upload SHA-256 parity verification."""
    t0 = time.time()
    release_dir = Path(release_dir)
    if validate:
        validate_checkpoint_assets(release_dir, strict=True)
    if api is None:
        from huggingface_hub import HfApi

        tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        api = HfApi(token=tok)

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    if not private:
        api.update_repo_settings(repo_id=repo_id, repo_type="model", private=False)
    info_before = api.repo_info(repo_id=repo_id, repo_type="model")
    if bool(info_before.private) is not bool(private):
        raise RuntimeError(f"Refusing to upload: {repo_id} private={info_before.private} != expected {private}")

    # Start local safetensors SHA-256 hashing immediately so it overlaps with Step 1 metadata
    # upload and remote LFS tree listing.
    st_files = sorted(
        p for p in release_dir.iterdir()
        if p.is_file() and p.suffix == ".safetensors"
    )
    hash_pool = ThreadPoolExecutor(max_workers=min(8, len(st_files))) if st_files else None
    hash_futures = [hash_pool.submit(sha256_file, p) for p in st_files] if hash_pool is not None else []
    try:
        # 1. Upload metadata, configs, tokenizer, README, MANIFEST, and lora/ first.
        api.upload_folder(
            folder_path=str(release_dir),
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=["model-*.safetensors", "model.safetensors", "mtp.safetensors"],
            commit_message="Upload config, tokenizer, manifest, LoRA, and model card",
        )

        # 2. Fetch remote LFS SHA-256 digests and collect finished local hashes.
        remote_sha = _remote_lfs_shas(api, repo_id)
        hashes = [fut.result() for fut in hash_futures]
    finally:
        if hash_pool is not None:
            hash_pool.shutdown(wait=True, cancel_futures=True)

    local_shas: dict[str, str] = {}
    pending: list[str] = []
    for p, h in zip(st_files, hashes):
        rel = p.relative_to(release_dir).as_posix()
        local_shas[rel] = h
        if remote_sha.get(rel) != h:
            pending.append(rel)

    if pending and squash:
        stale = [rel for rel in pending if rel in remote_sha]
        if stale:
            from huggingface_hub import CommitOperationDelete

            api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                operations=[CommitOperationDelete(path_in_repo=rel) for rel in stale],
                commit_message="Remove stale overwritten shards before history squash",
            )
        api.super_squash_history(repo_id=repo_id, repo_type="model", commit_message="Squash history for clean release")

    # 3. Upload changed/missing safetensors in resumable batches.
    batches = 0
    for i in range(0, len(pending), batch_size):
        chunk = pending[i : i + batch_size]
        batches += 1
        api.upload_folder(
            folder_path=str(release_dir),
            repo_id=repo_id,
            repo_type="model",
            allow_patterns=chunk,
            commit_message=f"Upload weights batch {batches} ({chunk[0]}..{chunk[-1]})",
        )

    # 4. Verify 100% remote LFS SHA-256 parity and final repo visibility.
    remote_after = _remote_lfs_shas(api, repo_id)
    mismatches = [rel for rel, h in local_shas.items() if remote_after.get(rel) != h]
    if mismatches:
        raise RuntimeError(f"Post-upload SHA-256 mismatch on {len(mismatches)} file(s): {mismatches[:5]}")
    info_after = api.repo_info(repo_id=repo_id, repo_type="model")
    if bool(info_after.private) is not bool(private):
        raise RuntimeError(f"Visibility changed unexpectedly: {repo_id} private={info_after.private}")

    return {
        "repo_id": repo_id,
        "private": bool(info_after.private),
        "total_safetensors": len(local_shas),
        "uploaded_safetensors": len(pending),
        "batches": batches,
        "elapsed_s": round(time.time() - t0, 1),
    }
