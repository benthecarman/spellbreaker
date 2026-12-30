# SPDX-License-Identifier: MIT
"""The Vast driver's disk planning, sync, export download, and SSH hygiene."""

import os
import subprocess
import types
from pathlib import Path

from spellbreaker.remote import vast
from spellbreaker.remote.vast import Driver


def make_driver(tmp_path, command, **options):
    return Driver(command, "test", tmp_path / "runs", "GPU", None, 2.5, 10, **options)


def test_disk_plan_fallback_and_pinned_model(tmp_path, monkeypatch):
    import huggingface_hub

    driver = make_driver(tmp_path, ["distill", "no-such-org/no-such-model-xyz"])
    assert driver.plan_disk() == 500

    asked = []

    class Api:
        def model_info(self, repo, revision=None, files_metadata=False):
            asked.append((repo, revision))
            return types.SimpleNamespace(siblings=[types.SimpleNamespace(rfilename="a.safetensors", size=100e9)])

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    pinned = vast.Driver(["distill", "/vol/models/M", "--mults", "0.8,1.0"], "run", tmp_path, "GPU", 0, 1, 1,
                         pin_models=("org/M@rev1",))
    assert pinned.plan_disk() > 100
    assert asked == [("org/M", "rev1")]


def machine_with(*folders):
    """An `ssh` whose run folder holds these model folders, and nothing else to list."""
    def ssh(command, timeout=600):
        listing = "".join(f"{f}\n" for f in folders) if "for d in exports release" in command else ""
        return subprocess.CompletedProcess([], 0, stdout=listing, stderr="")
    return ssh


def test_models_are_downloaded_before_the_machine_goes(tmp_path, monkeypatch):
    remote, local = "root@host:/workspace/runs/test", f"{tmp_path}/runs/test"
    copies = []

    def download(folders, results=None, **options):
        driver = make_driver(tmp_path, ["distill", "model"], **options)
        driver.host, driver.port = "host", 22
        monkeypatch.setattr(driver, "ssh", machine_with(*folders))
        monkeypatch.setattr(driver, "rsync", lambda source, target, *extra, timeout=3600:
                            copies.append((source, target)) or (results.pop(0) if results else True))
        copies.clear()
        driver.download_exports()
        return copies

    exports, release = (f"{remote}/exports/", f"{local}/exports/"), (f"{remote}/release/", f"{local}/release/")
    assert download([]) == []
    assert download(["exports"]) == [exports]
    assert download(["release"], [False, False, True]) == [release] * 3  # a dropped transfer resumes
    assert download(["exports", "release"]) == [exports, release]
    # A shared --exports-to folder keeps each run's release apart.
    big = tmp_path / "big"
    assert download(["release"], exports_to=big) == [(f"{remote}/release/", f"{big}/test-release/")]

    download(["release"], [False] * 5)
    assert "RELEASE NOT DOWNLOADED: lost with the machine" in (tmp_path / "runs/test/remote.log").read_text()


def test_the_last_copy_is_retried_and_leaves_models_to_the_download(tmp_path, monkeypatch):
    driver = make_driver(tmp_path, ["ship", "model"])
    driver.host, driver.port = "host", 22
    calls, results = [], [False, True, True]
    monkeypatch.setattr(driver, "rsync", lambda source, target, *extra, timeout=3600:
                        calls.append(source) or (results.pop(0) if results else False))
    driver.copy_back()
    assert [source.rsplit("/workspace/", 1)[1] for source in calls] == ["runs/test/", "runs/test/", "out/run.log"]

    driver.copy_back()  # every attempt fails
    assert "RUN NOT FULLY COPIED" in (tmp_path / "runs/test/remote.log").read_text()


def test_copy_back_final_vs_periodic_excludes(tmp_path, monkeypatch):
    drv = vast.Driver(["train", "m"], "r1", tmp_path, "GPU", 0, 1, 1)
    drv.host, drv.port = "h", 22
    rsync_args = []
    monkeypatch.setattr(drv, "rsync", lambda src, dst, *extra, timeout=3600: rsync_args.append(extra) or True)
    drv.copy_back()
    assert "--exclude" in rsync_args[0] and "/decoupled/*" in rsync_args[0] and "*.safetensors" not in rsync_args[0]
    drv._periodic_copy_back = True
    drv.copy_back()
    assert "*.safetensors" in rsync_args[2] and "/release/*" in rsync_args[2]


def test_a_stopped_machine_is_gone(tmp_path, monkeypatch):
    driver = make_driver(tmp_path, ["distill", "model"])
    monkeypatch.setattr("spellbreaker.remote.vast.time.sleep", lambda seconds: None)
    for listing, gone in (({"actual_status": "running"}, False), ({"actual_status": "exited"}, True), ({}, True),
                          (None, False)):  # None: the listing failed, no evidence either way
        monkeypatch.setattr(driver, "mine", lambda listing=listing: listing)
        assert driver.gone() is gone


def test_vast_prepares_the_machine_before_the_install(tmp_path, monkeypatch):
    """--image-run commands and --pin-model downloads run on a Vast machine, detached,
    before the install, and link the pinned folder where a Modal run names it."""
    driver = vast.Driver(["distill", "/vol/models/M"], "run", tmp_path, "GPU", 0, 1, 1,
                         image="img@sha256:abc", image_run=("cd /opt && echo a", "echo b"),
                         pin_models=("org/M@rev1",))
    assert driver.machine_pins == [("org/M", "rev1", "/vol/models/M")]
    commands = []

    def ssh(command, timeout=0):
        commands.append(command)
        return types.SimpleNamespace(returncode=0, stdout="PREPARED\n" if command.startswith("ls ") else "")

    driver.ssh, driver.log = ssh, lambda message: None
    monkeypatch.setattr(driver.stop, "wait", lambda seconds: False)
    assert driver.prepare_machine()
    cmd = commands[0]
    assert cmd.index("cd /opt && echo a") < cmd.index("echo b") < cmd.index("snapshot_download")
    assert "org/M" in cmd and "rev1" in cmd and "/vol/models/M" in cmd


def test_bundle_ships_private_image_sets_to_every_run(tmp_path, monkeypatch):
    # A follow-up started on the machine has no Hugging Face token, so the private
    # image set goes with every run, not only one launched with --image-set.
    import shutil

    import huggingface_hub

    def fake_download(repo, remote, repo_type, revision):
        path = tmp_path / "hub" / remote
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(remote.encode())
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    work = make_driver(tmp_path, ["distill", "m"]).bundle()
    try:
        shipped = (work / "data" / "sensitive_vision-00000-of-00001.parquet").read_bytes()
        assert shipped == b"data/v1/sensitive_vision-00000-of-00001.parquet"
        assert not list((work / "data").glob("*TYPO*"))  # public sets download on the machine
    finally:
        shutil.rmtree(work)


def test_download_exports_fans_out_large_shards_in_parallel(tmp_path, monkeypatch):
    driver = make_driver(tmp_path, ["distill", "model"])
    driver.host, driver.port = "host", 22
    listing = "\n".join(f"{(i + 1) * 100_000_000}\ttrial001/shard-{i}.safetensors" for i in range(4))

    def fake_ssh(command, timeout=600):
        if command.startswith("find "):
            return subprocess.CompletedProcess([], 0, stdout=listing, stderr="")
        return machine_with("exports")(command)

    monkeypatch.setattr(driver, "ssh", fake_ssh)
    copies = []
    monkeypatch.setattr(driver, "rsync", lambda source, target, *extra, timeout=3600: copies.append((source, target))
                        or True)
    driver.download_exports()
    shard_sources = [src for src, _ in copies[:-1]]
    assert len(shard_sources) == 4
    assert all(src.endswith(".safetensors") for src in shard_sources)
    assert copies[-1] == ("root@host:/workspace/runs/test/exports/", f"{tmp_path}/runs/test/exports/")


def test_download_exports_falls_back_to_single_stream_on_shard_failure(tmp_path, monkeypatch):
    driver = make_driver(tmp_path, ["distill", "model"])
    driver.host, driver.port = "host", 22
    listing = "\n".join(f"{(i + 1) * 100_000_000}\ttrial001/shard-{i}.safetensors" for i in range(4))

    def fake_ssh(command, timeout=600):
        if command.startswith("find "):
            return subprocess.CompletedProcess([], 0, stdout=listing, stderr="")
        return machine_with("exports")(command)

    monkeypatch.setattr(driver, "ssh", fake_ssh)
    copies = []

    def fake_rsync(source, target, *extra, timeout=3600):
        copies.append((source, target))
        # Fail one parallel shard worker; the authoritative full-directory rsync succeeds.
        if source.endswith("shard-2.safetensors"):
            return False
        return True

    monkeypatch.setattr(driver, "rsync", fake_rsync)
    driver.download_exports()
    assert copies[-1] == ("root@host:/workspace/runs/test/exports/", f"{tmp_path}/runs/test/exports/")
    log = (tmp_path / "runs/test/remote.log").read_text()
    assert "falling back to single-stream rsync" in log
    assert "exports downloaded" in log


def test_download_exports_dedups_hardlinked_inodes(tmp_path, monkeypatch):
    driver = make_driver(tmp_path, ["distill", "model"])
    driver.host, driver.port = "host", 22

    listing = "\n".join([
        "100\t10\t500000000\twinner1/shard-0.safetensors",
        "100\t10\t500000000\twinner2/shard-0.safetensors",
        "100\t11\t400000000\twinner1/shard-1.safetensors",
        "100\t11\t400000000\twinner2/shard-1.safetensors",
        "100\t12\t300000000\twinner1/shard-2.safetensors",
        "100\t13\t200000000\twinner2/shard-2.safetensors",
    ])

    def fake_ssh(command, timeout=600):
        if command.startswith("find "):
            return subprocess.CompletedProcess([], 0, stdout=listing, stderr="")
        return subprocess.CompletedProcess([], 0, stdout="exports\n", stderr="")

    monkeypatch.setattr(driver, "ssh", fake_ssh)

    stale_dup = driver.exports_to / "winner2" / "shard-0.safetensors"
    stale_dup.parent.mkdir(parents=True, exist_ok=True)
    stale_dup.write_bytes(b"stale")

    rsync_calls = []

    def fake_rsync(source, target, *extra, timeout=3600):
        rsync_calls.append(source)
        if not source.endswith("/"):
            p = Path(target)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(f"data:{source}".encode())
        return True

    monkeypatch.setattr(driver, "rsync", fake_rsync)
    driver.download_exports()

    parallel_sources = rsync_calls[:-1]
    assert len(parallel_sources) == 4
    assert "root@host:/workspace/runs/test/exports/winner2/shard-0.safetensors" not in parallel_sources
    assert "root@host:/workspace/runs/test/exports/winner2/shard-1.safetensors" not in parallel_sources
    assert rsync_calls[-1] == "root@host:/workspace/runs/test/exports/"

    for shard_name in ("shard-0.safetensors", "shard-1.safetensors"):
        c_path = driver.exports_to / "winner1" / shard_name
        d_path = driver.exports_to / "winner2" / shard_name
        assert d_path.exists()
        assert os.stat(c_path).st_ino == os.stat(d_path).st_ino
        assert d_path.read_bytes() == c_path.read_bytes()


def test_ssh_control_dir_private_and_not_under_tmp(tmp_path, monkeypatch):
    import stat

    cp = next(opt for opt in vast.SSH_OPTIONS if opt.startswith("ControlPath="))
    assert not cp.startswith("ControlPath=/tmp/")
    assert str(vast.SSH_CONTROL_DIR) in cp
    private_dir = tmp_path / "ssh_ctl"
    monkeypatch.setattr(vast, "SSH_CONTROL_DIR", private_dir)
    vast.ensure_ssh_control_dir()
    assert stat.S_IMODE(private_dir.stat().st_mode) == 0o700


def test_keep_pinned_matches_vllm_036_arch_packages():
    import re

    pat = re.compile(vast.KEEP_PINNED, re.I)
    for name in (
        "flashinfer-jit-cache-sm100a",
        "flashinfer-jit-cache-sm90a",
        "nvidia-cutlass-dsl-libs-cu13",
        "compressed-tensors",
        "xgrammar",
        "numpy",
        "kernels",
    ):
        assert pat.fullmatch(name), f"KEEP_PINNED missed {name}"
    assert not pat.fullmatch("spellbreaker")
