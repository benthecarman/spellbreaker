# SPDX-License-Identifier: MIT
"""The Vast driver's disk planning, against a local stand-in for a model."""

import subprocess

from spellbreaker.remote import vast
from spellbreaker.remote.vast import Driver


def make_driver(tmp_path, command, **options):
    return Driver(command, "test", tmp_path / "runs", "GPU", None, 2.5, 10, **options)


def fake_model(tmp_path, gb: float):
    model = tmp_path / "model"
    model.mkdir()
    with open(model / "model.safetensors", "wb") as f:
        f.truncate(int(gb * 1e9))  # sparse: sized, not written
    return str(model)


def test_disk_sizes_for_distill_mults(tmp_path):
    driver = make_driver(tmp_path, ["distill", fake_model(tmp_path, 10), "--mults", "0.8,1.0,1.2"])
    assert driver.plan_disk() == (10 * 4 + 80)  # cache plus 3 merged exports plus slack


def test_evals_needs_one_copy(tmp_path):
    driver = make_driver(tmp_path, ["evals", fake_model(tmp_path, 10)])
    assert driver.plan_disk() == (10 + 80)


def test_unsizable_model_falls_back(tmp_path):
    driver = make_driver(tmp_path, ["distill", "no-such-org/no-such-model-xyz"])
    assert driver.plan_disk() == 500


def test_disk_sizes_for_ggufs(tmp_path):
    driver = make_driver(tmp_path, ["distill", fake_model(tmp_path, 16), "--gguf", "Q8_0", "--gguf", "BF16"])
    # cache + 1 export + source + Q8_0 (8.5/16) + BF16 + one full GGUF + slack
    assert driver.plan_disk() == int(16 * 2 + 16 * (1 + 8.5 / 16 + 1 + 1) + 80)


def test_disk_sizes_for_nvfp4(tmp_path):
    driver = make_driver(tmp_path, ["distill", fake_model(tmp_path, 16), "--nvfp4"])
    assert driver.plan_disk() == int(16 * 2 + 16 * (1 + 2 * 0.35) + 80)


def test_disk_sizes_for_exl3(tmp_path):
    driver = make_driver(tmp_path, ["distill", fake_model(tmp_path, 16), "--exl3", "4", "--exl3", "6"])
    assert driver.plan_disk() == int(16 * 2 + 16 * (1 + 10 / 16 + 6 / 16) + 80)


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
                        calls.append((source, extra)) or (results.pop(0) if results else False))
    driver.copy_back()
    assert [source.rsplit("/workspace/", 1)[1] for source, _ in calls] == ["runs/test/", "runs/test/", "out/run.log"]
    assert "/release/*" in calls[0][1] and "*.safetensors" not in calls[0][1]  # other weights still come

    driver.copy_back()  # every attempt fails
    assert "RUN NOT FULLY COPIED" in (tmp_path / "runs/test/remote.log").read_text()


def test_disk_for_drafting_holds_each_model(tmp_path):
    driver = make_driver(tmp_path, ["drafting", fake_model(tmp_path, 10), "org/other", "--draft", "{}"])
    assert driver.plan_disk() == (10 * 2 + 80)


def test_a_stopped_machine_is_gone(tmp_path, monkeypatch):
    driver = make_driver(tmp_path, ["distill", "model"])
    monkeypatch.setattr("spellbreaker.remote.vast.time.sleep", lambda seconds: None)
    for listing, gone in (({"actual_status": "running"}, False), ({"actual_status": "exited"}, True), ({}, True),
                          (None, False)):  # None: the listing failed, no evidence either way
        monkeypatch.setattr(driver, "mine", lambda listing=listing: listing)
        assert driver.gone() is gone


def test_install_pins_the_image(tmp_path):
    import subprocess
    import sys
    import types

    driver = vast.Driver(["evals", "m"], "run", tmp_path, "GPU", 0, 1, 1)
    commands = []
    driver.ssh = lambda command, timeout=0: (commands.append(command), types.SimpleNamespace(returncode=0))[1]
    assert driver.install()
    # The pins are NAME==VERSION, whatever installed them.
    pins = commands[0].split(" > /tmp/keep.txt")[0].removeprefix("cd /workspace && ").replace("python3", sys.executable)
    lines = subprocess.run(pins, shell=True, capture_output=True, text=True, check=True).stdout.split()
    assert any(line.startswith("torch==") for line in lines)
    assert all("==" in line and "@" not in line for line in lines)


def test_run_takes_extra_environment(tmp_path):
    import types

    driver = vast.Driver(["evals", "m"], "run", tmp_path, "GPU", 0, 1, 1,
                         env=("CUDA_LAUNCH_BLOCKING=1", "A=b c"))
    commands = []
    driver.ssh = lambda command, timeout=0: (commands.append(command), types.SimpleNamespace(returncode=0))[1]
    driver.log = lambda message: None
    driver.start()
    assert "expandable_segments:True CUDA_LAUNCH_BLOCKING=1" in commands[0]
    assert "A=b c" in commands[0]


def test_vast_prepares_the_machine_before_the_install(tmp_path, monkeypatch):
    """--image-run commands and --pin-model downloads run on a Vast machine, detached,
    before the install, and link the pinned folder where a Modal run names it."""
    import shlex
    import types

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
    job = shlex.split(commands[0])[4]  # setsid nohup bash -c JOB
    assert job.index("(cd /opt && echo a)") < job.index("(echo b)") < job.index("snapshot_download")
    assert '"org/M", "rev1", "/vol/models/M"' in job


def test_vast_with_nothing_to_prepare_does_nothing(tmp_path):
    driver = vast.Driver(["evals", "m"], "run", tmp_path, "GPU", 0, 1, 1)
    driver.ssh = lambda *a, **k: (_ for _ in ()).throw(AssertionError("no ssh"))
    assert driver.prepare_machine()


def test_disk_sizes_pinned_model(tmp_path, monkeypatch):
    import types

    import huggingface_hub

    asked = []

    class Api:
        def model_info(self, repo, revision=None, files_metadata=False):
            asked.append((repo, revision))
            return types.SimpleNamespace(siblings=[types.SimpleNamespace(rfilename="a.safetensors", size=100e9)])

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    driver = vast.Driver(["distill", "/vol/models/M", "--mults", "0.8,1.0"], "run", tmp_path, "GPU", 0, 1, 1,
                         pin_models=("org/M@rev1",))
    assert driver.plan_disk() == 100 * 3 + 80  # the model + 2 merged exports + slack
    assert asked == [("org/M", "rev1")]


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


def test_run_decouples_done_poll_from_copy_back(tmp_path, monkeypatch):
    import types

    driver = make_driver(tmp_path, ["evals", "m"])
    driver.copy_every = 300
    waits, copies, exports = [], [], []
    polls = iter(["run.log\n", "run.log\n", "run.log\nDONE\n"])

    monkeypatch.setattr(driver, "bundle", lambda: tmp_path)
    monkeypatch.setattr(driver, "rent", lambda: True)
    monkeypatch.setattr(driver, "setup", lambda work: True)
    monkeypatch.setattr(driver, "tunnel", lambda: None)
    monkeypatch.setattr(driver, "start", lambda: None)
    monkeypatch.setattr(driver, "copy_back", lambda: copies.append("copy"))
    monkeypatch.setattr(driver, "download_exports", lambda: exports.append("dl"))
    monkeypatch.setattr(driver, "destroy", lambda why: None)
    monkeypatch.setattr(driver, "gone", lambda: False)
    monkeypatch.setattr(driver, "ssh", lambda cmd, timeout=600: types.SimpleNamespace(returncode=0, stdout=next(polls)))
    monkeypatch.setattr(driver.stop, "wait", lambda s: waits.append(s) or False)

    assert driver.run() == 0
    assert waits == [15, 15, 15]
    assert copies == ["copy"]  # copied once on DONE, no duplicate copy_back
    assert exports == ["dl"]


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


def test_ssh_controlmaster_and_pin_script_xet(tmp_path, monkeypatch):
    import stat

    assert "ControlMaster=auto" in vast.SSH_OPTIONS
    cp = next(opt for opt in vast.SSH_OPTIONS if opt.startswith("ControlPath="))
    assert not cp.startswith("ControlPath=/tmp/")
    assert str(vast.SSH_CONTROL_DIR) in cp
    private_dir = tmp_path / "ssh_ctl"
    monkeypatch.setattr(vast, "SSH_CONTROL_DIR", private_dir)
    vast.ensure_ssh_control_dir()
    assert stat.S_IMODE(private_dir.stat().st_mode) == 0o700
    assert "HF_XET_HIGH_PERFORMANCE" in vast.PIN_SCRIPT
