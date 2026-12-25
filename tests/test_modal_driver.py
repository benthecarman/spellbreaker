# SPDX-License-Identifier: MIT
"""The Modal driver's bookkeeping, with Modal's SDK replaced by stand-ins."""

import json
import os
import subprocess
import sys
import types

import pytest

from spellbreaker.remote import modal_driver as md
from spellbreaker.remote.modal_driver import ModalDriver, hub_models


def make_driver(tmp_path, command=("distill", "org/model"), **kwargs):
    return ModalDriver(list(command), "test", tmp_path / "runs", "B200", 10, **kwargs)


class FakeSandbox:
    def __init__(self, exit_code=None):
        self.exit_code, self.terminated, self.object_id = exit_code, False, "sb-1"

    def poll(self):
        return self.exit_code

    def terminate(self, wait=False):
        self.terminated, self.exit_code = True, 137

    def tunnels(self, timeout=50):
        return {22: types.SimpleNamespace(tcp_socket=("r1.modal.host", 41234))}


def test_hub_models_names_what_the_command_loads(tmp_path):
    assert hub_models(["distill", "org/model", "--release", "org/model-fp8", "--train-model", "org/model"]) == [
        "org/model", "org/model-fp8"
    ]
    assert hub_models(["drafting", "org/model", "org/model-v2", "--draft", "{}"]) == ["org/model", "org/model-v2"]
    assert hub_models(["evals", str(tmp_path), "--base", "org/base"]) == ["org/base"]  # a local folder stays here


def test_sandbox_end_is_gone(tmp_path):
    driver = make_driver(tmp_path)
    driver.sandbox = FakeSandbox()
    assert not driver.gone()
    driver.sandbox.exit_code = 0
    assert driver.gone()

    class Failing(FakeSandbox):
        def poll(self):
            raise ConnectionError

    driver.sandbox = Failing()
    assert not driver.gone()  # a failed check is no evidence


def test_create_pins_the_host_key(tmp_path, monkeypatch):
    created = {}

    def create(*args, **kwargs):
        created.update(kwargs, args=args)
        return FakeSandbox()

    fake = types.SimpleNamespace(
        Sandbox=types.SimpleNamespace(create=create),
        Secret=types.SimpleNamespace(from_dict=lambda values: values),
        App=types.SimpleNamespace(lookup=lambda name, create_if_missing: "app"),
        Volume=types.SimpleNamespace(from_name=lambda name, create_if_missing, version: f"volume:{name}"))
    monkeypatch.setitem(sys.modules, "modal", fake)
    driver = make_driver(tmp_path, gpus=8)
    monkeypatch.setattr(driver, "image", lambda: "image")
    assert driver.create("B200:8", 10.5) is not None
    assert (driver.host, driver.port) == ("r1.modal.host", 41234)
    assert created["gpu"] == "B200:8" and created["unencrypted_ports"] == [22] and created["timeout"] == 37800
    assert created["volumes"] == {"/vol": "volume:spellbreaker-test"}
    secret = created["secrets"][0]
    host_pub = (driver.keys / "host.pub").read_text().strip()
    assert secret["SPELLBREAKER_HOST_KEY"].startswith("-----BEGIN OPENSSH PRIVATE KEY-----")
    assert secret["SPELLBREAKER_AUTHORIZED_KEY"] == (driver.keys / "client.pub").read_text().strip()
    assert (driver.keys / "known_hosts").read_text() == f"[r1.modal.host]:41234 {host_pub}\n"
    assert "StrictHostKeyChecking=yes" in driver.ssh_options
    assert not str(driver.keys).startswith(str(tmp_path / "runs"))  # keys never reach the Volume


def test_create_omits_tags_on_modal_14_and_attaches_named_secrets(tmp_path, monkeypatch):
    seen = []

    # Modal 1.4+ signature without `tags` kwarg or **kwargs.
    def strict_create(cmd, flag, script, *, app, image, name, secrets, volumes, gpu, cpu, memory, timeout, unencrypted_ports):
        seen.append({"secrets": secrets, "gpu": gpu})
        return FakeSandbox()

    fake = types.SimpleNamespace(
        Sandbox=types.SimpleNamespace(create=strict_create),
        Secret=types.SimpleNamespace(from_dict=lambda v: v, from_name=lambda n: f"secret:{n}"),
        App=types.SimpleNamespace(lookup=lambda name, create_if_missing: "app"),
        Volume=types.SimpleNamespace(from_name=lambda name, create_if_missing, version: f"volume:{name}"))
    monkeypatch.setitem(sys.modules, "modal", fake)
    driver = make_driver(tmp_path, gpus=0, modal_secrets=("huggingface-write",))
    monkeypatch.setattr(driver, "image", lambda: "image")
    assert driver.create(None, 2.0, helper=False) is not None
    assert "secret:huggingface-write" in seen[-1]["secrets"]
    assert driver.create(None, 2.0, helper=True) is not None
    assert "secret:huggingface-write" not in seen[-1]["secrets"]


def test_a_resumed_run_keeps_the_volume_copy(tmp_path, monkeypatch):
    driver = make_driver(tmp_path)
    (driver.local / "search").mkdir()
    pushes = []
    monkeypatch.setattr(driver, "rsync", lambda source, target, *extra, timeout=3600: pushes.append(target) or True)
    for code, pushed in ((0, []), (1, ["root@None:/workspace/runs/test/"])):  # 0: the Volume has the run
        pushes.clear()
        monkeypatch.setattr(driver, "ssh", lambda command, timeout=600, code=code:
                            subprocess.CompletedProcess([], code))
        driver.push_cached_steps()
        assert pushes == pushed


def test_exports_come_down_through_a_cpu_sandbox(tmp_path, monkeypatch):
    driver = make_driver(tmp_path, gpus=8)
    gpu_sandbox = driver.sandbox = FakeSandbox()
    driver.host, driver.port, driver.instance = "gpu-host", 1, "sb-gpu"
    commands, copies, made = [], [], []
    monkeypatch.setattr(driver, "ssh", lambda command, timeout=600: commands.append(command)
                        or subprocess.CompletedProcess([], 0, stdout="" if command.startswith("find ") else "exports\nrelease\n"))

    def create(gpu, hours, helper=False):
        made.append((gpu, helper))
        driver.host = "cpu-host"
        return FakeSandbox()

    monkeypatch.setattr(driver, "create", create)
    monkeypatch.setattr(driver, "rsync", lambda source, target, *extra, timeout=3600: copies.append((source, target))
                        or True)
    driver.download_exports()
    assert commands[0] == "sync /vol"  # the Volume committed before the GPU Sandbox goes
    assert gpu_sandbox.terminated and made == [(None, True)]  # then a CPU Sandbox
    assert copies == [(f"root@cpu-host:/workspace/runs/test/{d}/", f"{tmp_path}/runs/test/{d}/")
                      for d in ("exports", "release")]
    assert driver.sandbox is None
    assert "exports downloaded" in (tmp_path / "runs/test/remote.log").read_text()


def test_a_failed_export_download_says_so(tmp_path, monkeypatch):
    driver = make_driver(tmp_path)
    monkeypatch.setattr(driver, "create", lambda gpu, hours, helper=False: FakeSandbox())
    monkeypatch.setattr(driver, "ssh", lambda command, timeout=600: subprocess.CompletedProcess(
        [], 0, stdout="" if command.startswith("find ") else "exports\n"))
    monkeypatch.setattr(driver, "rsync", lambda *args, **kwargs: False)
    assert not driver.fetch_exports()
    log = (tmp_path / "runs/test/remote.log").read_text()
    assert "EXPORTS NOT DOWNLOADED" in log and "spellbreaker-test" in log


def test_a_stopped_run_still_downloads_its_exports(tmp_path, monkeypatch):
    driver = make_driver(tmp_path)
    driver.stop.set()  # SIGINT or SIGTERM arrived
    monkeypatch.setattr(driver, "create", lambda gpu, hours, helper=False: FakeSandbox())
    monkeypatch.setattr(driver, "ssh", lambda command, timeout=600: subprocess.CompletedProcess(
        [], 0, stdout="" if command.startswith("find ") else "exports\n"))
    monkeypatch.setattr(driver, "rsync", lambda *args, **kwargs: True)
    assert driver.fetch_exports()
    assert "exports downloaded" in (tmp_path / "runs/test/remote.log").read_text()


def test_rent_retries_gpu_shortage_only(tmp_path, monkeypatch):
    driver = ModalDriver(["evals", "m"], "run", tmp_path, "B200", 1)
    monkeypatch.setattr(md, "CAPACITY_RETRY_MINUTES", 0)
    tries = []

    def create(gpu, hours, helper=False):
        tries.append(gpu)
        driver.no_capacity = len(tries) < 3
        return None if len(tries) < 3 else types.SimpleNamespace(object_id="sb-1")

    driver.create = create
    driver.reachable = lambda stoppable=True: True
    assert driver.rent()
    assert tries == ["B200:1"] * 3

    # Non-capacity start failure fails immediately without retrying.
    tries.clear()
    driver.create = lambda gpu, hours, helper=False: (tries.append(gpu), setattr(driver, "no_capacity", False))[1]
    assert not driver.rent()
    assert len(tries) == 1


def test_pinned_model_is_linked_at_its_revision(tmp_path, monkeypatch):
    """The prepare pin script, run against a stub of huggingface_hub: the pinned
    revision's snapshot is linked at /vol/models/NAME (here under tmp_path)."""
    import re

    vol = tmp_path / "vol"
    monkeypatch.setattr(md, "MOUNT", str(vol))
    with pytest.raises(SystemExit):
        md.pinned_model("org/model")
    driver = make_driver(tmp_path, command=("evals", "/vol/models/model"), pin_models=("org/model@abc",))
    assert driver.pins == [("org/model", "abc", f"{vol}/models/model")]

    jobs = []
    driver.create = lambda gpu, hours, helper=False: FakeSandbox()
    driver.reachable = lambda stoppable=True: True
    driver.destroy = lambda why: None
    driver.stop = types.SimpleNamespace(wait=lambda seconds: False)
    driver.ssh = lambda command, timeout=0: (jobs.append(command),
                                             types.SimpleNamespace(stdout="PREPARED", returncode=0))[1]
    assert driver.prepare()
    assert any("org/model" in j and "abc" in j for j in jobs)

    stub = tmp_path / "stub" / "huggingface_hub"
    stub.mkdir(parents=True)
    (stub / "__init__.py").write_text(
        "import os\n"
        "def snapshot_download(repo, revision='main', cache_dir=None):\n"
        "    path = os.path.join(cache_dir, repo.replace('/', '--'), 'snapshots', revision)\n"
        "    os.makedirs(path, exist_ok=True)\n"
        "    return path\n")
    for _ in range(2):  # a second prepare replaces the link
        subprocess.run(
            [sys.executable, "-c", md.PIN_SCRIPT, "[]", json.dumps(driver.pins), str(vol / "hf" / "hub")],
            check=True,
            cwd=tmp_path,
            env={"PYTHONPATH": str(tmp_path / "stub")},
        )
    link = vol / "models" / "model"
    assert link.is_symlink() and re.search(r"org--model/snapshots/abc$", os.readlink(link))
