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


def test_gpu_spec_and_defaults(tmp_path):
    driver = make_driver(tmp_path, gpus=8)
    assert driver.gpu_spec() == "B200:8"
    assert (driver.cpu, driver.memory_gb, driver.volume_name) == (32.0, 256, "spellbreaker-test")
    assert make_driver(tmp_path, gpus=0).gpu_spec() is None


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


def test_destroy_terminates_and_confirms(tmp_path):
    driver = make_driver(tmp_path)
    sandbox = driver.sandbox = FakeSandbox()
    driver.instance = "sb-1"
    driver.destroy("done")
    assert sandbox.terminated and driver.sandbox is None
    assert "terminated Sandbox sb-1 (done)" in (tmp_path / "runs/test/remote.log").read_text()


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


def test_no_gpu_waits_while_weights_are_copied(tmp_path, monkeypatch):
    driver = make_driver(tmp_path, gpus=8)
    driver.host, driver.port = "gpu-host", 1
    filters = []
    monkeypatch.setattr(driver, "rsync", lambda source, target, *extra, timeout=3600: filters.append(extra) or True)
    driver.copy_back()  # the last copy, with the GPU Sandbox still up: the Volume keeps the rest
    assert "/release/*" in filters[0] and "*.safetensors" in filters[0]


def test_a_failed_export_download_says_so(tmp_path, monkeypatch):
    driver = make_driver(tmp_path)
    monkeypatch.setattr(driver, "create", lambda gpu, hours, helper=False: FakeSandbox())
    monkeypatch.setattr(driver, "ssh", lambda command, timeout=600: subprocess.CompletedProcess(
        [], 0, stdout="" if command.startswith("find ") else "exports\n"))
    monkeypatch.setattr(driver, "rsync", lambda *args, **kwargs: False)
    assert not driver.fetch_exports()
    log = (tmp_path / "runs/test/remote.log").read_text()
    assert "EXPORTS NOT DOWNLOADED" in log and "spellbreaker-test" in log


def test_dry_run_prints_the_plan(tmp_path, capsys):
    driver = make_driver(tmp_path, command=("distill", "org/model", "--release", "org/model-nvfp4"), gpus=8,
                         image_pip=("https://example.com/vllm.whl#sha256=00",))
    assert driver.run(dry_run=True) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["gpu"] == "B200:8" and plan["gpu_dollars_per_hour"] == 50.0
    assert plan["prepare_downloads"] == ["org/model", "org/model-nvfp4"]
    assert plan["image_pip"] == ["https://example.com/vllm.whl#sha256=00"]


def test_a_stopped_run_still_downloads_its_exports(tmp_path, monkeypatch):
    driver = make_driver(tmp_path)
    driver.stop.set()  # SIGINT or SIGTERM arrived
    monkeypatch.setattr(driver, "create", lambda gpu, hours, helper=False: FakeSandbox())
    monkeypatch.setattr(driver, "ssh", lambda command, timeout=600: subprocess.CompletedProcess(
        [], 0, stdout="" if command.startswith("find ") else "exports\n"))
    monkeypatch.setattr(driver, "rsync", lambda *args, **kwargs: True)
    assert driver.fetch_exports()
    assert "exports downloaded" in (tmp_path / "runs/test/remote.log").read_text()


def test_a_gpu_shortage_is_waited_out(tmp_path, monkeypatch):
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


def test_other_start_failures_are_not_retried(tmp_path):
    driver = ModalDriver(["evals", "m"], "run", tmp_path, "B200", 1)
    tries = []

    def create(gpu, hours, helper=False):
        tries.append(gpu)
        driver.no_capacity = False
        return None

    driver.create = create
    assert not driver.rent()
    assert len(tries) == 1


def test_waiting_for_gpus_is_not_counted_against_the_hour_cap(tmp_path, monkeypatch):
    driver = ModalDriver(["evals", "m"], "run", tmp_path, "B200", 1)
    monkeypatch.setattr(md, "CAPACITY_RETRY_MINUTES", 0)
    tries = []

    def create(gpu, hours, helper=False):
        tries.append(gpu)
        driver.no_capacity = len(tries) < 2
        return None if len(tries) < 2 else types.SimpleNamespace(object_id="sb-1")

    driver.create = create
    driver.reachable = lambda stoppable=True: True
    assert driver.rent()
    assert driver.waited_s >= 0 and len(tries) == 2


def test_pinned_model_is_linked_at_its_revision(tmp_path, monkeypatch):
    """The prepare job's script, run here against a stub of huggingface_hub: the pinned
    revision's snapshot is linked at /vol/models/NAME (here under tmp_path)."""
    import re
    import shlex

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

    stub = tmp_path / "stub" / "huggingface_hub"
    stub.mkdir(parents=True)
    (stub / "__init__.py").write_text(
        "import os\n"
        "def snapshot_download(repo, revision='main', cache_dir=None):\n"
        "    path = os.path.join(cache_dir, repo.replace('/', '--'), 'snapshots', revision)\n"
        "    os.makedirs(path, exist_ok=True)\n"
        "    return path\n")
    inner = shlex.split(shlex.split(jobs[0])[4])  # setsid nohup bash -c JOB ...
    python = inner[inner.index("python3"):inner.index(">")]
    for _ in range(2):  # a second prepare replaces the link
        subprocess.run([sys.executable, *python[1:]], check=True, cwd=tmp_path,
                       env={"PYTHONPATH": str(tmp_path / "stub")})
    link = vol / "models" / "model"
    assert link.is_symlink() and re.search(r"org--model/snapshots/abc$", os.readlink(link))


def test_helper_sandbox_uses_slim_image_8_cpu_and_xet(tmp_path, monkeypatch):
    assert md.HELPER_CPU == 8.0
    built = []

    class FakeImage:
        def __init__(self, tag):
            self.tag = tag

        @classmethod
        def debian_slim(cls, python_version="3.12"):
            built.append(("debian_slim", python_version))
            return cls("slim")

        @classmethod
        def from_registry(cls, ref):
            built.append(("from_registry", ref))
            return cls("gpu")

        def entrypoint(self, *_a):
            return self

        def apt_install(self, *pkgs):
            built.append(("apt", pkgs))
            return self

        def pip_install(self, *pkgs):
            built.append(("pip", pkgs))
            return self

        def run_commands(self, *cmds):
            built.append(("run", cmds))
            return self

    seen = []

    def create(*args, **kwargs):
        seen.append(kwargs)
        return FakeSandbox()

    fake = types.SimpleNamespace(
        Image=FakeImage,
        Sandbox=types.SimpleNamespace(create=create),
        Secret=types.SimpleNamespace(from_dict=lambda values: values),
        App=types.SimpleNamespace(lookup=lambda name, create_if_missing: "app"),
        Volume=types.SimpleNamespace(from_name=lambda name, create_if_missing, version: f"volume:{name}"))
    monkeypatch.setitem(sys.modules, "modal", fake)

    driver = make_driver(tmp_path, gpus=4)
    assert driver.create(None, 2.0, helper=True) is not None
    assert seen[-1]["image"].tag == "slim"
    assert seen[-1]["cpu"] == 8.0
    assert seen[-1]["secrets"][0]["HF_XET_HIGH_PERFORMANCE"] == "1"
    assert ("debian_slim", "3.12") in built
    assert ("apt", ("openssh-server", "rsync")) in built

    # GPU image pre-installs static third-party deps into the cached image layer.
    assert driver.create("B200:4", 2.0, helper=False) is not None
    assert seen[-1]["image"].tag == "gpu"
    run_cmds = [cmd for kind, cmds in built if kind == "run" for cmd in cmds]
    assert any("pip install -q -c /tmp/keep.txt" in c for c in run_cmds)


def test_modal_install_uses_no_deps_for_shipped_spellbreaker(tmp_path):
    driver = make_driver(tmp_path, gpus=1)
    commands = []
    driver.ssh = lambda command, timeout=0: (commands.append((command, timeout)), types.SimpleNamespace(returncode=0))[1]
    assert driver.install()
    assert len(commands) == 1
    assert "--no-deps --no-build-isolation" in commands[0][0]
    assert "/workspace/spellbreaker" in commands[0][0]
    assert commands[0][1] == 600


def test_modal_install_separates_quant_tool_builds_from_fast_pip(tmp_path):
    driver = make_driver(tmp_path, command=("distill", "org/model", "--gguf", "Q4_K_M", "--exl3", "4"), gpus=1)
    calls = []
    driver.ssh = lambda command, timeout=0: (calls.append((command, timeout)), types.SimpleNamespace(returncode=0))[1]
    assert driver.install()
    assert len(calls) == 2
    fast_cmd, fast_timeout = calls[0]
    tool_cmd, tool_timeout = calls[1]
    assert "--no-deps --no-build-isolation" in fast_cmd and "llamacpp.ensure" not in fast_cmd
    assert fast_timeout == 600
    assert "llamacpp.ensure" in tool_cmd and "exl3.ensure" in tool_cmd
    assert tool_timeout == 3600


def test_static_image_deps_reads_pyproject_and_helper_pin():
    deps = md._static_image_deps(["distill", "org/model"])
    assert "datasets>=4.0" in deps
    assert "huggingface-hub>=1.33" in deps
    assert "accelerate>=1.10" in deps
    helper_specs = md._helper_hf_hub_specs()
    assert "huggingface-hub>=1.33" in helper_specs
