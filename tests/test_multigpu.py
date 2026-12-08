# SPDX-License-Identifier: MIT
"""Multi-GPU rentals: the offer query and the command the driver starts."""

from spellbreaker.remote.vast import Driver


def make_driver(tmp_path, gpus):
    return Driver(["evals", "some-model"], "test", tmp_path / "runs", "B200", 500, 2.5, 10, gpus=gpus)


def test_offer_query_scales_with_gpus(tmp_path, monkeypatch):
    driver = make_driver(tmp_path, 4)
    seen = []
    monkeypatch.setattr(driver, "vast", lambda *args: seen.append(args) or "[]")
    driver.disk = 500
    driver.offer()
    query = seen[0][2]
    assert "num_gpus=4" in query
    assert "cpu_ram>=768" in query


def test_offer_query_single_gpu_unchanged(tmp_path, monkeypatch):
    driver = make_driver(tmp_path, 1)
    seen = []
    monkeypatch.setattr(driver, "vast", lambda *args: seen.append(args) or "[]")
    driver.disk = 500
    driver.offer()
    query = seen[0][2]
    assert "num_gpus=1" in query
    assert "cpu_ram>=96" in query


def test_start_passes_gpus_to_the_command(tmp_path, monkeypatch):
    driver = make_driver(tmp_path, 4)
    driver.host, driver.port = "host", 22
    ran = []
    monkeypatch.setattr(driver, "ssh", lambda command, timeout=0: ran.append(command) or None)
    monkeypatch.setattr(driver, "log", lambda message: None)
    driver.start()
    assert "--gpus 4" in ran[0]
    assert "--backend vllm" in ran[0]  # the default backend still applies


def test_start_leaves_an_explicit_gpus_alone(tmp_path, monkeypatch):
    driver = Driver(["evals", "m", "--gpus", "2"], "test", tmp_path / "runs", "B200", 500, 2.5, 10, gpus=4)
    driver.host, driver.port = "host", 22
    ran = []
    monkeypatch.setattr(driver, "ssh", lambda command, timeout=0: ran.append(command) or None)
    monkeypatch.setattr(driver, "log", lambda message: None)
    driver.start()
    assert "--gpus 2" in ran[0] and "--gpus 4" not in ran[0]
