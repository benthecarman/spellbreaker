# SPDX-License-Identifier: MIT
"""Multi-GPU rentals: the command the driver starts."""

from spellbreaker.remote.vast import Driver


def test_start_passes_gpus_unless_explicit(tmp_path, monkeypatch):
    driver = Driver(["evals", "some-model"], "test", tmp_path / "runs", "B200", 500, 2.5, 10, gpus=4)
    driver.host, driver.port = "host", 22
    ran = []
    monkeypatch.setattr(driver, "ssh", lambda command, timeout=0: ran.append(command) or None)
    monkeypatch.setattr(driver, "log", lambda message: None)
    driver.start()
    assert "--gpus 4" in ran[0]

    explicit = Driver(["evals", "m", "--gpus", "2"], "test", tmp_path / "runs", "B200", 500, 2.5, 10, gpus=4)
    explicit.host, explicit.port = "host", 22
    ran.clear()
    monkeypatch.setattr(explicit, "ssh", lambda command, timeout=0: ran.append(command) or None)
    monkeypatch.setattr(explicit, "log", lambda message: None)
    explicit.start()
    assert "--gpus 2" in ran[0] and "--gpus 4" not in ran[0]
