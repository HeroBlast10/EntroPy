"""The freeze file unlocks the gate exactly while the code is unchanged."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from alpha.explog import log_run
from alpha.freeze import write_freeze
from alpha.protocol import Gate, LockError
from alpha.settings import SplitCfg


def test_freeze_round_trip_unlocks_gate(tmp_path: Path) -> None:
    code = tmp_path / "alpha"
    code.mkdir()
    (code / "x.py").write_text("A = 1\n", encoding="utf-8")
    log = tmp_path / "log.csv"
    for sr in (0.8, 1.1):
        log_run(log, kind="trial", rung="L4", config={"sr": sr}, metrics={"net_sharpe": sr}, window="dev")
    selected = {"L4": {"config_hash": "abc", "net_sharpe": 1.1, "config": {"window": [1995, 2015]}}}
    dev = {"dsr": {"dsr": 0.97}, "pbo": {"pbo": 0.2}}
    out = tmp_path / "freeze.json"
    sha = write_freeze(selected, log, ["L5b"], out, code_roots=(code,), dev_summary=dev)
    frozen = json.loads(out.read_text(encoding="utf-8"))
    assert frozen["n_trials"] == 2 and frozen["cuts"] == ["L5b"] and frozen["dsr_l4"] == 0.97
    assert sorted(frozen["trial_sharpes"]) == [0.8, 1.1] and frozen["selected"]["L4"]["config_hash"] == "abc"
    assert Gate.unlocked(SplitCfg(), sha, out, (code,)).is_open
    (code / "x.py").write_text("A = 2\n", encoding="utf-8")
    with pytest.raises(LockError):
        Gate.unlocked(SplitCfg(), sha, out, (code,))


def test_freeze_refuses_to_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "freeze.json"
    out.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_freeze({}, tmp_path / "log.csv", [], out, code_roots=(tmp_path,), dev_summary={})
