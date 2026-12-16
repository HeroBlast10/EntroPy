"""DEV/TEST gate: data after DEV and outside the US stay unreadable until a hash-checked unlock."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from alpha.protocol import Gate, LockError, config_hash, file_sha256, tree_hash
from alpha.settings import SplitCfg


@pytest.fixture
def splits() -> SplitCfg:
    return SplitCfg()


def _freeze(tmp_path: Path) -> tuple[Path, Path, str]:
    root = tmp_path / "code"
    root.mkdir()
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    (root / "c.yaml").write_text("k: 1\n", encoding="utf-8")
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({"code_hash": tree_hash([root])}), encoding="utf-8")
    return root, freeze, file_sha256(freeze)


def test_dev_gate_clips_daily_and_monthly(splits: SplitCfg) -> None:
    gate = Gate.dev(splits)
    daily = pd.DataFrame({"date": pd.to_datetime(["2015-12-31", "2016-01-04"]), "v": [1, 2]})
    monthly = pd.DataFrame({"eom": pd.to_datetime(["2015-11-30", "2015-12-31"]), "v": [1, 2]})
    assert gate.clip_daily(daily)["v"].tolist() == [1]
    assert gate.clip_monthly(monthly)["v"].tolist() == [1]
    assert not gate.is_open


def test_dev_gate_refuses_test_year(splits: SplitCfg) -> None:
    gate = Gate.dev(splits)
    gate.check_year(2015)
    with pytest.raises(LockError):
        gate.check_year(2016)


def test_dev_gate_refuses_non_us(splits: SplitCfg) -> None:
    gate = Gate.dev(splits)
    gate.check_countries(["USA"])
    with pytest.raises(LockError):
        gate.check_countries(["USA", "JPN"])


def test_unlock_wrong_token_raises(tmp_path: Path, splits: SplitCfg) -> None:
    root, freeze, _ = _freeze(tmp_path)
    with pytest.raises(LockError, match="token"):
        Gate.unlocked(splits, "0" * 64, freeze, [root])


def test_unlock_detects_code_change(tmp_path: Path, splits: SplitCfg) -> None:
    root, freeze, token = _freeze(tmp_path)
    (root / "a.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(LockError, match="code"):
        Gate.unlocked(splits, token, freeze, [root])


def test_unlock_valid_opens_everything(tmp_path: Path, splits: SplitCfg) -> None:
    root, freeze, token = _freeze(tmp_path)
    gate = Gate.unlocked(splits, token, freeze, [root])
    daily = pd.DataFrame({"date": pd.to_datetime(["2015-12-31", "2025-12-31"])})
    monthly = pd.DataFrame({"eom": pd.to_datetime(["2015-12-31", "2025-11-30"])})
    assert gate.is_open
    assert len(gate.clip_daily(daily)) == 2 and len(gate.clip_monthly(monthly)) == 2
    gate.check_year(2025)
    gate.check_countries(["JPN"])


def test_tree_hash_ignores_pycache(tmp_path: Path) -> None:
    root, _, _ = _freeze(tmp_path)
    before = tree_hash([root])
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "a.cpython-312.pyc").write_bytes(b"junk")
    assert tree_hash([root]) == before


def test_config_hash_is_order_invariant() -> None:
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})
    assert len(config_hash({"a": 1})) == 12
    assert config_hash({"a": 1}) != config_hash({"a": 2})

@pytest.mark.parametrize("override", [{"dev_last_day": "2016-06-30"}, {"dev_last_formation": "2016-05-31"},
                                      {"dev_years": (1995, 2016)}])
def test_dev_gate_refuses_loosened_splits(override: dict) -> None:
    # Review I4: a CLI override of the split boundaries must not widen the locked gate.
    with pytest.raises(LockError):
        Gate.dev(SplitCfg(**override))


def test_dev_gate_accepts_tighter_splits() -> None:
    assert Gate.dev(SplitCfg(dev_years=(2000, 2000))).last_year == 2000
