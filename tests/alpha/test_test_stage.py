"""One-shot TEST stage: locked without the unlock token; published outputs cannot silently change."""
from __future__ import annotations

from pathlib import Path

import pytest

from alpha.oos import publish, run_test
from alpha.protocol import Gate, LockError
from alpha.settings import Settings, SplitCfg


def test_test_stage_refuses_without_unlock() -> None:
    with pytest.raises(LockError):
        run_test(Settings(stage="test"), Gate.dev(SplitCfg()), "market_full.npz")


def test_publish_keeps_identical_and_refuses_changed(tmp_path: Path) -> None:
    final = tmp_path / "test"
    for content in ("a,b\n1,2\n", "a,b\n1,2\n"):
        staging = tmp_path / "staging"
        staging.mkdir()
        (staging / "ladder.csv").write_text(content, encoding="utf-8")
        publish(staging, final)
    assert (final / "ladder.csv").read_text(encoding="utf-8") == "a,b\n1,2\n"
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "ladder.csv").write_text("a,b\n1,3\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="differ"):
        publish(staging, final)

def test_test_stage_refuses_settings_that_differ_from_the_freeze() -> None:
    # Review I4: TEST must run the frozen configuration, not CLI overrides of it.
    import dataclasses

    from alpha.freeze import frozen_settings
    from alpha.oos import check_frozen_settings

    frozen = {"settings": frozen_settings(Settings(stage="freeze"))}
    check_frozen_settings(Settings(stage="test"), frozen)
    base = Settings(stage="test")
    for changed in (dataclasses.replace(base, costs=dataclasses.replace(base.costs, spread_cap_bps=20.0)),
                    dataclasses.replace(base, portfolio=dataclasses.replace(base.portfolio, max_gross=6.0))):
        with pytest.raises(LockError, match="differ from the freeze"):
            check_frozen_settings(changed, frozen)
    with pytest.raises(LockError, match="no settings"):
        check_frozen_settings(base, {})


def test_refused_publish_removes_its_staging(tmp_path: Path) -> None:
    final, staging = tmp_path / "test", tmp_path / "staging"
    final.mkdir()
    (final / "a.csv").write_text("1\n", encoding="utf-8")
    staging.mkdir()
    (staging / "a.csv").write_text("2\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        publish(staging, final)
    assert not staging.exists()


def test_verify_pins_detects_changed_dev_predictions(tmp_path: Path) -> None:
    from alpha.freeze import pin_files
    from alpha.oos import verify_pins

    f = tmp_path / "1995.parquet"
    f.write_bytes(b"abc")
    pins = pin_files([f])
    verify_pins(pins)
    f.write_bytes(b"abd")
    with pytest.raises(LockError, match="1995.parquet"):
        verify_pins(pins)


def test_rehearsal_needs_the_locked_gate(tmp_path: Path) -> None:
    from alpha.oos import OosPaths, require_mode

    require_mode(Gate.dev(SplitCfg()), rehearsal=True)
    with pytest.raises(LockError):
        require_mode(Gate.dev(SplitCfg()), rehearsal=False)
    opened = Gate(True, Gate.dev(SplitCfg()).last_day, Gate.dev(SplitCfg()).last_formation, 2015)
    with pytest.raises(LockError, match="rehearsal"):
        require_mode(opened, rehearsal=True)
    assert OosPaths().results.name == "results"


def test_dev_reproduction_reports_the_largest_gap() -> None:
    import numpy as np
    import pandas as pd

    from alpha.oos import dev_reproduction

    dates = pd.bdate_range("2015-12-28", "2016-01-05")
    full = pd.DataFrame({"date": dates, "net_ret": np.arange(len(dates)) * 1e-3})
    dev = full[full["date"] <= "2015-12-31"].assign(net_ret=lambda d: d["net_ret"] + [0, 0, 2e-4, 0])
    rep = dev_reproduction(full, dev, pd.Timestamp("2015-12-31"))
    assert rep["days"] == 4 and abs(rep["max_abs_diff"] - 2e-4) < 1e-12
