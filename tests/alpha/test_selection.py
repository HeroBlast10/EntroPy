"""Frozen-configuration selection: best DEV trial per rung, diagnostics ignored, the DEV floor."""
from __future__ import annotations

from pathlib import Path

import pytest

from alpha.explog import log_run, read_log
from alpha.freeze import TRIAL_GRID, dev_floor_ok, select_frozen


def _cfg(rung: str, target: str, lam: float, w: float = 0.0, nav: float = 1e8) -> dict:
    return {"rung": rung, "target": target, "nav": nav, "portfolio": {"lambda_tc": lam, "w_alt": w}}


def _log(p: Path, rung: str, target: str, lam: float, sr: float, kind: str = "trial", window: str = "dev",
         nav: float = 1e8, w: float = 0.0) -> None:
    log_run(p, kind=kind, rung=rung, config=_cfg(rung, target, lam, w, nav), metrics={"net_sharpe": sr},
            window=window)


def test_trial_grid_has_39_trials() -> None:
    assert len(TRIAL_GRID) == 39
    assert sum(t["rung"] == "L5" for t in TRIAL_GRID) == 12 and all(t["window"] == (2005, 2015)
                                                                    for t in TRIAL_GRID if t["rung"] == "L5")


def test_select_frozen_picks_max_dev_sharpe_per_rung(tmp_path: Path) -> None:
    p = tmp_path / "log.csv"
    _log(p, "L4", "demeaned", 0.5, 0.9)
    _log(p, "L4", "rank_gauss", 1.0, 1.1)
    _log(p, "L4", "demeaned", 2.0, 1.1)  # tie with the rank_gauss trial: lower lambda_tc wins
    _log(p, "L1", "demeaned", 1.0, 0.7)
    _log(p, "L5", "demeaned", 1.0, 1.3, window="alt_dev", w=0.25)
    sel = select_frozen(read_log(p))
    assert sel["L4"]["target"] == "rank_gauss" and sel["L4"]["lambda_tc"] == 1.0
    assert sel["L1"]["net_sharpe"] == 0.7 and sel["L5"]["w_alt"] == 0.25


def test_select_ignores_diagnostics(tmp_path: Path) -> None:
    p = tmp_path / "log.csv"
    _log(p, "L4", "demeaned", 1.0, 0.8)
    _log(p, "L4", "demeaned", 1.0, 5.0, kind="diagnostic")
    _log(p, "L4", "demeaned", 0.5, 4.0, nav=5e9)  # capacity run at another NAV is not a DEV trial
    _log(p, "L4", "demeaned", 2.0, 3.0, window="1995-2002")
    assert select_frozen(read_log(p))["L4"]["net_sharpe"] == 0.8


def test_dev_floor(tmp_path: Path) -> None:
    assert dev_floor_ok({"L4": {"net_sharpe": 0.5}}) and not dev_floor_ok({"L4": {"net_sharpe": 0.49}})
    with pytest.raises(KeyError):
        dev_floor_ok({"L1": {"net_sharpe": 2.0}})
