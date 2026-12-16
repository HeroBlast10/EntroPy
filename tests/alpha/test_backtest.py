"""Daily mark-to-market engine: timing, drift, halts, delistings, cost accounting, financing."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.backtest import EngineCfg, run
from alpha.market import Market
from alpha.settings import CostCfg

FREE = CostCfg(comm_bps=0.0, sec_fee_bps=0.0, impact_eta=0.0, financing_bps=0.0)


def _market(ret: np.ndarray, tradable: np.ndarray | None = None, terminal: np.ndarray | None = None,
            half_spread: float = 0.0, borrow: float = 0.0) -> Market:
    t, n = ret.shape
    full = np.ones((t, n), dtype=bool)
    return Market(dates=pd.bdate_range("2000-01-03", periods=t), permnos=np.arange(1, n + 1, dtype="int64"),
                  ret=ret.astype("float64"), adv_usd=np.full((t, n), 1e8, "float32"),
                  sigma=np.full((t, n), 0.02, "float32"), half_spread=np.full((t, n), half_spread, "float32"),
                  borrow=np.full((t, n), borrow, "float32"),
                  tradable=full if tradable is None else tradable,
                  terminal=np.zeros((t, n), bool) if terminal is None else terminal,
                  shortable=full)


def _fixed(target: dict[int, float]):
    def rebalance(date: pd.Timestamp, current: pd.Series) -> pd.Series:
        return pd.Series(target, dtype="float64")
    return rebalance


def test_no_return_before_execution() -> None:
    m = _market(np.full((10, 2), 0.01))
    daily = run(m, _fixed({1: 0.5, 2: -0.2}), [m.dates[2]], EngineCfg(cost=FREE))
    g = daily.set_index("date")["gross_ret"]
    assert g.iloc[2] == 0 and g.iloc[3] == 0 and np.isclose(g.iloc[4], 0.5 * 0.01 - 0.2 * 0.01)


def test_gross_equals_weighted_returns() -> None:
    rng = np.random.default_rng(0)
    ret = rng.normal(0, 0.02, (8, 2))
    m = _market(ret)
    daily = run(m, _fixed({1: 1.0, 2: -1.0}), [m.dates[0]], EngineCfg(cost=FREE)).set_index("date")
    w = np.array([1.0, -1.0])
    for i in range(2, 8):
        g = float(w @ ret[i])
        assert np.isclose(daily["gross_ret"].iloc[i], g, atol=1e-12)
        w = w * (1 + ret[i]) / (1 + g)


def test_halted_name_kept_until_tradable() -> None:
    m0 = _market(np.zeros((12, 2)))
    tradable = np.ones((12, 2), bool)
    tradable[6, 0] = False  # name 1 halted on the second execution day
    m = _market(np.zeros((12, 2)), tradable=tradable)
    targets = iter([{1: 0.3, 2: -0.3}, {1: 0.0, 2: 0.0}, {1: 0.0, 2: 0.0}])

    def rebalance(date: pd.Timestamp, current: pd.Series) -> pd.Series:
        return pd.Series(next(targets), dtype="float64")

    daily = run(m, rebalance, [m0.dates[1], m0.dates[5], m0.dates[8]], EngineCfg(cost=FREE)).set_index("date")
    assert np.isclose(daily["long_exposure"].iloc[7], 0.3)   # still held after the halted execution
    assert np.isclose(daily["long_exposure"].iloc[10], 0.0)  # exited once tradable


def test_halted_exit_executes_on_first_tradable_day() -> None:
    # Review I6: the pending target survives the halt and executes when the name can trade.
    tradable = np.ones((22, 2), bool)
    tradable[6, 0] = False
    m = _market(np.zeros((22, 2)), tradable=tradable)
    targets = iter([{1: 0.3, 2: -0.3}, {1: 0.0, 2: 0.0}, {1: 0.0, 2: 0.0}])

    def rebalance(date: pd.Timestamp, current: pd.Series) -> pd.Series:
        return pd.Series(next(targets), dtype="float64")

    daily = run(m, rebalance, [m.dates[1], m.dates[5], m.dates[20]], EngineCfg(cost=FREE)).set_index("date")
    assert np.isclose(daily["long_exposure"].iloc[7], 0.3)  # day 7 starts with the halted position
    assert np.isclose(daily["long_exposure"].iloc[8], 0.0)  # traded out at the day-7 close


def test_newer_signal_supersedes_deferred_target() -> None:
    tradable = np.ones((14, 2), bool)
    tradable[6:10, 0] = False  # halted through both execution days 6 and 9
    m = _market(np.zeros((14, 2)), tradable=tradable)
    targets = iter([{1: 0.3, 2: -0.3}, {1: 0.0, 2: 0.0}, {1: 0.1, 2: -0.1}])

    def rebalance(date: pd.Timestamp, current: pd.Series) -> pd.Series:
        return pd.Series(next(targets), dtype="float64")

    daily = run(m, rebalance, [m.dates[1], m.dates[5], m.dates[8]], EngineCfg(cost=FREE)).set_index("date")
    assert np.isclose(daily["long_exposure"].iloc[9], 0.3)   # still halted
    assert np.isclose(daily["long_exposure"].iloc[11], 0.1)  # the newest target, executed on day 10


def test_delisting_realized_once() -> None:
    ret = np.zeros((10, 2))
    ret[5, 0] = -0.3  # delisting return embedded in CRSP's daily return
    terminal = np.zeros((10, 2), bool)
    terminal[5, 0] = True
    m = _market(ret, terminal=terminal, half_spread=0.001)
    daily = run(m, _fixed({1: 0.5, 2: -0.5}), [m.dates[0]], EngineCfg(cost=FREE)).set_index("date")
    assert np.isclose(daily["gross_ret"].iloc[5], 0.5 * -0.3)
    assert np.isclose(daily["spread"].iloc[5], 0.001 * 0.5 * 0.7 / (1 - 0.15))
    assert (daily["long_exposure"].iloc[6:] == 0).all() and (daily["gross_ret"].iloc[6:] == 0).all()


def test_costs_reconcile() -> None:
    m = _market(np.random.default_rng(1).normal(0, 0.01, (20, 3)), half_spread=0.0005, borrow=0.02)
    targets = iter([{1: 1.0, 2: -0.6, 3: -0.4}, {1: -0.5, 2: 0.5, 3: 0.0}])

    def rebalance(date: pd.Timestamp, current: pd.Series) -> pd.Series:
        return pd.Series(next(targets), dtype="float64")

    daily = run(m, rebalance, [m.dates[1], m.dates[10]], EngineCfg(cost=CostCfg()))
    parts = daily[["comm", "sec_fee", "spread", "impact", "borrow", "financing"]].sum(axis=1)
    assert np.allclose(daily["total_cost"], parts)
    assert np.allclose(daily["net_ret"], daily["gross_ret"] - daily["total_cost"])
    assert daily["impact"].sum() > 0 and daily["sec_fee"].sum() > 0 and daily["borrow"].sum() > 0


def test_financing_only_above_unit_long() -> None:
    cost = CostCfg(comm_bps=0.0, sec_fee_bps=0.0, impact_eta=0.0)
    m = _market(np.zeros((6, 3)))
    one = run(m, _fixed({1: 1.0, 2: -1.0}), [m.dates[0]], EngineCfg(cost=cost)).set_index("date")
    two = run(m, _fixed({1: 1.0, 3: 1.0, 2: -2.0}), [m.dates[0]], EngineCfg(cost=cost)).set_index("date")
    assert one["financing"].iloc[3] == 0
    assert np.isclose(two["financing"].iloc[3], 0.004 / 252)


def test_delay_shifts_pnl() -> None:
    m = _market(np.random.default_rng(2).normal(0, 0.01, (15, 2)))
    lag2 = run(m, _fixed({1: 0.7, 2: -0.7}), [m.dates[2]], EngineCfg(execution_lag=2, cost=FREE))
    lag1 = run(m, _fixed({1: 0.7, 2: -0.7}), [m.dates[3]], EngineCfg(execution_lag=1, cost=FREE))
    assert np.allclose(lag2["net_ret"], lag1["net_ret"])


def test_zero_lag_executes_on_signal_close() -> None:
    m = _market(np.full((10, 2), 0.01))
    daily = run(m, _fixed({1: 0.5, 2: -0.2}), [m.dates[2]], EngineCfg(execution_lag=0, cost=FREE))
    g = daily.set_index("date")["gross_ret"]
    assert g.iloc[2] == 0 and np.isclose(g.iloc[3], 0.5 * 0.01 - 0.2 * 0.01)


def test_window_accepts_strings() -> None:
    m = _market(np.full((10, 2), 0.01))
    daily = run(m, _fixed({1: 0.5}), [m.dates[0]], EngineCfg(cost=FREE), start="2000-01-06", end="2000-01-12")
    assert daily["date"].min() == pd.Timestamp("2000-01-06") and daily["date"].max() == pd.Timestamp("2000-01-12")
