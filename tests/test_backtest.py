from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from entropy.backtest import run_backtest
from entropy.config import Config, CostModel
from entropy.data.panel import Panel

FREE = CostModel(per_share=0.0, min_per_order=0.0, pass_through_per_share=0.0, sec_fee_rate=0.0,
                 borrow_rate_annual=0.0, withholding_rate=0.30, impact_coef=0.0)


def cfg(costs=FREE, hedge_band=10.0) -> Config:
    base = Config()
    strategy = replace(base.strategy, n_buy=1, n_hold=1, hedge_band=hedge_band, min_trade_usd=0.0)
    return replace(base, strategy=strategy, costs=costs)


def panel(n=8, ret_a=None, retx_a=None, ret_b=None, spy_ret=None, spy_retx=None) -> Panel:
    dates = pd.bdate_range("2021-03-01", periods=n)
    z = np.zeros(n)
    ra = z.copy() if ret_a is None else np.asarray(ret_a, float)
    rxa = ra.copy() if retx_a is None else np.asarray(retx_a, float)
    rb = z.copy() if ret_b is None else np.asarray(ret_b, float)
    ret = pd.DataFrame({"A": ra, "B": rb}, index=dates)
    retx = pd.DataFrame({"A": rxa, "B": rb}, index=dates)
    close = 100 * (1 + retx.fillna(0)).cumprod()
    close[ret.isna()] = np.nan
    sr = z.copy() if spy_ret is None else np.asarray(spy_ret, float)
    srx = sr.copy() if spy_retx is None else np.asarray(spy_retx, float)
    mkt_close = pd.Series(500 * np.cumprod(1 + srx), index=dates)
    return Panel(ret=ret, retx=retx, close=close, volume=close * 0 + 1e7,
                 member=pd.DataFrame(True, index=dates, columns=["A", "B"]),
                 mkt_ret=pd.Series(sr, index=dates), mkt_retx=pd.Series(srx, index=dates),
                 mkt_close=mkt_close)


def scores_on(p: Panel, rows, best):
    idx = p.ret.index[list(rows)]
    data = [{"A": 1.0, "B": 0.0} if b == "A" else {"A": 0.0, "B": 1.0} for b in best]
    return pd.DataFrame(data, index=idx)


def test_nav_identity_holds_every_day():
    p = panel(ret_a=[0, .01, -.02, .03, 0, .01, 0, 0])
    res = run_backtest(p, scores_on(p, [1], ["A"]), cfg(costs=CostModel(), hedge_band=0.05), 15_000.0)
    d = res.daily
    np.testing.assert_allclose(d["nav"], d["cash"] + d["long_mv"] + d["short_mv"], atol=1e-9)


def test_target_decided_at_s_trades_at_next_close_and_earns_from_the_day_after():
    p = panel(ret_a=[0, 0, 0.10, 0.05, 0, 0, 0, 0])
    res = run_backtest(p, scores_on(p, [1], ["A"]), cfg(), 15_000.0)
    nav = res.daily["nav"]
    assert nav.iloc[2] == pytest.approx(15_000.0)  # bought at day-2 close, no day-2 gain
    shares = round(0.8 * 15_000 / 100.0)  # sized on the signal-day close
    assert nav.iloc[3] == pytest.approx(15_000.0 + shares * 110.0 * 0.05)
    assert res.trades.iloc[0]["date"] == p.ret.index[2]


def test_long_dividend_credited_net_of_withholding():
    p = panel(ret_a=[0, 0, 0, 0.02, 0, 0, 0, 0], retx_a=[0] * 8)
    res = run_backtest(p, scores_on(p, [1], ["A"]), cfg(), 15_000.0)
    mv = res.daily["long_mv"].iloc[2]
    assert res.daily["withholding"].iloc[3] == pytest.approx(mv * 0.02 * 0.30)
    assert res.daily["nav"].iloc[3] - res.daily["nav"].iloc[2] == pytest.approx(mv * 0.02 * 0.70)


def test_short_hedge_pays_full_dividend():
    p = panel(spy_ret=[0, 0, 0, 0.01, 0, 0, 0, 0], spy_retx=[0] * 8)
    res = run_backtest(p, scores_on(p, [1], ["A"]), cfg(hedge_band=0.05), 15_000.0)
    short = res.daily["short_mv"].iloc[2]
    assert short < 0
    assert res.daily["nav"].iloc[3] - res.daily["nav"].iloc[2] == pytest.approx(short * 0.01)


def test_halted_name_is_held_without_trading():
    ra = [0, 0, 0, np.nan, np.nan, 0.01, 0, 0]
    p = panel(ret_a=ra)
    res = run_backtest(p, scores_on(p, [1], ["A"]), cfg(), 15_000.0)
    assert res.daily["long_mv"].iloc[4] == pytest.approx(res.daily["long_mv"].iloc[2])
    assert len(res.trades) == 1


def test_delisted_name_is_liquidated_at_last_value():
    ra = [0, 0, 0, -0.5, np.nan, np.nan, np.nan, np.nan]
    p = panel(ret_a=ra)
    res = run_backtest(p, scores_on(p, [1], ["A"]), cfg(), 15_000.0)
    d = res.daily
    assert d["long_mv"].iloc[4] == 0.0
    assert d["nav"].iloc[4] == pytest.approx(d["nav"].iloc[3])


def test_full_exit_leaves_no_residual_shares():
    p = panel(ret_a=[0, 0, 0.013, -0.007, 0.011, 0, 0, 0])
    res = run_backtest(p, scores_on(p, [1, 4], ["A", "B"]), cfg(), 15_000.0)
    a_trades = res.trades[res.trades["asset"] == "A"]
    assert a_trades["shares"].sum() == 0
    assert res.daily["long_mv"].iloc[-1] == pytest.approx(
        round(0.8 * res.daily["nav"].iloc[4] / 100.0) * 100.0)


def test_costs_reduce_nav_by_exactly_the_recorded_costs():
    p = panel(ret_a=[0, .01, -.02, .03, 0, .01, 0, 0])
    s = scores_on(p, [1, 4], ["A", "B"])
    free = run_backtest(p, s, cfg(), 15_000.0)
    paid = run_backtest(p, s, cfg(costs=replace(CostModel(), borrow_rate_annual=0.0, impact_coef=0.0)), 15_000.0)
    cost_cols = ["commission", "fees", "impact", "slippage", "borrow"]
    assert paid.daily[cost_cols].sum().sum() > 0
    assert free.daily["nav"].iloc[-1] - paid.daily["nav"].iloc[-1] == pytest.approx(
        paid.daily[cost_cols].sum().sum(), rel=0.02)
