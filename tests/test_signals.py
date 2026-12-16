import numpy as np
import pandas as pd
import pytest

from entropy.config import SignalSpec
from entropy.data.panel import Panel
from entropy.signals import compute_scores, high_52w, low_vol, residual_momentum

SPEC = SignalSpec()


def make_panel(n_rows=820, n_assets=30, seed=0, member=None) -> Panel:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=n_rows)
    assets = [f"A{j:02d}" for j in range(n_assets)]
    mkt = pd.Series(rng.normal(0.0003, 0.01, n_rows), index=dates)
    betas = rng.uniform(0.5, 1.5, n_assets)
    ret = pd.DataFrame(np.outer(mkt.values, betas) + rng.normal(0, 0.015, (n_rows, n_assets)),
                       index=dates, columns=assets)
    close = 50 * (1 + ret).cumprod()
    mem = pd.DataFrame(True, index=dates, columns=assets) if member is None else member
    return Panel(ret=ret, retx=ret, close=close, volume=close * 0 + 1e6, member=mem,
                 mkt_ret=mkt, mkt_retx=mkt, mkt_close=400 * (1 + mkt).cumprod())


def truncate(p: Panel, last: int) -> Panel:
    cut = lambda x: x.iloc[: last + 1]
    return Panel(*(cut(getattr(p, f)) for f in Panel.__dataclass_fields__))


def test_scores_unchanged_when_future_rows_are_removed():
    p = make_panel()
    t = p.ret.index[790]
    full = compute_scores(p, pd.DatetimeIndex([t]), SPEC)
    cut = compute_scores(truncate(p, 790), pd.DatetimeIndex([t]), SPEC)
    pd.testing.assert_frame_equal(full, cut)


def test_residual_momentum_matches_naive_regression():
    p = make_panel(n_assets=5)
    p.ret.iloc[100:110, 2] = np.nan
    i = 800
    got = residual_momentum(p.ret, p.mkt_ret, i, SPEC)
    for a in p.ret.columns:
        est = slice(i - SPEC.est_window + 1, i - SPEC.skip + 1)
        y, x = p.ret[a].iloc[est], p.mkt_ret.iloc[est]
        ok = y.notna()
        beta, alpha = np.polyfit(x[ok], y[ok], 1)
        form = slice(i - SPEC.form_window + 1, i - SPEC.skip + 1)
        e = (p.ret[a].iloc[form] - alpha - beta * p.mkt_ret.iloc[form]).dropna()
        assert got[a] == pytest.approx(e.sum() / e.std(ddof=1), rel=1e-9)


def test_planted_residual_drift_ranks_first():
    p = make_panel()
    i = 800
    p.ret.iloc[i - 230:i - 21, 7] += 0.004  # idiosyncratic drift inside the formation window
    scores = residual_momentum(p.ret, p.mkt_ret, i, SPEC)
    assert scores.idxmax() == "A07"


def test_high_52w_is_one_at_peak_and_ratio_after_drawdown():
    p = make_panel(n_assets=2)
    i = 800
    p.ret.iloc[i - 251:i + 1, 0] = 0.001
    p.ret.iloc[i - 251:i + 1, 1] = 0.0
    p.ret.iloc[i, 1] = -0.2
    got = high_52w(p.ret, i, SPEC)
    assert got["A00"] == pytest.approx(1.0)
    assert got["A01"] == pytest.approx(0.8)


def test_low_vol_prefers_calm_assets():
    p = make_panel(n_assets=2)
    p.ret.iloc[:, 1] *= 3
    got = low_vol(p.ret, 800, SPEC)
    assert got["A00"] > got["A01"]


def test_composite_excludes_non_members_and_ranks_in_unit_interval():
    member = pd.DataFrame(True, index=pd.bdate_range("2010-01-01", periods=820),
                          columns=[f"A{j:02d}" for j in range(30)])
    member.iloc[:, 3] = False
    p = make_panel(member=member)
    t = p.ret.index[800]
    s = compute_scores(p, pd.DatetimeIndex([t]), SPEC).loc[t]
    assert np.isnan(s["A03"])
    valid = s.dropna()
    assert len(valid) == 29 and valid.between(0, 1).all()


def test_composite_requires_history():
    p = make_panel()
    t = p.ret.index[600]  # fewer than 777 sessions available
    assert compute_scores(p, pd.DatetimeIndex([t]), SPEC).loc[t].isna().all()


def test_universe_needs_min_history_sessions_of_returns():
    p = make_panel(n_rows=820, n_assets=6, seed=2)
    p.ret.iloc[:120, 0] = np.nan   # 700 sessions of history at row 819
    p.ret.iloc[:40, 1] = np.nan    # 780 sessions
    t = p.dates[819]
    s = compute_scores(p, pd.DatetimeIndex([t]), SPEC, min_history=777).loc[t]
    assert np.isnan(s.iloc[0]) and np.isfinite(s.iloc[1])
    assert np.isfinite(compute_scores(p, pd.DatetimeIndex([t]), SPEC).loc[t].iloc[0])
