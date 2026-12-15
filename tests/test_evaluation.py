import numpy as np
import pandas as pd
import pytest

from entropy.evaluation import (
    attribution,
    deflated_sharpe,
    max_drawdown,
    newey_west_t,
    sharpe,
    sharpe_se,
    summarize,
)


def daily(n=2520, mu=0.0004, sd=0.01, seed=3) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(mu, sd, n), index=pd.bdate_range("2000-01-03", periods=n))


def test_sharpe_and_lo_standard_error():
    r = daily()
    sr = sharpe(r)
    assert sr == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    sr_d = sr / np.sqrt(252)
    assert sharpe_se(r) == pytest.approx(np.sqrt((1 + 0.5 * sr_d ** 2) / len(r)) * np.sqrt(252))


def test_newey_west_with_zero_lags_is_the_plain_t():
    r = daily().values
    expected = r.mean() / np.sqrt(((r - r.mean()) ** 2).mean() / len(r))
    assert newey_west_t(r, lags=0) == pytest.approx(expected)


def test_newey_west_shrinks_t_under_positive_autocorrelation():
    rng = np.random.default_rng(0)
    e = rng.normal(0, 1, 3000)
    x = np.convolve(e, np.ones(5), mode="valid") + 0.2
    assert newey_west_t(x, lags=10) < newey_west_t(x, lags=0)


def test_max_drawdown():
    nav = pd.Series([100, 120, 90, 130, 104])
    assert max_drawdown(nav) == pytest.approx(-0.25)


def test_deflated_sharpe_falls_with_more_trials():
    one = deflated_sharpe(0.6, n_trials=1, sr_std=0.2, n_days=5000, skew=0.0, kurt=3.0)
    many = deflated_sharpe(0.6, n_trials=13, sr_std=0.2, n_days=5000, skew=0.0, kurt=3.0)
    assert 0.99 < one <= 1.0
    assert many < one


def test_attribution_recovers_planted_loadings_and_alpha():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2005-01-03", periods=4000)
    f = pd.DataFrame(rng.normal(0, 0.01, (4000, 2)), index=idx, columns=["mktrf", "umd"])
    r = 0.0002 + 0.3 * f["mktrf"] - 0.5 * f["umd"] + rng.normal(0, 0.002, 4000)
    out = attribution(r, f)
    assert out["beta_mktrf"] == pytest.approx(0.3, abs=0.02)
    assert out["beta_umd"] == pytest.approx(-0.5, abs=0.02)
    assert out["alpha_ann"] == pytest.approx(0.0002 * 252, abs=0.01)
    assert out["alpha_t"] > 3


def test_summarize_reports_core_fields():
    out = summarize(daily())
    for key in ("sharpe", "sharpe_se", "nw_t_weekly", "ann_return", "ann_vol", "max_drawdown", "n_days"):
        assert key in out
