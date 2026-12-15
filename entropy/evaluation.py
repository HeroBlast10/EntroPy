"""Performance statistics with their uncertainty.

Sharpe ratio with the Lo (2002) iid standard error, Newey-West t-statistics on weekly
returns, the deflated Sharpe ratio of Bailey & Lopez de Prado (2014) and HAC factor
attribution. Returns are not reduced by a risk-free rate: the book earns no interest.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def sharpe(r: pd.Series, periods: int = 252) -> float:
    return float(r.mean() / r.std(ddof=1) * math.sqrt(periods))


def sharpe_se(r: pd.Series, periods: int = 252) -> float:
    sr = r.mean() / r.std(ddof=1)
    return float(math.sqrt((1 + 0.5 * sr ** 2) / len(r)) * math.sqrt(periods))


def nw_lags(n: int) -> int:
    return int(math.floor(4 * (n / 100.0) ** (2.0 / 9.0)))


def newey_west_t(x: np.ndarray, lags: int) -> float:
    x = np.asarray(x, dtype=float)
    n = len(x)
    d = x - x.mean()
    var = d @ d / n
    for lag in range(1, lags + 1):
        var += 2 * (1 - lag / (lags + 1)) * (d[lag:] @ d[:-lag]) / n
    return float(x.mean() / math.sqrt(var / n))


def weekly_returns(daily: pd.Series) -> pd.Series:
    return (1 + daily).resample("W-FRI").prod().sub(1).loc[lambda s: s != 0]


def max_drawdown(nav: pd.Series) -> float:
    nav = pd.Series(nav, dtype=float)
    return float((nav / nav.cummax() - 1).min())


def deflated_sharpe(sr: float, n_trials: int, sr_std: float, n_days: int, skew: float, kurt: float,
                    periods: int = 252) -> float:
    """Probability that the true Sharpe exceeds the expected maximum of ``n_trials``
    unskilled trials whose annualized Sharpe ratios have dispersion ``sr_std``."""
    srp, sdp = sr / math.sqrt(periods), sr_std / math.sqrt(periods)
    sr0 = 0.0
    if n_trials > 1:
        sr0 = sdp * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n_trials)
                     + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n_trials * math.e)))
    z = (srp - sr0) * math.sqrt(n_days - 1) / math.sqrt(1 - skew * srp + (kurt - 1) / 4 * srp ** 2)
    return float(stats.norm.cdf(z))


def attribution(r: pd.Series, factors: pd.DataFrame, periods: int = 252) -> dict[str, float]:
    """OLS of returns on factors with Newey-West (HAC) standard errors."""
    df = pd.concat([r.rename("y"), factors], axis=1, join="inner").dropna()
    y = df["y"].to_numpy()
    x = np.column_stack([np.ones(len(df)), df[factors.columns].to_numpy()])
    xtx_inv = np.linalg.inv(x.T @ x)
    b = xtx_inv @ x.T @ y
    e = y - x @ b
    u = x * e[:, None]
    lags = nw_lags(len(y))
    s = u.T @ u
    for lag in range(1, lags + 1):
        g = u[lag:].T @ u[:-lag]
        s += (1 - lag / (lags + 1)) * (g + g.T)
    se = np.sqrt(np.diag(xtx_inv @ s @ xtx_inv))
    out = {"alpha_ann": float(b[0] * periods), "alpha_t": float(b[0] / se[0]),
           "r2": float(1 - e.var() / y.var()), "n_obs": float(len(y))}
    for name, coef, err in zip(factors.columns, b[1:], se[1:]):
        out[f"beta_{name}"] = float(coef)
        out[f"t_{name}"] = float(coef / err)
    return out


def summarize(daily: pd.Series, periods: int = 252) -> dict[str, float]:
    daily = daily.dropna()
    weekly = weekly_returns(daily)
    nav = (1 + daily).cumprod()
    return {
        "sharpe": sharpe(daily, periods),
        "sharpe_se": sharpe_se(daily, periods),
        "nw_t_weekly": newey_west_t(weekly.to_numpy(), nw_lags(len(weekly))),
        "ann_return": float(nav.iloc[-1] ** (periods / len(daily)) - 1),
        "ann_vol": float(daily.std(ddof=1) * math.sqrt(periods)),
        "max_drawdown": max_drawdown(nav),
        "skew": float(stats.skew(daily)),
        "kurt": float(stats.kurtosis(daily, fisher=False)),
        "n_days": float(len(daily)),
    }
