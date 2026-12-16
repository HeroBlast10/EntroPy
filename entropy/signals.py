"""Preregistered signals, evaluated at a signal date t (row position i) from rows <= i only.

S1 residual momentum (Blitz, Huij & Martens 2011), CAPM on daily data:
   alpha, beta from rows [i - est_window + 1, i - skip]; score = sum of residuals over
   rows [i - form_window + 1, i - skip] divided by their standard deviation.
S2 52-week high (George & Hwang 2004) on a total-return index: TRI_i / max TRI over the
   last high_window rows.
S3 low volatility: minus the standard deviation of daily returns over the last vol_window rows.
Each window needs at least ``min_obs_frac`` valid returns, which also enforces history.
The composite is the mean cross-sectional percentile rank among eligible index members.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from entropy.config import SignalSpec
from entropy.data.panel import Panel

SignalFn = Callable[..., pd.Series]
SIGNALS: dict[str, SignalFn] = {}


def register(name: str) -> Callable[[SignalFn], SignalFn]:
    def decorator(fn: SignalFn) -> SignalFn:
        SIGNALS[name] = fn
        return fn
    return decorator


def _rows(frame: pd.DataFrame, lo: int, hi: int) -> np.ndarray:
    return frame.to_numpy(dtype=float)[lo:hi + 1]


@register("residual_momentum")
def residual_momentum(ret: pd.DataFrame, mkt: pd.Series, i: int, spec: SignalSpec) -> pd.Series:
    out = pd.Series(np.nan, index=ret.columns)
    lo_e, hi = i - spec.est_window + 1, i - spec.skip
    lo_f = i - spec.form_window + 1
    if lo_e < 0:
        return out
    y = _rows(ret, lo_e, hi)
    x = mkt.to_numpy(dtype=float)[lo_e:hi + 1][:, None]
    m = np.isfinite(y) & np.isfinite(x)
    n = m.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = np.where(m, x, 0.0).sum(axis=0) / n
        my = np.where(m, y, 0.0).sum(axis=0) / n
        dx, dy = np.where(m, x - mx, 0.0), np.where(m, y - my, 0.0)
        beta = (dx * dy).sum(axis=0) / (dx * dx).sum(axis=0)
        alpha = my - beta * mx
        k = lo_f - lo_e  # formation rows are the tail of the estimation rows
        e = np.where(m[k:], y[k:] - alpha - beta * x[k:], np.nan)
        nf = np.isfinite(e).sum(axis=0)
        sd = np.nanstd(e, axis=0, ddof=1)
        score = np.nansum(e, axis=0) / sd
    ok = (n >= spec.min_obs_frac * len(y)) & (nf >= spec.min_obs_frac * (hi - lo_f + 1)) & (sd > 0)
    out[:] = np.where(ok, score, np.nan)
    return out


@register("high_52w")
def high_52w(ret: pd.DataFrame, i: int, spec: SignalSpec) -> pd.Series:
    lo = i - spec.high_window + 1
    out = pd.Series(np.nan, index=ret.columns)
    if lo < 0:
        return out
    r = _rows(ret, lo, i)
    valid = np.isfinite(r).sum(axis=0)
    tri = np.cumprod(1.0 + np.nan_to_num(r, nan=0.0), axis=0)
    ok = (valid >= spec.min_obs_frac * len(r)) & np.isfinite(r[-1])
    out[:] = np.where(ok, tri[-1] / tri.max(axis=0), np.nan)
    return out


@register("low_vol")
def low_vol(ret: pd.DataFrame, i: int, spec: SignalSpec) -> pd.Series:
    lo = i - spec.vol_window + 1
    out = pd.Series(np.nan, index=ret.columns)
    if lo < 0:
        return out
    r = _rows(ret, lo, i)
    valid = np.isfinite(r).sum(axis=0)
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(r, axis=0, ddof=1)
    out[:] = np.where(valid >= spec.min_obs_frac * len(r), -sd, np.nan)
    return out


def _positions(panel: Panel, dates: pd.DatetimeIndex) -> np.ndarray:
    pos = panel.dates.get_indexer(pd.DatetimeIndex(dates))
    if (pos < 0).any():
        raise KeyError(f"Signal dates not in panel: {list(pd.DatetimeIndex(dates)[pos < 0])[:3]}")
    return pos


def compute_scores(panel: Panel, dates: pd.DatetimeIndex, spec: SignalSpec,
                   min_history: int = 0) -> pd.DataFrame:
    """Composite score (mean percentile rank of S1-S3) per date; NaN when ineligible.
    Eligible: index member at t, a close at t, all three signals, and at least
    ``min_history`` sessions from the name's first return through t."""
    valid = panel.ret.notna().to_numpy()
    first = np.where(valid.any(axis=0), valid.argmax(axis=0), np.iinfo(np.int64).max)
    rows = []
    for i in _positions(panel, dates):
        raw = pd.DataFrame({
            "residual_momentum": residual_momentum(panel.ret, panel.mkt_ret, i, spec),
            "high_52w": high_52w(panel.ret, i, spec),
            "low_vol": low_vol(panel.ret, i, spec),
        })
        eligible = (panel.member.iloc[i].to_numpy(dtype=bool)
                    & np.isfinite(panel.close.iloc[i].to_numpy(dtype=float))
                    & raw.notna().all(axis=1).to_numpy()
                    & (i - first + 1 >= min_history))
        ranks = raw[eligible].rank(pct=True)
        rows.append(ranks.mean(axis=1).reindex(raw.index))
    return pd.DataFrame(rows, index=pd.DatetimeIndex(dates), columns=panel.ret.columns)
