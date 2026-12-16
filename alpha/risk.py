"""Causal cross-sectional factor risk model: Sigma = B F B' + diag(D).

Factors are the 11 GICS sectors plus 10 styles built from JKP characteristics at the prior month-end.
Daily factor returns come from WLS cross-sectional regressions (weights sqrt(me)); F is an EWMA of
factor returns (half-life 126 days, at most 504 days), D an EWMA of squared residuals (half-life 63)
shrunk 30% toward the size-decile mean and clipped to [(0.5%)^2, (8%)^2] per day. Names with an
unknown sector carry no sector dummy, so their residual absorbs the market (they look riskier).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha.market import Market
from alpha.panel import STYLE_RAW

SECTORS = (10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60)
STYLE_FACTORS = ("beta", "size", "value", "momentum", "reversal", "volatility", "liquidity", "profitability",
                 "investment", "leverage")
FACTOR_NAMES = (*[f"sec_{s}" for s in SECTORS], *STYLE_FACTORS)
F_HALFLIFE, F_WINDOW, D_HALFLIFE, D_SHRINK = 126.0, 504, 63.0, 0.30
D_MIN, D_MAX = 0.005 ** 2, 0.08 ** 2


@dataclass(frozen=True, eq=False)
class RiskModel:
    """Daily covariance in factor form for ``permnos`` (B: N x K, F: K x K, D: N)."""

    permnos: np.ndarray
    B: np.ndarray
    F: np.ndarray
    D: np.ndarray
    factor_names: tuple[str, ...]

    def variance(self, w: np.ndarray) -> float:
        """Daily variance of weights ``w``."""
        y = self.B.T @ w
        return float(y @ self.F @ y + np.sum(self.D * w * w))

    def beta(self, h: np.ndarray) -> np.ndarray:
        """Predicted beta of every name against the portfolio ``h`` (e.g. cap weights)."""
        cov = self.B @ (self.F @ (self.B.T @ h)) + self.D * h
        return cov / self.variance(h)


def exposures(month_rows: pd.DataFrame) -> pd.DataFrame:
    """Sector dummies and z-scored styles (winsorized at 3 sd, NaN -> 0), indexed by permno."""
    sec = month_rows["sector"].to_numpy()
    out = {f"sec_{s}": (sec == s).astype("float64") for s in SECTORS}
    for name, raw in zip(STYLE_FACTORS, STYLE_RAW, strict=True):
        x = pd.to_numeric(month_rows[f"raw_{raw}"], errors="coerce").astype("float64")
        if name == "size":
            x = np.log(x.where(x > 0))
        mu, sd = x.mean(), x.std()
        if not np.isfinite(sd) or sd <= 0:
            out[name] = np.zeros(len(x))
            continue
        z = ((x - mu) / sd).clip(-3, 3)
        out[name] = ((z - z.mean()) / (z.std() or 1.0)).clip(-3, 3).fillna(0.0).to_numpy()
    return pd.DataFrame(out, index=month_rows.index)


def factor_returns(market: Market, panel: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Daily factor returns (dates x 21) and residuals (T x N, NaN where not regressed)."""
    col = {p: j for j, p in enumerate(market.permnos)}
    fret = np.full((len(market.dates), len(FACTOR_NAMES)), np.nan)
    resid = np.full(market.ret.shape, np.nan, dtype="float32")
    eoms = np.array(sorted(pd.to_datetime(panel["eom"].unique())), dtype="datetime64[ns]")
    groups = {pd.Timestamp(e): g.set_index("permno") for e, g in panel.groupby("eom")}
    prior = np.searchsorted(eoms, market.dates.to_numpy().astype("datetime64[ns]"), side="left") - 1
    cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for t in range(len(market.dates)):
        if prior[t] < 0:
            continue
        if prior[t] not in cache:
            rows = groups[pd.Timestamp(eoms[prior[t]])]
            rows = rows[rows.index.isin(col)]
            idx = np.array([col[p] for p in rows.index])
            cache[int(prior[t])] = (idx, exposures(rows)[list(FACTOR_NAMES)].to_numpy(),
                                    np.sqrt(pd.to_numeric(rows["me"], errors="coerce").clip(lower=0).fillna(0)).to_numpy())
        idx, x, w = cache[int(prior[t])]
        r = market.ret[t, idx]
        ok = np.isfinite(r) & (w > 0)
        if ok.sum() <= x.shape[1]:
            continue
        sw = np.sqrt(w[ok])[:, None]
        coef, *_ = np.linalg.lstsq(x[ok] * sw, r[ok] * sw[:, 0], rcond=None)
        fret[t] = coef
        resid[t, idx[ok]] = (r[ok] - x[ok] @ coef).astype("float32")
    return pd.DataFrame(fret, index=market.dates, columns=list(FACTOR_NAMES)), resid


def _ewma_weights(n: int, halflife: float) -> np.ndarray:
    w = 0.5 ** (np.arange(n - 1, -1, -1, dtype="float64") / halflife)
    return w / w.sum()


def estimate(date: pd.Timestamp, permnos: np.ndarray, exposures_: pd.DataFrame, fret: pd.DataFrame,
             resid: np.ndarray, me: pd.Series, resid_permnos: np.ndarray) -> RiskModel:
    """Risk model for ``permnos`` using only factor returns and residuals dated on or before ``date``."""
    upto = int(fret.index.searchsorted(pd.Timestamp(date), side="right"))
    hist = fret.iloc[:upto].dropna().tail(F_WINDOW)
    x = hist.to_numpy()
    wt = _ewma_weights(len(x), F_HALFLIFE)
    xc = x - wt @ x
    F = (xc.T * wt) @ xc
    eig = float(np.linalg.eigvalsh(F).min())
    if eig < 1e-10:
        F = F + (1e-10 - min(eig, 0.0)) * np.eye(F.shape[0])

    col = {p: j for j, p in enumerate(resid_permnos)}
    cols = np.array([col.get(int(p), -1) for p in permnos])
    e = resid[max(upto - F_WINDOW, 0):upto][:, np.maximum(cols, 0)].astype("float64")
    e[:, cols < 0] = np.nan
    rw = 0.5 ** (np.arange(len(e) - 1, -1, -1, dtype="float64") / D_HALFLIFE)[:, None]
    valid = np.isfinite(e)
    den = (rw * valid).sum(axis=0)
    spec = np.where(valid.sum(axis=0) >= 20, (rw * np.where(valid, e * e, 0.0)).sum(axis=0) / np.maximum(den, 1e-12),
                    np.nan)
    size = pd.to_numeric(me.reindex(permnos), errors="coerce")
    decile = pd.qcut(size.rank(method="first"), 10, labels=False) if size.notna().sum() >= 10 else size * 0
    dec_mean = pd.Series(spec).groupby(np.asarray(decile)).transform("mean").to_numpy()
    fallback = np.nanmedian(spec) if np.isfinite(spec).any() else 0.015 ** 2
    dec_mean = np.where(np.isfinite(dec_mean), dec_mean, fallback)
    D = np.where(np.isfinite(spec), (1 - D_SHRINK) * spec + D_SHRINK * dec_mean, dec_mean)
    B = exposures_.reindex(permnos)[list(FACTOR_NAMES)].fillna(0.0).to_numpy()
    return RiskModel(permnos=np.asarray(permnos), B=B, F=F, D=np.clip(D, D_MIN, D_MAX),
                     factor_names=FACTOR_NAMES)
