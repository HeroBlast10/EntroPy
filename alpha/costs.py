"""Trading-cost model: half-spread hierarchy, borrow rates, square-root impact, per-trade components.

All rates are decimals. Missing ADV and volatility are filled conservatively (BD take-home rules):
ADV defaults to $5M with a $1M floor; daily volatility defaults to 1.5%, clipped to [0.5%, 8%].
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.settings import CostCfg

BORROW_FLOOR = 0.0025


def clean_adv(adv: np.ndarray) -> np.ndarray:
    """ADV in dollars with missing values at $5M and a $1M floor."""
    return np.maximum(np.nan_to_num(np.asarray(adv, dtype="float64"), nan=5e6), 1e6)


def clean_sigma(sigma: np.ndarray) -> np.ndarray:
    """Daily volatility with missing values at 1.5%, clipped to [0.5%, 8%]."""
    return np.clip(np.nan_to_num(np.asarray(sigma, dtype="float64"), nan=0.015), 0.005, 0.08)


def abdi_ranaldo(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """Daily two-day Abdi-Ranaldo (2017) squared-spread estimates on log prices.

    ``s2_t = 4 (c_t - eta_t)(c_t - eta_{t+1})`` with ``eta = (log h + log l) / 2``. Callers average
    within a month, clip at zero, and take the square root (a full spread; halve for a half-spread).
    """
    c = np.log(close.where(close > 0))
    eta = (np.log(high.where(high > 0)) + np.log(low.where(low > 0))) / 2.0
    return 4.0 * (c - eta) * (c - eta.shift(-1))


def half_spread(taq_eff: pd.Series, quoted: pd.Series, ar: pd.Series, size_grp: pd.Series,
                cfg: CostCfg) -> pd.Series:
    """First available of TAQ effective, CRSP quoted, Abdi-Ranaldo; else the size default; clipped."""
    defaults = {k: v / 1e4 for k, v in cfg.default_half_spread_bps.items()}
    fallback = size_grp.map(defaults).fillna(defaults["small"])
    chosen = taq_eff.combine_first(quoted).combine_first(ar).combine_first(fallback)
    return chosen.clip(lower=cfg.spread_floor_bps / 1e4, upper=cfg.spread_cap_bps / 1e4)


def borrow_rate(fee: pd.Series, size_grp: pd.Series, cfg: CostCfg) -> pd.Series:
    """Annual borrow rate: the Markit fee, else the size default; floored at 25 bp."""
    fallback = size_grp.map(dict(cfg.default_borrow)).fillna(cfg.default_borrow["small"])
    return fee.combine_first(fallback).clip(lower=BORROW_FLOOR)


def impact(abs_dw: np.ndarray, nav: float, adv: np.ndarray, sigma: np.ndarray, eta: float) -> np.ndarray:
    """Square-root impact in NAV units: ``eta * sigma * sqrt(|dw| * nav / adv) * |dw|``."""
    abs_dw = np.abs(np.asarray(abs_dw, dtype="float64"))
    return eta * clean_sigma(sigma) * np.sqrt(abs_dw * nav / clean_adv(adv)) * abs_dw


def trade_costs(dw: np.ndarray, half_spreads: np.ndarray, adv: np.ndarray, sigma: np.ndarray, nav: float,
                cfg: CostCfg) -> dict[str, float]:
    """Commission, SEC fee (sells only), half-spread and impact of a weight change, in NAV units."""
    dw = np.asarray(dw, dtype="float64")
    abs_dw = np.abs(dw)
    mult = cfg.multiplier
    return {
        "comm": mult * cfg.comm_bps / 1e4 * float(abs_dw.sum()),
        "sec_fee": mult * cfg.sec_fee_bps / 1e4 * float(abs_dw[dw < 0].sum()),
        "spread": mult * float(np.dot(np.asarray(half_spreads, dtype="float64"), abs_dw)),
        "impact": mult * float(impact(abs_dw, nav, adv, sigma, cfg.impact_eta).sum()),
    }


def nasdaq_volume_divisor(dates: pd.DatetimeIndex) -> np.ndarray:
    """Gao and Ritter (2010) divisors for CRSP NASDAQ share volume, which double counts dealer trades.

    2.0 before February 2001, 1.8 for the rest of 2001, 1.6 for 2002-2003, 1.0 from 2004.
    """
    d = pd.DatetimeIndex(dates)
    return np.select([d < pd.Timestamp("2001-02-01"), d < pd.Timestamp("2002-01-01"), d < pd.Timestamp("2004-01-01")],
                     [2.0, 1.8, 1.6], default=1.0)

