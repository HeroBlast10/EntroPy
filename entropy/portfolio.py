"""Name selection with hysteresis, whole-share sizing and the SPY beta hedge.

``build_targets`` is the single decision function used by both the backtest and the
live planner, so research and live make the same decision from the same inputs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from entropy.config import StrategySpec


@dataclass(frozen=True)
class Targets:
    long_shares: pd.Series   # int shares per asset, including names being sold to zero
    hedge_shares: int        # SPY shares (negative = short)
    names: list[str]         # selected long names


def select_names(scores: pd.Series, entry_ok: pd.Series, held: list[str], spec: StrategySpec) -> list[str]:
    """Keep held names ranked <= n_hold; add the best entry-eligible names until n_buy."""
    ranked = scores.dropna().sort_values(ascending=False, kind="mergesort")
    rank = pd.Series(np.arange(1, len(ranked) + 1), index=ranked.index)
    chosen = sorted((h for h in held if h in rank.index and rank[h] <= spec.n_hold), key=rank.get)
    for name in ranked.index:
        if len(chosen) >= spec.n_buy:
            break
        if name not in chosen and bool(entry_ok.get(name, False)):
            chosen.append(name)
    return chosen


def shrunk_betas(ret: pd.DataFrame, mkt: pd.Series, i: int, spec: StrategySpec) -> pd.Series:
    """beta_weight * OLS beta over the last beta_window rows + (1 - beta_weight) * 1.
    Assets with fewer than half the window valid get beta 1."""
    lo = max(0, i - spec.beta_window + 1)
    y = ret.to_numpy(dtype=float)[lo:i + 1]
    x = mkt.to_numpy(dtype=float)[lo:i + 1][:, None]
    m = np.isfinite(y) & np.isfinite(x)
    n = m.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = np.where(m, x, 0.0).sum(axis=0) / n
        my = np.where(m, y, 0.0).sum(axis=0) / n
        dx, dy = np.where(m, x - mx, 0.0), np.where(m, y - my, 0.0)
        beta = (dx * dy).sum(axis=0) / (dx * dx).sum(axis=0)
    beta = np.where((n >= spec.beta_window / 2) & np.isfinite(beta), beta, 1.0)
    return pd.Series(spec.beta_weight * beta + (1 - spec.beta_weight), index=ret.columns)


def hedge_target(long_shares: pd.Series, prices: pd.Series, betas: pd.Series, spy_price: float,
                 current_hedge: int, nav: float, spec: StrategySpec) -> int:
    """Short SPY to offset beta-weighted long exposure, only when outside the band."""
    mv = long_shares.astype(float) * prices.reindex(long_shares.index).fillna(0.0)
    exposure = float((betas.reindex(long_shares.index).fillna(1.0) * mv).sum())
    if abs(exposure + current_hedge * spy_price) <= spec.hedge_band * nav:
        return int(current_hedge)
    return -int(round(exposure / spy_price))


def build_targets(scores: pd.Series, prices: pd.Series, held: pd.Series, betas: pd.Series,
                  spy_price: float, hedge_shares: int, nav: float, spec: StrategySpec) -> Targets:
    """Whole-share targets from signal-date scores and closes.

    Halted held names (no price) keep their shares; dropped names go to zero; held names
    move only when the change is worth at least ``min_trade_usd``.
    """
    entry_ok = prices.between(spec.min_price, spec.max_entry_price).fillna(False)
    held_names = [a for a, q in held.items() if q != 0]
    chosen = select_names(scores, entry_ok, held_names, spec)
    slot = spec.long_gross * nav / spec.n_buy
    targets: dict[str, int] = {}
    for asset in sorted(set(held_names) | set(chosen)):
        price = float(prices.get(asset, np.nan))
        current = int(held.get(asset, 0))
        if not math.isfinite(price) or price <= 0:
            targets[asset] = current
            continue
        if asset not in chosen:
            targets[asset] = 0
            continue
        target = int(round(slot / price))
        if abs(target - current) * price < spec.min_trade_usd:
            target = current
        targets[asset] = target
    long = pd.Series(targets, dtype="int64")
    hedge = hedge_target(long, prices, betas, spy_price, hedge_shares, nav, spec)
    return Targets(long_shares=long, hedge_shares=hedge, names=chosen)
