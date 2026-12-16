"""The one daily mark-to-market engine (ported from the owner's BD take-home ``run_backtest``).

Conventions: a target formed at the close of signal day t trades at the close of t + lag and earns
returns from the next day; weights drift between trades; a CRSP delisting row books that day's
return (CIZ embeds the delisting return) and then liquidates at the half-spread; a name that cannot
trade on its execution day keeps its drifted weight and trades to its target on the first tradable
day, unless a newer target arrives first. Cost dollars use the constant ``nav_usd`` (constant-AUM accounting).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alpha.costs import trade_costs
from alpha.market import Market
from alpha.settings import CostCfg

Rebalancer = Callable[[pd.Timestamp, pd.Series], pd.Series]
COST_COLS = ("comm", "sec_fee", "spread", "impact", "borrow", "financing")


@dataclass(frozen=True)
class EngineCfg:
    execution_lag: int = 1
    nav_usd: float = 1e8
    cost: CostCfg = field(default_factory=CostCfg)


def signal_map(dates: pd.DatetimeIndex, eoms: Iterable[pd.Timestamp]) -> dict[pd.Timestamp, pd.Timestamp]:
    """Each formation month-end mapped to its signal day: the last trading day on or before it."""
    out = {}
    for eom in sorted({pd.Timestamp(e) for e in eoms}):
        pos = int(dates.searchsorted(eom, side="right")) - 1
        if pos >= 0 and (eom - dates[pos]).days < 10:
            out[eom] = dates[pos]
    return out


def signal_dates(market: Market, eoms: Iterable[pd.Timestamp]) -> list[pd.Timestamp]:
    """Signal days (last trading day on or before each formation month-end)."""
    return sorted(signal_map(market.dates, eoms).values())


def _carry(w: np.ndarray, short: np.ndarray, borrow_row: np.ndarray, long_exp: float,
           cfg: EngineCfg) -> tuple[float, float]:
    """Daily borrow on shorts (cost-stressed) and financing on long notional above NAV."""
    borrow = cfg.cost.multiplier * float(-w[short] @ borrow_row[short].astype("float64")) / 252.0
    financing = cfg.cost.financing_bps / 1e4 / 252.0 * max(long_exp - 1.0, 0.0)
    return borrow, financing


def run(market: Market, rebalance: Rebalancer, signal_dates: Sequence[pd.Timestamp], cfg: EngineCfg,
        start: pd.Timestamp | str | None = None, end: pd.Timestamp | str | None = None) -> pd.DataFrame:
    """Simulate the book day by day; returns one row per day in [start, end]."""
    start = None if start is None else pd.Timestamp(start)
    end = None if end is None else pd.Timestamp(end)
    dates, permnos = market.dates, market.permnos
    index = {d: i for i, d in enumerate(dates)}
    signal_idx = {index[pd.Timestamp(d)] for d in signal_dates if pd.Timestamp(d) in index}
    lag, mult = int(cfg.execution_lag), cfg.cost.multiplier
    w = np.zeros(len(permnos))
    pending: dict[int, np.ndarray] = {}
    deferred = np.full(len(permnos), np.nan)  # targets of names untradable on their execution day
    rows = []
    for i, day in enumerate(dates):
        r = np.nan_to_num(market.ret[i])
        long, short = w > 1e-12, w < -1e-12
        long_ret, short_ret = float(w[long] @ r[long]), float(w[short] @ r[short])
        gross_ret = long_ret + short_ret
        long_exp, short_exp = float(w[long].sum()), float(-w[short].sum())
        borrow, financing = _carry(w, short, market.borrow[max(i - 1, 0)], long_exp, cfg)
        held = long | short
        w = np.where(held, w * (1.0 + r) / max(1.0 + gross_ret - borrow - financing, 1e-6), 0.0)

        costs = dict.fromkeys(("comm", "sec_fee", "spread", "impact"), 0.0)
        gone = market.terminal[i] & (np.abs(w) > 1e-12)
        if gone.any():
            costs["spread"] += mult * float(np.abs(w[gone]) @ market.half_spread[i, gone].astype("float64"))
            w[gone] = 0.0

        if i in signal_idx and i + lag < len(dates):  # before execution, so lag 0 trades today
            current = pd.Series(w.copy(), index=permnos)
            pending[i + lag] = rebalance(day, current).reindex(permnos).fillna(0.0).to_numpy(dtype="float64")

        turnover = 0.0
        if i in pending:  # a newer signal replaces any target still waiting on a halted name
            want: np.ndarray | None = pending.pop(i)
        elif np.isfinite(deferred).any():
            want = np.where(np.isfinite(deferred), deferred, w)
        else:
            want = None
        if want is not None:
            ok = market.tradable[i]
            new = np.where(ok, want, w)
            deferred = np.where(~ok & (np.abs(want - w) > 1e-10), want, np.nan)
            dw = new - w
            traded = np.abs(dw) > 1e-10
            if traded.any():
                tc = trade_costs(dw[traded], market.half_spread[i, traded], market.adv_usd[i, traded],
                                 market.sigma[i, traded], cfg.nav_usd, cfg.cost)
                costs = {k: costs[k] + tc[k] for k in costs}
                turnover = 0.5 * float(np.abs(dw).sum())
            w = new

        total = sum(costs.values()) + borrow + financing
        if (start is None or day >= start) and (end is None or day <= end):
            rows.append({"date": day, "gross_ret": gross_ret, "net_ret": gross_ret - total,
                         "long_ret": long_ret, "short_ret": short_ret, **costs, "borrow": borrow,
                         "financing": financing, "total_cost": total, "turnover": turnover,
                         "gross_exposure": long_exp + short_exp, "net_exposure": long_exp - short_exp,
                         "long_exposure": long_exp, "n_long": int(long.sum()), "n_short": int(short.sum())})
    return pd.DataFrame(rows)
