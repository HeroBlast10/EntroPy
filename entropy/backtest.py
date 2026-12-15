"""Daily close-to-close ledger: whole shares, cash, dividends, borrow and costs.

Convention (identical to live): the decision for signal date s uses closes up to s and is
executed at the close of the next session e, so it earns nothing on s or e. Positions are
marked with price returns (retx); dividends arrive as cash (long: net of withholding,
short hedge: paid in full). NAV = cash + long market value + hedge market value.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from entropy.config import Config
from entropy.costs import trade_cost
from entropy.data.panel import Panel, last_valid_positions
from entropy.portfolio import Targets, build_targets, shrunk_betas

COST_COLUMNS = ("commission", "fees", "impact", "slippage", "borrow")


@dataclass(frozen=True)
class BacktestResult:
    daily: pd.DataFrame
    trades: pd.DataFrame


def _clean_shares(x: float) -> float:
    r = round(x)
    return float(r) if abs(x - r) < 1e-6 * max(1.0, abs(x)) else x


def run_backtest(panel: Panel, scores: pd.DataFrame, cfg: Config, nav0: float,
                 start: str | None = None, end: str | None = None) -> BacktestResult:
    spec, cm = cfg.strategy, cfg.costs
    dates = panel.dates
    assets = list(panel.ret.columns)
    ret, retx = panel.ret.to_numpy(float), panel.retx.to_numpy(float)
    close, vol = panel.close.to_numpy(float), panel.volume.to_numpy(float)
    m_ret, m_retx = panel.mkt_ret.to_numpy(float), panel.mkt_retx.to_numpy(float)
    m_close = panel.mkt_close.to_numpy(float)
    last_valid = last_valid_positions(panel.ret)
    col = {a: j for j, a in enumerate(assets)}
    k0 = int(dates.searchsorted(pd.Timestamp(start))) if start else 0
    k1 = int(dates.searchsorted(pd.Timestamp(end), side="right")) - 1 if end else len(dates) - 1
    signal_rows = {int(r): d for r, d in zip(dates.get_indexer(scores.index), scores.index) if r >= 0}

    cash, hedge = float(nav0), 0
    mv: dict[int, float] = {}
    shares: dict[int, float] = {}
    pending: tuple[int, Targets, dict[int, tuple[float, float, float]]] | None = None
    nav_prev = float(nav0)
    rows, trades = [], []

    for k in range(k0, k1 + 1):
        day = dict.fromkeys(COST_COLUMNS, 0.0) | {"withholding": 0.0, "turnover": 0.0}
        if k > k0:
            for j in list(mv):
                r, rx = ret[k, j], retx[k, j]
                if not math.isfinite(r):
                    if k > last_valid[assets[j]]:  # delisted: liquidate at last marked value
                        cash += mv.pop(j)
                        shares.pop(j)
                    continue
                rx = rx if math.isfinite(rx) else r
                div = mv[j] * (r - rx)
                withheld = cm.withholding_rate * div if div > 0 else 0.0
                cash += div - withheld
                day["withholding"] += withheld
                mv[j] *= 1.0 + rx
            if hedge:
                hv = hedge * m_close[k - 1]
                cash += hv * (m_ret[k] - m_retx[k])
                borrow = abs(hv) * cm.borrow_rate_annual / 252 * cm.cost_multiplier
                cash -= borrow
                day["borrow"] += borrow
        for j in mv:
            if math.isfinite(close[k, j]) and close[k, j] > 0:
                shares[j] = _clean_shares(mv[j] / close[k, j])

        if pending is not None and pending[0] == k:
            _, targets, ctx = pending
            traded = 0.0
            for asset, tgt in targets.long_shares.items():
                j = col[asset]
                price = close[k, j]
                if not math.isfinite(price) or price <= 0:
                    continue  # halted at execution: keep the position
                price_s, adv, sigma = ctx.get(j, (price, np.nan, np.nan))
                factor = price_s * (1 + (retx[k, j] if math.isfinite(retx[k, j]) else 0.0)) / price
                tgt = round(tgt * factor) if tgt and abs(factor - 1) > 0.02 else tgt  # split between s and e
                delta = tgt - shares.get(j, 0.0)
                if abs(delta) < 1e-9:
                    continue
                c = trade_cost(delta, price, adv, sigma, cm)
                cash -= delta * price + c["total"]
                for key in ("commission", "fees", "impact", "slippage"):
                    day[key] += c[key]
                traded += abs(delta) * price
                trades.append({"date": dates[k], "asset": asset, "shares": delta, "price": price,
                               "notional": delta * price, "cost": c["total"]})
                if tgt == 0:
                    mv.pop(j, None)
                    shares.pop(j, None)
                else:
                    mv[j], shares[j] = tgt * price, float(tgt)
            dh = targets.hedge_shares - hedge
            if dh:
                c = trade_cost(dh, m_close[k], np.nan, np.nan, cm)
                cash -= dh * m_close[k] + c["total"]
                for key in ("commission", "fees", "impact", "slippage"):
                    day[key] += c[key]
                traded += abs(dh) * m_close[k]
                trades.append({"date": dates[k], "asset": "SPY", "shares": dh, "price": m_close[k],
                               "notional": dh * m_close[k], "cost": c["total"]})
                hedge = targets.hedge_shares
            day["turnover"] = traded / nav_prev
            pending = None

        long_mv = float(sum(mv.values()))
        short_mv = hedge * m_close[k]
        nav = cash + long_mv + short_mv
        if k in signal_rows and k < len(dates) - 1:
            held = pd.Series({assets[j]: int(round(q)) for j, q in shares.items()}, dtype="int64")
            prices = pd.Series(close[k], index=assets)
            targets = build_targets(scores.loc[signal_rows[k]], prices, held,
                                    shrunk_betas(panel.ret, panel.mkt_ret, k, spec),
                                    float(m_close[k]), hedge, nav, spec)
            lo_a, lo_s = max(0, k - cm.adv_window + 1), max(0, k - cm.sigma_window + 1)
            ctx = {}
            for asset in targets.long_shares.index:
                j = col[asset]
                with np.errstate(all="ignore"):
                    ctx[j] = (close[k, j], float(np.nanmean(vol[lo_a:k + 1, j])),
                              float(np.nanstd(ret[lo_s:k + 1, j])))
            pending = (k + 1, targets, ctx)
        costs_today = sum(day[c] for c in COST_COLUMNS)
        rows.append({"date": dates[k], "nav": nav, "cash": cash, "long_mv": long_mv, "short_mv": short_mv,
                     "ret": nav / nav_prev - 1.0, "gross_ret": (nav + costs_today) / nav_prev - 1.0,
                     "n_names": len(mv), **day})
        nav_prev = nav

    daily = pd.DataFrame(rows).set_index("date")
    trade_frame = pd.DataFrame(trades, columns=["date", "asset", "shares", "price", "notional", "cost"])
    return BacktestResult(daily=daily, trades=trade_frame)
