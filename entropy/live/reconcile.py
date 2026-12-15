"""Intended orders vs executions: fill status, fill-vs-close slippage and commission vs model."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def _status(intended: int, filled: int) -> str:
    if intended == 0:
        return "unexpected"
    if filled == intended:
        return "filled"
    if filled == 0:
        return "missing"
    if np.sign(filled) == np.sign(intended) and abs(filled) < abs(intended):
        return "partial"
    return "mismatch"


def reconcile_orders(intended: Mapping[str, int], trades: pd.DataFrame, closes: Mapping[str, float],
                     model_commission: Mapping[str, float] | None = None) -> pd.DataFrame:
    """One row per symbol in ``intended`` or ``trades``. Slippage is signed so that positive means
    worse than the official close: side * (avg fill - close) / close in bps."""
    model = dict(model_commission or {})
    t = trades.assign(notional=trades["quantity"] * trades["price"])
    agg = t.groupby("symbol").agg(filled=("quantity", "sum"), notional=("notional", "sum"),
                                  commission=("commission", "sum"))
    rows = []
    for sym in sorted(set(intended) | set(agg.index)):
        want = int(intended.get(sym, 0))
        got = int(agg.loc[sym, "filled"]) if sym in agg.index else 0
        avg = float(agg.loc[sym, "notional"]) / got if got else np.nan
        close = float(closes.get(sym, np.nan))
        side = np.sign(want or got)
        commission = float(agg.loc[sym, "commission"]) if sym in agg.index else 0.0
        rows.append({"symbol": sym, "intended": want, "filled": got, "avg_price": avg, "close": close,
                     "fill_vs_close_bps": side * (avg - close) / close * 1e4,
                     "commission": commission, "model_commission": model.get(sym, np.nan),
                     "commission_vs_model": commission - model.get(sym, np.nan),
                     "status": _status(want, got)})
    return pd.DataFrame(rows).set_index("symbol")
