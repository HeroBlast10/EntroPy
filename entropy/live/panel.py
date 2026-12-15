"""Live Panel from IBKR daily bars: dividend-adjusted closes give total returns, split-adjusted
TRADES closes give price returns and the share-sizing price."""
from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from entropy.data.panel import Panel


def _simple_returns(levels: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    return levels / levels.shift(1) - 1.0


def build_live_panel(adj: pd.DataFrame, raw: pd.DataFrame, volume: pd.DataFrame,
                     members: Sequence[str], market: str = "SPY") -> Panel:
    """Wide date x symbol levels -> Panel over current ``members`` (present in ``adj``),
    with ``market`` as the hedge series. Membership is today's list on every date: the live
    run only needs scores for the latest date."""
    adj, raw, volume = (f.sort_index() for f in (adj, raw, volume))
    names = [m for m in dict.fromkeys(members) if m in adj.columns and m != market]
    ret = _simple_returns(adj[names])
    return Panel(ret=ret, retx=_simple_returns(raw[names]), close=raw[names].astype(float),
                 volume=volume[names].astype(float),
                 member=pd.DataFrame(True, index=ret.index, columns=ret.columns),
                 mkt_ret=_simple_returns(adj[market]), mkt_retx=_simple_returns(raw[market]),
                 mkt_close=raw[market].astype(float))
