"""Wide date x asset panels shared by research (CRSP) and live (IBKR) data sources."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Panel:
    ret: pd.DataFrame       # daily total return (decimal); NaN when not trading
    retx: pd.DataFrame      # daily price-only return; ret - retx is the dividend yield
    close: pd.DataFrame     # unadjusted close, USD
    volume: pd.DataFrame    # shares traded
    member: pd.DataFrame    # bool: index member on that date
    mkt_ret: pd.Series      # hedge instrument (SPY) total return
    mkt_retx: pd.Series
    mkt_close: pd.Series

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.ret.index)


def membership_mask(intervals: pd.DataFrame, dates: Sequence, assets: Sequence[str]) -> pd.DataFrame:
    """Boolean mask from [start, end] membership spells (both ends inclusive)."""
    idx = pd.DatetimeIndex(dates)
    mask = pd.DataFrame(False, index=idx, columns=pd.Index(list(assets)))
    for row in intervals.itertuples(index=False):
        if row.asset not in mask.columns:
            continue
        inside = (idx >= pd.Timestamp(row.start)) & (idx <= pd.Timestamp(row.end))
        mask[row.asset] = mask[row.asset].to_numpy() | inside
    return mask


def panel_from_long(long: pd.DataFrame, intervals: pd.DataFrame, market: pd.DataFrame) -> Panel:
    """Build a Panel from long rows (date, asset, ret, retx, close, volume), membership
    spells (asset, start, end) and market rows (date, ret, retx, close)."""
    long = long.assign(asset=long["asset"].astype(str), date=pd.to_datetime(long["date"]))
    dates = pd.DatetimeIndex(sorted(set(long["date"]) | set(pd.to_datetime(market["date"]))))
    wide = {c: long.pivot(index="date", columns="asset", values=c).reindex(dates).astype(float)
            for c in ("ret", "retx", "close", "volume")}
    assets = list(wide["ret"].columns)
    intervals = intervals.assign(asset=intervals["asset"].astype(str))
    mkt = market.assign(date=pd.to_datetime(market["date"])).set_index("date").reindex(dates)
    return Panel(ret=wide["ret"], retx=wide["retx"], close=wide["close"], volume=wide["volume"],
                 member=membership_mask(intervals, dates, assets),
                 mkt_ret=mkt["ret"].astype(float), mkt_retx=mkt["retx"].astype(float),
                 mkt_close=mkt["close"].astype(float))


def last_valid_positions(frame: pd.DataFrame) -> dict[str, int]:
    """Row position of each column's last non-NaN value (-1 when none)."""
    valid = frame.notna().to_numpy()
    n = len(frame)
    last = np.where(valid.any(axis=0), n - 1 - np.argmax(valid[::-1], axis=0), -1)
    return dict(zip(frame.columns, last.tolist()))
