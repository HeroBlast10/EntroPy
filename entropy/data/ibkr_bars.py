"""Daily bars from IBKR (ib_async) for the live panel.

ADJUSTED_LAST closes are split- and dividend-adjusted (total return); TRADES closes are
split-adjusted only (price return and the share-sizing price). Requires market-data
subscriptions on the account that runs the request.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)
WHAT_TO_SHOW = {"adj": "ADJUSTED_LAST", "raw": "TRADES"}


def bars_frame(bars: Iterable[Any]) -> pd.DataFrame:
    """ib_async BarData list -> frame indexed by date with close and volume."""
    bars = list(bars)
    return pd.DataFrame({"close": [float(b.close) for b in bars], "volume": [float(b.volume) for b in bars]},
                        index=pd.DatetimeIndex([pd.Timestamp(b.date) for b in bars]))


def to_wide(frames: Mapping[str, pd.DataFrame], column: str) -> pd.DataFrame:
    """{symbol: bars_frame} -> date x symbol frame of ``column`` (symbols without bars dropped)."""
    return pd.DataFrame({s: f[column] for s, f in frames.items() if not f.empty}).sort_index()


async def _history(ib: Any, contracts: Sequence[Any], what: str, duration: str,
                   concurrency: int) -> dict[str, pd.DataFrame]:
    sem = asyncio.Semaphore(concurrency)

    async def one(contract: Any) -> tuple[str, pd.DataFrame]:
        async with sem:
            bars = await ib.reqHistoricalDataAsync(contract, endDateTime="", durationStr=duration,
                                                   barSizeSetting="1 day", whatToShow=what,
                                                   useRTH=True, formatDate=1)
            return contract.symbol, bars_frame(bars or [])

    return dict(await asyncio.gather(*(one(c) for c in contracts)))


def qualify(ib: Any, symbols: Sequence[str]) -> dict[str, Any]:
    """{symbol: qualified Stock contract}; symbols IBKR cannot resolve are left out."""
    from ib_async import Stock  # live extra

    qualified = ib.qualifyContracts(*[Stock(s, "SMART", "USD") for s in symbols])
    return {c.symbol: c for c in qualified if c is not None and int(getattr(c, "conId", 0) or 0) > 0}


def fetch(ib: Any, symbols: Sequence[str], years: int = 4, concurrency: int = 20) -> dict[str, pd.DataFrame]:
    """Return {"adj", "raw", "volume"} wide frames for ``symbols`` (IBKR symbols, e.g. ``BRK B``)."""
    contracts = list(qualify(ib, symbols).values())
    missing = sorted(set(symbols) - {c.symbol for c in contracts})
    if missing:
        log.warning("%d symbols did not qualify: %s", len(missing), ", ".join(missing))
    out: dict[str, pd.DataFrame] = {}
    for key, what in WHAT_TO_SHOW.items():
        frames = ib.run(_history(ib, contracts, what, f"{years} Y", concurrency))
        out[key] = to_wide(frames, "close")
        if key == "raw":
            out["volume"] = to_wide(frames, "volume")
    return out
