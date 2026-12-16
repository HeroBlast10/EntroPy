"""CRSP PERMNO -> IBKR symbol, for the research-vs-live consistency check (not a hashed source)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from entropy.data.crsp import DEFAULT_DIR
from entropy.data.wrds_pull import _query


def ibkr_symbol(ticker: str, tradingsymbol: str | None, shareclass: str | None) -> str:
    """CRSP writes Berkshire B as ticker BRK / tradingsymbol BRKB / class B; IBKR uses ``BRK B``.
    Classes that trade under their own ticker (GOOGL, FOXA) keep it."""
    ticker = str(ticker).strip()
    if shareclass and tradingsymbol and str(tradingsymbol).strip() == ticker + str(shareclass).strip():
        return f"{ticker} {str(shareclass).strip()}"
    return ticker


def symbol_map(names: pd.DataFrame, date: pd.Timestamp) -> dict[int, str]:
    """{permno: IBKR symbol} from the name spell covering ``date``."""
    live = names[(names["start"] <= date) & (names["end"] >= date) & names["ticker"].notna()]
    live = live.sort_values("start").groupby("permno").tail(1)
    return {int(r.permno): ibkr_symbol(r.ticker, r.tradingsymbol, r.shareclass) for r in live.itertuples()}


def pull_names(out_dir: Path = DEFAULT_DIR, username: str | None = None) -> pd.DataFrame:
    """Ticker spells for every PERMNO in ``members.parquet`` -> ``names.parquet``."""
    import wrds  # research extra

    out_dir = Path(out_dir)
    permnos = sorted(set(pd.read_parquet(out_dir / "members.parquet")["permno"].astype(int)))
    db = wrds.Connection(wrds_username=username) if username else wrds.Connection()
    try:
        names = _query(db.connection.connection,
                       "SELECT permno, ticker, tradingsymbol, shareclass, secinfostartdt AS start, "
                       "secinfoenddt AS end FROM crsp.stksecurityinfohist "
                       f"WHERE permno IN ({','.join(map(str, permnos))})", date_cols=["start", "end"])
    finally:
        db.close()
    names.to_parquet(out_dir / "names.parquet", index=False)
    return names
