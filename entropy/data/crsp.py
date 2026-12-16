"""Research data: CRSP CIZ daily stock file, S&P 500 membership and Fama-French factors.

Pulled once from WRDS by ``entropy.data.wrds_pull`` into ``data/crsp/`` (git-ignored;
licensed data is never committed). The live path never reads this module.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from entropy.data.panel import Panel, panel_from_long

SPY_PERMNO = 84398
DEFAULT_DIR = Path("data/crsp")


def load_panel(data_dir: Path = DEFAULT_DIR) -> Panel:
    data_dir = Path(data_dir)
    daily = pd.read_parquet(data_dir / "daily.parquet")
    members = pd.read_parquet(data_dir / "members.parquet")
    daily = daily.assign(close=daily["prc"].abs(), volume=daily["vol"])
    is_spy = daily["permno"] == SPY_PERMNO
    market = daily.loc[is_spy, ["date", "ret", "retx", "close"]]
    stocks = daily.loc[~is_spy].assign(asset=lambda d: d["permno"].astype(int).astype(str))
    intervals = members.assign(asset=members["permno"].astype(int).astype(str))[["asset", "start", "end"]]
    return panel_from_long(stocks[["date", "asset", "ret", "retx", "close", "volume"]], intervals, market)


def load_factors(data_dir: Path = DEFAULT_DIR) -> pd.DataFrame:
    """Daily factor returns in decimals, indexed by date."""
    ff = pd.read_parquet(Path(data_dir) / "ff.parquet")
    ff = ff.assign(date=pd.to_datetime(ff["date"])).set_index("date").sort_index().astype(float)
    if ff["mktrf"].abs().mean() > 0.05:  # percent units
        ff = ff / 100.0
    return ff
