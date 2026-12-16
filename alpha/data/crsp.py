"""CRSP CIZ daily rows for the alpha universe, Fama-French factors and GICS history (sector fallback)."""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from alpha.data.store import update_manifest, write_parquet_atomic
from alpha.data.wrds import pull_by_year

log = logging.getLogger(__name__)

FF_COLS = ("mktrf", "smb", "hml", "rmw", "cma", "rf", "umd")
FIRST_DAILY_YEAR, LAST_YEAR = 1993, 2025


def crsp_daily_query(year: int) -> str:
    """One calendar year of CIZ daily rows; the PERMNO list is the single query parameter."""
    year = int(year)
    return ("SELECT permno, dlycaldt AS date, cusip, dlyret AS ret, dlyprc AS prc, dlyclose AS close, "
            "dlyhigh AS high, dlylow AS low, dlybid AS bid, dlyask AS ask, dlyvol AS vol, shrout, "
            "dlyfacprc AS facprc, dlydelflg, tradingstatusflg FROM crsp.dsf_v2 WHERE permno = ANY(%s) "
            f"AND dlycaldt >= '{year}-01-01' AND dlycaldt < '{year + 1}-01-01'")


def permnos_by_year(jkp: pd.DataFrame, first: int = FIRST_DAILY_YEAR, last: int = LAST_YEAR) -> dict[int, list[int]]:
    """PERMNOs with a JKP row in year y-1, y or y+1, for each daily year y (warm-up and exits)."""
    rows = jkp.dropna(subset=["permno"])
    years = pd.to_datetime(rows["eom"]).dt.year
    by: dict[int, set[int]] = {}
    for year, permno in zip(years, rows["permno"].astype("int64"), strict=True):
        by.setdefault(int(year), set()).add(int(permno))
    return {y: sorted(by.get(y - 1, set()) | by.get(y, set()) | by.get(y + 1, set()))
            for y in range(first, last + 1)}


def pull_crsp_daily(session: Any, root: Path, by_year: Mapping[int, Sequence[int]]) -> Path:
    """Resumable yearly pull into ``root/raw/crsp_daily.parquet``."""
    root = Path(root)

    def fetch(year: int) -> pd.DataFrame:
        frame = session.query(crsp_daily_query(year), (list(by_year[year]),), date_cols=["date"])
        for col in ("ret", "prc", "close", "high", "low", "bid", "ask", "vol", "shrout", "facprc"):
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        return frame

    frame = pull_by_year("crsp", sorted(by_year), fetch, root / "raw" / "parts" / "crsp")
    path = root / "raw" / "crsp_daily.parquet"
    update_manifest(root, "crsp_daily", {**write_parquet_atomic(frame, path), "source": "crsp.dsf_v2"})
    return path


def _as_decimal(frame: pd.DataFrame, rf_cap: float) -> pd.DataFrame:
    """WRDS ``ff`` tables are decimals; convert if a vintage arrives in percent (rf above ``rf_cap``)."""
    frame = frame.copy()
    for col in FF_COLS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame["rf"].abs().max() > rf_cap:
        log.warning("factor table looks like percent; dividing by 100")
        frame[list(FF_COLS)] = frame[list(FF_COLS)] / 100.0
    return frame[["date", *FF_COLS]].sort_values("date").reset_index(drop=True)


def pull_ff(session: Any, root: Path, start: str = "1990-01-01") -> tuple[Path, Path]:
    """FF5 + momentum, daily and monthly, in decimals."""
    root = Path(root)
    out = []
    for freq, rf_cap in (("daily", 0.01), ("monthly", 0.05)):
        sql = (f"SELECT f.date, f.mktrf, f.smb, f.hml, f.rmw, f.cma, f.rf, m.umd "
               f"FROM ff.fivefactors_{freq} f LEFT JOIN ff.factors_{freq} m USING (date) "
               "WHERE f.date >= %s")
        frame = _as_decimal(session.query(sql, (start,), date_cols=["date"]), rf_cap)
        path = root / "raw" / f"ff_{freq}.parquet"
        update_manifest(root, f"ff_{freq}", {**write_parquet_atomic(frame, path),
                                             "source": f"ff.fivefactors_{freq} + ff.factors_{freq}"})
        out.append(path)
    return out[0], out[1]


def pull_gics_hist(session: Any, root: Path) -> Path:
    """Compustat GICS sector history (``comp.co_hgic``), the sector fallback."""
    root = Path(root)
    frame = session.query("SELECT gvkey, gsector, indfrom, indthru FROM comp.co_hgic",
                          date_cols=["indfrom", "indthru"])
    path = root / "raw" / "gics_hist.parquet"
    update_manifest(root, "gics_hist", {**write_parquet_atomic(frame, path), "source": "comp.co_hgic"})
    return path


def exchange_query() -> str:
    """Primary-exchange history of the listed PERMNOs (CIZ security info), the single query parameter."""
    return ("SELECT permno, secinfostartdt AS start, secinfoenddt AS end, primaryexch "
            "FROM crsp.stksecurityinfohist WHERE permno = ANY(%s)")


def pull_exchange_hist(session: Any, root: Path, permnos: Sequence[int]) -> Path:
    """Exchange history for the NASDAQ volume adjustment (``raw/crsp_exch.parquet``)."""
    root = Path(root)
    frame = session.query(exchange_query(), ([int(p) for p in permnos],), date_cols=["start", "end"])
    path = root / "raw" / "crsp_exch.parquet"
    update_manifest(root, "crsp_exch", {**write_parquet_atomic(frame, path), "source": "crsp.stksecurityinfohist"})
    return path

