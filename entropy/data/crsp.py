"""Research data: CRSP CIZ daily stock file, S&P 500 membership and Fama-French factors.

Pulled once from WRDS into ``data/crsp/`` (git-ignored; licensed data is never
committed). The live path never reads this module.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from entropy.data.panel import Panel, panel_from_long

SPY_PERMNO = 84398
DEFAULT_DIR = Path("data/crsp")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _query(conn: Any, sql: str, date_cols: Sequence[str] = ()) -> pd.DataFrame:
    """Run ``sql`` on a DBAPI connection. Bypasses ``pd.read_sql`` because wrds pins
    SQLAlchemy<2, whose connections pandas>=3 no longer accepts."""
    cur = conn.cursor()
    try:
        cur.execute(sql)
        cols = [d[0] for d in cur.description]
        df = pd.DataFrame.from_records(cur.fetchall(), columns=cols)
    finally:
        cur.close()
    for c in date_cols:
        df[c] = pd.to_datetime(df[c])
    return df


def pull(out_dir: Path = DEFAULT_DIR, start: str = "1997-01-01", end: str = "2025-12-31",
         member_since: str = "1998-01-01", username: str | None = None) -> dict:
    """Pull members, daily rows for every PERMNO that was a member on or after
    ``member_since`` (plus SPY), and daily FF5 + momentum factors."""
    import wrds  # research extra; credentials come from the user's pgpass

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db = wrds.Connection(wrds_username=username) if username else wrds.Connection()
    raw = db.connection.connection  # DBAPI (psycopg2) connection under the SQLAlchemy wrapper
    try:
        ff_sql = "SELECT date, mktrf, smb, hml, rmw, cma, rf{umd} FROM ff.fivefactors_daily{join} " \
                 f"WHERE date BETWEEN '{start}' AND '{end}'"
        try:
            ff = _query(raw, ff_sql.format(umd=", umd", join=""), date_cols=["date"])
        except Exception:  # noqa: BLE001 - momentum lives in ff.factors_daily on some vintages
            raw.rollback()
            ff = _query(raw, ff_sql.format(umd=", m.umd", join=" JOIN ff.factors_daily m USING (date)"),
                            date_cols=["date"])
        members = _query(
            raw, "SELECT permno, mbrstartdt AS start, mbrenddt AS end FROM crsp_a_indexes.dsp500list_v2",
            date_cols=["start", "end"])
        members = members[members["end"] >= pd.Timestamp(member_since)].reset_index(drop=True)
        permnos = sorted(set(members["permno"].astype(int)) | {SPY_PERMNO})
        ids = ",".join(str(p) for p in permnos)
        chunks = []
        for year in range(int(start[:4]), int(end[:4]) + 1):
            lo, hi = max(start, f"{year}-01-01"), min(end, f"{year}-12-31")
            chunks.append(_query(
                raw, "SELECT permno, dlycaldt AS date, dlyprc AS prc, dlyret AS ret, dlyretx AS retx, "
                f"dlyvol AS vol FROM crsp.dsf_v2 WHERE permno IN ({ids}) "
                f"AND dlycaldt BETWEEN '{lo}' AND '{hi}'", date_cols=["date"]))
        daily = pd.concat(chunks, ignore_index=True)
    finally:
        db.close()
    files = {"members.parquet": members, "daily.parquet": daily, "ff.parquet": ff}
    for name, frame in files.items():
        frame.to_parquet(out_dir / name, index=False)
    manifest = {
        "pulled_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "params": {"start": start, "end": end, "member_since": member_since},
        "sources": ["crsp_a_indexes.dsp500list_v2", "crsp.dsf_v2", "ff.fivefactors_daily"],
        "rows": {name: len(frame) for name, frame in files.items()},
        "n_permnos": len(permnos),
        "sha256": {name: _sha256(out_dir / name) for name in files},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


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
