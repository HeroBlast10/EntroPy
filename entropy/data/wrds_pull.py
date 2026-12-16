"""One-off WRDS download of the research data (CRSP CIZ daily, S&P 500 spells, FF factors).

Writes ``data/crsp/`` (git-ignored; licensed data is never committed). Each year of daily
rows is saved under ``parts/`` as it arrives, so a dropped connection costs one year, and a
rerun resumes. Delete ``parts/`` to force a fresh download.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import time
from collections.abc import Callable, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from entropy.data.crsp import DEFAULT_DIR, SPY_PERMNO

log = logging.getLogger(__name__)
DAILY_SQL = ("SELECT permno, dlycaldt AS date, dlyprc AS prc, dlyret AS ret, dlyretx AS retx, dlyvol AS vol "
             "FROM crsp.dsf_v2 WHERE permno IN ({ids}) AND dlycaldt BETWEEN '{lo}' AND '{hi}'")
FF_SQL = "SELECT date, mktrf, smb, hml, rmw, cma, rf{umd} FROM ff.fivefactors_daily{join} " \
         "WHERE date BETWEEN '{start}' AND '{end}'"


def _query(conn: Any, sql: str, date_cols: Sequence[str] = ()) -> pd.DataFrame:
    """Run ``sql`` on a DBAPI connection; numeric (Decimal) columns become floats.
    Bypasses ``pd.read_sql``: wrds pins SQLAlchemy<2, which pandas>=3 rejects."""
    cur = conn.cursor()
    try:
        cur.execute(sql)
        cols = [d[0] for d in cur.description]
        df = pd.DataFrame.from_records(cur.fetchall(), columns=cols)
    finally:
        cur.close()
    for c in df.columns:
        if df[c].dtype == object and df[c].map(lambda v: isinstance(v, Decimal)).any():
            df[c] = df[c].astype(float)
    for c in date_cols:
        df[c] = pd.to_datetime(df[c])
    return df


def _wrds_connect(username: str | None) -> Callable[[], tuple[Any, Any]]:
    def connect() -> tuple[Any, Any]:
        import wrds  # research extra; the password comes from the user's pgpass

        db = wrds.Connection(wrds_username=username) if username else wrds.Connection()
        return db, db.connection.connection  # DBAPI (psycopg2) connection under SQLAlchemy
    return connect


class Session:
    """Lazy connection that reconnects and retries when the server drops it."""

    def __init__(self, connect: Callable[[], tuple[Any, Any]], retry_on: tuple[type[BaseException], ...],
                 attempts: int = 4, backoff: float = 10.0) -> None:
        self._connect, self.retry_on, self.attempts, self.backoff = connect, retry_on, attempts, backoff
        self._handle: Any = None
        self._conn: Any = None

    def conn(self) -> Any:
        if self._conn is None:
            self._handle, self._conn = self._connect()
        return self._conn

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._handle.close()
            except Exception:  # noqa: BLE001 - closing a dead connection may raise anything
                log.debug("ignored error while closing a dropped connection")
        self._handle = self._conn = None

    def query(self, sql: str, date_cols: Sequence[str] = ()) -> pd.DataFrame:
        for attempt in range(1, self.attempts + 1):
            try:
                return _query(self.conn(), sql, date_cols)
            except self.retry_on as exc:
                if attempt == self.attempts:
                    raise
                log.warning("connection lost (%s); reconnecting, attempt %d", type(exc).__name__, attempt + 1)
                self.close()
                time.sleep(self.backoff * attempt)
        raise AssertionError("unreachable")


def pull_years(session: Any, permnos: Sequence[int], start: str, end: str, parts: Path) -> pd.DataFrame:
    """Daily rows year by year, reusing ``parts/daily_<year>.parquet`` from earlier runs."""
    ids = ",".join(str(p) for p in permnos)
    for year in range(int(start[:4]), int(end[:4]) + 1):
        path = parts / f"daily_{year}.parquet"
        if path.exists():
            continue
        lo, hi = max(start, f"{year}-01-01"), min(end, f"{year}-12-31")
        t0 = time.time()
        frame = session.query(DAILY_SQL.format(ids=ids, lo=lo, hi=hi), date_cols=["date"])
        frame.to_parquet(path, index=False)
        log.info("CRSP %d: %d rows in %.0fs", year, len(frame), time.time() - t0)
    files = [parts / f"daily_{y}.parquet" for y in range(int(start[:4]), int(end[:4]) + 1)]
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _factors(session: Session, start: str, end: str) -> pd.DataFrame:
    import psycopg2

    try:
        return session.query(FF_SQL.format(umd=", umd", join="", start=start, end=end), date_cols=["date"])
    except psycopg2.ProgrammingError:  # momentum lives in ff.factors_daily on some vintages
        session.conn().rollback()
        return session.query(FF_SQL.format(umd=", m.umd", join=" JOIN ff.factors_daily m USING (date)",
                                           start=start, end=end), date_cols=["date"])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pull(out_dir: Path = DEFAULT_DIR, start: str = "1997-01-01", end: str = "2025-12-31",
         member_since: str = "1998-01-01", username: str | None = None) -> dict:
    """Members, daily rows for every PERMNO that was a member on or after ``member_since``
    (plus SPY), and daily FF5 + momentum factors; returns the manifest."""
    import psycopg2

    out_dir, params = Path(out_dir), {"start": start, "end": end, "member_since": member_since}
    parts = out_dir / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    stamp = parts / "params.json"
    if stamp.exists() and json.loads(stamp.read_text()) != params:
        raise RuntimeError(f"{parts} holds a pull with other parameters; delete it to start over")
    stamp.write_text(json.dumps(params))
    session = Session(_wrds_connect(username), retry_on=(psycopg2.OperationalError, psycopg2.InterfaceError))
    try:
        ff = _factors(session, start, end)
        members = session.query("SELECT permno, mbrstartdt AS start, mbrenddt AS end "
                                "FROM crsp_a_indexes.dsp500list_v2", date_cols=["start", "end"])
        members = members[members["end"] >= pd.Timestamp(member_since)].reset_index(drop=True)
        permnos = sorted(set(members["permno"].astype(int)) | {SPY_PERMNO})
        daily = pull_years(session, permnos, start, end, parts)
    finally:
        session.close()
    files = {"members.parquet": members, "daily.parquet": daily, "ff.parquet": ff}
    for name, frame in files.items():
        frame.to_parquet(out_dir / name, index=False)
    manifest = {"pulled_at_utc": dt.datetime.now(dt.UTC).isoformat(), "params": params,
                "sources": ["crsp_a_indexes.dsp500list_v2", "crsp.dsf_v2", "ff.fivefactors_daily"],
                "rows": {name: len(frame) for name, frame in files.items()}, "n_permnos": len(permnos),
                "sha256": {name: _sha256(out_dir / name) for name in files}}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
