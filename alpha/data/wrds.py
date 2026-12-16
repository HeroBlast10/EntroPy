"""WRDS access: a reconnecting session that passes query parameters, and resumable per-year pulls.

The only identity used is the env var ``WRDS_USERNAME``; the password comes from the user's pgpass
file through the ``wrds`` package and is never read here.
"""
from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Iterable, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from alpha.data.store import write_parquet_atomic
from entropy.data.wrds_pull import Session, _wrds_connect

log = logging.getLogger(__name__)


def _query_params(conn: Any, sql: str, params: Sequence[Any], date_cols: Sequence[str]) -> pd.DataFrame:
    cur = conn.cursor()
    try:
        cur.execute(sql, tuple(params) if params else None)
        cols = [d[0] for d in cur.description]
        df = pd.DataFrame.from_records(cur.fetchall(), columns=cols)
    finally:
        cur.close()
    for c in df.columns:
        if df[c].dtype == object and df[c].map(lambda v: isinstance(v, Decimal)).any():
            df[c] = pd.to_numeric(df[c].map(lambda v: float(v) if isinstance(v, Decimal) else v))
    for c in date_cols:
        df[c] = pd.to_datetime(df[c])
    return df


class Wrds(Session):
    """``entropy`` session with query parameters (values never interpolated into SQL)."""

    def query(  # type: ignore[override]  # params come second; alpha code always passes them
        self, sql: str, params: Sequence[Any] = (), date_cols: Sequence[str] = ()
    ) -> pd.DataFrame:
        for attempt in range(1, self.attempts + 1):
            try:
                return _query_params(self.conn(), sql, params, date_cols)
            except self.retry_on as exc:
                if attempt == self.attempts:
                    raise
                log.warning("connection lost (%s); reconnecting, attempt %d", type(exc).__name__, attempt + 1)
                self.close()
                time.sleep(self.backoff * attempt)
        raise AssertionError("unreachable")


def connect() -> Wrds:
    """A lazy WRDS session for ``$WRDS_USERNAME``."""
    username = os.environ.get("WRDS_USERNAME")
    if not username:
        raise RuntimeError("set WRDS_USERNAME (field 4 of your pgpass line) before pulling from WRDS")
    import psycopg2

    return Wrds(_wrds_connect(username), retry_on=(psycopg2.OperationalError, psycopg2.InterfaceError))


def pull_by_year(name: str, years: Iterable[int], fetch: Callable[[int], pd.DataFrame],
                 parts_dir: Path) -> pd.DataFrame:
    """Fetch each year once into ``parts_dir/<name>_<year>.parquet`` (resumable); return all years."""
    parts_dir = Path(parts_dir)
    years = list(years)
    for year in years:
        path = parts_dir / f"{name}_{year}.parquet"
        if path.exists():
            continue
        t0 = time.time()
        info = write_parquet_atomic(fetch(year), path)
        log.info("%s %d: %d rows in %.0fs", name, year, info["rows"], time.time() - t0)
    frames = [pd.read_parquet(parts_dir / f"{name}_{y}.parquet") for y in years]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
