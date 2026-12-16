"""SQLite ledger of fills, NAV, cash flows and submissions (git-ignored; data/live/)."""
from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS fills (exec_id TEXT PRIMARY KEY, trade_date TEXT, symbol TEXT, side TEXT,
  quantity INTEGER, price REAL, close_price REAL, commission REAL, order_type TEXT, order_ref TEXT);
CREATE TABLE IF NOT EXISTS nav (date TEXT PRIMARY KEY, nav REAL);
CREATE TABLE IF NOT EXISTS cash (date TEXT, type TEXT, symbol TEXT, amount REAL,
  UNIQUE (date, type, symbol, amount));
CREATE TABLE IF NOT EXISTS submissions (decision_hash TEXT PRIMARY KEY, order_ref TEXT, asof TEXT,
  execution_date TEXT, n_orders INTEGER, submitted_at TEXT);
"""
FILL_COLUMNS = ["exec_id", "trade_date", "symbol", "side", "quantity", "price", "close_price", "commission",
                "order_type", "order_ref"]


def _iso(frame: pd.DataFrame, col: str) -> pd.DataFrame:
    return frame.assign(**{col: pd.to_datetime(frame[col]).dt.strftime("%Y-%m-%d")})


class Ledger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as con, con:
            yield con

    def _insert(self, table: str, rows: pd.DataFrame, verb: str = "INSERT OR IGNORE") -> int:
        if rows.empty:
            return 0
        cols = list(rows.columns)
        sql = f"{verb} INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
        records = [tuple(None if pd.isna(v) else v for v in r) for r in rows.itertuples(index=False)]
        with self._conn() as con:
            before = con.total_changes
            con.executemany(sql, records)
            return con.total_changes - before

    def add_fills(self, trades: pd.DataFrame) -> int:
        """Insert new executions (deduplicated by exec_id); returns the number added."""
        return self._insert("fills", _iso(trades[FILL_COLUMNS], "trade_date"))

    def fills(self) -> pd.DataFrame:
        with self._conn() as con:
            return pd.read_sql_query("SELECT * FROM fills ORDER BY trade_date, exec_id", con,
                                     parse_dates=["trade_date"])

    def add_nav(self, nav: pd.Series) -> int:
        frame = pd.DataFrame({"date": nav.index, "nav": nav.to_numpy()})
        return self._insert("nav", _iso(frame, "date"), verb="INSERT OR REPLACE")

    def nav(self) -> pd.Series:
        with self._conn() as con:
            df = pd.read_sql_query("SELECT * FROM nav ORDER BY date", con, parse_dates=["date"])
        return df.set_index("date")["nav"]

    def add_cash(self, cash: pd.DataFrame) -> int:
        return self._insert("cash", _iso(cash[["date", "type", "symbol", "amount"]], "date"))

    def record_submission(self, decision_hash: str, order_ref: str, asof: str, execution_date: str,
                          n_orders: int, submitted_at: str) -> None:
        row = pd.DataFrame([{"decision_hash": decision_hash, "order_ref": order_ref, "asof": asof,
                             "execution_date": execution_date, "n_orders": n_orders,
                             "submitted_at": submitted_at}])
        self._insert("submissions", row)

    def submitted_on(self, execution_date: str) -> bool:
        """True when any decision was already submitted for ``execution_date``."""
        with self._conn() as con:
            hit = con.execute("SELECT 1 FROM submissions WHERE execution_date = ?", (execution_date,)).fetchone()
        return hit is not None
