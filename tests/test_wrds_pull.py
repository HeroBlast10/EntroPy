import sqlite3
from decimal import Decimal

import pandas as pd
import pytest

from entropy.data.wrds_pull import Session, _query, pull_years


def test_dbapi_query_returns_frame_with_parsed_dates():
    conn = sqlite3.connect(":memory:")
    df = _query(conn, "SELECT '2020-01-02' AS date, 7 AS permno UNION ALL SELECT '2020-01-03', 8",
                date_cols=["date"])
    assert list(df.columns) == ["date", "permno"]
    assert df["date"].dtype.kind == "M"
    assert df["permno"].tolist() == [7, 8]


class _Cursor:
    description = (("ret",), ("prc",))

    def execute(self, sql):
        pass

    def fetchall(self):
        return [(Decimal("0.0125"), Decimal("-10.5")), (None, Decimal(11))]

    def close(self):
        pass


class _Conn:
    def cursor(self):
        return _Cursor()


def test_numeric_columns_arrive_as_floats():
    df = _query(_Conn(), "SELECT 1")
    assert df["ret"].dtype == float and df["prc"].dtype == float
    assert df["ret"].iloc[0] == pytest.approx(0.0125)


class Dropped(Exception):
    pass


def test_session_reconnects_after_a_dropped_connection():
    opened = []

    class Flaky:
        def __init__(self, fail):
            self.fail = fail

        def cursor(self):
            if self.fail:
                raise Dropped("ssl eof")
            return sqlite3.connect(":memory:").cursor()

    def connect():
        opened.append(1)
        conn = Flaky(fail=len(opened) == 1)
        return conn, conn

    s = Session(connect=connect, retry_on=(Dropped,), backoff=0)
    assert s.query("SELECT 5 AS x")["x"].tolist() == [5]
    assert len(opened) == 2


def test_year_parts_resume_without_refetching(tmp_path):
    calls = []

    class Fake:
        def query(self, sql, date_cols=()):
            calls.append(sql)
            return pd.DataFrame({"permno": [1], "date": [pd.Timestamp("2001-01-02")], "prc": [10.0],
                                 "ret": [0.01], "retx": [0.01], "vol": [100.0]})

    pd.DataFrame({"permno": [1]}).to_parquet(tmp_path / "daily_2001.parquet")
    daily = pull_years(Fake(), [1, 2], "2001-01-01", "2002-12-31", tmp_path)
    assert len(calls) == 1 and "2002-01-01" in calls[0]
    assert (tmp_path / "daily_2002.parquet").exists()
    assert len(daily) == 2
