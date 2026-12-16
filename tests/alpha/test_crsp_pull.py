"""CRSP daily and factor pulls (fake session, no network)."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from alpha.data.crsp import crsp_daily_query, permnos_by_year, pull_ff


class FakeSession:
    def __init__(self, answers: dict[str, pd.DataFrame]) -> None:
        self.answers = answers
        self.calls: list[str] = []

    def query(self, sql: str, params: Sequence[Any] = (), date_cols: Sequence[str] = ()) -> pd.DataFrame:
        self.calls.append(sql)
        key = "monthly" if "monthly" in sql else "daily"
        frame = self.answers[key].copy()
        for c in date_cols:
            frame[c] = pd.to_datetime(frame[c])
        return frame


def test_permnos_by_year_covers_neighbours() -> None:
    jkp = pd.DataFrame({"permno": [7, 8], "eom": pd.to_datetime(["2000-06-30", "2010-01-31"])})
    by_year = permnos_by_year(jkp)
    assert [y for y, ids in by_year.items() if 7 in ids] == [1999, 2000, 2001]
    assert min(by_year) == 1993 and max(by_year) == 2025


def test_crsp_query_has_delist_flag() -> None:
    sql = crsp_daily_query(1999)
    for col in ("dlydelflg", "tradingstatusflg", "dlyret", "dlyhigh", "dlylow", "dlyclose", "dlybid",
                "dlyask", "dlyvol", "shrout", "cusip", "dlyfacprc"):
        assert col in sql
    assert "permno = ANY(%s)" in sql and "'1999-01-01'" in sql and "'2000-01-01'" in sql


def test_ff_has_umd_and_rf_in_decimals(tmp_path: Path) -> None:
    cols = ["mktrf", "smb", "hml", "rmw", "cma", "rf", "umd"]
    daily = pd.DataFrame({"date": ["2000-01-03", "2000-01-04"], **{c: [1.0, -0.5] for c in cols}})
    daily["rf"] = [0.02, 0.02]  # percent per day
    monthly = pd.DataFrame({"date": ["2000-01-31"], **{c: [2.0] for c in cols}})
    monthly["rf"] = [0.4]
    d_path, m_path = pull_ff(FakeSession({"daily": daily, "monthly": monthly}), tmp_path)
    d, m = pd.read_parquet(d_path), pd.read_parquet(m_path)
    assert list(d.columns) == ["date", *cols] and d["rf"].iloc[0] == 0.0002 and d["mktrf"].iloc[0] == 0.01
    assert m["rf"].iloc[0] == 0.004


def test_ff_already_decimal_left_alone(tmp_path: Path) -> None:
    cols = ["mktrf", "smb", "hml", "rmw", "cma", "rf", "umd"]
    daily = pd.DataFrame({"date": ["2000-01-03"], **{c: [0.01] for c in cols}})
    daily["rf"] = [0.0002]
    monthly = pd.DataFrame({"date": ["2000-01-31"], **{c: [0.02] for c in cols}})
    monthly["rf"] = [0.004]
    d_path, _ = pull_ff(FakeSession({"daily": daily, "monthly": monthly}), tmp_path)
    assert pd.read_parquet(d_path)["mktrf"].iloc[0] == 0.01

def test_exchange_history_query() -> None:
    # Review I7: the NASDAQ volume adjustment needs each security's primary exchange over time.
    from alpha.data.crsp import exchange_query

    q = exchange_query()
    assert "crsp.stksecurityinfohist" in q and "primaryexch" in q and "secinfostartdt" in q and "%s" in q
