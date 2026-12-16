"""Alternative-data and spread pulls: server-side SQL shape and CUSIP mapping (no network)."""
from __future__ import annotations

import pandas as pd

from alpha.data.alt_pull import cusip_map, markit_query, taq_query


def test_taq_sql_aggregates_monthly() -> None:
    sql = taq_query(2010)
    assert "date_trunc('month'" in sql and "taqmsec.wrds_iid_2010" in sql and "taqmclink" in sql
    assert "0.5 * i.effectivespread_percent_dw" in sql and "/ 100" not in sql  # the field is a fraction
    assert "permno = ANY(%s)" in sql and "GROUP BY" in sql


def test_markit_sql_last_day_of_month() -> None:
    sql = markit_query(2010)
    assert "amereqty2010" in sql and "DISTINCT ON" in sql and "datadate DESC" in sql
    assert "LEFT(cusip, 8) = ANY(%s)" in sql


def test_cusip_map_uses_month_end_cusip() -> None:
    crsp = pd.DataFrame({
        "permno": [1, 1, 1, 2],
        "date": pd.to_datetime(["2010-01-05", "2010-01-20", "2010-01-29", "2010-01-29"]),
        "cusip": ["11111111", "11111111", "22222222", "33333333"],
    })
    m = cusip_map(crsp)
    row = m[(m["permno"] == 1) & (m["month"] == pd.Timestamp("2010-01-01"))]
    assert row["cusip8"].tolist() == ["22222222"]
    assert set(m.columns) == {"month", "cusip8", "permno"} and len(m) == 2
