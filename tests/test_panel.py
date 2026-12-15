import numpy as np
import pandas as pd

from entropy.data.panel import Panel, membership_mask, panel_from_long


def _long_frame():
    dates = pd.bdate_range("2020-01-01", periods=6)
    rows = []
    for asset, px in (("10001", 50.0), ("10002", 20.0)):
        for i, d in enumerate(dates):
            rows.append({"date": d, "asset": asset, "ret": 0.01, "retx": 0.008,
                         "close": px * (1 + 0.008) ** i, "volume": 1000.0})
    return pd.DataFrame(rows), dates


def test_membership_mask_includes_both_interval_ends():
    dates = pd.bdate_range("2020-01-01", periods=6)
    intervals = pd.DataFrame({"asset": ["10001"], "start": [dates[1]], "end": [dates[3]]})
    mask = membership_mask(intervals, dates, ["10001", "10002"])
    assert mask["10001"].tolist() == [False, True, True, True, False, False]
    assert not mask["10002"].any()


def test_membership_mask_unions_repeated_spells():
    dates = pd.bdate_range("2020-01-01", periods=6)
    intervals = pd.DataFrame({"asset": ["A", "A"], "start": [dates[0], dates[4]],
                              "end": [dates[1], dates[5]]})
    mask = membership_mask(intervals, dates, ["A"])
    assert mask["A"].tolist() == [True, True, False, False, True, True]


def test_panel_from_long_pivots_and_separates_market():
    long, dates = _long_frame()
    market = pd.DataFrame({"date": dates, "ret": 0.005, "retx": 0.004, "close": 400.0})
    intervals = pd.DataFrame({"asset": ["10001", "10002"], "start": [dates[0]] * 2,
                              "end": [dates[-1]] * 2})
    p = panel_from_long(long, intervals, market)
    assert isinstance(p, Panel)
    assert p.ret.shape == (6, 2) and list(p.ret.columns) == ["10001", "10002"]
    assert p.member.dtypes.eq(bool).all() and p.member.all().all()
    assert np.allclose(p.mkt_ret.values, 0.005)
    assert p.mkt_close.index.equals(p.ret.index)
    assert np.allclose((p.ret - p.retx).values, 0.002)


def test_crsp_load_panel_splits_spy_and_uses_absolute_prices(tmp_path):
    from entropy.data import crsp

    dates = pd.bdate_range("2020-01-01", periods=3)
    daily = pd.DataFrame({
        "permno": [10001] * 3 + [crsp.SPY_PERMNO] * 3,
        "date": list(dates) * 2,
        "prc": [-20.0, 20.5, 21.0, 300.0, 303.0, 306.0],
        "ret": [0.0, 0.025, 0.0244, 0.0, 0.01, 0.0099],
        "retx": [0.0, 0.025, 0.0244, 0.0, 0.01, 0.0099],
        "vol": [1e5] * 6,
    })
    members = pd.DataFrame({"permno": [10001], "start": [dates[0]], "end": [dates[1]]})
    daily.to_parquet(tmp_path / "daily.parquet")
    members.to_parquet(tmp_path / "members.parquet")
    p = crsp.load_panel(tmp_path)
    assert list(p.ret.columns) == ["10001"]
    assert p.close["10001"].iloc[0] == 20.0
    assert p.mkt_close.iloc[-1] == 306.0
    assert p.member["10001"].tolist() == [True, True, False]


def test_dbapi_query_returns_frame_with_parsed_dates():
    import sqlite3

    from entropy.data.crsp import _query

    conn = sqlite3.connect(":memory:")
    df = _query(conn, "SELECT '2020-01-02' AS date, 7 AS permno UNION ALL SELECT '2020-01-03', 8",
                date_cols=["date"])
    assert list(df.columns) == ["date", "permno"]
    assert df["date"].dtype.kind == "M"
    assert df["permno"].tolist() == [7, 8]
