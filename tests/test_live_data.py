import numpy as np
import pandas as pd
import pytest

from entropy.data.calendar import moc_cutoff, next_session, weekly_signal_dates
from entropy.data.universe import parse_ivv_csv
from entropy.live.consistency import consistency
from entropy.live.panel import build_live_panel

IVV_FIXTURE = """iShares Core S&P 500 ETF
Fund Holdings as of,"Jan 08, 2027"
Inception Date,"May 15, 2000"
Shares Outstanding,"1,000,000.00"
Stock,"-"
Bond,"-"
Cash,"-"
Other,"-"
\xa0
Ticker,Name,Sector,Asset Class,Market Value,Weight (%),Notional Value,Quantity,Price,Location,Exchange,Currency,FX Rate,Market Currency,Accrual Date
"AAPL","APPLE INC","Information Technology","Equity","1,000.00","6.50","1,000.00","5.00","200.00","United States","NASDAQ","USD","1.00","USD","-"
"BRK.B","BERKSHIRE HATHAWAY INC CLASS B","Financials","Equity","500.00","1.60","500.00","1.00","500.00","United States","New York Stock Exchange Inc.","USD","1.00","USD","-"
"BF.B","BROWN FORMAN CORP CLASS B","Consumer Staples","Equity","10.00","0.01","10.00","1.00","10.00","United States","New York Stock Exchange Inc.","USD","1.00","USD","-"
"USD","USD CASH","Cash and/or Derivatives","Cash","50.00","0.10","50.00","50.00","100.00","United States","-","USD","1.00","USD","-"
"ESH7","S&P500 EMINI MAR 27","Cash and/or Derivatives","Futures","0.00","0.00","90.00","1.00","6000.00","United States","Chicago Mercantile Exchange","USD","1.00","USD","-"
\xa0
"The content contained herein is owned or licensed by BlackRock"
"""


def test_parse_ivv_keeps_equities_and_maps_share_classes_to_ibkr():
    df = parse_ivv_csv(IVV_FIXTURE)
    assert list(df["ticker"]) == ["AAPL", "BRK B", "BF B"]
    assert df.attrs["as_of"] == "2027-01-08"
    assert df["weight"].iloc[0] == pytest.approx(6.50)


def test_live_panel_derives_returns_from_adjusted_closes():
    dates = pd.bdate_range("2026-01-01", periods=4)
    adj = pd.DataFrame({"AAPL": [100, 101, 99.99, 102], "SPY": [500, 505, 500, 510]}, index=dates, dtype=float)
    raw = adj * 1.0
    vol = adj * 0 + 1e6
    p = build_live_panel(adj, raw, vol, members=["AAPL"], market="SPY")
    assert list(p.ret.columns) == ["AAPL"]
    assert p.ret["AAPL"].iloc[1] == pytest.approx(0.01)
    assert p.mkt_ret.iloc[1] == pytest.approx(0.01)
    assert p.member["AAPL"].all()


def test_consistency_reports_rank_correlation_and_top_overlap():
    idx = pd.DatetimeIndex(["2025-06-06"])
    a = pd.DataFrame([np.arange(30, dtype=float)], index=idx, columns=[f"X{i}" for i in range(30)])
    b = a.copy()
    b.iloc[0, [0, 1]] = b.iloc[0, [1, 0]].values  # swap two low-ranked names
    out = consistency(a, b, k=15)
    assert out.loc[idx[0], "topk_overlap"] == 15
    assert 0.99 < out.loc[idx[0], "spearman"] < 1.0


def test_calendar_rules_for_holidays_and_early_closes():
    assert next_session(pd.Timestamp("2026-12-24")) == pd.Timestamp("2026-12-28")
    assert moc_cutoff(pd.Timestamp("2026-12-24")).strftime("%H:%M") == "12:50"
    assert moc_cutoff(pd.Timestamp("2027-01-04")).strftime("%H:%M") == "15:50"
    dates = pd.bdate_range("2027-01-04", "2027-01-15")
    assert list(weekly_signal_dates(dates)) == [pd.Timestamp("2027-01-08"), pd.Timestamp("2027-01-15")]


def test_consistency_gate_needs_both_thresholds_in_most_weeks():
    from entropy.live.consistency import consistency_passes

    good = pd.DataFrame({"spearman": [0.97] * 9 + [0.90], "topk_overlap": [13] * 10})
    bad = pd.DataFrame({"spearman": [0.97] * 8 + [0.90] * 2, "topk_overlap": [13] * 10})
    assert consistency_passes(good)
    assert not consistency_passes(bad)
    assert not consistency_passes(good.iloc[0:0])


def test_ibkr_bars_become_wide_frames_by_symbol():
    import datetime as dt
    from types import SimpleNamespace as NS

    from entropy.data.ibkr_bars import bars_frame, to_wide
    bars = [NS(date=dt.date(2027, 1, 4), close=10.0, volume=100.0), NS(date=dt.date(2027, 1, 5), close=11.0, volume=50.0)]
    frames = {"AAA": bars_frame(bars), "BBB": bars_frame(bars[1:]), "CCC": bars_frame([])}
    wide = to_wide(frames, "close")
    assert list(wide.columns) == ["AAA", "BBB"]
    assert wide.loc[pd.Timestamp("2027-01-05"), "BBB"] == 11.0
    assert np.isnan(wide.loc[pd.Timestamp("2027-01-04"), "BBB"])


def test_crsp_share_classes_map_to_ibkr_symbols():
    from entropy.data.crsp_names import ibkr_symbol

    assert ibkr_symbol("BRK", "BRKB", "B") == "BRK B"
    assert ibkr_symbol("HEI", "HEIA", "A") == "HEI A"
    assert ibkr_symbol("GOOGL", "GOOGL", "A") == "GOOGL"
    assert ibkr_symbol("AAPL", "AAPL", None) == "AAPL"


def test_symbol_map_uses_the_spell_covering_the_date():
    from entropy.data.crsp_names import symbol_map

    names = pd.DataFrame({"permno": [1, 1, 2], "ticker": ["FB", "META", "KO"], "tradingsymbol": ["FB", "META", "KO"],
                          "shareclass": [None, None, None],
                          "start": pd.to_datetime(["2012-05-18", "2022-06-09", "1990-01-01"]),
                          "end": pd.to_datetime(["2022-06-08", "2025-12-31", "2025-12-31"])})
    assert symbol_map(names, pd.Timestamp("2025-06-30")) == {1: "META", 2: "KO"}


def test_identical_prices_from_both_sources_agree_perfectly():
    from entropy.config import SignalSpec
    from entropy.live.consistency import compare_sources
    from tests.test_signals import make_panel

    crsp = make_panel(n_rows=800, n_assets=30, seed=1)
    ren = {c: f"S{c}" for c in crsp.ret.columns}
    live = type(crsp)(**{f: (getattr(crsp, f).rename(columns=ren) if isinstance(getattr(crsp, f), pd.DataFrame)
                             else getattr(crsp, f)) for f in crsp.__dataclass_fields__})
    dates = crsp.dates[[780, 785, 790]]
    out = compare_sources(crsp, live, ren, dates, SignalSpec())
    assert (out["spearman"] > 0.999).all() and (out["topk_overlap"] == 15).all()
