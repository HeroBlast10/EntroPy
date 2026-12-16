"""Event-time helpers: IBES availability, point-in-time links, wide arrays, rolling and as-of fills."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.alt_events import asof_fill, available_dates, link_events, rolling_mean, rolling_sum, to_wide

CAL = pd.bdate_range("2010-01-04", periods=30)


def test_ibes_after_1530_counts_next_day() -> None:
    dates = pd.Series(pd.to_datetime(["2010-01-05", "2010-01-05", "2010-01-05", "2010-01-09"]))
    times = pd.Series(["10:00:00", "15:30:00", "bad", "09:00:00"])
    out = available_dates(dates, times, CAL)
    assert list(out) == [pd.Timestamp("2010-01-05"), pd.Timestamp("2010-01-06"), pd.Timestamp("2010-01-06"),
                         pd.Timestamp("2010-01-11")]  # a Saturday event rolls to Monday


def test_link_events_point_in_time_and_unambiguous() -> None:
    ev = pd.DataFrame({"ticker": ["A", "A", "B"], "date": pd.to_datetime(["2010-01-05", "2012-01-05", "2010-01-05"])})
    links = pd.DataFrame({"ticker": ["A", "A", "B", "B"], "permno": [1, 2, 3, 4],
                          "sdate": pd.to_datetime(["2000-01-01", "2011-01-01", "2000-01-01", "2000-01-01"]),
                          "edate": pd.to_datetime(["2010-12-31", None, None, None]), "score": [1, 1, 1, 1]})
    out = link_events(ev, links, "ticker", "date")
    assert out.sort_values("date")["permno"].tolist() == [1, 2]  # B links to two PERMNOs at once: dropped


def test_wide_rolling_and_asof() -> None:
    df = pd.DataFrame({"date": [CAL[0], CAL[0], CAL[5]], "permno": [7, 7, 7], "v": [1.0, 2.0, 4.0]})
    w = to_wide(df, "v", CAL, np.array([7, 8]))
    assert w[0, 0] == 3.0 and w[5, 0] == 4.0 and w[:, 1].sum() == 0
    assert rolling_sum(w, 3)[2, 0] == 3.0 and rolling_sum(w, 3)[3, 0] == 0.0
    filled = asof_fill(df.iloc[[2]], "v", CAL, np.array([7]), max_days=7)
    assert np.isnan(filled[4, 0]) and filled[5, 0] == 4.0 and filled[10, 0] == 4.0 and np.isnan(filled[11, 0])


def test_option_feature_expires_after_5_missing_days() -> None:
    x = np.full((20, 1), np.nan)
    x[:10, 0] = 1.0
    m = rolling_mean(x, 5, 2)
    assert m[12, 0] == 1.0 and np.isnan(m[13, 0])  # day 13's window holds a single observation
