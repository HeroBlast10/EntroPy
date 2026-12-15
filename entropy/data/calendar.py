"""NYSE sessions, MOC cutoffs and the weekly decision schedule."""
from __future__ import annotations

from functools import lru_cache

import exchange_calendars as xcals
import pandas as pd

ET = "America/New_York"
MOC_LEAD = pd.Timedelta(minutes=10)  # NYSE MOC entry cutoff: 15:50 ET, or 12:50 on early closes


@lru_cache(maxsize=1)
def xnys() -> xcals.ExchangeCalendar:
    return xcals.get_calendar("XNYS")


def next_session(date: pd.Timestamp) -> pd.Timestamp:
    """First NYSE session strictly after ``date``."""
    cal = xnys()
    day = pd.Timestamp(date).normalize().tz_localize(None)
    if cal.is_session(day):
        return pd.Timestamp(cal.next_session(day)).tz_localize(None)
    return pd.Timestamp(cal.date_to_session(day, direction="next")).tz_localize(None)


def is_session(date: pd.Timestamp) -> bool:
    return bool(xnys().is_session(pd.Timestamp(date).normalize().tz_localize(None)))


def moc_cutoff(session: pd.Timestamp) -> pd.Timestamp:
    close = xnys().session_close(pd.Timestamp(session).normalize().tz_localize(None))
    return close.tz_convert(ET) - MOC_LEAD


def weekly_signal_dates(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last available date of each calendar week."""
    s = pd.Series(pd.DatetimeIndex(dates), index=pd.DatetimeIndex(dates))
    iso = s.index.isocalendar()
    last = s.groupby([iso["year"].to_numpy(), iso["week"].to_numpy()]).max()
    return pd.DatetimeIndex(sorted(last.to_numpy()))


def signal_dates(dates: pd.DatetimeIndex, cadence: str) -> pd.DatetimeIndex:
    weekly = weekly_signal_dates(dates)
    if cadence == "weekly":
        return weekly
    if cadence == "biweekly":
        return weekly[::2]
    raise ValueError(f"Unknown cadence {cadence!r}")
