"""Event-time helpers for the alternative-data families (ported from the owner's BD take-home).

Signals are built on wide daily arrays (trading days x PERMNOs) and sampled at month-end signal
days. IBES events become available at the first session whose close observes them (15:30 ET cutoff;
missing or late times roll to the next session). Vendor identifiers link to PERMNOs point in time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CUTOFF = "15:30:00"


def available_dates(dates: pd.Series, times: pd.Series | None, calendar: pd.DatetimeIndex,
                    cutoff: str = CUTOFF) -> pd.Series:
    """Earliest session whose close observes each event (before cutoff: same-or-next; else next)."""
    dt = pd.to_datetime(dates, errors="coerce").reset_index(drop=True)
    cal = calendar.to_numpy().astype("datetime64[ns]")
    if times is None:
        late = pd.Series(True, index=dt.index)
    else:
        t = times.reset_index(drop=True).astype(str).str.strip()
        valid = t.str.match(r"^\d{2}:\d{2}(:\d{2})?$")
        t = t.where(t.str.len() == 8, t + ":00")
        late = (~valid) | (t >= cutoff)
    days = dt.to_numpy().astype("datetime64[ns]")
    pos = np.where(late.to_numpy(), np.searchsorted(cal, days, side="right"), np.searchsorted(cal, days, side="left"))
    ok = dt.notna().to_numpy() & (pos < len(cal))
    out = np.full(len(dt), np.datetime64("NaT"), dtype="datetime64[ns]")
    out[ok] = cal[pos[ok]]
    return pd.Series(out, index=dates.index)


def ibes_available(df: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.Series:
    """Later of the announcement and activation availability (BD's conservative rule)."""
    ann = available_dates(df["anndats"], df.get("anntims"), calendar)
    if "actdats" not in df:
        return ann
    act = available_dates(df["actdats"], df.get("acttims"), calendar)
    return pd.Series(np.where(act.isna() | (ann > act), ann, act), index=df.index).where(ann.notna() | act.notna())


def link_events(events: pd.DataFrame, links: pd.DataFrame, key: str, date_col: str) -> pd.DataFrame:
    """Attach PERMNO through a dated link table; ambiguous events are dropped."""
    ev = events.reset_index(drop=True).assign(_eid=lambda d: np.arange(len(d)))
    lk = links.copy()
    lk["sdate"] = pd.to_datetime(lk["sdate"]).fillna(pd.Timestamp("1900-01-01"))
    lk["edate"] = pd.to_datetime(lk["edate"]).fillna(pd.Timestamp("2099-12-31"))
    if "score" in lk:
        lk = lk[pd.to_numeric(lk["score"], errors="coerce").fillna(99) <= 1]
    j = ev.merge(lk[[key, "permno", "sdate", "edate"]], on=key, how="inner")
    when = pd.to_datetime(j[date_col])
    j = j[(when >= j["sdate"]) & (when <= j["edate"])]
    j = j[j.groupby("_eid")["permno"].transform("nunique") == 1]
    j = j.sort_values(["_eid", "edate"]).drop_duplicates("_eid", keep="last").drop(columns=["_eid", "sdate", "edate"])
    return j.assign(permno=j["permno"].astype("int64"))


def to_wide(df: pd.DataFrame, value: str, calendar: pd.DatetimeIndex, permnos: np.ndarray,
            date_col: str = "date") -> np.ndarray:
    """Sum ``value`` into a (days x permnos) array; rows off the calendar or universe are ignored."""
    out = np.zeros((len(calendar), len(permnos)))
    t = calendar.get_indexer(pd.to_datetime(df[date_col]))
    j = pd.Index(permnos).get_indexer(df["permno"].astype("int64"))
    ok = (t >= 0) & (j >= 0)
    np.add.at(out, (t[ok], j[ok]), df[value].to_numpy(dtype=float)[ok])
    return out


def rolling_sum(arr: np.ndarray, window: int) -> np.ndarray:
    """Trailing sum over ``window`` rows (shorter at the start)."""
    c = np.cumsum(np.nan_to_num(arr), axis=0)
    out = c.copy()
    out[window:] = c[window:] - c[:-window]
    return out


def rolling_mean(arr: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    """Trailing mean over ``window`` rows, NaN where fewer than ``min_periods`` values exist."""
    n = rolling_sum(np.isfinite(arr).astype(float), window)
    s = rolling_sum(np.where(np.isfinite(arr), arr, 0.0), window)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= min_periods, s / np.maximum(n, 1), np.nan)


def asof_fill(events: pd.DataFrame, value: str, calendar: pd.DatetimeIndex, permnos: np.ndarray,
              max_days: int, date_col: str = "date") -> np.ndarray:
    """Latest event value per name carried forward for at most ``max_days`` calendar days."""
    vals = np.full((len(calendar), len(permnos)), np.nan)
    stamp = np.full((len(calendar), len(permnos)), np.datetime64("NaT"), dtype="datetime64[ns]")
    t = calendar.get_indexer(pd.to_datetime(events[date_col]))
    j = pd.Index(permnos).get_indexer(events["permno"].astype("int64"))
    ok = (t >= 0) & (j >= 0)
    vals[t[ok], j[ok]] = events[value].to_numpy(dtype=float)[ok]
    stamp[t[ok], j[ok]] = calendar.to_numpy().astype("datetime64[ns]")[t[ok]]
    vals = pd.DataFrame(vals).ffill().to_numpy()
    stamp_f = pd.DataFrame(stamp).ffill().to_numpy()
    age = (calendar.to_numpy().astype("datetime64[ns]")[:, None] - stamp_f) / np.timedelta64(1, "D")
    return np.where(age <= max_days, vals, np.nan)
