"""Daily market arrays (dates x PERMNOs) for the engine, the risk model and the optimizer.

ADV (20-day median dollar volume, NASDAQ volume divided per Gao and Ritter 2010 before 2004) and
volatility (20-day std) are lagged one day. Spreads and borrow
rates measured in month m apply from the first trading day of month m+1; where none exists yet the
small-cap defaults apply. ``terminal`` marks CRSP's delisting row (``dlydelflg = 'Y'``).
``half_spread`` carries the protocol cap; ``half_spread_uncapped`` keeps the floored, uncapped value for
the spread-cap stress.
"""
from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from alpha.costs import abdi_ranaldo, borrow_rate, half_spread, nasdaq_volume_divisor
from alpha.data.alt_pull import cusip_map
from alpha.protocol import Gate
from alpha.settings import CostCfg

log = logging.getLogger(__name__)

ARRAYS = ("ret", "adv_usd", "sigma", "half_spread", "borrow", "tradable", "terminal", "shortable")


@dataclass(frozen=True, eq=False)
class Market:
    """Wide daily arrays, all shaped (T, N)."""

    dates: pd.DatetimeIndex
    permnos: np.ndarray
    ret: np.ndarray
    adv_usd: np.ndarray
    sigma: np.ndarray
    half_spread: np.ndarray
    borrow: np.ndarray
    tradable: np.ndarray
    terminal: np.ndarray
    shortable: np.ndarray
    half_spread_uncapped: np.ndarray | None = None


def _monthly_to_daily(monthly: pd.DataFrame, dates: pd.DatetimeIndex, permnos: np.ndarray,
                      default: float) -> np.ndarray:
    """Values for month m (rows = month starts) applied to the trading days of month m+1."""
    lagged = monthly.copy()
    lagged.index = lagged.index + pd.offsets.MonthBegin(1)
    day_months = dates.to_period("M").to_timestamp()
    out = lagged.reindex(index=day_months, columns=permnos).to_numpy(dtype="float32")
    return np.where(np.isnan(out), np.float32(default), out)


def _size_by_month(panel: pd.DataFrame) -> pd.DataFrame:
    months = pd.to_datetime(panel["eom"]).dt.to_period("M").dt.to_timestamp()
    return pd.DataFrame({"month": months, "permno": panel["permno"].astype("int64"),
                         "size_grp": panel["size_grp"].astype(str)})


def exchange_mask(exch: pd.DataFrame, dates: pd.DatetimeIndex, permnos: np.ndarray, code: str) -> np.ndarray:
    """(T, N) True where the PERMNO's primary exchange on that day is ``code``."""
    mask = np.zeros((len(dates), len(permnos)), dtype=bool)
    col = {int(p): j for j, p in enumerate(permnos)}
    rows = exch[exch["primaryexch"].astype(str) == code]
    for permno, start, end in zip(rows["permno"].astype("int64"), pd.to_datetime(rows["start"]),
                                  pd.to_datetime(rows["end"]), strict=True):
        j = col.get(int(permno))
        if j is not None:
            mask[dates.searchsorted(start, "left"):dates.searchsorted(end, "right"), j] = True
    return mask


def build_market(root: Path, monthly: pd.DataFrame, gate: Gate, htb_fee: float, cost: CostCfg) -> Market:
    """Assemble the daily arrays from ``root/raw`` (CRSP, TAQ, Markit) and the monthly panel."""
    root = Path(root)
    crsp = gate.clip_daily(pd.read_parquet(root / "raw" / "crsp_daily.parquet"))
    crsp = crsp.drop_duplicates(["permno", "date"]).sort_values(["date", "permno"])
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(crsp["date"]).unique()))
    permnos = np.sort(crsp["permno"].astype("int64").unique())

    def wide(col: str) -> pd.DataFrame:
        return crsp.pivot(index="date", columns="permno", values=col).reindex(index=dates, columns=permnos)

    ret = wide("ret").astype("float64")
    prc = wide("prc").abs()
    exch = pd.read_parquet(root / "raw" / "crsp_exch.parquet")  # pull with stage=pull source=exch
    nasdaq = exchange_mask(exch, dates, permnos, "Q")
    divisor = np.where(nasdaq, nasdaq_volume_divisor(dates)[:, None], 1.0)
    dollar_vol = prc * (wide("vol") / divisor)
    tradable = (prc > 0) & (wide("vol") > 0)
    terminal = wide("dlydelflg").eq("Y")
    adv = dollar_vol.rolling(20, min_periods=5).median().shift(1)
    sigma = ret.rolling(20, min_periods=10).std().shift(1)

    month_of = dates.to_period("M").to_timestamp()
    quoted = (0.5 * (wide("ask") - wide("bid")) / ((wide("ask") + wide("bid")) / 2)).where(
        (wide("bid") > 0) & (wide("ask") > wide("bid")))
    ar2 = abdi_ranaldo(wide("high"), wide("low"), wide("close").abs())
    same_month = pd.Series(month_of, index=dates).shift(-1).eq(pd.Series(month_of, index=dates))
    ar2.loc[~same_month.to_numpy()] = np.nan  # only pairs of days inside the month
    quoted_m = quoted.groupby(month_of).mean()
    ar_m = np.sqrt(ar2.groupby(month_of).mean().clip(lower=0)) / 2.0

    def long(frame: pd.DataFrame, name: str) -> pd.Series:
        frame = frame.rename_axis(index="month", columns="permno")
        return frame.stack().rename(name)

    sizes = _size_by_month(monthly).set_index(["month", "permno"])["size_grp"]
    spread_parts = pd.concat([long(quoted_m, "quoted"), long(ar_m, "ar")], axis=1)
    taq_path = root / "raw" / "taq_monthly.parquet"
    if taq_path.exists():
        taq = pd.read_parquet(taq_path)
        taq = taq.assign(month=pd.to_datetime(taq["month"]), permno=taq["permno"].astype("int64"))
        spread_parts = spread_parts.join(taq.set_index(["month", "permno"])["eff_half_spread"], how="outer")
    else:
        spread_parts["eff_half_spread"] = np.nan
    spread_parts = spread_parts.join(sizes, how="left")
    hs = half_spread(spread_parts["eff_half_spread"], spread_parts["quoted"], spread_parts["ar"],
                     spread_parts["size_grp"], dataclasses.replace(cost, spread_cap_bps=float("inf")))
    uncapped = _monthly_to_daily(hs.unstack("permno"), dates, permnos, cost.default_half_spread_bps["small"] / 1e4)
    spread_daily = np.minimum(uncapped, np.float32(cost.spread_cap_bps / 1e4))

    markit_path = root / "raw" / "markit_monthly.parquet"
    fees = pd.Series(dtype="float64", index=pd.MultiIndex.from_arrays([[], []], names=["month", "permno"]))
    if markit_path.exists():
        mk = pd.read_parquet(markit_path).assign(month=lambda d: pd.to_datetime(d["month"]))
        mk = mk.merge(cusip_map(crsp), on=["month", "cusip8"], how="inner")
        fees = mk.drop_duplicates(["month", "permno"]).set_index(["month", "permno"])["fee"]
    borrow_parts = sizes.to_frame().join(fees.rename("fee"), how="outer")
    rate = borrow_rate(borrow_parts["fee"], borrow_parts["size_grp"], cost)
    borrow_daily = _monthly_to_daily(rate.unstack("permno"), dates, permnos, cost.default_borrow["small"])

    log.info("market: %d days x %d permnos", len(dates), len(permnos))
    return Market(dates=dates, permnos=permnos, ret=ret.to_numpy(), adv_usd=adv.to_numpy(dtype="float32"),
                  sigma=sigma.to_numpy(dtype="float32"), half_spread=spread_daily, borrow=borrow_daily,
                  tradable=tradable.to_numpy(dtype=bool), terminal=terminal.to_numpy(dtype=bool),
                  shortable=borrow_daily < htb_fee, half_spread_uncapped=uncapped)


def save_market(m: Market, path: Path) -> None:
    """Uncompressed ``.npz`` with the index arrays."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dates = m.dates.to_numpy().astype("datetime64[ns]")  # explicit unit: pandas 3 may hold microseconds
    arrays: dict[str, np.ndarray] = {"dates": dates, "permnos": m.permnos, **{k: getattr(m, k) for k in ARRAYS}}
    if m.half_spread_uncapped is not None:
        arrays["half_spread_uncapped"] = m.half_spread_uncapped
    np.savez(path, allow_pickle=False, **arrays)


def load_market(path: Path, gate: Gate) -> Market:
    """Load and drop days after the DEV window unless the gate is open."""
    with np.load(Path(path)) as z:
        dates = pd.DatetimeIndex(z["dates"].astype("datetime64[ns]"))
        keep = np.ones(len(dates), dtype=bool) if gate.is_open else np.asarray(dates <= gate.last_day)
        arrays = {k: z[k][keep] for k in ARRAYS}
        uncapped = z["half_spread_uncapped"][keep] if "half_spread_uncapped" in z.files else None
        return Market(dates=dates[keep], permnos=z["permnos"], **arrays, half_spread_uncapped=uncapped)


def htb_proxy(m: Market, panel: pd.DataFrame, until: str = "2002-05-01", quantile: float = 0.2,
              fee: float = 0.05) -> Market:
    """Stress variant: before Markit coverage, the bottom ``quantile`` of market cap is hard to borrow.

    Each month-end's smallest names cannot add short exposure and pay ``fee`` from the next trading day
    until the following month-end (D'Avolio 2002: small, illiquid names are the ones on special).
    """
    shortable, borrow = m.shortable.copy(), m.borrow.copy()
    col = {int(p): j for j, p in enumerate(m.permnos)}
    stop = pd.Timestamp(until)
    eoms = sorted(pd.to_datetime(panel["eom"]).unique())
    for k, eom in enumerate(eoms):
        if eom >= stop:
            break
        nxt = eoms[k + 1] if k + 1 < len(eoms) else stop
        rows = (m.dates > eom) & (m.dates <= min(nxt, stop - pd.Timedelta(days=1)))
        month = panel[pd.to_datetime(panel["eom"]) == eom]
        small = month[month["me"] <= month["me"].quantile(quantile)]["permno"].astype("int64")
        cols = [col[p] for p in small if p in col]
        if rows.any() and cols:
            idx = np.ix_(rows, cols)
            shortable[idx], borrow[idx] = False, np.float32(fee)
    return dataclasses.replace(m, shortable=shortable, borrow=borrow)
