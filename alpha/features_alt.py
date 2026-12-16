"""Alternative-data families borrowed from the owner's BD take-home (v1 preregistered definitions).

Only the analyst, options and short-lending families are used; BD's technical and fundamental
families overlap JKP characteristics and are dropped (plan-level decision). Signals are built on
daily arrays and sampled at month-end signal days. Markit arrives as month-end snapshots, so
``short_util_chg_20d`` is the change against the previous month's snapshot (about 21 sessions).
"""
from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alpha.alt_events import asof_fill, ibes_available, link_events, rolling_mean, rolling_sum, to_wide
from alpha.protocol import Gate, config_hash

ALT_SIGNALS: tuple[tuple[str, str, int], ...] = (
    ("rev_breadth_20d", "analyst", 1),
    ("rev_breadth_60d", "analyst", 1),
    ("rev_mag_20d", "analyst", 1),
    ("sue_ibes", "analyst", 1),
    ("ear_3d", "analyst", 1),
    ("rec_chg_60d", "analyst", 1),
    ("iv_pc_spread", "options", 1),
    ("iv_skew", "options", -1),
    ("iv_rv_spread", "options", -1),
    ("iv_skew_chg_20d", "options", -1),
    ("short_util", "short_lending", -1),
    ("short_fee", "short_lending", -1),
    ("short_util_chg_20d", "short_lending", -1),
    ("short_sir", "short_lending", -1),
)
FAMILIES: tuple[str, ...] = ("analyst", "options", "short_lending")


def _at(arr: np.ndarray, calendar: pd.DatetimeIndex, permnos: np.ndarray, dates: pd.Series,
        ids: pd.Series, shift: int = 0) -> np.ndarray:
    t = calendar.get_indexer(pd.to_datetime(dates)) - shift
    j = pd.Index(permnos).get_indexer(ids.astype("int64"))
    ok = (t >= 0) & (j >= 0)
    out = np.full(len(t), np.nan)
    out[ok] = arr[t[ok], j[ok]]
    return out


def _linked(df: pd.DataFrame, link: pd.DataFrame, calendar: pd.DatetimeIndex, cur: str) -> pd.DataFrame:
    df = df[df[cur].fillna("USD").astype(str).eq("USD")].copy()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["date"] = ibes_available(df, calendar)
    return link_events(df.dropna(subset=["ticker", "date", "value"]), link, "ticker", "date")


def revision_counts(detu: pd.DataFrame, link: pd.DataFrame, calendar: pd.DatetimeIndex, permnos: np.ndarray,
                    split_index: np.ndarray, price: np.ndarray) -> dict[str, np.ndarray]:
    """Daily up/down/total FY1+FQ1 estimate revisions and summed magnitude/price (split-adjusted)."""
    det = _linked(detu[detu["fpi"].astype(str).isin(["1", "6"])], link, calendar, "curr")
    det["sidx"] = _at(split_index, calendar, permnos, det["date"], det["permno"])
    det["prev_price"] = _at(price, calendar, permnos, det["date"], det["permno"], shift=1)
    det = det.sort_values(["permno", "fpi", "fpedats", "analys", "date"]).drop_duplicates(
        ["permno", "fpi", "fpedats", "analys", "date"], keep="last")
    grp = det.groupby(["permno", "fpi", "fpedats", "analys"], sort=False)
    rev = det["value"] - grp["value"].shift(1) * (grp["sidx"].shift(1) / det["sidx"].where(det["sidx"] > 0))
    det = det.assign(n_up=(rev > 1e-6).astype(float), n_dn=(rev < -1e-6).astype(float), n_est=1.0,
                     mag=(rev / det["prev_price"].where(det["prev_price"] > 1.0)).clip(-0.1, 0.1).fillna(0.0))
    return {k: to_wide(det, k, calendar, permnos) for k in ("n_up", "n_dn", "n_est", "mag")}


def sue_events(detu: pd.DataFrame, actu: pd.DataFrame, link: pd.DataFrame, calendar: pd.DatetimeIndex,
               permnos: np.ndarray, split_index: np.ndarray, price: np.ndarray) -> pd.DataFrame:
    """Standardized surprise per announcement from each analyst's latest FQ1 estimate in the prior 90 days."""
    act = _linked(actu, link, calendar, "curr_act").sort_values(["permno", "pends", "date"])
    act = act.drop_duplicates(["permno", "pends"], keep="first")
    act["sidx"] = _at(split_index, calendar, permnos, act["date"], act["permno"])
    act["prev_price"] = _at(price, calendar, permnos, act["date"], act["permno"], shift=1)
    est = _linked(detu[detu["fpi"].astype(str) == "6"], link, calendar, "curr")
    est["est_sidx"] = _at(split_index, calendar, permnos, est["date"], est["permno"])
    est = est[["permno", "fpedats", "analys", "date", "value", "est_sidx"]].rename(
        columns={"fpedats": "pends", "date": "est_date", "value": "est"})
    m = act[["permno", "pends", "date", "value", "sidx", "prev_price"]].merge(
        est[["permno", "pends", "analys", "est_date", "est", "est_sidx"]], on=["permno", "pends"])
    m = m[(m["est_date"] < m["date"]) & ((m["date"] - m["est_date"]).dt.days <= 90)]
    m = m.sort_values("est_date").drop_duplicates(["permno", "pends", "analys"], keep="last")
    m["est_adj"] = m["est"] * (m["est_sidx"] / m["sidx"].where(m["sidx"] > 0))
    c = m.groupby(["permno", "pends", "date"], as_index=False).agg(
        actual=("value", "first"), prev_price=("prev_price", "first"), mean=("est_adj", "mean"),
        std=("est_adj", "std"), n=("est_adj", "count"))
    c = c[c["n"] >= 2]
    denom = np.maximum(c["std"].fillna(0.0), 0.005 * c["prev_price"].fillna(20.0).clip(lower=5.0))
    c["sue"] = ((c["actual"] - c["mean"]) / denom).clip(-10, 10)
    return c.sort_values("date").drop_duplicates(["permno", "date"], keep="last")[["permno", "date", "sue"]]


def analyst_signals(raw: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex, permnos: np.ndarray,
                    split_index: np.ndarray, price: np.ndarray, exret: np.ndarray) -> dict[str, np.ndarray]:
    """Revision breadth (20/60 d), magnitude, SUE, 3-day announcement return, recommendation changes."""
    link = raw["ibes_link"]
    n = revision_counts(raw["ibes_detu"], link, calendar, permnos, split_index, price)
    act90 = rolling_sum(n["n_est"], 90)
    covered, denom = act90 >= 3, np.maximum(act90, 3.0)
    out = {"rev_breadth_20d": np.where(covered, (rolling_sum(n["n_up"], 20) - rolling_sum(n["n_dn"], 20)) / denom, np.nan),
           "rev_breadth_60d": np.where(covered, (rolling_sum(n["n_up"], 60) - rolling_sum(n["n_dn"], 60)) / denom, np.nan),
           "rev_mag_20d": np.where(covered, rolling_sum(n["mag"], 20) / denom, np.nan)}
    sue = sue_events(raw["ibes_detu"], raw["ibes_actu"], link, calendar, permnos, split_index, price)
    out["sue_ibes"] = asof_fill(sue, "sue", calendar, permnos, 90)
    ear3 = rolling_sum(np.nan_to_num(exret), 3)
    pos = calendar.get_indexer(sue["date"]) + 1
    ear = sue.assign(date=[calendar[p] if 0 < p < len(calendar) else pd.NaT for p in pos]).dropna(subset=["date"])
    ear["ear"] = _at(ear3, calendar, permnos, ear["date"], ear["permno"])
    out["ear_3d"] = asof_fill(ear, "ear", calendar, permnos, 90)
    rec = raw["ibes_recddet"].copy()
    rec["ireccd"] = pd.to_numeric(rec["ireccd"], errors="coerce")
    rec["who"] = pd.to_numeric(rec["amaskcd"], errors="coerce").fillna(pd.to_numeric(rec["emaskcd"], errors="coerce"))
    rec["date"] = ibes_available(rec, calendar)
    rec = link_events(rec.dropna(subset=["ticker", "date", "who", "ireccd"]), link, "ticker", "date")
    rec = rec.sort_values(["permno", "who", "date"]).drop_duplicates(["permno", "who", "date"], keep="last")
    delta = -(rec["ireccd"] - rec.groupby(["permno", "who"], sort=False)["ireccd"].shift(1))
    rec = rec.assign(up=(delta > 0).astype(float), dn=(delta < 0).astype(float), cnt=1.0)
    u, d, c = (rolling_sum(to_wide(rec, k, calendar, permnos), w) for k, w in (("up", 60), ("dn", 60), ("cnt", 180)))
    out["rec_chg_60d"] = np.where(c >= 2, (u - d) / np.maximum(c, 3.0), np.nan)
    return out


def option_signals(surface: pd.DataFrame, link: pd.DataFrame, calendar: pd.DatetimeIndex, permnos: np.ndarray,
                   sigma: np.ndarray) -> dict[str, np.ndarray]:
    """30-day implied-volatility spreads, 5-day smoothed (expire once fewer than 2 of 5 days exist)."""
    opt = surface.assign(date=pd.to_datetime(surface["date"]), secid=pd.to_numeric(surface["secid"], errors="coerce"))
    for c in ("put25", "put50", "call50", "call25"):
        opt[c] = pd.to_numeric(opt[c], errors="coerce").where(lambda s: (s > 0.02) & (s < 3.0))
    opt = link_events(opt.dropna(subset=["secid"]).astype({"secid": "int64"}), link, "secid", "date")
    opt = opt.groupby(["permno", "date"], as_index=False)[["put25", "put50", "call50", "call25"]].mean()

    def wide(col: str) -> np.ndarray:
        frame = opt.pivot(index="date", columns="permno", values=col)
        return frame.reindex(index=calendar, columns=permnos).to_numpy(dtype=float)

    p25, p50, c50 = wide("put25"), wide("put50"), wide("call50")
    skew = rolling_mean(p25 - c50, 5, 2)
    skew_lag = np.vstack([np.full((20, skew.shape[1]), np.nan), skew[:-20]])
    return {"iv_pc_spread": rolling_mean(c50 - p50, 5, 2), "iv_skew": skew,
            "iv_rv_spread": rolling_mean(0.5 * (c50 + p50) - sigma * np.sqrt(252.0), 5, 2),
            "iv_skew_chg_20d": skew - skew_lag}


def lending_signals(markit: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Month-end utilisation, fee, short-interest ratio, and the month-over-month utilisation change."""
    mk = markit.merge(panel[["eom", "permno", "me"]].assign(month=lambda d: d["eom"].dt.to_period("M").dt.to_timestamp()),
                      on=["month", "permno"], how="inner").sort_values(["permno", "month"])
    util = np.log1p(mk["utilisation"].clip(0.0, 100.0))
    out = pd.DataFrame({"eom": mk["eom"], "permno": mk["permno"], "short_util": util,
                        "short_fee": np.log(mk["fee"].clip(0.0005, 1.0)),
                        "short_sir": np.log1p((mk["shortloanvalue"] / (mk["me"] * 1e6).where(mk["me"] > 0)).clip(0.0, 1.0))})
    prev = out.groupby("permno")["short_util"].shift(1)
    gap = mk.groupby("permno")["month"].diff().dt.days
    out["short_util_chg_20d"] = (out["short_util"] - prev).where(gap <= 31)
    return out


def family_composites(alt: pd.DataFrame) -> pd.DataFrame:
    """Sign-aligned within-month percentile ranks averaged within each family (NaN if no member)."""
    out = alt[["eom", "permno"]].copy()
    for fam in FAMILIES:
        cols = [(n, s) for n, f, s in ALT_SIGNALS if f == fam and n in alt]
        ranks = [(s * alt[n]).groupby(alt["eom"]).rank(pct=True) for n, s in cols]
        out[fam] = pd.concat(ranks, axis=1).mean(axis=1) if ranks else np.nan
    return out


def overlay(core_dir: Path, alt: pd.DataFrame, w: float, years: Iterable[int], gate: Gate, out_root: Path) -> Path:
    """L5: z(core) + w * z(mean of available family composites), re-z-scored; IC copied from the core."""
    comp = family_composites(alt)
    comp["alt"] = comp[list(FAMILIES)].mean(axis=1)
    out = Path(out_root) / f"L5-{config_hash({'core': Path(core_dir).name, 'w': w})}"
    out.mkdir(parents=True, exist_ok=True)

    def z(s: pd.Series, by: pd.Series) -> pd.Series:
        g = s.groupby(by)
        return ((s - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).fillna(0.0)

    for year in years:
        gate.check_year(year)
        core = pd.read_parquet(Path(core_dir) / f"{year}.parquet")
        df = core.merge(comp[["eom", "permno", "alt"]], on=["eom", "permno"], how="left")
        a = z(df["alt"], df["eom"]).where(df["alt"].notna(), 0.0)
        score = z(z(df["score"], df["eom"]) + w * a, df["eom"]).clip(-3, 3)
        df[["eom", "permno"]].assign(score=score.to_numpy()).to_parquet(out / f"{year}.parquet", index=False)
        meta = json.loads((Path(core_dir) / f"{year}.json").read_text(encoding="utf-8"))
        (out / f"{year}.json").write_text(json.dumps({"params": {"w": w, "core": Path(core_dir).name},
                                                      "valid_ic": meta["valid_ic"]}), encoding="utf-8")
    return out


ALT_FIRST_DAY = pd.Timestamp("2001-06-01")


def build_alt_monthly(root: Path, market: Any, panel: pd.DataFrame, gate: Gate) -> pd.DataFrame:
    """All 14 signals for every panel row, sampled at each formation month's signal day."""
    from alpha.backtest import signal_map
    from alpha.data.alt_pull import cusip_map

    raw = Path(root) / "raw"
    keep_days = market.dates >= ALT_FIRST_DAY
    calendar = market.dates[keep_days]
    panel = panel[panel["eom"] >= calendar.min()]
    permnos = np.intersect1d(market.permnos, panel["permno"].unique())
    cols = pd.Index(market.permnos).get_indexer(permnos)
    sigma = market.sigma[keep_days][:, cols].astype(float)
    crsp = gate.clip_daily(pd.read_parquet(raw / "crsp_daily.parquet", columns=["permno", "date", "prc", "facprc", "cusip"]))
    crsp = crsp[crsp["permno"].isin(permnos)]
    price = crsp.pivot_table(index="date", columns="permno", values="prc").abs().reindex(index=calendar, columns=permnos)
    fac = crsp.pivot_table(index="date", columns="permno", values="facprc").reindex(index=calendar, columns=permnos)
    split = fac.where(fac > 0).fillna(1.0).cumprod().to_numpy()
    ff = pd.read_parquet(raw / "ff_daily.parquet")
    mkt = (ff.set_index(pd.to_datetime(ff["date"]))[["mktrf", "rf"]].sum(axis=1)).reindex(calendar).fillna(0.0)
    exret = market.ret[keep_days][:, cols] - mkt.to_numpy()[:, None]
    ibes = {n: pd.read_parquet(raw / f"{n}.parquet") for n in ("ibes_link", "ibes_detu", "ibes_actu", "ibes_recddet")}
    arrays = analyst_signals(ibes, calendar, permnos, split, price.ffill().to_numpy(), exret)
    arrays |= option_signals(pd.read_parquet(raw / "optionm_surface.parquet"),
                             pd.read_parquet(raw / "optionm_link.parquet"), calendar, permnos, sigma)
    days = signal_map(calendar, panel["eom"].unique())
    rows = panel[panel["eom"].isin(days)][["eom", "permno"]].reset_index(drop=True)
    sig_day = rows["eom"].map(days)
    out = rows.copy()
    for name, arr in arrays.items():
        out[name] = _at(arr, calendar, permnos, sig_day, rows["permno"])
    markit = pd.read_parquet(raw / "markit_monthly.parquet").assign(month=lambda d: pd.to_datetime(d["month"]))
    markit = markit.merge(cusip_map(crsp), on=["month", "cusip8"], how="inner")
    out = out.merge(lending_signals(markit, panel), on=["eom", "permno"], how="left")
    return out.sort_values(["eom", "permno"]).reset_index(drop=True)
