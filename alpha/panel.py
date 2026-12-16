"""Monthly modelling panel: point-in-time universe, ranked JKP features, targets, sectors.

One row per (eom, permno) for universe rows only. Features are ranked within each month among
universe stocks to [-1, 1] with missing values at 0 (the cross-sectional median), as in
Gu, Kelly & Xiu (2020). Raw values of the risk-model style characteristics are kept as ``raw_*``.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from alpha.data.jkp import CHARS
from alpha.data.store import DATA_ROOT
from alpha.protocol import Gate
from alpha.settings import UniverseCfg

log = logging.getLogger(__name__)

PANEL_PATH = DATA_ROOT / "panel" / "monthly.parquet"
STYLE_RAW = ("beta_60m", "market_equity", "be_me", "ret_12_1", "ret_1_0", "rvol_21d", "turnover_126d",
             "gp_at", "at_gr1", "debt_me")
ID_COLS = ("eom", "permno", "id", "gvkey", "me", "size_grp", "sector", "ff49", "ret_exc_lead1m")

# Fama-French 49 industries -> GICS sectors, the last-resort sector before GICS history exists (about 1999).
FF49_TO_GICS = {1: 30, 2: 30, 3: 30, 4: 30, 5: 30, 6: 25, 7: 25, 8: 50, 9: 30, 10: 25, 11: 35, 12: 35, 13: 35,
                14: 15, 15: 15, 16: 25, 17: 15, 18: 20, 19: 15, 20: 20, 21: 20, 22: 20, 23: 25, 24: 20, 25: 20,
                26: 20, 27: 15, 28: 15, 29: 10, 30: 10, 31: 55, 32: 50, 33: 25, 34: 20, 35: 45, 36: 45, 37: 45,
                38: 45, 39: 15, 40: 15, 41: 20, 42: 20, 43: 25, 44: 25, 45: 40, 46: 40, 47: 60, 48: 40, 49: 20}


def gics_sector(gics: pd.Series, fallback: pd.Series, ff49: pd.Series | None = None) -> pd.Series:
    """Two-digit GICS sector from JKP ``gics``, else Compustat history, else FF49 mapped, else -1 (int8)."""
    g = pd.to_numeric(gics, errors="coerce").where(lambda s: s > 0)
    digits = np.floor(np.log10(g))
    sector = np.floor(g / 10 ** (digits - 1))
    sector = sector.fillna(pd.to_numeric(fallback, errors="coerce").reset_index(drop=True).set_axis(g.index))
    if ff49 is not None:
        mapped = pd.to_numeric(ff49, errors="coerce").reset_index(drop=True).set_axis(g.index).map(FF49_TO_GICS)
        sector = sector.fillna(mapped)
    return sector.fillna(-1).astype("int8")


def gics_fallback(jkp: pd.DataFrame, gics_hist: pd.DataFrame) -> pd.Series:
    """Compustat GICS sector valid at each row's eom (matched on gvkey), aligned to ``jkp.index``."""
    left = jkp[["gvkey", "eom"]].reset_index()
    hist = gics_hist.dropna(subset=["gvkey", "gsector"])
    m = left.merge(hist, on="gvkey", how="inner")
    end = m["indthru"].fillna(pd.Timestamp.max)
    m = m[(m["indfrom"] <= m["eom"]) & (m["eom"] <= end)].drop_duplicates("index", keep="last")
    return pd.to_numeric(m.set_index("index")["gsector"], errors="coerce").reindex(jkp.index)


def model_universe(jkp: pd.DataFrame, cfg: UniverseCfg) -> pd.Series:
    """Rows used for fitting and ranking: CRSP-linked, size group and price, all at eom t."""
    has_permno = jkp["permno"].notna() if "permno" in jkp else pd.Series(True, index=jkp.index)
    return (has_permno & jkp["size_grp"].isin(cfg.size_groups)
            & (pd.to_numeric(jkp["prc"], errors="coerce").abs() >= cfg.min_price))


def build_universe(jkp: pd.DataFrame, cfg: UniverseCfg) -> pd.Series:
    """Trading universe, decided with time-t data only: the model universe plus the dollar-volume floor."""
    return model_universe(jkp, cfg) & (pd.to_numeric(jkp["dolvol_126d"], errors="coerce") >= cfg.min_dolvol_usd)


def rank_transform(df: pd.DataFrame, by: pd.Series) -> pd.DataFrame:
    """Within-group ranks mapped to [-1, 1]; missing values (and single-name groups) become 0."""
    keys = by.to_numpy()
    ranks = df.groupby(keys).rank(method="average")
    counts = df.notna().groupby(keys).transform("sum")
    out = 2.0 * (ranks - 1.0) / (counts - 1.0).where(counts > 1) - 1.0
    return out.where(counts > 1, 0.0).fillna(0.0).astype("float32")


def make_target(raw: pd.Series, eom: pd.Series, kind: Literal["demeaned", "rank_gauss"]) -> pd.Series:
    """Training target from next-month excess returns (NaN stays NaN)."""
    raw = pd.to_numeric(raw, errors="coerce").reset_index(drop=True)
    keys = pd.Series(pd.to_datetime(eom).to_numpy())
    grouped = raw.groupby(keys)
    if kind == "demeaned":
        lo, hi = grouped.transform(lambda s: s.quantile(0.01)), grouped.transform(lambda s: s.quantile(0.99))
        clipped = raw.clip(lower=lo, upper=hi)
        return clipped - clipped.groupby(keys).transform("mean")
    if kind == "rank_gauss":
        rank = grouped.rank(method="average")
        n = grouped.transform("count")
        return pd.Series(stats.norm.ppf(rank / (n + 1.0)), index=raw.index)
    raise ValueError(f"unknown target kind {kind!r}")


def build_monthly_panel(jkp: pd.DataFrame, cfg: UniverseCfg, gics_hist: pd.DataFrame | None = None) -> pd.DataFrame:
    """Model-universe rows (``in_trading`` flags the trading universe) with ranked features, both targets,
    sector and raw style characteristics."""
    jkp = jkp.reset_index(drop=True)
    fallback = gics_fallback(jkp, gics_hist) if gics_hist is not None else pd.Series(np.nan, index=jkp.index)
    sector = gics_sector(jkp["gics"], fallback, jkp.get("ff49"))
    keep = model_universe(jkp, cfg).to_numpy()
    trading = build_universe(jkp, cfg).to_numpy()[keep]
    rows = jkp.loc[keep].reset_index(drop=True)
    out = pd.DataFrame({
        "eom": pd.to_datetime(rows["eom"]), "permno": rows["permno"].astype("int64"),
        "id": rows["id"].astype(str), "gvkey": rows["gvkey"].astype(str),
        "me": pd.to_numeric(rows["me"], errors="coerce"), "size_grp": rows["size_grp"].astype(str),
        "sector": sector.loc[keep].to_numpy(), "ff49": pd.to_numeric(rows["ff49"], errors="coerce"),
        "ret_exc_lead1m": pd.to_numeric(rows["ret_exc_lead1m"], errors="coerce"), "in_trading": trading,
    })
    out["target_demeaned"] = make_target(out["ret_exc_lead1m"], out["eom"], "demeaned").to_numpy()
    out["target_rank_gauss"] = make_target(out["ret_exc_lead1m"], out["eom"], "rank_gauss").to_numpy()
    feats = rank_transform(rows[list(CHARS)].apply(pd.to_numeric, errors="coerce"), out["eom"])
    raw = rows[list(STYLE_RAW)].apply(pd.to_numeric, errors="coerce").astype("float32").add_prefix("raw_")
    panel = pd.concat([out, feats, raw], axis=1)
    return panel.sort_values(["eom", "permno"]).reset_index(drop=True)


def load_monthly(gate: Gate, path: Path = PANEL_PATH) -> pd.DataFrame:
    """The panel with formation months past the DEV window removed unless the gate is open."""
    return gate.clip_monthly(pd.read_parquet(path)).reset_index(drop=True)
