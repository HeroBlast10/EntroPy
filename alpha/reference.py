"""Reference portfolios reported beside the optimizer: a neutral rank-weighted book and the
academic top-minus-bottom decile spreads (EW and VW) used by Gu, Kelly & Xiu (2020)."""
from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import pandas as pd


def _project(w: np.ndarray, c: np.ndarray, pinv: np.ndarray) -> np.ndarray:
    return w - c.T @ (pinv @ (c @ w))


def rank_weighted(scores: pd.Series, sectors: pd.Series, beta: pd.Series, gross: float = 2.0,
                  max_weight: float = 0.015) -> pd.Series:
    """Sector-demeaned score ranks with dollar, sector and beta exposure projected out, scaled to
    ``gross`` (never above ``max_weight`` per name). Names without a score get zero."""
    out = pd.Series(0.0, index=scores.index, dtype="float64")
    active = scores.notna()
    if active.sum() < 20:
        return out
    df = pd.DataFrame({"s": scores[active], "sec": sectors[active].fillna(-1),
                       "beta": beta[active].fillna(1.0)})
    rank = df.groupby("sec")["s"].rank(pct=True)
    w = (rank - rank.groupby(df["sec"]).transform("mean")).to_numpy()
    c = np.vstack([pd.get_dummies(df["sec"], dtype="float64").to_numpy().T, df["beta"].to_numpy()[None, :]])
    pinv = np.linalg.pinv(c @ c.T)
    w = _project(w, c, pinv)
    for _ in range(3):
        scale = gross / max(np.abs(w).sum(), 1e-12)
        w = _project(np.clip(w * scale, -max_weight, max_weight), c, pinv)
    g = np.abs(w).sum()
    if g > 1e-12:
        w *= min(gross / g, max_weight / max(np.abs(w).max(), 1e-12))
    out[active] = w
    return out


def decile_spread(preds: pd.DataFrame, panel: pd.DataFrame, weighting: Literal["ew", "vw"]) -> pd.Series:
    """Monthly top-decile minus bottom-decile next-month excess return, by formation month."""
    df = preds[["eom", "permno", "score"]].merge(
        panel[["eom", "permno", "ret_exc_lead1m", "me"]], on=["eom", "permno"]).dropna(subset=["ret_exc_lead1m"])
    df["decile"] = df.groupby("eom")["score"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    ends = df[df["decile"].isin([0, 9])].copy()
    ends["wt"] = 1.0 if weighting == "ew" else ends["me"].clip(lower=0).fillna(0)
    ends["wr"] = ends["wt"] * ends["ret_exc_lead1m"]
    agg = ends.groupby(["eom", "decile"])[["wr", "wt"]].sum()
    leg = (agg["wr"] / agg["wt"]).unstack("decile")
    return (leg[9] - leg[0]).rename(f"decile_{weighting}")


def shrunk_beta(raw_beta: pd.Series) -> pd.Series:
    """BD's Vasicek-style shrink of JKP ``beta_60m``: 0.67 raw + 0.33, missing at 1."""
    return (0.67 * raw_beta + 0.33).fillna(1.0)


def make_reference_rebalancer(preds: pd.DataFrame, panel: pd.DataFrame,
                              day_to_eom: dict[pd.Timestamp, pd.Timestamp], gross: float = 2.0,
                              max_weight: float = 0.015) -> Callable[[pd.Timestamp, pd.Series], pd.Series]:
    """Rebalancer for the engine: rank-weighted, sector- and beta-neutral book from cached scores."""
    scores = {e: g.set_index("permno")["score"] for e, g in preds.groupby("eom")}
    rows = {e: g.set_index("permno") for e, g in panel.groupby("eom")}

    def rebalance(day: pd.Timestamp, current: pd.Series) -> pd.Series:
        eom = day_to_eom[day]
        if eom not in scores or eom not in rows:
            return pd.Series(0.0, index=current.index)
        info = rows[eom]
        if "in_trading" in info:
            info = info[info["in_trading"].astype(bool)]
        s = scores[eom].reindex(info.index)
        return rank_weighted(s, info["sector"], shrunk_beta(info["raw_beta_60m"]), gross, max_weight)

    return rebalance
