"""Holdout outside the US (one shot, after the freeze): apply the frozen US models to other markets.

For holding year Y the US model fitted for year Y scores that year's formation months (Dec Y-1 to
Nov Y). Features are ranked within country-month. Portfolios are monthly, rank-weighted within each
country and GICS sector (dollar- and sector-neutral, gross 2), on JKP ``ret_exc_lead1m`` in USD, with
flat one-way costs by size group. There is no optimizer: TAQ and Markit do not cover these markets.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alpha.data.jkp import CHARS
from alpha.panel import gics_sector, rank_transform
from alpha.protocol import Gate
from alpha.reference import rank_weighted
from alpha.train import make_folds, zscore_by_month

FLAT_COSTS = {"mega": 0.0010, "large": 0.0020, "small": 0.0040}


def load_fold_model(pred_dir: Path, year: int) -> Any:
    """The model a walk-forward fold saved for ``year`` (type chosen by file suffix)."""
    from alpha.models.gbm import LGBMModel
    from alpha.models.linear import EWThemes, RidgeModel
    from alpha.models.mlp import MLPModel

    loaders = {".npz": RidgeModel.load, ".txt": LGBMModel.load, ".pt": MLPModel.load, ".json": EWThemes.load}
    for path in sorted(Path(pred_dir).glob(f"model_{year}.*")):
        if path.suffix in loaders:
            return loaders[path.suffix](path.with_suffix(""))
    raise FileNotFoundError(f"no model_{year}.* in {pred_dir}")


def intl_panel(jkp_intl: pd.DataFrame, size_groups: Sequence[str]) -> pd.DataFrame:
    """Holdout rows (size groups only: local prices make a $5 filter meaningless) with ranked features."""
    rows = jkp_intl[jkp_intl["size_grp"].isin(size_groups)].reset_index(drop=True)
    key = rows["excntry"].astype(str) + "|" + pd.to_datetime(rows["eom"]).dt.strftime("%Y-%m")
    feats = rank_transform(rows[list(CHARS)].apply(pd.to_numeric, errors="coerce"), key)
    base = pd.DataFrame({"eom": pd.to_datetime(rows["eom"]), "excntry": rows["excntry"].astype(str),
                         "id": rows["id"].astype(str), "size_grp": rows["size_grp"].astype(str),
                         "sector": gics_sector(rows["gics"], pd.Series(np.nan, index=rows.index)).to_numpy(),
                         "me": pd.to_numeric(rows["me"], errors="coerce"),
                         "ret_exc_lead1m": pd.to_numeric(rows["ret_exc_lead1m"], errors="coerce")})
    return pd.concat([base, feats], axis=1)


def transfer_scores(panel: pd.DataFrame, pred_dir: Path, years: Iterable[int], gate: Gate) -> pd.DataFrame:
    """Scores from the frozen US model of each holding year, z-scored within country-month."""
    gate.check_countries(panel["excntry"].unique())
    frames = []
    for fold in make_folds(years):
        gate.check_year(fold.year)
        rows = panel[(panel["eom"] >= fold.test_start) & (panel["eom"] <= fold.test_end)]
        if rows.empty:
            continue
        model = load_fold_model(pred_dir, fold.year)
        raw = model.predict(rows[list(CHARS)].to_numpy(dtype="float32"))
        key = (rows["excntry"] + "|" + rows["eom"].dt.strftime("%Y-%m")).to_numpy()
        frames.append(pd.DataFrame({"eom": rows["eom"].to_numpy(), "excntry": rows["excntry"].to_numpy(),
                                    "id": rows["id"].to_numpy(), "score": zscore_by_month(raw, key)}))
    return pd.concat(frames, ignore_index=True)


def transfer_ensemble(panel: pd.DataFrame, pred_dirs: Sequence[Path], years: Iterable[int], gate: Gate) -> pd.DataFrame:
    """L4 abroad: the mean of the components' transferred z-scores, re-z-scored within country-month."""
    years = list(years)
    parts = [transfer_scores(panel, d, years, gate).set_index(["eom", "excntry", "id"])["score"] for d in pred_dirs]
    mean = pd.concat(parts, axis=1).mean(axis=1).reset_index(name="score")
    key = (mean["excntry"] + "|" + mean["eom"].dt.strftime("%Y-%m")).to_numpy()
    return mean.assign(score=zscore_by_month(mean["score"].to_numpy(), key))


def holdout_portfolio(scores: pd.DataFrame, panel: pd.DataFrame, flat_costs: Mapping[str, float]) -> pd.DataFrame:
    """Monthly gross and net returns of the rank-weighted, sector-neutral book in each country."""
    df = scores.merge(panel[["eom", "excntry", "id", "sector", "size_grp", "ret_exc_lead1m"]],
                      on=["eom", "excntry", "id"])
    out: list[dict[str, Any]] = []
    prev: dict[str, pd.Series] = {}
    for (country, eom), g in df.sort_values("eom").groupby(["excntry", "eom"], sort=True):
        g = g.set_index("id")
        w = rank_weighted(g["score"], g["sector"], pd.Series(1.0, index=g.index), gross=2.0, max_weight=0.05)
        last = prev.get(country, pd.Series(dtype="float64"))
        dw = w.sub(last.reindex(w.index.union(last.index)), fill_value=0.0).abs()
        size = g["size_grp"].reindex(dw.index).fillna("small")
        cost = float((dw * size.map(flat_costs).fillna(flat_costs["small"])).sum())
        gross = float((w * g["ret_exc_lead1m"].fillna(0.0)).sum())
        out.append({"month": eom, "excntry": country, "gross": gross, "net": gross - cost,
                    "turnover": float(dw.sum() / 2), "n": int((w.abs() > 0).sum())})
        prev[country] = w
    return pd.DataFrame(out)


def pooled(port: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight average across countries each month."""
    return port.groupby("month")[["gross", "net", "turnover"]].mean().reset_index()


def decile_spreads(scores: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Equal-weighted top-minus-bottom score decile next-month USD excess return, per country-month."""
    df = scores.merge(panel[["eom", "excntry", "id", "ret_exc_lead1m"]], on=["eom", "excntry", "id"])
    df = df.dropna(subset=["score", "ret_exc_lead1m"])
    df = df[df.groupby(["eom", "excntry"])["score"].transform("size") >= 10]
    df["decile"] = df.groupby(["eom", "excntry"])["score"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    legs = df[df["decile"].isin([0, 9])].groupby(["eom", "excntry", "decile"])["ret_exc_lead1m"].mean().unstack()
    return (legs[9] - legs[0]).rename("spread").reset_index()

