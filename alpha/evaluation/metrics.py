"""Performance metrics (from the BD take-home ``summarize_performance``) and predictive metrics."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from entropy.evaluation import newey_west_t, sharpe_se

ANN = 252.0
COST_KEYS = ("comm", "sec_fee", "spread", "impact", "borrow", "financing", "total_cost")


def _sharpe(x: np.ndarray) -> float:
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    return float(np.mean(x) / sd * np.sqrt(ANN)) if sd > 1e-12 else 0.0


def summarize(daily: pd.DataFrame) -> dict[str, Any]:
    """Net and gross risk/return, drawdown, inference and annualized cost decomposition."""
    if daily.empty:
        return {}
    net, gross = daily["net_ret"].to_numpy(dtype=float), daily["gross_ret"].to_numpy(dtype=float)
    n = len(net)
    nav = np.cumprod(1.0 + net)
    dd = nav / np.maximum.accumulate(nav) - 1.0
    dates = pd.to_datetime(daily["date"])
    monthly = (1.0 + pd.Series(net, index=dates)).resample("ME").prod() - 1.0
    down = net[net < 0]
    out: dict[str, Any] = {
        "n_days": n, "start_date": str(dates.iloc[0].date()), "end_date": str(dates.iloc[-1].date()),
        "net_sharpe": _sharpe(net), "gross_sharpe": _sharpe(gross),
        "sharpe_se": sharpe_se(pd.Series(net)) if n > 2 else float("nan"),
        "nw_t_daily": newey_west_t(net, 5) if n > 20 else float("nan"),
        "nw_t_monthly": newey_west_t(monthly.to_numpy(), 3) if len(monthly) > 6 else float("nan"),
        "ann_net_return": float(net.mean() * ANN), "ann_gross_return": float(gross.mean() * ANN),
        "cagr_net": float(nav[-1] ** (ANN / n) - 1.0) if nav[-1] > 0 else -1.0,
        "ann_vol": float(np.std(net, ddof=1) * np.sqrt(ANN)) if n > 1 else 0.0,
        "max_drawdown": float(dd.min()),
        "sortino": float(net.mean() / np.sqrt(np.mean(down ** 2)) * np.sqrt(ANN)) if len(down) else 0.0,
        "hit_rate_daily": float(np.mean(net > 0)), "worst_month": float(monthly.min()),
        "skew": float(stats.skew(net)) if n > 2 else 0.0,
        "kurt": float(stats.kurtosis(net, fisher=False)) if n > 3 else 3.0,
        "ann_long_ret": float(daily["long_ret"].mean() * ANN), "ann_short_ret": float(daily["short_ret"].mean() * ANN),
        "ann_turnover": float(daily["turnover"].mean() * ANN),
        "avg_gross_exposure": float(daily["gross_exposure"].mean()),
        "avg_net_exposure": float(daily["net_exposure"].mean()),
        "avg_n_long": float(daily["n_long"].mean()), "avg_n_short": float(daily["n_short"].mean()),
    }
    out["calmar"] = out["cagr_net"] / abs(out["max_drawdown"]) if out["max_drawdown"] < -1e-9 else 0.0
    for key in COST_KEYS:
        out[f"{key}_bps_ann"] = float(daily[key].mean() * ANN * 1e4)
    return out


def yearly(daily: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar year."""
    years = pd.to_datetime(daily["date"]).dt.year
    rows = []
    for year, grp in daily.groupby(years):
        s = summarize(grp)
        rows.append({"year": int(year), "net_ret_pct": s["ann_net_return"] * 100,
                     "gross_ret_pct": s["ann_gross_return"] * 100, "vol_pct": s["ann_vol"] * 100,
                     "net_sharpe": s["net_sharpe"], "max_dd_pct": s["max_drawdown"] * 100,
                     "turnover_x": s["ann_turnover"], "cost_bps": s["total_cost_bps_ann"]})
    return pd.DataFrame(rows)


def _ic(df: pd.DataFrame, target_col: str) -> pd.Series:
    ranked = df.groupby("eom")[["score", target_col]].rank()
    ranked["eom"] = df["eom"].to_numpy()
    return ranked.groupby("eom").apply(lambda g: g["score"].corr(g[target_col]))


def predictive(preds: pd.DataFrame, panel: pd.DataFrame, target_col: str) -> dict[str, Any]:
    """Monthly rank IC, ICIR, out-of-sample R^2 against zero (needs raw predictions), IC by size."""
    df = preds.merge(panel[["eom", "permno", target_col, "size_grp"]], on=["eom", "permno"])
    df = df.dropna(subset=[target_col])
    ic = _ic(df, target_col)
    r2 = float("nan")
    if "raw" in df:
        y = df[target_col].to_numpy(dtype=float)
        r2 = float(1.0 - np.sum((y - df["raw"].to_numpy(dtype=float)) ** 2) / np.sum(y ** 2))
    by_size = {str(g): float(_ic(sub, target_col).mean()) for g, sub in df.groupby("size_grp")}
    return {"ic_mean": float(ic.mean()), "icir": float(ic.mean() / ic.std(ddof=1)) if len(ic) > 1 else 0.0,
            "r2_oos": r2, "ic_by_size": by_size, "n_months": int(len(ic))}
