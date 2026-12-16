"""Return attribution: FF5 + momentum, JKP theme long-short returns, realized and Dimson beta."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from alpha.models.base import monthly_ic_matrix
from alpha.protocol import Gate
from entropy.evaluation import attribution

FF_COLS = ("mktrf", "smb", "hml", "rmw", "cma", "umd")
SIGN_UNTIL = pd.Timestamp("1994-11-30")  # theme signs come from pre-DEV history only


def ff_attribution(daily_net: pd.Series, ff_daily: pd.DataFrame) -> dict[str, float]:
    """Annualized alpha and loadings on FF5 + UMD with Newey-West errors."""
    ff = ff_daily.set_index(pd.to_datetime(ff_daily["date"]))[list(FF_COLS)]
    return attribution(pd.Series(daily_net).rename("y"), ff)


def realized_beta(daily_net: pd.Series, mkt: pd.Series) -> dict[str, float]:
    """Contemporaneous beta and Dimson beta (lags -1, 0, +1 summed) with a Newey-West t-stat."""
    df = pd.concat([pd.Series(daily_net).rename("y"), pd.Series(mkt).rename("m")], axis=1).dropna()
    simple = sm.OLS(df["y"], sm.add_constant(df["m"])).fit()
    lagged = pd.DataFrame({"lag": df["m"].shift(1), "now": df["m"], "lead": df["m"].shift(-1)})
    data = pd.concat([df["y"], lagged], axis=1).dropna()
    fit = sm.OLS(data["y"], sm.add_constant(data[["lag", "now", "lead"]])).fit(cov_type="HAC",
                                                                                 cov_kwds={"maxlags": 5})
    c = np.array([0.0, 1.0, 1.0, 1.0])
    total = float(c @ fit.params.to_numpy())
    se = float(np.sqrt(c @ fit.cov_params().to_numpy() @ c))
    return {"beta_daily": float(simple.params["m"]), "beta_dimson": total, "beta_dimson_t": total / se}


def theme_returns(panel: pd.DataFrame, themes: Mapping[str, Sequence[str]], gate: Gate) -> pd.DataFrame:
    """Monthly EW top-minus-bottom tercile next-month excess return of each theme composite.

    Member signs come from their mean IC on formation months up to 1994-11 (+1 if none), so the
    factor definitions use no DEV or TEST information. Indexed by formation month.
    """
    panel = gate.clip_monthly(panel)
    members = [c for cs in themes.values() for c in cs if c in panel]
    pre = panel[(panel["eom"] <= SIGN_UNTIL) & panel["ret_exc_lead1m"].notna()]
    signs = dict.fromkeys(members, 1.0)
    if len(pre):
        ic = monthly_ic_matrix(pre[members].to_numpy(), pre["ret_exc_lead1m"].to_numpy(), pre["eom"].to_numpy())
        signs = {c: float(np.sign(v) or 1.0) for c, v in zip(members, ic.mean(axis=0).tolist(), strict=True)}
    out = {}
    for theme, cols in themes.items():
        cols = [c for c in cols if c in panel]
        comp = sum(panel[c] * signs[c] for c in cols) / max(len(cols), 1)
        df = pd.DataFrame({"eom": panel["eom"], "c": comp, "r": panel["ret_exc_lead1m"]}).dropna()
        q = df.groupby("eom")["c"].rank(pct=True)
        top, bot = df[q > 2 / 3].groupby("eom")["r"].mean(), df[q <= 1 / 3].groupby("eom")["r"].mean()
        out[theme] = top - bot
    return pd.DataFrame(out)


def theme_attribution(monthly_net: pd.Series, theme_rets: pd.DataFrame) -> dict[str, Any]:
    """Alpha of monthly strategy returns (indexed by holding month-end) on theme returns."""
    realized = theme_rets.copy()
    realized.index = pd.to_datetime(realized.index) + pd.offsets.MonthEnd(1)
    return attribution(pd.Series(monthly_net).rename("y"), realized, periods=12)
