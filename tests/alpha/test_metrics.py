"""Performance and predictive metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.evaluation.metrics import predictive, summarize, yearly


def _daily(net: np.ndarray) -> pd.DataFrame:
    n = len(net)
    zeros = np.zeros(n)
    return pd.DataFrame({"date": pd.bdate_range("2000-01-03", periods=n), "gross_ret": net, "net_ret": net,
                         "long_ret": net, "short_ret": zeros, "comm": zeros, "sec_fee": zeros, "spread": zeros,
                         "impact": zeros, "borrow": zeros, "financing": zeros, "total_cost": zeros,
                         "turnover": np.full(n, 0.01), "gross_exposure": np.full(n, 2.0),
                         "net_exposure": zeros, "long_exposure": np.ones(n), "n_long": np.ones(n),
                         "n_short": np.ones(n)})


def test_summarize_known_series() -> None:
    net = 0.001 + np.random.default_rng(0).normal(0, 1e-5, 756)
    s = summarize(_daily(net))
    assert abs(s["ann_net_return"] - 0.252) < 1e-3 and s["net_sharpe"] > 50
    assert s["max_drawdown"] > -1e-3 and np.isclose(s["ann_turnover"], 2.52)
    for key in ("sharpe_se", "nw_t_daily", "nw_t_monthly", "worst_month", "total_cost_bps_ann"):
        assert key in s


def test_yearly_has_one_row_per_year() -> None:
    y = yearly(_daily(np.full(520, 0.0005)))
    assert list(y["year"]) == [2000, 2001] and (y["net_ret_pct"] > 0).all()


def test_predictive_r2_zero_for_zero_preds() -> None:
    rng = np.random.default_rng(2)
    eom = np.repeat(pd.date_range("2000-01-31", periods=12, freq="ME"), 100)
    target = rng.normal(0, 0.1, len(eom))
    panel = pd.DataFrame({"eom": eom, "permno": np.tile(np.arange(100), 12), "target_demeaned": target,
                          "size_grp": np.tile(["small", "large", "mega", "small"], 300)})
    preds = panel[["eom", "permno"]].assign(score=target, raw=0.0)
    out = predictive(preds, panel, "target_demeaned")
    assert out["r2_oos"] == 0.0 and out["ic_mean"] > 0.99
    assert set(out["ic_by_size"]) == {"small", "large", "mega"}
