"""Factor attribution, realized/Dimson beta, theme returns and importance by theme."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.evaluation.attribution import ff_attribution, realized_beta, theme_returns
from alpha.evaluation.importance import permutation_by_theme, shap_by_theme
from alpha.models import FoldData, build_model
from alpha.protocol import Gate
from alpha.settings import SplitCfg

FF = ("mktrf", "smb", "hml", "rmw", "cma", "umd")


def test_ff_alpha_recovered() -> None:
    rng = np.random.default_rng(0)
    n = 5000
    dates = pd.bdate_range("2000-01-03", periods=n)
    ff = pd.DataFrame(rng.normal(0, 0.008, (n, 6)), index=dates, columns=list(FF))
    y = 0.05 / 252 + ff @ np.array([0.1, 0.2, -0.1, 0.0, 0.05, 0.3]) + rng.normal(0, 0.002, n)
    out = ff_attribution(pd.Series(y.to_numpy(), index=dates), ff.reset_index(names="date"))
    assert abs(out["alpha_ann"] - 0.05) < 0.01 and out["alpha_t"] > 3


def test_dimson_beta_catches_lagged_exposure() -> None:
    rng = np.random.default_rng(1)
    mkt = pd.Series(rng.normal(0, 0.01, 3000), index=pd.bdate_range("2000-01-03", periods=3000))
    port = 0.3 * mkt.shift(1).fillna(0) + rng.normal(0, 0.002, 3000)
    out = realized_beta(port, mkt)
    assert abs(out["beta_daily"]) < 0.05 and abs(out["beta_dimson"] - 0.3) < 0.05 and out["beta_dimson_t"] > 5


def test_theme_returns_sign() -> None:
    rng = np.random.default_rng(2)
    eom = np.repeat(pd.date_range("2000-01-31", periods=24, freq="ME"), 300)
    a = rng.uniform(-1, 1, len(eom))
    panel = pd.DataFrame({"eom": eom, "permno": np.tile(np.arange(300), 24), "a": a, "b": rng.uniform(-1, 1, len(eom)),
                          "ret_exc_lead1m": 0.02 * a + rng.normal(0, 0.05, len(eom))})
    rets = theme_returns(panel, {"t1": ["a"], "t2": ["b"]}, Gate.dev(SplitCfg()))
    assert rets["t1"].mean() > 0.01 and abs(rets["t2"].mean()) < 0.01


def _fold(seed: int) -> FoldData:
    rng = np.random.default_rng(seed)
    eom = np.repeat(pd.date_range("1990-01-31", periods=30, freq="ME").to_numpy(), 200)
    x = rng.uniform(-1, 1, (len(eom), 4)).astype("float32")
    y = (0.1 * x[:, 2] + rng.normal(0, 0.02, len(eom))).astype("float32")
    return FoldData(X=x, y=y, eom=eom, permno=np.tile(np.arange(200), 30), features=("a", "b", "c", "d"))


def test_shap_sums_to_prediction() -> None:
    params = {"num_leaves": 7, "min_data_in_leaf": 50, "learning_rate": 0.1, "max_rounds": 100,
              "early_stopping": 10, "seed": 0, "num_threads": 2}
    m = build_model("lgbm", params).fit(_fold(0), _fold(1))
    data = _fold(2)
    contrib = m.contributions(data.X)
    assert np.allclose(contrib.sum(axis=1), m.predict(data.X), atol=1e-6)
    imp = shap_by_theme(m, data, {"t_ab": ["a", "b"], "t_cd": ["c", "d"]})
    assert imp["t_cd"] > 5 * imp["t_ab"]


def test_permutation_hits_planted_theme() -> None:
    m = build_model("ridge", {"alpha": 1.0}).fit(_fold(0), _fold(1))
    drop = permutation_by_theme(m, _fold(2), {"t_ab": ["a", "b"], "t_cd": ["c", "d"]})
    assert drop["t_cd"] > 0.5 and abs(drop["t_ab"]) < 0.05
