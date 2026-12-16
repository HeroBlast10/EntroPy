"""Reference portfolios: neutral rank-weighted book and academic decile spreads."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.reference import decile_spread, rank_weighted


def test_rank_weighted_neutral() -> None:
    rng = np.random.default_rng(0)
    n = 400
    idx = pd.Index(np.arange(n), name="permno")
    scores = pd.Series(rng.normal(size=n), index=idx)
    sectors = pd.Series(rng.integers(10, 16, n), index=idx)
    beta = pd.Series(rng.uniform(0.5, 1.5, n), index=idx)
    w = rank_weighted(scores, sectors, beta, gross=2.0, max_weight=0.015)
    assert abs(w.sum()) < 1e-10 and abs(float(w @ beta)) < 1e-10
    assert w.groupby(sectors).sum().abs().max() < 1e-10
    assert w.abs().sum() <= 2.0 + 1e-9 and w.abs().max() <= 0.015 + 1e-12
    assert np.corrcoef(w, scores)[0, 1] > 0.5


def test_rank_weighted_ignores_missing_scores() -> None:
    idx = pd.Index(np.arange(60))
    scores = pd.Series(np.r_[np.arange(59.0), np.nan], index=idx)
    w = rank_weighted(scores, pd.Series(10, index=idx), pd.Series(1.0, index=idx))
    assert w.iloc[-1] == 0.0 and abs(w.sum()) < 1e-10


def test_decile_spread_sign() -> None:
    rng = np.random.default_rng(1)
    eom = np.repeat(pd.date_range("2000-01-31", periods=24, freq="ME"), 200)
    score = rng.normal(size=len(eom))
    ret = 0.01 * score + rng.normal(0, 0.05, len(eom))
    preds = pd.DataFrame({"eom": eom, "permno": np.tile(np.arange(200), 24), "score": score})
    panel = preds[["eom", "permno"]].assign(ret_exc_lead1m=ret, me=rng.uniform(1, 100, len(eom)))
    ew, vw = decile_spread(preds, panel, "ew"), decile_spread(preds, panel, "vw")
    assert len(ew) == 24 and ew.mean() > 0.01 and vw.mean() > 0.0
