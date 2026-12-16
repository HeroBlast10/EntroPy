"""Multiple-testing and comparison statistics: DSR, PBO (CSCV), paired block bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.evaluation.inference import deflated_sharpe_ratio, paired_block_bootstrap, pbo_cscv


def _series(sr_ann: float, n: int = 2500, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    vol = 0.01
    return pd.Series(rng.normal(sr_ann * vol / np.sqrt(252), vol, n))


def test_dsr_drops_with_more_trials() -> None:
    r = _series(1.5)
    few = deflated_sharpe_ratio(r, [1.5, 1.0, 0.8])
    many = deflated_sharpe_ratio(r, list(np.random.default_rng(1).normal(1.0, 0.4, 60)))
    assert 0.0 <= many["dsr"] < few["dsr"] <= 1.0 and few["n_trials"] == 3


def test_pbo_low_for_dominant_strategy() -> None:
    rng = np.random.default_rng(2)
    m = pd.DataFrame(rng.normal(0, 0.01, (3200, 6)))
    m[0] += 0.004
    assert pbo_cscv(m, n_slices=16)["pbo"] < 0.1


def test_bootstrap_detects_better_strategy() -> None:
    out = paired_block_bootstrap(_series(2.0, seed=3), _series(0.0, seed=4), block=21, n_boot=2000)
    assert out["p_value_one_sided"] < 0.05 and out["delta_sharpe"] > 1.0 and out["ci_low"] < out["ci_high"]
