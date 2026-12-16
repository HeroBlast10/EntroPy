"""Statistics for many trials and paired comparisons (ported from the owner's BD take-home).

* Deflated Sharpe ratio (Bailey & Lopez de Prado 2014) with N and the dispersion taken from the
  experiment log's distinct trials.
* Probability of backtest overfitting by combinatorially symmetric cross-validation (Bailey et al. 2017).
* Circular paired block bootstrap of a Sharpe-ratio difference.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from entropy.evaluation import EULER_GAMMA, deflated_sharpe

ANN = 252.0


def deflated_sharpe_ratio(daily_net: pd.Series, trial_sharpes: Sequence[float]) -> dict[str, Any]:
    """DSR of ``daily_net`` given the annualized Sharpe ratios of all distinct trials."""
    r = pd.Series(daily_net).dropna().to_numpy(dtype=float)
    sr = float(r.mean() / r.std(ddof=1) * math.sqrt(ANN))
    n = max(len(trial_sharpes), 1)
    sr_std = float(np.std(trial_sharpes, ddof=1)) if n > 1 else 0.0
    skew, kurt = float(stats.skew(r)), float(stats.kurtosis(r, fisher=False))
    sr0 = 0.0
    if n > 1:
        sr0 = sr_std * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n) + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n * math.e)))
    return {"sr_ann": sr, "n_trials": n, "trial_sr_std": sr_std, "sr0_ann": float(sr0),
            "dsr": deflated_sharpe(sr, n, sr_std, len(r), skew, kurt), "skew": skew, "kurt": kurt}


def pbo_cscv(matrix: pd.DataFrame, n_slices: int = 16) -> dict[str, Any]:
    """Share of in-sample winners that rank in the bottom half out of sample (columns = strategies)."""
    r = matrix.dropna().to_numpy(dtype=float)
    t, m = r.shape
    if m < 2 or t < n_slices * 20:
        return {"pbo": float("nan"), "n_combos": 0, "n_strategies": int(m)}
    size = t // n_slices
    blocks = [r[s * size:(s + 1) * size] for s in range(n_slices)]
    every = set(range(n_slices))
    logits, under = [], 0
    for train in combinations(range(n_slices), n_slices // 2):
        ins = np.vstack([blocks[k] for k in train])
        oos = np.vstack([blocks[k] for k in sorted(every - set(train))])
        sr_in = ins.mean(axis=0) / np.maximum(ins.std(axis=0, ddof=1), 1e-12)
        sr_out = oos.mean(axis=0) / np.maximum(oos.std(axis=0, ddof=1), 1e-12)
        best = int(np.argmax(sr_in))
        rank = (np.sum(sr_out < sr_out[best]) + 0.5 * np.sum(sr_out == sr_out[best])) / m
        omega = float(np.clip(rank, 1e-4, 1 - 1e-4))
        under += omega <= 0.5
        logits.append(math.log(omega / (1 - omega)))
    return {"pbo": under / len(logits), "median_logit": float(np.median(logits)), "n_combos": len(logits),
            "n_strategies": int(m)}


def _sr(x: np.ndarray) -> float:
    s = x.std(ddof=1)
    return float(x.mean() / s * math.sqrt(ANN)) if s > 1e-12 else 0.0


def paired_block_bootstrap(a: pd.Series, b: pd.Series, block: int = 21, n_boot: int = 10_000,
                           seed: int = 0) -> dict[str, float]:
    """H1: Sharpe(a) > Sharpe(b), circular blocks resampled jointly to keep the pairing."""
    joined = pd.concat([pd.Series(a), pd.Series(b)], axis=1, join="inner").dropna().to_numpy(dtype=float)
    r1, r0 = joined[:, 0], joined[:, 1]
    n = len(r1)
    if n < 2 * block:
        return {"delta_sharpe": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value_one_sided": 1.0}
    observed = _sr(r1) - _sr(r0)
    rng = np.random.default_rng(seed)
    wrap1, wrap0 = np.r_[r1, r1[:block]], np.r_[r0, r0[:block]]
    n_blocks, offsets = math.ceil(n / block), np.arange(block)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = (rng.integers(0, n, n_blocks)[:, None] + offsets).ravel()[:n]
        deltas[i] = _sr(wrap1[idx]) - _sr(wrap0[idx])
    centered = deltas - deltas.mean()
    return {"delta_sharpe": float(observed), "ci_low": float(np.quantile(deltas, 0.025)),
            "ci_high": float(np.quantile(deltas, 0.975)), "p_value_one_sided": float(np.mean(centered >= observed)),
            "prob_positive": float(np.mean(deltas > 0))}
