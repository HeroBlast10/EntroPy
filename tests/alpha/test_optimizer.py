"""OSQP cost-aware optimizer: neutrality, no-trade band, bounds, shorting, vol target, cost aversion."""
from __future__ import annotations

from typing import Any

import numpy as np

from alpha.optimizer import solve, solve_vol_target
from alpha.risk import FACTOR_NAMES, RiskModel
from alpha.settings import CostCfg, PortfolioCfg


def _problem(n: int = 80, seed: int = 0, **over: Any) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    k = len(FACTOR_NAMES)
    b = rng.normal(0, 0.5, (n, k))
    risk = RiskModel(permnos=np.arange(n), B=b, F=np.diag(rng.uniform(1e-5, 4e-5, k)),
                     D=rng.uniform(1e-4, 4e-4, n), factor_names=FACTOR_NAMES)
    prob = {"alpha": rng.normal(0, 0.01, n), "w_prev": np.zeros(n), "risk": risk,
            "sectors": np.array([10, 15, 20, 25])[np.arange(n) % 4], "beta": rng.uniform(0.6, 1.4, n),
            "half_spread": np.full(n, 5e-4), "adv_usd": np.full(n, 5e8), "sigma": np.full(n, 0.02),
            "shortable": np.ones(n, bool), "eligible": np.ones(n, bool),
            "pcfg": PortfolioCfg(max_weight=0.05), "ccfg": CostCfg()}
    prob.update(over)
    return prob


def test_kkt_and_neutralities() -> None:
    p = _problem()
    w = solve(**p, gamma=1.0)
    assert abs(w.sum()) < 1e-6 and abs(w @ p["beta"]) < 1e-6
    for s in np.unique(p["sectors"]):
        assert abs(w[p["sectors"] == s].sum()) < 1e-6
    assert np.abs(w).sum() <= p["pcfg"].max_gross + 1e-6 and np.abs(w).max() <= 0.05 + 1e-6
    assert np.corrcoef(w, p["alpha"])[0, 1] > 0.3


def test_no_trade_band() -> None:
    p = _problem()
    w0 = solve(**p, gamma=1.0)
    tiny = _problem(alpha=p["alpha"] * 1e-4, w_prev=w0)
    w1 = solve(**tiny, gamma=1e-6)
    assert np.abs(w1 - w0).max() < 1e-6


def test_single_name_sector_pinned_to_zero() -> None:
    sectors = np.array([10, 15, 20, 25])[np.arange(80) % 4]
    sectors[7] = 60
    w = solve(**_problem(sectors=sectors), gamma=1.0)
    assert abs(w[7]) < 1e-8


def test_infeasible_trade_cap_relaxed_once() -> None:
    prev = np.zeros(80)
    prev[[0, 1]] = [0.2, -0.2]  # far above the 5% position cap; tiny ADV makes the trade cap bind
    adv = np.full(80, 5e8)
    adv[[0, 1]] = 1e4
    w = solve(**_problem(w_prev=prev, adv_usd=adv), gamma=1.0)
    assert np.abs(w).max() <= 0.05 + 1e-6


def test_ineligible_names_exit() -> None:
    prev = np.zeros(80)
    prev[[3, 4]] = [0.03, -0.03]
    eligible = np.ones(80, bool)
    eligible[[3, 4]] = False
    w = solve(**_problem(w_prev=prev, eligible=eligible), gamma=1.0)
    assert np.abs(w[[3, 4]]).max() < 1e-8


def test_non_shortable_cannot_add_short() -> None:
    alpha = np.random.default_rng(3).normal(0, 0.01, 80)
    alpha[5] = -0.05
    shortable = np.ones(80, bool)
    shortable[5] = False
    w = solve(**_problem(alpha=alpha, shortable=shortable), gamma=1.0)
    assert w[5] >= -1e-8


def test_vol_target_hit() -> None:
    p = _problem(pcfg=PortfolioCfg(max_weight=0.05, max_gross=4.0))
    w, gamma, vol = solve_vol_target(**p)
    assert abs(vol - 0.10) <= 0.005 and gamma > 0
    assert np.isclose(vol, np.sqrt(252 * p["risk"].variance(w)))


def test_higher_lambda_tc_lowers_turnover() -> None:
    base = _problem()
    w0 = solve(**base, gamma=1.0)
    shifted = base["alpha"] + np.random.default_rng(9).normal(0, 0.01, 80)

    def turnover(lam: float) -> float:
        p = _problem(alpha=shifted, w_prev=w0, pcfg=PortfolioCfg(max_weight=0.05, lambda_tc=lam))
        return float(np.abs(solve(**p, gamma=1.0) - w0).sum())

    assert turnover(2.0) < turnover(0.5)


def test_beta_neutral_switch() -> None:
    w = solve(**_problem(pcfg=PortfolioCfg(max_weight=0.05, beta_neutral=False)), gamma=1.0)
    assert abs(w.sum()) < 1e-6


def test_vol_target_unreachable_returns_gamma_min(monkeypatch: Any) -> None:
    import alpha.optimizer as opt

    calls = []
    real = opt.solve

    def counting(**kw: Any) -> np.ndarray:
        calls.append(kw["gamma"])
        return real(**kw)

    monkeypatch.setattr(opt, "solve", counting)
    p = _problem(pcfg=PortfolioCfg(max_weight=0.05, max_gross=0.5, vol_target_ann=0.2))
    _, gamma, vol = opt.solve_vol_target(**p)
    assert vol < 0.2 and gamma == opt.GAMMA_MIN  # plan Task 14: if even gamma_min misses, return it
    assert len(calls) <= 3  # the gross cap binds, so it jumps straight to gamma_min


def test_vol_target_keeps_lowering_gamma_when_gross_binds() -> None:
    # Review I1: at the gross cap a lower gamma still concentrates the book and adds volatility.
    p = _problem(n=400, pcfg=PortfolioCfg(max_weight=0.015, max_gross=1.0))
    stuck = float(np.sqrt(252 * p["risk"].variance(solve(**p, gamma=74.0))))
    _, gamma, vol = solve_vol_target(**p)
    assert vol > stuck + 0.005 and (gamma == 1e-2 or abs(vol - 0.10) <= 0.005)
