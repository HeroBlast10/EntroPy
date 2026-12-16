"""Cost-aware factor-risk QP solved with OSQP (ported from the owner's BD take-home optimizer).

Variables ``x = [w, u, v, z, f]`` (weights, buys, sells, |w|, factor exposures). One-month horizon::

    min  -alpha'w + (gamma/2) 21 (w'Dw + f'Ff) + lambda_tc [c'(u+v) + sum kappa_i (u_i^2 + v_i^2)]
         + borrow/12 on short weight
    s.t. f = B'w, w - u + v = w_prev, z >= |w|, 1'w = 0, beta'w = 0 (optional), sector sums = 0,
         1'z <= max_gross, |w_i| <= min(max_weight, max_pos_adv adv_i / nav), u, v <= max_trade_adv adv_i / nav

``c`` is half-spread plus commission (the L1 no-trade band); ``kappa`` linearizes square-root impact
at a trade of ``impact_ref_adv`` x ADV. Names that are not eligible must exit; non-shortable names
cannot add short exposure.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import osqp
import scipy.sparse as sp

from alpha.costs import clean_adv, clean_sigma
from alpha.risk import RiskModel
from alpha.settings import CostCfg, PortfolioCfg

log = logging.getLogger(__name__)

HORIZON_DAYS = 21.0
OK_STATUS = (1, 2)  # solved, solved inaccurate
GAMMA_MIN, GAMMA_START, GAMMA_MAX = 1e-2, 10.0, 1e4


class OptimizerError(RuntimeError):
    """The QP stayed infeasible after relaxing the trade caps."""


def _bounds(w_prev: np.ndarray, adv: np.ndarray, eligible: np.ndarray, shortable: np.ndarray,
            sectors: np.ndarray, pcfg: PortfolioCfg) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    nav = pcfg.nav_usd
    cap = np.where(eligible, np.minimum(pcfg.max_weight, pcfg.max_pos_adv * adv / nav), 0.0)
    rows = []
    for s in np.unique(sectors[eligible]):
        members = eligible & (sectors == s)
        if members.sum() >= 2:
            rows.append(members.astype("float64"))
        else:
            cap[members] = 0.0
    lb = np.where(shortable, -cap, np.maximum(-cap, np.minimum(w_prev, 0.0)))
    trade = np.where(eligible, pcfg.max_trade_adv * adv / nav, np.abs(w_prev) + 1e-6)
    forced = np.maximum(np.abs(w_prev) - cap, 0.0)
    trade = np.maximum(trade, forced + 1e-6 * (forced > 0))
    return lb, cap, trade, rows


def _assemble(alpha: np.ndarray, w_prev: np.ndarray, risk: RiskModel, beta: np.ndarray, half_spread: np.ndarray,
              adv: np.ndarray, sigma: np.ndarray, borrow: np.ndarray, lb: np.ndarray, ub: np.ndarray,
              trade: np.ndarray, sector_rows: list[np.ndarray], gamma: float, pcfg: PortfolioCfg,
              ccfg: CostCfg) -> dict[str, Any]:
    n, k = risk.B.shape
    lam = pcfg.lambda_tc
    c_lin = lam * (half_spread + ccfg.comm_bps / 1e4)
    ref = pcfg.impact_ref_adv * adv / pcfg.nav_usd
    kappa = lam * ccfg.impact_eta * sigma * np.sqrt(pcfg.impact_ref_adv) / np.maximum(ref, 1e-12)
    carry = borrow / 12.0
    P = sp.block_diag([sp.diags(gamma * HORIZON_DAYS * risk.D), sp.diags(2 * kappa), sp.diags(2 * kappa),
                       sp.csc_matrix((n, n)), sp.csc_matrix(gamma * HORIZON_DAYS * risk.F)], format="csc")
    q = np.concatenate([-alpha - 0.5 * carry, c_lin, c_lin, 0.5 * carry, np.zeros(k)])
    eye, zero, zk = sp.eye(n, format="csc"), sp.csc_matrix((n, n)), sp.csc_matrix((n, k))
    one, z1, z1k = sp.csc_matrix(np.ones((1, n))), sp.csc_matrix((1, n)), sp.csc_matrix((1, k))
    blocks = [sp.hstack([sp.csc_matrix(risk.B.T), sp.csc_matrix((k, 3 * n)), -sp.eye(k)]),
              sp.hstack([eye, -eye, eye, zero, zk]),
              sp.hstack([-eye, zero, zero, eye, zk]), sp.hstack([eye, zero, zero, eye, zk]),
              sp.hstack([one, z1, z1, z1, z1k]), sp.hstack([z1, z1, z1, one, z1k])]
    lo = [np.zeros(k), w_prev, np.zeros(n), np.zeros(n), [0.0], [0.0]]
    hi = [np.zeros(k), w_prev, np.full(n, np.inf), np.full(n, np.inf), [0.0], [pcfg.max_gross]]
    extra = ([beta] if pcfg.beta_neutral else []) + sector_rows
    for row in extra:
        blocks.append(sp.hstack([sp.csc_matrix(row[None, :]), z1, z1, z1, z1k]))
        lo.append([0.0])
        hi.append([0.0])
    blocks.append(sp.eye(4 * n + k, format="csc"))
    lo.append(np.concatenate([lb, np.zeros(2 * n), np.zeros(n), np.full(k, -np.inf)]))
    hi.append(np.concatenate([ub, trade, trade, np.maximum(ub, -lb), np.full(k, np.inf)]))
    return {"P": sp.triu(P, format="csc"), "q": q, "A": sp.vstack(blocks, format="csc"),
            "l": np.concatenate([np.asarray(x, float) for x in lo]),
            "u": np.concatenate([np.asarray(x, float) for x in hi])}


def solve(*, alpha: np.ndarray, w_prev: np.ndarray, risk: RiskModel, sectors: np.ndarray, beta: np.ndarray,
          half_spread: np.ndarray, adv_usd: np.ndarray, sigma: np.ndarray, shortable: np.ndarray,
          eligible: np.ndarray, gamma: float, pcfg: PortfolioCfg, ccfg: CostCfg,
          borrow: np.ndarray | None = None) -> np.ndarray:
    """Optimal weights for one risk aversion ``gamma``."""
    n = len(alpha)
    adv, sig = clean_adv(adv_usd), clean_sigma(sigma)
    eligible = np.asarray(eligible, bool)
    lb, ub, trade, rows = _bounds(np.asarray(w_prev, float), adv, eligible, np.asarray(shortable, bool),
                                  np.asarray(sectors), pcfg)
    data = _assemble(np.where(eligible, alpha, 0.0), np.asarray(w_prev, float), risk, np.asarray(beta, float),
                     np.asarray(half_spread, float), adv, sig,
                     np.zeros(n) if borrow is None else np.asarray(borrow, float), lb, ub, trade, rows, gamma,
                     pcfg, ccfg)
    # Ladder: strict; trade caps relaxed; relaxed with a looser tolerance and more iterations.
    for attempt, (eps, iters) in enumerate(((1e-7, 50_000), (1e-7, 50_000), (1e-5, 200_000))):
        prob = osqp.OSQP()
        prob.setup(**data, eps_abs=eps, eps_rel=eps, max_iter=iters, polishing=True, verbose=False)
        res = prob.solve()
        if res.info.status_val in OK_STATUS:
            w = np.asarray(res.x[:n], dtype="float64")
            w[~eligible] = 0.0
            w[np.abs(w) < 1e-9] = 0.0
            return w
        log.warning("QP attempt %d status %s", attempt + 1, res.info.status)
        if attempt == 0:
            data["u"][-(4 * n + risk.B.shape[1]):][n:3 * n] = 1.0
    raise OptimizerError(f"OSQP failed on all attempts: status={res.info.status}")


def solve_vol_target(*, pcfg: PortfolioCfg, risk: RiskModel, max_iter: int = 12,
                     **kwargs: Any) -> tuple[np.ndarray, float, float]:
    """Weights whose ex-ante annual volatility is within 0.5% of ``pcfg.vol_target_ann``.

    Safeguarded search over gamma in [GAMMA_MIN, GAMMA_MAX], always started at ``GAMMA_START`` so the
    answer depends only on this rebalance's inputs. Volatility is non-increasing in gamma: each solve
    narrows a bracket, the next gamma is the multiplicative step ``gamma * vol / target`` when it falls
    inside the bracket and the log-midpoint otherwise. When the gross cap binds below the target the
    search tries ``GAMMA_MIN`` next, since a lower gamma still concentrates the book. If even
    ``GAMMA_MIN`` misses the target, that solution is returned (plan Task 14).
    """
    target, gamma = pcfg.vol_target_ann, GAMMA_START
    lo, hi = GAMMA_MIN, GAMMA_MAX
    best: tuple[np.ndarray, float, float] | None = None
    for _ in range(max_iter):
        w = solve(pcfg=pcfg, risk=risk, gamma=gamma, **kwargs)
        vol = float(np.sqrt(252.0 * risk.variance(w)))
        if best is None or abs(vol - target) < abs(best[2] - target):
            best = (w, gamma, vol)
        if abs(vol - target) <= 0.005 or vol <= 1e-12:
            return w, gamma, vol
        if vol < target:
            if gamma <= GAMMA_MIN:
                return w, gamma, vol
            hi = gamma
            if np.abs(w).sum() >= pcfg.max_gross * (1 - 1e-3) and lo == GAMMA_MIN:
                gamma = GAMMA_MIN
                continue
        else:
            if gamma >= GAMMA_MAX:
                return w, gamma, vol
            lo = gamma
        step = gamma * vol / target
        gamma = step if lo < step < hi else float(np.sqrt(lo * hi))
    assert best is not None
    return best
