"""Cost model: spread hierarchy, borrow defaults, square-root impact, per-trade cost components."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.costs import abdi_ranaldo, borrow_rate, half_spread, impact, trade_costs
from alpha.settings import CostCfg


def test_abdi_ranaldo_zero_for_constant_prices() -> None:
    p = pd.DataFrame({"a": [10.0] * 5})
    assert np.allclose(abdi_ranaldo(p, p, p).dropna().to_numpy(), 0.0)


def test_abdi_ranaldo_positive_for_bid_ask_bounce() -> None:
    close = pd.DataFrame({"a": [10.05, 9.95] * 10})
    high = pd.DataFrame({"a": [10.05] * 20})
    low = pd.DataFrame({"a": [9.95] * 20})
    assert abdi_ranaldo(high, low, close).mean().iloc[0] > 0


def test_half_spread_fallback_chain_never_nan() -> None:
    nan = pd.Series([np.nan, np.nan, np.nan, 0.002])
    size = pd.Series(["mega", "small", "unknown", "large"])
    out = half_spread(nan, nan, nan, size, CostCfg())
    assert out.notna().all()
    assert np.allclose(out.to_numpy(), [2e-4, 15e-4, 15e-4, 0.002])


def test_half_spread_order_and_clip() -> None:
    taq = pd.Series([0.0003, np.nan, np.nan, 1e-6])
    quoted = pd.Series([0.01, 0.0004, np.nan, np.nan])
    ar = pd.Series([0.02, 0.02, 0.2, np.nan])
    out = half_spread(taq, quoted, ar, pd.Series(["large"] * 4), CostCfg())
    assert np.allclose(out.to_numpy(), [0.0003, 0.0004, 0.005, 1e-4])  # 0.2 capped at 50 bp, 1e-6 floored at 1 bp


def test_borrow_rate_defaults_and_floor() -> None:
    fee = pd.Series([0.001, np.nan, np.nan, 0.08])
    out = borrow_rate(fee, pd.Series(["large", "small", "mega", "small"]), CostCfg())
    assert np.allclose(out.to_numpy(), [0.0025, 0.0075, 0.0025, 0.08])


def test_impact_square_root_law() -> None:
    small = impact(np.array([0.001]), 1e8, np.array([1e7]), np.array([0.02]), 0.2)
    big = impact(np.array([0.004]), 1e8, np.array([1e7]), np.array([0.02]), 0.2)
    assert np.isclose(big[0] / small[0], 8.0)


def test_trade_costs_sec_fee_only_on_sells() -> None:
    cfg = CostCfg()
    dw = np.array([0.01, -0.02])
    out = trade_costs(dw, np.array([5e-4, 5e-4]), np.array([1e8, 1e8]), np.array([0.02, 0.02]), 1e8, cfg)
    assert np.isclose(out["sec_fee"], 0.25e-4 * 0.02)
    assert np.isclose(out["comm"], 0.5e-4 * 0.03) and np.isclose(out["spread"], 5e-4 * 0.03)
    doubled = trade_costs(dw, np.array([5e-4, 5e-4]), np.array([1e8, 1e8]), np.array([0.02, 0.02]), 1e8,
                          CostCfg(multiplier=2.0))
    assert np.isclose(doubled["impact"], 2 * out["impact"])

def test_nasdaq_volume_divisor_schedule() -> None:
    # Review I7: Gao and Ritter (2010) divisors for CRSP NASDAQ volume (dealer trades double counted).
    import pandas as pd

    from alpha.costs import nasdaq_volume_divisor

    d = pd.to_datetime(["2000-06-30", "2001-01-31", "2001-02-01", "2001-12-31", "2002-01-02", "2003-12-31",
                        "2004-01-02"])
    assert list(nasdaq_volume_divisor(d)) == [2.0, 2.0, 1.8, 1.8, 1.6, 1.6, 1.0]
