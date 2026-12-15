"""Trading costs for an IBKR Pro tiered account, plus square-root impact for the AUM study.

Commission: max(per_share * q, minimum), capped at a share of trade value, plus
per-share pass-through fees. SEC fee on sells. Impact = k * sigma * sqrt(q / (auction
share * ADV)) * notional. ``cost_multiplier`` scales every component (2x stress).
"""
from __future__ import annotations

import math

from entropy.config import CostModel


def commission(shares: float, price: float, cm: CostModel) -> float:
    q = abs(shares)
    if q == 0:
        return 0.0
    base = min(max(cm.per_share * q, cm.min_per_order), cm.max_pct_of_value * q * price)
    return base + cm.pass_through_per_share * q


def trade_cost(shares: float, price: float, adv_shares: float, sigma: float,
               cm: CostModel) -> dict[str, float]:
    q = abs(shares)
    if q == 0:
        return {"commission": 0.0, "fees": 0.0, "impact": 0.0, "slippage": 0.0, "total": 0.0}
    notional = q * price
    fees = cm.sec_fee_rate * notional if shares < 0 else 0.0
    impact = 0.0
    if adv_shares and adv_shares > 0 and math.isfinite(adv_shares) and math.isfinite(sigma):
        impact = cm.impact_coef * sigma * math.sqrt(q / (cm.auction_volume_share * adv_shares)) * notional
    parts = {"commission": commission(shares, price, cm), "fees": fees, "impact": impact,
             "slippage": cm.slippage_bps * 1e-4 * notional}
    parts = {k: v * cm.cost_multiplier for k, v in parts.items()}
    parts["total"] = sum(parts.values())
    return parts
