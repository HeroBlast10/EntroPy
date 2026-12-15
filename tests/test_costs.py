from dataclasses import replace

import pytest

from entropy.config import CostModel
from entropy.costs import commission, trade_cost

CM = CostModel()


def test_commission_minimum_applies_to_small_orders():
    assert commission(5, 150.0, CM) == pytest.approx(0.35 + 5 * 0.0015)


def test_commission_capped_at_one_percent_of_value():
    assert commission(1, 20.0, CM) == pytest.approx(0.20 + 0.0015)


def test_commission_per_share_for_large_orders():
    assert commission(-1000, 50.0, CM) == pytest.approx(3.5 + 1.5)


def test_sec_fee_only_on_sells():
    buy = trade_cost(10, 100.0, adv_shares=5e6, sigma=0.02, cm=CM)
    sell = trade_cost(-10, 100.0, adv_shares=5e6, sigma=0.02, cm=CM)
    assert buy["fees"] == 0.0
    assert sell["fees"] == pytest.approx(1000 * CM.sec_fee_rate)


def test_impact_is_negligible_for_small_orders_and_square_root_in_size():
    small = trade_cost(10, 100.0, adv_shares=5e6, sigma=0.02, cm=CM)["impact"]
    assert small < 0.10
    big = trade_cost(40, 100.0, adv_shares=5e6, sigma=0.02, cm=CM)["impact"]
    assert big / small == pytest.approx(4 ** 1.5)


def test_cost_multiplier_and_slippage_scale_total():
    base = trade_cost(100, 100.0, adv_shares=5e6, sigma=0.02, cm=CM)
    doubled = trade_cost(100, 100.0, adv_shares=5e6, sigma=0.02, cm=replace(CM, cost_multiplier=2.0))
    assert doubled["total"] == pytest.approx(2 * base["total"])
    slip = trade_cost(100, 100.0, adv_shares=5e6, sigma=0.02, cm=replace(CM, slippage_bps=5.0))
    assert slip["slippage"] == pytest.approx(10_000 * 5e-4)


def test_zero_shares_cost_nothing():
    assert trade_cost(0, 100.0, adv_shares=5e6, sigma=0.02, cm=CM)["total"] == 0.0
