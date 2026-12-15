import numpy as np
import pandas as pd
import pytest

from entropy.config import StrategySpec
from entropy.portfolio import build_targets, hedge_target, select_names, shrunk_betas

SPEC = StrategySpec()
NAMES = [f"S{j:02d}" for j in range(60)]


def ranked_scores() -> pd.Series:
    """S00 is best (rank 1), S59 worst (rank 60)."""
    return pd.Series(np.linspace(1.0, 0.0, 60), index=NAMES)


def test_hysteresis_keeps_rank_40_and_drops_rank_46():
    scores = ranked_scores()
    entry_ok = pd.Series(True, index=NAMES)
    chosen = select_names(scores, entry_ok, held=["S39", "S45"], spec=SPEC)
    assert "S39" in chosen and "S45" not in chosen
    assert len(chosen) == 15


def test_new_buys_fill_in_rank_order_among_entry_eligible():
    scores = ranked_scores()
    entry_ok = pd.Series(True, index=NAMES)
    entry_ok["S00"] = False
    chosen = select_names(scores, entry_ok, held=[], spec=SPEC)
    assert chosen == NAMES[1:16]


def test_held_name_with_missing_score_is_dropped():
    scores = ranked_scores()
    scores["S02"] = np.nan  # left the index
    chosen = select_names(scores, pd.Series(True, index=NAMES), held=["S02"], spec=SPEC)
    assert "S02" not in chosen


def _targets(held, prices, scores=None, hedge=0, nav=15_000.0):
    scores = ranked_scores() if scores is None else scores
    betas = pd.Series(1.0, index=NAMES)
    return build_targets(scores, prices, pd.Series(held, dtype="int64"), betas,
                         spy_price=500.0, hedge_shares=hedge, nav=nav, spec=SPEC)


def test_entry_cap_blocks_new_expensive_name_but_keeps_held_one():
    prices = pd.Series(100.0, index=NAMES)
    prices["S00"] = 300.0
    prices["S01"] = 300.0
    t = _targets({"S01": 3}, prices)
    assert t.long_shares.get("S00", 0) == 0
    assert t.long_shares["S01"] > 0


def test_equal_dollar_slots_are_rounded_to_whole_shares():
    prices = pd.Series(100.0, index=NAMES)
    prices["S00"] = 37.0
    t = _targets({}, prices)
    slot = 0.80 * 15_000 / 15  # 800 USD
    assert t.long_shares["S00"] == round(slot / 37.0)
    assert t.long_shares.dtype.kind == "i"


def test_small_drift_on_held_name_is_not_traded():
    prices = pd.Series(100.0, index=NAMES)
    t = _targets({"S00": 9}, prices)  # target 8 shares, diff 100 USD < 150
    assert t.long_shares["S00"] == 9


def test_halted_held_name_keeps_its_shares():
    prices = pd.Series(100.0, index=NAMES)
    prices["S03"] = np.nan
    scores = ranked_scores()
    scores["S03"] = np.nan
    t = _targets({"S03": 7}, prices, scores=scores)
    assert t.long_shares["S03"] == 7


def test_dropped_name_is_sold_to_zero():
    prices = pd.Series(100.0, index=NAMES)
    t = _targets({"S50": 8}, prices)
    assert t.long_shares["S50"] == 0


def test_hedge_unchanged_inside_band_and_resized_outside():
    prices = pd.Series(100.0, index=["A", "B"])
    shares = pd.Series([60, 60], index=["A", "B"])  # 12,000 USD long, beta 1
    betas = pd.Series(1.0, index=["A", "B"])
    inside = hedge_target(shares, prices, betas, spy_price=500.0, current_hedge=-23, nav=15_000.0, spec=SPEC)
    assert inside == -23  # net exposure 500 USD < 5% of NAV
    outside = hedge_target(shares, prices, betas, spy_price=500.0, current_hedge=-10, nav=15_000.0, spec=SPEC)
    assert outside == -24


def test_shrunk_beta_pulls_toward_one():
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2020-01-01", periods=300)
    mkt = pd.Series(rng.normal(0, 0.01, 300), index=dates)
    ret = pd.DataFrame({"X": 2.0 * mkt.values}, index=dates)
    b = shrunk_betas(ret, mkt, 299, SPEC)
    assert b["X"] == pytest.approx(0.6 * 2.0 + 0.4)
