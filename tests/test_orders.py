import pandas as pd
import pytest

from entropy.config import Config
from entropy.live.broker import assert_paper, order_ref
from entropy.live.orders import Decision, diff_orders, pretrade_checks

CFG = Config()


def decision(**kw) -> Decision:
    base = {"asof": "2027-01-08", "execution_date": "2027-01-11", "spec_hash": "abc", "nav": 15_000.0,
            "positions": {"AAPL": 4, "SPY": -20}, "targets": {"AAPL": 0, "MSFT": 2, "SPY": -21},
            "prices": {"AAPL": 200.0, "MSFT": 400.0, "SPY": 500.0}}
    base.update(kw)
    return Decision.build(**base)


def test_diff_orders_sells_first_and_skips_zero():
    orders = diff_orders({"AAPL": 4, "SPY": -20, "KO": 3}, {"AAPL": 0, "MSFT": 2, "SPY": -21, "KO": 3})
    assert [(o.symbol, o.action, o.qty) for o in orders] == [
        ("AAPL", "SELL", 4), ("SPY", "SELL", 1), ("MSFT", "BUY", 2)]


def test_decision_hash_is_deterministic_and_roundtrips(tmp_path):
    a, b = decision(), decision()
    assert a.decision_hash == b.decision_hash
    path = a.write(tmp_path)
    loaded = Decision.load(path)
    assert loaded == a
    assert decision(nav=15_001.0).decision_hash != a.decision_hash


def _now(s):
    return pd.Timestamp(s, tz="America/New_York")


def test_checks_pass_for_a_clean_decision():
    assert pretrade_checks(decision(), {"AAPL": 4, "SPY": -20}, _now("2027-01-11 09:00"), CFG) == []


def test_checks_reject_changed_positions():
    assert "positions_changed" in pretrade_checks(decision(), {"AAPL": 5, "SPY": -20}, _now("2027-01-11 09:00"), CFG)


def test_checks_reject_after_moc_cutoff_and_wrong_day():
    assert "past_moc_cutoff" in pretrade_checks(decision(), {"AAPL": 4, "SPY": -20}, _now("2027-01-11 15:51"), CFG)
    assert "wrong_execution_date" in pretrade_checks(decision(), {"AAPL": 4, "SPY": -20}, _now("2027-01-12 09:00"), CFG)


def test_checks_reject_oversized_order_and_gross():
    big = decision(targets={"AAPL": 0, "MSFT": 10, "SPY": -21})  # 4,000 USD order > 15% of NAV
    assert "order_too_large:MSFT" in pretrade_checks(big, {"AAPL": 4, "SPY": -20}, _now("2027-01-11 09:00"), CFG)
    huge = decision(targets={"AAPL": 0, "MSFT": 2, "SPY": -60})  # 30,000 + 800 > 1.70 * NAV
    assert "gross_exceeds_limit" in pretrade_checks(huge, {"AAPL": 4, "SPY": -20}, _now("2027-01-11 09:00"), CFG)


def test_checks_reject_execution_date_that_is_not_next_session():
    stale = decision(asof="2027-01-07")
    assert "stale_decision" in pretrade_checks(stale, {"AAPL": 4, "SPY": -20}, _now("2027-01-11 09:00"), CFG)


def test_paper_guard_and_order_ref():
    assert_paper(["DU123"], 4002, allow_live=False)
    with pytest.raises(PermissionError):
        assert_paper(["U123"], 4001, allow_live=False)
    assert_paper(["U123"], 4001, allow_live=True)
    assert order_ref("0123456789abcdef") == "entropy-0123456789ab"


def test_tampered_decision_file_is_rejected(tmp_path):
    import json

    path = decision().write(tmp_path)
    data = json.loads(path.read_text())
    data["targets"]["MSFT"] = 3
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="hash"):
        Decision.load(path)


def test_checks_flag_name_limit_and_missing_price_but_not_the_hedge():
    d = decision(targets={"AAPL": 0, "MSFT": 4, "SPY": -21}, prices={"AAPL": 200.0, "MSFT": 400.0})
    problems = pretrade_checks(d, {"AAPL": 4, "SPY": -20}, _now("2027-01-11 09:00"), CFG)
    assert "name_too_large:MSFT" in problems  # 1,600 > 10% of 15,000
    assert "missing_price:SPY" in problems
    assert not any(p.endswith(":SPY") and p.startswith("name_too_large") for p in problems)


def test_nav_in_usd_from_non_usd_base_account():
    from entropy.live.broker import nav_usd

    values = [("NetLiquidation", "117000.00", "HKD"), ("ExchangeRate", "7.80", "USD"),
              ("ExchangeRate", "1.00", "HKD"), ("NetLiquidation", "15000.00", "BASE")]
    assert nav_usd([v for v in values if v[2] != "BASE"]) == pytest.approx(15000.0)
    assert nav_usd([("NetLiquidation", "15000.00", "USD")]) == pytest.approx(15000.0)


def test_missing_price_only_matters_for_symbols_with_orders():
    d = decision(positions={"AAPL": 4, "HALT": 3, "SPY": -20}, targets={"AAPL": 4, "HALT": 3, "MSFT": 2, "SPY": -21},
                 prices={"AAPL": 200.0, "MSFT": 400.0, "SPY": 500.0})
    assert pretrade_checks(d, {"AAPL": 4, "HALT": 3, "SPY": -20}, _now("2027-01-11 09:00"), CFG) == []


def test_overwriting_a_decision_with_a_different_plan_needs_force(tmp_path):
    decision().write(tmp_path)
    decision().write(tmp_path)  # identical plan: harmless
    with pytest.raises(FileExistsError):
        decision(nav=15_000.37).write(tmp_path)
    assert Decision.load(decision(nav=15_000.37).write(tmp_path, force=True)).nav == 15_000.37


def test_price_sanity_flags_order_symbols_off_by_more_than_one_percent():
    from entropy.live.orders import price_sanity

    d = decision()  # orders: AAPL, SPY, MSFT
    assert price_sanity(d, {"AAPL": 201.0, "SPY": 500.0, "MSFT": 410.0}) == ["price_mismatch:MSFT"]
    assert price_sanity(d, {"AAPL": 200.0, "SPY": 500.0}) == ["no_live_close:MSFT"]


def test_rejected_orders_are_reported_by_symbol():
    from types import SimpleNamespace as NS

    from entropy.live.broker import rejected

    trades = [NS(contract=NS(symbol="AAPL"), orderStatus=NS(status="PreSubmitted")),
              NS(contract=NS(symbol="SPY"), orderStatus=NS(status="Inactive"))]
    assert rejected(trades) == ["SPY"]
