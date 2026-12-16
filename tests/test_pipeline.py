import pandas as pd
import pytest

from entropy.backtest import run_backtest
from entropy.config import Config
from entropy.live.orders import HEDGE, pretrade_checks
from entropy.live.pipeline import plan_decision
from entropy.signals import compute_scores
from tests.test_signals import make_panel, truncate

CFG = Config()


def test_live_plan_matches_backtest_trades_for_the_same_signal_date():
    panel = make_panel(n_rows=820, n_assets=40, seed=3)
    k = 800
    signal = panel.dates[k]
    decision, _ = plan_decision(truncate(panel, k), positions={}, nav=15_000.0, cfg=CFG)
    scores = compute_scores(panel, pd.DatetimeIndex([signal]), CFG.signals, CFG.strategy.min_history)
    res = run_backtest(truncate(panel, k + 1), scores, CFG, 15_000.0, start=str(signal.date()))
    traded = res.trades[res.trades["date"] == panel.dates[k + 1]]
    backtest = {a: int(s) for a, s in zip(traded["asset"], traded["shares"]) if int(s) != 0}
    live = {s: q for s, q in decision.targets.items() if q != 0}
    assert live == backtest
    assert decision.asof == str(signal.date())
    assert decision.targets[HEDGE] < 0
    assert sum(1 for s, q in live.items() if s != HEDGE and q > 0) == CFG.strategy.n_buy


def test_planned_decision_passes_pretrade_checks_on_execution_morning():
    panel = make_panel(n_rows=820, n_assets=40, seed=3)
    decision, _ = plan_decision(truncate(panel, 800), positions={}, nav=15_000.0, cfg=CFG)
    morning = pd.Timestamp(f"{decision.execution_date} 09:00", tz="America/New_York")
    assert pretrade_checks(decision, {}, morning, CFG) == []


def test_held_name_outside_the_panel_is_sold_when_its_price_is_known():
    panel = make_panel(n_rows=820, n_assets=40, seed=3)
    decision, _ = plan_decision(truncate(panel, 800), positions={"GONE": 5}, nav=15_000.0, cfg=CFG,
                                extra_prices={"GONE": 30.0})
    assert decision.targets["GONE"] == 0
    held_halted, _ = plan_decision(truncate(panel, 800), positions={"GONE": 5}, nav=15_000.0, cfg=CFG)
    assert held_halted.targets["GONE"] == 5  # no price -> treated as halted, held


def test_week_end_detection_handles_holiday_fridays():
    from entropy.live.pipeline import is_week_end

    assert is_week_end(pd.Timestamp("2027-01-08"))
    assert not is_week_end(pd.Timestamp("2027-01-07"))
    assert is_week_end(pd.Timestamp("2026-12-31"))  # Fri 2027-01-01 is a holiday


def test_report_strips_deposits_and_measures_drawdown_on_nav(tmp_path):
    import pytest

    from entropy.live.ledger import Ledger
    from entropy.live.pipeline import live_returns, run_report

    days = pd.DatetimeIndex(["2027-01-11", "2027-01-12", "2027-01-13"])
    nav = pd.Series([15_000.0, 15_150.0, 20_200.0], index=days)
    cash = pd.DataFrame({"date": [days[2]], "type": ["Deposits/Withdrawals"], "symbol": [None], "amount": [5_000.0]})
    r = live_returns(nav, cash)
    assert r.tolist() == pytest.approx([0.01, 15_200 / 15_150 - 1])
    ledger = Ledger(tmp_path / "l.sqlite")
    ledger.add_nav(nav)
    ledger.add_cash(cash)
    text = run_report(ledger, tmp_path / "none", tmp_path / "LIVE_LOG.md")
    assert "| 2027-01-11 | 2 | 1.33% |" in text
    assert text.rstrip().splitlines()[-1].endswith("| 0.00% |")


ET = "America/New_York"
MORNING = pd.Timestamp("2027-01-11 09:00", tz=ET)


class FakeBroker:
    def __init__(self, positions, statuses=None):
        self.pos, self.placed, self.statuses = dict(positions), [], statuses or {}

    def positions(self):
        return dict(self.pos)

    def entropy_refs_today(self):
        return {ref for ref, _ in self.placed}

    def closes(self, symbols):
        return {"AAPL": 200.0, "MSFT": 400.0, "SPY": 500.0}

    def margin_values(self):
        return [("Cushion", "0.60", "")]

    def place_moc(self, orders, ref):
        from types import SimpleNamespace as NS

        self.placed.append((ref, list(orders)))
        return [NS(contract=NS(symbol=o.symbol), orderStatus=NS(status=self.statuses.get(o.symbol, "PreSubmitted")))
                for o in orders]


def _decision(tmp_path, name, nav):
    from entropy.live.orders import Decision

    d = Decision.build("2027-01-08", "2027-01-11", CFG.spec_hash(), nav, {"AAPL": 4, "SPY": -20},
                       {"AAPL": 0, "MSFT": 2, "SPY": -21}, {"AAPL": 200.0, "MSFT": 400.0, "SPY": 500.0})
    return d.write(tmp_path / name)


def _submit(broker, path, ledger, prereg):
    from entropy.live.pipeline import run_submit

    return run_submit(CFG, broker, path, ledger, require_commit=False, now=MORNING, prereg=prereg)


def _prereg(tmp_path):
    import json

    p = tmp_path / "prereg.json"
    p.write_text(json.dumps({"spec_sha256": CFG.spec_hash()}))
    return p


def test_second_decision_for_the_same_day_is_refused(tmp_path):
    from entropy.live.ledger import Ledger

    a, b = _decision(tmp_path, "a", 15_000.0), _decision(tmp_path, "b", 15_000.37)
    broker, ledger, prereg = FakeBroker({"AAPL": 4, "SPY": -20}), Ledger(tmp_path / "l.sqlite"), _prereg(tmp_path)
    assert _submit(broker, a, ledger, prereg) == []
    assert "already_submitted" in _submit(broker, b, ledger, prereg)                          # ledger and broker
    assert "already_submitted" in _submit(broker, b, Ledger(tmp_path / "fresh.sqlite"), prereg)  # broker alone
    assert "already_submitted" in _submit(FakeBroker({"AAPL": 4, "SPY": -20}), b, ledger, prereg)  # ledger alone
    assert len(broker.placed) == 1


def test_rejected_order_fails_submit_but_is_still_recorded(tmp_path):
    from entropy.live.ledger import Ledger

    ledger = Ledger(tmp_path / "l.sqlite")
    broker = FakeBroker({"AAPL": 4, "SPY": -20}, statuses={"SPY": "Inactive"})
    assert _submit(broker, _decision(tmp_path, "a", 15_000.0), ledger, _prereg(tmp_path)) == ["rejected:SPY"]
    assert ledger.submitted_on("2027-01-11")


def test_submit_refuses_a_spec_that_is_not_preregistered(tmp_path):
    import json

    from entropy.live.ledger import Ledger

    prereg = tmp_path / "prereg.json"
    prereg.write_text(json.dumps({"spec_sha256": "something-else"}))
    problems = _submit(FakeBroker({"AAPL": 4, "SPY": -20}), _decision(tmp_path, "a", 15_000.0),
                       Ledger(tmp_path / "l.sqlite"), prereg)
    assert "spec_not_preregistered" in problems


def test_plan_waits_until_the_daily_bar_is_final():
    from entropy.live.pipeline import bar_is_final

    assert not bar_is_final(pd.Timestamp("2027-01-08"), pd.Timestamp("2027-01-08 15:00", tz=ET))
    assert bar_is_final(pd.Timestamp("2027-01-08"), pd.Timestamp("2027-01-08 16:45", tz=ET))
    assert not bar_is_final(pd.Timestamp("2026-12-24"), pd.Timestamp("2026-12-24 13:10", tz=ET))
    assert bar_is_final(pd.Timestamp("2026-12-24"), pd.Timestamp("2026-12-24 13:45", tz=ET))


def test_halted_holding_keeps_its_last_price_and_does_not_block_the_basket():
    panel = make_panel(n_rows=820, n_assets=40, seed=3)
    panel.close.iloc[800, 0] = float("nan")
    panel.ret.iloc[800, 0] = float("nan")
    name = panel.close.columns[0]
    decision, _ = plan_decision(truncate(panel, 800), positions={name: 5}, nav=15_000.0, cfg=CFG)
    assert decision.targets[name] == 5
    assert decision.prices[name] == pytest.approx(panel.close.iloc[799, 0])
    morning = pd.Timestamp(f"{decision.execution_date} 09:00", tz=ET)
    assert pretrade_checks(decision, {name: 5}, morning, CFG) == []


def test_drawdown_pause_and_margin_cushion():
    from entropy.live.pipeline import drawdown, margin_problems

    days = pd.DatetimeIndex(["2027-01-11", "2027-01-12", "2027-01-13"])
    no_cash = pd.DataFrame(columns=["date", "type", "symbol", "amount"])
    assert drawdown(pd.Series([15_000.0, 16_000.0, 14_600.0], index=days), no_cash) == pytest.approx(-0.0875)
    assert margin_problems([("Cushion", "0.05", "")]) == ["low_margin_cushion"]
    assert margin_problems([("Cushion", "0.60", "")]) == []
    assert margin_problems([]) == ["no_margin_data"]
