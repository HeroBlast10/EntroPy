import pandas as pd
import pytest

from entropy.live.flex import parse_flex
from entropy.live.ledger import Ledger
from entropy.live.reconcile import reconcile_orders

FLEX = """<FlexQueryResponse queryName="entropy" type="AF">
<FlexStatements count="1">
<FlexStatement accountId="U0000000" fromDate="20270111" toDate="20270111">
<EquitySummaryInBase>
  <EquitySummaryByReportDateInBase reportDate="20270111" total="15012.40" cash="3010.00"/>
</EquitySummaryInBase>
<CashReport>
  <CashReportCurrency currency="BASE_SUMMARY" endingCash="3010.00"/>
  <CashReportCurrency currency="USD" endingCash="3010.00"/>
</CashReport>
<OpenPositions>
  <OpenPosition symbol="MSFT" position="2" markPrice="401.00" assetCategory="STK"/>
  <OpenPosition symbol="SPY" position="-21" markPrice="501.00" assetCategory="STK"/>
</OpenPositions>
<Trades>
  <Trade symbol="AAPL" tradeDate="20270111" buySell="SELL" quantity="-4" tradePrice="199.50" closePrice="199.50"
         ibCommission="-0.3580" orderType="MOC" orderReference="entropy-0123456789ab" ibExecID="0001.01" assetCategory="STK"/>
  <Trade symbol="SPY" tradeDate="20270111" buySell="SELL" quantity="-1" tradePrice="501.00" closePrice="501.00"
         ibCommission="-0.3515" orderType="MOC" orderReference="entropy-0123456789ab" ibExecID="0002.01" assetCategory="STK"/>
  <Trade symbol="MSFT" tradeDate="20270111" buySell="BUY" quantity="2" tradePrice="401.00" closePrice="401.00"
         ibCommission="-0.3530" orderType="MOC" orderReference="entropy-0123456789ab" ibExecID="0003.01" assetCategory="STK"/>
</Trades>
<CashTransactions>
  <CashTransaction type="Dividends" symbol="MSFT" amount="1.66" dateTime="20270111"/>
  <CashTransaction type="Withholding Tax" symbol="MSFT" amount="-0.50" dateTime="20270111"/>
</CashTransactions>
</FlexStatement>
</FlexStatements>
</FlexQueryResponse>"""


def test_parse_flex_sections():
    f = parse_flex(FLEX)
    assert f.nav.loc[pd.Timestamp("2027-01-11")] == pytest.approx(15012.40)
    assert f.positions == {"MSFT": 2, "SPY": -21}
    assert list(f.trades["symbol"]) == ["AAPL", "SPY", "MSFT"]
    assert f.trades["commission"].sum() == pytest.approx(0.3580 + 0.3515 + 0.3530)
    assert f.cash_transactions["amount"].sum() == pytest.approx(1.16)
    assert f.ending_cash == pytest.approx(3010.00)


def test_ledger_deduplicates_executions(tmp_path):
    f = parse_flex(FLEX)
    ledger = Ledger(tmp_path / "ledger.sqlite")
    assert ledger.add_fills(f.trades) == 3
    assert ledger.add_fills(f.trades) == 0
    assert len(ledger.fills()) == 3


def test_reconcile_orders_flags_status_and_slippage():
    f = parse_flex(FLEX)
    intended = {"AAPL": -4, "SPY": -1, "MSFT": 2, "KO": 3}
    closes = {"AAPL": 199.50, "SPY": 501.00, "MSFT": 400.00}
    out = reconcile_orders(intended, f.trades, closes, model_commission={"AAPL": 0.3575, "SPY": 0.3515, "MSFT": 0.353})
    assert out.loc["AAPL", "status"] == "filled"
    assert out.loc["KO", "status"] == "missing"
    assert out.loc["MSFT", "fill_vs_close_bps"] == pytest.approx(25.0)
    assert out.loc["AAPL", "fill_vs_close_bps"] == pytest.approx(0.0)


def test_reconcile_flags_partial_unexpected_and_commission_gap():
    trades = parse_flex(FLEX).trades
    out = reconcile_orders({"AAPL": -4, "SPY": -2}, trades, {"AAPL": 199.5, "SPY": 501.0, "MSFT": 400.0},
                           model_commission={"AAPL": 0.35, "SPY": 0.35})
    assert out.loc["SPY", "status"] == "partial"
    assert out.loc["MSFT", "status"] == "unexpected"
    assert out.loc["AAPL", "commission_vs_model"] == pytest.approx(0.0080)


def test_fetch_flex_polls_until_ready_and_never_leaks_the_token():
    from entropy.live.flex import fetch_flex

    send = ("<FlexStatementResponse><Status>Success</Status><ReferenceCode>42</ReferenceCode>"
            "<Url>https://example.test/GetStatement</Url></FlexStatementResponse>")
    wait = ("<FlexStatementResponse><Status>Warn</Status><ErrorCode>1019</ErrorCode>"
            "<ErrorMessage>Statement generation in progress.</ErrorMessage></FlexStatementResponse>")
    replies = iter([send, wait, FLEX])
    calls = []

    def fake_get(url, params):
        calls.append((url, dict(params)))
        return next(replies)

    assert fetch_flex("SECRET", "123", get=fake_get, wait_seconds=0) == FLEX
    assert calls[1] == ("https://example.test/GetStatement", {"q": "42", "t": "SECRET", "v": "3"})

    bad = ("<FlexStatementResponse><Status>Fail</Status><ErrorCode>1012</ErrorCode>"
           "<ErrorMessage>Token has expired.</ErrorMessage></FlexStatementResponse>")
    with pytest.raises(RuntimeError) as err:
        fetch_flex("SECRET", "123", get=lambda url, params: bad, wait_seconds=0)
    assert "1012" in str(err.value) and "SECRET" not in str(err.value)
