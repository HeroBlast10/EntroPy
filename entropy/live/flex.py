"""IBKR Flex Web Service: download and parse the daily activity statement.

The token and query id come only from the environment (IBKR_FLEX_TOKEN, IBKR_FLEX_QUERY_ID);
neither is ever logged or written to disk.
"""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import pandas as pd

SEND_URL = "https://ndcdyn.interactivebrokers.com/AccountManagement/FlexWebService/SendRequest"
IN_PROGRESS = "1019"
Getter = Callable[[str, Mapping[str, str]], str]


@dataclass(frozen=True)
class FlexReport:
    nav: pd.Series                   # base-currency net liquidation by report date
    positions: dict[str, int]
    trades: pd.DataFrame
    cash_transactions: pd.DataFrame
    ending_cash: float | None


def _date(s: str) -> pd.Timestamp:
    return pd.Timestamp(s[:8])


def parse_flex(xml: str) -> FlexReport:
    root = ET.fromstring(xml)
    nav = {_date(e.get("reportDate", "")): float(e.get("total", "nan"))
           for e in root.iter("EquitySummaryByReportDateInBase")}
    positions = {e.get("symbol", ""): int(float(e.get("position", "0"))) for e in root.iter("OpenPosition")
                 if e.get("assetCategory", "STK") == "STK"}
    trades = pd.DataFrame([{
        "exec_id": e.get("ibExecID"), "trade_date": _date(e.get("tradeDate", "")), "symbol": e.get("symbol"),
        "side": e.get("buySell"), "quantity": int(float(e.get("quantity", "0"))),
        "price": float(e.get("tradePrice", "nan")), "close_price": float(e.get("closePrice", "nan")),
        "commission": -float(e.get("ibCommission", "0")), "order_type": e.get("orderType"),
        "order_ref": e.get("orderReference")} for e in root.iter("Trade")],
        columns=["exec_id", "trade_date", "symbol", "side", "quantity", "price", "close_price", "commission",
                 "order_type", "order_ref"])
    cash = pd.DataFrame([{"date": _date(e.get("dateTime", "")), "type": e.get("type"), "symbol": e.get("symbol"),
                          "amount": float(e.get("amount", "0"))} for e in root.iter("CashTransaction")],
                        columns=["date", "type", "symbol", "amount"])
    ending = [float(e.get("endingCash", "nan")) for e in root.iter("CashReportCurrency")
              if e.get("currency") == "BASE_SUMMARY"]
    return FlexReport(nav=pd.Series(nav, dtype=float).sort_index(), positions=dict(sorted(positions.items())),
                      trades=trades, cash_transactions=cash, ending_cash=ending[0] if ending else None)


def _http_get(url: str, params: Mapping[str, str]) -> str:
    import requests  # live extra

    try:
        resp = requests.get(url, params=dict(params), timeout=60, headers={"User-Agent": "entropy-flex"})
        resp.raise_for_status()
    except requests.RequestException as exc:  # its message embeds the URL, which carries the token
        raise RuntimeError(f"Flex HTTP request failed ({type(exc).__name__})") from None
    return resp.text


def _status(xml: str) -> tuple[str, str, str, ET.Element]:
    root = ET.fromstring(xml)
    return (root.findtext("Status", ""), root.findtext("ErrorCode", ""), root.findtext("ErrorMessage", ""), root)


def fetch_flex(token: str, query_id: str, get: Getter = _http_get, wait_seconds: float = 10.0,
               attempts: int = 30) -> str:
    """Request a Flex statement and poll until it is generated; returns the statement XML."""
    status, code, message, root = _status(get(SEND_URL, {"t": token, "q": query_id, "v": "3"}))
    if status != "Success":
        raise RuntimeError(f"Flex SendRequest failed: {code} {message}")
    url, ref = root.findtext("Url", ""), root.findtext("ReferenceCode", "")
    for _ in range(attempts):
        body = get(url, {"q": ref, "t": token, "v": "3"})
        if not body.lstrip().startswith("<FlexStatementResponse"):
            return body
        _, code, message, _ = _status(body)
        if code != IN_PROGRESS:
            raise RuntimeError(f"Flex GetStatement failed: {code} {message}")
        time.sleep(wait_seconds)
    raise RuntimeError(f"Flex statement not ready after {attempts} attempts")
