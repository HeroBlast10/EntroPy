"""IBKR connection (ib_async): paper guard, snapshots and MOC submission."""
from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Sequence
from typing import Any, Self

from entropy.live.orders import Order

log = logging.getLogger(__name__)
PAPER_PORTS = frozenset({4002, 7497})  # IB Gateway / TWS paper defaults
REJECTED = frozenset({"Cancelled", "ApiCancelled", "Inactive"})


def assert_paper(accounts: Sequence[str], port: int, allow_live: bool) -> None:
    """Refuse anything but a DU paper account on a paper port unless ``allow_live``."""
    if allow_live:
        return
    if not accounts or any(not a.startswith("DU") for a in accounts) or port not in PAPER_PORTS:
        raise PermissionError("not a paper session (DU account on port 4002/7497); pass --live to trade live")


def order_ref(decision_hash: str) -> str:
    """Order reference tying every order and fill to its committed decision file."""
    return "entropy-" + decision_hash[:12]


def rejected(trades: Iterable[Any]) -> list[str]:
    """Symbols whose orders IBKR cancelled or left inactive (e.g. no borrow, margin)."""
    return [t.contract.symbol for t in trades if t.orderStatus.status in REJECTED]


def nav_usd(values: Iterable[tuple[str, str, str]]) -> float:
    """USD net liquidation from (tag, value, currency) account values in any base currency."""
    rows = list(values)
    netliq = [(float(v), c) for t, v, c in rows if t == "NetLiquidation" and c != "BASE"]
    if not netliq:
        raise ValueError("NetLiquidation missing from account values")
    amount, base = netliq[0]
    if base == "USD":
        return amount
    rate = [float(v) for t, v, c in rows if t == "ExchangeRate" and c == "USD"]
    if not rate or rate[0] <= 0:
        raise ValueError(f"no USD exchange rate for base currency {base}")
    return amount / rate[0]


class Broker:
    """Thin ib_async wrapper. Every connection is checked by ``assert_paper``."""

    def __init__(self, host: str = "127.0.0.1", port: int = 4002, client_id: int = 17,
                 allow_live: bool = False) -> None:
        self.host, self.port, self.client_id, self.allow_live = host, port, client_id, allow_live
        self.ib: Any = None

    def connect(self) -> Self:
        from ib_async import IB  # live extra

        self.ib = IB()
        self.ib.connect(self.host, self.port, clientId=self.client_id, timeout=15)
        try:
            assert_paper(self.ib.managedAccounts(), self.port, self.allow_live)
        except PermissionError:
            self.ib.disconnect()
            raise
        return self

    def disconnect(self) -> None:
        if self.ib is not None:
            self.ib.disconnect()

    def __enter__(self) -> Self:
        return self.connect()

    def __exit__(self, *exc: object) -> None:
        self.disconnect()

    def positions(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for p in self.ib.positions():
            if p.contract.secType == "STK" and int(p.position) != 0:
                out[p.contract.symbol] = out.get(p.contract.symbol, 0) + int(p.position)
        return dict(sorted(out.items()))

    def nav(self) -> float:
        return nav_usd((v.tag, v.value, v.currency) for v in self.ib.accountValues())

    def margin_values(self) -> list[tuple[str, str, str]]:
        return [(v.tag, v.value, v.currency) for v in self.ib.accountValues()]

    def entropy_refs_today(self) -> set[str]:
        """Order refs of any EntroPy order open now or executed today: any hit means this
        session already has a submission, whichever decision it came from."""
        refs = {t.order.orderRef for t in self.ib.reqAllOpenOrders()}
        refs |= {f.execution.orderRef for f in self.ib.reqExecutions()}
        return {r for r in refs if r and r.startswith("entropy-")}

    def closes(self, symbols: Sequence[str]) -> dict[str, float]:
        """IBKR's previous close per symbol (delayed data is used when not subscribed)."""
        from entropy.data.ibkr_bars import qualify

        self.ib.reqMarketDataType(4)
        contracts = list(qualify(self.ib, symbols).values())
        out = {}
        for ticker in self.ib.reqTickers(*contracts):
            close = float(ticker.close) if ticker.close is not None else float("nan")
            if math.isfinite(close) and close > 0:
                out[ticker.contract.symbol] = close
        return out

    def place_moc(self, orders: Sequence[Order], ref: str) -> list[Any]:
        from ib_async import Order as IbOrder

        from entropy.data.ibkr_bars import qualify

        contracts = qualify(self.ib, [o.symbol for o in orders])
        unknown = [o.symbol for o in orders if o.symbol not in contracts]
        if unknown:  # all-or-nothing: never leave a half-submitted rebalance
            raise RuntimeError(f"contracts did not qualify, nothing submitted: {unknown}")
        trades = []
        for o in orders:
            ib_order = IbOrder(action=o.action, totalQuantity=o.qty, orderType="MOC", tif="DAY", orderRef=ref)
            trades.append(self.ib.placeOrder(contracts[o.symbol], ib_order))
            log.info("placed MOC %s %d %s ref=%s", o.action, o.qty, o.symbol, ref)
        self.ib.sleep(3)  # let IBKR acknowledge or reject before statuses are read
        return trades
