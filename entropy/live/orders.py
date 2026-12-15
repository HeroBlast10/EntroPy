"""Decision files (hashed, git-committed before submission), order diffs and pre-trade checks."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from entropy.config import Config
from entropy.data.calendar import ET, moc_cutoff, next_session

HEDGE = "SPY"


@dataclass(frozen=True)
class Order:
    symbol: str
    action: str  # "BUY" | "SELL"
    qty: int


def _nonzero(book: Mapping[str, int]) -> dict[str, int]:
    return {s: int(q) for s, q in sorted(book.items()) if int(q) != 0}


def diff_orders(current: Mapping[str, int], targets: Mapping[str, int]) -> list[Order]:
    """Orders moving ``current`` to ``targets``: sells (incl. short sales) first, then buys."""
    deltas = {s: int(targets.get(s, 0)) - int(current.get(s, 0)) for s in sorted(set(current) | set(targets))}
    sells = [Order(s, "SELL", -d) for s, d in deltas.items() if d < 0]
    buys = [Order(s, "BUY", d) for s, d in deltas.items() if d > 0]
    return sells + buys


@dataclass(frozen=True)
class Decision:
    asof: str            # signal date (last session of the week), YYYY-MM-DD
    execution_date: str  # next session; MOC orders fill at its close
    spec_hash: str
    nav: float
    positions: dict[str, int]
    targets: dict[str, int]
    prices: dict[str, float]
    decision_hash: str

    @staticmethod
    def _payload(asof: str, execution_date: str, spec_hash: str, nav: float, positions: Mapping[str, int],
                 targets: Mapping[str, int], prices: Mapping[str, float]) -> dict[str, Any]:
        return {"asof": str(asof), "execution_date": str(execution_date), "spec_hash": str(spec_hash),
                "nav": round(float(nav), 2), "positions": _nonzero(positions),
                "targets": {s: int(q) for s, q in sorted(targets.items())},
                "prices": {s: round(float(p), 4) for s, p in sorted(prices.items())}}

    @staticmethod
    def _hash(payload: Mapping[str, Any]) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @classmethod
    def build(cls, asof: str, execution_date: str, spec_hash: str, nav: float, positions: Mapping[str, int],
              targets: Mapping[str, int], prices: Mapping[str, float]) -> Decision:
        payload = cls._payload(asof, execution_date, spec_hash, nav, positions, targets, prices)
        return cls(**payload, decision_hash=cls._hash(payload))

    @property
    def orders(self) -> list[Order]:
        return diff_orders(self.positions, self.targets)

    def write(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.asof}.json"
        body = {**self._payload(self.asof, self.execution_date, self.spec_hash, self.nav, self.positions,
                                self.targets, self.prices),
                "decision_hash": self.decision_hash,
                "orders": [[o.symbol, o.action, o.qty] for o in self.orders]}
        path.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> Decision:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        payload = cls._payload(data["asof"], data["execution_date"], data["spec_hash"], data["nav"],
                               data["positions"], data["targets"], data["prices"])
        if cls._hash(payload) != data.get("decision_hash"):
            raise ValueError(f"{path}: decision hash does not match its contents")
        return cls(**payload, decision_hash=data["decision_hash"])


def pretrade_checks(decision: Decision, live_positions: Mapping[str, int], now_et: pd.Timestamp,
                    cfg: Config) -> list[str]:
    """Reasons to refuse submission (empty list = OK)."""
    spec = cfg.strategy
    problems: list[str] = []
    execution = pd.Timestamp(decision.execution_date)
    now = pd.Timestamp(now_et).tz_convert(ET) if pd.Timestamp(now_et).tzinfo else pd.Timestamp(now_et, tz=ET)
    if _nonzero(live_positions) != _nonzero(decision.positions):
        problems.append("positions_changed")
    if next_session(pd.Timestamp(decision.asof)) != execution:
        problems.append("stale_decision")
    if now.tz_localize(None).normalize() != execution:
        problems.append("wrong_execution_date")
    if now >= moc_cutoff(execution):
        problems.append("past_moc_cutoff")
    nav = decision.nav
    missing = [s for s, q in decision.targets.items() if q != 0 and s not in decision.prices]
    missing += [o.symbol for o in decision.orders if o.symbol not in decision.prices and o.symbol not in missing]
    problems += [f"missing_price:{s}" for s in sorted(set(missing))]
    price = decision.prices
    for o in decision.orders:  # the hedge is bounded by the gross limit, not the per-order limit
        if o.symbol != HEDGE and o.symbol in price and o.qty * price[o.symbol] > spec.max_order * nav:
            problems.append(f"order_too_large:{o.symbol}")
    for s, q in decision.targets.items():
        if s != HEDGE and s in price and abs(q) * price[s] > spec.max_name * nav:
            problems.append(f"name_too_large:{s}")
    gross = sum(abs(q) * price[s] for s, q in decision.targets.items() if s in price)
    if gross > spec.max_gross * nav:
        problems.append("gross_exceeds_limit")
    return problems
