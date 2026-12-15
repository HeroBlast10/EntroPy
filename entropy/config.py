"""Frozen strategy, signal, cost and research parameters: the preregistered specification.

Every number that can change a result lives here, so one hash identifies a run.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SignalSpec:
    est_window: int = 756      # CAPM estimation window ends at t - skip
    skip: int = 21
    form_window: int = 252     # residual formation window ends at t - skip
    high_window: int = 252
    vol_window: int = 252
    min_obs_frac: float = 0.9  # minimum share of valid returns in any window


@dataclass(frozen=True)
class StrategySpec:
    n_buy: int = 15
    n_hold: int = 45
    long_gross: float = 0.80
    min_price: float = 10.0
    max_entry_price: float = 250.0
    min_trade_usd: float = 150.0
    min_history: int = 777
    beta_weight: float = 0.6
    beta_window: int = 252
    hedge_band: float = 0.05
    max_gross: float = 1.70
    max_name: float = 0.10
    max_order: float = 0.15
    cadence: str = "weekly"    # "weekly" or "biweekly"


@dataclass(frozen=True)
class CostModel:
    per_share: float = 0.0035
    min_per_order: float = 0.35
    max_pct_of_value: float = 0.01
    pass_through_per_share: float = 0.0015
    sec_fee_rate: float = 0.0000278
    slippage_bps: float = 0.0
    borrow_rate_annual: float = 0.003
    withholding_rate: float = 0.30
    impact_coef: float = 1.0
    auction_volume_share: float = 0.10
    adv_window: int = 20
    sigma_window: int = 60
    cost_multiplier: float = 1.0


@dataclass(frozen=True)
class ResearchSpec:
    start: str = "2001-01-01"
    end: str = "2025-12-31"
    nav0: float = 15_000.0
    aum_grid: tuple[float, ...] = (5e3, 1.5e4, 5e4, 2.5e5, 1e6, 1e7, 1e8, 1e9)
    grid_n_buy: tuple[int, ...] = (10, 15, 25)
    grid_band_mult: tuple[int, ...] = (2, 3)
    grid_cadence: tuple[str, ...] = ("weekly", "biweekly")
    subperiods: tuple[tuple[str, str], ...] = (
        ("2001-01-01", "2008-12-31"), ("2009-01-01", "2016-12-31"), ("2017-01-01", "2025-12-31"))
    gate_sharpe: float = 0.3
    gate_nw_t: float = 1.5
    gate_positive_subperiods: int = 2


SECTIONS: dict[str, type] = {"strategy": StrategySpec, "signals": SignalSpec,
                             "costs": CostModel, "research": ResearchSpec}


@dataclass(frozen=True)
class Config:
    strategy: StrategySpec = field(default_factory=StrategySpec)
    signals: SignalSpec = field(default_factory=SignalSpec)
    costs: CostModel = field(default_factory=CostModel)
    research: ResearchSpec = field(default_factory=ResearchSpec)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def spec_hash(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), default=list)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _tupled(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_tupled(v) for v in value)
    return value


def load_config(path: Path | str | None = None) -> Config:
    """Defaults overridden by a YAML file; unknown sections or keys are rejected."""
    if path is None:
        return Config()
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown_sections = set(raw) - set(SECTIONS)
    if unknown_sections:
        raise ValueError(f"Unknown config sections: {sorted(unknown_sections)}")
    built = {}
    for name, cls in SECTIONS.items():
        values = raw.get(name) or {}
        allowed = {f.name for f in fields(cls)}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown keys in '{name}': {sorted(unknown)}")
        built[name] = cls(**{k: _tupled(v) for k, v in values.items()})
    return Config(**built)
