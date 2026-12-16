"""Typed, immutable run settings composed from the Hydra YAML in ``conf/alpha``.

Every number here is a protocol constant from the research design
(``plan/2026-12-15-entropy-alpha-research-design.md``); YAML overrides exist for the logged DEV
knobs (``target``, ``portfolio.lambda_tc``, ``portfolio.w_alt``) and for diagnostics.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

CONF_DIR = Path(__file__).resolve().parent.parent / "conf" / "alpha"


@dataclass(frozen=True)
class UniverseCfg:
    size_groups: tuple[str, ...] = ("small", "large", "mega")
    min_price: float = 5.0
    min_dolvol_usd: float = 1e6


@dataclass(frozen=True)
class SplitCfg:
    first_formation: str = "1972-01-31"
    dev_years: tuple[int, int] = (1995, 2015)
    test_years: tuple[int, int] = (2016, 2025)
    alt_dev_first_year: int = 2005
    dev_last_day: str = "2015-12-31"
    dev_last_formation: str = "2015-11-30"


@dataclass(frozen=True)
class PortfolioCfg:
    nav_usd: float = 1e8
    vol_target_ann: float = 0.10
    max_gross: float = 4.0
    max_weight: float = 0.015
    max_pos_adv: float = 0.20
    max_trade_adv: float = 0.10
    lambda_tc: float = 1.0
    htb_fee: float = 0.05
    impact_ref_adv: float = 0.01
    ic_clip: tuple[float, float] = (0.01, 0.10)
    w_alt: float = 0.0
    beta_neutral: bool = True


@dataclass(frozen=True)
class CostCfg:
    comm_bps: float = 0.5
    sec_fee_bps: float = 0.25
    impact_eta: float = 0.20
    financing_bps: float = 40.0
    multiplier: float = 1.0
    default_half_spread_bps: Mapping[str, float] = field(
        default_factory=lambda: {"mega": 2.0, "large": 5.0, "small": 15.0})
    default_borrow: Mapping[str, float] = field(
        default_factory=lambda: {"mega": 0.0025, "large": 0.0025, "small": 0.0075})
    spread_floor_bps: float = 1.0
    spread_cap_bps: float = 50.0


@dataclass(frozen=True)
class ModelCfg:
    name: str = "ridge"
    grid: tuple[Mapping[str, Any], ...] = ()
    fixed: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalCfg:
    capacity_navs: tuple[float, ...] = (1e7, 1e8, 5e8, 1e9, 2.5e9, 5e9)
    cost_stress: tuple[float, ...] = (1.0, 2.0, 3.0)
    delays: tuple[int, ...] = (0, 1, 2, 5)
    bootstrap_block: int = 21
    bootstrap_n: int = 10_000
    pbo_slices: int = 16
    nw_lags_daily: int = 5
    nw_lags_monthly: int = 3


@dataclass(frozen=True)
class Settings:
    stage: str
    rung: str = "L1"
    target: str = "demeaned"
    source: str = ""
    universe: UniverseCfg = field(default_factory=UniverseCfg)
    splits: SplitCfg = field(default_factory=SplitCfg)
    portfolio: PortfolioCfg = field(default_factory=PortfolioCfg)
    costs: CostCfg = field(default_factory=CostCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)


def _tuples(value: Any) -> Any:
    """Turn YAML lists into tuples (recursively) so frozen settings stay hashable-ish."""
    if isinstance(value, list):
        return tuple(_tuples(v) for v in value)
    if isinstance(value, dict):
        return {k: _tuples(v) for k, v in value.items()}
    return value


def _build(cls: type, raw: Mapping[str, Any] | None) -> Any:
    raw = dict(raw or {})
    return cls(**{k: _tuples(v) for k, v in raw.items()})


def _model(raw: Mapping[str, Any] | None) -> ModelCfg:
    raw = dict(raw or {})
    grid: Sequence[Mapping[str, Any]] = raw.get("grid") or []
    return ModelCfg(name=str(raw.get("name", "ridge")),
                    grid=tuple(dict(g) for g in grid),
                    fixed=dict(raw.get("fixed") or {}))


def load_settings(cfg: DictConfig) -> Settings:
    """Resolve a composed Hydra config into frozen :class:`Settings`."""
    raw = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(raw, dict)
    return Settings(
        stage=str(raw["stage"]),
        rung=str(raw.get("rung", "L1")),
        target=str(raw.get("target", "demeaned")),
        source=str(raw.get("source", "") or ""),
        universe=_build(UniverseCfg, raw.get("universe")),
        splits=_build(SplitCfg, raw.get("splits")),
        portfolio=_build(PortfolioCfg, raw.get("portfolio")),
        costs=_build(CostCfg, raw.get("costs")),
        model=_model(raw.get("model")),
        eval=_build(EvalCfg, raw.get("eval")),
    )
