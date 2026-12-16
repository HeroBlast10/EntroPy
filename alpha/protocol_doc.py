"""Step-0 protocol: write ``research/alpha/protocol.json`` before any model result exists.

Run ``python -m alpha.protocol_doc`` with ``WRDS_USERNAME`` set. It applies the preregistered
holdout rule with a count-only query (no returns are read) and records every rule the later
stages must follow.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from alpha.data.jkp import BASE_FILTER, MSCI_DEVELOPED_EX_US, TABLE
from alpha.explog import TRIAL_BUDGET
from alpha.features_alt import ALT_SIGNALS
from alpha.protocol import file_sha256
from alpha.settings import CONF_DIR, Settings

log = logging.getLogger(__name__)

PROTOCOL_PATH = Path("research/alpha/protocol.json")
DEV_FLOOR = 0.5
LAMBDA_TC_GRID = [0.5, 1.0, 2.0]
W_ALT_GRID = [0.0, 0.25, 0.5]
LADDER = [
    {"rung": "L0", "model": "ew", "what": "equal weight of the 13 JKP theme composites; signs from train-window IC"},
    {"rung": "L1", "model": "ridge", "what": "ridge on the 153 ranked characteristics"},
    {"rung": "L2", "model": "lgbm", "what": "LightGBM, L2 loss, early stopping on validation"},
    {"rung": "L3", "model": "mlp", "what": "GKX NN3-style MLP (32-16-8), 10-seed average"},
    {"rung": "L4", "model": "ensemble", "what": "mean of monthly z-scores of L1, L2, L3"},
    {"rung": "L5", "model": "overlay", "what": "z(L4) + w * z(EW of analyst/options/short-lending composites)"},
]


def _grids() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path in sorted((CONF_DIR / "model").glob("*.yaml")):
        cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        assert isinstance(cfg, dict)
        out[str(cfg["name"])] = {"grid": cfg.get("grid") or [], "fixed": cfg.get("fixed") or {}}
    return out


def build_protocol(settings: Settings, holdout: Sequence[str]) -> dict[str, Any]:
    """Every preregistered rule as one JSON-native dict (tuples become lists)."""
    asdict = dataclasses.asdict
    proto = {
        "version": "1.0",
        "design": "plan/2026-12-15-entropy-alpha-research-design.md (owner-approved 2026-12-15)",
        "universe": {**asdict(settings.universe), "source": TABLE, "filter": BASE_FILTER,
                     "rule": "decided at eom t with time-t data only; delisted names kept via CRSP returns"},
        "splits": {**asdict(settings.splits),
                   "folds": "for holding year Y: train targets realized 1972-02..Dec Y-6, validation "
                            "Jan Y-5..Dec Y-1, OOS formation Dec Y-1..Nov Y; yearly expanding refit; "
                            "train/valid rows restricted to the trading universe",
                   "windows": {"dev": [1995, 2015], "alt_dev": [2005, 2015], "test": [2016, 2025]}},
        "target": {"column": "ret_exc_lead1m", "default": "demeaned: winsorize 1/99 within month, demean",
                   "alternative": "rank_gauss", "free_knob": True},
        "ladder": LADDER,
        "grids": _grids(),
        "portfolio": {**asdict(settings.portfolio),
                      "free_knobs": {"lambda_tc": LAMBDA_TC_GRID, "w_alt": W_ALT_GRID,
                                     "target": ["demeaned", "rank_gauss"]},
                      "alpha": "IC_valid (clipped) * sqrt(21 * D_i) * z_i, one-month horizon",
                      "constraints": "dollar-, beta- and 11-GICS-sector-neutral; vol target by bisection"},
        "costs": {**asdict(settings.costs),
                  "half_spread_hierarchy": ["TAQ effective", "CRSP quoted", "Abdi-Ranaldo", "size default"],
                  "accounting": "constant AUM; one daily mark-to-market engine; execution at t+1 close"},
        "evaluation": asdict(settings.eval),
        "trial_budget": TRIAL_BUDGET,
        "trial_grid": "L0: lambda_tc x3; L1-L4: target x lambda_tc (6 each); "
                      "L5: w in {0.25, 0.5} x target x lambda_tc (12) = 39 trials",
        "headline_rule": {"rung": "L4", "selection": "highest DEV net Sharpe at $100M among L4 trials",
                          "secondary": "L5, selected the same way on alt_dev",
                          "challengers": "L0-L5 and the reference portfolios run frozen on TEST"},
        "dev_floor": DEV_FLOOR,
        "holdout_rule": {"markets": list(MSCI_DEVELOPED_EX_US), "min_count": 150, "eom": "2010-12-31",
                         "size_groups": ["small", "large", "mega"], "window": [1995, 2025],
                         "method": "apply the US model fitted for year Y; monthly rank-weighted, "
                                   "sector-neutral portfolios; flat costs mega/large/small 10/20/40 bp"},
        "holdout_countries": sorted(holdout),
        "reporting_rule": "every preregistered metric is reported whatever the outcome; anything after the "
                          "TEST unlock is labelled a post-unlock diagnostic and never quoted as out-of-sample",
        "borrowed_signals": [{"name": n, "family": f, "sign": s} for n, f, s in ALT_SIGNALS],
    }
    return dict(json.loads(json.dumps(proto)))


def write_protocol(path: Path, protocol: dict[str, Any]) -> str:
    """Write canonical JSON and return the file's sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return file_sha256(path)


def main() -> None:
    """Apply the holdout rule on WRDS (counts only) and write the protocol."""
    from alpha.data.jkp import holdout_countries
    from alpha.data.wrds import connect

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    session = connect()
    try:
        holdout = holdout_countries(session)
    finally:
        session.close()
    log.info("holdout countries: %s", " ".join(holdout))
    sha = write_protocol(PROTOCOL_PATH, build_protocol(Settings(stage="protocol"), holdout))
    log.info("wrote %s (sha256 %s)", PROTOCOL_PATH, sha)


if __name__ == "__main__":
    main()
