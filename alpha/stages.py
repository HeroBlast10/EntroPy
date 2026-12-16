"""Stage dispatch for ``python -m alpha stage=<name>``.

Every stage builds its :class:`~alpha.protocol.Gate` here: locked (DEV, US only) unless the env var
``ALPHA_UNLOCK`` carries the sha256 of ``research/alpha/freeze.json`` and the code is unchanged.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from alpha.data.store import DATA_ROOT
from alpha.protocol import Gate
from alpha.settings import Settings

log = logging.getLogger(__name__)

FREEZE_PATH = Path("research/alpha/freeze.json")
CODE_ROOTS = (Path("alpha"), Path("conf/alpha"))


def make_gate(settings: Settings) -> Gate:
    """Locked DEV gate, or the unlocked gate when ``ALPHA_UNLOCK`` is set."""
    token = os.environ.get("ALPHA_UNLOCK")
    if not token:
        return Gate.dev(settings.splits)
    return Gate.unlocked(settings.splits, token, FREEZE_PATH, CODE_ROOTS)


def _pull_alt(session: object) -> list[Path]:
    """TAQ, Markit, IBES and OptionMetrics for every PERMNO with a JKP row since 2001."""
    from alpha.data import alt_pull, crsp

    jkp = pd.read_parquet(DATA_ROOT / "raw" / "jkp_us.parquet", columns=["permno", "eom"])
    recent = jkp[pd.to_datetime(jkp["eom"]).dt.year >= 2001]
    permnos = sorted(int(p) for p in recent["permno"].dropna().unique())
    daily = pd.read_parquet(DATA_ROOT / "raw" / "crsp_daily.parquet", columns=["permno", "date", "cusip"])
    cmap = alt_pull.cusip_map(daily)
    cusips = {int(y): sorted(g["cusip8"].unique()) for y, g in cmap.groupby(cmap["month"].dt.year)}
    paths = [alt_pull.pull_taq_monthly(session, DATA_ROOT, crsp.permnos_by_year(recent, first=2003)),
             alt_pull.pull_markit_monthly(session, DATA_ROOT, cusips)]
    paths += alt_pull.pull_ibes(session, DATA_ROOT, permnos)
    paths += alt_pull.pull_optionm(session, DATA_ROOT, permnos)
    return paths


def _pull(settings: Settings) -> None:
    from alpha.data import crsp, jkp

    sources: dict[str, Callable[..., object]] = {
        "jkp_us": lambda s: jkp.pull_jkp(s, DATA_ROOT),
        "crsp": lambda s: crsp.pull_crsp_daily(s, DATA_ROOT, crsp.permnos_by_year(
            pd.read_parquet(DATA_ROOT / "raw" / "jkp_us.parquet", columns=["permno", "eom"]))),
        "ff": lambda s: crsp.pull_ff(s, DATA_ROOT),
        "gics": lambda s: crsp.pull_gics_hist(s, DATA_ROOT),
        "alt": _pull_alt,
    }
    if settings.source not in sources:
        raise ValueError(f"unknown pull source {settings.source!r}; choose from {sorted(sources)}")
    from alpha.data.wrds import connect

    session = connect()
    try:
        result = sources[settings.source](session)
    finally:
        session.close()
    log.info("pull %s done: %s", settings.source, result)


def _panel(settings: Settings) -> None:
    """Build ``data/alpha/panel/monthly.parquet`` (all years; loaders apply the gate)."""
    from alpha.data.store import write_parquet_atomic
    from alpha.panel import PANEL_PATH, build_monthly_panel

    jkp = pd.read_parquet(DATA_ROOT / "raw" / "jkp_us.parquet")
    hist_path = DATA_ROOT / "raw" / "gics_hist.parquet"
    hist = pd.read_parquet(hist_path) if hist_path.exists() else None
    panel = build_monthly_panel(jkp, settings.universe, hist)
    info = write_parquet_atomic(panel, PANEL_PATH)
    counts = panel.groupby("eom").size().rename("rows")
    counts.to_csv(PANEL_PATH.parent / "coverage.csv")
    early = counts[counts.index >= "1972-01-01"]
    log.info("panel: %d rows, sha %s; rows at 2015-12: %d; min rows/month since 1972: %d; sector -1 share: %.4f",
             info["rows"], info["sha256"][:12], int(counts.get(pd.Timestamp("2015-12-31"), 0)),
             int(early.min()), float((panel["sector"] == -1).mean()))


STAGES: dict[str, Callable[[Settings], None]] = {"pull": _pull, "panel": _panel}


def run_stage(settings: Settings) -> None:
    """Run ``settings.stage``."""
    if settings.stage not in STAGES:
        raise ValueError(f"unknown stage {settings.stage!r}; choose from {sorted(STAGES)}")
    STAGES[settings.stage](settings)
