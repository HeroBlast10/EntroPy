"""Stage dispatch for ``python -m alpha stage=<name>``.

Every stage builds its :class:`~alpha.protocol.Gate` here: locked (DEV, US only) unless the env var
``ALPHA_UNLOCK`` carries the sha256 of ``research/alpha/freeze.json`` and the code is unchanged.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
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


def _pull_intl(session: object, settings: Settings) -> Path:
    """Holdout markets (protocol list); refused until the TEST unlock."""
    import json

    from alpha.data import jkp

    countries = json.loads(Path("research/alpha/protocol.json").read_text(encoding="utf-8"))["holdout_countries"]
    make_gate(settings).check_countries(countries)
    return jkp.pull_jkp(session, DATA_ROOT, countries=countries, years=range(1993, 2026), name="jkp_intl")


def _pull(settings: Settings) -> None:
    from alpha.data import crsp, jkp

    sources: dict[str, Callable[..., object]] = {
        "jkp_us": lambda s: jkp.pull_jkp(s, DATA_ROOT),
        "crsp": lambda s: crsp.pull_crsp_daily(s, DATA_ROOT, crsp.permnos_by_year(
            pd.read_parquet(DATA_ROOT / "raw" / "jkp_us.parquet", columns=["permno", "eom"]))),
        "ff": lambda s: crsp.pull_ff(s, DATA_ROOT),
        "gics": lambda s: crsp.pull_gics_hist(s, DATA_ROOT),
        "exch": lambda s: crsp.pull_exchange_hist(s, DATA_ROOT, sorted(
            pd.read_parquet(DATA_ROOT / "raw" / "crsp_daily.parquet", columns=["permno"])["permno"].unique())),
        "alt": _pull_alt,
        "jkp_intl": lambda s: _pull_intl(s, settings),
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


def market_path(gate: Gate) -> Path:
    """Daily arrays built under the DEV gate and under the open gate live in separate files."""
    return DATA_ROOT / "panel" / ("market_full.npz" if gate.is_open else "market_dev.npz")


def _market(settings: Settings) -> None:
    """Build the daily market arrays for the current gate."""
    from alpha.market import build_market, save_market
    from alpha.panel import load_monthly

    gate = make_gate(settings)
    m = build_market(DATA_ROOT, load_monthly(gate), gate, settings.portfolio.htb_fee, settings.costs)
    save_market(m, market_path(gate))
    hs = m.half_spread[m.tradable]
    log.info("market: %d days (%s..%s) x %d permnos; median half-spread %.2f bp; shortable share %.3f",
             len(m.dates), m.dates.min().date(), m.dates.max().date(), len(m.permnos),
             float(np.median(hs)) * 1e4, float(m.shortable[m.tradable].mean()))


def _train(settings: Settings) -> None:
    from alpha.runs import train_stage

    train_stage(settings, make_gate(settings))


def _reference(settings: Settings) -> None:
    from alpha.runs import reference_stage

    gate = make_gate(settings)
    reference_stage(settings, gate, market_path(gate).name)


def _backtest(settings: Settings) -> None:
    from alpha.runs import backtest_stage

    gate = make_gate(settings)
    backtest_stage(settings, gate, market_path(gate).name)


def _trials(settings: Settings) -> None:
    from alpha.dev import shard_grid, trials_stage
    from alpha.freeze import TRIAL_GRID
    from alpha.runs import load_context

    gate = make_gate(settings)
    grid = shard_grid(TRIAL_GRID, os.environ.get("ALPHA_SHARD", ""))
    trials_stage(settings, gate, load_context(gate, market_path(gate).name), grid=grid)


def _evaluate(settings: Settings) -> None:
    from alpha.dev import evaluate_stage
    from alpha.runs import load_context
    from alpha.themes import THEMES_PATH, load_themes

    gate = make_gate(settings)
    themes = load_themes() if THEMES_PATH.exists() else None
    evaluate_stage(settings, gate, load_context(gate, market_path(gate).name), themes=themes)


def _freeze(settings: Settings) -> None:
    """Write research/alpha/freeze.json from the log and the DEV evaluation (never overwrites)."""
    import json

    from alpha.explog import LOG_PATH, read_log
    from alpha.freeze import dev_floor_ok, pin_files, select_frozen, write_freeze
    from alpha.oos import PROTOCOL_PATH, prediction_files

    selected = select_frozen(read_log(LOG_PATH))
    if not dev_floor_ok(selected):
        raise RuntimeError("L4 DEV net Sharpe is below the preregistered floor: consult the owner before freezing")
    dev_path = Path("research/alpha/results/dev/summary.json")
    cuts_path = Path("research/alpha/cuts.json")
    sha = write_freeze(selected, LOG_PATH, json.loads(cuts_path.read_text()) if cuts_path.exists() else [],
                       FREEZE_PATH, CODE_ROOTS, json.loads(dev_path.read_text(encoding="utf-8")),
                       settings=settings, pins=pin_files(prediction_files(selected, settings)),
                       protocol=PROTOCOL_PATH)
    log.info("froze %s; TEST unlock token (sha256): %s", FREEZE_PATH, sha)


def _rehearse(settings: Settings) -> None:
    """DEV-only dry run of freeze -> test -> holdout -> report on the locked gate.

    2014-2015 stand in for the TEST years and the US JKP file for the holdout markets; outputs go to
    ``data/alpha/rehearsal`` with their own log. Finished DEV runs are reused from the runs root.
    """
    import dataclasses
    import shutil

    from alpha.evaluation.report import report_stage
    from alpha.explog import LOG_PATH, read_log
    from alpha.freeze import pin_files, select_frozen, write_freeze
    from alpha.oos import PROTOCOL_PATH, OosPaths, holdout_stage, prediction_files, run_test
    from alpha.protocol import LockError

    gate = make_gate(settings)
    if gate.is_open:
        raise LockError("rehearse runs on the locked gate only; unset ALPHA_UNLOCK")
    root = DATA_ROOT / "rehearsal"
    shutil.rmtree(root, ignore_errors=True)
    s = dataclasses.replace(settings, splits=dataclasses.replace(settings.splits, test_years=(2014, 2015)))
    selected = select_frozen(read_log(LOG_PATH))
    write_freeze(selected, LOG_PATH, [], root / "freeze.json", CODE_ROOTS, settings=s,
                 pins=pin_files(prediction_files(selected, s)), protocol=PROTOCOL_PATH)
    paths = OosPaths(freeze=root / "freeze.json", results=root / "results", log_path=root / "log.csv",
                     intl_source=DATA_ROOT / "raw" / "jkp_us.parquet")
    run_test(s, gate, market_path(gate).name, paths, rehearsal=True)
    holdout_stage(s, gate, paths, rehearsal=True)
    table = report_stage(paths.results, root / "figures")
    log.info("rehearsal complete: %d headline rows in %s", len(table), root / "figures")


def _report(settings: Settings) -> None:
    from alpha.evaluation.report import report_stage

    report_stage(Path("research/alpha/results"), Path("research/alpha/figures"))


def _test(settings: Settings) -> None:
    from alpha.oos import run_test

    gate = make_gate(settings)
    run_test(settings, gate, market_path(gate).name)


def _holdout(settings: Settings) -> None:
    from alpha.oos import holdout_stage

    holdout_stage(settings, make_gate(settings))


STAGES: dict[str, Callable[[Settings], None]] = {
    "pull": _pull, "panel": _panel, "market": _market, "train": _train, "reference": _reference,
    "backtest": _backtest, "trials": _trials, "evaluate": _evaluate, "test": _test, "holdout": _holdout,
    "freeze": _freeze, "rehearse": _rehearse, "report": _report}


def run_stage(settings: Settings) -> None:
    """Run ``settings.stage``."""
    if settings.stage not in STAGES:
        raise ValueError(f"unknown stage {settings.stage!r}; choose from {sorted(STAGES)}")
    STAGES[settings.stage](settings)
