"""Research stages that touch models and portfolios: ``train`` and ``reference``.

Every portfolio-level run is logged to ``research/alpha/experiment_log.csv`` (Task 3 rules).
"""
from __future__ import annotations

import dataclasses
import json
import logging

from alpha.backtest import EngineCfg, run, signal_map
from alpha.data.jkp import CHARS
from alpha.data.store import DATA_ROOT, write_parquet_atomic
from alpha.evaluation.metrics import predictive, summarize
from alpha.explog import LOG_PATH, log_run
from alpha.market import load_market
from alpha.panel import load_monthly
from alpha.protocol import Gate, config_hash
from alpha.reference import decile_spread, make_reference_rebalancer
from alpha.settings import ModelCfg, Settings
from alpha.train import load_predictions, pred_dir, walk_forward

log = logging.getLogger(__name__)

PRED_ROOT = DATA_ROOT / "preds"
RUNS_ROOT = DATA_ROOT / "runs"


def window_label(years: tuple[int, int]) -> str:
    """Log window names used by the selection rule."""
    return {(1995, 2015): "dev", (2005, 2015): "alt_dev", (2016, 2025): "test"}.get(
        (int(years[0]), int(years[1])), f"{years[0]}-{years[1]}")


def model_for(settings: Settings) -> ModelCfg:
    """The settings' model, with the theme partition injected for the EW rung."""
    if settings.model.name != "ew":
        return settings.model
    from alpha.themes import load_themes

    return dataclasses.replace(settings.model, fixed={**dict(settings.model.fixed), "themes": load_themes()})


def target_col(settings: Settings) -> str:
    return f"target_{settings.target}"


def train_stage(settings: Settings, gate: Gate) -> None:
    """Walk-forward for one rung over the DEV years (TEST years only through the TEST stage)."""
    lo, hi = settings.splits.dev_years
    out = walk_forward(load_monthly(gate), rung=settings.rung, model=model_for(settings),
                       target_col=target_col(settings), years=range(lo, hi + 1), features=CHARS,
                       out_root=PRED_ROOT, gate=gate)
    log.info("predictions cached in %s", out)


def reference_stage(settings: Settings, gate: Gate, market_file: str) -> None:
    """Rank-weighted neutral book and decile spreads for one rung's DEV predictions (diagnostic)."""
    lo, hi = settings.splits.dev_years
    years = range(lo, hi + 1)
    panel = load_monthly(gate)
    pdir = pred_dir(PRED_ROOT, settings.rung, model_for(settings), target_col(settings), CHARS)
    preds = load_predictions(pdir, years, gate)
    market = load_market(DATA_ROOT / "panel" / market_file, gate)
    day_to_eom = {d: e for e, d in signal_map(market.dates, preds["eom"].unique()).items()}
    cfg = EngineCfg(nav_usd=settings.portfolio.nav_usd, cost=settings.costs)
    daily = run(market, make_reference_rebalancer(preds, panel, day_to_eom), sorted(day_to_eom), cfg,
                start=f"{lo}-01-01", end=f"{hi}-12-31")
    summary = summarize(daily)
    pred_stats = predictive(preds, panel, target_col(settings))
    deciles = {w: decile_spread(preds, panel, w) for w in ("ew", "vw")}
    config = {"kind": "reference_rank_weighted", "preds": pdir.name, "nav": cfg.nav_usd,
              "costs": dataclasses.asdict(settings.costs)}
    run_dir = RUNS_ROOT / f"ref-{config_hash(config)}"
    write_parquet_atomic(daily, run_dir / "daily.parquet")
    stats = {f"decile_{w}_mean_m": float(s.mean()) for w, s in deciles.items()}
    stats |= {f"decile_{w}_sharpe": float(s.mean() / s.std() * 12 ** 0.5) for w, s in deciles.items()}
    (run_dir / "summary.json").write_text(json.dumps({"summary": summary, "predictive": pred_stats,
                                                      "deciles": stats}, indent=2, default=str), encoding="utf-8")
    log_run(LOG_PATH, kind="diagnostic", rung=settings.rung, config=config, metrics={
        "net_sharpe": summary["net_sharpe"], "gross_sharpe": summary["gross_sharpe"],
        "ann_net_ret": summary["ann_net_return"], "ann_vol": summary["ann_vol"],
        "max_dd": summary["max_drawdown"], "turnover": summary["ann_turnover"],
        "cost_bps": summary["total_cost_bps_ann"]}, window=window_label((lo, hi)), note="reference rank-weighted")
    log.info("%s reference: net SR %.2f gross SR %.2f; IC %.4f; decile EW mean %.4f/m (SR %.2f)",
             settings.rung, summary["net_sharpe"], summary["gross_sharpe"], pred_stats["ic_mean"],
             stats["decile_ew_mean_m"], stats["decile_ew_sharpe"])
