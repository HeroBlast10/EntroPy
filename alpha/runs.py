"""Research stages that touch models and portfolios: ``train`` and ``reference``.

Every portfolio-level run is logged to ``research/alpha/experiment_log.csv`` (Task 3 rules).
"""
from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from alpha.backtest import EngineCfg, run, signal_map
from alpha.data.jkp import CHARS
from alpha.data.store import DATA_ROOT, write_parquet_atomic
from alpha.evaluation.metrics import predictive, summarize
from alpha.explog import LOG_PATH, log_run
from alpha.market import Market, load_market
from alpha.panel import load_monthly
from alpha.portfolio import RunContext, RunResult, run_strategy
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


COMPONENTS = {"L1": "ridge", "L2": "lgbm", "L3": "mlp"}


def model_cfg(name: str) -> ModelCfg:
    """A model group from ``conf/alpha/model/<name>.yaml``."""
    from omegaconf import OmegaConf

    from alpha.settings import CONF_DIR

    raw = OmegaConf.to_container(OmegaConf.load(CONF_DIR / "model" / f"{name}.yaml"), resolve=True)
    assert isinstance(raw, dict)
    return ModelCfg(name=str(raw["name"]), grid=tuple(dict(g) for g in raw.get("grid") or []),
                    fixed=dict(raw.get("fixed") or {}))


def component_dirs(settings: Settings) -> list[Path]:
    """Walk-forward caches of L1-L3 for the settings' target (the L4 ensemble's inputs)."""
    return [pred_dir(PRED_ROOT, rung, model_cfg(name), target_col(settings), CHARS)
            for rung, name in COMPONENTS.items()]


def train_stage(settings: Settings, gate: Gate) -> None:
    """Walk-forward for one rung over the DEV years (TEST years only through the TEST stage)."""
    lo, hi = settings.splits.dev_years
    if settings.rung == "L4":
        from alpha.models.ensemble import combine

        log.info("ensemble cached in %s", combine(component_dirs(settings), range(lo, hi + 1), gate, PRED_ROOT))
        return
    if settings.rung == "L5":
        from alpha.features_alt import overlay

        first = settings.splits.alt_dev_first_year
        out = overlay(l4_dir(settings), alt_monthly(gate), settings.portfolio.w_alt, range(first, hi + 1), gate, PRED_ROOT)
        log.info("overlay cached in %s", out)
        return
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
    trading = panel[panel["in_trading"]] if "in_trading" in panel else panel
    pred_stats = predictive(preds, trading, target_col(settings))
    deciles = {w: decile_spread(preds, trading, w) for w in ("ew", "vw")}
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


def risk_inputs(market: Market, panel: pd.DataFrame, gate: Gate,
                cache_dir: Path = DATA_ROOT / "panel", market_id: str = "") -> tuple[pd.DataFrame, np.ndarray]:
    """Daily factor returns and residuals, cached under a content key of the inputs and the risk code."""
    import hashlib

    from alpha.provenance import code_version, frame_digest
    from alpha.risk import factor_returns

    cols = ["eom", "permno", "me", "sector", *sorted(c for c in panel.columns if c.startswith("raw_"))]
    ret_id = market_id or hashlib.sha256(np.ascontiguousarray(market.ret).tobytes()
                                         + market.permnos.tobytes()).hexdigest()[:16]
    key = config_hash({"open": gate.is_open, "panel": frame_digest(panel, cols), "market": ret_id,
                       "days": [str(market.dates.min()), str(market.dates.max())], "code": code_version("risk.py")})
    fpath, rpath = Path(cache_dir) / f"fret_{key}.parquet", Path(cache_dir) / f"resid_{key}.npy"
    if fpath.exists() and rpath.exists():
        return pd.read_parquet(fpath).set_index("date"), np.load(rpath)
    fret, resid = factor_returns(market, panel)
    write_parquet_atomic(fret.reset_index(names="date"), fpath)
    np.save(rpath, resid)
    return fret, resid


def load_context(gate: Gate, market_file: str) -> RunContext:
    """Panel, market and risk inputs for the current gate."""
    from alpha.protocol import file_sha256

    path = DATA_ROOT / "panel" / market_file
    panel = load_monthly(gate)
    market = load_market(path, gate)
    market_id = file_sha256(path)[:12]
    fret, resid = risk_inputs(market, panel, gate, market_id=market_id)
    if "date" in fret.columns:
        fret = fret.set_index("date")
    return RunContext(panel=panel, market=market, fret=fret, resid=resid, market_id=market_id)


def l4_dir(settings: Settings) -> Path:
    """The L4 ensemble cache for the settings' target."""
    names = [d.name for d in component_dirs(settings)]
    return PRED_ROOT / f"L4-{config_hash({'rung': 'L4', 'components': names})}"


def rung_pred_dir(settings: Settings) -> Path:
    """Prediction directory of the settings' rung (L0-L3 walk-forward, L4 ensemble, L5 overlay)."""
    if settings.rung == "L4":
        return l4_dir(settings)
    if settings.rung == "L5":
        return PRED_ROOT / f"L5-{config_hash({'core': l4_dir(settings).name, 'w': settings.portfolio.w_alt})}"
    return pred_dir(PRED_ROOT, settings.rung, model_for(settings), target_col(settings), CHARS)


ALT_SOURCES = ("crsp_daily", "ff_daily", "ibes_link", "ibes_detu", "ibes_actu", "ibes_recddet", "optionm_link",
               "optionm_surface", "markit_monthly")


def alt_monthly(gate: Gate) -> pd.DataFrame:
    """The 14 alternative-data signals per panel row, cached under a key of their inputs and code."""
    from alpha.features_alt import build_alt_monthly
    from alpha.provenance import cached_frame, code_version, file_digest, frame_digest

    tag = "full" if gate.is_open else "dev"
    market_path = DATA_ROOT / "panel" / f"market_{tag}.npz"
    panel = load_monthly(gate)
    manifest = json.loads((DATA_ROOT / "manifest.json").read_text(encoding="utf-8"))
    key = {"open": gate.is_open, "panel": frame_digest(panel, ["eom", "permno"]), "market": file_digest(market_path),
           "raw": {n: manifest.get(n, {}).get("sha256", "") for n in ALT_SOURCES},
           "code": code_version("alt_events.py", "features_alt.py")}
    alt = cached_frame(DATA_ROOT / "panel" / f"alt_{tag}.parquet", key,
                       lambda: build_alt_monthly(DATA_ROOT, load_market(market_path, gate), panel, gate))
    return gate.clip_monthly(alt)


def backtest_stage(settings: Settings, gate: Gate, market_file: str) -> RunResult:
    """One optimizer run over the DEV years at the settings' NAV, logged as a diagnostic."""
    ctx = load_context(gate, market_file)
    return run_strategy(rung_pred_dir(settings), settings, gate, nav=settings.portfolio.nav_usd,
                        window=settings.splits.dev_years, kind="diagnostic", note="backtest stage", ctx=ctx)
