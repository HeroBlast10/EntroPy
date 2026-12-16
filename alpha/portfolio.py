"""Optimizer-driven strategy: cached scores -> risk model -> OSQP -> daily engine -> logged run.

At each signal day the rebalancer builds the risk model on the eligible universe (plus names still
held), turns scores into one-month expected returns (Grinold: IC x residual vol x score), and solves
the vol-targeted cost-aware QP from the current drifted weights. Names that left the universe exit.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from alpha.backtest import EngineCfg, run, signal_map
from alpha.data.store import DATA_ROOT, write_parquet_atomic
from alpha.evaluation.metrics import summarize
from alpha.explog import LOG_PATH, log_run
from alpha.market import Market
from alpha.optimizer import OptimizerError, solve_vol_target
from alpha.protocol import Gate, config_hash
from alpha.risk import STYLE_FACTORS, estimate, exposures
from alpha.settings import Settings
from alpha.train import load_predictions

log = logging.getLogger(__name__)

RUNS_ROOT = DATA_ROOT / "runs"
Rebalancer = Callable[[pd.Timestamp, pd.Series], pd.Series]


@dataclass(frozen=True, eq=False)
class RunContext:
    """Data shared by many runs: monthly panel, daily market, factor returns and residuals."""

    panel: pd.DataFrame
    market: Market
    fret: pd.DataFrame
    resid: np.ndarray
    market_id: str = ""  # identity of the market arrays; part of every run directory's key


@dataclass(frozen=True, eq=False)
class RunResult:
    config_hash: str
    daily: pd.DataFrame
    summary: dict[str, Any]
    run: str = ""  # run directory name under the runs root


def expected_alpha(score: np.ndarray, ic: float, spec_var_daily: np.ndarray,
                   ic_clip: tuple[float, float]) -> np.ndarray:
    """One-month expected return: clip(IC) x sqrt(21 x specific daily variance) x score."""
    return float(np.clip(ic, *ic_clip)) * np.sqrt(21.0 * np.asarray(spec_var_daily)) * np.asarray(score)


def make_rebalancer(preds: pd.DataFrame, ctx: RunContext, settings: Settings, nav: float,
                    records: list[dict[str, Any]]) -> Rebalancer:
    """Rebalancer for the engine; appends one diagnostics row per call to ``records``."""
    m = ctx.market
    col = {p: j for j, p in enumerate(m.permnos)}
    day_index = {d: i for i, d in enumerate(m.dates)}
    day_to_eom = {d: e for e, d in signal_map(m.dates, preds["eom"].unique()).items()}
    scores = {e: g.set_index("permno") for e, g in preds.groupby("eom")}
    rows = {e: g.set_index("permno") for e, g in ctx.panel.groupby("eom")}
    pcfg = dataclasses.replace(settings.portfolio, nav_usd=nav)

    def rebalance(day: pd.Timestamp, current: pd.Series) -> pd.Series:
        eom = day_to_eom.get(day)
        if eom is None or eom not in scores or eom not in rows:
            return current * 0.0
        info = rows[eom]
        info = info[info["size_grp"].isin(settings.universe.size_groups) & info.index.isin(col)]
        if "in_trading" in info:
            info = info[info["in_trading"].astype(bool)]
        sc = scores[eom].reindex(info.index)
        info = info[sc["score"].notna()]
        held = current.index[current.abs() > 1e-12]
        names = np.array(sorted(set(info.index) | set(held)), dtype="int64")
        eligible = np.isin(names, info.index)
        x = exposures(info)
        risk = estimate(day, names, x, ctx.fret, ctx.resid, info["me"], m.permnos)
        score = sc["score"].reindex(names).fillna(0.0).to_numpy()
        ic = float(sc["ic"].iloc[0]) if len(sc) else 0.0
        alpha = np.where(eligible, expected_alpha(score, ic, risk.D, settings.portfolio.ic_clip), 0.0)
        h = info["me"].reindex(names).fillna(0.0).clip(lower=0).to_numpy()
        beta = risk.beta(h / h.sum()) if h.sum() > 0 else np.ones(len(names))
        t, j = day_index[day], np.array([col[p] for p in names])
        sectors = info["sector"].reindex(names).fillna(-1).to_numpy()
        try:
            w, gamma, vol = solve_vol_target(
                pcfg=pcfg, risk=risk, alpha=alpha,
                w_prev=current.reindex(names).fillna(0.0).to_numpy(), sectors=sectors, beta=beta,
                half_spread=m.half_spread[t, j].astype(float), adv_usd=m.adv_usd[t, j], sigma=m.sigma[t, j],
                shortable=m.shortable[t, j], eligible=eligible, ccfg=settings.costs, borrow=m.borrow[t, j].astype(float))
        except OptimizerError as exc:
            log.warning("%s: optimizer failed (%s); holding the current book", day.date(), exc)
            records.append({"date": day, "failed": True})
            return current
        adv_cap = pcfg.max_pos_adv * np.nan_to_num(m.adv_usd[t, j].astype(float), nan=5e6) / nav
        binding = (adv_cap < pcfg.max_weight) & (np.abs(w) >= 0.999 * adv_cap) & (np.abs(w) > 1e-9)
        style = risk.B[:, -len(STYLE_FACTORS):].T @ w
        sector_exp = pd.Series(w).groupby(sectors).sum().abs()
        records.append({"date": day, "failed": False, "gamma": gamma, "ex_ante_vol": vol, "n_names": int((np.abs(w) > 1e-9).sum()),
                        "share_at_adv_cap": float(binding.sum() / max((np.abs(w) > 1e-9).sum(), 1)),
                        "max_sector_exposure": float(sector_exp.max()) if len(sector_exp) else 0.0,
                        **{f"style_{s}": float(v) for s, v in zip(STYLE_FACTORS, style, strict=True)}})
        return pd.Series(w, index=names)

    return rebalance


def run_strategy(preds_dir: Path, settings: Settings, gate: Gate, *, nav: float, window: tuple[int, int],
                 kind: Literal["trial", "diagnostic"], note: str = "", ctx: RunContext, lag: int = 1,
                 preds: pd.DataFrame | None = None, log_path: Path = LOG_PATH,
                 runs_root: Path = RUNS_ROOT, reuse: bool = False) -> RunResult:
    """Backtest one configuration over holding years ``window`` and log it.

    ``config`` holds the trial's knobs and hashes to its identity. The run directory is keyed by the
    knobs plus the market and code versions, so ``reuse`` (load a finished run instead of re-running;
    not re-logged) never returns a run made on other data or code.
    """
    from alpha.provenance import code_version
    from alpha.runs import window_label

    lo, hi = window
    if preds is None:
        preds = load_predictions(preds_dir, range(lo, hi + 1), gate)
    preds = preds[(preds["eom"] >= pd.Timestamp(f"{lo - 1}-12-01")) & (preds["eom"] <= pd.Timestamp(f"{hi}-11-30"))]
    pcfg = dataclasses.replace(settings.portfolio, nav_usd=nav)
    cost = settings.costs
    config = {"rung": settings.rung, "preds": Path(preds_dir).name, "target": settings.target,
              "portfolio": dataclasses.asdict(pcfg), "costs": dataclasses.asdict(cost), "nav": nav,
              "size_groups": list(settings.universe.size_groups), "window": [lo, hi], "lag": lag}
    chash = config_hash(config)
    versions = {"market": ctx.market_id, "code": code_version(".")}
    run_dir = Path(runs_root) / f"{settings.rung}-{config_hash({**config, **versions})}"
    versions["run"] = run_dir.name
    if reuse and (run_dir / "summary.json").exists():
        saved = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        return RunResult(chash, pd.read_parquet(run_dir / "daily.parquet"), saved["summary"], run_dir.name)
    records: list[dict[str, Any]] = []
    rebalance = make_rebalancer(preds, ctx, settings, nav, records)
    days = sorted(signal_map(ctx.market.dates, preds["eom"].unique()).values())
    daily = run(ctx.market, rebalance, days, EngineCfg(execution_lag=lag, nav_usd=nav, cost=cost),
                start=pd.Timestamp(f"{lo}-01-01"), end=pd.Timestamp(f"{hi}-12-31"))
    reb = pd.DataFrame(records)
    summary = summarize(daily)
    if not reb.empty:
        summary |= {"optimizer_failures": int(reb["failed"].sum()) if "failed" in reb else 0,
                    "share_at_adv_cap": float(reb["share_at_adv_cap"].mean()),
                    "avg_ex_ante_vol": float(reb["ex_ante_vol"].mean()), "avg_names": float(reb["n_names"].mean()),
                    **{f"abs_style_{s}": float(reb[f"style_{s}"].abs().mean()) for s in STYLE_FACTORS}}
    write_parquet_atomic(daily, run_dir / "daily.parquet")
    write_parquet_atomic(reb, run_dir / "rebalances.parquet")
    (run_dir / "summary.json").write_text(json.dumps({"config": config, "summary": summary}, indent=2,
                                                     default=str), encoding="utf-8")
    log_run(log_path, kind=kind, rung=settings.rung, config=config, window=window_label(window), note=note,
            versions=versions, metrics={"net_sharpe": summary["net_sharpe"], "gross_sharpe": summary["gross_sharpe"],
                     "ann_net_ret": summary["ann_net_return"], "ann_vol": summary["ann_vol"],
                     "max_dd": summary["max_drawdown"], "turnover": summary["ann_turnover"],
                     "cost_bps": summary["total_cost_bps_ann"]})
    log.info("%s %s nav %.0e: net SR %.2f gross SR %.2f vol %.3f turnover %.1f cost %.0f bp",
             settings.rung, chash, nav, summary["net_sharpe"], summary["gross_sharpe"], summary["ann_vol"],
             summary["ann_turnover"], summary["total_cost_bps_ann"])
    return RunResult(chash, daily, summary, run_dir.name)
