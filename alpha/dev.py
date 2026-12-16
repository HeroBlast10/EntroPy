"""DEV orchestration: the preregistered trial grid (``stage=trials``) and the evaluation
(``stage=evaluate``): capacity, stresses, sub-periods, the bootstrap ladder, DSR and PBO over all
trials, factor and theme attribution, realized beta, and importance by theme. Diagnostics never
count as trials. Outputs go to ``research/alpha/results/dev`` (aggregates only).
"""
from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from alpha.data.store import DATA_ROOT
from alpha.evaluation.attribution import ff_attribution, realized_beta, theme_attribution, theme_returns
from alpha.evaluation.inference import deflated_sharpe_ratio, paired_block_bootstrap, pbo_cscv
from alpha.evaluation.metrics import summarize
from alpha.evaluation.report import fig_capacity, fig_ladder, fig_pnl, fig_themes, write_tables
from alpha.explog import LOG_PATH, latest_trials, read_log
from alpha.freeze import SELECT_NAV, TRIAL_GRID, select_frozen
from alpha.market import htb_proxy
from alpha.portfolio import RUNS_ROOT, RunContext, RunResult, run_strategy
from alpha.protocol import Gate
from alpha.runs import model_cfg, rung_pred_dir
from alpha.settings import Settings

log = logging.getLogger(__name__)

RUNG_MODEL = {"L0": "ew", "L1": "ridge", "L2": "lgbm", "L3": "mlp"}
SUB_PERIODS = ((1995, 2002), (2003, 2009), (2010, 2015))
ORDER = ("L0", "L1", "L2", "L3", "L4", "L5")
STRESS_SPREAD_CAP = 0.015  # 150 bp half-spread cap in the spread stress (protocol cap: 50 bp)
HTB_UNTIL = "2002-05-01"  # first month of Markit borrow data


@dataclass(frozen=True)
class DevPaths:
    log_path: Path = LOG_PATH
    runs_root: Path = RUNS_ROOT
    results: Path = Path("research/alpha/results/dev")
    ff_daily: Path = DATA_ROOT / "raw" / "ff_daily.parquet"


def trial_settings(base: Settings, trial: Mapping[str, Any]) -> Settings:
    """Settings for one grid point: rung, model group, target, lambda_tc and the L5 weight."""
    rung = str(trial["rung"])
    model = model_cfg(RUNG_MODEL[rung]) if rung in RUNG_MODEL else base.model
    portfolio = dataclasses.replace(base.portfolio, lambda_tc=float(trial["lambda_tc"]),
                                    w_alt=float(trial.get("w_alt", 0.0)))
    return dataclasses.replace(base, rung=rung, target=str(trial["target"]), model=model, portfolio=portfolio)


def shard_grid(grid: Sequence[Mapping[str, Any]], shard: str) -> list[Mapping[str, Any]]:
    """Grid entries for shard ``"i/n"`` (every n-th entry from i); the whole grid when empty."""
    if not shard:
        return list(grid)
    i, n = (int(x) for x in shard.split("/"))
    return [g for k, g in enumerate(grid) if k % n == i]


def preds_ready(pdir: Path, window: Sequence[int]) -> bool:
    return all((Path(pdir) / f"{y}.parquet").exists() for y in range(int(window[0]), int(window[1]) + 1))


def trials_stage(settings: Settings, gate: Gate, ctx: RunContext, paths: DevPaths = DevPaths(),
                 grid: Sequence[Mapping[str, Any]] = TRIAL_GRID,
                 pred_dir_for: Callable[[Settings], Path] = rung_pred_dir) -> list[RunResult]:
    """Run every grid point whose predictions exist (finished runs are reused, not re-logged)."""
    done = []
    for trial in grid:
        s = trial_settings(settings, trial)
        pdir = pred_dir_for(s)
        if not preds_ready(pdir, trial["window"]):
            log.warning("skip %s %s lambda %s: predictions missing in %s", s.rung, s.target,
                        trial["lambda_tc"], pdir)
            continue
        done.append(run_strategy(pdir, s, gate, nav=SELECT_NAV, window=tuple(trial["window"]), kind="trial",
                                 note="trial grid", ctx=ctx, log_path=paths.log_path, runs_root=paths.runs_root,
                                 reuse=True))
    return done


def _series(r: RunResult) -> pd.Series:
    return r.daily.set_index(pd.to_datetime(r.daily["date"]))["net_ret"]


def _slice(r: RunResult, lo: int, hi: int) -> RunResult | None:
    d = r.daily[(pd.to_datetime(r.daily["date"]).dt.year >= lo) & (pd.to_datetime(r.daily["date"]).dt.year <= hi)]
    return RunResult(r.config_hash, d, summarize(d)) if len(d) > 20 else None


def _trial_matrix(log_df: pd.DataFrame, runs_root: Path) -> pd.DataFrame:
    """Daily net returns of every DEV-window trial's newest run (the PBO matrix columns)."""
    trials = latest_trials(log_df)
    cols = {}
    for _, row in trials[trials["window"] == "dev"].iterrows():
        versions = json.loads(row["versions"]) if row["versions"] else {}
        path = Path(runs_root) / versions.get("run", f"{row['rung']}-{row['config_hash']}") / "daily.parquet"
        if path.exists():
            d = pd.read_parquet(path)
            cols[row["config_hash"]] = d.set_index(pd.to_datetime(d["date"]))["net_ret"]
    return pd.DataFrame(cols)


def trial_sharpes(log_df: pd.DataFrame) -> list[float]:
    """DEV net Sharpe of every distinct trial's newest run (N and the variance in the deflated SR)."""
    return [float(x) for x in latest_trials(log_df)["net_sharpe"]]


def importance_by_year(ctx: RunContext, selected: Mapping[str, Mapping[str, Any]], settings: Settings,
                       themes: Mapping[str, Sequence[str]], pred_dir_for: Callable[[Settings], Path],
                       years: tuple[int, int] | None = None) -> dict[str, pd.DataFrame]:
    """TreeSHAP (L2) and permutation (L3) importance by theme for every fold with a saved model."""
    from alpha.data.jkp import CHARS
    from alpha.evaluation.importance import permutation_by_theme, shap_by_theme
    from alpha.models.gbm import LGBMModel
    from alpha.models.mlp import MLPModel
    from alpha.train import fold_data, make_folds

    out: dict[str, pd.DataFrame] = {}
    for rung, loader, measure in (("L2", LGBMModel.load, shap_by_theme), ("L3", MLPModel.load, permutation_by_theme)):
        if rung not in selected:
            continue
        s = trial_settings(settings, {**selected[rung], "rung": rung})
        pdir, target = pred_dir_for(s), f"target_{s.target}"
        rows = {}
        lo, hi = years or selected[rung]["config"]["window"]
        panel = ctx.panel[ctx.panel[target].notna()]
        for fold in make_folds(range(int(lo), int(hi) + 1)):
            model_file = next(iter(Path(pdir).glob(f"model_{fold.year}.*")), None)
            if model_file is None:
                continue
            data = fold_data(panel, fold, "test", [c for c in CHARS if c in panel], target)
            rows[fold.year] = measure(loader(Path(pdir) / f"model_{fold.year}"), data, themes)
        if rows:
            out[rung] = pd.DataFrame(rows).T
    return out


def predictive_table(ctx: RunContext, selected: Mapping[str, Mapping[str, Any]], settings: Settings, gate: Gate,
                     pred_dir_for: Callable[[Settings], Path], windows: Mapping[str, tuple[int, int]]) -> pd.DataFrame:
    """Per rung: rank IC/ICIR, OOS R^2, IC by size, EW/VW decile spreads and the rank-weighted reference book.

    Spec 4.11 (predictive metrics) and 4.12 item 4 (reference portfolios), on the trading universe.
    """
    from alpha.backtest import EngineCfg, run, signal_map
    from alpha.evaluation.metrics import predictive
    from alpha.reference import decile_spread, make_reference_rebalancer
    from alpha.runs import target_col
    from alpha.train import load_predictions

    trading = ctx.panel[ctx.panel["in_trading"].astype(bool)] if "in_trading" in ctx.panel else ctx.panel
    rows = []
    for rung, (lo, hi) in windows.items():
        base = trial_settings(settings, {**selected[rung], "rung": rung})
        preds = load_predictions(pred_dir_for(base), range(lo, hi + 1), gate)
        stats = predictive(preds, trading, target_col(base))
        row: dict[str, Any] = {"rung": rung, "window": f"{lo}-{hi}",
                               **{k: stats[k] for k in ("ic_mean", "icir", "r2_oos", "n_months")},
                               **{f"ic_{g}": stats["ic_by_size"].get(g, float("nan")) for g in ("small", "large", "mega")}}
        for w in ("ew", "vw"):
            spread = decile_spread(preds, trading, w)
            row[f"decile_{w}_mean_m"] = float(spread.mean())
            row[f"decile_{w}_sharpe"] = float(spread.mean() / spread.std() * 12 ** 0.5)
        day_to_eom = {d: e for e, d in signal_map(ctx.market.dates, preds["eom"].unique()).items()}
        daily = run(ctx.market, make_reference_rebalancer(preds, ctx.panel, day_to_eom), sorted(day_to_eom),
                    EngineCfg(nav_usd=SELECT_NAV, cost=base.costs), start=f"{lo}-01-01", end=f"{hi}-12-31")
        ref = summarize(daily)
        rows.append(row | {"ref_net_sharpe": ref["net_sharpe"], "ref_gross_sharpe": ref["gross_sharpe"]})
    return pd.DataFrame(rows)


def evaluate_stage(settings: Settings, gate: Gate, ctx: RunContext, paths: DevPaths = DevPaths(),
                   pred_dir_for: Callable[[Settings], Path] = rung_pred_dir,
                   themes: Mapping[str, Sequence[str]] | None = None, *,
                   selected: Mapping[str, Mapping[str, Any]] | None = None, extend_to: int | None = None,
                   report_window: tuple[int, int] | None = None,
                   selected_kind: Literal["trial", "diagnostic"] = "trial") -> dict[str, Any]:
    """Diagnostics for each rung's selected (or frozen) configuration; writes tables, figures and a summary.

    DEV: selections come from the log and metrics cover each config's own window. TEST: pass the
    frozen ``selected``, ``extend_to`` (last holding year), ``report_window`` (metrics window) and
    ``selected_kind="diagnostic"`` so nothing counts as a trial.
    """
    log_df = read_log(paths.log_path)
    selected = dict(selected) if selected is not None else select_frozen(log_df)
    if not selected:
        raise RuntimeError("no DEV trials in the log; run stage=trials first")

    def again(rung: str, kind: Literal["trial", "diagnostic"], note: str, s: Settings | None = None,
              nav: float = SELECT_NAV, lag: int = 1, c: RunContext | None = None) -> RunResult:
        sel = selected[rung]
        base = s or trial_settings(settings, {**sel, "rung": rung})
        lo, hi = sel["config"]["window"]
        hi = extend_to or hi
        return run_strategy(pred_dir_for(base), base, gate, nav=nav, window=(int(lo), int(hi)), kind=kind, note=note,
                            ctx=c or ctx, lag=lag, log_path=paths.log_path, runs_root=paths.runs_root, reuse=True)

    def view(r: RunResult) -> RunResult:
        if report_window is None:
            return r
        part = _slice(r, *report_window)
        return part if part is not None else r

    full = {r: again(r, selected_kind, "selected") for r in ORDER if r in selected}
    results = {r: view(res) for r, res in full.items()}
    head = "L4" if "L4" in results else list(results)[-1]
    hs = trial_settings(settings, {**selected[head], "rung": head})
    capacity = {nav: view(again(head, "diagnostic", f"capacity {nav:.0e}", nav=nav)) for nav in settings.eval.capacity_navs}
    stress: dict[str, RunResult] = {}
    for mult in (m for m in settings.eval.cost_stress if m != 1.0):
        s2 = dataclasses.replace(hs, costs=dataclasses.replace(hs.costs, multiplier=mult))
        stress[f"cost_{mult:g}x"] = view(again(head, "diagnostic", f"cost x{mult:g}", s=s2))
    for lag in (d for d in settings.eval.delays if d != 1):
        stress[f"delay_{lag}d"] = view(again(head, "diagnostic", f"delay {lag}d", lag=lag))
    stress["large_mega"] = view(again(head, "diagnostic", "large+mega only", s=dataclasses.replace(
        hs, universe=dataclasses.replace(hs.universe, size_groups=("large", "mega")))))
    stress["beta_neutral_off"] = view(again(head, "diagnostic", "beta-neutral off", s=dataclasses.replace(
        hs, portfolio=dataclasses.replace(hs.portfolio, beta_neutral=False))))
    m = ctx.market
    if m.half_spread_uncapped is not None:  # review I7: the 50 bp cap binds for half the pre-2001 trades
        wide = dataclasses.replace(m, half_spread=np.minimum(m.half_spread_uncapped, np.float32(STRESS_SPREAD_CAP)))
        stress["spread_cap_150bp"] = view(again(head, "diagnostic", "spread cap 150 bp", c=dataclasses.replace(
            ctx, market=wide, market_id=f"{ctx.market_id}-cap150")))
    if report_window is None and len(m.dates) and m.dates[0] < pd.Timestamp(HTB_UNTIL):
        htb = htb_proxy(m, ctx.panel, until=HTB_UNTIL)
        stress["htb_proxy_pre2002"] = view(again(head, "diagnostic", "hard-to-borrow proxy before Markit",
                                                 c=dataclasses.replace(ctx, market=htb, market_id=f"{ctx.market_id}-htb")))
    for lo, hi in (SUB_PERIODS if report_window is None else ()):
        part = _slice(results[head], lo, hi)
        if part is not None:
            stress[f"sub_{lo}_{hi}"] = part

    ladder_tests = {}
    present = [r for r in ORDER if r in results]
    for prev, cur in pairwise(present):
        ladder_tests[f"{cur}_vs_{prev}"] = paired_block_bootstrap(
            _series(results[cur]), _series(results[prev]), settings.eval.bootstrap_block, settings.eval.bootstrap_n)
    trial_sr = trial_sharpes(log_df)
    pbo: dict[str, Any] = {"pbo": float("nan")}
    if report_window is None:
        matrix = _trial_matrix(log_df, paths.runs_root)
        if matrix.shape[1] > 1:
            pbo = pbo_cscv(matrix, settings.eval.pbo_slices)
    summary: dict[str, Any] = {
        "selected": {r: {k: v for k, v in sel.items() if k != "config"} for r, sel in selected.items()},
        "headline": head, "n_trials": len(trial_sr), "report_window": report_window,
        "rung_summaries": {r: res.summary for r, res in results.items()},
        "dsr": deflated_sharpe_ratio(_series(results[head]), trial_sr or [0.0]),
        "pbo": pbo, "bootstrap_ladder": ladder_tests, "runs": {r: res.run for r, res in full.items()},
    }
    if Path(paths.ff_daily).exists():
        ff = pd.read_parquet(paths.ff_daily)
        summary["ff_attribution"] = ff_attribution(_series(results[head]), ff)
        summary["realized_beta"] = realized_beta(_series(results[head]), ff.set_index(pd.to_datetime(ff["date"]))["mktrf"])
    theme_loadings = None
    if themes:
        monthly = (1 + _series(results[head])).resample("ME").prod() - 1
        att = theme_attribution(monthly, theme_returns(ctx.panel, themes, gate))
        summary["theme_attribution"] = att
        theme_loadings = pd.Series({t: att.get(f"beta_{t}", float("nan")) for t in themes})

    out = Path(paths.results)
    importance = importance_by_year(ctx, selected, settings, themes, pred_dir_for, report_window) if themes else {}
    out.mkdir(parents=True, exist_ok=True)
    for rung, table in importance.items():
        table.to_csv(out / f"importance_{rung}.csv", lineterminator="\n")
    write_tables(results, out, capacity=capacity, stress=stress)
    windows = {r: report_window or (int(selected[r]["config"]["window"][0]),
                                    int(extend_to or selected[r]["config"]["window"][1])) for r in results}
    predictive_table(ctx, selected, settings, gate, pred_dir_for, windows).to_csv(
        out / "predictive.csv", index=False, lineterminator="\n")
    ladder = pd.read_csv(out / "ladder.csv")
    ladder["ci_low"] = ladder["net_sharpe"] - 1.96 * ladder["sharpe_se"]
    ladder["ci_high"] = ladder["net_sharpe"] + 1.96 * ladder["sharpe_se"]
    fig_ladder(ladder, out / "fig_ladder.png")
    fig_capacity(pd.read_csv(out / "capacity.csv"), out / "fig_capacity.png")
    fig_pnl({r: res.daily for r, res in full.items()}, pd.Timestamp(settings.splits.dev_last_day),
            out / "fig_pnl.png", headline=head)
    shap = importance.get("L2")
    if shap is not None and theme_loadings is not None:
        fig_themes(shap, theme_loadings, out / "fig_themes.png")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log.info("%s: headline %s net SR %.2f, DSR %.3f, PBO %s over %d trials", out.name, head,
             results[head].summary["net_sharpe"], summary["dsr"]["dsr"], summary["pbo"].get("pbo"), len(trial_sr))
    return summary
