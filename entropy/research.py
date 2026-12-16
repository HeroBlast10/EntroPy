"""One-shot preregistered research run: primary book, stresses, sub-periods, the
sensitivity grid (reported, never selected), the AUM study, attribution and the gate."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from entropy.backtest import COST_COLUMNS, BacktestResult, run_backtest
from entropy.config import Config
from entropy.data.calendar import signal_dates
from entropy.data.panel import Panel
from entropy.evaluation import attribution, deflated_sharpe, summarize
from entropy.signals import compute_scores

RESEARCH_SOURCES = tuple(Path("entropy") / name for name in (
    "config.py", "signals.py", "portfolio.py", "costs.py", "backtest.py", "evaluation.py",
    "research.py", "data/panel.py", "data/crsp.py", "data/calendar.py"))


def code_hash(paths) -> str:
    """SHA-256 over file names and contents (line endings normalized)."""
    h = hashlib.sha256()
    for path in sorted(Path(p) for p in paths):
        h.update(path.name.encode("utf-8") + b"\0")
        h.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def write_preregistration_record(path: Path, cfg: Config, sources) -> dict:
    rs = cfg.research
    record = {
        "created_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "spec_sha256": cfg.spec_hash(),
        "code_sha256": code_hash(sources),
        "sources": sorted(Path(p).as_posix() for p in sources),
        "n_trials": len(rs.grid_n_buy) * len(rs.grid_band_mult) * len(rs.grid_cadence),
        "config": cfg.to_dict(),
    }
    Path(path).write_text(json.dumps(record, indent=2, default=list), encoding="utf-8")
    return record


def check_preregistration(path: Path, cfg: Config, sources) -> list[str]:
    """Empty list when the current spec and code match the frozen record."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = []
    if record["spec_sha256"] != cfg.spec_hash():
        problems.append("spec_changed")
    if record["code_sha256"] != code_hash(sources):
        problems.append("code_changed")
    return problems


def _drags(res: BacktestResult) -> dict[str, float]:
    d = res.daily
    nav_prev = d["nav"].shift(1).fillna(d["nav"].iloc[0])
    years = len(d) / 252
    out = {f"drag_{c}": float((d[c] / nav_prev).sum() / years) for c in (*COST_COLUMNS, "withholding")}
    out["turnover_ann"] = float(d["turnover"].sum() / years)
    out["avg_names"] = float(d["n_names"].mean())
    out["gross_sharpe"] = summarize(d["gross_ret"])["sharpe"]
    return out


def _stats(res: BacktestResult) -> dict[str, float]:
    return summarize(res.daily["ret"]) | _drags(res)


def run_all(cfg: Config, panel: Panel, factors: pd.DataFrame, out_dir: Path,
            artifact_dir: Path | None = None, figures: bool = False) -> dict:
    rs = cfg.research
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    window = panel.dates[(panel.dates >= pd.Timestamp(rs.start)) & (panel.dates <= pd.Timestamp(rs.end))]
    weekly = signal_dates(window, "weekly")
    scores = compute_scores(panel, weekly, cfg.signals, min_history=cfg.strategy.min_history)

    def run(c: Config, nav0: float) -> BacktestResult:
        dates = signal_dates(window, c.strategy.cadence)
        return run_backtest(panel, scores.loc[dates], c, nav0, rs.start, rs.end)

    primary = run(cfg, rs.nav0)
    stress_2x = run(replace(cfg, costs=replace(cfg.costs, cost_multiplier=2.0)), rs.nav0)
    stress_slip = run(replace(cfg, costs=replace(cfg.costs, slippage_bps=5.0)), rs.nav0)
    stats = {"primary": _stats(primary), "cost_2x": _stats(stress_2x), "slippage_5bps": _stats(stress_slip)}
    summary: dict[str, object] = {
        "spec_hash": cfg.spec_hash(),
        "data_first_date": str(panel.dates[0].date()), "data_last_date": str(panel.dates[-1].date()),
        "n_signal_dates": len(weekly),
        **stats,
    }

    sub_rows = []
    for lo, hi in rs.subperiods:
        r = primary.daily["ret"].loc[lo:hi]
        if len(r) > 20:
            sub_rows.append({"start": lo, "end": hi} | summarize(r))
    subperiods = pd.DataFrame(sub_rows)

    grid_rows = []
    for n_buy in rs.grid_n_buy:
        for mult in rs.grid_band_mult:
            for cadence in rs.grid_cadence:
                c = replace(cfg, strategy=replace(cfg.strategy, n_buy=n_buy, n_hold=mult * n_buy, cadence=cadence))
                grid_rows.append({"n_buy": n_buy, "band_mult": mult, "cadence": cadence} | _stats(run(c, rs.nav0)))
    grid = pd.DataFrame(grid_rows)

    aum = pd.DataFrame([{"nav0": nav} | _stats(run(cfg, nav)) for nav in rs.aum_grid])

    factor_cols = [c for c in factors.columns if c != "rf"]
    attrib = attribution(primary.daily["ret"], factors[factor_cols])

    p = stats["primary"]
    sr_std = float(grid["sharpe"].std(ddof=1)) if len(grid) > 1 else 0.0
    dsr = deflated_sharpe(p["sharpe"], len(grid), sr_std, int(p["n_days"]), p["skew"], p["kurt"])
    positive = int((subperiods["sharpe"] > 0).sum()) if len(subperiods) else 0
    checks = {
        "sharpe": p["sharpe"] >= rs.gate_sharpe,
        "nw_t_weekly": p["nw_t_weekly"] >= rs.gate_nw_t,
        "positive_subperiods": positive >= rs.gate_positive_subperiods,
        "sharpe_at_2x_costs": stats["cost_2x"]["sharpe"] > 0,
    }
    gate = {"passed": bool(all(checks.values())), "checks": {k: bool(v) for k, v in checks.items()},
            "n_trials": len(grid), "grid_sharpe_std": sr_std, "deflated_sharpe": dsr,
            "positive_subperiods": positive}

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    subperiods.to_csv(out_dir / "subperiods.csv", index=False)
    grid.to_csv(out_dir / "grid.csv", index=False)
    aum.to_csv(out_dir / "aum.csv", index=False)
    (out_dir / "attribution.json").write_text(json.dumps(attrib, indent=2), encoding="utf-8")
    (out_dir / "gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    if artifact_dir is not None:
        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        primary.daily.to_parquet(artifact_dir / "primary_daily.parquet")
        primary.trades.to_parquet(artifact_dir / "primary_trades.parquet")
        scores.to_parquet(artifact_dir / "scores_weekly.parquet")
    if figures:
        _figures(primary, aum, out_dir)
    return {"primary": p, "gate": gate, "summary": summary}


def _figures(primary: BacktestResult, aum: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.2))
    nav = primary.daily["nav"] / primary.daily["nav"].iloc[0]
    gross = (1 + primary.daily["gross_ret"]).cumprod()
    ax.plot(nav.index, nav, label="net", color="#1f4e79")
    ax.plot(gross.index, gross, label="before trading costs", color="#9bb7d4", lw=1)
    ax.set_yscale("log")
    ax.set_ylabel("NAV (start = 1)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "nav_primary.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.semilogx(aum["nav0"], aum["sharpe"], marker="o", color="#1f4e79")
    ax.axvline(15_000, color="#999999", ls=":", lw=1)
    ax.set_xlabel("Starting NAV (USD)")
    ax.set_ylabel("Net Sharpe")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "aum_sharpe.png", dpi=150)
    plt.close(fig)
