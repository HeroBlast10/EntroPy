"""Result tables (CSV) and the four memo figures (static PNG, light surface).

Colors are the validated default categorical slots in fixed order (never cycled); lines are 2 px;
grids and axes are recessive; text uses the text inks, never series colors. Capacity uses two
panels rather than a second y-axis.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alpha.evaluation.metrics import yearly

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TEXT, TEXT_2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#f2f2f2"
SEQ = ("#eaf2fc", "#b9d4f5", "#7fb0ec", "#257de0", "#174f8f")  # one hue, light -> dark
LADDER_COLS = ("net_sharpe", "gross_sharpe", "sharpe_se", "nw_t_daily", "ann_net_return", "ann_vol", "max_drawdown",
               "ann_turnover", "total_cost_bps_ann", "avg_gross_exposure")
COST_COLS = ("comm_bps_ann", "sec_fee_bps_ann", "spread_bps_ann", "impact_bps_ann", "borrow_bps_ann",
             "financing_bps_ann", "total_cost_bps_ann")


def _row(label: str, summary: Mapping[str, Any], cols: tuple[str, ...]) -> dict[str, Any]:
    return {"label": label, **{c: summary.get(c, np.nan) for c in cols}}


def write_tables(results: Mapping[str, Any], out_dir: Path, *, capacity: Mapping[float, Any] | None = None,
                 stress: Mapping[str, Any] | None = None) -> list[Path]:
    """ladder.csv, costs.csv, yearly_<rung>.csv, capacity.csv and stress.csv from run results."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    def save(df: pd.DataFrame, name: str) -> None:
        df.to_csv(out_dir / name, index=False, lineterminator="\n")
        written.append(out_dir / name)

    save(pd.DataFrame([_row(k, r.summary, LADDER_COLS) for k, r in results.items()]).rename(columns={"label": "rung"}),
         "ladder.csv")
    save(pd.DataFrame([_row(k, r.summary, COST_COLS) for k, r in results.items()]).rename(columns={"label": "rung"}),
         "costs.csv")
    for k, r in results.items():
        save(yearly(r.daily), f"yearly_{k}.csv")
    cap_rows = [{"nav": nav, **_row("", r.summary, LADDER_COLS), "share_at_adv_cap": r.summary.get("share_at_adv_cap")}
                for nav, r in (capacity or {}).items()]
    save(pd.DataFrame(cap_rows).drop(columns="label", errors="ignore"), "capacity.csv")
    save(pd.DataFrame([_row(k, r.summary, LADDER_COLS) for k, r in (stress or {}).items()]), "stress.csv")
    return written


def _style(ax: Any) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)


def _save(fig: Any, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def fig_pnl(daily_by_rung: Mapping[str, pd.DataFrame], dev_end: pd.Timestamp, path: Path,
            headline: str | None = None) -> Path:
    """Cumulative net return per rung (TEST shaded) above the headline rung's drawdown."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    headline = headline or list(daily_by_rung)[-1]
    for i, (name, d) in enumerate(daily_by_rung.items()):
        dates = pd.to_datetime(d["date"])
        nav = (1 + d["net_ret"]).cumprod()
        top.plot(dates, nav - 1, color=SERIES[i], linewidth=2, label=name)
        top.annotate(name, (dates.iloc[-1], nav.iloc[-1] - 1), xytext=(4, 0), textcoords="offset points",
                     color=TEXT, fontsize=9, va="center")
        if name == headline:
            bottom.fill_between(dates, nav / nav.cummax() - 1, 0, color=SERIES[i], alpha=0.35, linewidth=0)
    for ax in (top, bottom):
        end = max(pd.to_datetime(d["date"]).max() for d in daily_by_rung.values())
        if end > dev_end:
            ax.axvspan(dev_end, end, color=SHADE, zorder=0)
        _style(ax)
    top.set_ylabel("cumulative net return", color=TEXT)
    top.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    bottom.set_ylabel(f"{headline} drawdown", color=TEXT)
    bottom.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    top.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")
    top.set_title("Net PnL by rung (shaded: locked TEST window)", color=TEXT, fontsize=11, loc="left")
    return _save(fig, path)


def fig_ladder(ladder: pd.DataFrame, path: Path) -> Path:
    """Net Sharpe by rung with bootstrap confidence intervals (one series: no legend)."""
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(ladder) + 1.2))
    y = np.arange(len(ladder))[::-1]
    ax.hlines(y, ladder["ci_low"], ladder["ci_high"], color=SERIES[0], linewidth=2)
    ax.plot(ladder["net_sharpe"], y, "o", color=SERIES[0], markersize=8, markeredgecolor="white", markeredgewidth=2)
    for yi, v in zip(y, ladder["net_sharpe"], strict=True):
        ax.annotate(f"{v:.2f}", (v, yi), xytext=(0, 8), textcoords="offset points", ha="center", color=TEXT, fontsize=9)
    ax.set_yticks(y, ladder["rung"])
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    ax.set_xlabel("net Sharpe ratio (95% bootstrap interval)", color=TEXT)
    _style(ax)
    return _save(fig, path)


def fig_capacity(capacity: pd.DataFrame, path: Path) -> Path:
    """Net Sharpe and net annual return against NAV (two panels, log NAV axis)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, col, label in ((axes[0], "net_sharpe", "net Sharpe ratio"), (axes[1], "ann_net_return", "net return / yr")):
        ax.plot(capacity["nav"], capacity[col], "-o", color=SERIES[0], linewidth=2, markersize=8,
                markeredgecolor="white", markeredgewidth=2)
        ax.set_xscale("log")
        ax.set_xlabel("NAV (USD)", color=TEXT)
        ax.set_ylabel(label, color=TEXT)
        _style(ax)
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.suptitle("Capacity: the optimizer re-solved at each NAV", color=TEXT, fontsize=11, x=0.01, ha="left")
    return _save(fig, path)


def fig_themes(importance: pd.DataFrame, attribution: pd.Series, path: Path) -> Path:
    """Importance share by theme over time (sequential heatmap) and theme loadings (bars)."""
    share = importance.div(importance.sum(axis=1), axis=0)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [3, 1.4]},
                                      layout="constrained")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    im = left.imshow(share.T.to_numpy(), aspect="auto", cmap=cmap, vmin=0)
    left.set_yticks(range(len(share.columns)), share.columns, fontsize=8, color=TEXT)
    left.set_xticks(range(len(share.index)), [str(i) for i in share.index], fontsize=8, rotation=90, color=TEXT_2)
    left.set_title("Importance share by theme (model refit each year)", color=TEXT, fontsize=10, loc="left")
    bar = fig.colorbar(im, ax=left, location="bottom", fraction=0.05, pad=0.02)
    bar.ax.tick_params(labelsize=8, colors=TEXT_2)
    bar.set_label("share of total importance", color=TEXT_2, fontsize=8)
    order = attribution.sort_values()
    right.barh(range(len(order)), order.to_numpy(), color=SERIES[0], height=0.7, edgecolor="white", linewidth=2)
    right.set_yticks(range(len(order)), order.index, fontsize=8, color=TEXT)
    right.axvline(0, color=TEXT_2, linewidth=0.8)
    right.set_title("Loading on theme returns", color=TEXT, fontsize=10, loc="left")
    _style(right)
    return _save(fig, path)


HEADLINE_COLS = ("net_sharpe", "gross_sharpe", "ann_net_return", "ann_vol", "max_drawdown", "ann_turnover",
                 "total_cost_bps_ann")
REPORT_FIGURES = ("fig_pnl.png", "fig_ladder.png", "fig_capacity.png", "fig_themes.png")


def report_stage(results_root: Path, out_dir: Path) -> pd.DataFrame:
    """``headline.csv`` (DEV, TEST and holdout per rung) plus the four figures, from published results.

    Figures come from the TEST results when published, else from DEV. Nothing is recomputed, so the
    README's numbers and these files cannot disagree.
    """
    import json
    import shutil

    root, out = Path(results_root), Path(out_dir)
    rows: dict[str, dict[str, Any]] = {}
    for split in ("dev", "test"):
        path = root / split / "summary.json"
        if path.exists():
            for rung, summ in json.loads(path.read_text(encoding="utf-8")).get("rung_summaries", {}).items():
                rows.setdefault(rung, {"rung": rung}).update({f"{split}_{c}": summ.get(c) for c in HEADLINE_COLS})
    hold = root / "holdout" / "summary.json"
    if hold.exists():
        for rung, summ in json.loads(hold.read_text(encoding="utf-8")).items():
            rows.setdefault(rung, {"rung": rung})["holdout_net_sharpe"] = summ.get("pooled_net_sharpe")
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(list(rows.values()))
    table.to_csv(out / "headline.csv", index=False, lineterminator="\n")
    src = root / "test" if (root / "test").exists() else root / "dev"
    for name in REPORT_FIGURES:
        if (src / name).exists():
            shutil.copyfile(src / name, out / name)
    return table

