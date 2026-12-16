"""Report: result tables and the four memo figures."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from alpha.evaluation.metrics import summarize
from alpha.evaluation.report import fig_capacity, fig_ladder, fig_pnl, fig_themes, write_tables
from alpha.portfolio import RunResult
from tests.alpha.test_metrics import _daily


def _result(seed: int, mu: float) -> RunResult:
    net = np.random.default_rng(seed).normal(mu, 0.006, 2600)
    daily = _daily(net)
    daily["date"] = pd.bdate_range("2006-01-02", periods=2600)
    return RunResult(config_hash=f"h{seed}", daily=daily, summary=summarize(daily))


def test_report_writes_all_artifacts(tmp_path: Path) -> None:
    rungs = {f"L{i}": _result(i, 0.0002 + 0.0001 * i) for i in range(5)}
    capacity = {nav: _result(10 + k, 0.0006 - 0.0001 * k) for k, nav in enumerate((1e7, 1e8, 1e9, 5e9))}
    stress = {"cost_2x": _result(20, 0.0003), "delay_5d": _result(21, 0.0002)}
    paths = write_tables(rungs, tmp_path, capacity=capacity, stress=stress)
    assert {p.name for p in paths} >= {"ladder.csv", "costs.csv", "capacity.csv", "stress.csv", "yearly_L4.csv"}
    ladder = pd.read_csv(tmp_path / "ladder.csv")
    ladder["ci_low"], ladder["ci_high"] = ladder["net_sharpe"] - 0.3, ladder["net_sharpe"] + 0.3
    figs = [fig_pnl({k: r.daily for k, r in rungs.items()}, pd.Timestamp("2010-12-31"), tmp_path / "pnl.png"),
            fig_ladder(ladder, tmp_path / "ladder.png"),
            fig_capacity(pd.read_csv(tmp_path / "capacity.csv"), tmp_path / "capacity.png"),
            fig_themes(pd.DataFrame(np.random.default_rng(0).uniform(0, 1, (5, 13)), index=range(2011, 2016),
                                    columns=[f"theme_{i}" for i in range(13)]),
                       pd.Series(np.linspace(-1, 1, 13), index=[f"theme_{i}" for i in range(13)]),
                       tmp_path / "themes.png")]
    for f in figs:
        assert f.exists() and f.stat().st_size > 10_000


def test_report_stage_builds_the_headline_table(tmp_path: Path) -> None:
    # Review I5: stage=report turns the published summaries into the README's numbers.
    import json

    from alpha.evaluation.report import report_stage

    res = tmp_path / "results"
    for name, sr in (("dev", 1.8), ("test", 0.9)):
        (res / name).mkdir(parents=True)
        (res / name / "summary.json").write_text(json.dumps({"rung_summaries": {
            "L4": {"net_sharpe": sr, "gross_sharpe": sr + 0.5, "ann_net_return": 0.1, "ann_vol": 0.1,
                   "max_drawdown": -0.1, "ann_turnover": 10.0, "total_cost_bps_ann": 500.0}}}), encoding="utf-8")
        (res / name / "fig_pnl.png").write_bytes(b"png")
    (res / "holdout").mkdir()
    (res / "holdout" / "summary.json").write_text(json.dumps({"L4": {"pooled_net_sharpe": 0.4}}), encoding="utf-8")
    table = report_stage(res, tmp_path / "figures")
    assert (tmp_path / "figures" / "headline.csv").exists() and (tmp_path / "figures" / "fig_pnl.png").exists()
    row = table.set_index("rung").loc["L4"]
    assert row["dev_net_sharpe"] == 1.8 and row["test_net_sharpe"] == 0.9 and row["holdout_net_sharpe"] == 0.4
