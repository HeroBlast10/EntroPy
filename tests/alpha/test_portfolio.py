"""Optimizer-driven strategy runner on a small synthetic universe."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alpha.explog import read_log
from alpha.market import Market
from alpha.panel import STYLE_RAW
from alpha.portfolio import RunContext, expected_alpha, make_rebalancer, run_strategy
from alpha.protocol import Gate
from alpha.risk import factor_returns
from alpha.settings import Settings, SplitCfg

N = 60


def _ctx(seed: int = 0) -> tuple[RunContext, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("1999-11-01", "2001-01-31")
    permnos = np.arange(1, N + 1, dtype="int64")
    ret = rng.normal(0, 0.015, (len(dates), N))
    full = np.ones(ret.shape, bool)
    market = Market(dates=dates, permnos=permnos, ret=ret, adv_usd=np.full(ret.shape, 2e7, "float32"),
                    sigma=np.full(ret.shape, 0.015, "float32"), half_spread=np.full(ret.shape, 5e-4, "float32"),
                    borrow=np.full(ret.shape, 0.003, "float32"), tradable=full, terminal=~full, shortable=full,
                    half_spread_uncapped=np.full(ret.shape, 5e-4, "float32"))
    eoms = pd.date_range("1999-11-30", "2000-12-31", freq="ME")
    rows = []
    for e in eoms:
        rows.append(pd.DataFrame({"eom": e, "permno": permnos, "sector": np.array([10, 20, 30])[np.arange(N) % 3],
                                  "me": rng.uniform(1e3, 1e4, N), "size_grp": "large",
                                  **{f"raw_{c}": rng.normal(size=N) for c in STYLE_RAW}}))
    panel = pd.concat(rows, ignore_index=True)
    extra = np.random.default_rng(seed + 100)  # separate stream: the main draws stay unchanged
    panel["ret_exc_lead1m"] = extra.normal(0, 0.05, len(panel))
    panel["target_demeaned"] = panel["ret_exc_lead1m"] - panel.groupby("eom")["ret_exc_lead1m"].transform("mean")
    panel.loc[panel["permno"] == 7, "size_grp"] = np.where(panel.loc[panel["permno"] == 7, "eom"] >= "2000-03-31",
                                                           "micro", "large")
    preds = panel[["eom", "permno"]].assign(score=rng.normal(size=len(panel)), ic=0.04)
    fret, resid = factor_returns(market, panel)
    return RunContext(panel=panel, market=market, fret=fret, resid=resid), preds


def _settings(**portfolio: float) -> Settings:
    base = Settings(stage="backtest", rung="L1", splits=SplitCfg(dev_years=(2000, 2000)))
    import dataclasses
    return dataclasses.replace(base, portfolio=dataclasses.replace(base.portfolio, **portfolio))


def test_expected_alpha_scaling() -> None:
    a = expected_alpha(np.array([1.0, -2.0]), 0.2, np.array([1e-4, 4e-4]), (0.01, 0.10))
    assert np.allclose(a, [0.10 * np.sqrt(21e-4), -2 * 0.10 * np.sqrt(84e-4)])


def test_exit_forced_when_name_leaves_universe() -> None:
    ctx, preds = _ctx()
    records: list[dict] = []
    rb = make_rebalancer(preds, ctx, _settings(), nav=1e8, records=records)
    day = ctx.market.dates[ctx.market.dates <= pd.Timestamp("2000-03-31")][-1]
    current = pd.Series(0.0, index=ctx.market.permnos)
    current[7] = 0.01
    w = rb(day, current)
    assert abs(w.get(7, 0.0)) < 1e-9 and len(records) == 1 and "gamma" in records[0]


def test_run_strategy_logs_once_per_config(tmp_path: Path) -> None:
    ctx, preds = _ctx()
    log = tmp_path / "log.csv"
    kw: dict = {"nav": 1e8, "window": (2000, 2000), "kind": "trial", "ctx": ctx, "preds": preds,
                "log_path": log, "runs_root": tmp_path / "runs"}
    a = run_strategy(tmp_path / "L1-abc", _settings(), Gate.dev(SplitCfg()), **kw)
    b = run_strategy(tmp_path / "L1-abc", _settings(), Gate.dev(SplitCfg()), **kw)
    rows = read_log(log)
    assert len(rows) == 2 and a.config_hash == b.config_hash and rows["config_hash"].nunique() == 1
    import json

    assert (tmp_path / "runs" / json.loads(rows["versions"].iloc[0])["run"] / "rebalances.parquet").exists()
    assert "share_at_adv_cap" in a.summary and abs(a.summary["avg_net_exposure"]) < 1e-3


def test_capacity_turnover_falls_with_nav(tmp_path: Path) -> None:
    ctx, preds = _ctx()
    out = {}
    for nav in (1e7, 5e9):
        r = run_strategy(tmp_path / "L1-abc", _settings(), Gate.dev(SplitCfg()), nav=nav, window=(2000, 2000),
                         kind="diagnostic", ctx=ctx, preds=preds, log_path=tmp_path / "log.csv",
                         runs_root=tmp_path / "runs")
        out[nav] = r.summary["ann_turnover"]
    assert out[5e9] < out[1e7]


def test_run_strategy_reuse_skips_finished_runs(tmp_path: Path) -> None:
    ctx, preds = _ctx()
    kw: dict = {"nav": 1e8, "window": (2000, 2000), "kind": "trial", "ctx": ctx, "preds": preds,
                "log_path": tmp_path / "log.csv", "runs_root": tmp_path / "runs"}
    first = run_strategy(tmp_path / "L1-abc", _settings(), Gate.dev(SplitCfg()), **kw)
    again = run_strategy(tmp_path / "L1-abc", _settings(), Gate.dev(SplitCfg()), reuse=True, **kw)
    assert len(read_log(tmp_path / "log.csv")) == 1
    assert again.summary["net_sharpe"] == first.summary["net_sharpe"] and len(again.daily) == len(first.daily)


def test_rebalancer_trades_only_the_trading_universe() -> None:
    from alpha.reference import make_reference_rebalancer

    ctx, preds = _ctx()
    panel = ctx.panel.assign(in_trading=ctx.panel["permno"] != 9)
    ctx = RunContext(panel=panel, market=ctx.market, fret=ctx.fret, resid=ctx.resid)
    day = ctx.market.dates[ctx.market.dates <= pd.Timestamp("2000-03-31")][-1]
    current = pd.Series(0.0, index=ctx.market.permnos)
    w = make_rebalancer(preds, ctx, _settings(), nav=1e8, records=[])(day, current)
    assert abs(w.get(9, 0.0)) < 1e-12 and (w.abs() > 1e-6).sum() > 10
    ref = make_reference_rebalancer(preds, panel, {day: pd.Timestamp("2000-03-31")})(day, current)
    assert abs(ref.get(9, 0.0)) < 1e-12


def test_market_version_changes_the_run_not_the_trial(tmp_path: Path) -> None:
    from alpha.explog import distinct_trials

    ctx, preds = _ctx()
    kw: dict = {"nav": 1e8, "window": (2000, 2000), "kind": "trial", "preds": preds,
                "log_path": tmp_path / "log.csv", "runs_root": tmp_path / "runs", "reuse": True}
    a = run_strategy(tmp_path / "L1-abc", _settings(), Gate.dev(SplitCfg()), ctx=ctx, **kw)
    newer = RunContext(panel=ctx.panel, market=ctx.market, fret=ctx.fret, resid=ctx.resid, market_id="v2")
    b = run_strategy(tmp_path / "L1-abc", _settings(), Gate.dev(SplitCfg()), ctx=newer, **kw)
    assert a.config_hash == b.config_hash and distinct_trials(tmp_path / "log.csv") == 1
    assert len(list((tmp_path / "runs").glob("L1-*"))) == 2  # not reused across market versions


def test_rebalancer_holds_when_optimizer_fails(monkeypatch: Any) -> None:
    import alpha.portfolio as port
    from alpha.optimizer import OptimizerError

    def boom(**kw: Any) -> Any:
        raise OptimizerError("max iterations")

    monkeypatch.setattr(port, "solve_vol_target", boom)
    ctx, preds = _ctx()
    records: list[dict] = []
    day = ctx.market.dates[ctx.market.dates <= pd.Timestamp("2000-03-31")][-1]
    current = pd.Series(0.0, index=ctx.market.permnos)
    current[[3, 4]] = [0.01, -0.01]
    w = port.make_rebalancer(preds, ctx, _settings(), nav=1e8, records=records)(day, current)
    assert w.reindex(current.index).fillna(0.0).equals(current) and records[0]["failed"] is True


def test_rebalancer_has_no_memory_between_dates() -> None:
    # Review I1: the vol-target search must not carry gamma from earlier rebalances.
    import dataclasses

    ctx, preds = _ctx()
    liquid = dataclasses.replace(ctx.market, adv_usd=np.full(ctx.market.adv_usd.shape, 5e9, "float32"))
    ctx = RunContext(panel=ctx.panel, market=liquid, fret=ctx.fret, resid=ctx.resid)  # target reachable
    settings = _settings(max_weight=0.2)
    days = [ctx.market.dates[ctx.market.dates <= pd.Timestamp(e)][-1] for e in ("2000-02-29", "2000-05-31")]
    current = pd.Series(0.0, index=ctx.market.permnos)
    warm = make_rebalancer(preds, ctx, settings, nav=1e8, records=[])
    warm(days[0], current)
    fresh = make_rebalancer(preds, ctx, settings, nav=1e8, records=[])
    a, b = warm(days[1], current), fresh(days[1], current)
    assert a.index.equals(b.index) and np.allclose(a.to_numpy(), b.to_numpy(), atol=1e-12)
