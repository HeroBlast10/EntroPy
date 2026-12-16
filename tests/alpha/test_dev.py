"""Smoke test of the DEV orchestration on the synthetic universe (trial grid, then evaluate)."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pandas as pd

from alpha.dev import DevPaths, evaluate_stage, trial_settings, trials_stage
from alpha.protocol import Gate
from alpha.settings import EvalCfg, Settings, SplitCfg
from tests.alpha.test_portfolio import _ctx


def test_trial_settings_maps_rung_to_model() -> None:
    s = trial_settings(Settings(stage="trials"), {"rung": "L2", "target": "rank_gauss", "lambda_tc": 2.0})
    assert (s.model.name, s.target, s.portfolio.lambda_tc) == ("lgbm", "rank_gauss", 2.0)


def test_trials_then_evaluate_smoke(tmp_path: Path) -> None:
    ctx, preds = _ctx()
    pred_root = tmp_path / "preds"
    for rung in ("L0", "L1", "L4"):
        for target in ("demeaned",):
            d = pred_root / f"{rung}-{target}"
            d.mkdir(parents=True)
            year = preds[(preds["eom"] >= "1999-12-01") & (preds["eom"] <= "2000-11-30")]
            year.assign(score=year["score"] + 0.1 * len(rung)).drop(columns="ic").to_parquet(d / "2000.parquet")
            (d / "2000.json").write_text(json.dumps({"valid_ic": 0.04}), encoding="utf-8")
    grid = [{"rung": r, "target": "demeaned", "lambda_tc": lam, "w_alt": 0.0, "window": (2000, 2000)}
            for r in ("L0", "L1", "L4") for lam in (0.5, 1.0)]
    paths = DevPaths(log_path=tmp_path / "log.csv", runs_root=tmp_path / "runs", results=tmp_path / "results",
                     ff_daily=tmp_path / "missing.parquet")
    base = Settings(stage="trials", splits=SplitCfg(dev_years=(2000, 2000)),
                    eval=EvalCfg(capacity_navs=(1e7, 1e9), bootstrap_n=50))
    gate = Gate.dev(SplitCfg())

    def pred_dir_for(s: Settings) -> Path:
        return pred_root / f"{s.rung}-{s.target}"

    assert len(trials_stage(base, gate, ctx, paths, grid, pred_dir_for)) == 6
    log = pd.read_csv(paths.log_path)
    log.loc[log["window"] == "2000-2000", "window"] = "dev"  # pretend the synthetic year is the DEV window
    log.to_csv(paths.log_path, index=False, lineterminator="\n")
    summary = evaluate_stage(base, gate, ctx, paths, pred_dir_for)
    assert summary["headline"] == "L4" and summary["n_trials"] == 6 and "L4_vs_L1" in summary["bootstrap_ladder"]
    for name in ("ladder.csv", "capacity.csv", "stress.csv", "fig_ladder.png", "fig_pnl.png", "summary.json"):
        assert (paths.results / name).exists(), name
    stress = pd.read_csv(paths.results / "stress.csv")
    assert {"cost_2x", "cost_3x", "delay_0d", "delay_5d", "large_mega", "beta_neutral_off"} <= set(stress["label"])
    kinds = pd.read_csv(paths.log_path)["kind"].value_counts()
    assert kinds["trial"] == 6 and kinds["diagnostic"] >= 8
    assert dataclasses.is_dataclass(paths)


def test_shard_selects_disjoint_slices() -> None:
    from alpha.dev import shard_grid
    from alpha.freeze import TRIAL_GRID

    parts = [shard_grid(TRIAL_GRID, f"{i}/4") for i in range(4)]
    assert sum(len(p) for p in parts) == len(TRIAL_GRID)
    assert shard_grid(TRIAL_GRID, "") == list(TRIAL_GRID)
