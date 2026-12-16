"""Yearly walk-forward: fold bounds, no target leakage, cached predictions, the DEV lock."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alpha.protocol import Gate, LockError
from alpha.settings import ModelCfg, SplitCfg
from alpha.train import load_predictions, make_folds, walk_forward

FEATS = ("f0", "f1", "f2", "f3")
RIDGE = ModelCfg(name="ridge", grid=({"alpha": 1.0}, {"alpha": 100.0}), fixed={})


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)


def synthetic_panel(last: str = "1995-11-30", n: int = 40, seed: int = 0, coef: float = 0.05) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = pd.date_range("1972-01-31", last, freq="ME")
    eom = np.repeat(months, n)
    x = rng.uniform(-1, 1, (len(eom), len(FEATS))).astype("float32")
    y = coef * x[:, 3] + rng.normal(0, 0.05, len(eom))
    df = pd.DataFrame(x, columns=list(FEATS))
    df.insert(0, "permno", np.tile(np.arange(n), len(months)))
    df.insert(0, "eom", eom)
    df["target_demeaned"] = y - pd.Series(y).groupby(eom).transform("mean").to_numpy()
    return df


def test_fold_bounds_1995() -> None:
    f = make_folds([1995])[0]
    assert (f.train_end, f.valid_start, f.valid_end) == (ts("1989-11-30"), ts("1989-12-31"), ts("1994-11-30"))
    assert (f.test_start, f.test_end) == (ts("1994-12-31"), ts("1995-11-30"))


def test_fold_targets_do_not_cross() -> None:
    for f in make_folds(range(1995, 2026)):
        assert f.train_end + pd.offsets.MonthEnd(1) == f.valid_start
        assert f.valid_end + pd.offsets.MonthEnd(1) == f.test_start
        assert f.test_end.year == f.year and f.test_end.month == 11


def test_ridge_recovers_planted_signal(tmp_path: Path) -> None:
    d = walk_forward(synthetic_panel(), rung="L1", model=RIDGE, target_col="target_demeaned", years=[1995],
                     features=FEATS, out_root=tmp_path, gate=Gate.dev(SplitCfg()))
    preds = pd.read_parquet(d / "1995.parquet")
    panel = synthetic_panel()
    merged = preds.merge(panel, on=["eom", "permno"])
    ic = merged.groupby("eom").apply(lambda g: g["score"].rank().corr(g["target_demeaned"].rank()))
    assert len(preds) == 12 * 40 and ic.mean() > 0.3
    meta = json.loads((d / "1995.json").read_text(encoding="utf-8"))
    assert meta["params"]["alpha"] in (1.0, 100.0) and meta["valid_ic"] > 0.3
    assert (d / "model_1995.npz").exists()


def test_lookahead_alarm(tmp_path: Path) -> None:
    panel = synthetic_panel()
    panel["leak"] = panel.groupby("eom")["target_demeaned"].rank(pct=True).astype("float32")
    with pytest.raises(ValueError, match="leak"):
        walk_forward(panel, rung="L1", model=RIDGE, target_col="target_demeaned", years=[1995],
                     features=(*FEATS, "leak"), out_root=tmp_path, gate=Gate.dev(SplitCfg()))


def test_cache_key_changes_with_params(tmp_path: Path) -> None:
    panel = synthetic_panel()
    gate = Gate.dev(SplitCfg())
    a = walk_forward(panel, rung="L1", model=RIDGE, target_col="target_demeaned", years=[1995],
                     features=FEATS, out_root=tmp_path, gate=gate)
    other = ModelCfg(name="ridge", grid=({"alpha": 10.0},), fixed={})
    b = walk_forward(panel, rung="L1", model=other, target_col="target_demeaned", years=[1995],
                     features=FEATS, out_root=tmp_path, gate=gate)
    assert a != b and a.name.startswith("L1-")


def test_walk_forward_skips_existing_years(tmp_path: Path) -> None:
    panel = synthetic_panel()
    gate = Gate.dev(SplitCfg())
    d = walk_forward(panel, rung="L1", model=RIDGE, target_col="target_demeaned", years=[1995],
                     features=FEATS, out_root=tmp_path, gate=gate)
    stamp = (d / "1995.parquet").stat().st_mtime_ns
    walk_forward(panel, rung="L1", model=RIDGE, target_col="target_demeaned", years=[1995],
                 features=FEATS, out_root=tmp_path, gate=gate)
    assert (d / "1995.parquet").stat().st_mtime_ns == stamp


def test_walk_forward_refuses_test_years_when_locked(tmp_path: Path) -> None:
    with pytest.raises(LockError):
        walk_forward(synthetic_panel(), rung="L1", model=RIDGE, target_col="target_demeaned", years=[2016],
                     features=FEATS, out_root=tmp_path, gate=Gate.dev(SplitCfg()))


def test_load_predictions_attaches_ic(tmp_path: Path) -> None:
    gate = Gate.dev(SplitCfg())
    d = walk_forward(synthetic_panel(), rung="L1", model=RIDGE, target_col="target_demeaned", years=[1995],
                     features=FEATS, out_root=tmp_path, gate=gate)
    preds = load_predictions(d, [1995], gate)
    assert list(preds.columns) == ["eom", "permno", "score", "ic", "raw"] and preds["ic"].nunique() == 1
    assert preds.groupby("eom")["score"].mean().abs().max() < 1e-6
    with pytest.raises(LockError):
        load_predictions(d, [2016], gate)
