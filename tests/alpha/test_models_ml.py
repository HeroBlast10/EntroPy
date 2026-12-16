"""LightGBM, GKX-style MLP and the L4 ensemble."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alpha.models import FoldData, build_model
from alpha.models.ensemble import combine
from alpha.protocol import Gate
from alpha.settings import SplitCfg
from alpha.train import rank_ic

LGBM = {"num_leaves": 15, "min_data_in_leaf": 50, "learning_rate": 0.1, "feature_fraction": 1.0,
        "bagging_fraction": 1.0, "bagging_freq": 0, "max_rounds": 300, "early_stopping": 20, "seed": 0,
        "deterministic": True, "num_threads": 4}


def _interaction(n: int, seed: int, noise: float = 0.05) -> FoldData:
    rng = np.random.default_rng(seed)
    months = n // 200
    eom = np.repeat(pd.date_range("1990-01-31", periods=months, freq="ME").to_numpy(), 200)
    x = rng.uniform(-1, 1, (len(eom), 4)).astype("float32")
    y = (x[:, 1] * x[:, 2] + rng.normal(0, noise, len(eom))).astype("float32")
    return FoldData(X=x, y=y, eom=eom, permno=np.tile(np.arange(200), months), features=("a", "b", "c", "d"))


def test_lgbm_recovers_interaction(tmp_path: Path) -> None:
    train, valid, test = _interaction(20_000, 0), _interaction(4_000, 1), _interaction(4_000, 2)
    gbm = build_model("lgbm", LGBM).fit(train, valid)
    ridge = build_model("ridge", {"alpha": 1.0}).fit(train, valid)
    assert rank_ic(gbm.predict(test.X), test.y, test.eom).mean() > 0.3
    assert abs(rank_ic(ridge.predict(test.X), test.y, test.eom).mean()) < 0.1
    gbm.save(tmp_path / "m")
    again = type(gbm).load(tmp_path / "m")
    assert np.allclose(again.predict(test.X), gbm.predict(test.X))


MLP = {"l1": 1e-5, "hidden": [16, 8], "lr": 1e-2, "batch": 500, "patience": 3, "max_epochs": 6, "seeds": 2,
       "device": "cpu"}


def test_mlp_cpu_deterministic(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    train, valid, test = _interaction(4_000, 0), _interaction(1_000, 1), _interaction(1_000, 2)
    a = build_model("mlp", MLP).fit(train, valid)
    b = build_model("mlp", MLP).fit(train, valid)
    assert np.allclose(a.predict(test.X), b.predict(test.X), atol=1e-5)
    a.save(tmp_path / "m")
    assert np.allclose(type(a).load(tmp_path / "m").predict(test.X), a.predict(test.X), atol=1e-6)


def test_mlp_early_stops() -> None:
    pytest.importorskip("torch")
    rng = np.random.default_rng(5)
    noise = _interaction(4_000, 3)
    noise = FoldData(X=noise.X, y=rng.normal(0, 1, len(noise.y)).astype("float32"), eom=noise.eom,
                     permno=noise.permno, features=noise.features)
    valid = FoldData(X=noise.X[:1000], y=rng.normal(0, 1, 1000).astype("float32"), eom=noise.eom[:1000],
                     permno=noise.permno[:1000], features=noise.features)
    m = build_model("mlp", {**MLP, "max_epochs": 50, "patience": 2}).fit(noise, valid)
    assert max(m.epochs_run) < 50


def _write(d: Path, year: int, scores: np.ndarray, ic: float) -> None:
    d.mkdir(parents=True, exist_ok=True)
    eom = np.repeat(pd.to_datetime([f"{year - 1}-12-31", f"{year}-01-31"]), 4)
    pd.DataFrame({"eom": eom, "permno": np.tile(np.arange(4), 2), "score": scores,
                  "raw": scores / 100}).to_parquet(d / f"{year}.parquet")
    (d / f"{year}.json").write_text(json.dumps({"params": {}, "valid_loss": 0.0, "valid_ic": ic}), encoding="utf-8")


def test_combine_is_mean_of_z(tmp_path: Path) -> None:
    a = np.array([1.0, -1.0, 0.5, -0.5, 2.0, 0.0, -2.0, 0.0])
    b = np.array([0.0, 1.0, -1.0, 0.0, 1.0, 1.0, -1.0, -1.0])
    _write(tmp_path / "L1-x", 2000, a, 0.02)
    _write(tmp_path / "L2-y", 2000, b, 0.04)
    out = combine([tmp_path / "L1-x", tmp_path / "L2-y"], [2000], Gate.dev(SplitCfg()), tmp_path)
    got = pd.read_parquet(out / "2000.parquet")
    meta = json.loads((out / "2000.json").read_text(encoding="utf-8"))
    assert np.isclose(meta["valid_ic"], 0.03) and out.name.startswith("L4-")

    def z(v: np.ndarray) -> np.ndarray:
        s = pd.Series(v)
        return ((s - s.mean()) / s.std()).to_numpy()

    first = z((z(a[:4]) + z(b[:4])) / 2)
    assert np.allclose(got["score"].to_numpy()[:4], first)
    assert "raw" in got and np.allclose(got["raw"].to_numpy()[:4], (a[:4] + b[:4]) / 200)
