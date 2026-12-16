"""Registry, equal-weight theme model and ridge."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alpha.models import MODEL_REGISTRY, FoldData, build_model
from alpha.models.linear import EWThemes, RidgeModel


def _fold(sign: float, seed: int, months: int = 24, n: int = 50) -> FoldData:
    rng = np.random.default_rng(seed)
    eom = np.repeat(pd.date_range("1980-01-31", periods=months, freq="ME").to_numpy(), n)
    x = rng.uniform(-1, 1, (len(eom), 3)).astype("float32")
    y = (sign * 0.05 * x[:, 1] + rng.normal(0, 0.02, len(eom))).astype("float32")
    return FoldData(X=x, y=y, eom=eom, permno=np.tile(np.arange(n), months), features=("a", "b", "c"))


def test_registry_has_linear_models() -> None:
    assert {"ew", "ridge"} <= set(MODEL_REGISTRY)
    assert isinstance(build_model("ridge", {"alpha": 10.0}), RidgeModel)
    with pytest.raises(KeyError):
        build_model("nope", {})


def test_ew_signs_learned_from_train_only() -> None:
    model = EWThemes(themes={"t1": ["a", "b"], "t2": ["c"]}).fit(_fold(+1.0, 0), _fold(-1.0, 1))
    assert model.signs["b"] == 1.0
    valid = _fold(+1.0, 2)
    assert np.corrcoef(model.predict(valid.X), valid.y)[0, 1] > 0.2


def test_ew_ignores_features_outside_themes() -> None:
    model = EWThemes(themes={"t1": ["b"]}).fit(_fold(+1.0, 0), _fold(+1.0, 1))
    x = np.zeros((2, 3), dtype="float32")
    x[0, 0] = 1.0  # feature "a" is in no theme
    assert np.allclose(model.predict(x), 0.0)


def test_ridge_shrinks_with_alpha_and_round_trips(tmp_path: Path) -> None:
    train, valid = _fold(+1.0, 0), _fold(+1.0, 1)
    loose = RidgeModel(alpha=1.0).fit(train, valid)
    tight = RidgeModel(alpha=1000.0).fit(train, valid)
    assert abs(tight.coef[1]) < abs(loose.coef[1])
    loose.save(tmp_path / "m")
    again = RidgeModel.load(tmp_path / "m")
    assert np.allclose(again.predict(valid.X), loose.predict(valid.X))
