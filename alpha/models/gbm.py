"""L2 rung: LightGBM regression with early stopping on the fold's validation years."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from alpha.models.base import FoldData, register_model


@register_model("lgbm")
class LGBMModel:
    """Gradient-boosted trees (L2 loss); ``max_rounds``/``early_stopping`` control the boosting."""

    def __init__(self, max_rounds: int = 2000, early_stopping: int = 50, **params: Any) -> None:
        self.max_rounds, self.early_stopping = int(max_rounds), int(early_stopping)
        self.params = {"objective": "regression", "metric": "l2", "verbosity": -1, **params}
        self.booster: lgb.Booster | None = None

    def fit(self, train: FoldData, valid: FoldData) -> LGBMModel:
        dtrain = lgb.Dataset(train.X, label=train.y, free_raw_data=True)
        dvalid = lgb.Dataset(valid.X, label=valid.y, reference=dtrain)
        self.booster = lgb.train(self.params, dtrain, num_boost_round=self.max_rounds, valid_sets=[dvalid],
                                 callbacks=[lgb.early_stopping(self.early_stopping, verbose=False)])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.booster is not None, "fit or load first"
        return np.asarray(self.booster.predict(X, num_iteration=self.booster.best_iteration or None))

    def contributions(self, X: np.ndarray) -> np.ndarray:
        """TreeSHAP contributions (n x (k+1)); the last column is the bias."""
        assert self.booster is not None, "fit or load first"
        return np.asarray(self.booster.predict(X, num_iteration=self.booster.best_iteration or None,
                                               pred_contrib=True))

    def save(self, path: Path) -> None:
        assert self.booster is not None
        self.booster.save_model(str(Path(path).with_suffix(".txt")), num_iteration=self.booster.best_iteration or None)

    @classmethod
    def load(cls, path: Path) -> LGBMModel:
        m = cls()
        m.booster = lgb.Booster(model_file=str(Path(path).with_suffix(".txt")))
        return m
