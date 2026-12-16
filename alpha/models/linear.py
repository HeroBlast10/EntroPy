"""Linear rungs: L0 equal-weight theme composite and L1 ridge."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from alpha.models.base import FoldData, monthly_ic_matrix, register_model


@register_model("ew")
class EWThemes:
    """Mean over themes of the mean sign-aligned characteristic rank in each theme.

    Signs are the signs of each characteristic's mean monthly IC on the training window only.
    """

    def __init__(self, themes: Mapping[str, Sequence[str]]) -> None:
        self.themes = {k: list(v) for k, v in themes.items()}
        self.signs: dict[str, float] = {}
        self.features: tuple[str, ...] = ()

    def fit(self, train: FoldData, valid: FoldData) -> EWThemes:
        ic: list[float] = monthly_ic_matrix(train.X, train.y, train.eom).mean(axis=0).tolist()
        self.features = train.features
        self.signs = {f: float(np.sign(v) or 1.0) for f, v in zip(train.features, ic, strict=True)}
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        col = {f: i for i, f in enumerate(self.features)}
        parts = []
        for members in self.themes.values():
            idx = [col[f] for f in members if f in col]
            if idx:
                signs = np.array([self.signs[self.features[i]] for i in idx])
                parts.append((np.asarray(X, dtype="float64")[:, idx] * signs).mean(axis=1))
        return np.mean(parts, axis=0) if parts else np.zeros(len(X))

    def save(self, path: Path) -> None:
        Path(path).with_suffix(".json").write_text(json.dumps(
            {"themes": self.themes, "signs": self.signs, "features": list(self.features)}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> EWThemes:
        d = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
        m = cls(d["themes"])
        m.signs, m.features = d["signs"], tuple(d["features"])
        return m


@register_model("ridge")
class RidgeModel:
    """Closed-form ridge on the per-observation normal equations.

    Solves ``(X'X/n + (alpha/1000) I) b = X'y/n`` in float64; alpha in {1, 10, 100, 1000} spans
    per-observation penalties 0.001..1 against feature variances near 1/3.
    """

    def __init__(self, alpha: float) -> None:
        self.alpha = float(alpha)
        self.coef = np.zeros(0)

    def fit(self, train: FoldData, valid: FoldData) -> RidgeModel:
        X = np.asarray(train.X, dtype="float64")
        n, k = X.shape
        gram = X.T @ X / n + (self.alpha / 1000.0) * np.eye(k)
        self.coef = np.linalg.solve(gram, X.T @ np.asarray(train.y, dtype="float64") / n)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype="float64") @ self.coef

    def save(self, path: Path) -> None:
        np.savez(Path(path).with_suffix(".npz"), coef=self.coef, alpha=self.alpha)

    @classmethod
    def load(cls, path: Path) -> RidgeModel:
        with np.load(Path(path).with_suffix(".npz")) as z:
            m = cls(float(z["alpha"]))
            m.coef = z["coef"]
        return m
