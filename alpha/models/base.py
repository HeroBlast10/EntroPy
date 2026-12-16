"""Model protocol, fold data container, and the model registry/factory."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd


@dataclass(frozen=True, eq=False)
class FoldData:
    """One fold part: features (float32), target, formation month and PERMNO per row."""

    X: np.ndarray
    y: np.ndarray
    eom: np.ndarray
    permno: np.ndarray
    features: tuple[str, ...]


class Model(Protocol):
    """A cross-sectional return model fitted once per walk-forward fold."""

    def fit(self, train: FoldData, valid: FoldData) -> Model: ...

    def predict(self, X: np.ndarray) -> np.ndarray: ...

    def save(self, path: Path) -> None: ...

    @classmethod
    def load(cls, path: Path) -> Model: ...


MODEL_REGISTRY: dict[str, Callable[..., Model]] = {}


def register_model(name: str) -> Callable[[type], type]:
    """Class decorator adding a model to :data:`MODEL_REGISTRY`."""
    def decorator(cls: type) -> type:
        MODEL_REGISTRY[name] = cls
        return cls
    return decorator


def build_model(name: str, params: Mapping[str, Any]) -> Model:
    """Instantiate a registered model with ``params``."""
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model {name!r}; registered: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**dict(params))


def monthly_ic_matrix(X: np.ndarray, y: np.ndarray, eom: np.ndarray) -> np.ndarray:
    """Per-month Spearman-style IC of every column of ``X`` with ``y`` (months x features).

    ``y`` is ranked within month; ``X`` columns are already within-month ranks.
    """
    order = np.argsort(eom, kind="stable")
    X, y, eom = np.asarray(X, dtype="float64")[order], np.asarray(y, dtype="float64")[order], eom[order]
    r = pd.Series(y).groupby(eom).rank().to_numpy()
    starts = np.flatnonzero(np.r_[True, eom[1:] != eom[:-1]])
    counts = np.diff(np.r_[starts, len(eom)])
    rc = r - np.repeat(np.add.reduceat(r, starts) / counts, counts)
    xc = X - np.repeat(np.add.reduceat(X, starts, axis=0) / counts[:, None], counts, axis=0)
    num = np.add.reduceat(xc * rc[:, None], starts, axis=0)
    den = np.sqrt(np.add.reduceat(xc ** 2, starts, axis=0) * np.add.reduceat(rc ** 2, starts)[:, None])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, 0.0)
