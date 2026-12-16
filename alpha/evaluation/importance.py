"""Feature importance aggregated by JKP theme: TreeSHAP for LightGBM, permutation for any model."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from alpha.models.base import FoldData
from alpha.train import rank_ic


def shap_by_theme(model: Any, data: FoldData, themes: Mapping[str, Sequence[str]]) -> pd.Series:
    """Mean |TreeSHAP contribution| per feature, summed within each theme."""
    contrib = np.abs(model.contributions(data.X)[:, :-1]).mean(axis=0)
    per = pd.Series(contrib, index=list(data.features))
    return pd.Series({t: float(per.reindex([c for c in cols if c in per.index]).sum()) for t, cols in themes.items()})


def permutation_by_theme(model: Any, data: FoldData, themes: Mapping[str, Sequence[str]], seed: int = 0) -> pd.Series:
    """Drop in mean monthly rank IC when a theme's columns are shuffled together within each month."""
    rng = np.random.default_rng(seed)
    base = float(rank_ic(model.predict(data.X), data.y, data.eom).mean())
    col = {f: i for i, f in enumerate(data.features)}
    starts = np.flatnonzero(np.r_[True, data.eom[1:] != data.eom[:-1]])
    bounds = list(zip(starts, np.r_[starts[1:], len(data.eom)], strict=True))
    out = {}
    for theme, cols in themes.items():
        idx = [col[c] for c in cols if c in col]
        x = data.X.copy()
        for lo, hi in bounds:
            perm = lo + rng.permutation(hi - lo)
            x[lo:hi][:, idx] = data.X[perm][:, idx]
        out[theme] = base - float(rank_ic(model.predict(x), data.y, data.eom).mean())
    return pd.Series(out)
