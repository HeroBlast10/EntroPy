"""Research (CRSP) vs live (IBKR) score agreement on overlapping signal dates."""
from __future__ import annotations

import pandas as pd


def consistency(a: pd.DataFrame, b: pd.DataFrame, k: int = 15) -> pd.DataFrame:
    """Per common date: names scored by both, Spearman rank correlation, top-k overlap."""
    rows = {}
    for d in a.index.intersection(b.index):
        x, y = a.loc[d], b.loc[d]
        common = x.index.intersection(y.index)
        x, y = x[common], y[common]
        ok = x.notna() & y.notna()
        x, y = x[ok], y[ok]
        if len(x) < 2:
            continue
        rows[d] = {"n": len(x), "spearman": float(x.rank().corr(y.rank())),
                   "topk_overlap": len(set(x.nlargest(k).index) & set(y.nlargest(k).index))}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["n", "spearman", "topk_overlap"])


def consistency_passes(table: pd.DataFrame, min_spearman: float = 0.95, min_overlap: int = 12,
                       min_fraction: float = 0.90) -> bool:
    """Preregistered bar: both thresholds met in at least ``min_fraction`` of dates."""
    if table.empty:
        return False
    ok = (table["spearman"] >= min_spearman) & (table["topk_overlap"] >= min_overlap)
    return bool(ok.mean() >= min_fraction)
