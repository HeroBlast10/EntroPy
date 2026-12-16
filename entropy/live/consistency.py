"""Research (CRSP) vs live (IBKR) score agreement on overlapping signal dates."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from entropy.config import SignalSpec
from entropy.data.panel import Panel
from entropy.signals import compute_scores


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


def compare_sources(research: Panel, live: Panel, symbol_of: Mapping[Any, str], dates: pd.DatetimeIndex,
                    spec: SignalSpec, k: int = 15, min_history: int = 0) -> pd.DataFrame:
    """Composite scores from both data sources on ``dates`` over the same names and the same
    (research) membership, so only the price data differs."""
    pairs = {a: s for a, s in symbol_of.items() if a in research.ret.columns and s in live.ret.columns}
    cols, syms = list(pairs), list(pairs.values())
    sub = Panel(**{f: (getattr(research, f)[cols] if isinstance(getattr(research, f), pd.DataFrame)
                       else getattr(research, f)) for f in Panel.__dataclass_fields__})
    member = (research.member[cols].rename(columns=pairs).reindex(live.dates).fillna(False).astype(bool))
    lsub = Panel(**{f: (getattr(live, f)[syms] if isinstance(getattr(live, f), pd.DataFrame)
                        else getattr(live, f)) for f in Panel.__dataclass_fields__ if f != "member"},
                 member=member)
    a = compute_scores(sub, dates, spec, min_history).rename(columns=pairs)
    b = compute_scores(lsub, dates, spec, min_history)
    return consistency(a, b, k)
