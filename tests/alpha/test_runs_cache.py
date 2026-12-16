"""Cached risk inputs are keyed by the panel and market they came from."""
from __future__ import annotations

from pathlib import Path

from alpha.protocol import Gate
from alpha.runs import risk_inputs
from alpha.settings import SplitCfg
from tests.alpha.test_portfolio import _ctx


def test_risk_cache_recomputes_when_panel_changes(tmp_path: Path) -> None:
    ctx, _ = _ctx()
    gate = Gate.dev(SplitCfg())
    risk_inputs(ctx.market, ctx.panel, gate, cache_dir=tmp_path)
    risk_inputs(ctx.market, ctx.panel, gate, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("fret_*.parquet"))) == 1
    changed = ctx.panel.assign(me=ctx.panel["me"] * 2)
    risk_inputs(ctx.market, changed, gate, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("fret_*.parquet"))) == 2

def test_risk_cache_recomputes_when_sectors_change(tmp_path: Path) -> None:
    # Review I3: same rows and market cap, different sectors -> different factor returns.
    ctx, _ = _ctx()
    gate = Gate.dev(SplitCfg())
    risk_inputs(ctx.market, ctx.panel, gate, cache_dir=tmp_path)
    moved = ctx.panel.assign(sector=ctx.panel["sector"].map({10: 20, 20: 30, 30: 10}))
    risk_inputs(ctx.market, moved, gate, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("fret_*.parquet"))) == 2


def test_combine_recomputes_when_a_component_changes(tmp_path: Path) -> None:
    import json

    import numpy as np
    import pandas as pd

    from alpha.models.ensemble import combine

    rng = np.random.default_rng(0)
    eom = np.repeat(pd.date_range("1994-12-31", "1995-11-30", freq="ME"), 30)
    dirs = []
    for name in ("L1-a", "L2-b"):
        d = tmp_path / name
        d.mkdir()
        pd.DataFrame({"eom": eom, "permno": np.tile(np.arange(30), 12), "score": rng.normal(size=len(eom))}).to_parquet(
            d / "1995.parquet")
        (d / "1995.json").write_text(json.dumps({"valid_ic": 0.03}), encoding="utf-8")
        dirs.append(d)
    gate = Gate.dev(SplitCfg())
    out = combine(dirs, [1995], gate, tmp_path / "preds")
    before = pd.read_parquet(out / "1995.parquet")["score"].to_numpy()
    part = pd.read_parquet(dirs[0] / "1995.parquet")
    part.assign(score=-part["score"]).to_parquet(dirs[0] / "1995.parquet")
    combine(dirs, [1995], gate, tmp_path / "preds")
    after = pd.read_parquet(out / "1995.parquet")["score"].to_numpy()
    assert not np.allclose(before, after)


def test_cached_frame_rebuilds_when_its_key_changes(tmp_path: Path) -> None:
    import pandas as pd

    from alpha.provenance import cached_frame

    calls = []

    def build() -> pd.DataFrame:
        calls.append(1)
        return pd.DataFrame({"a": [len(calls)]})

    path = tmp_path / "x.parquet"
    assert cached_frame(path, {"v": 1}, build)["a"].iloc[0] == 1
    assert cached_frame(path, {"v": 1}, build)["a"].iloc[0] == 1 and len(calls) == 1
    assert cached_frame(path, {"v": 2}, build)["a"].iloc[0] == 2
