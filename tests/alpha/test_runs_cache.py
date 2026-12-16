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
