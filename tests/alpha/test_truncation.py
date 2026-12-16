"""Anti-leak proof: DEV outputs are byte-identical whether the raw data end in 2015 or later.

Runs the real chain (market build, gate, walk-forward, reference book, engine) twice on synthetic
data: once with raw files running to 2020 and once with raw files cut at 2015-12-31.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from alpha.backtest import EngineCfg, run, signal_map
from alpha.market import build_market, load_market, save_market
from alpha.protocol import Gate
from alpha.reference import make_reference_rebalancer
from alpha.settings import CostCfg, ModelCfg, SplitCfg
from alpha.train import load_predictions, walk_forward

N = 30
FEATS = ("f0", "f1", "f2")
CUT = pd.Timestamp("2015-12-31")


def _raw(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    months = pd.date_range("1972-01-31", "2020-11-30", freq="ME")
    eom = np.repeat(months, N)
    x = rng.uniform(-1, 1, (len(eom), len(FEATS))).astype("float32")
    y = 0.03 * x[:, 0] + rng.normal(0, 0.05, len(eom))
    panel = pd.DataFrame(x, columns=list(FEATS))
    panel["eom"], panel["permno"] = eom, np.tile(np.arange(1, N + 1), len(months))
    panel["target_demeaned"] = y - pd.Series(y).groupby(eom).transform("mean").to_numpy()
    panel["ret_exc_lead1m"], panel["me"] = y, 100.0
    panel["size_grp"], panel["sector"], panel["raw_beta_60m"] = "large", np.tile(np.arange(N) % 3 + 10, len(months)), 1.0
    days = pd.bdate_range("2013-01-02", "2020-06-30")
    crsp = pd.DataFrame({"permno": np.tile(np.arange(1, N + 1), len(days)), "date": np.repeat(days, N)})
    n = len(crsp)
    crsp = crsp.assign(cusip=crsp["permno"].map(lambda p: f"{p:08d}"), ret=rng.normal(0, 0.02, n),
                       prc=50.0, close=50.0 + rng.normal(0, 0.1, n), high=50.5, low=49.5, bid=49.98, ask=50.02,
                       vol=rng.uniform(1e5, 2e5, n), shrout=1e4, dlydelflg="N", tradingstatusflg="A")
    return panel, crsp


def _dev_net_returns(root: Path, panel: pd.DataFrame, crsp: pd.DataFrame) -> pd.DataFrame:
    (root / "raw").mkdir(parents=True)
    crsp.to_parquet(root / "raw" / "crsp_daily.parquet")
    permnos = sorted(crsp["permno"].unique())
    pd.DataFrame({"permno": permnos, "start": pd.Timestamp("1990-01-01"), "end": pd.Timestamp("2099-12-31"),
                  "primaryexch": ["Q" if i % 2 else "N" for i in range(len(permnos))]}).to_parquet(
        root / "raw" / "crsp_exch.parquet")
    gate = Gate.dev(SplitCfg())
    monthly = gate.clip_monthly(panel)
    save_market(build_market(root, monthly, gate, 0.05, CostCfg()), root / "market.npz")
    market = load_market(root / "market.npz", gate)
    model = ModelCfg(name="ridge", grid=({"alpha": 10.0},), fixed={})
    d = walk_forward(monthly, rung="L1", model=model, target_col="target_demeaned", years=[2014, 2015],
                     features=FEATS, out_root=root / "preds", gate=gate)
    preds = load_predictions(d, [2014, 2015], gate)
    day_to_eom = {day: e for e, day in signal_map(market.dates, preds["eom"].unique()).items()}
    return run(market, make_reference_rebalancer(preds, monthly, day_to_eom), sorted(day_to_eom),
               EngineCfg(), start=pd.Timestamp("2014-01-01"), end=CUT)


def test_dev_outputs_identical_when_raw_truncated(tmp_path: Path) -> None:
    panel, crsp = _raw()
    full = _dev_net_returns(tmp_path / "full", panel, crsp)
    cut = _dev_net_returns(tmp_path / "cut", panel[panel["eom"] <= CUT], crsp[crsp["date"] <= CUT])
    assert len(full) > 400 and full["net_ret"].abs().sum() > 0
    assert full["date"].equals(cut["date"])
    assert np.array_equal(full["net_ret"].to_numpy(), cut["net_ret"].to_numpy())
    assert np.array_equal(full["total_cost"].to_numpy(), cut["total_cost"].to_numpy())
