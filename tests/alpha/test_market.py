"""Daily market arrays: causal ADV/vol, next-month spreads and borrow, delistings, the DEV gate."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alpha.market import build_market, load_market, save_market
from alpha.protocol import Gate
from alpha.settings import CostCfg, SplitCfg


def _write_raw(root: Path, extra_2016: bool = False) -> pd.DataFrame:
    days = pd.bdate_range("2000-01-03", "2000-02-29")
    if extra_2016:
        days = days.append(pd.bdate_range("2016-01-04", "2016-01-08"))
    rows = []
    for permno in (1, 2):
        for i, d in enumerate(days):
            vol = 5e6 if (permno == 1 and d == pd.Timestamp("2000-01-20")) else 1e5
            rows.append({"permno": permno, "date": d, "cusip": f"{permno:08d}", "ret": 0.001 * ((-1) ** i),
                         "prc": 10.0, "close": 10.0, "high": 10.1, "low": 9.9, "bid": 9.99, "ask": 10.01,
                         "vol": vol, "shrout": 1e3, "dlydelflg": "N", "tradingstatusflg": "A"})
    crsp = pd.DataFrame(rows)
    (root / "raw").mkdir(parents=True)
    crsp.to_parquet(root / "raw" / "crsp_daily.parquet")
    pd.DataFrame({"permno": [1, 2], "start": pd.to_datetime(["1990-01-01", "1990-01-01"]),
                  "end": pd.to_datetime(["2099-12-31", "2099-12-31"]), "primaryexch": ["Q", "N"]}).to_parquet(
        root / "raw" / "crsp_exch.parquet")
    pd.DataFrame({"permno": [1], "month": pd.to_datetime(["2000-01-01"]), "eff_half_spread": [0.0007],
                  "quoted_half_spread": [0.0009]}).to_parquet(root / "raw" / "taq_monthly.parquet")
    pd.DataFrame({"cusip8": ["00000002"], "month": pd.to_datetime(["2000-01-01"]),
                  "datadate": pd.to_datetime(["2000-01-31"]), "fee": [0.10], "utilisation": [50.0],
                  "dcbs": [8.0], "shortloanvalue": [1.0]}).to_parquet(root / "raw" / "markit_monthly.parquet")
    return pd.DataFrame({"eom": pd.to_datetime(["2000-01-31", "2000-01-31"]), "permno": [1, 2],
                         "size_grp": ["large", "small"]})


def test_market_spreads_applied_next_month(tmp_path: Path) -> None:
    monthly = _write_raw(tmp_path)
    m = build_market(tmp_path, monthly, Gate.dev(SplitCfg()), 0.05, CostCfg())
    j1 = list(m.permnos).index(1)
    jan = m.dates < pd.Timestamp("2000-02-01")
    assert np.allclose(m.half_spread[~jan, j1], 0.0007)
    assert not np.isclose(m.half_spread[jan, j1], 0.0007).any()


def test_market_borrow_and_shortable(tmp_path: Path) -> None:
    monthly = _write_raw(tmp_path)
    m = build_market(tmp_path, monthly, Gate.dev(SplitCfg()), 0.05, CostCfg())
    j2 = list(m.permnos).index(2)
    feb = m.dates >= pd.Timestamp("2000-02-01")
    assert np.allclose(m.borrow[feb, j2], 0.10) and not m.shortable[feb, j2].any()
    assert m.shortable[~feb, j2].all()  # January falls back to the small-cap default (75 bp)


def test_market_adv_is_lagged(tmp_path: Path) -> None:
    monthly = _write_raw(tmp_path)
    m = build_market(tmp_path, monthly, Gate.dev(SplitCfg()), 0.05, CostCfg())
    j1 = list(m.permnos).index(1)
    t = int(np.where(m.dates == pd.Timestamp("2000-01-20"))[0][0])
    assert m.adv_usd[t, j1] == pytest.approx(m.adv_usd[t - 1, j1])
    mean_before = m.adv_usd[t, j1]
    assert m.adv_usd[t + 1, j1] >= mean_before  # the spike enters the trailing window the next day


def test_market_respects_dev_gate(tmp_path: Path) -> None:
    monthly = _write_raw(tmp_path, extra_2016=True)
    m = build_market(tmp_path, monthly, Gate.dev(SplitCfg()), 0.05, CostCfg())
    assert m.dates.max() <= pd.Timestamp("2015-12-31")
    path = tmp_path / "market.npz"
    save_market(m, path)
    loaded = load_market(path, Gate.dev(SplitCfg()))
    assert loaded.ret.shape == m.ret.shape and np.allclose(np.nan_to_num(loaded.ret), np.nan_to_num(m.ret))
    assert loaded.dates.equals(m.dates) and np.array_equal(loaded.permnos, m.permnos)


def test_terminal_flag_marks_delisting_day(tmp_path: Path) -> None:
    monthly = _write_raw(tmp_path)
    crsp = pd.read_parquet(tmp_path / "raw" / "crsp_daily.parquet")
    crsp.loc[(crsp["permno"] == 2) & (crsp["date"] == pd.Timestamp("2000-02-29")), "dlydelflg"] = "Y"
    crsp.to_parquet(tmp_path / "raw" / "crsp_daily.parquet")
    m = build_market(tmp_path, monthly, Gate.dev(SplitCfg()), 0.05, CostCfg())
    j2 = list(m.permnos).index(2)
    assert m.terminal[-1, j2] and m.terminal.sum() == 1

def test_nasdaq_adv_uses_adjusted_volume(tmp_path: Path) -> None:
    # Review I7: permno 1 is on NASDAQ, so its 2000 dollar volume is divided by 2.0.
    monthly = _write_raw(tmp_path)
    m = build_market(tmp_path, monthly, Gate.dev(SplitCfg()), 0.05, CostCfg())
    t = int(np.where(m.dates == pd.Timestamp("2000-02-15"))[0][0])
    j1, j2 = list(m.permnos).index(1), list(m.permnos).index(2)
    assert np.isclose(m.adv_usd[t, j1], 5e5) and np.isclose(m.adv_usd[t, j2], 1e6)


def test_market_keeps_the_uncapped_spread(tmp_path: Path) -> None:
    # Review I7: a spread-cap stress needs the spreads the protocol cap cut off.
    monthly = _write_raw(tmp_path)
    m = build_market(tmp_path, monthly, Gate.dev(SplitCfg()), 0.05, CostCfg(spread_cap_bps=5.0))
    j2 = list(m.permnos).index(2)
    feb = m.dates >= pd.Timestamp("2000-02-01")
    assert np.allclose(m.half_spread[feb, j2], 5e-4) and (m.half_spread_uncapped[feb, j2] > 9e-4).all()
    assert (m.half_spread_uncapped >= m.half_spread - 1e-9).all()
    save_market(m, tmp_path / "m.npz")
    back = load_market(tmp_path / "m.npz", Gate.dev(SplitCfg()))
    assert np.array_equal(back.half_spread_uncapped, m.half_spread_uncapped)


def test_htb_proxy_blocks_new_small_cap_shorts_before_markit() -> None:
    # Review I7: before Markit (2002-05) the bottom size quintile is treated as hard to borrow.
    from alpha.market import Market, htb_proxy

    dates = pd.bdate_range("2000-01-03", "2000-03-31").append(pd.bdate_range("2002-05-01", "2002-05-10"))
    n = 10
    full = np.ones((len(dates), n), bool)
    m = Market(dates=dates, permnos=np.arange(1, n + 1, dtype="int64"), ret=np.zeros(full.shape),
               adv_usd=np.full(full.shape, 1e8, "float32"), sigma=np.full(full.shape, 0.02, "float32"),
               half_spread=np.full(full.shape, 5e-4, "float32"), borrow=np.full(full.shape, 0.0025, "float32"),
               tradable=full, terminal=~full, shortable=full)
    panel = pd.DataFrame({"eom": np.repeat(pd.to_datetime(["2000-01-31", "2002-04-30"]), n),
                          "permno": np.tile(np.arange(1, n + 1), 2), "me": np.tile(np.arange(1.0, n + 1), 2)})
    h = htb_proxy(m, panel, until="2002-05-01", quantile=0.2, fee=0.05)
    feb = (dates > pd.Timestamp("2000-01-31")) & (dates < pd.Timestamp("2002-05-01"))
    assert not h.shortable[feb][:, :2].any() and np.allclose(h.borrow[feb][:, :2], 0.05)
    assert h.shortable[feb][:, 2:].all() and h.shortable[~feb].all() and np.allclose(h.borrow[~feb], 0.0025)
