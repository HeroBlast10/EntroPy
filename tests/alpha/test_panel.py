"""Monthly panel: point-in-time universe, rank features, targets, sectors, gated loading."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from alpha.panel import build_universe, gics_sector, load_monthly, make_target, rank_transform
from alpha.protocol import Gate
from alpha.settings import SplitCfg, UniverseCfg


def _jkp(n: int = 4) -> pd.DataFrame:
    return pd.DataFrame({
        "eom": pd.to_datetime(["2000-01-31"] * n),
        "size_grp": ["small", "large", "mega", "micro"][:n],
        "prc": [10.0, 20.0, 30.0, 40.0][:n],
        "dolvol_126d": [2e6, 3e6, 4e6, 5e6][:n],
        "ret_exc_lead1m": [0.01, np.nan, 0.02, 0.03][:n],
    })


def test_universe_uses_only_time_t_information() -> None:
    ok = build_universe(_jkp(), UniverseCfg())
    assert ok.tolist() == [True, True, True, False]  # NaN next-month return does not exclude row 1


def test_universe_excludes_micro_nano_and_cheap() -> None:
    df = pd.DataFrame({"eom": pd.to_datetime(["2000-01-31"] * 4),
                       "size_grp": ["micro", "nano", "large", "large"],
                       "prc": [10.0, 10.0, 4.99, 10.0], "dolvol_126d": [2e6, 2e6, 2e6, 0.9e6]})
    assert not build_universe(df, UniverseCfg()).any()


def test_rank_transform_bounds_and_nan() -> None:
    df = pd.DataFrame({"a": [3.0, 1.0, np.nan, 2.0, 5.0, 4.0]})
    by = pd.Series(["m1", "m1", "m1", "m1", "m2", "m2"])
    out = rank_transform(df, by)
    assert out["a"].tolist() == [1.0, -1.0, 0.0, 0.0, 1.0, -1.0]
    assert out["a"].dtype == np.float32


def test_rank_transform_all_nan_column_is_zero() -> None:
    df = pd.DataFrame({"a": [np.nan, np.nan, np.nan], "b": [1.0, np.nan, 2.0]})
    out = rank_transform(df, pd.Series(["m", "m", "m"]))
    assert (out["a"] == 0.0).all() and out["b"].tolist() == [-1.0, 0.0, 1.0]


def test_target_demeaned_has_zero_month_mean() -> None:
    rng = np.random.default_rng(0)
    eom = pd.Series(np.repeat(pd.to_datetime(["2000-01-31", "2000-02-29"]), 200))
    y = make_target(pd.Series(rng.normal(0.01, 0.1, 400)), eom, "demeaned")
    assert y.groupby(eom.to_numpy()).mean().abs().max() < 1e-12


def test_target_winsorized() -> None:
    raw = pd.Series(np.r_[np.linspace(-0.1, 0.1, 199), 5.0])
    eom = pd.Series([pd.Timestamp("2000-01-31")] * 200)
    y = make_target(raw, eom, "demeaned")
    clipped = raw.clip(lower=raw.quantile(0.01), upper=raw.quantile(0.99))
    assert np.isclose(y.iloc[-1], clipped.iloc[-1] - clipped.mean())


def test_target_rank_gauss_is_standard_normal_scores() -> None:
    raw = pd.Series([0.3, -0.1, 0.2, 0.25, np.nan])
    y = make_target(raw, pd.Series([pd.Timestamp("2000-01-31")] * 5), "rank_gauss")
    assert np.isnan(y.iloc[4]) and y.iloc[0] > y.iloc[3] > 0 > y.iloc[2] > y.iloc[1]
    assert np.isclose(y.iloc[0], -y.iloc[1])


def test_gics_fallback_used_when_jkp_missing() -> None:
    gics = pd.Series([45102010.0, np.nan, np.nan])
    fallback = pd.Series([10.0, 20.0, np.nan])
    assert gics_sector(gics, fallback).tolist() == [45, 20, -1]


def test_load_monthly_clips_under_dev_gate(tmp_path: Path) -> None:
    path = tmp_path / "monthly.parquet"
    pd.DataFrame({"eom": pd.to_datetime(["2015-11-30", "2015-12-31"]), "v": [1, 2]}).to_parquet(path)
    assert load_monthly(Gate.dev(SplitCfg()), path)["v"].tolist() == [1]


def test_universe_requires_a_crsp_permno() -> None:
    df = _jkp(3).assign(permno=[1.0, np.nan, 3.0])
    assert build_universe(df, UniverseCfg()).tolist() == [True, False, True]


def test_ff49_sector_fallback() -> None:
    gics = pd.Series([np.nan, np.nan, 45102010.0])
    out = gics_sector(gics, pd.Series([np.nan, np.nan, np.nan]), pd.Series([45.0, 36.0, 45.0]))
    assert out.tolist() == [40, 45, 45]  # Banks -> Financials, Software -> IT, GICS wins when present


def test_panel_keeps_model_universe_with_trading_flag() -> None:
    from alpha.data.jkp import CHARS
    from alpha.panel import build_monthly_panel

    n = 6
    jkp = pd.DataFrame({c: np.linspace(0, 1, n) for c in CHARS})
    jkp = jkp.assign(eom=pd.Timestamp("1990-01-31"), permno=np.arange(n), id=[str(i) for i in range(n)],
                     gvkey="1", me=100.0, size_grp=["small", "large", "mega", "small", "large", "micro"],
                     gics=np.nan, ff49=45.0, ret_exc_lead1m=0.01, ret_exc=0.0)
    jkp["prc"], jkp["dolvol_126d"] = 10.0, [2e6, 2e6, 2e6, 0.5e6, np.nan, 2e6]
    panel = build_monthly_panel(jkp, UniverseCfg()).set_index("permno")
    assert list(panel.index) == [0, 1, 2, 3, 4]  # micro dropped entirely
    assert panel["in_trading"].tolist() == [True, True, True, False, False]
    assert (panel["sector"] == 40).all() and panel["ret_1_0"].min() == -1.0 and panel["ret_1_0"].max() == 1.0
