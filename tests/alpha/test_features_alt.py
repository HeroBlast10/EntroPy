"""Alternative-data signals: split-adjusted revisions, SUE timing, composites, the L5 overlay."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from alpha.features_alt import family_composites, overlay, revision_counts, sue_events
from alpha.protocol import Gate
from alpha.settings import SplitCfg

CAL = pd.bdate_range("2010-01-04", periods=40)
PERMNOS = np.array([1])
LINK = pd.DataFrame({"ticker": ["T"], "permno": [1], "sdate": [pd.NaT], "edate": [pd.NaT], "score": [1]})


def _det(values: list[float], days: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"ticker": "T", "fpi": "1", "fpedats": pd.Timestamp("2010-12-31"), "analys": 9,
                         "value": values, "curr": "USD", "anndats": [CAL[d] for d in days],
                         "anntims": "09:00:00", "actdats": [CAL[d] for d in days], "acttims": "09:00:00"})


def test_revision_split_adjusted() -> None:
    split = np.ones((len(CAL), 1))
    split[5:] = 2.0  # 2-for-1 split on day 5
    price = np.full((len(CAL), 1), 40.0)
    counts = revision_counts(_det([2.0, 1.0], [2, 8]), LINK, CAL, PERMNOS, split, price)
    assert counts["n_dn"].sum() == 0 and counts["n_up"].sum() == 0 and counts["n_est"].sum() == 2
    raw = revision_counts(_det([2.0, 1.0], [2, 8]), LINK, CAL, PERMNOS, np.ones_like(split), price)
    assert raw["n_dn"].sum() == 1


def test_sue_uses_only_pre_announcement_estimates() -> None:
    det = pd.concat([_det([1.0], [3]).assign(analys=1, fpi="6", fpedats=pd.Timestamp("2010-01-31")),
                     _det([1.2], [5]).assign(analys=2, fpi="6", fpedats=pd.Timestamp("2010-01-31")),
                     _det([9.9], [20]).assign(analys=3, fpi="6", fpedats=pd.Timestamp("2010-01-31"))])
    act = pd.DataFrame({"ticker": ["T"], "pends": [pd.Timestamp("2010-01-31")], "pdicity": ["QTR"],
                        "anndats": [CAL[10]], "anntims": ["08:00:00"], "actdats": [CAL[10]], "acttims": ["08:00:00"],
                        "value": [1.5], "curr_act": ["USD"]})
    ev = sue_events(det, act, LINK, CAL, PERMNOS, np.ones((len(CAL), 1)), np.full((len(CAL), 1), 20.0))
    row = ev.iloc[0]
    assert row["date"] == CAL[10] and np.isclose(row["sue"], (1.5 - 1.1) / max(np.std([1.0, 1.2], ddof=1), 0.1))


def test_composite_respects_sign() -> None:
    alt = pd.DataFrame({"eom": pd.Timestamp("2010-01-31"), "permno": [1, 2, 3], "iv_skew": [0.3, 0.1, 0.2]})
    comp = family_composites(alt).set_index("permno")
    assert comp.loc[2, "options"] > comp.loc[3, "options"] > comp.loc[1, "options"]
    assert comp["analyst"].isna().all()


def _write(d: Path, year: int, score: np.ndarray) -> None:
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"eom": pd.Timestamp(f"{year}-01-31"), "permno": np.arange(len(score)), "score": score}
                 ).to_parquet(d / f"{year}.parquet")
    (d / f"{year}.json").write_text(json.dumps({"valid_ic": 0.03}), encoding="utf-8")


def test_overlay_w0_equals_core(tmp_path: Path) -> None:
    core = np.array([1.0, -0.5, 0.2, -0.7])
    _write(tmp_path / "L4-x", 2010, core)
    alt = pd.DataFrame({"eom": pd.Timestamp("2010-01-31"), "permno": np.arange(4), "iv_skew": [0.1, 0.4, 0.3, 0.2]})
    gate = Gate.dev(SplitCfg())
    same = pd.read_parquet(overlay(tmp_path / "L4-x", alt, 0.0, [2010], gate, tmp_path) / "2010.parquet")
    z = (core - core.mean()) / core.std(ddof=1)
    assert np.allclose(same["score"], z)
    mixed = overlay(tmp_path / "L4-x", alt, 0.5, [2010], gate, tmp_path)
    assert mixed.name.startswith("L5-") and json.loads((mixed / "2010.json").read_text())["valid_ic"] == 0.03


def test_build_alt_monthly_samples_signal_days(tmp_path: Path) -> None:
    from alpha.features_alt import build_alt_monthly
    from alpha.market import Market

    cal = pd.bdate_range("2002-01-02", "2002-06-28")
    t, n = len(cal), 2
    full = np.ones((t, n), bool)
    market = Market(dates=cal, permnos=np.array([1, 2]), ret=np.full((t, n), 0.001), adv_usd=np.ones((t, n), "float32"),
                    sigma=np.full((t, n), 0.02, "float32"), half_spread=np.ones((t, n), "float32"),
                    borrow=np.ones((t, n), "float32"), tradable=full, terminal=~full, shortable=full)
    raw = tmp_path / "raw"
    raw.mkdir()
    crsp = pd.DataFrame({"permno": np.repeat([1, 2], t), "date": np.tile(cal, 2), "prc": 30.0, "facprc": 1.0,
                         "cusip": np.repeat(["00000001", "00000002"], t)})
    crsp.to_parquet(raw / "crsp_daily.parquet")
    pd.DataFrame({"date": cal, "mktrf": 0.0, "rf": 0.0}).to_parquet(raw / "ff_daily.parquet")
    LINK.to_parquet(raw / "ibes_link.parquet")
    for name in ("ibes_detu", "ibes_actu", "ibes_recddet"):
        pd.DataFrame(columns=["ticker", "anndats", "anntims", "actdats", "acttims", "value", "curr", "curr_act",
                              "fpi", "fpedats", "analys", "pends", "ireccd", "amaskcd", "emaskcd"]).to_parquet(raw / f"{name}.parquet")
    pd.DataFrame({"permno": [2], "secid": [5], "sdate": [pd.NaT], "edate": [pd.NaT], "score": [1]}).to_parquet(
        raw / "optionm_link.parquet")
    pd.DataFrame({"secid": 5, "date": cal, "put25": 0.35, "put50": 0.30, "call50": 0.28, "call25": 0.27}).to_parquet(
        raw / "optionm_surface.parquet")
    pd.DataFrame({"cusip8": ["00000001"] * 6, "month": pd.date_range("2002-01-01", periods=6, freq="MS"),
                  "fee": 0.01, "utilisation": 20.0, "dcbs": 1.0, "shortloanvalue": 1e6}).to_parquet(raw / "markit_monthly.parquet")
    panel = pd.DataFrame({"eom": np.repeat(pd.date_range("2002-01-31", "2002-05-31", freq="ME"), 2),
                          "permno": [1, 2] * 5, "me": 100.0})
    alt = build_alt_monthly(tmp_path, market, panel, Gate.dev(SplitCfg()))
    assert len(alt) == 10 and {n for n, _, _ in __import__("alpha.features_alt", fromlist=["ALT_SIGNALS"]).ALT_SIGNALS} <= set(alt)
    p2 = alt[alt["permno"] == 2].set_index("eom")
    assert np.allclose(p2["iv_skew"].dropna(), 0.07) and np.isclose(p2["iv_pc_spread"].iloc[-1], -0.02)
    p1 = alt[alt["permno"] == 1].set_index("eom")
    assert np.allclose(p1["short_util"], np.log1p(20.0)) and p1["iv_skew"].isna().all()
