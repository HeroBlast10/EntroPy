"""Cross-sectional factor risk model: recovery, causality, PSD, beta."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.market import Market
from alpha.panel import STYLE_RAW
from alpha.risk import STYLE_FACTORS, estimate, exposures, factor_returns

SECTORS = (10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60)


def _setup(n: int = 330, days: int = 160, seed: int = 0) -> tuple[Market, pd.DataFrame, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    permnos = np.arange(1, n + 1, dtype="int64")
    eoms = [pd.Timestamp("1999-12-31"), pd.Timestamp("2000-01-31"), pd.Timestamp("2000-02-29"),
            pd.Timestamp("2000-03-31"), pd.Timestamp("2000-04-30"), pd.Timestamp("2000-05-31"),
            pd.Timestamp("2000-06-30"), pd.Timestamp("2000-07-31")]
    base = {c: rng.normal(size=n) for c in STYLE_RAW}
    base["market_equity"] = np.exp(rng.normal(7, 1, n))
    rows = []
    for e in eoms:
        rows.append(pd.DataFrame({"eom": e, "permno": permnos, "sector": np.array(SECTORS)[np.arange(n) % 11],
                                  "me": base["market_equity"],
                                  **{f"raw_{c}": base[c] for c in STYLE_RAW}}))
    panel = pd.concat(rows, ignore_index=True)
    x = exposures(panel[panel["eom"] == eoms[0]].set_index("permno"))
    names = list(x.columns)
    dates = pd.bdate_range("2000-01-03", periods=days)
    f = rng.normal(0, 0.01, (days, len(names)))
    ret = f @ x.to_numpy().T + rng.normal(0, 0.002, (days, n))
    full = np.ones((days, n), bool)
    m = Market(dates=dates, permnos=permnos, ret=ret, adv_usd=np.ones((days, n), "float32"),
               sigma=np.ones((days, n), "float32"), half_spread=np.ones((days, n), "float32"),
               borrow=np.ones((days, n), "float32"), tradable=full, terminal=~full, shortable=full)
    return m, panel, f, names


def test_exposures_shape_and_scaling() -> None:
    _, panel, _, names = _setup()
    x = exposures(panel[panel["eom"] == panel["eom"].min()].set_index("permno"))
    assert names[-10:] == [*STYLE_FACTORS] and len(names) == 21
    styles = x[list(STYLE_FACTORS)]
    assert styles.abs().max().max() <= 3.0 + 1e-9 and np.allclose(styles.mean(), 0, atol=0.05)


def test_factor_returns_recover_planted_factors() -> None:
    m, panel, f, names = _setup()
    fret, resid = factor_returns(m, panel)
    assert list(fret.columns) == names and resid.shape == m.ret.shape
    for k, name in enumerate(names):
        assert np.corrcoef(fret[name].to_numpy(), f[:, k])[0, 1] > 0.95, name


def test_estimate_is_causal() -> None:
    m, panel, _, _ = _setup()
    fret, resid = factor_returns(m, panel)
    x = exposures(panel[panel["eom"] == pd.Timestamp("2000-05-31")].set_index("permno"))
    me = panel[panel["eom"] == pd.Timestamp("2000-05-31")].set_index("permno")["me"]
    date = m.dates[120]
    a = estimate(date, m.permnos, x, fret, resid, me, m.permnos)
    fret2, resid2 = fret.copy(), resid.copy()
    fret2.iloc[121:] *= 5.0
    resid2[121:] *= 5.0
    b = estimate(date, m.permnos, x, fret2, resid2, me, m.permnos)
    assert np.allclose(a.F, b.F) and np.allclose(a.D, b.D)


def test_F_is_psd_and_D_positive() -> None:
    m, panel, _, _ = _setup()
    fret, resid = factor_returns(m, panel)
    rows = panel[panel["eom"] == pd.Timestamp("2000-05-31")].set_index("permno")
    r = estimate(m.dates[-1], m.permnos, exposures(rows), fret, resid, rows["me"], m.permnos)
    assert np.linalg.eigvalsh(r.F).min() > 0 and (r.D >= 0.005 ** 2).all() and (r.D <= 0.08 ** 2).all()
    w = np.zeros(len(m.permnos))
    w[:2] = [0.5, -0.5]
    assert r.variance(w) > 0


def test_beta_of_cap_portfolio_is_one() -> None:
    m, panel, _, _ = _setup()
    fret, resid = factor_returns(m, panel)
    rows = panel[panel["eom"] == pd.Timestamp("2000-05-31")].set_index("permno")
    r = estimate(m.dates[-1], m.permnos, exposures(rows), fret, resid, rows["me"], m.permnos)
    h = rows["me"].reindex(m.permnos).to_numpy()
    h = h / h.sum()
    assert abs(float(h @ r.beta(h)) - 1.0) < 1e-9
