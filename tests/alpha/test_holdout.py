"""Holdout outside the US: same-year US models transfer to each country; country-neutral portfolios."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alpha import holdout
from alpha.data.jkp import CHARS
from alpha.protocol import Gate, LockError
from alpha.settings import SplitCfg

OPEN = Gate(True, pd.Timestamp("2015-12-31"), pd.Timestamp("2015-11-30"), 2015)


def _intl(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    eoms = pd.date_range("2015-12-31", "2017-11-30", freq="ME")
    rows = []
    for c in ("JPN", "GBR"):
        for e in eoms:
            n = 40
            df = pd.DataFrame(rng.normal(size=(n, len(CHARS))), columns=list(CHARS))
            df["eom"], df["excntry"], df["id"] = e, c, [f"{c}{i}" for i in range(n)]
            df["size_grp"] = np.array(["small", "large", "mega", "micro"])[np.arange(n) % 4]
            df["gics"], df["me"] = 45102010.0, 100.0
            df["ret_exc_lead1m"] = 0.01 * df["ret_1_0"] + rng.normal(0, 0.05, n)
            rows.append(df)
    return pd.concat(rows, ignore_index=True)


class Dummy:
    def predict(self, x: np.ndarray) -> np.ndarray:
        return x[:, 0]


def test_transfer_uses_same_year_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    loaded: list[int] = []
    monkeypatch.setattr(holdout, "load_fold_model", lambda d, y: loaded.append(y) or Dummy())
    panel = holdout.intl_panel(_intl(), ("small", "large", "mega"))
    scores = holdout.transfer_scores(panel, tmp_path, [2016, 2017], OPEN)
    assert loaded == [2016, 2017] and list(scores.columns) == ["eom", "excntry", "id", "score"]
    assert scores["eom"].min() == pd.Timestamp("2015-12-31") and scores["eom"].max() == pd.Timestamp("2017-11-30")
    assert scores.groupby(["excntry", "eom"])["score"].mean().abs().max() < 1e-9
    with pytest.raises(LockError):
        holdout.transfer_scores(panel, tmp_path, [2016], Gate.dev(SplitCfg()))


def test_intl_panel_ranks_within_country_month() -> None:
    panel = holdout.intl_panel(_intl(), ("small", "large", "mega"))
    assert (panel["size_grp"] != "micro").all()
    g = panel.groupby(["excntry", "eom"])[CHARS[0]]
    assert np.allclose(g.min(), -1) and np.allclose(g.max(), 1)


def test_holdout_portfolio_country_neutral() -> None:
    panel = holdout.intl_panel(_intl(), ("small", "large", "mega"))
    scores = panel[["eom", "excntry", "id"]].assign(score=panel["ret_1_0"])
    shocked = panel.assign(ret_exc_lead1m=0.05)  # a market-wide move must not earn anything
    port = holdout.holdout_portfolio(scores, shocked, holdout.FLAT_COSTS)
    assert set(port.columns) >= {"month", "excntry", "gross", "net", "turnover"}
    assert port["gross"].abs().max() < 1e-9 and (port["net"] <= port["gross"] + 1e-12).all()
    good = holdout.holdout_portfolio(scores, panel, holdout.FLAT_COSTS)
    assert good["gross"].mean() > 0 and len(holdout.pooled(good)) == good["month"].nunique()

def test_holdout_decile_spreads_in_usd() -> None:
    # Review I5: the holdout reports USD top-minus-bottom decile spreads per country (spec 4.12 item 8).
    from alpha.holdout import decile_spreads

    panel = _intl()
    scores = panel[["eom", "excntry", "id"]].assign(score=panel["ret_exc_lead1m"])
    spreads = decile_spreads(scores, panel)
    assert set(spreads["excntry"]) == {"JPN", "GBR"} and (spreads["spread"] > 0).all()
