import json
from dataclasses import replace

import numpy as np
import pandas as pd

from entropy.config import Config, ResearchSpec
from entropy.research import run_all
from tests.test_signals import make_panel


def test_run_all_writes_every_preregistered_output(tmp_path):
    p = make_panel(n_rows=900, n_assets=40, seed=2)
    p.close.iloc[:, :] = 50.0 * (1 + p.retx).cumprod()
    dates = p.ret.index
    factors = pd.DataFrame(np.random.default_rng(0).normal(0, 0.01, (len(dates), 2)),
                           index=dates, columns=["mktrf", "umd"])
    research = ResearchSpec(start=str(dates[790].date()), end=str(dates[-1].date()),
                            aum_grid=(15_000.0, 1e8), grid_n_buy=(10, 15), grid_band_mult=(3,),
                            grid_cadence=("weekly",), subperiods=((str(dates[790].date()), str(dates[-1].date())),))
    cfg = replace(Config(), research=research)
    out = run_all(cfg, p, factors, tmp_path)

    for name in ("summary.json", "grid.csv", "aum.csv", "subperiods.csv", "attribution.json", "gate.json"):
        assert (tmp_path / name).exists(), name
    grid = pd.read_csv(tmp_path / "grid.csv")
    assert len(grid) == 2
    gate = json.loads((tmp_path / "gate.json").read_text())
    assert set(gate) >= {"passed", "checks", "n_trials", "deflated_sharpe"}
    assert gate["n_trials"] == 2
    assert out["primary"]["n_days"] > 50
    aum = pd.read_csv(tmp_path / "aum.csv")
    assert list(aum["nav0"]) == [15_000.0, 1e8]


def test_preregistration_guard_detects_code_and_spec_changes(tmp_path):
    from entropy.research import check_preregistration, code_hash, write_preregistration_record

    src = tmp_path / "pkg"
    src.mkdir()
    (src / "a.py").write_text("x = 1\n", encoding="utf-8")
    cfg = Config()
    record = write_preregistration_record(tmp_path / "prereg.json", cfg, [src / "a.py"])
    assert record["code_sha256"] == code_hash([src / "a.py"])
    assert check_preregistration(tmp_path / "prereg.json", cfg, [src / "a.py"]) == []
    (src / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert check_preregistration(tmp_path / "prereg.json", cfg, [src / "a.py"]) == ["code_changed"]
    changed = replace(cfg, strategy=replace(cfg.strategy, n_buy=10))
    assert "spec_changed" in check_preregistration(tmp_path / "prereg.json", changed, [src / "a.py"])
