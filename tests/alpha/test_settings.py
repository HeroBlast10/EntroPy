"""Settings compose from Hydra YAML into frozen dataclasses with the design's values."""
from __future__ import annotations

import dataclasses

import pytest
from hydra import compose, initialize_config_dir

from alpha.settings import CONF_DIR, Settings, load_settings


def _settings(*overrides: str) -> Settings:
    with initialize_config_dir(config_dir=str(CONF_DIR.resolve()), version_base="1.3"):
        return load_settings(compose(config_name="config", overrides=list(overrides)))


def test_defaults_match_design() -> None:
    s = _settings("stage=noop")
    assert s.universe.min_price == 5.0 and s.universe.min_dolvol_usd == 1e6
    assert s.universe.size_groups == ("small", "large", "mega")
    assert s.splits.dev_years == (1995, 2015) and s.splits.test_years == (2016, 2025)
    assert s.portfolio.nav_usd == 1e8 and s.portfolio.vol_target_ann == 0.10 and s.portfolio.max_gross == 4.0
    assert s.portfolio.beta_neutral is True and s.portfolio.ic_clip == (0.01, 0.10)
    assert s.costs.impact_eta == 0.20 and s.costs.financing_bps == 40.0
    assert s.costs.default_half_spread_bps["small"] == 15
    assert s.eval.capacity_navs[-1] == 5e9
    assert (s.rung, s.target, s.source) == ("L1", "demeaned", "")


def test_settings_are_frozen() -> None:
    s = _settings("stage=noop")
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.portfolio.nav_usd = 1.0  # type: ignore[misc]


def test_model_group_override() -> None:
    s = _settings("stage=noop", "model=lgbm")
    assert s.model.name == "lgbm" and len(s.model.grid) == 4
    assert s.model.fixed["learning_rate"] == 0.05


def test_ew_has_empty_grid_and_mlp_grid() -> None:
    assert _settings("stage=noop", "model=ew").model.grid == ()
    mlp = _settings("stage=noop", "model=mlp").model
    assert [g["l1"] for g in mlp.grid] == [1e-5, 1e-4] and mlp.fixed["seeds"] == 10
