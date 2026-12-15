from pathlib import Path

from entropy.config import Config, CostModel, SignalSpec, StrategySpec, load_config


def test_strategy_defaults_match_preregistered_spec():
    s = StrategySpec()
    assert (s.n_buy, s.n_hold, s.long_gross) == (15, 45, 0.80)
    assert (s.min_price, s.max_entry_price, s.min_trade_usd) == (10.0, 250.0, 150.0)
    assert (s.beta_weight, s.beta_window, s.hedge_band) == (0.6, 252, 0.05)
    assert (s.max_gross, s.max_name, s.max_order) == (1.70, 0.10, 0.15)
    assert s.min_history == 777


def test_signal_defaults_match_preregistered_spec():
    g = SignalSpec()
    assert (g.est_window, g.skip, g.form_window) == (756, 21, 252)
    assert (g.high_window, g.vol_window) == (252, 252)


def test_cost_defaults_match_preregistered_spec():
    c = CostModel()
    assert (c.per_share, c.min_per_order, c.max_pct_of_value) == (0.0035, 0.35, 0.01)
    assert c.pass_through_per_share == 0.0015
    assert (c.borrow_rate_annual, c.withholding_rate) == (0.003, 0.30)
    assert (c.impact_coef, c.auction_volume_share) == (1.0, 0.10)
    assert c.cost_multiplier == 1.0 and c.slippage_bps == 0.0


def test_spec_hash_is_stable_and_sensitive(tmp_path: Path):
    base = Config()
    assert base.spec_hash() == Config().spec_hash()
    path = tmp_path / "cfg.yaml"
    path.write_text("strategy:\n  n_buy: 10\n", encoding="utf-8")
    changed = load_config(path)
    assert changed.strategy.n_buy == 10
    assert changed.strategy.n_hold == 45
    assert changed.spec_hash() != base.spec_hash()


def test_load_config_rejects_unknown_keys(tmp_path: Path):
    path = tmp_path / "cfg.yaml"
    path.write_text("strategy:\n  n_buyy: 10\n", encoding="utf-8")
    try:
        load_config(path)
    except ValueError as exc:
        assert "n_buyy" in str(exc)
    else:
        raise AssertionError("unknown key accepted")
