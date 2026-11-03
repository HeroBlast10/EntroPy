import pandas as pd
import pytest
from quant_platform.demo import synthetic_panel, validate_panel, main


def test_demo_rejects_missing_session_and_invalid_prices():
    frame = synthetic_panel()
    with pytest.raises(ValueError, match='Missing'):
        validate_panel(frame.drop(index=100))
    frame.loc[0, 'close'] = float('inf')
    with pytest.raises(ValueError, match='Nonfinite'):
        validate_panel(frame)


def test_offline_demo_preserves_accounting_and_provenance(tmp_path):
    assert main(['--synthetic', '--output', str(tmp_path)]) == 0
    daily = pd.read_csv(tmp_path / 'daily.csv')
    assert daily.nav.iloc[-1] == pytest.approx(12000 * (1 + daily['return']).prod())
    assert daily.cash_usd.min() >= 0
    assert 'synthetic' in (tmp_path / 'summary.json').read_text()


def test_exercise_fixture_has_positive_cash_nav_and_explicit_exit():
    from scripts.core_backtest_exercise import fixture, reference
    prices, weights = fixture()
    daily = reference(prices, weights)
    assert (daily.nav > 0).all()
    assert daily.nav.iloc[-20:].nunique() == 1


def test_full_exit_restores_integer_shares_lost_to_float_marking():
    from quant_platform.core.execution.backtest.vectorized_daily import generate_trades
    current = pd.Series({'A': (30 - 1e-12) * 100 / 10000})
    result = generate_trades(pd.Series({'A': 0.}), current, pd.Series({'A': 100.}),
                             pd.Series({'A': 1e6}), pd.Series({'A': .02}), 10000)
    assert result.shares.iloc[0] == 30
    # A genuine fractional unit is still rounded down, not silently created.
    current['A'] = 29.8 * 100 / 10000
    result = generate_trades(pd.Series({'A': 0.}), current, pd.Series({'A': 100.}),
                             pd.Series({'A': 1e6}), pd.Series({'A': .02}), 10000)
    assert result.shares.iloc[0] == 29
