"""Distribution boundaries and the independent public factor eligibility join."""
import importlib.util

import pandas as pd
import pytest


def test_restricted_backends_are_not_importable_from_public_package():
    prefix = 'quant_platform.core.alpha_models.'
    assert importlib.util.find_spec(prefix + 'nonlinear_alpha') is None
    assert importlib.util.find_spec(prefix + 'fair_comparison') is None


def test_public_walkforward_rejects_unknown_eligibility_before_evaluation(tmp_path):
    from quant_platform.core.experiments.runner import ExperimentRunner
    from types import SimpleNamespace
    runner = SimpleNamespace(config={'evaluation': {'walkforward': {'min_train_obs': 1}}},
                             output_dir=tmp_path)
    factors = pd.DataFrame({'date': ['2026-01-02'], 'ticker': ['A'], 'MOM_12_1M': [.2]})
    bad = factors[['date', 'ticker']].assign(pass_all_filters='unknown')
    with pytest.raises(ValueError, match='Invalid dated universe'):
        ExperimentRunner._run_walkforward_evaluation(runner, factors, pd.DataFrame(), bad,
                                                     ['MOM_12_1M'], ['MOM_12_1M'])
