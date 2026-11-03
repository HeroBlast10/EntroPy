#!/usr/bin/env python
"""Prepare inputs and check a human-written close-target backtest against the pipeline."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from quant_platform.core.execution.backtest.vectorized_daily import simulate_execution
from quant_platform.core.execution.cost_models.us_equity import CostModel


def fixture():
    dates = pd.bdate_range('2025-01-02', periods=80)
    rng = np.random.default_rng(17)
    rows, weights = [], []
    for symbol in ['A', 'B']:
        prices = 100 * np.exp(np.cumsum(rng.normal(.0003, .01, len(dates))))
        rows.extend({'date': date, 'ticker': symbol, 'adj_close': price,
                     'close': price, 'volume': 1e7, 'is_tradable': True}
                    for date, price in zip(dates, prices))
        weights.extend({'date': date, 'ticker': symbol, 'weight': (.3 if symbol == 'A' else .2)
                        if i < 50 else 0., 'is_rebalance': i % 10 == 0 or i == 50}
                       for i, date in enumerate(dates))
    return pd.DataFrame(rows), pd.DataFrame(weights)


def reference(prices, weights):
    model = CostModel(commission_per_share=0, commission_min=0, slippage_bps=10,
                      impact_coeff=0, sec_fee_rate=0, finra_taf_per_share=0,
                      borrow_rate_annual=0, max_participation_rate=None)
    _, daily = simulate_execution(weights, prices, model, initial_capital=10000,
                                  return_daily_ledger=True)
    return daily.reset_index()[['date', 'nav_net']].rename(columns={'nav_net': 'nav'})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'check'])
    parser.add_argument('--output', type=Path, default=ROOT / 'data/research/core_exercise')
    parser.add_argument('--candidate', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        args.output.mkdir(parents=True, exist_ok=True)
        prices, weights = fixture()
        prices.to_csv(args.output / 'prices.csv', index=False)
        weights.to_csv(args.output / 'weights.csv', index=False)
        print('Inputs prepared. Write your own implementation before running check.')
        return 0
    if args.candidate is None:
        parser.error('check requires --candidate with columns date,nav')
    prices = pd.read_csv(args.output / 'prices.csv', parse_dates=['date'])
    weights = pd.read_csv(args.output / 'weights.csv', parse_dates=['date'])
    expected = reference(prices, weights)
    candidate = pd.read_csv(args.candidate, parse_dates=['date'])[['date', 'nav']]
    merged = expected.merge(candidate, on='date', how='outer', validate='one_to_one', suffixes=('_reference', '_candidate'))
    if merged.isna().any().any() or not np.isfinite(merged[['nav_reference', 'nav_candidate']]).all().all():
        raise ValueError('Missing/extra dates or nonfinite NAV')
    error = float((merged.nav_reference - merged.nav_candidate).abs().max())
    passed = error <= 1e-7
    print(json.dumps({'passed': passed, 'max_absolute_nav_error_usd': error,
                      'scope': 'This controlled fixture only; human ownership is not certified.'}, indent=2))
    return 0 if passed else 2


if __name__ == '__main__':
    raise SystemExit(main())
