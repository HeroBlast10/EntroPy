"""Free-data walkthrough of the existing ETF pilot; no WRDS or broker needed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd

from quant_platform.core.execution.paper.ibkr.workflow_research import (
    WorkflowSettings, digest, features, last_complete_session, metrics, replay, write_json,
)

SYMBOLS = ['QQQ', 'IWM', 'EFA', 'EEM', 'IEF', 'TLT', 'GLD', 'DIA']


def validate_panel(frame, symbols=SYMBOLS):
    required = ['date', 'ticker', 'open', 'high', 'low', 'close', 'adjusted_close', 'volume']
    result = frame[required].copy()
    result['date'] = pd.to_datetime(result.date).dt.tz_localize(None).dt.normalize()
    if set(result.ticker) != set(symbols) or result.duplicated(['date', 'ticker']).any():
        raise ValueError('Wrong universe or duplicate daily bars')
    values = result[required[2:]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, :-1] <= 0).any() or (values[:, -1] < 0).any():
        raise ValueError('Nonfinite or invalid prices/volume; missing bars are not filled')
    if ((result.high < result[['open', 'close', 'low']].max(axis=1)).any()
            or (result.low > result[['open', 'close', 'high']].min(axis=1)).any()):
        raise ValueError('Invalid OHLC ordering')
    expected = xc.get_calendar('XNYS').sessions_in_range(result.date.min(), result.date.max()).tz_localize(None)
    for symbol in symbols:
        if not pd.DatetimeIndex(result.loc[result.ticker == symbol, 'date']).sort_values().equals(expected):
            raise ValueError(f'Missing or extra trading session for {symbol}')
    result['adjusted_open'] = result.open * result.adjusted_close / result.close
    return result.sort_values(['ticker', 'date']).reset_index(drop=True)


def download_panel():
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError('Install the free-data extra: pip install ".[demo]"') from exc
    cutoff = last_complete_session()
    raw = yf.download(SYMBOLS, start='2020-01-01', end=str((cutoff + pd.Timedelta(days=1)).date()),
                      auto_adjust=False, group_by='ticker', threads=False, progress=False, timeout=20)
    if raw is None or raw.empty:
        raise ValueError('Free-data download returned no bars; no synthetic fallback is used')
    frames = []
    for symbol in SYMBOLS:
        part = raw[symbol].rename_axis('date').reset_index().rename(columns={
            'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close',
            'Adj Close': 'adjusted_close', 'Volume': 'volume'})
        part['ticker'] = symbol
        frames.append(part)
    frame = pd.concat(frames, ignore_index=True)
    frame = frame[pd.to_datetime(frame.date).dt.tz_localize(None) <= cutoff]
    return validate_panel(frame)


def synthetic_panel():
    """Deterministic accounting smoke data, explicitly not market evidence."""
    rng = np.random.default_rng(17)
    sessions = xc.get_calendar('XNYS').sessions_in_range('2023-01-03', '2025-12-31')[:600]
    frames = []
    for symbol in SYMBOLS:
        close = 100 * np.exp(np.cumsum(rng.normal(.0002, .01, len(sessions))))
        frames.append(pd.DataFrame({'date': sessions, 'ticker': symbol, 'open': close,
                                   'high': close * 1.01, 'low': close * .99, 'close': close,
                                   'adjusted_close': close, 'volume': 1e7}))
    return validate_panel(pd.concat(frames, ignore_index=True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--csv', type=Path, help='Replay a previously saved prices.csv.')
    source.add_argument('--synthetic', action='store_true', help='Offline smoke test, not market data.')
    parser.add_argument('--output', type=Path, default=Path('data/research/free_demo'))
    args = parser.parse_args(argv)
    if args.csv:
        frame, provenance = validate_panel(pd.read_csv(args.csv)), 'user-supplied CSV; provenance not independently verified'
    elif args.synthetic:
        frame, provenance = synthetic_panel(), 'synthetic accounting smoke data; not market performance'
    else:
        frame, provenance = download_panel(), 'Yahoo Finance via yfinance; retrospectively adjusted current-symbol data'
    settings = WorkflowSettings('etf_momentum_demo_v1', 'etf', 'demo', top_k=3)
    daily, trades = replay(features(frame), SYMBOLS, settings, 5e6, 5.)
    args.output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output / 'prices.csv', index=False)
    daily.to_csv(args.output / 'daily.csv', index=False)
    trades.to_csv(args.output / 'trades.csv', index=False)
    result = {'source': provenance, 'metrics': metrics(daily),
              'input_sha256': digest(args.output / 'prices.csv'), 'forward_record': False,
              'convention': 'T close signal; next-session open; weekly; fractional adjusted units; modeled costs.',
              'limitations': ['Fixed current surviving universe; adjusted series can be revised.',
                              'Educational replay, not the registered IBKR prospective series.']}
    write_json(args.output / 'summary.json', result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
