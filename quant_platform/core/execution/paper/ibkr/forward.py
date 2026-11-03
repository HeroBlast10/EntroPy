"""Local pre-registration and immutable forward decisions for the existing pilot.

This is a prospective observation protocol, not a substitute for broker fills.
Changing a frozen source/config requires a new registration, never a rewrite.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd
import yaml

from .workflow_research import last_complete_session, load_settings


def utc_now(now=None):
    value = pd.Timestamp(now if now is not None else dt.datetime.now(dt.timezone.utc))
    if value.tzinfo is None:
        raise ValueError('An aware timestamp is required')
    return value.tz_convert('UTC')


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def source_digest(path: Path):
    """Git checkouts may change CRLF; hash source text with canonical LF endings."""
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def immutable_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation: an existing decision or registration is never replaced.
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def freeze(root: Path, destination: Path, profile='etf', now=None):
    if profile not in {'etf', 'equity'}:
        raise ValueError('Unknown profile')
    settings_path = root / f'config/ibkr_{profile}_workflow.yaml'
    settings = load_settings(settings_path)
    research = yaml.safe_load((root / settings.research_config).read_text(encoding='utf-8'))
    sources = sorted(set(list((root / 'quant_platform').rglob('*.py'))
                         + list((root / 'scripts').rglob('*.py'))
                         + [settings_path, root / settings.research_config, root / 'config/ibkr_paper.yaml']))
    stamp = utc_now(now)
    spec = {
        'schema_version': 1, 'registered_at_utc': stamp.isoformat(), 'profile': profile,
        'settings': asdict(settings), 'research': research,
        'source_sha256': {p.relative_to(root).as_posix(): source_digest(p) for p in sources},
        'protocol': {
            'decision': 'Last complete XNYS close, with 15-minute data buffer; recorded before execution open.',
            'execution': 'First XNYS session of each W-FRI week; no catch-up or retrospective decisions.',
            'universe': 'Fixed current symbols from registration; historical selection bias remains.',
            'signal': 'Existing fixed pilot rules; no parameter fitting or model selection.',
            'cost': 'Configured bps on traded dollars plus configured per-order USD fee; modeled only.',
            'evidence': 'Broker executions only; zero fills means no forward performance claim.',
            'changes': 'New manifest/id and new observation series; never edit an existing registration.',
            'source_hash_encoding': 'UTF-8 source bytes with CRLF normalized to LF; data hashes use exact bytes.',
            'stop': 'Missing/stale data, source drift or reconciliation blockers prevent submission.',
        },
    }
    spec['freeze_id'] = content_hash(spec)
    immutable_json(destination, spec)
    return spec


def verify(root: Path, manifest: Path):
    spec = json.loads(manifest.read_text(encoding='utf-8'))
    expected = spec['freeze_id']
    if content_hash({k: v for k, v in spec.items() if k != 'freeze_id'}) != expected:
        raise ValueError('Freeze manifest hash mismatch')
    for name, expected_hash in spec['source_sha256'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or source_digest(path) != expected_hash:
            raise ValueError(f'Frozen source/config changed: {name}; register a new version')
    return spec


def decision_directory(root: Path, spec: dict):
    return root / 'data/live/forward_paper' / spec['freeze_id'] / 'decisions'


def prepare_decision(root: Path, spec: dict, summary: dict, signal_rows: pd.DataFrame,
                     *, create=False, now=None):
    """Validate timing before recording; no backfill, even on the first run."""
    stamp = utc_now(now)
    if stamp < utc_now(spec['registered_at_utc']):
        raise ValueError('Registration is in the future')
    if summary['settings'] != spec['settings']:
        raise ValueError('Summary differs from frozen settings')
    signal = pd.Timestamp(summary['signal_session'])
    if signal != last_complete_session(stamp) or not summary['provenance']['data_current']:
        raise ValueError('Frozen forward run requires current completed-session data')
    cal = xc.get_calendar('XNYS')
    execution = cal.next_session(signal)
    previous = cal.previous_session(execution)
    if execution.to_period('W-FRI') == previous.to_period('W-FRI'):
        return None  # Not the first trading session of the week, including holidays.
    if cal.session_close(signal) <= utc_now(spec['registered_at_utc']):
        raise ValueError('Signal close predates registration; wait for a new weekly decision')
    if set(summary['target_weights']) != set(spec['research']['symbols']):
        raise ValueError('Decision universe differs from registration')
    prices = signal_rows.set_index('ticker').loc[spec['research']['symbols'], ['date', 'close', 'adjusted_close']]
    if not pd.to_datetime(prices.date).eq(signal).all() or prices.index.duplicated().any():
        raise ValueError('Decision prices do not match signal session/universe')
    if (not np.isfinite(prices[['close', 'adjusted_close']]).all().all()
            or (prices[['close', 'adjusted_close']] <= 0).any().any()):
        raise ValueError('Invalid decision prices')
    payload = {
        'freeze_id': spec['freeze_id'], 'signal_session': str(signal.date()),
        'execution_session': str(execution.date()), 'settings': summary['settings'],
        'weights': summary['target_weights'], 'weights_sha256': summary['weights_sha256'],
        'source_sha256': summary['provenance']['source_sha256'],
        'decision_close': prices.close.to_dict(),
        'adjusted_decision_close': prices.adjusted_close.to_dict(),
    }
    path = decision_directory(root, spec) / f'{execution.date()}.json'
    if path.exists():
        stored = json.loads(path.read_text(encoding='utf-8'))
        if {k: v for k, v in stored.items() if k != 'recorded_at_utc'} != payload:
            raise ValueError('Existing forward decision differs; immutable record retained')
        if utc_now(stored['recorded_at_utc']) >= cal.session_open(execution):
            raise ValueError('Existing decision was recorded after execution open')
        return stored
    if not create or stamp >= cal.session_open(execution):
        raise ValueError('No pre-open forward decision exists; retrospective creation is prohibited')
    payload['recorded_at_utc'] = stamp.isoformat()
    immutable_json(path, payload)
    return payload


def record_observation(root: Path, spec: dict, decision: dict, report: dict, ledger=None):
    """Keep failure evidence too; report only actual executions joined to this strategy."""
    stamp = utc_now()
    executions = []
    broker_account = report.get('account', {}).get('account_key')
    if ledger is not None and decision is not None and broker_account:
        rows = ledger.db.execute('''SELECT e.exec_id,e.ref,e.symbol,e.side,e.quantity,e.price,
            e.commission,e.commission_currency,e.currency,e.timestamp,i.session
            FROM executions e JOIN intents i ON e.ref=i.ref AND e.account=i.account
            WHERE i.strategy=? AND i.session=? AND i.account=?''',
            (spec['settings']['strategy_id'], decision['execution_session'], broker_account))
        for row in rows:
            item = dict(row)
            reference = decision['decision_close'].get(item['symbol'])
            item['decision_close'] = reference
            item['signed_shortfall_vs_close_bps'] = (
                (item['price'] / reference - 1) * 10000 * (1 if item['side'] == 'BUY' else -1)
                if reference and item['currency'] == 'USD' else None)
            # Overnight returns are included: this is not pure broker slippage.
            executions.append(item)
    comparisons = []
    for ref in sorted({item['ref'] for item in executions}):
        fills = [item for item in executions if item['ref'] == ref]
        notional = sum(item['quantity'] * item['price'] for item in fills)
        fee_known = all(item['commission'] is not None and item['commission_currency'] == 'USD'
                        and item['currency'] == 'USD' for item in fills)
        shortfall = sum((1 if item['side'] == 'BUY' else -1) * item['quantity']
                        * (item['price'] - item['decision_close']) for item in fills
                        if item['decision_close'] is not None)
        fee = sum(item['commission'] for item in fills) if fee_known else None
        comparisons.append({'ref': ref, 'filled_notional_usd': notional,
                            'modeled_cost_on_filled_notional_usd': notional * spec['settings']['cost_bps'] / 10000
                            + spec['settings']['minimum_fee_usd'],
                            'observed_usd_commission': fee,
                            'observed_close_to_fill_shortfall_plus_fee_usd': shortfall + fee if fee_known else None,
                            'comparison_includes_overnight_market_moves': True})
    evidence = {'freeze_id': spec['freeze_id'], 'observed_at_utc': stamp.isoformat(),
                'execution_session': decision['execution_session'] if decision else None,
                'broker_report': report, 'executions': executions, 'order_cost_comparisons': comparisons,
                'model_cost_bps': spec['settings']['cost_bps'],
                'model_fee_per_order_usd': spec['settings']['minimum_fee_usd'],
                'forward_performance_established': False}
    path = decision_directory(root, spec).parent / 'observations' / f'{stamp.strftime("%Y%m%dT%H%M%S%fZ")}.json'
    immutable_json(path, evidence)
    return path
