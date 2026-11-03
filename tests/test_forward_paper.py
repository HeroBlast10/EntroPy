"""Prospective registration regressions: time, immutability and real-fill evidence."""
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pytest

from quant_platform.core.execution.paper.ibkr.forward import (
    freeze, verify, prepare_decision, record_observation,
)
from quant_platform.core.execution.paper.ibkr.workflow_research import WorkflowSettings
from quant_platform.core.execution.paper.ibkr.workflow_state import Ledger, account_key


@pytest.fixture
def registered(tmp_path):
    (tmp_path / 'config').mkdir()
    (tmp_path / 'scripts').mkdir()
    (tmp_path / 'quant_platform').mkdir()
    (tmp_path / 'quant_platform/code.py').write_text('version = 1')
    settings = WorkflowSettings('etf_v1', 'etf', 'config/research.yaml', top_k=1)
    import yaml
    (tmp_path / 'config/ibkr_etf_workflow.yaml').write_text(yaml.safe_dump(asdict(settings)))
    (tmp_path / 'config/research.yaml').write_text(yaml.safe_dump({'symbols': ['A', 'B']}))
    (tmp_path / 'config/ibkr_paper.yaml').write_text('ib: {readonly: true}')
    path = tmp_path / 'config/freeze.json'
    spec = freeze(tmp_path, path, now='2026-11-03T12:00:00Z')
    return tmp_path, path, spec


def inputs(signal='2026-11-06'):
    summary = {'settings': asdict(WorkflowSettings('etf_v1', 'etf', 'config/research.yaml', top_k=1)),
               'signal_session': signal, 'weights_sha256': 'weights',
               'target_weights': {'A': .1, 'B': 0},
               'provenance': {'data_current': True, 'source_sha256': {'A.parquet': 'data'}}}
    rows = pd.DataFrame({'ticker': ['A', 'B'], 'date': signal,
                         'close': [100., 50.], 'adjusted_close': [99., 50.]})
    return summary, rows


def test_registration_and_source_are_immutable(registered):
    root, path, spec = registered
    assert verify(root, path) == spec
    with pytest.raises(FileExistsError):
        freeze(root, path)
    (root / 'quant_platform/code.py').write_text('version = 2')
    with pytest.raises(ValueError, match='source/config changed'):
        verify(root, path)


def test_manifest_edits_fail_hash_check(registered):
    root, path, spec = registered
    spec['settings']['top_k'] = 2
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='hash mismatch'):
        verify(root, path)


def test_first_preopen_decision_is_idempotent_and_cannot_be_rewritten(registered):
    root, _, spec = registered
    summary, rows = inputs()
    a = prepare_decision(root, spec, summary, rows, create=True, now='2026-11-09T13:00:00Z')
    b = prepare_decision(root, spec, summary, rows, now='2026-11-09T14:40:00Z')
    assert a == b
    assert a['execution_session'] == '2026-11-09'
    summary['target_weights']['A'] = .05
    with pytest.raises(ValueError, match='immutable'):
        prepare_decision(root, spec, summary, rows, create=True, now='2026-11-09T14:45:00Z')


def test_no_historical_or_late_registration_decisions(registered):
    root, _, spec = registered
    summary, rows = inputs()
    with pytest.raises(ValueError, match='retrospective'):
        prepare_decision(root, spec, summary, rows, create=True, now='2026-11-09T14:30:00Z')
    spec['registered_at_utc'] = '2026-11-07T00:00:00Z'
    with pytest.raises(ValueError, match='predates registration'):
        prepare_decision(root, spec, summary, rows, create=True, now='2026-11-09T13:00:00Z')


def test_stale_data_and_midweek_execution_are_not_forward_decisions(registered):
    root, _, spec = registered
    summary, rows = inputs()
    with pytest.raises(ValueError, match='current'):
        prepare_decision(root, spec, summary, rows, create=True, now='2026-11-10T13:00:00Z')
    summary, rows = inputs('2026-11-09')
    assert prepare_decision(root, spec, summary, rows, create=True, now='2026-11-10T13:00:00Z') is None


def test_holiday_weekend_and_dst_follow_exchange_calendar(registered):
    root, _, spec = registered
    spec['registered_at_utc'] = '2026-06-20T00:00:00Z'
    summary, rows = inputs('2026-07-02')  # Friday July 3 is a holiday.
    decision = prepare_decision(root, spec, summary, rows, create=True, now='2026-07-06T12:00:00Z')
    assert decision['execution_session'] == '2026-07-06'
    summary, rows = inputs('2026-10-30')
    with pytest.raises(ValueError, match='retrospective'):
        prepare_decision(root, spec, summary, rows, create=True, now='2026-11-02T14:30:00Z')


def test_observations_keep_failures_and_only_join_actual_strategy_fills(registered):
    root, _, spec = registered
    summary, rows = inputs()
    decision = prepare_decision(root, spec, summary, rows, create=True, now='2026-11-09T13:00:00Z')
    ledger = Ledger(root / 'ledger.db')
    key = account_key('DU123')
    order = {'symbol': 'A', 'conid': 1, 'side': 'BUY', 'quantity': 2, 'limit_price': 101}
    ref = ledger.reserve(key, 'etf_v1', '2026-11-09', order, 'token')
    ledger.ingest(key, [{'exec_id': 'one', 'ref': ref, 'conid': 1, 'symbol': 'A', 'side': 'BUY',
                         'quantity': 2, 'price': 101., 'commission': 1.,
                         'commission_currency': 'USD', 'currency': 'USD',
                         'timestamp': '2026-11-09T14:31:00Z'}])
    other = account_key('DU456')
    other_ref = ledger.reserve(other, 'etf_v1', '2026-11-09', order, 'token')
    ledger.ingest(other, [{'exec_id': 'another-account', 'ref': other_ref, 'conid': 1, 'symbol': 'A',
                         'side': 'BUY', 'quantity': 2, 'price': 101., 'commission': None,
                         'commission_currency': None, 'currency': 'USD', 'timestamp': '2026-11-09T14:31:00Z'}])
    path = record_observation(root, spec, decision, {'status': 'blocked', 'account': {'account_key': key}}, ledger)
    result = json.loads(path.read_text(encoding='utf-8'))
    assert result['executions'][0]['signed_shortfall_vs_close_bps'] == pytest.approx(100)
    assert len(result['executions']) == 1
    assert result['order_cost_comparisons'][0]['modeled_cost_on_filled_notional_usd'] == pytest.approx(1.202)
    assert result['broker_report']['status'] == 'blocked'
    assert result['forward_performance_established'] is False
    assert 'DU123' not in path.read_text(encoding='utf-8')
    ledger.close()
