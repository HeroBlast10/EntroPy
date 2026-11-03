#!/usr/bin/env python
"""Scheduled read-only refresh and forward decision. Never submits orders."""
import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import exchange_calendars as xc
from quant_platform.core.execution.paper.ibkr.forward import verify, record_observation
from quant_platform.core.execution.paper.ibkr.workflow_research import last_complete_session


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--offline', action='store_true', help='Validate cached data without downloading.')
    args = parser.parse_args(argv)
    manifest = args.manifest.resolve()
    spec = verify(ROOT, manifest)
    cal = xc.get_calendar('XNYS')
    signal = last_complete_session()
    execution = cal.next_session(signal)
    if execution.to_period('W-FRI') == signal.to_period('W-FRI'):
        record_observation(ROOT, spec, None, {'status': 'weekly_rebalance_not_due'})
        print(json.dumps({'status': 'weekly_rebalance_not_due', 'signal_session': str(signal.date())}))
        return 0
    directory = ROOT / 'data/live/forward_paper' / spec['freeze_id'] / 'logs'
    directory.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    command = [sys.executable, str(ROOT / 'scripts/ibkr_workflow.py'), 'daily',
               '--profile', spec['profile'], '--freeze-manifest', str(manifest)]
    if not args.offline:
        command.append('--refresh')
    log_path = directory / f'{stamp}.log'
    with log_path.open('x', encoding='utf-8') as handle:
        result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    print(json.dumps({'exit_code': result.returncode, 'log': str(log_path)}))
    return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
