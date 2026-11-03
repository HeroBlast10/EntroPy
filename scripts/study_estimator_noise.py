#!/usr/bin/env python
"""Pre-register and reproduce estimator noise on stationary Gaussian AR(1) paths."""
import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from quant_platform.core.execution.paper.ibkr.forward import (
    content_hash, immutable_json, source_digest, utc_now,
)
from quant_platform.core.signals.time_series.entropy_hurst import _rolling_hurst, _rolling_spectral_entropy

SOURCES = ['scripts/study_estimator_noise.py',
           'quant_platform/core/signals/time_series/entropy_hurst.py']


def preregister(path):
    spec = {'registered_at_utc': utc_now().isoformat(), 'seed': 17, 'replications': 2000,
            'windows': [60, 252], 'ar_coefficients': [0.0, 0.1],
            'design': 'Stationary unit-variance Gaussian AR(1); paired innovations across phi, independent paths.',
            'estimand': '(mean at phi=0.1 - mean at phi=0) / SD at phi=0, separately per window/estimator.',
            'hypothesis': 'Longer windows increase absolute standardized response to phi=0.1.',
            'decision_rule': 'Descriptive paired Monte Carlo intervals; retain all four outcomes, no parameter search.',
            'scope': 'Estimator sensitivity only; neither market predictability nor trading profitability.',
            'source_sha256': {name: source_digest(ROOT / name) for name in SOURCES}}
    spec['protocol_id'] = content_hash(spec)
    immutable_json(path, spec)
    return spec


def evaluate(spec):
    rng = np.random.default_rng(spec['seed'])
    rows = []
    for window in spec['windows']:
        innovations = rng.standard_normal((spec['replications'], window))
        values = {}
        for phi in spec['ar_coefficients']:
            series = innovations.copy()
            for j in range(1, window):
                series[:, j] = phi * series[:, j - 1] + np.sqrt(1 - phi**2) * innovations[:, j]
            for name, estimator in [('spectral_entropy', _rolling_spectral_entropy), ('hurst_rs', _rolling_hurst)]:
                values[(phi, name)] = np.array([estimator(np.ascontiguousarray(x), window)[-1] for x in series])
        for name in ['spectral_entropy', 'hurst_rs']:
            null, alternative = values[(0., name)], values[(.1, name)]
            if not np.isfinite(null).all() or not np.isfinite(alternative).all():
                raise ValueError('Nonfinite estimator output')
            shift = alternative - null
            se = shift.std(ddof=1) / np.sqrt(len(shift))
            rows.append({'estimator': name, 'window': window, 'replications': len(shift),
                         'null_mean': null.mean(), 'null_sd': null.std(ddof=1),
                         'alternative_mean': alternative.mean(), 'paired_mean_shift': shift.mean(),
                         'paired_mcse': se, 'paired_mc95_low': shift.mean() - 1.96 * se,
                         'paired_mc95_high': shift.mean() + 1.96 * se,
                         'shift_over_null_sd': shift.mean() / null.std(ddof=1)})
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['preregister', 'run'])
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/research/estimator_noise')
    args = parser.parse_args(argv)
    if args.command == 'preregister':
        print(json.dumps(preregister(args.protocol), indent=2))
        return 0
    spec = json.loads(args.protocol.read_text(encoding='utf-8'))
    if content_hash({k: v for k, v in spec.items() if k != 'protocol_id'}) != spec['protocol_id']:
        raise ValueError('Protocol hash mismatch')
    for name, expected in spec['source_sha256'].items():
        if source_digest(ROOT / name) != expected:
            raise ValueError('Estimator/study code differs from registration')
    if utc_now(spec['registered_at_utc']) > utc_now():
        raise ValueError('Protocol registration is in the future')
    result = evaluate(spec)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'summary.csv').open('x', encoding='utf-8', newline='') as handle:
        result.to_csv(handle, index=False)
    metadata = {'protocol_id': spec['protocol_id'], 'completed_at_utc': utc_now().isoformat(),
                'packages': {name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'numba']},
                'summary_sha256': source_digest(args.output / 'summary.csv')}
    immutable_json(args.output / 'run.json', metadata)
    print(result.to_string(index=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
