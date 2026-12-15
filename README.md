# EntroPy

Cost-aware equity factor research and an auditable ETF paper workflow.

[Public research memo](docs/RESEARCH_MEMO_2026-11.md) · [中文](README.zh-CN.md) ·
[Forward protocol](docs/FORWARD_PAPER_PROTOCOL.md) · [Distribution status](docs/PUBLIC_DISTRIBUTION_STATUS.md)

[![CI](https://github.com/HeroBlast10/EntroPy/actions/workflows/ci.yml/badge.svg)](https://github.com/HeroBlast10/EntroPy/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Run a public example

```bash
pip install ".[demo]"
entropy-demo
# Offline accounting smoke test, explicitly synthetic:
entropy-demo --synthetic --output data/research/demo_smoke
```

The example downloads free Yahoo daily data for eight current ETFs and reuses
the existing momentum pilot. It writes prices, actual modeled trades, daily
cash/NAV and input hashes. Download failure stops the example; synthetic data
is used only with the explicit flag. PyTorch is an optional extra.

This is an educational historical replay on retrospectively adjusted prices.
It is not a point-in-time historical universe or a forward broker record.

## Public scope

- Price/fundamental data contracts and historical identity utilities.
- Classic momentum, volatility, liquidity, value/quality and time-series factors.
- Linear factor combinations, quantile portfolios and constrained optimization.
- Stateful execution accounting, transaction costs, risk and benchmark analytics.
- Factor evaluation and rolling out-of-sample sanity checks.
- An ETF paper pilot with durable intents, execution deduplication and account reconciliation.

Restricted research implementations, their dependent experiments, reports,
notebooks and settings are excluded from this distribution. They are not exposed
through imports, the public rebuild command or the package wheel. Results from
those implementations are not presented as reproducible public evidence.

## Prospective paper protocol

The public ETF pilot freezes its eight-symbol universe, settings and source
hashes. Weekly decisions must be recorded before the first exchange session of
the week opens, using a signal close after registration. Missing decisions
cannot be backfilled. Broker fills and commissions are separate from model
trades. A registration alone does not establish performance.

See the [protocol](docs/FORWARD_PAPER_PROTOCOL.md) for verification, scheduling
and explicit paper-account commands. The scheduled entry is read-only: it
refreshes data for weekly decisions and reconciles saved sessions before the
open and after the close, without submitting orders. An interactive
Gateway login, current data and existing account/market-data gates are required.

## Repository workflow

```bash
# Full local research environment; optional components have separate extras.
pip install ".[demo,ml,ibkr,viz,dev]"

python scripts/build_dataset.py
python scripts/build_factors.py --evaluate
python scripts/build_portfolio.py --signal MOM_12_1M
python scripts/run_backtest.py
python scripts/generate_report.py --signal MOM_12_1M

# Public legacy factor stages only; downloads are off by default.
python scripts/reproduce_all.py --dry-run
```

Large data and generated results stay under ignored `data/`. Licensed WRDS
products require the owner's entitlement and are not distributed. A clean
checkout does not include private research or the local broker ledger.

## Verification and documentation

```bash
python -m pytest -q --basetemp=.pytest_tmp
python -m compileall -q quant_platform scripts tests
```

The public suite excludes tests belonging to restricted components; its count
is independent of historical full private-suite counts. Current acceptance is
recorded in [distribution status](docs/PUBLIC_DISTRIBUTION_STATUS.md).

- [Estimator-noise experiment](docs/ESTIMATOR_NOISE_2026-11.md): actual kernels on registered synthetic Gaussian paths.
- [Core backtest exercise](docs/CORE_BACKTEST_EXERCISE.md): inputs and a checker for a human-written implementation.
- [Data dictionary](docs/data_dictionary.md).
- [Factor dictionary](docs/factor_dictionary_beginner.md).
- [Portfolio dictionary](docs/portfolio_dictionary.md).
- [Trading dictionary](docs/trading_dictionary.md).
- [IBKR workflow](docs/ibkr_workflow.md).

The compact factor risk model is not a commercial Barra implementation.
Current-symbol pilots retain selection and survivorship bias historically;
financial publication alignment does not establish historical vendor vintages.
Synthetic tests, historical replays and broker observations answer different
questions and are labeled separately.
