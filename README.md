# EntroPy

A preregistered, beta-hedged S&P 500 equity book, researched on point-in-time CRSP and traded
weekly at Interactive Brokers with market-on-close orders.

The question is narrow on purpose: can a $15,000 account with whole shares and retail IBKR
costs earn a positive net return from three published, price-only anomalies, and how closely
does live execution track the model? Signal definitions come from the original papers. The
spec and the research code were hashed and committed before any real-data backtest, and the
research CLI refuses to run if either hash changes.

<!-- RESULTS:START -->
**Results:** pending the single preregistered run (`python -m entropy research`).
<!-- RESULTS:END -->

## Strategy (frozen in [`config/strategy.yaml`](config/strategy.yaml))

| | |
|---|---|
| Universe | S&P 500 members at the signal date (CRSP spells in research, iShares IVV holdings live); entry only if $10 ≤ close ≤ $250 |
| Signals | residual momentum (Blitz, Huij & Martens 2011; daily CAPM residuals, 12-1 months); 52-week high (George & Hwang 2004) on a total-return index; low volatility (−σ over 252 days) |
| Composite | mean of cross-sectional percentile ranks; any missing signal → ineligible |
| Book | 15 names, buy rank ≤ 15, hold until rank > 45; 0.80 × NAV equally split, whole shares, trades < $150 skipped |
| Hedge | short SPY against Σ β·MV with β = 0.6·OLS β(252d) + 0.4; re-hedge outside a ±5% NAV band |
| Timing | signal at the week's last close, execution at the next session's close (MOC live) |
| Costs | IBKR Pro tiered + pass-through fees, SEC fee, SPY borrow 0.3%/yr, 30% withholding on long dividends, short pays full dividends, √-impact vs 10% of ADV, no interest on cash |

## Research protocol ([`research/PREREGISTRATION.md`](research/PREREGISTRATION.md))

One run, 2001–2025 at $15k, reports:
- net Sharpe with its Lo (2002) standard error, and the Newey-West t on weekly returns;
- stresses at 2× costs and +5 bps slippage;
- three sub-periods;
- a 12-cell sensitivity grid that is reported and never selected, which feeds the deflated
  Sharpe ratio;
- an AUM sweep from $5k to $1B;
- FF5 + momentum attribution with HAC errors.

The gate for full-size live trading is fixed in advance: Sharpe ≥ 0.30, NW t ≥ 1.5, positive
in ≥ 2 of 3 sub-periods, and Sharpe > 0 at 2× costs. Every post-registration change is logged
in [`research/DEVIATIONS.md`](research/DEVIATIONS.md).

## Live loop ([`docs/RUNBOOK.md`](docs/RUNBOOK.md))

```
plan  ──► live/decisions/<asof>.json  ──► git commit/push  ──► submit (pre-open, MOC)  ──► reconcile (Flex)  ──► report
```

- **Same decision code:** `plan` calls the same `compute_scores` and `build_targets` as the
  backtest, and a test pins live targets to the backtest's trades for the same date.
- **Committed decisions:** each decision file carries a SHA-256 of its contents. `submit`
  refuses an uncommitted or edited file, and every order's `orderRef` is
  `entropy-<hash12>`.
- **Plan guards:** `plan` refuses to run when the spec differs from the preregistered hash,
  when the margin cushion is below 10%, or when the live NAV is 8% or more below its peak
  (the spec's pause rule). It also refuses when the daily bar is still forming or is not the
  week's final close.
- **Pre-trade checks:** positions unchanged since `plan`, correct execution day, before the
  MOC cutoff (15:50 ET, 12:50 on early closes), order ≤ 15% NAV, name ≤ 10% NAV,
  gross ≤ 170% NAV, and every order price within 1% of IBKR's last close.
- **Safe submission:**
  - paper-only unless `--live`;
  - every symbol is checked with IBKR before any order is sent;
  - at most one submission per execution day, enforced by both the ledger and IBKR's open
    and executed `entropy-*` orders;
  - an order IBKR rejects makes the command fail.
- **Reconciliation:** the Flex Web Service statement is the record of fills, commissions, cash
  and NAV, kept in a SQLite ledger. Each rebalance reports fill vs official close (bps) and
  commission vs model. A daily shadow backtest of the live period (live minus model NAV,
  decomposed) is not built yet.

## Layout

```
entropy/
  config.py          frozen dataclasses, YAML loader, spec hash
  signals.py         registry + three signals + composite
  portfolio.py       hysteresis selection, whole-share sizing, beta hedge (shared by backtest and live)
  costs.py           IBKR commission, fees, √-impact
  backtest.py        daily share/cash ledger, t+1 close execution
  evaluation.py      Sharpe SE, Newey-West t, deflated Sharpe, HAC attribution
  research.py        the preregistered run and its hash checks
  data/              WRDS download + CRSP loaders (research), IVV universe + IBKR bars (live), XNYS calendar, Panel
  live/              decisions and checks, broker guard, Flex, ledger, reconcile, weekly pipeline
research/            preregistration, deviations, committed result summaries, estimator-noise appendix
live/                committed decision files and reconcile tables
docs/                RUNBOOK.md, RESEARCH_REPORT.md, LIVE_LOG.md
```

## Reproduce

```bash
uv sync --extra research --extra live --extra dev
uv run pytest
uv run python -m entropy pull-crsp          # WRDS licence required; data stays in data/crsp (git-ignored)
uv run python -m entropy research           # refuses to run if the spec or code hash changed
```

## History

v1 was a broad factor-research platform with an ETF paper pilot. It remains in this
repository's history (`main` at `3a5dc19`). Its estimator-noise simulation is kept as
[an appendix](research/appendix_estimator_noise/ESTIMATOR_NOISE.md). v2 replaces it with the
single strategy above in about 3.7k lines of Python, including tests (v1 had 43k).

## License

See [LICENSE](LICENSE).
