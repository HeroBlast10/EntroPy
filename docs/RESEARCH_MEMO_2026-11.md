# Public research scope and prospective ETF protocol

Updated 2026-11-03 after distribution isolation. Restricted experiments and
their results have been removed from this public memo. The preceding memo is
retained only in the owner's ignored private archive and repository backup.

## Public question

The public project demonstrates how factor signals become dated portfolio
targets, how actual modeled fills alter holdings and cash, and how transaction
costs affect subsequent net asset value. The ETF example is a reproducible
accounting walkthrough; it does not establish profitable incremental alpha.

Data identity, availability, signal timing and return accounting are separate
contracts. A current-symbol universe cannot retrospectively establish historical
membership. An adjusted price series can be revised by its supplier. Likewise,
assigning a publication date to financial data does not prove that its vendor
version was available at that time. Public data utilities retain those distinctions.

## Public estimator study

The [estimator-noise experiment](ESTIMATOR_NOISE_2026-11.md) uses synthetic
stationary Gaussian paths and the existing spectral-entropy and rescaled-range
Hurst kernels. Its protocol, all four summary rows and reproduction command are
included. A controlled population perturbation can be small relative to the
variation of finite-window estimates. This is a measurement-sensitivity result,
not market predictability or trading evidence.

The experiment retains upstream source attribution in the kernel files. Moving
other research into private storage does not remove those attributions or
relabel externally sourced code as independently authored.

## ETF walkthrough and prospective observations

Install `pip install ".[demo]"` and run `entropy-demo` to download the current
eight-ETF Yahoo sample. The example uses positive 12–1 momentum, inverse-volatility
allocation and weekly rebalancing. It records dated prices, modeled trades,
daily cash/NAV and input hashes. Download failures stop the run; the explicit
synthetic option supplies a separate accounting smoke test. See the
[download API reference](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html)
for the adjustment and date-range options.

The registered IBKR pilot is a different evidence stream. The
[forward protocol](FORWARD_PAPER_PROTOCOL.md) fixes settings, current symbols and
source/config hashes. Decisions use a post-registration completed close and
must be recorded before the next eligible execution session opens. Missing
decisions cannot be reconstructed later. Actual broker fills, fees and
reconciliation status are observed separately from model outputs.

The existing broker gates still require a paper account, current data, adequate
settled USD and appropriate market-data/accounting conditions. A zero-fill
ledger provides no forward return evidence. Price shortfall against the prior
decision close includes overnight market movement and is not pure slippage.

## Reproducibility and ownership

The public wheel and clean source snapshot exclude restricted model backends,
dependent experiments, notebooks, configuration grids and report assets.
Consequently their historical results are not claimed to be reproducible from
this distribution. The public test suite measures the retained implementation;
historical private-suite counts are not used as its acceptance count.

The [core exercise](CORE_BACKTEST_EXERCISE.md) provides a controlled price/target
fixture and a NAV checker. The owner still needs to write the small backtest
independently and explain its timing, holdings, costs and cash identity. A
checker pass establishes agreement on that fixture, not personal authorship.
