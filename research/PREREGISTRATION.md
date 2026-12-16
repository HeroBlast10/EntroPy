# EntroPy v2 preregistration

Written 2026-12-15, before any backtest of this specification on real data. The frozen
spec and code hashes are in [`PREREGISTRATION.json`](PREREGISTRATION.json);
`python -m entropy research` refuses to run if either differs. The Git push time of the
commit that adds these two files is the external timestamp.

## Question

Can a small personal account ($15,000, whole shares, IBKR retail costs) earn a positive
net return from three published, price-only equity anomalies in the S&P 500, hedged to
zero market beta with SPY? And how close does live execution come to the model?

This is a replication-and-implementation study, not a search. Signal definitions and
parameters come from the original papers. Their samples largely end before 2000, so
2001–2025 is post-publication evidence relative to the definitions. It is **not**
untouched by the author: momentum-type signals on S&P 500 stocks over 2006–2025 were
examined in earlier, separate work. No historical window here is called a locked test.
The only genuinely out-of-sample evidence will be the live record.

## Data

- CRSP CIZ daily stock file (`crsp.dsf_v2`): total return (delisting returns embedded),
  price-only return, absolute price, volume. 1997-01-01 to 2025-12-31.
- S&P 500 membership spells (`crsp_a_indexes.dsp500list_v2`), keyed by PERMNO.
- SPY (PERMNO 84398) as the hedge and market series.
- Daily Fama-French five factors plus momentum, for attribution only.

## Specification (`config/strategy.yaml`, hash `spec_sha256`)

Signals at signal date t (row i), using rows ≤ i only:
- **S1 residual momentum** (Blitz, Huij & Martens 2011), adapted to daily data: CAPM α, β
  of daily returns on SPY over rows [i−755, i−21]; score = sum of residuals over rows
  [i−251, i−21] divided by their standard deviation. Adaptation: CAPM instead of FF3,
  so the signal can be computed live from IBKR prices.
- **S2 52-week high** (George & Hwang 2004): total-return index at t ÷ its maximum over
  rows [i−251, i]. A total-return index is used because IBKR's adjusted series is
  dividend-adjusted.
- **S3 low volatility**: −standard deviation of daily returns over rows [i−251, i].
- Each window needs ≥ 90% valid returns, and a name needs ≥ 777 sessions from its first
  return through t (`min_history`; corrected wording, see deviation 3).
- **Composite**: mean of the three cross-sectional percentile ranks among names that are
  S&P 500 members at t, have a close at t, have all three signals and meet `min_history`.

Portfolio:
- Weekly. The signal is the last trading day of each calendar week. Trades execute at
  the next session's close (market-on-close live).
- Hold a name while its composite rank is ≤ 45. Fill up to 15 names with the
  best-ranked names whose close at t is between $10 and $250.
- Each slot is 0.80 × NAV / 15, rounded to whole shares at the signal-date close.
  A held name is resized only if the change is worth ≥ $150. Halted names keep their
  shares; names that leave the index are sold; delisted names are liquidated at their
  last value.
- Hedge: short SPY to offset Σ β_i × MV_i, with β_i = 0.6 × OLS β (252 days) + 0.4.
  Re-hedge only when |net β exposure| > 5% of NAV.
- Live limits: gross ≤ 170% of NAV, name ≤ 10%, order ≤ 15%.

Costs and frictions:
- IBKR Pro tiered: $0.0035/share, $0.35 minimum, capped at 1% of value, plus
  $0.0015/share pass-through fees.
- SEC fee 0.00278% on sells. SPY borrow 0.30%/yr.
- 30% withholding on long dividends; the SPY short pays 100% of its dividends.
- Square-root impact: σ × √(q ÷ (10% × 20-day ADV)) × notional. Negligible at $15k.
- No interest on cash. Returns are not reduced by a risk-free rate.

## Evaluation (one run of `python -m entropy research`)

1. **Primary:** 2001-01-01 → 2025-12-31 at $15,000. Report:
   - net Sharpe with the Lo (2002) standard error;
   - Newey-West t on weekly returns (lags ⌊4(T/100)^{2/9}⌋);
   - annual return, volatility and maximum drawdown;
   - cost drag by component, turnover, and Sharpe before trading costs.
2. **Stresses:** all costs × 2; +5 bps slippage per trade.
3. **Sub-periods:** 2001–2008, 2009–2016, 2017–2025.
4. **Sensitivity grid, reported and never selected:** names ∈ {10, 15, 25} × hold band ∈
   {2×, 3×} × cadence ∈ {weekly, biweekly} = **12 trials**. The deflated Sharpe ratio of
   the primary uses 12 trials and the grid's Sharpe dispersion.
5. **AUM study:** the identical spec at starting NAV of $5k, $15k, $50k, $250k, $1M,
   $10M, $100M and $1B. No shape is assumed in advance.
6. **Attribution:** daily net returns on FF5 + momentum with HAC standard errors.

**Gate for full-size live trading:** all of
- net Sharpe ≥ 0.30;
- weekly NW t ≥ 1.5;
- positive Sharpe in ≥ 2 of 3 sub-periods;
- Sharpe > 0 at 2× costs.

If the gate fails, the strategy is not changed. It is traded at about $5,000 as an
explicitly labelled implementation pilot, or not at all, at the owner's choice.

**Before live trading (not part of the gate):** on the latest 12 months, compare
composites computed from CRSP and from IBKR prices for the same names. Required:
Spearman ≥ 0.95 and top-15 overlap ≥ 12 in ≥ 90% of weeks.

## Deviations

Any change to the specification, the research code or the evaluation after this commit
is a deviation. It is recorded in `research/DEVIATIONS.md` with its reason and starts a
new preregistration and, once live, a new live series. Code changes that do not alter
results (comments, formatting) are recorded too.
