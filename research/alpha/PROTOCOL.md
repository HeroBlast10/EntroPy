# EntroPy Alpha — research protocol (Step 0)

This protocol was committed before any model result existed. The machine-readable copy, with every
constant and grid, is [`protocol.json`](protocol.json). The code reads its constants from
`conf/alpha/*.yaml`, which `protocol.json` records.

## Question

Can an ML model on the 153 published JKP characteristics deliver positive net-of-cost,
market-neutral returns at institutional size? The universe is US common stocks excluding micro and
nano caps. Optionally, an overlay of alternative data (analyst revisions, option-implied volatility,
securities lending) is added on top.

## Universe

- **Source and filter.** JKP `contrib_global_factor.global_factor`, with `excntry = USA` and the JKP
  main-observation filter (`common`, `primary_sec`, `obs_main`, `exch_main` all equal to 1).
- **Size and liquidity.** `size_grp` must be small, large or mega (NYSE breakpoints). Price must be at
  least $5 and `dolvol_126d` at least $1M per day.
- **Timing.** The universe is decided at each month-end t using only information available at t.
- **Delistings.** Delisted names are held, and marked through the delisting returns that CRSP CIZ
  embeds in its daily returns.

## Timeline

| Segment | Holding months | Use |
|---|---|---|
| Training history | targets realized from 1972-02 | fitting only |
| DEV | 1995-01 … 2015-12 | every design choice |
| DEV for the alternative-data rung | 2005-01 … 2015-12 | alt data start in 2002–2003 |
| TEST (locked) | 2016-01 … 2025-12 | one shot, after the freeze |
| Holdout outside the US (locked) | 1995–2025 | one shot, after the freeze |

**Folds.** For holding year Y:
- training targets are realized from 1972-02 to Dec Y−6;
- validation targets are realized from Jan Y−5 to Dec Y−1;
- the out-of-sample formation months run from Dec Y−1 to Nov Y.

Refits are yearly, on an expanding window. Hyperparameters are chosen on validation inside each fold.

**Lock.** `alpha/protocol.py` refuses daily rows after 2015-12-31, formation months after 2015-11,
and every market other than the US. The refusal lifts only for `Gate.unlocked`, which requires the
sha256 of `freeze.json` and unchanged code.

## Disclosure

The owner has already seen 2016–2025 results for BD's 24 signals on S&P 500 and midcap stocks.

- For the alternative-data rung, the US TEST is therefore *quasi* out-of-sample.
- The mitigations:
  - only BD's v1 signal definitions are used, and they were preregistered before BD's TEST unlock;
  - BD's post-unlock v2 refinements are excluded;
  - the JKP feature set is fixed by the literature;
  - all ML hyperparameters are chosen inside each fold.
- The holdout outside the US is the clean out-of-sample verdict for the core model.

## Model ladder

| Rung | Model |
|---|---|
| L0 | Equal weight of the 13 JKP theme composites. Signs come from the training-window IC. |
| L1 | Ridge on the 153 ranked characteristics |
| L2 | LightGBM |
| L3 | MLP in the style of GKX NN3 (32-16-8), average of 10 seeds |
| L4 | Ensemble: mean of the monthly z-scores of L1, L2 and L3 |
| L5 | z(L4) + w · z(equal weight of the analyst, options and short-lending composites) |

**Target.** JKP `ret_exc_lead1m`, winsorized at 1/99 and demeaned within each month. A rank-gauss
version is a logged DEV alternative.

## Portfolio and costs

**Optimizer.** An OSQP quadratic program on a factor risk model: market, 11 GICS sectors and
10 styles.
- **Neutrality:** dollar, beta and sector.
- **Risk:** 10% annual ex-ante volatility, gross at most 4×.
- **Position limits:** each name at most min(1.5% of NAV, 20% of ADV).
- **Trade limits:** each trade at most 10% of ADV.
- **Shorting:** no new short when the borrow fee is 5% a year or more.
- **Cost terms:** an L1 term for half-spread plus commission, and a linearized square-root impact
  term, both scaled by λ_tc.

**Execution.** At the close of the trading day after formation. Positions are marked daily, and AUM is
held constant at $100M for cost purposes.

**Costs.**
- **Half-spread:** TAQ effective spread, then CRSP quoted spread, then Abdi–Ranaldo, then a size default.
- **Impact:** η = 0.20 × σ × √(trade/ADV).
- **Commission:** 0.5 bp, plus a 0.25 bp SEC fee on sells.
- **Borrow:** the Markit fee, or 25/75 bp when Markit is missing.
- **Financing:** 40 bp a year on long notional above NAV.

**Stresses.** Costs at 2× and 3×; delays of 0, 2 and 5 days. Capacity runs at $10M–$5B.

## Discipline

- **Experiment log.** Every portfolio-level DEV run is logged automatically
  (`experiment_log.csv`). Only distinct `kind=trial` configurations count: the budget is
  **60** (the planned grid has 39), and they set N for the deflated Sharpe ratio and the PBO.
- **Free DEV knobs:** the target transform, λ_tc ∈ {0.5, 1, 2} and w ∈ {0.25, 0.5}. Everything else
  is a constant.
- **Headline, chosen a priori: L4.** Its frozen configuration is the L4 trial with the highest DEV
  net Sharpe at $100M. L5 is secondary. All rungs and the reference portfolios run frozen on TEST.
- **DEV floor.** If the headline's DEV net Sharpe at $100M is below 0.5, the owner is consulted
  before the freeze. TEST stays locked.
- **Holdout outside the US.**
  - *Markets:* MSCI developed markets other than the US with at least 150 JKP stocks
    (small/large/mega) at 2010-12. The resulting list is in `protocol.json`.
  - *Method:* the US model fitted for year Y is applied to year Y.
  - *Portfolios:* monthly, rank-weighted, sector-neutral, with flat costs of 10/20/40 bp for
    mega/large/small caps.
- **Reporting.** Every preregistered metric is reported whatever the outcome. Anything after the
  TEST unlock is a post-unlock diagnostic and is never quoted as out-of-sample. Deviations are
  logged in `research/alpha/DEVIATIONS.md`.
