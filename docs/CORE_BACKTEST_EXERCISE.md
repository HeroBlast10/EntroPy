# Core implementation exercise

The October plan calls for a backtest of at most 300 lines written by the
project owner without AI. That ownership exercise remains a human task.
The repository supplies inputs and a checker, not a completed personal solution.

```powershell
python scripts/core_backtest_exercise.py prepare
# Independently write your code using prices.csv and weights.csv.
# Save date,nav columns, then compare:
python scripts/core_backtest_exercise.py check --candidate path/to/your_nav.csv
```

Use USD 10,000 starting cash; no initial positions; daily close marking; mark
existing holdings before trading today's targets. Only `is_rebalance=True`
permits new targets, with retries for unfilled integer-share instructions.
Trade whole shares by flooring target dollar gaps divided by current price;
full exits restore a near-integer count within floating-point tolerance. Charge
10 bps of actual traded notional; other fees, borrow and impact are zero and
participation caps are disabled. Targets leave cash and include explicit exits.
The CSV calendar is a synthetic business-day fixture, not an exchange calendar.

The checker requires one finite NAV for every reference date, no duplicates or
extra dates, and a maximum absolute error of USD 1e−7. Passing this fixture does
not validate market-data ingestion or production readiness.

Before discussing results, explain and rederive these contracts:

| Contract | What to explain | Existing implementation |
| --- | --- | --- |
| Historical identity and availability | Why PERMNO, dated membership, delisting returns and financial vintage are distinct | `docs/data_dictionary.md` |
| Label maturity | A training label must end before the validation boundary; overlapping horizons require purge | `core/data/returns.py` |
| Rolling validation | Factor choices use training history; evaluate the resulting fixed composite on later dates | `core/evaluation/walkforward.py` |
| NAV | Prior marked holdings earn returns; cash and actual fills, fees and borrow reconcile to net NAV | `core/execution/backtest/vectorized_daily.py` |
| Costs | Traded-dollar bps, one-way turnover, minimum commission and borrow have different denominators | `core/execution/cost_models/us_equity.py` |

Source paths above are relative to `quant_platform/` where they start with
`core/`. The historical close-target engine and the IBKR pilot's next-open
engine use different timing conventions; describe the convention being tested.
