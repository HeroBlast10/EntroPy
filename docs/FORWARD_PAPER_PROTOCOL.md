# Frozen weekly paper strategy

Registration: `config/paper_freeze_public_20261103.json`. The registration time is the
actual UTC creation time, not the date of the historical research or the earlier
Claude conversation. Its `freeze_id` hashes the complete spec; source/config
hashes canonicalize CRLF to LF so a fresh Git checkout can verify them. Data
hashes continue to use exact bytes.

## Strategy fixed at registration

The existing `etf_momentum_v1` pilot is used without changing its parameters.
This choice reuses the completed small-account workflow rather than creating
another alpha model. It is a long-only ETF observation pilot, not a deployment
of the historical CRSP long/short residual-momentum experiment.

| Item | Frozen rule |
| --- | --- |
| Universe | QQQ, IWM, EFA, EEM, IEF, TLT, GLD, DIA; SPY benchmark |
| Signal | Adjusted close at t−21 / adjusted close at t−252 − 1; positive values only |
| Selection | Top three, deterministic ticker tie-break |
| Weight | Inverse 20-session annualized volatility; target gross 20%, max 10% per ETF |
| Eligibility | Price ≥ USD 5 and mean 20-session dollar volume ≥ USD 5 million |
| Cash | Unallocated budget stays in cash; no renormalization after caps |
| Budget | USD 12,000 research capital; min trade USD 50; existing paper risk limits apply |
| Modeled costs | 10 bps on traded dollars plus USD 1 per filled order; not broker fee quotes |
| Rebalance | First XNYS trading session of each week, including holiday weeks |

The signal uses the prior completed exchange close after a 15-minute buffer.
A decision must be persisted before the execution session opens and its signal
close must be later than registration. First-run exceptions and historical
backfills are prohibited. A missing weekly decision stays missing. Late
commissions can appear in later observations without changing the decision.

## Commands

From the repository root:

```powershell
python scripts/freeze_paper_strategy.py verify --manifest config/paper_freeze_public_20261103.json

# Daily scheduled entry: refreshes only when a weekly decision is due.
# Reads the broker; does not submit orders.
python scripts/run_frozen_paper.py --manifest config/paper_freeze_public_20261103.json

# Explicit cached-data check; stale data produces a blocked run.
python scripts/ibkr_workflow.py daily --profile etf --freeze-manifest config/paper_freeze_public_20261103.json

# After a pre-open decision exists, inspect current broker gates.
python scripts/ibkr_workflow.py preview --profile etf --freeze-manifest config/paper_freeze_public_20261103.json

# Existing explicit paper submission boundary, only after broker conditions pass.
python scripts/ibkr_workflow.py submit --profile etf --freeze-manifest config/paper_freeze_public_20261103.json --account DU_YOUR_ACCOUNT --submit-paper-orders
```

The submission command requires a real DU account identifier in place of the
placeholder. Existing checks for realtime quotes, settled USD, paper account,
position ownership, daily limits and reconciliation still apply. The frozen
protocol adds a mandatory prior decision; the original unfrozen commands remain
available for separate research. Gateway login is interactive.

The installer previews its settings unless `-Install` is passed:

```powershell
./scripts/install_frozen_paper_task.ps1 -Manifest ./config/paper_freeze_public_20261103.json -Python (Get-Command python).Source
./scripts/install_frozen_paper_task.ps1 -Manifest ./config/paper_freeze_public_20261103.json -Python (Get-Command python).Source -Install
```

The Windows task checks daily at 21:05 local machine time, currently UTC+8. That
is before the US open in both DST regimes. Exchange-calendar logic limits
decision generation to the next first trading session of a week. Daily checks
handle Monday holidays and temporary machine downtime; they do not authorize
late creation. The task runs only in the logged-in user's session, uses
`pythonw.exe`, and has no order-submission flags. A changed machine timezone
requires reviewing the trigger. It does not log in to Gateway or buy market data.

## Evidence and acceptance

Records live under `data/live/forward_paper/<freeze_id>/`:

- `decisions/<execution-date>.json`: immutable weights, decision-close prices,
  source hashes, signal/execution dates and pre-open recording timestamp.
- `observations/*.json`: successful and blocked runs, reconciliation status,
  actual executions joined to the strategy and session, commissions, and cost
  comparisons. Multiple observations can refer to one decision.
- `logs/*.log`: dated scheduled-run output.

Fill-price shortfall is signed against the recorded unadjusted decision close.
It includes overnight market movement and is not pure broker slippage. The
modeled bps charge and per-order fee are shown alongside actual filled-notional
and observed commissions, charging the modeled minimum only once per order.
Unknown commissions stay unknown. Records are exclusively created, never
replaced. They are local audit evidence, not an externally timestamped registry.

Current acceptance covers registration, calendar/timing checks, code drift,
data freshness, immutability, broker-ledger linkage and repeatability. A real
forward performance claim additionally requires actual fills, cash/corporate
action accounting, and reconciled broker statements across time. Zero fills
does not establish performance. Existing delayed-data and HKD/USD restrictions
can still prevent the broker phase; failures are recorded without simulated fills.

To change parameters or code, create a new manifest path and series. Keep the
old registration, data snapshots and observations. Never reuse its ID.
