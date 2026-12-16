# Runbook (all times US Eastern)

One rebalance per week. The signal uses the last close of the week. Orders are market-on-close
(MOC) orders for the next session, so they fill at the official close, which is the price the
backtest uses. IB Gateway only needs to run while `plan` and `submit` execute.

## One-time setup

| Step | Who | Notes |
|---|---|---|
| `uv sync --extra live --extra research --extra dev` | you | Python ≥ 3.11 |
| IBKR market-data subscriptions (US equities, shared with the paper account) | you | `plan` requests historical daily bars |
| Account base currency = USD (recommended) | you | `nav_usd` converts other bases with IB's `ExchangeRate`, but a USD base keeps Flex NAV in USD too |
| Flex Query (Activity, daily): Equity Summary in Base, Cash Report, Open Positions, Trades (with Order Reference, IB Exec ID, Close Price), Cash Transactions | you | Format XML |
| Flex Web Service token | you | set `IBKR_FLEX_TOKEN` and `IBKR_FLEX_QUERY_ID` as user environment variables; never commit them |
| IB Gateway: paper on port 4002, live on 4001; API "Read-Only" off | you | the CLI refuses non-`DU` accounts or non-paper ports unless `--live` is passed |

## Weekly cycle

| When (ET) | Command | What it does / checks |
|---|---|---|
| Fri after 17:00, or the weekend | `python -m entropy plan` | First refuses when: the spec hash differs from `research/PREREGISTRATION.json`, the IBKR margin cushion is below 10%, or the ledger NAV is 8% or more below its peak (the spec's pause-and-review rule). Then downloads today's IVV holdings and 4 years of IBKR daily bars for members, held names and SPY. Builds the panel, computes scores and targets with the same functions as the backtest, and writes `live/decisions/<asof>.json` (decision hash, positions, targets, prices, orders). Refuses when the last bar is less than 30 minutes past its session close, or is not the week's final session (holiday Fridays handled), and will not replace an existing decision file with a different plan. `--force` overrides all of these except the margin check. |
| Same day | review the orders, then `git add live/decisions/<asof>.json && git commit` (and push) | The pre-trade commitment. `submit` refuses an uncommitted or modified decision file. |
| Next session, before 15:50 (12:50 on early-close days) | `python -m entropy submit --decision live/decisions/<asof>.json` | Refuses if any check fails: positions changed since `plan`, stale decision, wrong execution day, past MOC cutoff, order > 15% NAV, name > 10% NAV, gross > 1.70× NAV, missing price for an order, an order price more than 1% from IBKR's last close, spec not preregistered, margin cushion < 10%, or any EntroPy submission already made for that execution day (from the ledger or from IBKR's open orders and today's executions). Otherwise it checks every symbol with IBKR, then places the MOC orders with `orderRef = entropy-<hash12>` and fails if IBKR rejects any of them. The submission is recorded even if placement stops part-way, so a rerun cannot double up. Use `--dry-run` first. |
| Day after execution, after ~08:00 | `python -m entropy reconcile` | Pulls the Flex statement and loads fills, NAV and cash into `data/live/ledger.sqlite` (deduplicated by exec id). Writes `live/reconcile/<date>.csv`: status (filled, partial, missing, unexpected), fill vs close in bps, commission vs model. |
| Same | `python -m entropy report` | Regenerates `docs/LIVE_LOG.md`: returns net of deposits, vol, Sharpe, drawdown, per-rebalance execution table. Percentages only, no account ids. |

Typical submit window: 08:00–09:25 ET on the execution day. MOC orders entered before the open
wait at IBKR until the exchange accepts them.

## Calendar

XNYS sessions come from `exchange_calendars` (listed here from the library on 2026-12-15; its
horizon is one year ahead). 2027 weekday market holidays: Jan 1, Jan 18, Feb 15, Mar 26,
May 31, Jun 18, Jul 5, Sep 6, Nov 25. Early closes at 13:00, which move the MOC cutoff to
12:50: 2026-12-24 and 2027-11-26. `plan` and `submit` read the calendar, so you never compute
these by hand.

## When something goes wrong

| Symptom | Action |
|---|---|
| `positions_changed` | Something traded since `plan` (manual trade, corporate action). Rerun `plan --force` to replace the decision, then commit it. Never do this after a submission for the same day: `submit` will refuse it as `already_submitted`. |
| `past_moc_cutoff` | Do nothing today. The next weekly `plan` starts from actual positions. |
| `contracts did not qualify` | A ticker changed or was delisted. Nothing was submitted. Check the symbol in TWS and rerun `plan`. |
| Partial or missing fills in `reconcile` | An MOC order that does not execute (for example, the stock halted into the close) expires at the end of the day. The next `plan` starts from actual positions. Log the cause in `docs/LIVE_LOG.md`. |
| Flex error 1019 | The statement is still being generated. `reconcile` retries for about 5 minutes. |
| `drawdown_pause` | The spec's −8% rule. Review before anything else; `--force` resumes deliberately. |
| `low_margin_cushion` | Excess liquidity is under 10% of net liquidation. Reduce exposure by hand; `plan` does not override this. |
| `price_mismatch:SYM` | The stored bar and IBKR's last close disagree by more than 1% (split, bad tick). Investigate before trading. |
| Gateway not reachable | Start IB Gateway, log in (2FA), and check the port (4002 paper, 4001 live). |

## Paper first

Run at least two full weekly cycles on the paper account (`DU…`, port 4002) before any `--live`
run. The phase-0 probe (`plan/phase0/ibkr_probe.py`, local only) checks connectivity, what-if
margin and one paper MOC order.
