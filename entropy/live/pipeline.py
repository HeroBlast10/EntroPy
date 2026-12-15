"""Weekly live cycle: plan -> commit decision -> submit (pre-open) -> reconcile -> report.

``plan_decision`` is pure and calls the same ``compute_scores``/``build_targets`` as the
backtest; everything else here is I/O around it.
"""
from __future__ import annotations

import logging
import math
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from entropy.config import Config
from entropy.costs import commission
from entropy.data.calendar import ET, next_session
from entropy.data.panel import Panel
from entropy.evaluation import max_drawdown, sharpe
from entropy.live.broker import Broker, order_ref
from entropy.live.ledger import Ledger
from entropy.live.orders import HEDGE, Decision, pretrade_checks
from entropy.portfolio import build_targets, shrunk_betas
from entropy.signals import compute_scores

log = logging.getLogger(__name__)
DECISIONS = Path("live/decisions")
RECONCILE = Path("live/reconcile")
LEDGER = Path("data/live/ledger.sqlite")
BARS = Path("data/live/bars")


def plan_decision(panel: Panel, positions: Mapping[str, int], nav: float, cfg: Config,
                  extra_prices: Mapping[str, float] | None = None) -> tuple[Decision, pd.Series]:
    """Decision for the panel's last date. ``extra_prices`` covers held names outside the panel
    (e.g. removed from the index); a held name without any price is treated as halted and held."""
    i = len(panel.dates) - 1
    asof = panel.dates[i]
    scores = compute_scores(panel, pd.DatetimeIndex([asof]), cfg.signals).iloc[0]
    prices = panel.close.iloc[i].astype(float)
    if extra_prices:
        prices = pd.concat([prices, pd.Series(extra_prices, dtype=float).drop(prices.index, errors="ignore")])
    held = pd.Series({s: int(q) for s, q in positions.items() if s != HEDGE}, dtype="int64")
    spy = float(panel.mkt_close.iloc[i])
    t = build_targets(scores, prices, held, shrunk_betas(panel.ret, panel.mkt_ret, i, cfg.strategy),
                      spy, int(positions.get(HEDGE, 0)), nav, cfg.strategy)
    targets = {**{s: int(q) for s, q in t.long_shares.items()}, HEDGE: int(t.hedge_shares)}
    price_map = {s: float(prices[s]) for s in targets if s in prices.index and math.isfinite(prices[s])}
    price_map[HEDGE] = spy
    decision = Decision.build(str(asof.date()), str(next_session(asof).date()), cfg.spec_hash(), nav,
                              positions, targets, price_map)
    return decision, scores


def is_week_end(day: pd.Timestamp) -> bool:
    """True when the next NYSE session falls in a later ISO week (Friday, or Thursday before a
    holiday Friday)."""
    return next_session(day).isocalendar()[:2] != pd.Timestamp(day).isocalendar()[:2]


def _long_bars(bars: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    parts = [f.stack().rename(k) for k, f in bars.items()]
    return pd.concat(parts, axis=1).rename_axis(["date", "symbol"]).reset_index()


def run_plan(cfg: Config, broker: Broker, universe: pd.DataFrame, years: int = 4,
             out_dir: Path = DECISIONS, force: bool = False) -> Path:
    """Fetch bars, build the live panel, write the decision file for the latest weekly signal date."""
    from entropy.data import ibkr_bars
    from entropy.live.panel import build_live_panel

    positions, nav = broker.positions(), broker.nav()
    members = list(universe["ticker"])
    symbols = sorted(set(members) | set(positions) | {HEDGE})
    bars = ibkr_bars.fetch(broker.ib, symbols, years=years)
    panel = build_live_panel(bars["adj"], bars["raw"], bars["volume"], members, market=HEDGE)
    asof = panel.dates[-1]
    if not is_week_end(asof) and not force:
        raise RuntimeError(f"{asof.date()} is not the last session of its week; rerun after the week's "
                           "final close or pass --force")
    BARS.mkdir(parents=True, exist_ok=True)
    _long_bars(bars).to_parquet(BARS / f"{asof.date()}.parquet", index=False)
    extra = {s: float(bars["raw"][s].dropna().iloc[-1]) for s in positions
             if s not in panel.close.columns and s != HEDGE and s in bars["raw"] and bars["raw"][s].notna().any()}
    decision, scores = plan_decision(panel, positions, nav, cfg, extra_prices=extra)
    scores.rename("score").to_frame().to_parquet(BARS / f"{asof.date()}_scores.parquet")
    path = decision.write(out_dir)
    log.info("universe as of %s: %d members; scored %d", universe.attrs.get("as_of"), len(members),
             int(scores.notna().sum()))
    for o in decision.orders:
        log.info("  %-4s %5d %-6s ~%.0f USD", o.action, o.qty, o.symbol, o.qty * decision.prices.get(o.symbol, np.nan))
    log.info("decision %s -> %s; commit and push it before submitting", decision.decision_hash[:12], path)
    return path


def committed(path: Path) -> bool:
    """True when ``path`` is tracked and identical to HEAD (the pre-trade commitment)."""
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], capture_output=True, check=False)
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)], capture_output=True, check=False)
    return tracked.returncode == 0 and clean.returncode == 0


def run_submit(cfg: Config, broker: Broker, decision_path: Path, ledger: Ledger, dry_run: bool = False,
               require_commit: bool = True) -> list[str]:
    """Pre-trade checks, then MOC orders tagged with the decision hash. Returns the problems found."""
    decision = Decision.load(decision_path)
    ref = order_ref(decision.decision_hash)
    problems = pretrade_checks(decision, broker.positions(), pd.Timestamp.now(ET), cfg)
    if require_commit and not committed(decision_path):
        problems.append("decision_not_committed")
    if ledger.submitted(decision.decision_hash) or broker.already_submitted(ref):
        problems.append("already_submitted")
    if problems:
        log.error("refusing to submit %s: %s", decision_path, ", ".join(problems))
        return problems
    orders = decision.orders
    if dry_run:
        for o in orders:
            log.info("[dry-run] MOC %s %d %s", o.action, o.qty, o.symbol)
        return []
    broker.place_moc(orders, ref)
    ledger.record_submission(decision.decision_hash, ref, decision.asof, decision.execution_date, len(orders),
                             pd.Timestamp.now(ET).isoformat())
    return []


def run_reconcile(cfg: Config, xml: str, ledger: Ledger, decisions: Path = DECISIONS,
                  out_dir: Path = RECONCILE) -> pd.DataFrame | None:
    """Load a Flex statement into the ledger and reconcile the decision executed on its trade date."""
    from entropy.live.flex import parse_flex
    from entropy.live.reconcile import reconcile_orders

    report = parse_flex(xml)
    added = ledger.add_fills(report.trades), ledger.add_nav(report.nav), ledger.add_cash(report.cash_transactions)
    log.info("ledger: +%d fills, %d nav rows, +%d cash rows", *added)
    ours = report.trades[report.trades["order_ref"].fillna("").str.startswith("entropy-")]
    if ours.empty:
        log.info("no EntroPy executions in this statement")
        return None
    day = str(ours["trade_date"].max().date())
    match = [Decision.load(p) for p in sorted(Path(decisions).glob("*.json"))]
    match = [d for d in match if d.execution_date == day]
    if not match:
        log.warning("no decision file executes on %s", day)
        return None
    d = match[-1]
    intended = {o.symbol: (o.qty if o.action == "BUY" else -o.qty) for o in d.orders}
    trades = ours[ours["order_ref"] == order_ref(d.decision_hash)]
    closes = trades.groupby("symbol")["close_price"].last().to_dict()
    model = {s: commission(abs(q), float(closes.get(s, d.prices.get(s, np.nan))), cfg.costs) for s, q in intended.items()}
    table = reconcile_orders(intended, trades, closes, model_commission=model)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / f"{day}.csv", float_format="%.4f")
    log.info("reconciled %s: %s", day, table["status"].value_counts().to_dict())
    return table


def live_returns(nav: pd.Series, cash: pd.DataFrame) -> pd.Series:
    """Daily returns net of deposits/withdrawals: r_t = (NAV_t - flow_t) / NAV_{t-1} - 1."""
    flows = cash[cash["type"].fillna("").str.contains("Deposit|Withdraw", regex=True)]
    flow = flows.groupby(pd.to_datetime(flows["date"]))["amount"].sum().reindex(nav.index, fill_value=0.0)
    return ((nav - flow) / nav.shift(1) - 1.0).dropna()


def run_report(ledger: Ledger, reconcile_dir: Path = RECONCILE, out: Path = Path("docs/LIVE_LOG.md")) -> str:
    """Regenerate the live log from the ledger and the committed reconcile files."""
    import sqlite3
    from contextlib import closing

    nav = ledger.nav()
    with closing(sqlite3.connect(ledger.path)) as con:
        cash = pd.read_sql_query("SELECT * FROM cash", con, parse_dates=["date"])
    lines = ["# Live log", "", ("Generated by `python -m entropy report` from the IBKR Flex ledger. "
                                "Short samples: treat every statistic as descriptive."), ""]
    if len(nav) >= 2:
        r = live_returns(nav, cash)
        lines += ["| Since | Days | Cum. return | Ann. vol | Sharpe | Max DD |", "|---|---|---|---|---|---|",
                  (f"| {nav.index[0].date()} | {len(r)} | {float((1 + r).prod() - 1):.2%} | "
                   f"{float(r.std() * np.sqrt(252)):.2%} | {sharpe(r):.2f} | {max_drawdown((1 + r).cumprod()):.2%} |"), ""]
    files = sorted(Path(reconcile_dir).glob("*.csv"))
    if files:
        lines += ["| Execution date | Orders | Filled | Fill vs close (bps, notional-wtd) | Commission | Model |",
                  "|---|---|---|---|---|---|"]
        for f in files:
            t = pd.read_csv(f, index_col=0)
            notional = (t["filled"].abs() * t["avg_price"]).fillna(0.0)
            bps = float((t["fill_vs_close_bps"].fillna(0.0) * notional).sum() / notional.sum()) if notional.sum() else 0.0
            lines.append(f"| {f.stem} | {len(t)} | {int((t['status'] == 'filled').sum())} | {bps:+.1f} | "
                         f"{t['commission'].sum():.2f} | {t['model_commission'].sum():.2f} |")
    text = "\n".join(lines) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return text


def flex_credentials() -> tuple[str, str]:
    token, query = os.environ.get("IBKR_FLEX_TOKEN"), os.environ.get("IBKR_FLEX_QUERY_ID")
    if not token or not query:
        raise RuntimeError("set IBKR_FLEX_TOKEN and IBKR_FLEX_QUERY_ID in the environment")
    return token, query


def run_consistency(cfg: Config, broker: Broker, crsp_dir: Path, years: int = 6, months: int = 12,
                    out: Path = Path("research/results/consistency.csv")) -> bool:
    """Preregistered pre-live check: CRSP vs IBKR composites over the last ``months`` of CRSP."""
    from entropy.data import crsp, ibkr_bars
    from entropy.data.calendar import weekly_signal_dates
    from entropy.data.crsp_names import symbol_map
    from entropy.live.consistency import compare_sources, consistency_passes
    from entropy.live.panel import build_live_panel

    research = crsp.load_panel(crsp_dir)
    names = pd.read_parquet(Path(crsp_dir) / "names.parquet")
    end = research.dates[-1]
    weeks = weekly_signal_dates(research.dates)
    dates = weeks[weeks > end - pd.DateOffset(months=months)]
    in_window = research.member.loc[dates].any()
    mapping = {p: s for p, s in symbol_map(names, end).items() if p in in_window.index and in_window[p]}
    bars = ibkr_bars.fetch(broker.ib, sorted(set(mapping.values()) | {HEDGE}), years=years)
    live = build_live_panel(bars["adj"], bars["raw"], bars["volume"], list(mapping.values()), market=HEDGE)
    table = compare_sources(research, live, mapping, dates, cfg.signals)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, float_format="%.4f")
    ok = consistency_passes(table)
    log.info("consistency over %d weeks, %d mapped names: median Spearman %.3f, median top-15 overlap %.0f -> %s",
             len(table), len(mapping), table["spearman"].median(), table["topk_overlap"].median(),
             "PASS" if ok else "FAIL")
    return ok
