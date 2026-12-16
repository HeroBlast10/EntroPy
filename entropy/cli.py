"""Command line: python -m entropy <command> (see docs/RUNBOOK.md)."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from entropy.config import load_config

if TYPE_CHECKING:
    from entropy.live.broker import Broker

log = logging.getLogger("entropy")
PREREG = Path("research/PREREGISTRATION.json")


def cmd_pull_crsp(a: argparse.Namespace) -> int:
    from entropy.data import wrds_pull
    from entropy.data.crsp_names import pull_names

    if not a.names_only:
        manifest = wrds_pull.pull(Path(a.data), a.start, a.end, username=a.username)
        log.info("pulled %s", json.dumps(manifest["rows"]))
    log.info("ticker spells: %d rows", len(pull_names(Path(a.data), username=a.username)))
    return 0


def cmd_prereg(a: argparse.Namespace) -> int:
    from entropy.research import RESEARCH_SOURCES, write_preregistration_record

    record = write_preregistration_record(PREREG, load_config(a.config), RESEARCH_SOURCES)
    log.info("spec %s code %s -> %s", record["spec_sha256"][:12], record["code_sha256"][:12], PREREG)
    return 0


def cmd_research(a: argparse.Namespace) -> int:
    from entropy.data import crsp
    from entropy.research import RESEARCH_SOURCES, check_preregistration, run_all

    cfg = load_config(a.config)
    problems = check_preregistration(PREREG, cfg, RESEARCH_SOURCES)
    if problems and not a.allow_unregistered:
        log.error("Refusing to run: %s differs from %s", problems, PREREG)
        return 2
    out = run_all(cfg, crsp.load_panel(Path(a.data)), crsp.load_factors(Path(a.data)),
                  Path(a.out), Path(a.artifacts), figures=True)
    log.info("primary %s", json.dumps({k: round(v, 4) for k, v in out["primary"].items()}))
    log.info("gate %s", json.dumps(out["gate"]))
    return 0


def _broker(a: argparse.Namespace) -> Broker:
    from entropy.live.broker import Broker

    return Broker(a.host, a.port, a.client_id, allow_live=a.live)


def cmd_plan(a: argparse.Namespace) -> int:
    from entropy.data.universe import fetch_ivv, parse_ivv_csv
    from entropy.live.ledger import Ledger
    from entropy.live.pipeline import run_plan

    universe = parse_ivv_csv(Path(a.universe).read_text(encoding="utf-8")) if a.universe else fetch_ivv()
    with _broker(a) as broker:
        run_plan(load_config(a.config), broker, universe, Ledger(Path(a.ledger)), years=a.years, force=a.force)
    return 0


def cmd_submit(a: argparse.Namespace) -> int:
    from entropy.live.ledger import Ledger
    from entropy.live.pipeline import run_submit

    with _broker(a) as broker:
        problems = run_submit(load_config(a.config), broker, Path(a.decision), Ledger(Path(a.ledger)),
                              dry_run=a.dry_run, require_commit=not a.no_commit_check)
    return 2 if problems else 0


def cmd_reconcile(a: argparse.Namespace) -> int:
    from entropy.live.flex import fetch_flex
    from entropy.live.ledger import Ledger
    from entropy.live.pipeline import flex_credentials, run_reconcile

    xml = Path(a.xml).read_text(encoding="utf-8") if a.xml else fetch_flex(*flex_credentials())
    run_reconcile(load_config(a.config), xml, Ledger(Path(a.ledger)))
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    from entropy.live.ledger import Ledger
    from entropy.live.pipeline import run_report

    log.info("\n%s", run_report(Ledger(Path(a.ledger))))
    return 0


def cmd_consistency(a: argparse.Namespace) -> int:
    from entropy.live.pipeline import run_consistency

    with _broker(a) as broker:
        ok = run_consistency(load_config(a.config), broker, Path(a.data), years=a.years)
    return 0 if ok else 1


def _broker_args(s: argparse.ArgumentParser) -> None:
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=4002, help="4002 paper gateway (default), 4001 live gateway")
    s.add_argument("--client-id", type=int, default=17)
    s.add_argument("--live", action="store_true", help="allow a non-paper account (real money)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m entropy")
    p.add_argument("--config", default="config/strategy.yaml")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("pull-crsp", help="pull CRSP/FF research data from WRDS")
    s.add_argument("--data", default="data/crsp")
    s.add_argument("--start", default="1997-01-01")
    s.add_argument("--end", default="2025-12-31")
    s.add_argument("--username", default=os.environ.get("WRDS_USERNAME"),
                   help="WRDS username (default: $WRDS_USERNAME); password comes from pgpass")
    s.add_argument("--names-only", action="store_true", help="only refresh the PERMNO -> ticker spells")
    s.set_defaults(fn=cmd_pull_crsp)
    s = sub.add_parser("prereg", help="freeze spec and research code hashes")
    s.set_defaults(fn=cmd_prereg)
    s = sub.add_parser("research", help="one-shot preregistered research run")
    s.add_argument("--data", default="data/crsp")
    s.add_argument("--out", default="research/results")
    s.add_argument("--artifacts", default="data/research/v2")
    s.add_argument("--allow-unregistered", action="store_true")
    s.set_defaults(fn=cmd_research)
    s = sub.add_parser("plan", help="weekly: fetch IVV + IBKR bars, write live/decisions/<asof>.json")
    _broker_args(s)
    s.add_argument("--universe", help="IVV holdings CSV (default: download today's)")
    s.add_argument("--years", type=int, default=4)
    s.add_argument("--ledger", default="data/live/ledger.sqlite")
    s.add_argument("--force", action="store_true",
                   help="override: week-end and final-bar timing, drawdown pause, unregistered spec, "
                        "replacing an existing decision file")
    s.set_defaults(fn=cmd_plan)
    s = sub.add_parser("submit", help="pre-open: checks, then MOC orders for a committed decision")
    _broker_args(s)
    s.add_argument("--decision", required=True)
    s.add_argument("--ledger", default="data/live/ledger.sqlite")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--no-commit-check", action="store_true", help="skip the git-commit requirement")
    s.set_defaults(fn=cmd_submit)
    s = sub.add_parser("reconcile", help="after close: Flex statement -> ledger -> live/reconcile/<date>.csv")
    s.add_argument("--xml", help="saved Flex XML (default: download via IBKR_FLEX_TOKEN/IBKR_FLEX_QUERY_ID)")
    s.add_argument("--ledger", default="data/live/ledger.sqlite")
    s.set_defaults(fn=cmd_reconcile)
    s = sub.add_parser("consistency", help="pre-live: CRSP vs IBKR composite agreement (last 12 CRSP months)")
    _broker_args(s)
    s.add_argument("--data", default="data/crsp")
    s.add_argument("--years", type=int, default=6, help="IBKR history; S1 needs ~3.1 years before the window")
    s.set_defaults(fn=cmd_consistency)
    s = sub.add_parser("report", help="regenerate docs/LIVE_LOG.md from the ledger")
    s.add_argument("--ledger", default="data/live/ledger.sqlite")
    s.set_defaults(fn=cmd_report)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        stream=sys.stdout)
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except (ConnectionError, TimeoutError) as exc:
        log.error("IB Gateway/TWS not reachable at %s:%s (%s)", getattr(args, "host", "?"),
                  getattr(args, "port", "?"), type(exc).__name__)
    except (FileNotFoundError, PermissionError, RuntimeError, ValueError) as exc:
        log.error("%s", exc)
    return 2
