"""Command line: python -m entropy <command> (see docs/RUNBOOK.md)."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from entropy.config import load_config

log = logging.getLogger("entropy")
PREREG = Path("research/PREREGISTRATION.json")


def cmd_pull_crsp(a: argparse.Namespace) -> int:
    from entropy.data import crsp

    manifest = crsp.pull(Path(a.data), a.start, a.end)
    log.info("pulled %s", json.dumps(manifest["rows"]))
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m entropy")
    p.add_argument("--config", default="config/strategy.yaml")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("pull-crsp", help="pull CRSP/FF research data from WRDS")
    s.add_argument("--data", default="data/crsp")
    s.add_argument("--start", default="1997-01-01")
    s.add_argument("--end", default="2025-12-31")
    s.set_defaults(fn=cmd_pull_crsp)
    s = sub.add_parser("prereg", help="freeze spec and research code hashes")
    s.set_defaults(fn=cmd_prereg)
    s = sub.add_parser("research", help="one-shot preregistered research run")
    s.add_argument("--data", default="data/crsp")
    s.add_argument("--out", default="research/results")
    s.add_argument("--artifacts", default="data/research/v2")
    s.add_argument("--allow-unregistered", action="store_true")
    s.set_defaults(fn=cmd_research)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        stream=sys.stdout)
    args = build_parser().parse_args(argv)
    return int(args.fn(args))
