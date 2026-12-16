"""Stage dispatch for ``python -m alpha stage=<name>``.

Every stage builds its :class:`~alpha.protocol.Gate` here: locked (DEV, US only) unless the env var
``ALPHA_UNLOCK`` carries the sha256 of ``research/alpha/freeze.json`` and the code is unchanged.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from alpha.data.store import DATA_ROOT
from alpha.protocol import Gate
from alpha.settings import Settings

log = logging.getLogger(__name__)

FREEZE_PATH = Path("research/alpha/freeze.json")
CODE_ROOTS = (Path("alpha"), Path("conf/alpha"))


def make_gate(settings: Settings) -> Gate:
    """Locked DEV gate, or the unlocked gate when ``ALPHA_UNLOCK`` is set."""
    token = os.environ.get("ALPHA_UNLOCK")
    if not token:
        return Gate.dev(settings.splits)
    return Gate.unlocked(settings.splits, token, FREEZE_PATH, CODE_ROOTS)


def _pull(settings: Settings) -> None:
    from alpha.data import crsp, jkp

    sources: dict[str, Callable[..., object]] = {
        "jkp_us": lambda s: jkp.pull_jkp(s, DATA_ROOT),
        "crsp": lambda s: crsp.pull_crsp_daily(s, DATA_ROOT, crsp.permnos_by_year(
            pd.read_parquet(DATA_ROOT / "raw" / "jkp_us.parquet", columns=["permno", "eom"]))),
        "ff": lambda s: crsp.pull_ff(s, DATA_ROOT),
        "gics": lambda s: crsp.pull_gics_hist(s, DATA_ROOT),
    }
    if settings.source not in sources:
        raise ValueError(f"unknown pull source {settings.source!r}; choose from {sorted(sources)}")
    from alpha.data.wrds import connect

    session = connect()
    try:
        result = sources[settings.source](session)
    finally:
        session.close()
    log.info("pull %s done: %s", settings.source, result)


STAGES: dict[str, Callable[[Settings], None]] = {"pull": _pull}


def run_stage(settings: Settings) -> None:
    """Run ``settings.stage``."""
    if settings.stage not in STAGES:
        raise ValueError(f"unknown stage {settings.stage!r}; choose from {sorted(STAGES)}")
    STAGES[settings.stage](settings)
