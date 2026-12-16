"""Automatic experiment log (``research/alpha/experiment_log.csv``).

Every portfolio-level DEV run appends one row. ``kind="trial"`` rows are candidate configurations
that could be frozen: only distinct trial config hashes count toward the budget, toward N in the
deflated Sharpe ratio, and as columns of the PBO matrix. ``kind="diagnostic"`` rows evaluate an
existing trial (stresses, capacity, sub-periods) and never count.
"""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import json
import logging
import os
import subprocess
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from alpha.protocol import config_hash

log = logging.getLogger(__name__)

TRIAL_BUDGET = 60
LOG_PATH = Path("research/alpha/experiment_log.csv")
LOG_COLUMNS = ("utc", "git_sha", "dirty", "kind", "rung", "config_hash", "config_json", "window",
               "net_sharpe", "gross_sharpe", "ann_net_ret", "ann_vol", "max_dd", "turnover", "cost_bps",
               "note")
METRIC_KEYS = ("net_sharpe", "gross_sharpe", "ann_net_ret", "ann_vol", "max_dd", "turnover", "cost_bps")


class BudgetExceeded(RuntimeError):
    """Raised when a new distinct trial would exceed :data:`TRIAL_BUDGET`."""


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    except OSError:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


@contextlib.contextmanager
def _locked(path: Path, timeout: float = 120.0) -> Iterator[None]:
    """Exclusive lock beside ``path`` (a create-exclusive lock file), so parallel runs append safely."""
    lock = Path(str(path) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() > deadline:
                raise TimeoutError(f"could not lock {lock} within {timeout:.0f}s") from None
            time.sleep(0.02)
    try:
        yield
    finally:
        os.close(fd)
        os.remove(lock)


def read_log(path: Path) -> pd.DataFrame:
    """The log as a DataFrame (empty with :data:`LOG_COLUMNS` if the file does not exist)."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=list(LOG_COLUMNS))
    df = pd.read_csv(path, dtype={"git_sha": str, "config_hash": str, "note": str},
                     keep_default_na=False, na_values={c: [""] for c in METRIC_KEYS})
    df["dirty"] = df["dirty"].astype(str).eq("True")
    return df


def distinct_trials(path: Path) -> int:
    """Number of distinct ``kind="trial"`` config hashes in the log."""
    df = read_log(path)
    return int(df.loc[df["kind"] == "trial", "config_hash"].nunique())


def log_run(path: Path, *, kind: Literal["trial", "diagnostic"], rung: str, config: Mapping[str, Any],
            metrics: Mapping[str, float], window: str, note: str = "") -> str:
    """Append one run to the log and return its config hash.

    Raises:
        BudgetExceeded: a new distinct trial would exceed the budget (re-runs are always allowed).
    """
    if kind not in ("trial", "diagnostic"):
        raise ValueError(f"kind must be 'trial' or 'diagnostic', got {kind!r}")
    path = Path(path)
    chash = config_hash(dict(config))
    sha = _git("rev-parse", "HEAD") or "unknown"
    status = _git("status", "--porcelain")
    row: dict[str, Any] = {
        "utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "git_sha": sha, "dirty": bool(status), "kind": kind, "rung": rung, "config_hash": chash,
        "config_json": json.dumps(dict(config), sort_keys=True, default=str), "window": window,
        "note": note,
    }
    row.update({k: metrics.get(k, "") for k in METRIC_KEYS})
    path.parent.mkdir(parents=True, exist_ok=True)
    with _locked(path):
        if kind == "trial":
            seen = read_log(path)
            known = set(seen.loc[seen["kind"] == "trial", "config_hash"])
            if chash not in known and len(known) >= TRIAL_BUDGET:
                raise BudgetExceeded(f"trial budget of {TRIAL_BUDGET} distinct configs is used up")
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(LOG_COLUMNS), lineterminator="\n")
            if new:
                writer.writeheader()
            writer.writerow(row)
    log.info("logged %s %s %s (%s)", kind, rung, chash, window)
    return chash
