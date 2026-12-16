"""Automatic experiment log (``research/alpha/experiment_log.csv``).

Every portfolio-level DEV run appends one row. ``kind="trial"`` rows are candidate configurations
that could be frozen: only distinct trial config hashes count toward the budget, toward N in the
deflated Sharpe ratio, and as columns of the PBO matrix. ``kind="diagnostic"`` rows evaluate an
existing trial (stresses, capacity, sub-periods) and never count.

A trial's identity (``config_hash``) covers only its freezable knobs. The data and code it ran on
go to the ``versions`` column, so a re-run after a data or code fix is the same trial (N does not
grow) and every reader uses that trial's newest row (:func:`latest_trials`).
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
               "note", "versions")
VERSION_KEYS = ("market",)  # legacy config keys that are versions, not knobs (moved by migrate_log)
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
    if "versions" not in df:
        df["versions"] = ""
    return df


def latest_trials(log: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct trial: its most recent run (by ``utc``, then file order)."""
    trials = log[log["kind"] == "trial"].reset_index(drop=True)
    order = trials.assign(_pos=range(len(trials))).sort_values(["utc", "_pos"], kind="stable")
    return order.drop_duplicates("config_hash", keep="last").drop(columns="_pos").sort_index()


def _header(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as fh:
        return next(csv.reader(fh), [])


def migrate_log(path: Path) -> int:
    """Rewrite a pre-``versions`` log: move :data:`VERSION_KEYS` out of each config into ``versions``.

    Trial identities are recomputed from the remaining knobs; ``versions["run"]`` keeps the run
    directory the row was written to. Metrics are untouched. Returns the number of rows migrated
    (0 when the log is already current).
    """
    path = Path(path)
    if not path.exists() or "versions" in _header(path):
        return 0
    with _locked(path):
        with path.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        for row in rows:
            cfg = json.loads(row["config_json"])
            versions = {k: cfg.pop(k) for k in VERSION_KEYS if k in cfg}
            if versions:
                versions["run"] = f"{row['rung']}-{row['config_hash']}"
                row["config_hash"] = config_hash(cfg)
                row["config_json"] = json.dumps(cfg, sort_keys=True, default=str)
            row["versions"] = json.dumps(versions, sort_keys=True) if versions else ""
        tmp = path.with_suffix(".migrating")
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(LOG_COLUMNS), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)
    log.info("migrated %d log rows in %s", len(rows), path)
    return len(rows)


def distinct_trials(path: Path) -> int:
    """Number of distinct ``kind="trial"`` config hashes in the log."""
    df = read_log(path)
    return int(df.loc[df["kind"] == "trial", "config_hash"].nunique())


def log_run(path: Path, *, kind: Literal["trial", "diagnostic"], rung: str, config: Mapping[str, Any],
            metrics: Mapping[str, float], window: str, note: str = "",
            versions: Mapping[str, str] | None = None) -> str:
    """Append one run to the log and return its config hash (the trial identity).

    ``versions`` (data and code versions, the run directory) is recorded but never hashed.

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
        "note": note, "versions": json.dumps(dict(versions), sort_keys=True) if versions else "",
    }
    row.update({k: metrics.get(k, "") for k in METRIC_KEYS})
    path.parent.mkdir(parents=True, exist_ok=True)
    with _locked(path):
        if path.exists() and _header(path) != list(LOG_COLUMNS):
            raise RuntimeError(f"{path} has an outdated header; run alpha.explog.migrate_log first")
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
