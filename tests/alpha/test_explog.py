"""Experiment log: every DEV run is recorded; only distinct trial configs count toward the budget."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from alpha.explog import LOG_COLUMNS, TRIAL_BUDGET, BudgetExceeded, distinct_trials, log_run, read_log


def test_log_appends_row_with_git_sha(tmp_path: Path) -> None:
    p = tmp_path / "log.csv"
    h = log_run(p, kind="trial", rung="L1", config={"lambda_tc": 1.0}, metrics={"net_sharpe": 1.2},
                window="dev", note="first")
    log = read_log(p)
    assert list(log.columns) == list(LOG_COLUMNS) and len(log) == 1
    row = log.iloc[0]
    assert row["git_sha"] == "unknown" or re.fullmatch(r"[0-9a-f]{40}", row["git_sha"])
    assert row["dirty"] in (True, False)
    assert row["config_hash"] == h and row["net_sharpe"] == 1.2 and row["note"] == "first"


def test_rerun_same_config_counts_once(tmp_path: Path) -> None:
    p = tmp_path / "log.csv"
    for _ in range(2):
        log_run(p, kind="trial", rung="L4", config={"a": 1}, metrics={}, window="dev")
    assert len(read_log(p)) == 2 and distinct_trials(p) == 1


def test_diagnostics_do_not_count(tmp_path: Path) -> None:
    p = tmp_path / "log.csv"
    for i in range(3):
        log_run(p, kind="diagnostic", rung="L4", config={"i": i}, metrics={}, window="dev")
    assert distinct_trials(p) == 0
    assert distinct_trials(tmp_path / "missing.csv") == 0


def test_budget_exceeded_on_61st_distinct_trial(tmp_path: Path) -> None:
    p = tmp_path / "log.csv"
    assert TRIAL_BUDGET == 60
    for i in range(60):
        log_run(p, kind="trial", rung="L4", config={"i": i}, metrics={}, window="dev")
    with pytest.raises(BudgetExceeded):
        log_run(p, kind="trial", rung="L4", config={"i": 60}, metrics={}, window="dev")
    log_run(p, kind="trial", rung="L4", config={"i": 3}, metrics={}, window="dev")  # re-run allowed
    log_run(p, kind="diagnostic", rung="L4", config={"i": 61}, metrics={}, window="dev")
    assert distinct_trials(p) == 60


def _append_many(args: tuple[str, int]) -> None:
    path, worker = args
    for i in range(40):
        log_run(Path(path), kind="diagnostic", rung="L1", config={"w": worker, "i": i}, metrics={"net_sharpe": 1.0},
                window="dev", note="x" * 200)


def test_concurrent_appends_stay_well_formed(tmp_path: Path) -> None:
    from concurrent.futures import ProcessPoolExecutor

    p = tmp_path / "log.csv"
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(_append_many, [(str(p), w) for w in range(4)]))
    log = read_log(p)
    assert len(log) == 160 and log["config_hash"].nunique() == 160 and (log["note"] == "x" * 200).all()
