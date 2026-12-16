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

def test_versions_do_not_change_trial_identity(tmp_path: Path) -> None:
    # Review I2: a rebuilt market or new code re-runs the same trial; N must not grow.
    import json

    p = tmp_path / "log.csv"
    a = log_run(p, kind="trial", rung="L1", config={"x": 1}, metrics={"net_sharpe": 1.0}, window="dev",
                versions={"market": "m1", "run": "L1-r1"})
    b = log_run(p, kind="trial", rung="L1", config={"x": 1}, metrics={"net_sharpe": 0.5}, window="dev",
                versions={"market": "m2", "run": "L1-r2"})
    assert a == b and distinct_trials(p) == 1
    assert [json.loads(v)["market"] for v in read_log(p)["versions"]] == ["m1", "m2"]


def test_latest_trials_keeps_the_newest_rerun(tmp_path: Path) -> None:
    from alpha.explog import latest_trials

    p = tmp_path / "log.csv"
    for cfg, sr in (({"x": 1}, 1.0), ({"x": 2}, 0.8), ({"x": 1}, 0.5)):
        log_run(p, kind="trial", rung="L1", config=cfg, metrics={"net_sharpe": sr}, window="dev")
    log_run(p, kind="diagnostic", rung="L1", config={"x": 3}, metrics={"net_sharpe": 9.0}, window="dev")
    latest = latest_trials(read_log(p))
    assert sorted(latest["net_sharpe"]) == [0.5, 0.8]


def _old_format_log(p: Path) -> tuple[dict, str]:
    import csv
    import json

    from alpha.protocol import config_hash

    old_cols = [c for c in LOG_COLUMNS if c != "versions"]
    cfg = {"rung": "L1", "nav": 1e8, "market": "abc123"}
    old_hash = config_hash(cfg)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=old_cols, lineterminator="\n")
        w.writeheader()
        w.writerow({"utc": "2026-12-16T00:00:00+00:00", "git_sha": "x" * 40, "dirty": True, "kind": "trial",
                    "rung": "L1", "config_hash": old_hash, "config_json": json.dumps(cfg, sort_keys=True),
                    "window": "dev", "net_sharpe": 1.25, "gross_sharpe": "", "ann_net_ret": "", "ann_vol": "",
                    "max_dd": "", "turnover": "", "cost_bps": "", "note": "trial grid"})
    return cfg, old_hash


def test_migrate_log_moves_market_into_versions(tmp_path: Path) -> None:
    import json

    from alpha.explog import migrate_log
    from alpha.protocol import config_hash

    p = tmp_path / "log.csv"
    cfg, old_hash = _old_format_log(p)
    assert migrate_log(p) == 1
    row = read_log(p).iloc[0]
    assert row["config_hash"] == config_hash({k: v for k, v in cfg.items() if k != "market"})
    assert json.loads(row["versions"]) == {"market": "abc123", "run": f"L1-{old_hash}"}
    assert row["net_sharpe"] == 1.25 and "market" not in json.loads(row["config_json"])
    assert migrate_log(p) == 0  # idempotent


def test_log_run_refuses_an_unmigrated_log(tmp_path: Path) -> None:
    p = tmp_path / "log.csv"
    _old_format_log(p)
    with pytest.raises(RuntimeError, match="migrate_log"):
        log_run(p, kind="trial", rung="L1", config={"x": 1}, metrics={}, window="dev")
