"""Step-0 protocol: the preregistered rules are written down before any model result exists."""
from __future__ import annotations

import json
from pathlib import Path

from alpha.protocol import file_sha256
from alpha.protocol_doc import build_protocol, write_protocol
from alpha.settings import Settings

KEYS = {"version", "universe", "splits", "target", "ladder", "grids", "portfolio", "costs", "evaluation",
        "trial_budget", "headline_rule", "dev_floor", "holdout_rule", "holdout_countries", "reporting_rule",
        "borrowed_signals"}


def test_protocol_contains_preregistered_rules() -> None:
    proto = build_protocol(Settings(stage="protocol"), ["JPN", "GBR"])
    assert KEYS <= set(proto)
    assert proto["headline_rule"]["rung"] == "L4"
    assert proto["trial_budget"] == 60 and proto["dev_floor"] == 0.5
    assert [r["rung"] for r in proto["ladder"]] == ["L0", "L1", "L2", "L3", "L4", "L5"]
    assert proto["holdout_countries"] == ["GBR", "JPN"]
    assert len(proto["borrowed_signals"]) == 14
    assert set(proto["grids"]) == {"ew", "ridge", "lgbm", "mlp"} and len(proto["grids"]["lgbm"]["grid"]) == 4
    assert proto["portfolio"]["free_knobs"]["lambda_tc"] == [0.5, 1.0, 2.0]


def test_write_protocol_returns_file_sha(tmp_path: Path) -> None:
    proto = build_protocol(Settings(stage="protocol"), ["GBR"])
    path = tmp_path / "protocol.json"
    sha = write_protocol(path, proto)
    assert sha == file_sha256(path) and json.loads(path.read_text(encoding="utf-8")) == proto
