"""WRDS access layer and JKP pull, tested against a fake session (no network)."""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from alpha.data.jkp import CHARS, MSCI_DEVELOPED_EX_US, holdout_countries, jkp_query, pull_jkp
from alpha.data.store import update_manifest, write_parquet_atomic
from alpha.data.wrds import connect, pull_by_year


class FakeSession:
    """Records every query; answers with a canned frame."""

    def __init__(self, answer: pd.DataFrame) -> None:
        self.answer = answer
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def query(self, sql: str, params: Sequence[Any] = (), date_cols: Sequence[str] = ()) -> pd.DataFrame:
        self.calls.append((sql, tuple(params)))
        return self.answer.copy()


def test_jkp_query_filters_and_columns() -> None:
    sql, params = jkp_query(2000, ["USA"], ["small", "large", "mega"])
    for frag in ("common=1", "primary_sec=1", "obs_main=1", "exch_main=1",
                 "size_grp = ANY(%s)", "excntry = ANY(%s)"):
        assert frag in sql
    assert all(c in sql for c in CHARS) and "ret_exc_lead1m" in sql and len(CHARS) == 153
    assert len(set(CHARS)) == 153
    assert params == (["USA"], ["small", "large", "mega"], "2000-01-01", "2000-12-31")
    assert "USA" not in sql  # values travel as parameters, never interpolated


def test_pull_by_year_resumes(tmp_path: Path) -> None:
    calls: list[int] = []

    def fetch(year: int) -> pd.DataFrame:
        calls.append(year)
        return pd.DataFrame({"year": [year]})

    first = pull_by_year("x", [2000, 2001], fetch, tmp_path)
    second = pull_by_year("x", [2000, 2001, 2002], fetch, tmp_path)
    assert calls == [2000, 2001, 2002]
    assert first["year"].tolist() == [2000, 2001] and second["year"].tolist() == [2000, 2001, 2002]


def test_holdout_countries_rule() -> None:
    counts = pd.DataFrame({"excntry": ["JPN", "GBR", "KOR", "NZL"], "n": [900, 300, 400, 40]})
    session = FakeSession(counts)
    assert holdout_countries(session) == ["GBR", "JPN"]
    sql, params = session.calls[0]
    assert "count(*)" in sql and "ret" not in sql.split("FROM")[0].replace("count", "")
    assert params[0] == "2010-12-31" and list(params[2]) == list(MSCI_DEVELOPED_EX_US)


def test_connect_requires_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WRDS_USERNAME", raising=False)
    with pytest.raises(RuntimeError, match="WRDS_USERNAME"):
        connect()


def test_manifest_records_sha(tmp_path: Path) -> None:
    info = write_parquet_atomic(pd.DataFrame({"a": [1, 2]}), tmp_path / "raw" / "a.parquet")
    assert info["rows"] == 2 and len(info["sha256"]) == 64 and info["file"] == "a.parquet"
    update_manifest(tmp_path, "a", info)
    update_manifest(tmp_path, "b", {"rows": 0})
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["a"]["sha256"] == info["sha256"] and "updated_utc" in manifest["b"]


def test_pull_jkp_writes_raw_and_manifest(tmp_path: Path) -> None:
    frame = pd.DataFrame({"id": ["1"], "permno": [1], "eom": pd.to_datetime(["2000-01-31"])})
    session = FakeSession(frame)
    path = pull_jkp(session, tmp_path, years=range(2000, 2002))
    assert path == tmp_path / "raw" / "jkp_us.parquet" and len(pd.read_parquet(path)) == 2
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["jkp_us"]["rows"] == 2
