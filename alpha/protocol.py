"""DEV/TEST lock: every loader reads data through a :class:`Gate`.

Under ``Gate.dev`` nothing dated after the DEV window and nothing outside the US can be read.
``Gate.unlocked`` opens everything, but only with the sha256 of ``research/alpha/freeze.json`` as
the token and only while the code still hashes to the value recorded in that freeze file.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from alpha.settings import SplitCfg

HASHED_SUFFIXES = (".py", ".yaml")


class LockError(RuntimeError):
    """Raised when locked data (TEST years, non-US markets) is requested before the unlock."""


def file_sha256(path: Path) -> str:
    """Hex sha256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_hash(roots: Sequence[Path]) -> str:
    """sha256 over the sorted relative paths and bytes of every ``*.py``/``*.yaml`` under ``roots``."""
    digest = hashlib.sha256()
    for root in roots:
        root = Path(root)
        files = sorted(p for p in root.rglob("*")
                       if p.is_file() and p.suffix in HASHED_SUFFIXES and "__pycache__" not in p.parts)
        for path in files:
            rel = f"{root.name}/{path.relative_to(root).as_posix()}"
            digest.update(rel.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def config_hash(obj: Mapping[str, Any]) -> str:
    """First 12 hex chars of the sha256 of canonical JSON (sorted keys, no whitespace)."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class Gate:
    """Data access policy shared by every loader."""

    is_open: bool
    last_day: pd.Timestamp
    last_formation: pd.Timestamp
    last_year: int

    @classmethod
    def dev(cls, splits: SplitCfg) -> Gate:
        """The default, locked gate: DEV window, US only.

        The split boundaries are protocol constants (``SplitCfg()``): an override may tighten them
        (shorter synthetic windows in tests) but never widen the gate.
        """
        base = SplitCfg()
        if (pd.Timestamp(splits.dev_last_day) > pd.Timestamp(base.dev_last_day)
                or pd.Timestamp(splits.dev_last_formation) > pd.Timestamp(base.dev_last_formation)
                or int(splits.dev_years[1]) > int(base.dev_years[1])):
            raise LockError("the DEV split boundaries are protocol constants; overrides may not widen them")
        return cls(False, pd.Timestamp(splits.dev_last_day), pd.Timestamp(splits.dev_last_formation),
                   int(splits.dev_years[1]))

    @classmethod
    def unlocked(cls, splits: SplitCfg, token: str, freeze_path: Path, code_roots: Sequence[Path]) -> Gate:
        """Open gate; requires the freeze file's sha256 and unchanged code."""
        freeze_path = Path(freeze_path)
        if not freeze_path.exists():
            raise LockError(f"no freeze file at {freeze_path}; freeze before unlocking")
        if token != file_sha256(freeze_path):
            raise LockError("unlock token does not match the sha256 of the freeze file")
        frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
        if frozen.get("code_hash") != tree_hash(code_roots):
            raise LockError("code changed since the freeze (tree hash differs); re-freeze with a logged deviation")
        base = cls.dev(splits)
        return cls(True, base.last_day, base.last_formation, base.last_year)

    def clip_daily(self, df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
        """Drop daily rows after the DEV window unless open."""
        return df if self.is_open else df.loc[pd.to_datetime(df[col]) <= self.last_day]

    def clip_monthly(self, df: pd.DataFrame, col: str = "eom") -> pd.DataFrame:
        """Drop formation months after the last DEV formation unless open."""
        return df if self.is_open else df.loc[pd.to_datetime(df[col]) <= self.last_formation]

    def check_year(self, year: int) -> None:
        """Refuse an out-of-sample holding year after the DEV window unless open."""
        if not self.is_open and int(year) > self.last_year:
            raise LockError(f"year {year} is in the locked TEST window")

    def check_countries(self, countries: Iterable[str]) -> None:
        """Refuse any market other than the US unless open."""
        foreign = sorted({c for c in countries if c != "USA"})
        if foreign and not self.is_open:
            raise LockError(f"markets outside the US are locked until the freeze: {foreign}")
