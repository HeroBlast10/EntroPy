"""Local parquet store for licensed WRDS data (``data/alpha``, git-ignored) with a sha256 manifest."""
from __future__ import annotations

import datetime as dt
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from alpha.protocol import file_sha256

DATA_ROOT = Path("data/alpha")


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> dict[str, Any]:
    """Write ``df`` to ``path`` via a temp file and an atomic rename; return rows, sha256, file name."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return {"rows": int(len(df)), "sha256": file_sha256(path), "file": path.name}


def update_manifest(root: Path, name: str, info: Mapping[str, Any]) -> None:
    """Record ``info`` (plus a UTC timestamp) under ``name`` in ``root/manifest.json``."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    manifest[name] = {**dict(info), "updated_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str), encoding="utf-8")
