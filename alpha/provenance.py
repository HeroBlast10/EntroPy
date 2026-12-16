"""Cache provenance: content digests of inputs, code versions, and caches that refuse stale inputs.

Every cache records the inputs it was built from. A prediction year whose recorded inputs differ
from the current ones raises :class:`StaleCacheError` (retraining can cost hours, so the owner
decides); cheap derived caches (:func:`cached_frame`) simply rebuild.
"""
from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alpha.data.store import write_parquet_atomic

ALPHA_DIR = Path(__file__).resolve().parent


class StaleCacheError(RuntimeError):
    """A cache was built from inputs (data or code) that differ from the current ones."""


def frame_digest(df: pd.DataFrame, cols: Sequence[str]) -> str:
    """sha256 (16 hex) of the listed columns' values, in row order."""
    digest = hashlib.sha256(str(len(df)).encode())
    for col in cols:
        values = df[col].to_numpy()
        if values.dtype == object or isinstance(df[col].dtype, pd.CategoricalDtype):
            values = pd.util.hash_array(df[col].astype(str).to_numpy())
        elif np.issubdtype(values.dtype, np.datetime64):
            values = values.astype("datetime64[ns]").view("int64")
        digest.update(col.encode() + b"\0" + np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()[:16]


@functools.cache
def code_version(*paths: str) -> str:
    """sha256 (12 hex) of the bytes of the ``*.py``/``*.yaml`` files at ``paths`` (relative to ``alpha/``)."""
    digest = hashlib.sha256()
    for rel in paths:
        root = ALPHA_DIR / rel
        files = [root] if root.is_file() else sorted(
            p for p in root.rglob("*") if p.suffix in (".py", ".yaml") and "__pycache__" not in p.parts)
        for path in files:
            digest.update(path.relative_to(ALPHA_DIR).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:12]


def check_inputs(what: str, recorded: Mapping[str, Any] | None, current: Mapping[str, Any]) -> None:
    """Raise :class:`StaleCacheError` unless ``recorded`` equals ``current``."""
    if recorded is None:
        raise StaleCacheError(f"{what}: cached without recorded inputs; verify it or delete it")
    diff = sorted(k for k in set(recorded) | set(current) if recorded.get(k) != current.get(k))
    if diff:
        raise StaleCacheError(f"{what}: built from different inputs ({', '.join(diff)}); delete it to rebuild")


def cached_frame(path: Path, key: Mapping[str, Any], build: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """Read ``path`` if its sidecar key equals ``key``; otherwise build, write and record the key."""
    path = Path(path)
    sidecar = path.with_suffix(".key.json")
    want = json.loads(json.dumps(dict(key), sort_keys=True, default=str))
    if path.exists() and sidecar.exists() and json.loads(sidecar.read_text(encoding="utf-8")) == want:
        return pd.read_parquet(path)
    frame = build()
    write_parquet_atomic(frame, path)
    sidecar.write_text(json.dumps(want, sort_keys=True), encoding="utf-8")
    return frame


def file_digest(path: Path) -> str:
    """sha256 (16 hex) of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
