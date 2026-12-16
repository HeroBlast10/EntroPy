"""L4 ensemble: the monthly z-score mean of component predictions (L1, L2, L3)."""
from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from alpha.protocol import Gate, config_hash
from alpha.provenance import file_digest


def _z(s: pd.Series, eom: pd.Series) -> pd.Series:
    g = s.groupby(eom)
    return ((s - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)).fillna(0.0)


def combine(pred_dirs: Sequence[Path], years: Iterable[int], gate: Gate, out_root: Path,
            rung: str = "L4") -> Path:
    """Average the components' monthly z-scores (re-z-scored, clipped at 3); IC = mean component IC.

    A cached year is recomputed whenever a component's file for that year has changed.
    """
    names = [Path(d).name for d in pred_dirs]
    out = Path(out_root) / f"{rung}-{config_hash({'rung': rung, 'components': names})}"
    out.mkdir(parents=True, exist_ok=True)
    for year in years:
        gate.check_year(year)
        inputs = {Path(d).name: file_digest(Path(d) / f"{year}.parquet") for d in pred_dirs}
        meta_path = out / f"{year}.json"
        if (out / f"{year}.parquet").exists() and meta_path.exists() and \
                json.loads(meta_path.read_text(encoding="utf-8")).get("inputs") == inputs:
            continue
        frames, ics = [], []
        for d in pred_dirs:
            part = pd.read_parquet(Path(d) / f"{year}.parquet")
            part["z"] = _z(part["score"], part["eom"])
            frames.append(part.set_index(["eom", "permno"]))
            ics.append(json.loads((Path(d) / f"{year}.json").read_text(encoding="utf-8"))["valid_ic"])
        z = pd.concat([f["z"] for f in frames], axis=1).mean(axis=1)
        idx = z.index.to_frame(index=False)
        score = _z(z.reset_index(drop=True), idx["eom"]).clip(-3, 3)
        result = idx.assign(score=score.to_numpy())
        if all("raw" in f for f in frames):
            result["raw"] = pd.concat([f["raw"] for f in frames], axis=1).mean(axis=1).to_numpy()
        result.to_parquet(out / f"{year}.parquet", index=False)
        meta_path.write_text(json.dumps({"params": {"components": names}, "valid_loss": float("nan"),
                                         "valid_ic": float(np.mean(ics)), "inputs": inputs}), encoding="utf-8")
    return out
