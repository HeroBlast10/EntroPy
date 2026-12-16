"""Yearly expanding-window walk-forward (GKX scheme, no refit on validation).

For holding year Y, training targets are realized from 1972-02 to Dec Y-6, validation targets from
Jan Y-5 to Dec Y-1, and the chosen model scores the formation months Dec Y-1 .. Nov Y. Windows are
contiguous in target-realization months, so no one-month target crosses a boundary.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from alpha.models import FoldData, build_model, monthly_ic_matrix
from alpha.protocol import Gate, config_hash
from alpha.provenance import check_inputs, code_version, frame_digest
from alpha.settings import ModelCfg

log = logging.getLogger(__name__)

LEAK_IC = 0.9


def _eom(year: int, month: int) -> pd.Timestamp:
    return pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)


@dataclass(frozen=True)
class Fold:
    """Formation-month bounds (inclusive) of one walk-forward fold."""

    year: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_folds(years: Iterable[int], first_formation: str = "1972-01-31") -> list[Fold]:
    """One fold per out-of-sample holding year."""
    return [Fold(int(y), pd.Timestamp(first_formation), _eom(y - 6, 11), _eom(y - 6, 12), _eom(y - 1, 11),
                 _eom(y - 1, 12), _eom(y, 11)) for y in years]


def fold_data(panel: pd.DataFrame, fold: Fold, part: Literal["train", "valid", "test"],
              features: Sequence[str], target_col: str) -> FoldData:
    """Rows of one fold part; train/valid rows without a target are dropped."""
    lo, hi = {"train": (fold.train_start, fold.train_end), "valid": (fold.valid_start, fold.valid_end),
              "test": (fold.test_start, fold.test_end)}[part]
    rows = panel[(panel["eom"] >= lo) & (panel["eom"] <= hi)]
    if part != "test":
        rows = rows[rows[target_col].notna()]
    y = rows[target_col].to_numpy(dtype="float32") if target_col in rows else np.zeros(len(rows), "float32")
    return FoldData(X=rows[list(features)].to_numpy(dtype="float32"), y=np.nan_to_num(y),
                    eom=rows["eom"].to_numpy(), permno=rows["permno"].to_numpy(dtype="int64"),
                    features=tuple(features))


def rank_ic(score: np.ndarray, y: np.ndarray, eom: np.ndarray) -> pd.Series:
    """Monthly Spearman IC of ``score`` with ``y``."""
    df = pd.DataFrame({"s": score, "y": y, "eom": eom})
    ranked = df.groupby("eom")[["s", "y"]].rank()
    ranked["eom"] = df["eom"]
    return ranked.groupby("eom").apply(lambda g: g["s"].corr(g["y"]))


def zscore_by_month(score: np.ndarray, eom: np.ndarray, clip: float = 3.0) -> np.ndarray:
    """Cross-sectional z-score within month, clipped at +-clip."""
    s = pd.Series(score, dtype="float64")
    g = s.groupby(eom)
    z = (s - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)
    return z.fillna(0.0).clip(-clip, clip).to_numpy()


def _check_leak(train: FoldData) -> None:
    ic = monthly_ic_matrix(train.X, train.y, train.eom).mean(axis=0)
    worst = int(np.argmax(np.abs(ic)))
    if abs(ic[worst]) > LEAK_IC:
        raise ValueError(f"leak: feature {train.features[worst]!r} has mean train IC {ic[worst]:.3f}")


def pred_dir(out_root: Path, rung: str, model: ModelCfg, target_col: str, features: Sequence[str]) -> Path:
    """Cache directory keyed by the rung, model config, target and feature list."""
    key = config_hash({"rung": rung, "model": asdict(model), "target": target_col, "features": list(features)})
    return Path(out_root) / f"{rung}-{key}"


def fold_inputs(panel: pd.DataFrame, fold: Fold, target_col: str, features: Sequence[str]) -> dict[str, str]:
    """What a fold's predictions depend on: the panel rows up to its last formation month, and the code."""
    eom = panel["eom"]
    rows = panel.iloc[: int(np.searchsorted(eom.to_numpy(), np.datetime64(fold.test_end), side="right"))] \
        if eom.is_monotonic_increasing else panel[eom <= fold.test_end]
    return {"panel": frame_digest(rows, ["eom", "permno", target_col, *features]),
            "code": code_version("models", "train.py")}


def walk_forward(panel: pd.DataFrame, *, rung: str, model: ModelCfg, target_col: str, years: Iterable[int],
                 features: Sequence[str], out_root: Path, gate: Gate) -> Path:
    """Fit one model per holding year (selected on validation MSE) and cache its OOS scores.

    A cached year is reused only if it was built from the same panel rows and code
    (:func:`fold_inputs`); otherwise :class:`alpha.provenance.StaleCacheError` is raised.
    """
    out = pred_dir(out_root, rung, model, target_col, features)
    out.mkdir(parents=True, exist_ok=True)
    for fold in make_folds(years):
        gate.check_year(fold.year)
        inputs = fold_inputs(panel, fold, target_col, features)
        if (out / f"{fold.year}.parquet").exists():
            meta = json.loads((out / f"{fold.year}.json").read_text(encoding="utf-8"))
            check_inputs(f"{out.name}/{fold.year}", meta.get("inputs"), inputs)
            continue
        train = fold_data(panel, fold, "train", features, target_col)
        valid = fold_data(panel, fold, "valid", features, target_col)
        test = fold_data(panel, fold, "test", features, target_col)
        _check_leak(train)
        best = None
        for params in model.grid or ({},):
            m = build_model(model.name, {**dict(model.fixed), **dict(params)}).fit(train, valid)
            loss = float(np.mean((m.predict(valid.X) - valid.y) ** 2))
            if best is None or loss < best[0]:
                best = (loss, dict(params), m)
        assert best is not None
        loss, params, fitted = best
        valid_ic = float(rank_ic(fitted.predict(valid.X), valid.y, valid.eom).mean())
        raw = fitted.predict(test.X)
        score = zscore_by_month(raw, test.eom)
        pd.DataFrame({"eom": test.eom, "permno": test.permno, "score": score, "raw": raw}).to_parquet(
            out / f"{fold.year}.parquet", index=False)
        (out / f"{fold.year}.json").write_text(json.dumps(
            {"params": params, "valid_loss": loss, "valid_ic": valid_ic, "inputs": inputs}), encoding="utf-8")
        fitted.save(out / f"model_{fold.year}")
        log.info("%s %d: params %s valid IC %.4f", out.name, fold.year, params, valid_ic)
    return out


def load_predictions(pred_dir_: Path, years: Iterable[int], gate: Gate) -> pd.DataFrame:
    """Cached OOS scores (and raw predictions when cached) for ``years`` with each fold's validation IC."""
    frames = []
    for year in years:
        gate.check_year(year)
        frame = pd.read_parquet(Path(pred_dir_) / f"{year}.parquet")
        meta = json.loads((Path(pred_dir_) / f"{year}.json").read_text(encoding="utf-8"))
        frames.append(frame.assign(ic=float(meta["valid_ic"])))
    out = pd.concat(frames, ignore_index=True)
    cols = ["eom", "permno", "score", "ic"] + (["raw"] if "raw" in out else [])
    return gate.clip_monthly(out)[cols].reset_index(drop=True)
