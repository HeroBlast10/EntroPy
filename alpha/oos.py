"""One-shot out-of-sample stages, run only after the freeze with ``ALPHA_UNLOCK`` set.

``stage=test`` extends every frozen rung's walk-forward through 2025, re-runs the frozen
configurations over their full windows, and reports metrics on 2016-2025 only. ``stage=holdout``
transfers the frozen US models to the preregistered markets outside the US. Outputs are staged and
published once; a re-run must reproduce them byte for byte, otherwise it is refused.
"""
from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from alpha.data.jkp import CHARS
from alpha.data.store import DATA_ROOT
from alpha.dev import DevPaths, evaluate_stage, trial_settings
from alpha.protocol import Gate, LockError
from alpha.settings import Settings

log = logging.getLogger(__name__)

FREEZE_PATH = Path("research/alpha/freeze.json")
PROTOCOL_PATH = Path("research/alpha/protocol.json")
RESULTS = Path("research/alpha/results")


def require_open(gate: Gate) -> None:
    if not gate.is_open:
        raise LockError("this stage needs the unlocked gate: set ALPHA_UNLOCK to the freeze file's sha256")


def load_freeze(path: Path = FREEZE_PATH) -> dict[str, Any]:
    return dict(json.loads(Path(path).read_text(encoding="utf-8")))


def publish(staging: Path, final: Path) -> None:
    """Move staged outputs into place; if outputs already exist they must be byte-identical."""
    staging, final = Path(staging), Path(final)
    if not final.exists():
        final.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging), str(final))
        return
    new = sorted(p.relative_to(staging) for p in staging.rglob("*") if p.is_file())
    old = sorted(p.relative_to(final) for p in final.rglob("*") if p.is_file())
    # Compare bytes directly: filecmp caches by (path, size, mtime) and can miss same-size rewrites.
    changed = [str(p) for p in new if p not in old or (staging / p).read_bytes() != (final / p).read_bytes()]
    if changed or new != old:
        raise RuntimeError(f"published outputs in {final} differ from this re-run: {changed or 'file set'}")
    shutil.rmtree(staging)


def extend_predictions(settings: Settings, gate: Gate, frozen: dict[str, Any]) -> None:
    """Walk-forward (and ensemble) for the TEST years of every frozen rung."""
    from alpha.models.ensemble import combine
    from alpha.panel import load_monthly
    from alpha.runs import PRED_ROOT, component_dirs, model_for, target_col
    from alpha.train import walk_forward

    lo, hi = settings.splits.test_years
    panel = load_monthly(gate)
    for rung, sel in frozen["selected"].items():
        s = trial_settings(settings, {**sel, "rung": rung})
        if rung in ("L0", "L1", "L2", "L3"):
            walk_forward(panel, rung=rung, model=model_for(s), target_col=target_col(s), years=range(lo, hi + 1),
                         features=CHARS, out_root=PRED_ROOT, gate=gate)
        elif rung == "L4":
            for comp in ("L1", "L2", "L3"):
                cs = trial_settings(settings, {**sel, "rung": comp})
                walk_forward(panel, rung=comp, model=model_for(cs), target_col=target_col(cs),
                             years=range(lo, hi + 1), features=CHARS, out_root=PRED_ROOT, gate=gate)
            combine(component_dirs(s), range(lo, hi + 1), gate, PRED_ROOT)
        elif rung == "L5":
            from alpha.features_alt import overlay
            from alpha.runs import alt_monthly, l4_dir

            for comp in ("L1", "L2", "L3"):
                cs = trial_settings(settings, {**sel, "rung": comp})
                walk_forward(panel, rung=comp, model=model_for(cs), target_col=target_col(cs),
                             years=range(lo, hi + 1), features=CHARS, out_root=PRED_ROOT, gate=gate)
            combine(component_dirs(s), range(lo, hi + 1), gate, PRED_ROOT)
            overlay(l4_dir(s), alt_monthly(gate), s.portfolio.w_alt, range(lo, hi + 1), gate, PRED_ROOT)


def run_test(settings: Settings, gate: Gate, market_file: str) -> dict[str, Any]:
    """The one-shot TEST run of every frozen rung; metrics on the TEST years only."""
    require_open(gate)
    from alpha.runs import load_context
    from alpha.themes import THEMES_PATH, load_themes

    frozen = load_freeze()
    extend_predictions(settings, gate, frozen)
    ctx = load_context(gate, market_file)
    staging = RESULTS / "test.staging"
    themes = load_themes() if THEMES_PATH.exists() else None
    summary = evaluate_stage(settings, gate, ctx, DevPaths(results=staging), themes=themes,
                             selected=frozen["selected"], extend_to=settings.splits.test_years[1],
                             report_window=settings.splits.test_years, selected_kind="diagnostic")
    publish(staging, RESULTS / "test")
    return summary


def holdout_stage(settings: Settings, gate: Gate) -> dict[str, Any]:
    """Transfer the frozen US models to the holdout markets; per-country and pooled results."""
    require_open(gate)
    from alpha.holdout import (
        FLAT_COSTS,
        holdout_portfolio,
        intl_panel,
        pooled,
        transfer_ensemble,
        transfer_scores,
    )
    from alpha.runs import component_dirs, rung_pred_dir

    frozen = load_freeze()
    panel = intl_panel(pd.read_parquet(DATA_ROOT / "raw" / "jkp_intl.parquet"), settings.universe.size_groups)
    lo, hi = settings.splits.dev_years[0], settings.splits.test_years[1]
    staging = RESULTS / "holdout.staging"
    staging.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    for rung, sel in frozen["selected"].items():
        if rung == "L5":
            continue  # the alternative-data overlay has no data outside the US
        s = trial_settings(settings, {**sel, "rung": rung})
        years = range(lo, hi + 1)
        scores = (transfer_ensemble(panel, component_dirs(s), years, gate) if rung == "L4"
                  else transfer_scores(panel, rung_pred_dir(s), years, gate))
        port = holdout_portfolio(scores, panel, FLAT_COSTS)
        port.to_csv(staging / f"portfolio_{rung}.csv", index=False, lineterminator="\n")
        pool = pooled(port)
        ic = scores.merge(panel[["eom", "excntry", "id", "ret_exc_lead1m"]], on=["eom", "excntry", "id"]).dropna()
        ic_by = ic.groupby(["excntry", "eom"]).apply(lambda g: g["score"].rank().corr(g["ret_exc_lead1m"].rank()))
        out[rung] = {
            "pooled_net_sharpe": float(pool["net"].mean() / pool["net"].std() * 12 ** 0.5),
            "pooled_gross_sharpe": float(pool["gross"].mean() / pool["gross"].std() * 12 ** 0.5),
            "pooled_net_ann": float(pool["net"].mean() * 12),
            "ic_mean_by_country": ic_by.groupby(level=0).mean().to_dict(),
            "net_sharpe_by_country": port.groupby("excntry")["net"].apply(
                lambda x: float(x.mean() / x.std() * 12 ** 0.5)).to_dict(),
        }
    (staging / "summary.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    publish(staging, RESULTS / "holdout")
    log.info("holdout: %s", {r: round(v["pooled_net_sharpe"], 2) for r, v in out.items()})
    return out
