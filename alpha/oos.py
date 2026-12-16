"""One-shot out-of-sample stages, run only after the freeze with ``ALPHA_UNLOCK`` set.

``stage=test`` extends every frozen rung's walk-forward through 2025, re-runs the frozen
configurations over their full windows, and reports metrics on 2016-2025 only. ``stage=holdout``
transfers the frozen US models to the preregistered markets outside the US. Outputs are staged and
published once; a re-run must reproduce them byte for byte, otherwise it is refused.

Both stages refuse settings that differ from the freeze and DEV prediction files whose bytes changed
since the freeze. ``rehearsal=True`` runs the same code on the locked gate (a DEV-only dry run with
its own freeze file, results and log), so the one-shot path is exercised before anything unlocks.
"""
from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from alpha.data.jkp import CHARS
from alpha.data.store import DATA_ROOT
from alpha.dev import DevPaths, evaluate_stage, trial_settings
from alpha.explog import LOG_PATH
from alpha.freeze import FROZEN_GROUPS, frozen_settings
from alpha.protocol import Gate, LockError, file_sha256
from alpha.settings import Settings

log = logging.getLogger(__name__)

FREEZE_PATH = Path("research/alpha/freeze.json")
PROTOCOL_PATH = Path("research/alpha/protocol.json")
RESULTS = Path("research/alpha/results")


@dataclass(frozen=True)
class OosPaths:
    """Where the one-shot stages read the freeze and write results (a rehearsal uses its own)."""

    freeze: Path = FREEZE_PATH
    results: Path = RESULTS
    log_path: Path = LOG_PATH
    runs_root: Path = DATA_ROOT / "runs"
    intl_source: Path = DATA_ROOT / "raw" / "jkp_intl.parquet"


def require_open(gate: Gate) -> None:
    if not gate.is_open:
        raise LockError("this stage needs the unlocked gate: set ALPHA_UNLOCK to the freeze file's sha256")


def require_mode(gate: Gate, rehearsal: bool) -> None:
    """A real run needs the unlocked gate; a rehearsal runs only on the locked one."""
    if rehearsal and gate.is_open:
        raise LockError("a rehearsal runs only on the locked DEV gate")
    if not rehearsal:
        require_open(gate)


def load_freeze(path: Path = FREEZE_PATH) -> dict[str, Any]:
    return dict(json.loads(Path(path).read_text(encoding="utf-8")))


def check_frozen_settings(settings: Settings, frozen: dict[str, Any]) -> None:
    """Refuse a run whose settings groups differ from those recorded in the freeze."""
    if not frozen.get("settings"):
        raise LockError("the freeze has no settings record; it cannot pin the TEST configuration")
    now = frozen_settings(settings)
    diff = [g for g in FROZEN_GROUPS if now[g] != frozen["settings"].get(g)]
    if diff:
        raise LockError(f"settings {diff} differ from the freeze; TEST runs the frozen configuration only")


def verify_pins(pins: dict[str, str]) -> None:
    """Refuse a run if any DEV prediction file pinned at the freeze has changed."""
    changed = [p for p, sha in pins.items() if not Path(p).exists() or file_sha256(Path(p)) != sha]
    if changed:
        raise LockError(f"prediction files changed since the freeze: {changed[:5]}")


def publish(staging: Path, final: Path) -> None:
    """Move staged outputs into place; if outputs already exist they must be byte-identical.

    A refused re-run removes its staging directory, so its outputs cannot be read instead.
    """
    staging, final = Path(staging), Path(final)
    if not final.exists():
        final.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging), str(final))
        return
    new = sorted(p.relative_to(staging) for p in staging.rglob("*") if p.is_file())
    old = sorted(p.relative_to(final) for p in final.rglob("*") if p.is_file())
    # Compare bytes directly: filecmp caches by (path, size, mtime) and can miss same-size rewrites.
    changed = [str(p) for p in new if p not in old or (staging / p).read_bytes() != (final / p).read_bytes()]
    shutil.rmtree(staging)
    if changed or new != old:
        raise RuntimeError(f"published outputs in {final} differ from this re-run: {changed or 'file set'}")


def dev_reproduction(full: pd.DataFrame, dev: pd.DataFrame, last_day: pd.Timestamp) -> dict[str, float]:
    """Largest daily net-return gap between a run's DEV slice and the frozen DEV run."""
    a = full.assign(date=pd.to_datetime(full["date"])).set_index("date")["net_ret"]
    b = dev.assign(date=pd.to_datetime(dev["date"])).set_index("date")["net_ret"]
    both = pd.concat([a[a.index <= last_day], b[b.index <= last_day]], axis=1, join="inner").dropna()
    gap = (both.iloc[:, 0] - both.iloc[:, 1]).abs()
    return {"days": int(len(both)), "max_abs_diff": float(gap.max()) if len(gap) else float("nan")}


def prediction_files(selected: dict[str, Any], settings: Settings) -> list[Path]:
    """Every cached prediction and metadata file the frozen rungs read (pinned at the freeze)."""
    from alpha.runs import component_dirs, l4_dir, rung_pred_dir

    dirs: set[Path] = set()
    for rung, sel in selected.items():
        s = trial_settings(settings, {**sel, "rung": rung})
        dirs.add(rung_pred_dir(s))
        if rung in ("L4", "L5"):
            dirs.update(component_dirs(s))
            dirs.add(l4_dir(s))
    return sorted(f for d in dirs for f in d.glob("[12][0-9][0-9][0-9].*") if f.suffix in (".parquet", ".json"))


def extend_predictions(settings: Settings, gate: Gate, frozen: dict[str, Any]) -> None:
    """Walk-forward (and ensemble) for the TEST years of every frozen rung."""
    from alpha.models.ensemble import combine
    from alpha.panel import load_monthly
    from alpha.runs import PRED_ROOT, component_dirs, model_for, target_col
    from alpha.train import walk_forward

    lo, hi = settings.splits.test_years
    years = range(lo, hi + 1)
    panel = load_monthly(gate)

    def fit(rung: str, sel: dict[str, Any]) -> None:
        cs = trial_settings(settings, {**sel, "rung": rung})
        walk_forward(panel, rung=rung, model=model_for(cs), target_col=target_col(cs), years=years,
                     features=CHARS, out_root=PRED_ROOT, gate=gate)

    for rung, sel in frozen["selected"].items():
        s = trial_settings(settings, {**sel, "rung": rung})
        if rung in ("L0", "L1", "L2", "L3"):
            fit(rung, sel)
            continue
        for comp in ("L1", "L2", "L3"):
            fit(comp, sel)
        combine(component_dirs(s), years, gate, PRED_ROOT)
        if rung == "L5":
            from alpha.features_alt import overlay
            from alpha.runs import alt_monthly, l4_dir

            overlay(l4_dir(s), alt_monthly(gate), s.portfolio.w_alt, years, gate, PRED_ROOT)


def run_test(settings: Settings, gate: Gate, market_file: str, paths: OosPaths = OosPaths(),
             rehearsal: bool = False) -> dict[str, Any]:
    """The one-shot TEST run of every frozen rung; metrics on the TEST years only."""
    require_mode(gate, rehearsal)
    from alpha.runs import load_context
    from alpha.themes import THEMES_PATH, load_themes

    frozen = load_freeze(paths.freeze)
    check_frozen_settings(settings, frozen)
    verify_pins(frozen.get("inputs", {}).get("preds", {}))
    extend_predictions(settings, gate, frozen)
    ctx = load_context(gate, market_file)
    staging = Path(paths.results) / "test.staging"
    themes = load_themes() if THEMES_PATH.exists() else None
    summary = evaluate_stage(settings, gate, ctx, DevPaths(log_path=paths.log_path, runs_root=paths.runs_root,
                                                           results=staging), themes=themes,
                             selected=frozen["selected"], extend_to=settings.splits.test_years[1],
                             report_window=settings.splits.test_years, selected_kind="diagnostic")
    head = summary["headline"]
    frozen_run = Path(paths.runs_root) / str(frozen["selected"][head].get("run", "")) / "daily.parquet"
    new_run = Path(paths.runs_root) / summary["runs"][head] / "daily.parquet"
    if frozen_run.is_file() and new_run.is_file():
        last = pd.Timestamp(f"{settings.splits.test_years[0] - 1}-12-31")
        summary["dev_reproduction"] = dev_reproduction(pd.read_parquet(new_run), pd.read_parquet(frozen_run), last)
        (staging / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        log.info("DEV slice reproduction: %s", summary["dev_reproduction"])
    publish(staging, Path(paths.results) / "test")
    return summary


def holdout_stage(settings: Settings, gate: Gate, paths: OosPaths = OosPaths(),
                  rehearsal: bool = False) -> dict[str, Any]:
    """Transfer the frozen US models to the holdout markets; per-country and pooled results."""
    require_mode(gate, rehearsal)
    from alpha.holdout import (
        FLAT_COSTS,
        decile_spreads,
        holdout_portfolio,
        intl_panel,
        pooled,
        transfer_ensemble,
        transfer_scores,
    )
    from alpha.runs import component_dirs, rung_pred_dir

    frozen = load_freeze(paths.freeze)
    check_frozen_settings(settings, frozen)
    raw = pd.read_parquet(paths.intl_source)
    gate.check_countries(sorted(raw["excntry"].unique()))
    panel = gate.clip_monthly(intl_panel(raw, settings.universe.size_groups))
    lo, hi = settings.splits.dev_years[0], settings.splits.test_years[1]
    staging = Path(paths.results) / "holdout.staging"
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
        spreads = decile_spreads(scores, panel)
        spreads.to_csv(staging / f"deciles_{rung}.csv", index=False, lineterminator="\n")
        pool, dec = pooled(port), spreads.groupby("eom")["spread"].mean()
        ic = scores.merge(panel[["eom", "excntry", "id", "ret_exc_lead1m"]], on=["eom", "excntry", "id"]).dropna()
        ic_by = ic.groupby(["excntry", "eom"]).apply(lambda g: g["score"].rank().corr(g["ret_exc_lead1m"].rank()))
        out[rung] = {
            "pooled_net_sharpe": float(pool["net"].mean() / pool["net"].std() * 12 ** 0.5),
            "pooled_gross_sharpe": float(pool["gross"].mean() / pool["gross"].std() * 12 ** 0.5),
            "pooled_net_ann": float(pool["net"].mean() * 12),
            "decile_ew_pooled_mean_m": float(dec.mean()),
            "decile_ew_pooled_sharpe": float(dec.mean() / dec.std() * 12 ** 0.5),
            "decile_ew_mean_by_country": spreads.groupby("excntry")["spread"].mean().to_dict(),
            "ic_mean_by_country": ic_by.groupby(level=0).mean().to_dict(),
            "net_sharpe_by_country": port.groupby("excntry")["net"].apply(
                lambda x: float(x.mean() / x.std() * 12 ** 0.5)).to_dict(),
        }
    (staging / "summary.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    publish(staging, Path(paths.results) / "holdout")
    log.info("holdout: %s", {r: round(v["pooled_net_sharpe"], 2) for r, v in out.items()})
    return out
